import argparse
import asyncio
import hashlib
import itertools
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx
import numpy as np

from bench.manifest import run_manifest

PATHS = ("/v1/chat/completions", "/v1/completions")
DONE = "[DONE]"


@dataclass(frozen=True)
class Arrival:
    number: int
    planned_seconds: float
    path: str
    body: dict
    key: str | None = None


@dataclass
class Record:
    number: int
    planned_seconds: float
    sent_seconds: float | None = None
    status: int | None = None
    error: str | None = None
    first_event_seconds: float | None = None
    content_seconds: list[float] = field(default_factory=list)
    finish_seconds: float | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None and self.finish_reason in ("stop", "length")

    @property
    def first_content_seconds(self) -> float | None:
        return self.content_seconds[0] if self.content_seconds else None

    def times_in_order(self) -> bool:
        times = [self.planned_seconds, self.sent_seconds, self.first_event_seconds]
        times += [*self.content_seconds, self.finish_seconds]
        known = [value for value in times if value is not None]
        return all(earlier <= later for earlier, later in itertools.pairwise(known))


def read_arrivals(path: Path) -> list[Arrival]:
    arrivals = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        item = json.loads(line)
        arrival = Arrival(
            number, float(item["seconds"]), item["path"], item["body"], item.get("key")
        )
        check_arrival(arrival)
        arrivals.append(arrival)
    if any(a.planned_seconds > b.planned_seconds for a, b in itertools.pairwise(arrivals)):
        raise ValueError("arrivals must be sorted by time")
    return arrivals


def check_arrival(arrival: Arrival) -> None:
    if arrival.path not in PATHS:
        raise ValueError(f"arrival {arrival.number} has an unknown path {arrival.path!r}")
    if not 0 <= arrival.planned_seconds < float("inf"):
        raise ValueError(f"arrival {arrival.number} has an invalid time")
    if arrival.body.get("stream") is not True:
        raise ValueError(f"arrival {arrival.number} must ask for a stream")


def content_of(choice: dict) -> str:
    if "delta" in choice:
        return choice["delta"].get("content") or ""
    return choice.get("text") or ""


def read_event(record: Record, data: str, now: float) -> bool:
    if data == DONE:
        record.finish_seconds = now
        return True
    content = json.loads(data)
    if "error" in content:
        record.error = content["error"].get("code") or "error"
        record.finish_seconds = now
        return True
    if record.first_event_seconds is None:
        record.first_event_seconds = now
    if usage := content.get("usage"):
        record.prompt_tokens = usage.get("prompt_tokens")
        record.completion_tokens = usage.get("completion_tokens")
        record.cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    for choice in content.get("choices", ()):
        if content_of(choice):
            record.content_seconds.append(now)
        if choice.get("finish_reason"):
            record.finish_reason = choice["finish_reason"]
    return False


async def send(
    client: httpx.AsyncClient, arrival: Arrival, record: Record, clock_start: float
) -> None:
    def now() -> float:
        return time.perf_counter() - clock_start

    headers = {} if arrival.key is None else {"Authorization": f"Bearer {arrival.key}"}
    record.sent_seconds = now()
    try:
        async with client.stream("POST", arrival.path, json=arrival.body, headers=headers) as reply:
            record.status = reply.status_code
            if reply.status_code != 200:
                await reply.aread()
                record.finish_seconds = now()
                record.error = error_code(reply)
                return
            async for line in reply.aiter_lines():
                if line.startswith("data: ") and read_event(record, line[6:], now()):
                    break
            else:
                record.error = "cut off"
                record.finish_seconds = now()
    except httpx.HTTPError as error:
        record.error = type(error).__name__
        record.finish_seconds = now()
    except (ValueError, AttributeError):
        record.error = "bad event"
        record.finish_seconds = now()


def error_code(reply: httpx.Response) -> str:
    try:
        return reply.json()["error"]["code"]
    except (ValueError, KeyError, TypeError):
        return f"status {reply.status_code}"


async def run(
    url: str, arrivals: list[Arrival], timeout_seconds: float, most_connections: int | None = None
) -> list[Record]:
    records = [Record(arrival.number, arrival.planned_seconds) for arrival in arrivals]
    limits = httpx.Limits(max_connections=most_connections, max_keepalive_connections=0)
    async with httpx.AsyncClient(base_url=url, timeout=timeout_seconds, limits=limits) as client:
        clock_start = time.perf_counter()
        async with asyncio.TaskGroup() as group:
            for arrival, record in zip(arrivals, records, strict=True):
                delay = arrival.planned_seconds - (time.perf_counter() - clock_start)
                if delay > 0:
                    await asyncio.sleep(delay)
                group.create_task(send(client, arrival, record, clock_start))
    return records


def percentiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"count": 0, "p50": None, "p95": None, "p99": None}
    p50, p95, p99 = np.percentile(values, [50, 95, 99]).tolist()
    return {"count": len(values), "p50": p50, "p95": p95, "p99": p99}


def chunk_gaps(record: Record) -> list[float]:
    return np.diff(record.content_seconds).tolist()


def summarize(
    records: list[Record], first_token_limit_seconds: float, gap_limit_seconds: float
) -> dict:
    succeeded = [record for record in records if record.succeeded]
    first_tokens = [
        record.first_content_seconds - record.planned_seconds
        for record in succeeded
        if record.first_content_seconds is not None
    ]
    gaps = [gap for record in succeeded for gap in chunk_gaps(record)]
    per_token = [
        (record.content_seconds[-1] - record.content_seconds[0]) / (record.completion_tokens - 1)
        for record in succeeded
        if record.completion_tokens and record.completion_tokens > 1 and record.content_seconds
    ]

    def within_limits(record: Record) -> bool:
        first = record.first_content_seconds
        if first is None or first - record.planned_seconds > first_token_limit_seconds:
            return False
        record_gaps = chunk_gaps(record)
        return not record_gaps or bool(np.percentile(record_gaps, 99) <= gap_limit_seconds)

    finished = [record.finish_seconds for record in records if record.finish_seconds is not None]
    span = max(finished, default=0.0) - min(record.planned_seconds for record in records)
    lateness = [
        record.sent_seconds - record.planned_seconds
        for record in records
        if record.sent_seconds is not None
    ]
    errors: dict[str, int] = {}
    for record in records:
        if not record.succeeded:
            name = record.error or f"finish {record.finish_reason}"
            errors[name] = errors.get(name, 0) + 1
    good = sum(within_limits(record) for record in succeeded)
    return {
        "planned": len(records),
        "sent": sum(record.sent_seconds is not None for record in records),
        "succeeded": len(succeeded),
        "errors": errors,
        "out_of_order_records": sum(not record.times_in_order() for record in records),
        "send_lateness_seconds": percentiles(lateness),
        "first_token_seconds": percentiles(first_tokens),
        "chunk_gap_seconds": percentiles(gaps),
        "seconds_per_token": percentiles(per_token),
        "within_limits": good,
        "within_limits_share": good / len(records) if records else None,
        "goodput_per_second": good / span if span > 0 else None,
        "first_token_limit_seconds": first_token_limit_seconds,
        "gap_limit_seconds": gap_limit_seconds,
    }


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.client")
    parser.add_argument("--url", required=True)
    parser.add_argument("--arrivals", type=Path, required=True, help="JSON lines of arrivals")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    parser.add_argument("--first-token-limit-seconds", type=float, default=2.0)
    parser.add_argument("--gap-limit-seconds", type=float, default=0.15)
    arguments = parser.parse_args()
    try:
        arrivals = read_arrivals(arguments.arrivals)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"cannot read arrivals: {error}", file=sys.stderr)
        return 2
    if not arrivals:
        print("no arrivals to send", file=sys.stderr)
        return 2
    records = asyncio.run(run(arguments.url, arrivals, arguments.timeout_seconds))
    summary = summarize(records, arguments.first_token_limit_seconds, arguments.gap_limit_seconds)
    result = {
        "manifest": run_manifest()
        | {
            "arguments": {name: str(value) for name, value in vars(arguments).items()},
            "arrivals_sha256": hashlib.sha256(arguments.arrivals.read_bytes()).hexdigest(),
        },
        "summary": summary,
        "records": [asdict(record) for record in records],
    }
    arguments.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["out_of_order_records"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
