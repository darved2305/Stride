import argparse
import asyncio
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import numpy as np

from bench.manifest import run_manifest
from bench.stress import growth
from stride.keys import add_key
from stride.manifest import verify_snapshot

FIXED_BODY = {
    "messages": [{"role": "user", "content": "List the first eight planets, one per line."}],
    "max_tokens": 48,
}
KINDS = ("chat", "shared", "impatient", "slow", "malformed", "oversized")
SHARES = (0.45, 0.25, 0.12, 0.05, 0.08, 0.05)
REFUSALS = {"malformed": {400}, "oversized": {413, 422}}
BUSY = 429
START_SECONDS = 60
STOP_SECONDS = 20
DRAIN_SECONDS = 30
SAMPLE_SECONDS = 2.0
OPEN_STREAM_SECONDS = 180.0
QUESTION_CHARACTERS = 4000
SHARED_QUESTION_CHARACTERS = 2000


@dataclass
class Tally:
    kinds: Counter = field(default_factory=Counter)
    statuses: Counter = field(default_factory=Counter)
    endings: Counter = field(default_factory=Counter)
    first_word_seconds: list[float] = field(default_factory=list)
    resident_bytes: list[int] = field(default_factory=list)
    fixed_runs: int = 0
    problems: list[str] = field(default_factory=list)


def parse_metrics(text: str) -> dict[str, float]:
    lines = [line for line in text.splitlines() if not line.startswith("#")]
    return {name: float(value) for name, value in (line.rsplit(" ", 1) for line in lines)}


def make_body(kind: str, generator: np.random.Generator, text: str, model: str) -> dict:
    def passage(most: int) -> str:
        length = int(np.exp(generator.uniform(np.log(16), np.log(most))))
        start = int(generator.integers(0, len(text) - length))
        return text[start : start + length]

    longest = SHARED_QUESTION_CHARACTERS if kind == "shared" else QUESTION_CHARACTERS
    messages = [{"role": "user", "content": passage(longest)}]
    if kind == "shared":
        start = int(generator.integers(0, 4)) * 5000
        messages.insert(0, {"role": "system", "content": text[start : start + 4000]})
    body = {"model": model, "messages": messages, "stream": True}
    body["max_tokens"] = int(generator.integers(1, 129))
    if generator.random() < 0.5:
        body |= {"temperature": 0.8, "top_p": 0.9, "seed": int(generator.integers(1 << 32))}
    if kind == "malformed":
        body |= [{"messages": []}, {"max_tokens": 0}, {"unknown": 1}][generator.integers(0, 3)]
    if kind == "oversized":
        body |= [
            {"max_tokens": 10**6},
            {"messages": [{"role": "user", "content": text[:300_000]}]},
        ][generator.integers(0, 2)]
    return body


async def send(
    client: httpx.AsyncClient, kind: str, body: dict, leave_after: int, tally: Tally
) -> None:
    started = time.perf_counter()
    tally.kinds[kind] += 1
    async with client.stream("POST", "/v1/chat/completions", json=body) as response:
        status = response.status_code
        tally.statuses[status] += 1
        expected = REFUSALS.get(kind, {200, BUSY})
        if status not in expected:
            tally.problems.append(f"{kind} request got status {status}")
        if status != 200:
            return
        events = 0
        ending = "cut off"
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                ending = "done"
                continue
            content = json.loads(line.removeprefix("data: "))
            if "error" in content:
                ending = content["error"]["code"]
                continue
            events += 1
            if events == 2:
                tally.first_word_seconds.append(time.perf_counter() - started)
            if kind == "impatient" and events > leave_after:
                ending = "left"
                break
            if kind == "slow":
                await asyncio.sleep(0.2)
    tally.endings[f"{kind}: {ending}"] += 1
    if ending not in ("done", "left"):
        tally.problems.append(f"{kind} request ended with {ending}")


async def check_fixed(client: httpx.AsyncClient, model: str, expected: str | None) -> str:
    response = await client.post("/v1/chat/completions", json=FIXED_BODY | {"model": model})
    response.raise_for_status()
    text = response.json()["choices"][0]["message"]["content"]
    if expected is not None and text != expected:
        raise RuntimeError("the fixed prompt gave a different answer")
    return text


def resident_bytes(process: int) -> int:
    listing = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(process)], capture_output=True, text=True, check=True
    )
    return int(listing.stdout) * 1024


async def soak(
    url: str, keys: list[str], model: str, text: str, process: int, arguments
) -> tuple[Tally, dict[str, float]]:
    tally = Tally()
    limits = httpx.Limits(max_connections=None)
    clients = [
        httpx.AsyncClient(
            base_url=url,
            headers={"Authorization": f"Bearer {key}"},
            timeout=OPEN_STREAM_SECONDS,
            limits=limits,
        )
        for key in keys
    ]
    expected = await check_fixed(clients[0], model, None)
    deadline = time.monotonic() + arguments.seconds

    async def user(number: int) -> None:
        generator = np.random.default_rng((arguments.seed, number))
        client = clients[1 + number % (len(clients) - 1)]
        while time.monotonic() < deadline:
            kind = str(generator.choice(KINDS, p=SHARES))
            body = make_body(kind, generator, text, model)
            await send(client, kind, body, int(generator.integers(0, 20)), tally)
            await asyncio.sleep(generator.exponential(arguments.pause_seconds))

    async def watch() -> None:
        while time.monotonic() < deadline:
            await check_fixed(clients[0], model, expected)
            tally.fixed_runs += 1
            tally.resident_bytes.append(resident_bytes(process))
            await asyncio.sleep(SAMPLE_SECONDS)

    try:
        async with asyncio.TaskGroup() as group:
            group.create_task(watch())
            for number in range(arguments.users):
                group.create_task(user(number))
        drained = time.monotonic() + DRAIN_SECONDS
        while True:
            metrics = parse_metrics((await clients[0].get("/metrics")).text)
            open_requests = sum(
                value for name, value in metrics.items() if name.startswith("stride_requests_open")
            )
            if not open_requests or time.monotonic() > drained:
                break
            await asyncio.sleep(0.1)
        if open_requests:
            tally.problems.append("requests were still open after the last client left")
        for state in ("held", "draining", "unscrubbed"):
            if metrics[f'stride_pages{{state="{state}"}}']:
                tally.problems.append(f"{state} pages were left over")
        await check_fixed(clients[0], model, expected)
    finally:
        for client in clients:
            await client.aclose()
    return tally, metrics


def wait_until_ready(url: str, server: subprocess.Popen) -> None:
    deadline = time.monotonic() + START_SECONDS
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError("the server stopped while starting")
        try:
            if httpx.get(f"{url}/readyz").status_code == 200:
                return
        except httpx.TransportError:
            time.sleep(0.1)
    raise RuntimeError("the server did not start in time")


def summarize(tally: Tally, metrics: dict[str, float], settle: int) -> dict:
    waits = sorted(tally.first_word_seconds)
    return {
        "requests": sum(tally.kinds.values()),
        "kinds": dict(tally.kinds),
        "statuses": {str(status): count for status, count in tally.statuses.items()},
        "endings": dict(tally.endings),
        "fixed_prompt_runs": tally.fixed_runs + 2,
        "first_word_milliseconds_median": 1e3 * statistics.median(waits),
        "first_word_milliseconds_p95": 1e3 * waits[int(0.95 * len(waits))],
        "resident_bytes_largest": max(tally.resident_bytes),
        "resident_bytes_growth": growth(tally.resident_bytes, settle),
        "problems": tally.problems,
        "metrics": metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--backend", default="metal-int8")
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--port", type=int, default=8127)
    parser.add_argument("--seconds", type=float, default=3600)
    parser.add_argument("--users", type=int, default=12)
    parser.add_argument("--tenants", type=int, default=3)
    parser.add_argument("--pause-seconds", type=float, default=1.0)
    parser.add_argument("--settle-samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.out.exists():
        parser.error(f"{arguments.out} already exists")
    if min(arguments.seconds, arguments.users, arguments.tenants, arguments.pause_seconds) <= 0:
        parser.error("seconds, users, tenants and the pause must be positive")

    model = verify_snapshot(arguments.manifest).name
    text = arguments.text.read_text(encoding="utf-8")
    key_file = arguments.out.with_suffix(".keys.json")
    url = f"http://127.0.0.1:{arguments.port}"
    command = [sys.executable, "-m", "stride.server", "--manifest", str(arguments.manifest)]
    command += ["--backend", arguments.backend, "--port", str(arguments.port)]
    command += ["--keys", str(key_file)]
    if arguments.settings is not None:
        command += ["--settings", str(arguments.settings)]
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    server = None
    try:
        keys = [add_key(key_file, f"user-{index}") for index in range(arguments.tenants + 1)]
        server = subprocess.Popen(command, env=os.environ)
        wait_until_ready(url, server)
        tally, metrics = asyncio.run(soak(url, keys, model, text, server.pid, arguments))
    finally:
        if server is not None:
            server.terminate()
            server.wait(STOP_SECONDS)
        key_file.unlink(missing_ok=True)
    summary = summarize(tally, metrics, arguments.settle_samples)
    options = {name: str(value) for name, value in vars(arguments).items()}
    samples = {
        "first_word_seconds": tally.first_word_seconds,
        "resident_bytes": tally.resident_bytes,
    }
    record = run_manifest() | {"options": options, "summary": summary, "samples": samples}
    with arguments.out.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
        file.write("\n")
    print(json.dumps(summary, indent=2))
    return 1 if tally.problems else 0


if __name__ == "__main__":
    sys.exit(main())
