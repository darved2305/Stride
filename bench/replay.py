import argparse
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from bench.manifest import run_manifest
from bench.step_costs import StepCosts
from bench.traces import (
    MOST_PROMPT_TOKENS,
    VOCABULARY,
    Request,
    digest,
    make_trace,
    next_token,
    reply,
)
from stride.config import ModelSpec
from stride.engine import Engine, Output
from stride.loading import LayerWeights, ModelWeights
from stride.runtime import BatchItem, CpuBackend, PagedCache, PagedStorage
from stride.sampling import SamplingSettings
from stride.scheduler import QueueFullError
from stride.settings import RuntimeSettings, ServingSettings
from stride.text import TextStream

CACHE_BYTES_PER_TOKEN = 12288
FULL_PAGE_TOKENS = 16
MOST_ACTIVE = 4
FOREVER_SECONDS = 1e9
TINY_SPEC = ModelSpec(
    layers=1,
    channels=4,
    intermediate_channels=4,
    query_heads=2,
    kv_heads=1,
    vocabulary_rows=VOCABULARY,
    max_positions=2 * MOST_PROMPT_TOKENS,
    norm_epsilon=1e-6,
    rope_base=10000.0,
    stop_ids=(),
)


def tiny_weights() -> ModelWeights:
    generator = np.random.default_rng(0)

    def matrix(*shape: int) -> np.ndarray:
        return generator.normal(size=shape).astype(np.float32)

    spec = TINY_SPEC
    layer = LayerWeights(
        input_norm=np.ones(spec.channels, np.float32),
        q_weight=matrix(spec.channels, spec.channels),
        q_bias=matrix(spec.channels),
        k_weight=matrix(spec.kv_channels, spec.channels),
        k_bias=matrix(spec.kv_channels),
        v_weight=matrix(spec.kv_channels, spec.channels),
        v_bias=matrix(spec.kv_channels),
        o_weight=matrix(spec.channels, spec.channels),
        post_attention_norm=np.ones(spec.channels, np.float32),
        gate_weight=matrix(spec.intermediate_channels, spec.channels),
        up_weight=matrix(spec.intermediate_channels, spec.channels),
        down_weight=matrix(spec.channels, spec.intermediate_channels),
    )
    return ModelWeights(
        embedding=matrix(spec.vocabulary_rows, spec.channels),
        layers=(layer,),
        final_norm=np.ones(spec.channels, np.float32),
    )


class Clock:
    def __init__(self):
        self.seconds = 0.0

    def __call__(self) -> float:
        return self.seconds


class OneLetterCodec:
    mapped_tokens = VOCABULARY

    def token_bytes(self, token: int) -> bytes:
        return b"a"


class PageHistory:
    def __init__(self):
        self._pages: dict[tuple[int, ...], list[tuple[int, ...]]] = {}

    def add(self, tokens: tuple[int, ...]) -> None:
        for start in range(0, len(tokens) - FULL_PAGE_TOKENS + 1, FULL_PAGE_TOKENS):
            page = tokens[start : start + FULL_PAGE_TOKENS]
            self._pages.setdefault(tokens[:start], []).append(page)

    def matching_rows(self, prompt: tuple[int, ...], start: int) -> int:
        wanted = prompt[start : min(start + FULL_PAGE_TOKENS, len(prompt)) - 1]
        pages = self._pages.get(prompt[:start], [])
        return max((common_tokens(wanted, page) for page in pages), default=0)


def common_tokens(first: tuple[int, ...], second: tuple[int, ...]) -> int:
    pairs = enumerate(zip(first, second, strict=False))
    return next((index for index, (a, b) in pairs if a != b), min(len(first), len(second)))


class FreeCopyStorage:
    def __init__(self, storage: PagedStorage, model: CpuBackend):
        self._storage = storage
        self._model = model
        self._history = PageHistory()
        self.open = storage.open
        self.drop_idle = storage.drop_idle
        self.idle_pages_by_scope = storage.idle_pages_by_scope
        self.trim_scope = storage.trim_scope
        self.usage = storage.usage
        self.copied_rows: list[int] = []

    def open_shared(self, most_tokens: int, prompt: list[int], scope: str) -> PagedCache | None:
        cache = self._storage.open_shared(most_tokens, prompt, scope)
        if cache is None:
            return None
        tokens = tuple(prompt)
        start = cache.committed_tokens
        rows = self._history.matching_rows(tokens, start)
        if rows:
            self._model.score(prompt[start : start + rows], cache, 1)
        self.copied_rows.append(rows)
        self._history.add(tokens + reply(tokens, most_tokens - len(tokens)))
        return cache


class TimedBackend:
    identical_rows = 1

    def __init__(self, costs: StepCosts, clock: Clock, free_copies: bool):
        self._model = CpuBackend(TINY_SPEC, tiny_weights(), "scalar")
        self._free_copies = free_copies
        self._costs = costs
        self._clock = clock
        self.steps = 0

    def create_storage(self, capacity_pages: int, tokens_per_page: int) -> PagedStorage:
        storage = self._model.create_storage(capacity_pages, tokens_per_page)
        return FreeCopyStorage(storage, self._model) if self._free_copies else storage

    def score_batch(self, batch: list[BatchItem]) -> list[np.ndarray]:
        shape = [(len(item.ids), item.cache.committed_tokens) for item in batch]
        self._model.score_batch(batch)
        self._clock.seconds += self._costs.seconds(shape)
        self.steps += 1
        results = []
        for item in batch:
            logits = np.zeros((item.logit_rows, VOCABULARY), np.float32)
            logits[:, next_token(item.ids[-1])] = 1
            results.append(logits)
        return results


@dataclass
class Outcome:
    request: Request
    emitted_seconds: list[float] = field(default_factory=list)
    reused_tokens: int = 0
    finish_reason: str | None = None

    @property
    def first_token_seconds(self) -> float:
        return self.emitted_seconds[0] - self.request.arrival_seconds


@dataclass(frozen=True)
class Policy:
    prefix_sharing: bool
    free_copies: bool


POLICIES = {
    "no reuse": Policy(False, False),
    "full pages": Policy(True, False),
    "free copies": Policy(True, True),
}


def replay(
    trace: list[Request], costs: StepCosts, policy: Policy, cache_bytes: int
) -> list[Outcome]:
    clock = Clock()
    serving = ServingSettings(
        most_active=MOST_ACTIVE,
        most_active_per_tenant=MOST_ACTIVE,
        most_waiting=len(trace),
        tokens_per_page=FULL_PAGE_TOKENS,
        capacity_pages=cache_bytes // (CACHE_BYTES_PER_TOKEN * FULL_PAGE_TOKENS),
        prefix_sharing=policy.prefix_sharing,
        prefix_idle_seconds=FOREVER_SECONDS,
        queue_seconds=FOREVER_SECONDS,
        request_seconds=FOREVER_SECONDS,
    )
    settings = RuntimeSettings(max_sequence_tokens=TINY_SPEC.max_positions, serving=serving)
    engine = Engine(
        TINY_SPEC, TimedBackend(costs, clock, policy.free_copies), settings, VOCABULARY, clock
    )
    outcomes = [Outcome(request) for request in trace]

    def submit(outcome: Outcome) -> None:
        ticket = None

        def deliver(output: Output) -> None:
            outcome.emitted_seconds.extend([clock.seconds] * len(output.text))
            outcome.reused_tokens = output.reused_tokens
            outcome.finish_reason = output.finish_reason
            engine.acknowledge(ticket)

        request = outcome.request
        try:
            ticket = engine.submit(
                request.prompt,
                request.output_tokens,
                SamplingSettings(),
                TextStream(OneLetterCodec()),
                deliver,
            )
        except QueueFullError:
            outcome.finish_reason = "refused"

    waiting = list(reversed(outcomes))
    while True:
        while waiting and waiting[-1].request.arrival_seconds <= clock.seconds:
            submit(waiting.pop())
        if engine.step():
            continue
        if not waiting:
            break
        clock.seconds = max(clock.seconds, waiting[-1].request.arrival_seconds)
    engine.stop()
    return outcomes


def percentile(values: list[float], share: float) -> float:
    return float(np.percentile(values, share))


def summarize(outcomes: list[Outcome]) -> dict:
    finished = [outcome for outcome in outcomes if outcome.finish_reason == "length"]
    gaps = np.concatenate([np.diff(outcome.emitted_seconds) for outcome in finished])
    first = [outcome.first_token_seconds for outcome in finished]
    end = max(outcome.emitted_seconds[-1] for outcome in finished)
    return {
        "requests": len(outcomes),
        "finished": len(finished),
        "first_token_p50": percentile(first, 50),
        "first_token_p95": percentile(first, 95),
        "first_token_mean": statistics.fmean(first),
        "gap_p99": percentile(gaps, 99),
        "output_tokens_per_second": sum(len(o.emitted_seconds) for o in finished) / end,
        "prompt_tokens": sum(len(outcome.request.prompt) for outcome in outcomes),
        "reused_tokens": sum(outcome.reused_tokens for outcome in outcomes),
    }


def paired_reductions(
    runs: dict[str, list[dict]], metric: str, base: str, other: str
) -> tuple[float, float, float]:
    changes = np.array(
        [1 - b[metric] / a[metric] for a, b in zip(runs[base], runs[other], strict=True)]
    )
    draws = np.random.default_rng(0).integers(0, len(changes), (10_000, len(changes)))
    low, high = np.percentile(changes[draws].mean(axis=1), [2.5, 97.5])
    return float(changes.mean()), float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--costs", type=Path, required=True)
    parser.add_argument("--rate", type=float, required=True, help="requests per second")
    parser.add_argument("--first-seed", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--cache-mebibytes", type=int, default=128)
    parser.add_argument("--host-seconds", type=float, default=0.0)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.out.exists():
        parser.error(f"{arguments.out} already exists")
    calibration = json.loads(arguments.costs.read_text(encoding="utf-8"))
    costs = StepCosts(calibration["cells"], arguments.host_seconds)
    runs: dict[str, list[dict]] = {name: [] for name in POLICIES}
    digests = []
    for seed in range(arguments.first_seed, arguments.first_seed + arguments.seeds):
        trace = make_trace(seed, arguments.requests, arguments.rate)
        digests.append(digest(trace))
        for name, policy in POLICIES.items():
            outcomes = replay(trace, costs, policy, arguments.cache_mebibytes << 20)
            runs[name].append(summarize(outcomes))
    print(f"{arguments.rate} requests/s, {arguments.cache_mebibytes} MiB, {arguments.seeds} seeds")
    for name, summaries in runs.items():
        median = {key: statistics.median(run[key] for run in summaries) for key in summaries[0]}
        print(
            f"{name:20} first token p50 {1e3 * median['first_token_p50']:7.1f} ms,"
            f" p95 {1e3 * median['first_token_p95']:7.1f} ms,"
            f" gap p99 {1e3 * median['gap_p99']:5.1f} ms,"
            f" reused {median['reused_tokens'] / median['prompt_tokens']:.1%},"
            f" finished {median['finished'] / median['requests']:.1%}"
        )
    for metric in ("first_token_p95", "first_token_mean", "first_token_p50", "gap_p99"):
        mean, low, high = paired_reductions(runs, metric, "full pages", "free copies")
        print(f"reduction in {metric:17} {mean:+.1%} [{low:+.1%}, {high:+.1%}]")
    options = {name: str(value) for name, value in vars(arguments).items()}
    record = run_manifest() | {"options": options, "trace_digests": digests, "runs": runs}
    with arguments.out.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
