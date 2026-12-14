import argparse
import dataclasses
import json
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from bench.manifest import run_manifest
from stride.config import ModelSpec, load_spec
from stride.manifest import WEIGHTS_NAME, verify_snapshot
from stride.runtime import BACKENDS, Backend, open_backend, read_weights
from stride.settings import load_settings
from stride.text import TextCodec, TextStream
from tools.inspect_host import sysctl

PROMPT = (
    "A decoder reads one token at a time. Each layer stores a key and a value, "
    "and later tokens look back at every stored pair. "
)
STARTUP_REPEATS = 5


def fixed_prompt(codec: TextCodec, length: int) -> list[int]:
    passage_ids = codec.encode(PROMPT)
    return (passage_ids * (length // len(passage_ids) + 1))[:length]


def timed_generation(
    backend: Backend,
    codec: TextCodec,
    prompt_ids: list[int],
    output_tokens: int,
    use_cache: bool,
    timeout_seconds: float,
) -> dict:
    stream = TextStream(codec)
    history = list(prompt_ids)
    token_ns = []
    first_text_ns = None
    started_ns = time.perf_counter_ns()
    capacity_tokens = len(prompt_ids) + output_tokens - 1
    cache = backend.create_cache(capacity_tokens)
    pending = history
    while len(token_ns) < output_tokens:
        if not use_cache:
            cache = backend.create_cache(capacity_tokens)
        token = int(np.argmax(backend.forward(pending, cache)))
        token_ns.append(time.perf_counter_ns() - started_ns)
        if stream.push(token) and first_text_ns is None:
            first_text_ns = time.perf_counter_ns() - started_ns
        history.append(token)
        pending = [token] if use_cache else history
        if token_ns[-1] > timeout_seconds * 1e9:
            break
    return {
        "censored": len(token_ns) < output_tokens,
        "first_text_ns": first_text_ns,
        "token_ns": token_ns,
        "generated_ids": history[len(prompt_ids) :],
    }


def same_tokens(first: list[int], second: list[int]) -> bool:
    return all(a == b for a, b in zip(first, second, strict=False))


def summarize_runs(input_tokens: int, runs: list[dict]) -> dict:
    complete = [run for run in runs if not run["censored"]]
    if not complete:
        return {"completed_runs": 0}
    if any(not run["token_ns"] or run["token_ns"][0] <= 0 for run in complete):
        raise ValueError("every completed run needs a positive first-token time")
    first_token_ns = statistics.median(run["token_ns"][0] for run in complete)
    summary = {
        "completed_runs": len(complete),
        "first_token_milliseconds": first_token_ns / 1e6,
        "prefill_tokens_per_second": input_tokens * 1e9 / first_token_ns,
    }
    decode_ns = [
        (run["token_ns"][-1] - run["token_ns"][0]) / (len(run["token_ns"]) - 1)
        for run in complete
        if len(run["token_ns"]) > 1
    ]
    if decode_ns:
        summary["decode_milliseconds_per_token"] = statistics.median(decode_ns) / 1e6
        summary["decode_tokens_per_second"] = 1e9 / statistics.median(decode_ns)
    return summary


def measure_startup(directory: Path, spec: ModelSpec, backend_name: str) -> dict:
    samples = {"process_ns": [], "verify_ns": [], "tokenizer_ns": [], "load_ns": []}
    for _ in range(STARTUP_REPEATS):
        for name, operation in (
            (
                "process_ns",
                lambda: subprocess.run([sys.executable, "-c", "import stride.cli"], check=True),
            ),
            ("verify_ns", lambda: verify_snapshot(directory / "manifest.json")),
            ("tokenizer_ns", lambda: TextCodec(directory)),
            (
                "load_ns",
                lambda: read_weights(backend_name, directory / WEIGHTS_NAME, spec),
            ),
        ):
            started_ns = time.perf_counter_ns()
            operation()
            samples[name].append(time.perf_counter_ns() - started_ns)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--backend", choices=BACKENDS, default=BACKENDS[0])
    parser.add_argument("--input-length", type=int, required=True)
    parser.add_argument("--output-length", type=int, required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--timeout-seconds", type=float, default=120)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    if min(arguments.input_length, arguments.output_length, arguments.runs) < 1:
        parser.error("input length, output length and runs must be positive")
    if arguments.out.exists():
        parser.error(f"{arguments.out} already exists")

    settings = load_settings(arguments.settings)
    directory = verify_snapshot(arguments.manifest)
    spec = load_spec(directory)
    codec = TextCodec(directory)
    manifest = run_manifest()
    startup = measure_startup(directory, spec, arguments.backend)
    weights = read_weights(arguments.backend, directory / WEIGHTS_NAME, spec)
    backend = open_backend(arguments.backend, spec, weights, settings.gpu)
    del weights
    prompt_ids = fixed_prompt(codec, arguments.input_length)

    def generate_once() -> dict:
        return timed_generation(
            backend,
            codec,
            prompt_ids,
            arguments.output_length,
            not arguments.no_cache,
            arguments.timeout_seconds,
        )

    warmup = generate_once()
    runs = [generate_once() for _ in range(arguments.runs)]
    if not all(same_tokens(warmup["generated_ids"], run["generated_ids"]) for run in runs):
        raise RuntimeError("repeated runs generated different tokens")
    record = manifest | {
        "backend": arguments.backend,
        "settings": dataclasses.asdict(settings),
        "input_tokens": arguments.input_length,
        "output_tokens": arguments.output_length,
        "stop_tokens_ignored": True,
        "cache": not arguments.no_cache,
        "timeout_seconds": arguments.timeout_seconds,
        "startup": startup,
        "warmup": warmup,
        "runs": runs,
        "summary": summarize_runs(arguments.input_length, runs),
        "peak_resident_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "swap_at_end": sysctl("vm.swapusage"),
    }
    with arguments.out.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
        file.write("\n")
    print(json.dumps(record["summary"], indent=2))


if __name__ == "__main__":
    main()
