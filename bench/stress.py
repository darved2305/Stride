import argparse
import dataclasses
import gc
import json
import os
import statistics
import subprocess
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench.manifest import run_manifest
from stride.config import ModelSpec, load_spec
from stride.generation import generate
from stride.manifest import WEIGHTS_NAME, verify_snapshot
from stride.runtime import METAL_PRECISIONS, Backend, open_backend, read_weights
from stride.sampling import SamplingSettings
from stride.settings import RuntimeSettings, load_settings
from stride.text import TextCodec, TextStream
from tools.inspect_host import sysctl

FIXED_PROMPT = "List the first eight planets of the solar system, one per line."
FIXED_TOKENS = 64
FIXED_INTERVAL = 10
SHORTEST_PROMPT = 8
SHORTEST_OUTPUT = 8
LONGEST_OUTPUT = 128
SPECULATION_SHARE = 0.5
SAMPLED = SamplingSettings(temperature=0.7, top_k=20, top_p=0.8, repetition_penalty=1.1)


@dataclass(frozen=True)
class Request:
    prompt_ids: list[int]
    output_tokens: int
    sampling: SamplingSettings
    speculate: bool


@dataclass(frozen=True)
class Sample:
    seconds: float
    prompt_tokens: int
    generated_tokens: int
    decode_milliseconds: float | None
    device_bytes: int
    resident_bytes: int


def requests(source_ids: list[int], longest_sequence: int, seed: int) -> Iterator[Request]:
    generator = np.random.default_rng(seed)
    longest_prompt = min(longest_sequence - LONGEST_OUTPUT, len(source_ids))
    if longest_prompt < SHORTEST_PROMPT:
        raise ValueError("the source text or the sequence limit is too short")
    while True:
        length = int(np.exp(generator.uniform(np.log(SHORTEST_PROMPT), np.log(longest_prompt))))
        start = int(generator.integers(0, len(source_ids) - length + 1))
        greedy = generator.random() < 0.5
        seed = int(generator.integers(1 << 32))
        yield Request(
            prompt_ids=source_ids[start : start + length],
            output_tokens=int(generator.integers(SHORTEST_OUTPUT, LONGEST_OUTPUT + 1)),
            sampling=SamplingSettings() if greedy else dataclasses.replace(SAMPLED, seed=seed),
            speculate=bool(generator.random() < SPECULATION_SHARE),
        )


def run_request(
    spec: ModelSpec,
    backend: Backend,
    codec: TextCodec,
    request: Request,
    settings: RuntimeSettings,
) -> tuple[list[int], float | None]:
    tokens, times = [], []
    for event in generate(
        spec,
        backend,
        request.prompt_ids,
        request.output_tokens,
        request.sampling,
        TextStream(codec),
        settings.max_sequence_tokens,
        speculation=settings.speculation if request.speculate else None,
    ):
        tokens.append(event.token)
        times.append(time.perf_counter())
    decode_milliseconds = 1e3 * (times[-1] - times[0]) / (len(times) - 1) if times[1:] else None
    return tokens, decode_milliseconds


def resident_bytes() -> int:
    listing = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True, check=True
    )
    return int(listing.stdout) * 1024


def growth(values: list[int], settled: int) -> int:
    later = values[settled:]
    if len(later) < 2:
        raise ValueError("the run is too short to measure growth")
    half = len(later) // 2
    return int(statistics.median(later[half:]) - statistics.median(later[:half]))


def summarize(samples: list[Sample], settled: int) -> dict:
    decode = [sample.decode_milliseconds for sample in samples if sample.decode_milliseconds]
    half = len(decode) // 2
    device = [sample.device_bytes for sample in samples]
    return {
        "requests": len(samples),
        "seconds": samples[-1].seconds,
        "prompt_tokens": sum(sample.prompt_tokens for sample in samples),
        "generated_tokens": sum(sample.generated_tokens for sample in samples),
        "device_bytes_largest": max(device),
        "device_bytes_growth": growth(device, settled),
        "resident_bytes_largest": max(sample.resident_bytes for sample in samples),
        "resident_bytes_growth": growth([sample.resident_bytes for sample in samples], settled),
        "decode_milliseconds_first_half": statistics.median(decode[:half]),
        "decode_milliseconds_second_half": statistics.median(decode[half:]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--backend", choices=METAL_PRECISIONS, default="metal-int8")
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=1800)
    parser.add_argument("--settle-requests", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.seconds <= 0 or arguments.settle_requests < 0 or arguments.seed < 0:
        parser.error("seconds must be positive, settle requests and seed must not be negative")
    if arguments.out.exists():
        parser.error(f"{arguments.out} already exists")

    settings = load_settings(arguments.settings)
    directory = verify_snapshot(arguments.manifest)
    spec = load_spec(directory)
    codec = TextCodec(directory)
    record = run_manifest() | {
        "backend": arguments.backend,
        "settings": dataclasses.asdict(settings),
        "seed": arguments.seed,
        "swap_at_start": sysctl("vm.swapusage"),
    }

    def open_model() -> Backend:
        weights = read_weights(arguments.backend, directory / WEIGHTS_NAME, spec)
        return open_backend(arguments.backend, spec, weights, settings.gpu)

    fixed = Request(
        codec.encode(codec.render_chat([{"role": "user", "content": FIXED_PROMPT}])),
        FIXED_TOKENS,
        SamplingSettings(),
        speculate=False,
    )
    backend = open_model()
    expected, _ = run_request(spec, backend, codec, fixed, settings)
    source_ids = codec.encode(arguments.text.read_text(encoding="utf-8"))
    samples: list[Sample] = []
    fixed_runs = 1
    started = time.perf_counter()
    for index, request in enumerate(
        requests(source_ids, settings.max_sequence_tokens, arguments.seed)
    ):
        tokens, decode_milliseconds = run_request(spec, backend, codec, request, settings)
        samples.append(
            Sample(
                seconds=time.perf_counter() - started,
                prompt_tokens=len(request.prompt_ids),
                generated_tokens=len(tokens),
                decode_milliseconds=decode_milliseconds,
                device_bytes=backend.model.device_info().allocated_bytes,
                resident_bytes=resident_bytes(),
            )
        )
        if (index + 1) % FIXED_INTERVAL == 0:
            if run_request(spec, backend, codec, fixed, settings)[0] != expected:
                raise RuntimeError(f"the fixed prompt changed after request {index + 1}")
            fixed_runs += 1
        if (
            samples[-1].seconds >= arguments.seconds
            and len(samples) > arguments.settle_requests + 1
        ):
            break
    del backend
    gc.collect()
    if run_request(spec, open_model(), codec, fixed, settings)[0] != expected:
        raise RuntimeError("the fixed prompt changed after the model was reopened")
    summary = summarize(samples, arguments.settle_requests)
    record |= {
        "fixed_prompt_runs": fixed_runs + 1,
        "summary": summary,
        "samples": [dataclasses.asdict(sample) for sample in samples],
        "swap_at_end": sysctl("vm.swapusage"),
    }
    with arguments.out.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
        file.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
