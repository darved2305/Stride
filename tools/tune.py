import argparse
import dataclasses
import statistics
import time
from pathlib import Path

import numpy as np

from stride.config import ModelSpec, load_spec
from stride.loading import ModelWeights, map_bf16_weights
from stride.manifest import WEIGHTS_NAME, verify_snapshot
from stride.runtime import open_backend
from stride.settings import GpuSettings, RuntimeSettings, save_settings

PROMPT_ROW_CANDIDATES = (256, 512, 1024, 2048)
ATTENTION_BLOCK_CANDIDATES = (8, 16, 32, 64)
SCORE_BYTE_CANDIDATES = tuple(size << 20 for size in (2, 4, 8, 16, 32, 64))
DECODE_THREAD_CANDIDATES = (32, 64, 128, 256, 512)
MINIMUM_GAIN = 0.02


def measure(
    spec: ModelSpec, weights: ModelWeights, settings: GpuSettings, prompt_ids: np.ndarray
) -> tuple[float, float]:
    decode_steps = 24
    backend = open_backend("metal", spec, weights, settings)
    cache = backend.create_cache(len(prompt_ids) + decode_steps)
    started = time.perf_counter()
    backend.forward(prompt_ids, cache)
    prefilled = time.perf_counter()
    for _ in range(decode_steps):
        backend.forward(prompt_ids[:1], cache)
    return prefilled - started, (time.perf_counter() - prefilled) / decode_steps


def fastest(
    spec: ModelSpec,
    weights: ModelWeights,
    base: GpuSettings,
    field: str,
    candidates: tuple[int, ...],
    phase: int,
    prompt_ids: np.ndarray,
    rounds: int,
) -> GpuSettings:
    options = [dataclasses.replace(base, **{field: value}) for value in candidates]
    samples = {option: [] for option in options}
    for round_index in range(rounds + 1):
        for option in options if round_index % 2 else reversed(options):
            seconds = measure(spec, weights, option, prompt_ids)[phase]
            if round_index:
                samples[option].append(seconds)
    medians = {option: statistics.median(values) for option, values in samples.items()}
    for option, median in medians.items():
        print(f"{field}={getattr(option, field)}: {median * 1e3:.2f} ms")
    best = min(medians, key=medians.get)
    if base in medians and medians[best] > medians[base] * (1 - MINIMUM_GAIN):
        return base
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt-tokens", type=int, default=1536)
    parser.add_argument("--rounds", type=int, default=5)
    arguments = parser.parse_args()
    if arguments.out.exists():
        parser.error(f"{arguments.out} already exists")
    directory = verify_snapshot(arguments.manifest)
    spec = load_spec(directory)
    weights = map_bf16_weights(directory / WEIGHTS_NAME, spec)
    prompt_ids = np.random.default_rng(0).integers(0, spec.vocabulary_rows, arguments.prompt_tokens)
    settings = GpuSettings()
    for field, candidates, phase in (
        ("attention_score_bytes", SCORE_BYTE_CANDIDATES, 0),
        ("prompt_rows_per_submission", PROMPT_ROW_CANDIDATES, 0),
        ("prompt_attention_rows", ATTENTION_BLOCK_CANDIDATES, 0),
        ("prompt_attention_keys", ATTENTION_BLOCK_CANDIDATES, 0),
        ("decode_threads_per_head", DECODE_THREAD_CANDIDATES, 1),
    ):
        settings = fastest(
            spec, weights, settings, field, candidates, phase, prompt_ids, arguments.rounds
        )
    save_settings(arguments.out, RuntimeSettings(gpu=settings))


if __name__ == "__main__":
    main()
