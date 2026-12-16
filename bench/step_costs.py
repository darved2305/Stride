import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from bench.manifest import run_manifest
from stride.config import load_spec
from stride.manifest import WEIGHTS_NAME, verify_snapshot
from stride.runtime import BatchItem, PagedCache, open_backend, read_weights
from stride.settings import GpuSettings

ROWS = (1, 2, 3, 4, 5, 8, 9, 12, 16, 17, 24, 32, 33, 48, 64, 96, 128, 160, 192, 224, 256, 260)
CONTEXTS = (0, 256, 1024, 2048, 3200)
FILL_ROWS = 256
TOKENS_PER_PAGE = 16
MOST_DECODES = 3
MOST_PROMPT_CHUNKS = 2
MOST_CHUNK_ROWS = 128

Shape = list[tuple[int, int]]


class StepCosts:
    def __init__(self, cells: list[dict], host_seconds: float = 0.0):
        self._host_seconds = host_seconds
        seconds = {(cell["rows"], cell["context"]): cell["seconds"] for cell in cells}
        self._rows = sorted({rows for rows, _ in seconds})
        self._contexts = sorted({context for _, context in seconds})
        self._seconds = np.array(
            [[seconds[rows, context] for context in self._contexts] for rows in self._rows]
        )
        self._attention = self._seconds - self._seconds[:, :1]

    def _attention_seconds(self, rows: int, context: int) -> float:
        at_context = [np.interp(context, self._contexts, row) for row in self._attention]
        return float(np.interp(rows, self._rows, at_context))

    def seconds(self, shape: Shape) -> float:
        total_rows = sum(rows for rows, _ in shape)
        furthest = max(context for _, context in shape)
        if total_rows > self._rows[-1] or furthest > self._contexts[-1]:
            raise ValueError(f"{shape} is outside the measured range")
        return (
            self._host_seconds
            + float(np.interp(total_rows, self._rows, self._seconds[:, 0]))
            + sum(self._attention_seconds(rows, context) for rows, context in shape)
        )


def random_shape(generator: np.random.Generator) -> Shape:
    decodes = int(generator.integers(0, MOST_DECODES + 1))
    chunks = int(generator.integers(0 if decodes else 1, MOST_PROMPT_CHUNKS + 1))
    contexts = generator.integers(0, CONTEXTS[-1], decodes + chunks).tolist()
    rows = generator.integers(1, MOST_CHUNK_ROWS + 1, chunks).tolist()
    return list(zip([1] * decodes + rows, contexts, strict=True))


class Bench:
    def __init__(self, backend, vocabulary_rows: int, generator: np.random.Generator):
        self._backend = backend
        self._ids = generator.integers(0, vocabulary_rows, CONTEXTS[-1] + ROWS[-1]).tolist()
        most_sequences = MOST_DECODES + MOST_PROMPT_CHUNKS
        most_tokens = CONTEXTS[-1] + ROWS[-1]
        pages = most_sequences * -(-most_tokens // TOKENS_PER_PAGE)
        self._storage = backend.create_storage(pages, TOKENS_PER_PAGE)
        self._caches: list[PagedCache] = [
            self._storage.open(most_tokens) for _ in range(most_sequences)
        ]

    def _move(self, cache: PagedCache, tokens: int) -> None:
        if cache.committed_tokens > tokens:
            cache.truncate(tokens)
        while cache.committed_tokens < tokens:
            start = cache.committed_tokens
            ids = self._ids[start : min(start + FILL_ROWS, tokens)]
            self._backend.score_batch([BatchItem(ids, cache, 1)])

    def seconds(self, shape: Shape) -> float:
        batch = []
        for (rows, start), cache in zip(shape, self._caches, strict=False):
            self._move(cache, start)
            batch.append(BatchItem(self._ids[start : start + rows], cache, 1))
        started = time.perf_counter()
        self._backend.score_batch(batch)
        return time.perf_counter() - started


def measure(
    bench: Bench, shapes: list[Shape], generator: np.random.Generator, rounds: int
) -> list[list[float]]:
    samples: list[list[float]] = [[] for _ in shapes]
    for _ in range(rounds):
        order = generator.permutation(len(shapes)).tolist()
        for index in sorted(order, key=lambda index: -shapes[index][0][1]):
            samples[index].append(bench.seconds(shapes[index]))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--backend", default="metal")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--checks", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.out.exists():
        parser.error(f"{arguments.out} already exists")
    directory = verify_snapshot(arguments.manifest)
    spec = load_spec(directory)
    weights = read_weights(arguments.backend, directory / WEIGHTS_NAME, spec)
    backend = open_backend(arguments.backend, spec, weights, GpuSettings())
    del weights
    generator = np.random.default_rng(arguments.seed)
    bench = Bench(backend, spec.vocabulary_rows, generator)
    single = [(rows, context) for rows in ROWS for context in CONTEXTS]
    mixed = [random_shape(generator) for _ in range(arguments.checks)]
    shapes = [[chunk] for chunk in single] + mixed
    measure(bench, shapes, generator, 1)
    samples = measure(bench, shapes, generator, arguments.rounds)
    medians = [statistics.median(values) for values in samples]
    cells = [
        {"rows": rows, "context": context, "seconds": seconds, "samples": values}
        for (rows, context), seconds, values in zip(single, medians, samples, strict=False)
    ]
    costs = StepCosts(cells)
    checks = [
        {"shape": shape, "seconds": seconds, "predicted": costs.seconds(shape)}
        for shape, seconds in zip(mixed, medians[len(single) :], strict=True)
    ]
    errors = [abs(check["predicted"] / check["seconds"] - 1) for check in checks]
    record = run_manifest() | {"backend": arguments.backend, "cells": cells, "checks": checks}
    with arguments.out.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
        file.write("\n")
    print(f"{len(cells)} cells, prediction error on {len(checks)} other shapes:")
    bias = statistics.fmean(check["predicted"] / check["seconds"] - 1 for check in checks)
    print(f"median {statistics.median(errors):.1%}, largest {max(errors):.1%}, bias {bias:+.1%}")


if __name__ == "__main__":
    main()
