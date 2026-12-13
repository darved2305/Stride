import json
import os
import platform
import statistics
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tools.inspect_host import host_manifest, sysctl

THREAD_VARIABLES = ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")


@dataclass(frozen=True)
class Measurement:
    name: str
    parameters: dict
    durations_ns: tuple[int, ...]
    logical_bytes: int
    floating_point_operations: int = 0

    def __post_init__(self):
        if not self.durations_ns:
            raise ValueError(f"{self.name} has no samples")
        if min(self.durations_ns) <= 0:
            raise ValueError(f"{self.name} has a nonpositive duration")


def measure(
    operation: Callable[[], object],
    *,
    warmups: int,
    repeats: int,
    clock_ns: Callable[[], int] = time.perf_counter_ns,
) -> tuple[int, ...]:
    for _ in range(warmups):
        operation()
    durations_ns = []
    for _ in range(repeats):
        started_ns = clock_ns()
        operation()
        durations_ns.append(clock_ns() - started_ns)
    return tuple(durations_ns)


def summarize(measurement: Measurement) -> dict:
    median_ns = statistics.median(measurement.durations_ns)
    lower_ns, upper_ns = np.percentile(measurement.durations_ns, [25, 75])
    return {
        "name": measurement.name,
        "parameters": measurement.parameters,
        "median_ns": median_ns,
        "interquartile_range_ns": float(upper_ns - lower_ns),
        "minimum_ns": min(measurement.durations_ns),
        "maximum_ns": max(measurement.durations_ns),
        "logical_bytes": measurement.logical_bytes,
        "gigabytes_per_second": measurement.logical_bytes / median_ns,
        "gigaflops_per_second": measurement.floating_point_operations / median_ns,
        "durations_ns": list(measurement.durations_ns),
    }


def source_revision() -> dict:
    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments], capture_output=True, text=True, check=True
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "modified": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


def run_manifest() -> dict:
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    return {
        "started_at_unix_seconds": time.time(),
        "source": source_revision(),
        "host": host_manifest(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "blas": {"name": blas["name"], "version": blas["version"]},
        "thread_settings": {name: os.environ.get(name) for name in THREAD_VARIABLES},
    }


def write_run(path: Path, manifest: dict, measurements: list[Measurement]) -> None:
    record = manifest | {
        "swap_at_end": sysctl("vm.swapusage"),
        "measurements": [summarize(item) for item in measurements],
    }
    with path.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
        file.write("\n")
