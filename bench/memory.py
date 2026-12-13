import argparse
import zlib
from functools import partial
from pathlib import Path

import numpy as np

from bench.manifest import Measurement, measure, run_manifest, write_run
from stride.config import load_spec
from stride.loading import LayerWeights, load_weights
from stride.manifest import WEIGHTS_NAME, verify_snapshot

KIBIBYTE = 1024
MEBIBYTE = 1024 * KIBIBYTE
POOL_BYTES = 256 * MEBIBYTE
COPY_BYTES = (
    4 * KIBIBYTE,
    64 * KIBIBYTE,
    MEBIBYTE,
    8 * MEBIBYTE,
    32 * MEBIBYTE,
    128 * MEBIBYTE,
    256 * MEBIBYTE,
)
PROJECTIONS = ("q_weight", "k_weight", "gate_weight", "down_weight")
ROW_COUNTS = (1, 128, 512)
WARMUPS = 10
REPEATS = 30


def copy_slots(source: np.ndarray, destination: np.ndarray, copy_bytes: int) -> None:
    for start in range(0, source.nbytes, copy_bytes):
        np.copyto(destination[start : start + copy_bytes], source[start : start + copy_bytes])


def measure_copies() -> list[Measurement]:
    source = np.random.default_rng(0).integers(0, 256, POOL_BYTES, dtype=np.uint8)
    destination = np.zeros_like(source)
    expected_checksum = zlib.crc32(source)
    measurements = []
    for copy_bytes in COPY_BYTES:
        destination.fill(0)
        durations_ns = measure(
            partial(copy_slots, source, destination, copy_bytes), warmups=2, repeats=10
        )
        if zlib.crc32(destination) != expected_checksum:
            raise RuntimeError(f"{copy_bytes}-byte copies corrupted the destination")
        measurements.append(
            Measurement(
                name="copy",
                parameters={
                    "copy_bytes": copy_bytes,
                    "copies_per_sample": POOL_BYTES // copy_bytes,
                },
                durations_ns=durations_ns,
                logical_bytes=2 * POOL_BYTES,
            )
        )
    return measurements


def measure_projections(layer: LayerWeights) -> list[Measurement]:
    generator = np.random.default_rng(0)
    measurements = []
    for name in PROJECTIONS:
        weight = getattr(layer, name)
        outputs, inputs = weight.shape
        for rows in ROW_COUNTS:
            x = generator.standard_normal((rows, inputs), dtype=np.float32)
            y = np.zeros((rows, outputs), dtype=np.float32)
            durations_ns = measure(
                partial(np.matmul, x, weight.T, out=y), warmups=WARMUPS, repeats=REPEATS
            )
            expected = x.astype(np.float64) @ weight.T.astype(np.float64)
            np.testing.assert_allclose(y, expected, rtol=1e-4, atol=1e-5)
            measurements.append(
                Measurement(
                    name="projection",
                    parameters={
                        "weight": name,
                        "rows": rows,
                        "inputs": inputs,
                        "outputs": outputs,
                        "dtype": "float32",
                    },
                    durations_ns=durations_ns,
                    logical_bytes=x.nbytes + weight.nbytes + y.nbytes,
                    floating_point_operations=2 * rows * inputs * outputs,
                )
            )
    return measurements


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    directory = verify_snapshot(arguments.manifest)
    manifest = run_manifest()
    weights = load_weights(directory / WEIGHTS_NAME, load_spec(directory))
    measurements = measure_copies() + measure_projections(weights.layers[0])
    write_run(arguments.out, manifest, measurements)
    for measurement in measurements:
        rate = measurement.logical_bytes / np.median(measurement.durations_ns)
        print(f"{measurement.name} {measurement.parameters} {rate:.1f} GB/s")


if __name__ == "__main__":
    main()
