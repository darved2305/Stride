import argparse
from functools import partial
from pathlib import Path

import numpy as np

from bench.manifest import Measurement, measure, run_manifest, summarize, write_run
from stride import _native
from stride.config import load_spec
from stride.loading import ModelWeights, load_weights
from stride.manifest import WEIGHTS_NAME, verify_snapshot

ROW_COUNTS = (1, 4, 32, 128, 512)
SCALAR_OPERATION_LIMIT = 1_000_000_000


def projections(weights: ModelWeights) -> dict[str, np.ndarray]:
    layer = weights.layers[0]
    return {
        "q_weight": layer.q_weight,
        "k_weight": layer.k_weight,
        "gate_weight": layer.gate_weight,
        "down_weight": layer.down_weight,
        "embedding": weights.embedding,
    }


def measure_projection(name: str, weight: np.ndarray, rows: int) -> list[Measurement]:
    outputs, inputs = weight.shape
    x = np.random.default_rng(0).standard_normal((rows, inputs), dtype=np.float32)
    operations = 2 * rows * inputs * outputs
    implementations = {"numpy": lambda y: np.matmul(x, weight.T, out=y)}
    if _native.accelerate_available():
        implementations["accelerate"] = partial(_native.project, "accelerate", x, weight)
    if operations <= SCALAR_OPERATION_LIMIT:
        implementations["scalar"] = partial(_native.project, "scalar", x, weight)
    expected = x.astype(np.float64) @ weight.T.astype(np.float64)
    measurements = []
    for implementation, operation in implementations.items():
        y = np.zeros((rows, outputs), dtype=np.float32)
        slow = implementation == "scalar" or operations > SCALAR_OPERATION_LIMIT
        durations_ns = measure(
            partial(operation, y), warmups=1 if slow else 10, repeats=5 if slow else 30
        )
        np.testing.assert_allclose(y, expected, rtol=1e-4, atol=1e-4)
        measurements.append(
            Measurement(
                name="projection",
                parameters={
                    "weight": name,
                    "rows": rows,
                    "inputs": inputs,
                    "outputs": outputs,
                    "implementation": implementation,
                },
                durations_ns=durations_ns,
                logical_bytes=x.nbytes + weight.nbytes + y.nbytes,
                floating_point_operations=operations,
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
    measurements = []
    for name, weight in projections(weights).items():
        for rows in ROW_COUNTS if name != "embedding" else ROW_COUNTS[:2]:
            measurements += measure_projection(name, weight, rows)
    write_run(arguments.out, manifest, measurements)
    for measurement in measurements:
        parameters, summary = measurement.parameters, summarize(measurement)
        print(
            f"{parameters['weight']:12s} rows {parameters['rows']:4d} "
            f"{parameters['implementation']:10s} {summary['median_ns'] / 1e3:10.1f} us "
            f"{summary['gigaflops_per_second']:7.1f} GFLOP/s"
        )


if __name__ == "__main__":
    main()
