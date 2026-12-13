import os
from pathlib import Path

import numpy as np
import pytest

from stride.config import ModelSpec
from stride.loading import assemble_weights
from stride.manifest import verify_snapshot

TOY_FIXTURE = Path(__file__).parent / "fixtures" / "toy_qwen2.npz"


def external_path(variable: str) -> Path:
    value = os.environ.get(variable)
    if not value:
        pytest.skip(f"{variable} is not set")
    return Path(value)


@pytest.fixture(scope="session")
def manifest_path() -> Path:
    return external_path("STRIDE_MANIFEST")


@pytest.fixture(scope="session")
def oracle_directory() -> Path:
    return external_path("STRIDE_FIXTURES")


@pytest.fixture(scope="session")
def snapshot_directory(manifest_path) -> Path:
    return verify_snapshot(manifest_path)


@pytest.fixture(scope="session")
def toy():
    with np.load(TOY_FIXTURE, allow_pickle=False) as arrays:
        return {name: arrays[name] for name in arrays.files}


@pytest.fixture(scope="session")
def toy_spec():
    return ModelSpec(
        layers=2,
        channels=16,
        intermediate_channels=32,
        query_heads=4,
        kv_heads=2,
        vocabulary_rows=64,
        max_positions=64,
        norm_epsilon=1e-6,
        rope_base=10000.0,
        stop_ids=(63,),
    )


@pytest.fixture(scope="session")
def toy_tensors(toy):
    return {
        name.removeprefix("weight."): array
        for name, array in toy.items()
        if name.startswith("weight.") and name != "weight.lm_head.weight"
    }


@pytest.fixture(scope="session")
def toy_weights(toy_spec, toy_tensors):
    return assemble_weights(
        toy_spec, {name: array.astype(np.float32) for name, array in toy_tensors.items()}
    )


@pytest.fixture(scope="session")
def toy_weights_fp64(toy_spec, toy_tensors):
    return assemble_weights(toy_spec, {name: array.copy() for name, array in toy_tensors.items()})
