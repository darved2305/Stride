import dataclasses
import gc
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from stride import _native, runtime
from stride.loading import ModelWeights
from stride.runtime import BackendError, open_backend

NATIVE_BACKENDS = ["cpu", "cpu-scalar"]
IDS = [5, 61, 0, 17, 17, 42, 3, 8, 8, 30]


@pytest.fixture(params=NATIVE_BACKENDS)
def backend(request, toy_spec, toy_weights):
    if request.param == "cpu" and not _native.accelerate_available():
        pytest.skip("this build does not include Accelerate")
    return open_backend(request.param, toy_spec, toy_weights)


def copied(weights):
    layers = tuple(
        dataclasses.replace(
            layer, **{name: value.copy() for name, value in dataclasses.asdict(layer).items()}
        )
        for layer in weights.layers
    )
    return ModelWeights(weights.embedding.copy(), layers, weights.final_norm.copy())


def ids_array(ids):
    return np.array(ids, dtype=np.int64)


def test_activations_match_the_oracle(toy, backend):
    recorded = defaultdict(list)
    cache = backend.create_cache(len(toy["ids"]))
    logits = backend.model.forward(
        toy["ids"], cache, lambda name, activation: recorded[name].append(activation)
    )
    np.testing.assert_allclose(logits, toy["tied_logits"][-1], rtol=1e-4, atol=1e-5)
    for name in ("q_rotated", "k_rotated", "v", "attention_output", "mlp_output", "layer_output"):
        expected = toy[f"activation.{name}"]
        if expected.ndim == 4:
            layers, heads, rows, width = expected.shape
            expected = expected.transpose(0, 2, 1, 3).reshape(layers, rows, heads * width)
        np.testing.assert_allclose(recorded[name], expected, rtol=1e-4, atol=1e-5, err_msg=name)


@pytest.mark.parametrize("chunks", [[10], [1] * 10, [3, 1, 6]])
def test_chunks_match_the_numpy_reference(toy_spec, toy_weights, backend, chunks):
    reference = open_backend("numpy", toy_spec, toy_weights)
    cache, reference_cache = backend.create_cache(10), reference.create_cache(10)
    position = 0
    for rows in chunks:
        ids = IDS[position : position + rows]
        position += rows
        np.testing.assert_allclose(
            backend.forward(ids, cache),
            reference.forward(ids, reference_cache),
            rtol=1e-4,
            atol=1e-5,
        )
        assert cache.committed_tokens == position


def test_model_keeps_weights_alive(toy_spec, toy_weights):
    weights = copied(toy_weights)
    backend = open_backend("cpu-scalar", toy_spec, weights)
    expected = backend.forward(IDS, backend.create_cache(10))
    del weights
    gc.collect()
    overwritten = [np.full(1 << 16, np.nan, np.float32) for _ in range(200)]
    np.testing.assert_array_equal(backend.forward(IDS, backend.create_cache(10)), expected)
    assert len(overwritten) == 200


def test_returned_logits_belong_to_the_caller(backend):
    cache = backend.create_cache(10)
    first = backend.forward(IDS[:3], cache)
    kept = first.copy()
    backend.forward(IDS[3:], cache)
    np.testing.assert_array_equal(first, kept)


@pytest.mark.parametrize(
    "change",
    [
        lambda weight: weight.astype(np.float64),
        lambda weight: (weight.view(np.uint32) >> 16).astype(np.uint16),
        lambda weight: np.asfortranarray(weight),
        lambda weight: weight[:, ::-1],
        lambda weight: weight[:-1],
        lambda weight: weight[None],
    ],
    ids=["float64", "bf16", "fortran_order", "negative_stride", "missing_row", "three_dimensions"],
)
def test_unsuitable_weight_is_rejected(toy_spec, toy_weights, change):
    layer = dataclasses.replace(
        toy_weights.layers[0], k_weight=change(toy_weights.layers[0].k_weight)
    )
    weights = dataclasses.replace(toy_weights, layers=(layer, toy_weights.layers[1]))
    with pytest.raises((TypeError, ValueError)):
        open_backend("cpu-scalar", toy_spec, weights)


@pytest.mark.parametrize("ids", [[], [-1], [64], [0] * 11, [[1, 2]]])
def test_invalid_ids_leave_the_cache_unchanged(backend, ids):
    cache = backend.create_cache(10)
    backend.forward([1], cache)
    with pytest.raises(ValueError):
        backend.forward(ids, cache)
    assert cache.committed_tokens == 1


def test_wrong_id_type_is_rejected(backend):
    with pytest.raises(TypeError):
        backend.model.forward(np.array([1.0]), backend.create_cache(2))


@pytest.mark.parametrize("capacity", [0, 65, -1])
def test_cache_capacity_is_bounded(backend, capacity):
    with pytest.raises((ValueError, TypeError)):
        backend.create_cache(capacity)


def test_cache_from_another_model_is_rejected(toy_spec, backend):
    other = dataclasses.replace(toy_spec, layers=1)
    with pytest.raises(ValueError, match="different model"):
        backend.model.forward(ids_array([1]), _native.KeyValueCache(other, 4))


def test_failed_recorder_leaves_the_cache_usable(backend):
    cache = backend.create_cache(10)
    backend.forward(IDS[:4], cache)

    def fail(name, activation):
        if name == "mlp_output":
            raise KeyError("injected")

    with pytest.raises(KeyError, match="injected"):
        backend.model.forward(ids_array([60, 60]), cache, fail)
    assert cache.committed_tokens == 4
    expected = backend.forward(IDS, backend.create_cache(10))
    np.testing.assert_allclose(backend.forward(IDS[4:], cache), expected, rtol=1e-4, atol=1e-5)


def test_nonfinite_activation_names_the_layer(toy_spec, toy_weights):
    weights = copied(toy_weights)
    weights.layers[1].down_weight[0, 0] = np.inf
    backend = open_backend("cpu-scalar", toy_spec, weights)
    cache = backend.create_cache(4)
    with pytest.raises(FloatingPointError, match="layer 1"):
        backend.forward([1], cache)
    assert cache.committed_tokens == 0


def test_concurrent_sequences_do_not_mix(backend):
    prompts = [IDS[start:] + IDS[:start] for start in range(8)]
    expected = [backend.forward(prompt, backend.create_cache(10)) for prompt in prompts]

    def stepwise(prompt):
        cache = backend.create_cache(10)
        return [backend.forward([token], cache) for token in prompt][-1]

    with ThreadPoolExecutor(8) as pool:
        for actual, reference in zip(pool.map(stepwise, prompts), expected, strict=True):
            np.testing.assert_allclose(actual, reference, rtol=1e-4, atol=1e-5)


def test_scratch_memory_is_reused_across_decode_steps(backend):
    cache = backend.create_cache(60)
    backend.forward(IDS, cache)
    before = backend.model.arena_usage()
    for _ in range(50):
        backend.forward([1], cache)
    after = backend.model.arena_usage()
    assert after.allocations == before.allocations == 1
    assert after.capacity_bytes == before.capacity_bytes
    assert before.peak_live_bytes <= before.planned_bytes <= before.capacity_bytes


def test_missing_extension_is_reported(toy_spec, toy_weights, monkeypatch):
    def unavailable(name):
        raise ImportError("not built")

    monkeypatch.setattr(runtime.importlib, "import_module", unavailable)
    with pytest.raises(BackendError, match="not built"):
        open_backend("cpu", toy_spec, toy_weights)


def test_unknown_backend_is_rejected(toy_spec, toy_weights):
    with pytest.raises(BackendError, match="unknown backend"):
        open_backend("cuda", toy_spec, toy_weights)
