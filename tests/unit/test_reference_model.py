from collections import defaultdict

import numpy as np
import pytest

from stride.reference import model
from stride.reference.kv import CacheCapacityError, KeyValueCache
from stride.reference.model import forward
from tests.unit import scalar_decoder

IDS = [5, 61, 0, 17, 17, 42, 3, 8, 8, 30]


def recorded_forward(spec, weights, ids, cache=None):
    activations = defaultdict(list)
    logits = forward(
        spec,
        weights,
        ids,
        cache,
        record=lambda name, activation: activations[name].append(activation.copy()),
    )
    return activations, logits


def test_fp32_activations_match_the_oracle(toy, toy_spec, toy_weights):
    activations, logits = recorded_forward(toy_spec, toy_weights, toy["ids"])
    for name, actual in activations.items():
        expected = toy[f"activation.{name}"]
        if name == "final_norm":
            expected = expected[:, -1:]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5, err_msg=name)
    assert logits.dtype == np.float32
    np.testing.assert_allclose(logits, toy["tied_logits"][-1], rtol=1e-4, atol=1e-5)


def test_fp64_forward_matches_scalar_loops(toy, toy_spec, toy_tensors, toy_weights_fp64):
    expected, expected_activations = scalar_decoder.decode(
        {name: array.tolist() for name, array in toy_tensors.items()},
        toy["ids"].tolist(),
        range(len(toy["ids"])),
        layers=2,
        query_heads=4,
        kv_heads=2,
        epsilon=1e-6,
        theta=10000.0,
    )
    activations, logits = recorded_forward(toy_spec, toy_weights_fp64, toy["ids"])
    np.testing.assert_allclose(logits, expected[-1], rtol=0, atol=1e-12)
    for name in ("q_rotated", "k_rotated", "v", "attention_output", "mlp_output", "layer_output"):
        np.testing.assert_allclose(
            activations[name], expected_activations[name], rtol=0, atol=1e-12, err_msg=name
        )


@pytest.mark.parametrize("chunks", [[10], [1] * 10, [3, 1, 6], [9, 1]])
def test_cached_chunks_match_a_full_pass(toy_spec, toy_weights_fp64, chunks):
    cache = KeyValueCache(toy_spec, len(IDS), dtype=np.float64)
    position = 0
    for rows in chunks:
        logits = forward(toy_spec, toy_weights_fp64, IDS[position : position + rows], cache)
        position += rows
        assert cache.committed_tokens == position
        expected = forward(toy_spec, toy_weights_fp64, IDS[:position])
        np.testing.assert_allclose(logits, expected, rtol=0, atol=1e-12)


def test_unused_cache_rows_cannot_influence_logits(toy_spec, toy_weights):
    logits = []
    for sentinel in (0, np.nan):
        cache = KeyValueCache(toy_spec, 20)
        cache._storage.fill(sentinel)
        forward(toy_spec, toy_weights, IDS[:6], cache)
        logits.append(forward(toy_spec, toy_weights, IDS[6:7], cache))
    np.testing.assert_array_equal(*logits)


def test_cache_never_reallocates(toy_spec, toy_weights):
    cache = KeyValueCache(toy_spec, len(IDS))
    address = cache._storage.ctypes.data
    for token in IDS:
        forward(toy_spec, toy_weights, [token], cache)
        assert cache._storage.ctypes.data == address


def test_overflow_is_rejected_before_writing(toy_spec, toy_weights):
    cache = KeyValueCache(toy_spec, 4)
    forward(toy_spec, toy_weights, IDS[:3], cache)
    before = cache._storage.copy()
    with pytest.raises(CacheCapacityError):
        forward(toy_spec, toy_weights, IDS[3:5], cache)
    np.testing.assert_array_equal(cache._storage, before)
    assert cache.committed_tokens == 3


@pytest.mark.parametrize("capacity", [0, 65])
def test_cache_capacity_is_bounded(toy_spec, capacity):
    with pytest.raises(CacheCapacityError):
        KeyValueCache(toy_spec, capacity)


def test_failed_layer_leaves_the_cache_usable(toy_spec, toy_weights, monkeypatch):
    cache = KeyValueCache(toy_spec, len(IDS))
    forward(toy_spec, toy_weights, IDS[:3], cache)
    original = model.feed_forward

    def fail_in_second_layer(weights, x):
        if weights is toy_weights.layers[1]:
            raise RuntimeError("injected")
        return original(weights, x)

    with monkeypatch.context() as patch:
        patch.setattr(model, "feed_forward", fail_in_second_layer)
        with pytest.raises(RuntimeError, match="injected"):
            forward(toy_spec, toy_weights, [60, 60], cache)
    assert cache.committed_tokens == 3
    retried = forward(toy_spec, toy_weights, IDS[3:5], cache)
    np.testing.assert_allclose(
        retried, forward(toy_spec, toy_weights, IDS[:5]), rtol=1e-4, atol=1e-5
    )


def test_nonfinite_activation_names_the_layer(toy_spec, toy_weights, monkeypatch):
    monkeypatch.setattr(model, "feed_forward", lambda weights, x: np.full_like(x, np.inf))
    with pytest.raises(FloatingPointError, match="layer 0"):
        forward(toy_spec, toy_weights, IDS)


@pytest.mark.parametrize("ids", [[], [-1], [64], [1.5], [0] * 65])
def test_invalid_ids_are_rejected(toy_spec, toy_weights, ids):
    with pytest.raises(ValueError):
        forward(toy_spec, toy_weights, ids)
