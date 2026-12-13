import math

import numpy as np
import pytest

from tests.unit import scalar_decoder

GEOMETRY = {"layers": 2, "query_heads": 4, "kv_heads": 2, "epsilon": 1e-6, "theta": 10000.0}
TOLERANCE = 1e-5


@pytest.fixture
def weights(toy):
    return {
        name.removeprefix("weight."): array.tolist()
        for name, array in toy.items()
        if name.startswith("weight.")
    }


def run(toy, weights, **changes):
    positions = changes.pop("positions", range(len(toy["ids"])))
    return scalar_decoder.decode(weights, toy["ids"].tolist(), positions, **(GEOMETRY | changes))


def largest_error(toy, logits):
    return float(np.max(np.abs(np.array(logits) - toy["tied_logits"])))


def transpose(matrix):
    return [list(column) for column in zip(*matrix, strict=True)]


def rotate_adjacent_pairs(x, position, theta):
    rotated = [0.0] * len(x)
    for i in range(len(x) // 2):
        angle = position * theta ** (-2 * i / len(x))
        a, b = x[2 * i], x[2 * i + 1]
        rotated[2 * i] = a * math.cos(angle) - b * math.sin(angle)
        rotated[2 * i + 1] = a * math.sin(angle) + b * math.cos(angle)
    return rotated


def test_every_activation_matches_the_oracle(toy, weights):
    logits, activations = run(toy, weights)
    for name, actual in activations.items():
        expected = toy[f"activation.{name}"]
        if name in ("embedding", "final_norm"):
            expected = expected[0]
        assert np.shape(actual) == expected.shape, name
        np.testing.assert_allclose(actual, expected, rtol=0, atol=TOLERANCE, err_msg=name)
    assert largest_error(toy, logits) < TOLERANCE


def test_untied_head_changes_the_logits(toy, weights):
    logits, _ = run(toy, weights, tied=False)
    np.testing.assert_allclose(logits, toy["untied_logits"], rtol=0, atol=TOLERANCE)
    assert largest_error(toy, logits) > 1.0


@pytest.mark.parametrize("name", ["q", "o"])
def test_transposed_square_projection_is_detected(toy, weights, name):
    key = f"model.layers.0.self_attn.{name}_proj.weight"
    weights[key] = transpose(weights[key])
    assert largest_error(toy, run(toy, weights)[0]) > 0.1


@pytest.mark.parametrize("name", ["q", "k", "v"])
def test_missing_projection_bias_is_detected(toy, weights, name):
    key = f"model.layers.0.self_attn.{name}_proj.bias"
    weights[key] = [0.0] * len(weights[key])
    assert largest_error(toy, run(toy, weights)[0]) > 0.1


def test_swapped_gate_and_up_is_detected(toy, weights):
    gate = "model.layers.0.mlp.gate_proj.weight"
    up = "model.layers.0.mlp.up_proj.weight"
    weights[gate], weights[up] = weights[up], weights[gate]
    assert largest_error(toy, run(toy, weights)[0]) > 0.1


@pytest.mark.parametrize(
    "change",
    [
        {"rotate": rotate_adjacent_pairs},
        {"rotate": lambda x, position, theta: list(x)},
        {"kv_head_for": lambda head, query_heads, kv_heads: head % kv_heads},
        {"visible_end": lambda row: 7},
        {"positions": [0, 1, 2, 3, 0, 1, 2]},
        {"positions": [0, 1, 2, 3, 5, 6, 7]},
    ],
    ids=[
        "adjacent_rotary_pairs",
        "no_rotation",
        "interleaved_kv_groups",
        "future_tokens_visible",
        "positions_restart",
        "positions_skip",
    ],
)
def test_wrong_convention_is_detected(toy, weights, change):
    assert largest_error(toy, run(toy, weights, **change)[0]) > 0.1


def test_uniform_position_offset_does_not_change_the_logits(toy, weights):
    logits, _ = run(toy, weights, positions=range(100, 107))
    assert largest_error(toy, logits) < TOLERANCE
