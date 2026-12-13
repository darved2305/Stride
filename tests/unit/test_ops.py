import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from stride.reference import ops
from tests.unit import scalar_decoder

dimensions = st.integers(1, 9)
seeds = st.integers(0, 2**32 - 1)


def assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


@given(rows=dimensions, inputs=dimensions, outputs=dimensions, seed=seeds, strided=st.booleans())
def test_projection_matches_scalar_loops(rows, inputs, outputs, seed, strided):
    generator = np.random.default_rng(seed)
    x = generator.normal(size=(rows, inputs)).astype(np.float32)
    weight = generator.normal(size=(outputs, inputs)).astype(np.float32)
    bias = generator.normal(size=outputs).astype(np.float32)
    if strided:
        x = np.repeat(x, 2, axis=1)[:, ::2]
        weight = np.asfortranarray(weight)
    expected = [scalar_decoder.matvec(weight.tolist(), row, bias.tolist()) for row in x.tolist()]
    actual = ops.project(x, weight, bias)
    assert actual.dtype == np.float32
    assert_close(actual, expected)


@pytest.mark.parametrize(
    ("x_shape", "weight_shape", "bias_shape"),
    [((2, 3), (4, 5), None), ((3,), (4, 3), None), ((0, 3), (4, 3), None), ((2, 3), (4, 3), (3,))],
)
def test_projection_rejects_incompatible_shapes(x_shape, weight_shape, bias_shape):
    bias = None if bias_shape is None else np.zeros(bias_shape, np.float32)
    with pytest.raises(ValueError):
        ops.project(np.zeros(x_shape, np.float32), np.zeros(weight_shape, np.float32), bias)


def test_mixed_precision_is_rejected():
    with pytest.raises(TypeError):
        ops.project(np.zeros((1, 2), np.float32), np.zeros((3, 2), np.float64))


def test_embedding_gathers_repeated_rows_without_aliasing():
    table = np.arange(12, dtype=np.float32).reshape(4, 3)
    gathered = ops.embed(table, np.array([3, 0, 3]))
    np.testing.assert_array_equal(gathered, [[9, 10, 11], [0, 1, 2], [9, 10, 11]])
    gathered[:] = 0
    assert table[3, 0] == 9


@pytest.mark.parametrize("ids", [[-1], [4], [], [[0]], [0.5]])
def test_embedding_rejects_invalid_ids(ids):
    with pytest.raises(ValueError):
        ops.embed(np.zeros((4, 3), np.float32), np.array(ids))


@given(rows=dimensions, channels=dimensions, seed=seeds, exponent=st.integers(-12, 12))
def test_rms_norm_matches_scalar_loops(rows, channels, seed, exponent):
    generator = np.random.default_rng(seed)
    x = (generator.normal(size=(rows, channels)) * 10.0**exponent).astype(np.float32)
    gain = generator.uniform(0.5, 2, channels).astype(np.float32)
    original = x.copy()
    expected = [scalar_decoder.rms_norm(row, gain.tolist(), 1e-6) for row in x.tolist()]
    assert_close(ops.rms_norm(x, gain, 1e-6), expected)
    np.testing.assert_array_equal(x, original)


def test_rms_norm_of_a_zero_row_is_zero():
    x = np.array([[0, 0], [3, 4]], np.float32)
    normalized = ops.rms_norm(x, np.ones(2, np.float32), 1e-6)
    assert normalized[0].tolist() == [0, 0]
    assert_close(normalized[1], np.array([3, 4]) / math.sqrt(12.5))


def test_silu_is_stable_at_extremes():
    x = np.array([-1e30, -200, -1, 0, 1, 200, 1e30], np.float32)
    with np.errstate(over="raise", invalid="raise"):
        result = ops.silu(x)
    assert result.dtype == np.float32
    assert_close(result, [0, 0, -0.26894142, 0, 0.73105858, 200, 1e30])


@given(st.floats(-50, 50))
def test_silu_matches_scalar(x):
    assert_close(ops.silu(np.array([x], np.float64)), [scalar_decoder.silu(x)])


@pytest.mark.parametrize("position", [0, 1, 15, 16, 17, 32767])
def test_rotation_matches_scalar(position):
    heads = np.random.default_rng(1).normal(size=(2, 1, 8)).astype(np.float32)
    phases = ops.rotary_phases(np.array([position]), 8, 1e6, np.float32)
    rotated = ops.rotate(heads, *phases)
    expected = [
        [scalar_decoder.rotate_split_half(head[0], position, 1e6)] for head in heads.tolist()
    ]
    assert_close(rotated, expected)
    assert_close(np.linalg.norm(rotated, axis=-1), np.linalg.norm(heads, axis=-1))
    assert_close(ops.rotate(rotated, phases[0], -phases[1]), heads)
    if position == 0:
        np.testing.assert_array_equal(rotated, heads)


def test_rotated_dot_product_depends_only_on_distance():
    generator = np.random.default_rng(2)
    q, k = generator.normal(size=(2, 1, 1, 64))

    def dot(q_position, k_position):
        rotated_q = ops.rotate(q, *ops.rotary_phases(np.array([q_position]), 64, 1e6, np.float64))
        rotated_k = ops.rotate(k, *ops.rotary_phases(np.array([k_position]), 64, 1e6, np.float64))
        return float(np.sum(rotated_q * rotated_k))

    assert dot(20, 4) == pytest.approx(dot(1016, 1000), rel=1e-10)
    assert dot(20, 4) != pytest.approx(dot(20, 5), rel=1e-3)


def test_heads_split_and_join():
    x = np.arange(24, dtype=np.float32).reshape(2, 12)
    heads = ops.split_heads(x, 3)
    assert heads.shape == (3, 2, 4)
    assert heads[1, 0].tolist() == [4, 5, 6, 7]
    np.testing.assert_array_equal(ops.join_heads(heads), x)
