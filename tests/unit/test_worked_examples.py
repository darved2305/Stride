import math

import numpy as np
import pytest

from tests.unit import scalar_decoder

LAYERS = 24
CHANNELS = 896
INTERMEDIATE = 4864
QUERY_HEADS = 14
KV_HEADS = 2
HEAD_WIDTH = 64
KV_WIDTH = KV_HEADS * HEAD_WIDTH
VOCABULARY_ROWS = 151936


def test_head_geometry():
    assert CHANNELS == QUERY_HEADS * HEAD_WIDTH
    groups = [
        scalar_decoder.contiguous_kv_head(head, QUERY_HEADS, KV_HEADS)
        for head in range(QUERY_HEADS)
    ]
    assert groups == [0] * 7 + [1] * 7


def test_contiguous_element_offset_and_axis_swap():
    tensor = np.arange(24).reshape(2, 3, 4)
    element_strides = [stride // tensor.itemsize for stride in tensor.strides]
    assert element_strides == [12, 4, 1]
    assert sum(i * s for i, s in zip((1, 2, 3), element_strides, strict=True)) == 23
    swapped = tensor.swapaxes(1, 2)
    assert swapped.shape == (2, 4, 3)
    assert [stride // swapped.itemsize for stride in swapped.strides] == [12, 1, 4]
    assert np.shares_memory(swapped, tensor)


def test_parameter_count():
    attention = 2 * CHANNELS * CHANNELS + 2 * CHANNELS * KV_WIDTH
    feed_forward = 3 * CHANNELS * INTERMEDIATE
    block_matrices = LAYERS * (attention + feed_forward)
    embedding = VOCABULARY_ROWS * CHANNELS
    gains_and_biases = LAYERS * (3 * CHANNELS + 2 * KV_WIDTH) + CHANNELS
    assert block_matrices == 357_826_560
    assert embedding == 136_134_656
    assert gains_and_biases == 71_552
    assert block_matrices + embedding + gains_and_biases == 494_032_768


def test_kv_bytes():
    elements_per_token = 2 * LAYERS * KV_HEADS * HEAD_WIDTH
    assert elements_per_token * 2 == 12 * 1024
    assert elements_per_token * 4 * 2048 == 48 * 1024 * 1024


@pytest.mark.parametrize(("cached", "rows"), [(0, 1), (0, 7), (5, 1), (16, 9)])
def test_causal_visible_pairs(cached, rows):
    visible = sum(key <= cached + query for query in range(rows) for key in range(cached + rows))
    assert visible == cached * rows + rows * (rows + 1) // 2


def test_matvec_example():
    assert scalar_decoder.matvec([[3.0, 4.0], [-1.0, 2.0]], [1.0, 2.0]) == [11.0, 3.0]


def test_rms_norm_example():
    result = scalar_decoder.rms_norm([3.0, 4.0], [1.0, 1.0], 1e-6)
    np.testing.assert_allclose(result, np.array([3.0, 4.0]) / math.sqrt(12.5 + 1e-6), rtol=1e-15)


def test_split_half_rotation():
    assert scalar_decoder.rotate_split_half([1.0, 2.0, 3.0, 4.0], 0, 10000.0) == [
        1.0,
        2.0,
        3.0,
        4.0,
    ]
    quarter_turn = scalar_decoder.rotate_split_half([1.0, 0.0], math.pi / 2, 10000.0)
    np.testing.assert_allclose(quarter_turn, [0.0, 1.0], atol=1e-15)
    x = [0.3, -1.2, 2.5, 0.7]
    rotated = scalar_decoder.rotate_split_half(x, 32767, 1_000_000.0)
    assert math.isclose(math.hypot(*rotated), math.hypot(*x), rel_tol=1e-14)
    np.testing.assert_allclose(
        scalar_decoder.rotate_split_half(rotated, -32767, 1_000_000.0), x, rtol=1e-12
    )


def test_softmax_survives_large_scores():
    probabilities = scalar_decoder.softmax([1000.0, 1001.0])
    np.testing.assert_allclose(probabilities, [0.26894142, 0.73105858], atol=1e-8)
    assert probabilities[0] * 2 + probabilities[1] * 6 == pytest.approx(4.9242343, abs=1e-7)


def online_softmax(tiles):
    largest, normalizer, weighted = -math.inf, 0.0, 0.0
    for scores, values in tiles:
        if not scores:
            continue
        merged = max(largest, *scores)
        rescale = math.exp(largest - merged)
        weights = [math.exp(score - merged) for score in scores]
        normalizer = rescale * normalizer + sum(weights)
        weighted = rescale * weighted + sum(
            weight * value for weight, value in zip(weights, values, strict=True)
        )
        largest = merged
    return weighted / normalizer


@pytest.mark.parametrize(
    "tiles",
    [
        [([1000.0], [2.0]), ([1001.0], [6.0])],
        [([1001.0], [6.0]), ([1000.0], [2.0])],
        [([], []), ([1000.0, 1001.0], [2.0, 6.0])],
    ],
)
def test_online_softmax_matches_dense(tiles):
    assert online_softmax(tiles) == pytest.approx(4.9242343, abs=1e-7)
