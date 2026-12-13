import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from stride.reference.attention import causal_visibility, grouped_query_attention
from tests.unit import scalar_decoder


def scalar_attention(q, k, v, visible):
    query_heads, rows, head_width = q.shape
    kv_heads = len(k)
    output = np.zeros_like(q)
    for head in range(query_heads):
        group = scalar_decoder.contiguous_kv_head(head, query_heads, kv_heads)
        for row in range(rows):
            keys = np.flatnonzero(visible[row])
            scores = [float(q[head, row] @ k[group, key]) / math.sqrt(head_width) for key in keys]
            for probability, key in zip(scalar_decoder.softmax(scores), keys, strict=True):
                output[head, row] += probability * v[group, key]
    return output


def random_heads(generator, *shapes, scale=1.0):
    return [generator.normal(scale=scale, size=shape) for shape in shapes]


@pytest.mark.parametrize(("query_heads", "kv_heads"), [(4, 4), (4, 1), (4, 2), (14, 2)])
@pytest.mark.parametrize("cached_tokens", [0, 5])
def test_grouping_matches_scalar_loops(query_heads, kv_heads, cached_tokens):
    generator = np.random.default_rng(3)
    key_rows = cached_tokens + 3
    q, k, v = random_heads(
        generator, (query_heads, 3, 6), (kv_heads, key_rows, 6), (kv_heads, key_rows, 6)
    )
    visible = causal_visibility(cached_tokens, 3)
    expected = scalar_attention(q, k, v, visible)
    np.testing.assert_allclose(
        grouped_query_attention(q, k, v, visible), expected, rtol=1e-12, atol=1e-14
    )
    narrow = grouped_query_attention(*(a.astype(np.float32) for a in (q, k, v)), visible)
    assert narrow.dtype == np.float32
    np.testing.assert_allclose(narrow, expected, rtol=1e-4, atol=1e-5)
    repeats = query_heads // kv_heads
    repeated = grouped_query_attention(
        q, np.repeat(k, repeats, axis=0), np.repeat(v, repeats, axis=0), visible
    )
    np.testing.assert_allclose(repeated, expected, rtol=1e-12, atol=1e-14)


def test_causal_visibility_after_cached_tokens():
    assert causal_visibility(2, 3).astype(int).tolist() == [
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1],
    ]


def test_future_rows_cannot_influence_earlier_rows():
    q, k, v = random_heads(np.random.default_rng(4), (2, 5, 4), (1, 5, 4), (1, 5, 4))
    visible = causal_visibility(0, 5)
    before = grouped_query_attention(q, k, v, visible)
    k[:, 3:], v[:, 3:] = 1e6, -1e6
    after = grouped_query_attention(q, k, v, visible)
    np.testing.assert_array_equal(before[:, :3], after[:, :3])
    assert not np.array_equal(before[:, 3:], after[:, 3:])


def test_separate_sequences_do_not_mix():
    generator = np.random.default_rng(5)
    q, k, v = random_heads(generator, (2, 5, 4), (1, 5, 4), (1, 5, 4))
    visible = np.zeros((5, 5), dtype=bool)
    visible[:2, :2] = causal_visibility(0, 2)
    visible[2:, 2:] = causal_visibility(0, 3)
    packed = grouped_query_attention(q, k, v, visible)
    first = grouped_query_attention(q[:, :2], k[:, :2], v[:, :2], causal_visibility(0, 2))
    second = grouped_query_attention(q[:, 2:], k[:, 2:], v[:, 2:], causal_visibility(0, 3))
    np.testing.assert_allclose(packed, np.concatenate((first, second), axis=1), rtol=1e-12)


def test_extreme_scores_stay_finite():
    q = np.full((1, 1, 1), 1e4, np.float32)
    k = np.array([[[0.1], [0.1001], [-1]]], np.float32)
    v = np.array([[[2], [6], [100]]], np.float32)
    output = grouped_query_attention(q, k, v, np.ones((1, 3), dtype=bool))
    assert output.item() == pytest.approx(4.9242343, abs=2e-3)


def test_row_without_visible_keys_is_rejected():
    q, k, v = (np.ones((1, 2, 2), np.float32) for _ in range(3))
    with pytest.raises(ValueError, match="at least one key"):
        grouped_query_attention(q, k, v, np.array([[True, False], [False, False]]))


def online_attention(scores, values, boundaries):
    largest, normalizer, weighted = -math.inf, 0.0, 0.0
    for start, end in zip([0, *boundaries], [*boundaries, len(scores)], strict=True):
        if start == end:
            continue
        merged = max(largest, scores[start:end].max())
        rescale = math.exp(largest - merged)
        weights = np.exp(scores[start:end] - merged)
        normalizer = rescale * normalizer + weights.sum()
        weighted = rescale * weighted + weights @ values[start:end]
        largest = merged
    return weighted / normalizer


@given(
    length=st.integers(1, 40),
    cuts=st.lists(st.integers(0, 40), max_size=6),
    seed=st.integers(0, 2**32 - 1),
    scale=st.sampled_from([0.1, 1.0, 100.0]),
)
def test_tiled_softmax_matches_dense(length, cuts, seed, scale):
    generator = np.random.default_rng(seed)
    scores, values = generator.normal(scale=scale, size=(2, length))
    boundaries = sorted(min(cut, length) for cut in [0, *cuts])
    dense = np.dot(scalar_decoder.softmax(scores.tolist()), values)
    tiled = online_attention(scores, values, boundaries)
    assert tiled == pytest.approx(dense, rel=1e-10, abs=1e-10)
