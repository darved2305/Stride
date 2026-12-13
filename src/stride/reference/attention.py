import numpy as np

from stride.reference.ops import require_matching_dtypes


def causal_visibility(cached_tokens: int, rows: int) -> np.ndarray:
    key_positions = np.arange(cached_tokens + rows)
    query_positions = np.arange(cached_tokens, cached_tokens + rows)
    return key_positions <= query_positions[:, None]


def grouped_query_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, visible: np.ndarray
) -> np.ndarray:
    query_heads, rows, head_width = q.shape
    kv_heads, key_rows, _ = k.shape
    if query_heads % kv_heads or k.shape != v.shape or k.shape[2] != head_width:
        raise ValueError(f"incompatible attention shapes {q.shape}, {k.shape}, {v.shape}")
    if visible.shape != (rows, key_rows) or visible.dtype != np.bool_:
        raise ValueError(f"visibility must be a boolean array of shape {(rows, key_rows)}")
    if not visible.any(axis=1).all():
        raise ValueError("every query row must see at least one key")
    require_matching_dtypes(q, k, v)

    heads_per_group = query_heads // kv_heads
    grouped_q = q.reshape(kv_heads, heads_per_group * rows, head_width)
    scores = grouped_q @ k.transpose(0, 2, 1)
    scores /= np.sqrt(head_width, dtype=scores.dtype)

    by_head = scores.reshape(kv_heads, heads_per_group, rows, key_rows)
    np.copyto(by_head, -np.inf, where=~visible)
    scores -= scores.max(axis=-1, keepdims=True)
    np.exp(scores, out=scores)
    scores /= scores.sum(axis=-1, keepdims=True)
    return (scores @ v).reshape(query_heads, rows, head_width)
