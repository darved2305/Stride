from collections.abc import Callable, Sequence

import numpy as np

from stride.config import ModelSpec
from stride.loading import LayerWeights, ModelWeights
from stride.reference import ops
from stride.reference.attention import causal_visibility, grouped_query_attention
from stride.reference.kv import KeyValueCache

Recorder = Callable[[str, np.ndarray], None]


def ignore_activation(name: str, activation: np.ndarray) -> None:
    pass


def attention_block(
    spec: ModelSpec,
    weights: LayerWeights,
    layer: int,
    x: np.ndarray,
    phases: tuple[np.ndarray, np.ndarray],
    visible: np.ndarray,
    cache: KeyValueCache | None,
    record: Recorder,
) -> np.ndarray:
    q = ops.split_heads(ops.project(x, weights.q_weight, weights.q_bias), spec.query_heads)
    k = ops.split_heads(ops.project(x, weights.k_weight, weights.k_bias), spec.kv_heads)
    v = ops.split_heads(ops.project(x, weights.v_weight, weights.v_bias), spec.kv_heads)
    q = ops.rotate(q, *phases)
    k = ops.rotate(k, *phases)
    record("q_rotated", q)
    record("k_rotated", k)
    record("v", v)
    if cache is not None:
        k, v = cache.append(layer, k, v)
    attended = grouped_query_attention(q, k, v, visible)
    return ops.project(ops.join_heads(attended), weights.o_weight)


def feed_forward(weights: LayerWeights, x: np.ndarray) -> np.ndarray:
    gate = ops.silu(ops.project(x, weights.gate_weight))
    return ops.project(gate * ops.project(x, weights.up_weight), weights.down_weight)


def forward(
    spec: ModelSpec,
    weights: ModelWeights,
    ids: Sequence[int],
    cache: KeyValueCache | None = None,
    record: Recorder = ignore_activation,
) -> np.ndarray:
    return score(spec, weights, ids, 1, cache, record)[0]


def score(
    spec: ModelSpec,
    weights: ModelWeights,
    ids: Sequence[int],
    logit_rows: int,
    cache: KeyValueCache | None = None,
    record: Recorder = ignore_activation,
) -> np.ndarray:
    ids = np.asarray(ids)
    if not 0 < logit_rows <= max(len(ids), 1):
        raise ValueError(f"cannot score {logit_rows} of {len(ids)} rows")
    hidden = ops.embed(weights.embedding, ids)
    rows = len(ids)
    cached_tokens = cache.committed_tokens if cache is not None else 0
    if cached_tokens + rows > spec.max_positions:
        raise ValueError(f"sequence exceeds {spec.max_positions} positions")
    record("embedding", hidden)

    positions = np.arange(cached_tokens, cached_tokens + rows)
    phases = ops.rotary_phases(positions, spec.head_width, spec.rope_base, hidden.dtype)
    visible = causal_visibility(cached_tokens, rows)
    for layer, layer_weights in enumerate(weights.layers):
        normalized = ops.rms_norm(hidden, layer_weights.input_norm, spec.norm_epsilon)
        attention = attention_block(
            spec, layer_weights, layer, normalized, phases, visible, cache, record
        )
        record("attention_output", attention)
        hidden = hidden + attention
        normalized = ops.rms_norm(hidden, layer_weights.post_attention_norm, spec.norm_epsilon)
        mlp = feed_forward(layer_weights, normalized)
        record("mlp_output", mlp)
        hidden = hidden + mlp
        record("layer_output", hidden)
        if not np.isfinite(hidden).all():
            raise FloatingPointError(f"layer {layer} produced a nonfinite activation")

    last_rows = ops.rms_norm(hidden[-logit_rows:], weights.final_norm, spec.norm_epsilon)
    record("final_norm", last_rows)
    logits = ops.project(last_rows, weights.embedding)
    if cache is not None:
        cache.commit(rows)
    return logits
