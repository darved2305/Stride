import dataclasses
import gc
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from stride import _native
from stride.config import ModelSpec
from stride.loading import assemble_weights, expected_shapes, widen_bf16
from stride.runtime import BackendError, open_backend
from stride.settings import GpuSettings, SettingsError

pytestmark = pytest.mark.skipif(
    not hasattr(_native, "MetalModel"), reason="this build does not include Metal"
)

MAX_FP16_NORMALIZED_RMS = 0.01
MAX_FP32_NORMALIZED_RMS = 2e-4
IDS = [5, 61, 0, 17, 17, 42, 3, 8, 8, 30]


def random_model(spec, seed=0):
    generator = np.random.default_rng(seed)
    tensors = {
        name: (generator.normal(0, 0.3, shape) + name.endswith("norm.weight")).astype(np.float32)
        for name, shape in expected_shapes(spec).items()
    }
    return assemble_weights(spec, tensors)


@pytest.fixture(params=["metal", "metal-fp32"])
def precision(request):
    return request.param


@pytest.fixture
def backend(precision, toy_spec, toy_weights):
    return open_backend(precision, toy_spec, toy_weights)


def assert_close(actual, expected, precision):
    if precision == "metal-fp32":
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        return
    normalized_rms = np.sqrt(np.mean((actual - expected) ** 2) / np.mean(expected**2))
    assert normalized_rms <= MAX_FP16_NORMALIZED_RMS


def test_fp32_activations_match_the_oracle(toy, toy_spec, toy_weights):
    backend = open_backend("metal-fp32", toy_spec, toy_weights)
    recorded = defaultdict(list)
    logits = backend.model.forward(
        toy["ids"],
        backend.create_cache(len(toy["ids"])),
        lambda name, activation: recorded[name].append(activation),
    )
    np.testing.assert_allclose(logits, toy["tied_logits"][-1], rtol=1e-4, atol=1e-5)
    for name in ("q_rotated", "k_rotated", "v", "attention_output", "mlp_output", "layer_output"):
        expected = toy[f"activation.{name}"]
        if expected.ndim == 4:
            layers, heads, rows, width = expected.shape
            expected = expected.transpose(0, 2, 1, 3).reshape(layers, rows, heads * width)
        np.testing.assert_allclose(recorded[name], expected, rtol=1e-4, atol=1e-5, err_msg=name)


@pytest.mark.parametrize("chunks", [[10], [1] * 10, [3, 1, 6], [2, 8]])
def test_chunks_match_the_numpy_reference(toy_spec, toy_weights, backend, precision, chunks):
    reference = open_backend("numpy", toy_spec, toy_weights)
    cache, reference_cache = backend.create_cache(10), reference.create_cache(10)
    position = 0
    for rows in chunks:
        ids = IDS[position : position + rows]
        position += rows
        expected = reference.forward(ids, reference_cache)
        assert_close(backend.forward(ids, cache), expected, precision)
        assert cache.committed_tokens == position


@pytest.mark.parametrize(
    "settings",
    [
        GpuSettings(prompt_rows_per_submission=1),
        GpuSettings(prompt_rows_per_submission=7),
        GpuSettings(attention_score_bytes=1),
        GpuSettings(attention_score_bytes=40_000),
        GpuSettings(decode_threads_per_head=1),
        GpuSettings(decode_threads_per_head=1 << 20),
    ],
)
@pytest.mark.parametrize(
    ("query_heads", "kv_heads", "width"), [(6, 2, 4), (5, 1, 8), (3, 3, 64), (2, 1, 132)]
)
def test_any_tuning_and_head_layout_matches_the_reference(settings, query_heads, kv_heads, width):
    spec = ModelSpec(
        layers=2,
        channels=query_heads * width,
        intermediate_channels=37,
        query_heads=query_heads,
        kv_heads=kv_heads,
        vocabulary_rows=45,
        max_positions=200,
        norm_epsilon=1e-6,
        rope_base=10000.0,
        stop_ids=(),
    )
    weights = random_model(spec)
    ids = np.random.default_rng(1).integers(0, 45, 70)
    reference = open_backend("numpy", spec, weights)
    backend = open_backend("metal-fp32", spec, weights, settings)
    cache, reference_cache = backend.create_cache(80), reference.create_cache(80)
    for part in (ids[:66], ids[66:67], ids[67:]):
        actual = backend.forward(part, cache)
        expected = reference.forward(part, reference_cache)
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)


def test_head_width_without_whole_vectors_is_rejected(toy_spec):
    spec = dataclasses.replace(toy_spec, channels=24, query_heads=4, kv_heads=2)
    with pytest.raises(ValueError, match="divisible by 4"):
        open_backend("metal", spec, random_model(spec))


def test_weight_outside_half_range_is_rejected(toy_spec, toy_weights):
    final_norm = toy_weights.final_norm.copy()
    final_norm[0] = 70000
    with pytest.raises(ValueError, match="too large"):
        open_backend("metal", toy_spec, dataclasses.replace(toy_weights, final_norm=final_norm))


def test_memory_budget_is_enforced(toy_spec, toy_weights):
    with pytest.raises((BackendError, MemoryError)):
        open_backend("metal", toy_spec, toy_weights, GpuSettings(working_set_fraction=1e-9))


@pytest.mark.parametrize("ids", [[], [-1], [64], [0] * 11])
def test_invalid_ids_leave_the_cache_unchanged(backend, ids):
    cache = backend.create_cache(10)
    backend.forward([1], cache)
    with pytest.raises(ValueError):
        backend.forward(ids, cache)
    assert cache.committed_tokens == 1


def test_cache_from_another_model_is_rejected(toy_spec, toy_weights, backend):
    other = open_backend("metal", toy_spec, toy_weights)
    with pytest.raises(ValueError, match="different model"):
        backend.forward([1], other.create_cache(4))


def test_cache_keeps_its_model_alive(toy_spec, toy_weights):
    backend = open_backend("metal", toy_spec, toy_weights)
    model, cache = backend.model, backend.create_cache(4)
    del backend, model
    gc.collect()
    assert cache.committed_tokens == 0


def test_failed_recorder_leaves_the_cache_usable(backend, precision):
    cache = backend.create_cache(10)
    backend.forward(IDS[:4], cache)

    def fail(name, activation):
        if name == "mlp_output":
            raise KeyError("injected")

    with pytest.raises(KeyError, match="injected"):
        backend.model.forward(np.array([60, 60]), cache, fail)
    assert cache.committed_tokens == 4
    expected = backend.forward(IDS, backend.create_cache(10))
    assert_close(backend.forward(IDS[4:], cache), expected, precision)


@pytest.mark.parametrize("rows", [1, 3])
def test_nonfinite_activation_names_the_layer(toy_spec, toy_weights, rows):
    down_weight = toy_weights.layers[1].down_weight.copy()
    down_weight[0, 0] = np.nan
    layers = (
        toy_weights.layers[0],
        dataclasses.replace(toy_weights.layers[1], down_weight=down_weight),
    )
    backend = open_backend("metal-fp32", toy_spec, dataclasses.replace(toy_weights, layers=layers))
    cache = backend.create_cache(4)
    with pytest.raises(FloatingPointError, match="layer 1"):
        backend.forward([1] * rows, cache)
    assert cache.committed_tokens == 0


def test_concurrent_sequences_do_not_mix(backend, precision):
    prompts = [IDS[start:] + IDS[:start] for start in range(6)]
    expected = [backend.forward(prompt, backend.create_cache(10)) for prompt in prompts]

    def stepwise(prompt):
        cache = backend.create_cache(10)
        return [backend.forward([token], cache) for token in prompt][-1]

    with ThreadPoolExecutor(6) as pool:
        for actual, reference in zip(pool.map(stepwise, prompts), expected, strict=True):
            assert_close(actual, reference, precision)


def quantized(weight, group):
    rows, columns = weight.shape
    padded = np.pad(weight, ((0, 0), (0, -columns % group))).reshape(rows, -1, group)
    scales = (np.abs(padded).max(axis=-1, keepdims=True) / 127).astype(np.float16)
    scales = np.where(scales == 0, 1, scales).astype(np.float32)
    codes = np.clip(np.rint(padded / scales), -127, 127)
    return (codes * scales).reshape(rows, -1)[:, :columns].astype(np.float32).copy()


@pytest.mark.parametrize("group", [4, 8, 12, 64, 1000])
def test_int8_matches_explicitly_quantized_weights(toy_spec, toy_weights, group):
    zeroed = toy_weights.layers[0].up_weight.copy()
    zeroed[3] = 0
    layers = (dataclasses.replace(toy_weights.layers[0], up_weight=zeroed), toy_weights.layers[1])
    weights = dataclasses.replace(toy_weights, layers=layers)
    matrices = [field.name for field in dataclasses.fields(layers[0]) if "weight" in field.name]
    expected_weights = dataclasses.replace(
        weights,
        embedding=quantized(weights.embedding, group),
        layers=tuple(
            dataclasses.replace(
                layer, **{name: quantized(getattr(layer, name), group) for name in matrices}
            )
            for layer in layers
        ),
    )
    ids = np.random.default_rng(3).integers(0, 64, 40)
    exact = open_backend("numpy", toy_spec, expected_weights)
    half = open_backend("metal", toy_spec, expected_weights)
    backend = open_backend("metal-int8", toy_spec, weights, GpuSettings(quantized_group=group))

    def normalized_rms(candidate, rows):
        expected = exact.score(ids[:rows], exact.create_cache(40), rows)
        actual = candidate.score(ids[:rows], candidate.create_cache(40), rows)
        return np.sqrt(np.mean((actual - expected) ** 2) / np.mean(expected**2))

    for rows in (1, 2, 8, 9, 40):
        assert normalized_rms(backend, rows) <= 2 * normalized_rms(half, rows), rows


@pytest.mark.parametrize("prompt_tokens", [32, 33, 34, 49, 50])
@pytest.mark.parametrize("direct_rows", [1, 4, 24])
def test_every_final_chunk_size_is_supported(
    toy_spec, toy_weights, precision, prompt_tokens, direct_rows
):
    settings = GpuSettings(prompt_rows_per_submission=32, direct_rows=direct_rows)
    ids = np.random.default_rng(prompt_tokens).integers(0, 64, prompt_tokens)
    backend = open_backend(precision, toy_spec, toy_weights, settings)
    reference = open_backend("numpy", toy_spec, toy_weights)
    actual = backend.score(ids, backend.create_cache(60), prompt_tokens)
    expected = reference.score(ids, reference.create_cache(60), prompt_tokens)
    error = np.sqrt(np.mean((actual - expected) ** 2) / np.mean(expected**2))
    assert error <= MAX_FP16_NORMALIZED_RMS


@pytest.mark.parametrize("precision", ["metal", "metal-fp32", "metal-int8"])
@pytest.mark.parametrize("cutoffs", [(1, 1), (1, 40), (40, 1), (8, 4)])
@pytest.mark.parametrize("paged", [True, False])
def test_short_prompts_match_the_reference_on_every_path(precision, cutoffs, paged):
    spec = ModelSpec(
        layers=2,
        channels=64,
        intermediate_channels=40,
        query_heads=4,
        kv_heads=2,
        vocabulary_rows=50,
        max_positions=100,
        norm_epsilon=1e-6,
        rope_base=10000.0,
        stop_ids=(),
    )
    projection_rows, attention_rows = cutoffs
    settings = GpuSettings(
        direct_projection_rows=projection_rows,
        direct_projection_rows_int8=projection_rows,
        direct_attention_rows=attention_rows,
    )
    weights = random_model(spec)
    backend = open_backend(precision, spec, weights, settings)
    exact = open_backend(precision, spec, weights, GpuSettings(direct_rows=100))
    reference = open_backend("numpy", spec, weights)
    storage = backend.create_storage(10, 16)
    ids = np.random.default_rng(4).integers(0, 50, 80)

    def error(actual, expected):
        return np.sqrt(np.mean((actual - expected) ** 2) / np.mean(expected**2))

    for rows in (2, 4, 5, 8, 9, 15, 16, 17, 24, 25, 33):
        cache = storage.open(80) if paged else backend.create_cache(80)
        exact_cache, reference_cache = exact.create_cache(80), reference.create_cache(80)
        for engine, opened in ((exact, exact_cache), (reference, reference_cache)):
            engine.score(ids[:40], opened, 40)
        backend.forward(ids[:40], cache)
        backend.forward(ids[40 : 40 + rows], cache)
        exact.score(ids[40 : 40 + rows], exact_cache, rows)
        reference.forward(ids[40 : 40 + rows], reference_cache)
        after = reference.forward([7], reference_cache)
        baseline = error(exact.forward([7], exact_cache), after)
        assert error(backend.forward([7], cache), after) <= 1.5 * baseline + 2e-4, rows


@pytest.mark.parametrize("precision", ["metal", "metal-fp32", "metal-int8"])
@pytest.mark.parametrize("paged", [True, False])
def test_scoring_many_rows_is_bitwise_identical_to_single_steps(precision, paged):
    spec = ModelSpec(
        layers=2,
        channels=256,
        intermediate_channels=600,
        query_heads=4,
        kv_heads=2,
        vocabulary_rows=500,
        max_positions=100,
        norm_epsilon=1e-6,
        rope_base=10000.0,
        stop_ids=(),
    )
    backend = open_backend(precision, spec, random_model(spec))
    ids = np.random.default_rng(5).integers(0, 500, 60)
    for rows in (2, 5, 9, 17, backend.identical_rows):
        storage = backend.create_storage(20, 16)
        caches = [storage.open(80) if paged else backend.create_cache(80) for _ in range(2)]
        for cache in caches:
            backend.forward(ids[:30], cache)
        scored = backend.score(ids[30 : 30 + rows], caches[0], rows)
        stepped = np.stack([backend.forward(ids[[30 + row]], caches[1]) for row in range(rows)])
        np.testing.assert_array_equal(scored, stepped)
        np.testing.assert_array_equal(*(backend.forward([3], cache) for cache in caches))


def gated_model(channels=64, intermediate_channels=40):
    spec = ModelSpec(
        layers=2,
        channels=channels,
        intermediate_channels=intermediate_channels,
        query_heads=2,
        kv_heads=1,
        vocabulary_rows=50,
        max_positions=300,
        norm_epsilon=1e-6,
        rope_base=10000.0,
        stop_ids=(),
    )
    return spec, random_model(spec)


@pytest.mark.parametrize("precision", ["metal", "metal-fp32", "metal-int8"])
def test_capable_gpus_fuse_the_gate(precision):
    def fuses(channels=64, **changes):
        backend = open_backend(precision, *gated_model(channels), GpuSettings(**changes))
        return backend.model.fused_gate

    spec, weights = gated_model()
    if not open_backend(precision, spec, weights).model.device_info().matrix_accelerators:
        pytest.skip("this GPU has no matrix accelerators")
    assert fuses() == (precision != "metal-fp32")
    assert not fuses(matrix_accelerators=False)
    assert fuses(channels=192) == (precision != "metal-fp32")
    assert not fuses(channels=80)
    assert fuses(quantized_group=32) == (precision != "metal-fp32")
    assert fuses(quantized_group=20) == (precision == "metal")


@pytest.mark.parametrize("precision", ["metal", "metal-int8"])
@pytest.mark.parametrize("intermediate_channels", [1, 31, 32, 33, 40, 100])
@pytest.mark.parametrize(("channels", "group"), [(64, 32), (64, 128), (192, 96), (320, 128)])
def test_fused_gate_matches_separate_steps(precision, intermediate_channels, channels, group):
    spec, weights = gated_model(channels, intermediate_channels)
    fused, separate = (
        open_backend(
            precision,
            spec,
            weights,
            GpuSettings(direct_gate_rows=rows, quantized_group=group),
        )
        for rows in (1, 10_000)
    )
    if not fused.model.fused_gate:
        pytest.skip("this GPU cannot fuse the gate")
    ids = np.random.default_rng(0).integers(0, 50, 290)
    for rows in (2, 16, 17, 31, 32, 33, 127, 128, 129, 290):
        actual, expected = (
            backend.forward(ids[:rows], backend.create_cache(290)) for backend in (fused, separate)
        )
        error = np.sqrt(np.mean((actual - expected) ** 2) / np.mean(expected**2))
        assert error <= MAX_FP16_NORMALIZED_RMS, rows


@pytest.mark.parametrize(
    "field", ["projection_rows", "projection_rows_int8", "attention_rows", "gate_rows"]
)
def test_direct_cutoffs_must_be_positive(field):
    with pytest.raises(SettingsError, match=f"direct_{field}"):
        GpuSettings(**{f"direct_{field}": 0})


@pytest.mark.parametrize(
    ("query_heads", "kv_heads", "width"), [(14, 2, 64), (4, 2, 8), (2, 1, 16), (3, 3, 24)]
)
@pytest.mark.parametrize(("block_rows", "block_keys"), [(8, 8), (8, 32), (16, 16), (24, 64)])
def test_fused_prompt_attention_matches_the_reference(
    query_heads, kv_heads, width, block_rows, block_keys
):
    spec = ModelSpec(
        layers=2,
        channels=query_heads * width,
        intermediate_channels=40,
        query_heads=query_heads,
        kv_heads=kv_heads,
        vocabulary_rows=50,
        max_positions=300,
        norm_epsilon=1e-6,
        rope_base=10000.0,
        stop_ids=(),
    )
    weights = random_model(spec)
    settings = GpuSettings(
        prompt_rows_per_submission=97,
        direct_rows=4,
        prompt_attention_rows=block_rows,
        prompt_attention_keys=block_keys,
        matrix_accelerators=False,
    )
    backend = open_backend("metal-fp32", spec, weights, settings)
    reference = open_backend("numpy", spec, weights)
    ids = np.random.default_rng(width).integers(0, 50, 260)
    cache, reference_cache = backend.create_cache(260), reference.create_cache(260)
    for part in (ids[:5], ids[5:150], ids[150:151], ids[151:]):
        actual = backend.score(part, cache, len(part))
        expected = reference.score(part, reference_cache, len(part))
        error = np.sqrt(np.mean((actual - expected) ** 2) / np.mean(expected**2))
        assert error <= MAX_FP32_NORMALIZED_RMS


@pytest.mark.parametrize(
    ("query_heads", "kv_heads", "width"), [(14, 2, 64), (3, 3, 32), (4, 1, 96)]
)
@pytest.mark.parametrize("chunks", [(15, 1, 16, 17), (31, 32, 33), (5, 145, 1, 109), (260,)])
def test_accelerated_attention_matches_the_reference(
    precision, query_heads, kv_heads, width, chunks
):
    spec = ModelSpec(
        layers=2,
        channels=query_heads * width,
        intermediate_channels=40,
        query_heads=query_heads,
        kv_heads=kv_heads,
        vocabulary_rows=50,
        max_positions=300,
        norm_epsilon=1e-6,
        rope_base=10000.0,
        stop_ids=(),
    )
    weights = random_model(spec)
    settings = GpuSettings(prompt_rows_per_submission=97, direct_rows=1)
    backend = open_backend(precision, spec, weights, settings)
    portable = open_backend(
        precision, spec, weights, dataclasses.replace(settings, matrix_accelerators=False)
    )
    if not backend.model.device_info().matrix_accelerators:
        pytest.skip("this GPU has no matrix accelerators")
    assert backend.model.accelerated_prompt_attention
    assert not portable.model.accelerated_prompt_attention
    reference = open_backend("numpy", spec, weights)
    ids = np.random.default_rng(width).integers(0, 50, sum(chunks))
    engines = (backend, portable, reference)
    caches = [engine.create_cache(len(ids)) for engine in engines]
    start = 0
    for count in chunks:
        part = ids[start : start + count]
        start += count
        actual, baseline, expected = (
            engine.score(part, cache, count) for engine, cache in zip(engines, caches, strict=True)
        )
        error, baseline_error = (
            np.sqrt(np.mean((logits - expected) ** 2) / np.mean(expected**2))
            for logits in (actual, baseline)
        )
        assert error <= 1.25 * baseline_error + 1e-6


def test_step_timing_describes_the_last_forward(toy_spec, toy_weights):
    backend = open_backend(
        "metal", toy_spec, toy_weights, GpuSettings(prompt_rows_per_submission=4)
    )
    initial = backend.model.last_step
    assert (initial.wall_seconds, initial.gpu_seconds, initial.submissions) == (0, 0, 0)
    cache = backend.create_cache(len(IDS) + 1)
    backend.forward(IDS, cache)
    prompt = backend.model.last_step
    assert prompt.submissions == 3
    backend.forward([7], cache)
    step = backend.model.last_step
    assert step.submissions == 1
    for timing in (prompt, step):
        assert 0 < timing.encode_seconds <= timing.wall_seconds
        assert 0 < timing.gpu_seconds <= timing.gpu_span_seconds <= timing.wall_seconds
    with pytest.raises(ValueError):
        backend.forward([10_000], cache)
    assert backend.model.last_step.submissions == step.submissions


@pytest.mark.parametrize("precision", ["metal", "metal-int8"])
def test_profiling_splits_gpu_time_without_changing_logits(precision, toy_spec, toy_weights):
    backend = open_backend(precision, toy_spec, toy_weights, GpuSettings(direct_rows=2))
    plain = backend.forward(IDS, backend.create_cache(len(IDS)))
    assert backend.model.last_step.stage_gpu_seconds == {}
    backend.model.profiling = True
    profiled = backend.forward(IDS, backend.create_cache(len(IDS)))
    timing = backend.model.last_step
    np.testing.assert_array_equal(profiled, plain)
    assert list(timing.stage_gpu_seconds) == [
        "embedding",
        "query_key_value",
        "attention",
        "attention_projection",
        "feed_forward",
        "head",
    ]
    assert all(seconds > 0 for seconds in timing.stage_gpu_seconds.values())
    assert sum(timing.stage_gpu_seconds.values()) == pytest.approx(timing.gpu_seconds)
    backend.model.profiling = False
    backend.forward(IDS, backend.create_cache(len(IDS)))
    assert backend.model.last_step.stage_gpu_seconds == {}


def test_fused_prompt_attention_is_selected_for_a_qwen_shaped_model():
    spec = ModelSpec(
        layers=1,
        channels=14 * 64,
        intermediate_channels=40,
        query_heads=14,
        kv_heads=2,
        vocabulary_rows=50,
        max_positions=300,
        norm_epsilon=1e-6,
        rope_base=10000.0,
        stop_ids=(),
    )
    backend = open_backend("metal-fp32", spec, random_model(spec))
    assert backend.model.fused_prompt_attention
    oversized = GpuSettings(prompt_attention_keys=1 << 12, matrix_accelerators=False)
    assert not open_backend(
        "metal-fp32", spec, random_model(spec), oversized
    ).model.fused_prompt_attention


def bf16_words(weights):
    def encode(array):
        return (array.view(np.uint32) >> 16).astype(np.uint16)

    layers = tuple(
        dataclasses.replace(
            layer,
            **{
                field.name: encode(getattr(layer, field.name))
                for field in dataclasses.fields(layer)
            },
        )
        for layer in weights.layers
    )
    return dataclasses.replace(
        weights,
        embedding=encode(weights.embedding),
        layers=layers,
        final_norm=encode(weights.final_norm),
    )


def widened(words):
    return dataclasses.replace(
        words,
        embedding=widen_bf16(words.embedding),
        layers=tuple(
            dataclasses.replace(
                layer,
                **{
                    field.name: widen_bf16(getattr(layer, field.name))
                    for field in dataclasses.fields(layer)
                },
            )
            for layer in words.layers
        ),
        final_norm=widen_bf16(words.final_norm),
    )


def test_bf16_words_give_the_same_logits_as_widened_weights(precision, toy_spec, toy_weights):
    words = bf16_words(toy_weights)
    direct = open_backend(precision, toy_spec, words)
    expected = open_backend(precision, toy_spec, widened(words))
    np.testing.assert_array_equal(
        direct.score(IDS, direct.create_cache(len(IDS)), len(IDS)),
        expected.score(IDS, expected.create_cache(len(IDS)), len(IDS)),
    )


@pytest.mark.parametrize("word", [0x7F80, 0x7FC0, 0xFF80], ids=["infinity", "nan", "-infinity"])
@pytest.mark.parametrize("name", ["metal", "metal-int8"])
def test_nonfinite_bf16_weight_is_rejected(toy_spec, toy_weights, name, word):
    words = bf16_words(toy_weights)
    words.embedding[-1, -1] = word
    with pytest.raises(ValueError, match="weight is"):
        open_backend(name, toy_spec, words)


def test_float16_weights_are_rejected(toy_spec, toy_weights):
    final_norm = toy_weights.final_norm.astype(np.float16)
    with pytest.raises(TypeError, match="BF16"):
        open_backend("metal", toy_spec, dataclasses.replace(toy_weights, final_norm=final_norm))


@pytest.mark.parametrize("precision", ["metal", "metal-int8"])
@pytest.mark.parametrize("pairs", [16, 32])
def test_rotary_projections_match_separate_steps(precision, pairs):
    spec, weights = gated_model(channels=256)
    settings = GpuSettings(rotary_pairs=pairs)
    fused = open_backend(precision, spec, weights, settings)
    if not fused.model.device_info().matrix_accelerators:
        pytest.skip("this GPU has no matrix accelerators")
    assert fused.model.rotary_prompt and fused.model.rotary_decode
    plain = open_backend(
        precision,
        spec,
        weights,
        dataclasses.replace(settings, rotary_prompt=False, rotary_decode=False),
    )
    assert not plain.model.rotary_prompt and not plain.model.rotary_decode
    ids = np.random.default_rng(8).integers(0, spec.vocabulary_rows, 160)
    caches = [engine.create_cache(len(ids)) for engine in (plain, fused)]
    start = 0
    for rows in (1, 32, 65, 1, 61):
        results = []
        for engine, cache in zip((plain, fused), caches, strict=True):
            recorded = defaultdict(list)
            logits = engine.model.forward(
                ids[start : start + rows],
                cache,
                lambda name, array, recorded=recorded: recorded[name].append(array),
            )
            results.append((recorded["q_rotated"], recorded["k_rotated"], logits))
        for reference, actual in zip(*results, strict=True):
            np.testing.assert_array_equal(reference, actual)
        start += rows


@pytest.mark.parametrize(
    ("precision", "channels", "group"),
    [("metal-fp32", 128, 128), ("metal", 80, 128), ("metal-int8", 128, 20)],
)
def test_rotary_projections_fall_back(precision, channels, group):
    backend = open_backend(precision, *gated_model(channels), GpuSettings(quantized_group=group))
    assert not backend.model.rotary_prompt and not backend.model.rotary_decode


def split_model():
    spec = ModelSpec(
        layers=2,
        channels=64,
        intermediate_channels=40,
        query_heads=4,
        kv_heads=2,
        vocabulary_rows=50,
        max_positions=300,
        norm_epsilon=1e-6,
        rope_base=10000.0,
        stop_ids=(),
    )
    return spec, random_model(spec, seed=6)


def normalized_rms(actual, expected):
    return np.sqrt(np.mean((actual - expected) ** 2) / np.mean(expected**2))


@pytest.mark.parametrize("precision", ["metal", "metal-fp32", "metal-int8"])
@pytest.mark.parametrize("paged", [True, False])
@pytest.mark.parametrize(("keys", "splits"), [(4, 3), (16, 32), (7, 5), (1, 300)])
def test_split_decode_attention_matches_one_pass(precision, paged, keys, splits):
    spec, weights = split_model()
    whole = open_backend(precision, spec, weights, GpuSettings(decode_split_keys=1 << 20))
    split = open_backend(
        precision, spec, weights, GpuSettings(decode_split_keys=keys, decode_splits=splits)
    )
    reference = open_backend("numpy", spec, weights)
    ids = np.random.default_rng(9).integers(0, 50, 260)
    storage = split.create_storage(20, 16)
    caches = [
        whole.create_cache(260),
        storage.open(260) if paged else split.create_cache(260),
        reference.create_cache(260),
    ]
    limit = MAX_FP32_NORMALIZED_RMS if precision == "metal-fp32" else MAX_FP16_NORMALIZED_RMS
    start = 0
    for rows in (200, 1, 1, 3, 1, 4, 1):
        chunk = ids[start : start + rows]
        expected, actual, exact = (
            engine.forward(chunk, cache)
            for engine, cache in zip((whole, split, reference), caches, strict=True)
        )
        closeness = limit / 10 if precision == "metal-fp32" else limit / 2
        assert normalized_rms(actual, expected) <= closeness, (rows, start)
        baseline = normalized_rms(expected, exact)
        assert normalized_rms(actual, exact) <= 1.05 * baseline + limit / 10, (rows, start)
        start += rows


@pytest.mark.parametrize("precision", ["metal", "metal-fp32", "metal-int8"])
@pytest.mark.parametrize("paged", [True, False])
@pytest.mark.parametrize("cached", [5, 45])
def test_split_decode_attention_scores_rows_like_single_steps(precision, paged, cached):
    spec, weights = split_model()
    backend = open_backend(
        precision, spec, weights, GpuSettings(decode_split_keys=8, decode_splits=6)
    )
    ids = np.random.default_rng(10).integers(0, 50, 120)
    for rows in (2, 5, backend.identical_rows):
        storage = backend.create_storage(20, 16)
        caches = [storage.open(140) if paged else backend.create_cache(140) for _ in range(2)]
        for cache in caches:
            backend.forward(ids[:cached], cache)
        scored = backend.score(ids[cached : cached + rows], caches[0], rows)
        stepped = np.stack([backend.forward(ids[[cached + row]], caches[1]) for row in range(rows)])
        np.testing.assert_array_equal(scored, stepped)
        np.testing.assert_array_equal(*(backend.forward([3], cache) for cache in caches))
