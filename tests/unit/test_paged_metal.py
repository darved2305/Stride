import gc

import numpy as np
import pytest

from stride import _native
from stride.config import ModelSpec
from stride.loading import assemble_weights, expected_shapes
from stride.runtime import open_backend
from stride.settings import GpuSettings

pytestmark = pytest.mark.skipif(
    not hasattr(_native, "MetalModel"), reason="this build does not include Metal"
)

MAX_FP32_NORMALIZED_RMS = 2e-4
PRECISIONS = ("metal", "metal-fp32", "metal-int8")
PAGE_SIZES = (1, 4, 8, 16, 32)
SETTINGS = {
    "accelerated": GpuSettings(prompt_rows_per_submission=97, direct_rows=1),
    "portable": GpuSettings(
        prompt_rows_per_submission=97, direct_rows=1, matrix_accelerators=False
    ),
    "direct": GpuSettings(prompt_rows_per_submission=97, direct_rows=300),
}


def make_spec(query_heads=4, kv_heads=2, width=32):
    return ModelSpec(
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


def make_backend(precision, settings, spec):
    generator = np.random.default_rng(0)
    tensors = {
        name: (generator.normal(0, 0.3, shape) + name.endswith("norm.weight")).astype(np.float32)
        for name, shape in expected_shapes(spec).items()
    }
    return open_backend(precision, spec, assemble_weights(spec, tensors), settings)


def fragmented_cache(backend, storage, tokens, page_tokens):
    generator = np.random.default_rng(page_tokens)
    fillers = [storage.open(page_tokens) for _ in range(storage.usage().capacity_pages)]
    for index in range(len(fillers)):
        backend.forward(generator.integers(0, 50, page_tokens), fillers[index])
    for index in generator.permutation(len(fillers)):
        fillers[index] = None
    gc.collect()
    assert storage.usage().free_pages == storage.usage().capacity_pages
    return storage.open(tokens)


@pytest.mark.parametrize("path", SETTINGS)
@pytest.mark.parametrize("page_tokens", PAGE_SIZES)
@pytest.mark.parametrize("precision", PRECISIONS)
def test_paged_logits_equal_contiguous_logits(precision, page_tokens, path):
    backend = make_backend(precision, SETTINGS[path], make_spec())
    if path == "accelerated" and not backend.model.accelerated_prompt_attention:
        pytest.skip("this GPU has no matrix accelerators")
    ids = np.random.default_rng(1).integers(0, 50, 260)
    storage = backend.model.create_paged_storage(288 // page_tokens, page_tokens)
    paged = fragmented_cache(backend, storage, 260, page_tokens)
    contiguous = backend.create_cache(260)
    start = 0
    for count in (5, 1, 33, 120, 1, 100):
        part = ids[start : start + count]
        start += count
        np.testing.assert_array_equal(
            backend.score(part, paged, count), backend.score(part, contiguous, count)
        )
        assert paged.committed_tokens == start
    paged.truncate(70)
    contiguous.truncate(70)
    np.testing.assert_array_equal(
        backend.score(ids[:40], paged, 40), backend.score(ids[:40], contiguous, 40)
    )


def test_head_width_without_matrix_tiles_uses_direct_attention():
    spec = make_spec(width=4)
    backend = make_backend("metal-fp32", SETTINGS["accelerated"], spec)
    assert not backend.model.fused_prompt_attention
    ids = np.random.default_rng(1).integers(0, 50, 60)
    paged = fragmented_cache(backend, backend.model.create_paged_storage(5, 16), 60, 16)
    reference = make_backend("numpy", GpuSettings(), spec)
    expected = reference.score(ids, reference.create_cache(60), 60)
    error = backend.score(ids, paged, 60) - expected
    assert np.sqrt(np.mean(error**2) / np.mean(expected**2)) <= MAX_FP32_NORMALIZED_RMS


def test_interleaved_sequences_do_not_mix():
    backend = make_backend("metal-fp32", GpuSettings(), make_spec())
    storage = backend.model.create_paged_storage(12, 16)
    prompts = np.random.default_rng(2).integers(0, 50, (4, 40))
    paged = [storage.open(48) for _ in prompts]
    contiguous = [backend.create_cache(48) for _ in prompts]
    assert storage.open(1) is None
    for start in range(0, 40, 8):
        for ids, *caches in zip(prompts, paged, contiguous, strict=True):
            first, second = (backend.forward(ids[start : start + 8], cache) for cache in caches)
            np.testing.assert_array_equal(first, second)


def test_failed_step_leaves_the_sequence_usable():
    backend = make_backend("metal-fp32", GpuSettings(), make_spec())
    storage = backend.model.create_paged_storage(4, 8)
    paged, contiguous = storage.open(32), backend.create_cache(32)
    ids = np.random.default_rng(3).integers(0, 50, 32)
    for cache in (paged, contiguous):
        backend.forward(ids[:6], cache)

    def fail(name, activation):
        assert storage.usage().held_pages == 3
        if name == "layer_output":
            raise RuntimeError("injected")

    with pytest.raises(RuntimeError, match="injected"):
        backend.model.forward(ids[:12][::-1].copy(), paged, fail)
    assert paged.committed_tokens == 6
    np.testing.assert_array_equal(
        backend.score(ids[6:], paged, 26), backend.score(ids[6:], contiguous, 26)
    )


@pytest.mark.parametrize("precision", ["metal", "metal-fp32"])
def test_released_pages_are_wiped_without_touching_live_pages(precision):
    backend = make_backend(precision, GpuSettings(), make_spec())
    storage = backend.model.create_paged_storage(6, 8)

    def written_bytes():
        return np.count_nonzero(np.frombuffer(storage.contents(), np.uint8) != 0xFF)

    assert written_bytes() == 0
    ids = np.random.default_rng(5).integers(0, 50, 24)
    first, live = storage.open(16), storage.open(24)
    contiguous = backend.create_cache(24)
    backend.forward(ids[:8], live)
    backend.forward(ids[:8], contiguous)
    live_bytes = written_bytes()
    backend.forward(ids[:16], first)
    assert written_bytes() > 2 * live_bytes
    del first
    gc.collect()
    assert written_bytes() == live_bytes
    np.testing.assert_array_equal(
        backend.score(ids[8:], live, 16), backend.score(ids[8:], contiguous, 16)
    )
    del live
    gc.collect()
    assert written_bytes() == 0
    assert storage.usage().free_pages == 6


def test_caches_keep_the_storage_and_model_alive():
    backend = make_backend("metal-fp32", GpuSettings(), make_spec())
    ids = np.arange(20)
    expected = backend.forward(ids, backend.create_cache(20))
    model = backend.model
    cache = model.create_paged_storage(2, 16).open(20)
    gc.collect()
    np.testing.assert_array_equal(model.forward(ids, cache), expected)


def test_invalid_storage_and_sequence_sizes_are_rejected():
    model = make_backend("metal-fp32", GpuSettings(), make_spec()).model
    for pages, page_tokens in ((0, 16), (4, 0), (1 << 33, 1)):
        with pytest.raises(ValueError, match="out of range"):
            model.create_paged_storage(pages, page_tokens)
    storage = model.create_paged_storage(40, 8)
    with pytest.raises(ValueError, match="between 1 and 300"):
        storage.open(301)
    other = make_backend("metal-fp32", GpuSettings(), make_spec()).model
    with pytest.raises(ValueError, match="different model"):
        other.forward(np.arange(4), storage.open(8))
