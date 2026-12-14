import numpy as np
import pytest

from stride import _native
from stride.runtime import BACKENDS, BatchItem, open_backend
from stride.settings import GpuSettings

PROMPTS = [list(range(1, 12)), [5, 61, 0], list(range(40, 63)), [9], [33, 2, 17, 8, 50, 21, 4]]


@pytest.fixture(params=BACKENDS)
def backend(request, toy_spec, toy_weights):
    if request.param.startswith("metal") and not hasattr(_native, "MetalModel"):
        pytest.skip("this build does not include Metal")
    if request.param == "cpu" and not _native.accelerate_available():
        pytest.skip("this build does not include Accelerate")
    return open_backend(request.param, toy_spec, toy_weights)


def assert_close(actual, expected):
    assert actual.shape == expected.shape
    error = np.sqrt(np.mean((actual - expected) ** 2) / np.mean(expected**2))
    assert error <= 0.01


def test_mixed_batch_matches_the_reference(request, backend, toy_spec, toy_weights):
    quantized = "int8" in request.node.callspec.id
    reference = backend if quantized else open_backend("numpy", toy_spec, toy_weights)
    batched = [backend.create_cache(40) for _ in PROMPTS]
    separate = [reference.create_cache(40) for _ in PROMPTS]
    rows = [1, 3, 5, 1, 0]
    results = backend.score_batch(
        [BatchItem(*item) for item in zip(PROMPTS, batched, rows, strict=True)]
    )
    for ids, cache, count, logits, other in zip(
        PROMPTS, batched, rows, results, separate, strict=True
    ):
        expected = reference.score(ids, other, max(count, 1))
        assert cache.committed_tokens == len(ids)
        assert len(logits) == count
        if count:
            assert_close(logits, expected)


def test_decode_batches_are_bitwise_identical_to_single_steps(backend):
    batched = [backend.create_cache(40) for _ in PROMPTS]
    separate = [backend.create_cache(40) for _ in PROMPTS]
    for ids, *caches in zip(PROMPTS, batched, separate, strict=True):
        for cache in caches:
            backend.forward(ids, cache)
    tokens = [3, 44, 8, 8, 60]
    for _ in range(6):
        results = backend.score_batch(
            [BatchItem([token], cache, 1) for token, cache in zip(tokens, batched, strict=True)]
        )
        expected = [
            backend.score([token], cache, 1) for token, cache in zip(tokens, separate, strict=True)
        ]
        np.testing.assert_array_equal(np.concatenate(results), np.concatenate(expected))
        tokens = [int(logits[0].argmax()) for logits in results]


def test_other_sequences_do_not_change_the_result(backend):
    ids = [7, 1, 63, 20]
    results = []
    for neighbour in ([2, 2, 2], [50, 11, 4]):
        caches = backend.create_cache(10), backend.create_cache(10)
        logits = backend.score_batch(
            [BatchItem(neighbour, caches[0], 1), BatchItem(ids, caches[1], 4)]
        )
        results.append(logits[1])
    np.testing.assert_array_equal(*results)


def test_failed_batch_changes_no_sequence(backend):
    good, full = backend.create_cache(10), backend.create_cache(4)
    backend.forward([1, 2], good)
    backend.forward([1, 2], full)
    with pytest.raises(ValueError):
        backend.score_batch([BatchItem([3, 4], good, 1), BatchItem([5, 6, 7], full, 1)])
    with pytest.raises(ValueError):
        backend.score_batch([BatchItem([3, 4], good, 1), BatchItem([64], full, 1)])
    assert (good.committed_tokens, full.committed_tokens) == (2, 2)
    other = backend.create_cache(10)
    backend.forward([1, 2], other)
    np.testing.assert_array_equal(backend.forward([3], good), backend.forward([3], other))


def test_invalid_batches_are_rejected(backend):
    cache, other = backend.create_cache(10), backend.create_cache(10)
    for batch in (
        [],
        [BatchItem([1], cache, 1), BatchItem([2], cache, 1)],
        [BatchItem([1], cache, 2)],
        [BatchItem([1], cache, 1), BatchItem([], other, 0)],
    ):
        with pytest.raises(ValueError):
            backend.score_batch(batch)
    assert (cache.committed_tokens, other.committed_tokens) == (0, 0)


@pytest.mark.parametrize("rows_per_submission", [1, 5, 16, 100])
@pytest.mark.parametrize("accelerated", [True, False])
@pytest.mark.parametrize("paged", [True, False])
def test_sequences_can_be_split_across_submissions(
    toy_spec, toy_weights, rows_per_submission, accelerated, paged
):
    if not hasattr(_native, "MetalModel"):
        pytest.skip("this build does not include Metal")
    settings = GpuSettings(
        prompt_rows_per_submission=rows_per_submission,
        direct_rows=1,
        attention_score_bytes=2000,
        matrix_accelerators=accelerated,
    )
    backend = open_backend("metal-fp32", toy_spec, toy_weights, settings)
    reference = open_backend("numpy", toy_spec, toy_weights)
    storage = backend.create_storage(20, 8)
    open_cache = storage.open if paged else backend.create_cache
    caches = [open_cache(24) for _ in PROMPTS]
    rows = [11, 0, 4, 1, 2]
    results = backend.score_batch(
        [BatchItem(*item) for item in zip(PROMPTS, caches, rows, strict=True)]
    )
    for ids, count, logits in zip(PROMPTS, rows, results, strict=True):
        if count:
            expected = reference.score(ids, reference.create_cache(24), count)
            error = np.sqrt(np.mean((logits - expected) ** 2) / np.mean(expected**2))
            assert error <= 2e-4


def test_paged_and_contiguous_caches_can_share_a_batch(toy_spec, toy_weights):
    if not hasattr(_native, "MetalModel"):
        pytest.skip("this build does not include Metal")
    backend = open_backend("metal", toy_spec, toy_weights)
    small, large = backend.create_storage(4, 4), backend.create_storage(4, 16)
    caches = [small.open(16), backend.create_cache(16), large.open(16)]
    results = backend.score_batch([BatchItem([4, 9, 33], cache, 3) for cache in caches])
    np.testing.assert_array_equal(results[0], results[1])
    np.testing.assert_array_equal(results[0], results[2])
