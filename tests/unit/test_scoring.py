import numpy as np
import pytest

from stride import _native
from stride.runtime import BACKENDS, open_backend
from stride.settings import GpuSettings

IDS = [5, 61, 0, 17, 17, 42, 3, 8, 8, 30]


@pytest.fixture(params=BACKENDS)
def backend(request, toy_spec, toy_weights):
    if request.param.startswith("metal") and not hasattr(_native, "MetalModel"):
        pytest.skip("this build does not include Metal")
    if request.param == "cpu" and not _native.accelerate_available():
        pytest.skip("this build does not include Accelerate")
    return open_backend(
        request.param, toy_spec, toy_weights, GpuSettings(prompt_rows_per_submission=4)
    )


def assert_close(actual, expected):
    assert actual.shape == expected.shape
    error = np.sqrt(np.mean((actual - expected) ** 2) / np.mean(expected**2))
    assert error <= 0.01


@pytest.mark.parametrize("logit_rows", [1, 2, 5, 9, 10])
def test_scored_rows_match_separate_steps(backend, logit_rows):
    stepwise = backend.create_cache(10)
    expected = np.stack([backend.forward([token], stepwise) for token in IDS])
    scored = backend.score(IDS, backend.create_cache(10), logit_rows)
    assert_close(scored, expected[-logit_rows:])


@pytest.mark.parametrize("logit_rows", [0, 4, -1])
def test_invalid_row_count_leaves_the_cache_unchanged(backend, logit_rows):
    cache = backend.create_cache(10)
    with pytest.raises((ValueError, TypeError)):
        backend.score([1, 2, 3], cache, logit_rows)
    assert cache.committed_tokens == 0


def test_small_batches_are_bitwise_identical_to_single_steps(backend):
    rows = min(backend.identical_rows, 9)
    stepwise, batched = backend.create_cache(40), backend.create_cache(40)
    history = IDS * 2
    backend.forward(history, stepwise)
    backend.forward(history, batched)
    ids = [7, 1, 63, 20, 20, 5, 41, 12, 9]
    expected = np.stack([backend.forward([token], stepwise) for token in ids])
    scored = np.concatenate(
        [
            backend.score(ids[start : start + rows], batched, len(ids[start : start + rows]))
            for start in range(0, len(ids), rows)
        ]
    )
    np.testing.assert_array_equal(scored, expected)
    np.testing.assert_array_equal(backend.forward([3], batched), backend.forward([3], stepwise))


def test_truncated_tokens_leave_no_trace(backend):
    cache = backend.create_cache(10)
    backend.forward(IDS[:4], cache)
    backend.forward([60, 59, 58], cache)
    cache.truncate(4)
    assert cache.committed_tokens == 4
    expected = backend.forward(IDS[:6], backend.create_cache(10))
    assert_close(backend.forward(IDS[4:6], cache), expected)


def test_truncation_cannot_extend_the_cache(backend):
    cache = backend.create_cache(10)
    backend.forward(IDS[:3], cache)
    for tokens in (4, -1):
        with pytest.raises((ValueError, TypeError)):
            cache.truncate(tokens)
    assert cache.committed_tokens == 3
    cache.truncate(0)
    assert_close(backend.forward(IDS[:2], cache), backend.forward(IDS[:2], backend.create_cache(2)))
