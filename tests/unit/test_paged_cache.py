import dataclasses
import gc

import numpy as np
import pytest

from stride import _native
from stride.runtime import open_backend

IDS = np.array([5, 61, 0, 17, 17, 42, 3, 8, 8, 30], dtype=np.int64)


@pytest.fixture(params=["cpu", "cpu-scalar"])
def backend(request, toy_spec, toy_weights):
    if request.param == "cpu" and not _native.accelerate_available():
        pytest.skip("this build does not include Accelerate")
    return open_backend(request.param, toy_spec, toy_weights)


@pytest.mark.parametrize("tokens_per_page", [1, 4, 8, 16, 32])
def test_every_page_size_matches_the_numpy_reference(
    toy_spec, toy_weights, backend, tokens_per_page
):
    reference = open_backend("numpy", toy_spec, toy_weights)
    storage = _native.PagedStorage(toy_spec, 64 // tokens_per_page, tokens_per_page)
    other, cache = storage.open(10), storage.open(10)
    reference_cache = reference.create_cache(10)
    backend.score(IDS[::-1].copy(), other, 10)
    for start, end in ((0, 4), (4, 5), (5, 10)):
        np.testing.assert_allclose(
            backend.score(IDS[start:end], cache, end - start),
            reference.score(IDS[start:end], reference_cache, end - start),
            rtol=1e-4,
            atol=1e-5,
        )
        assert cache.committed_tokens == end


def test_full_storage_returns_no_cache(toy_spec):
    storage = _native.PagedStorage(toy_spec, 4, 16)
    first = storage.open(40)
    assert storage.open(17) is None
    assert storage.usage().promised_pages == 3
    del first
    gc.collect()
    assert storage.usage().free_pages == 4
    with pytest.raises(ValueError, match="never fit"):
        storage.open(65)


def test_cache_outlives_the_storage_handle(toy_spec, backend):
    storage = _native.PagedStorage(toy_spec, 2, 16)
    expected = backend.forward(IDS, storage.open(10))
    cache = storage.open(10)
    del storage
    gc.collect()
    np.testing.assert_array_equal(backend.forward(IDS, cache), expected)


def test_storage_can_be_read_and_released_during_a_step(toy_spec, backend):
    storage = _native.PagedStorage(toy_spec, 4, 16)
    cache, unused = storage.open(16), [storage.open(16)]
    seen = []

    def record(name, activation):
        unused.clear()
        seen.append((cache.committed_tokens, storage.usage().held_pages))

    backend.model.forward(IDS, cache, record)
    assert set(seen) == {(0, 1)}
    assert cache.committed_tokens == len(IDS)
    assert storage.usage().promised_pages == 0


def test_storage_from_another_model_is_rejected(toy_spec, backend):
    storage = _native.PagedStorage(dataclasses.replace(toy_spec, layers=1), 4, 16)
    with pytest.raises(ValueError, match="different model shape"):
        backend.forward(IDS, storage.open(16))
