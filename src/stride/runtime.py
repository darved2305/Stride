import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from stride.config import ModelSpec
from stride.loading import ModelWeights, load_weights, map_bf16_weights
from stride.reference import model as reference_model
from stride.reference.kv import KeyValueCache
from stride.settings import GpuSettings

BACKENDS = ("cpu", "cpu-scalar", "metal", "metal-fp32", "metal-int8", "numpy")
CPU_KERNELS = {"cpu": "accelerate", "cpu-scalar": "scalar"}
METAL_PRECISIONS = {"metal": "float16", "metal-fp32": "float32", "metal-int8": "int8"}


class BackendError(RuntimeError):
    pass


class Cache(Protocol):
    @property
    def committed_tokens(self) -> int: ...

    def truncate(self, tokens: int) -> None: ...


class PagedCache(Cache, Protocol):
    def publish(self) -> None: ...


@dataclass(frozen=True)
class BatchItem:
    ids: Sequence[int]
    cache: Cache
    logit_rows: int


class PagedStorage(Protocol):
    def open(self, most_tokens: int) -> PagedCache | None: ...

    def open_shared(
        self, most_tokens: int, prompt: Sequence[int], scope: str
    ) -> PagedCache | None: ...

    def drop_idle(self, idle_seconds: float) -> int: ...

    def idle_pages_by_scope(self) -> dict[str, int]: ...

    def trim_scope(self, scope: str, most_idle_pages: int) -> int: ...

    def usage(self): ...


class Backend(Protocol):
    identical_rows: int

    def create_cache(self, capacity_tokens: int) -> Cache: ...

    def forward(self, ids: Sequence[int], cache: Cache) -> np.ndarray: ...

    def score(self, ids: Sequence[int], cache: Cache, logit_rows: int) -> np.ndarray: ...

    def score_batch(self, batch: Sequence[BatchItem]) -> list[np.ndarray]: ...


def score_in_turn(backend: Backend, batch: Sequence[BatchItem]) -> list[np.ndarray]:
    if not batch:
        raise ValueError("a batch needs at least one sequence")
    if len({id(item.cache) for item in batch}) != len(batch):
        raise ValueError("a cache appears twice in the batch")
    if any(not 0 <= item.logit_rows <= len(item.ids) for item in batch):
        raise ValueError("cannot score more rows than tokens")
    starts = [item.cache.committed_tokens for item in batch]
    results = []
    try:
        for item in batch:
            logits = backend.score(item.ids, item.cache, max(item.logit_rows, 1))
            results.append(logits[len(logits) - item.logit_rows :])
    except BaseException:
        for item, start in zip(batch, starts, strict=True):
            item.cache.truncate(start)
        raise
    return results


class NumpyBackend:
    identical_rows = 1

    def __init__(self, spec: ModelSpec, weights: ModelWeights):
        self._spec = spec
        self._weights = weights

    def create_cache(self, capacity_tokens: int) -> KeyValueCache:
        return KeyValueCache(self._spec, capacity_tokens)

    def forward(self, ids: Sequence[int], cache: KeyValueCache) -> np.ndarray:
        return reference_model.forward(self._spec, self._weights, ids, cache)

    def score(self, ids: Sequence[int], cache: KeyValueCache, logit_rows: int) -> np.ndarray:
        return reference_model.score(self._spec, self._weights, ids, logit_rows, cache)

    def score_batch(self, batch: Sequence[BatchItem]) -> list[np.ndarray]:
        return score_in_turn(self, batch)


def import_native():
    try:
        return importlib.import_module("stride._native")
    except ImportError as error:
        raise BackendError(f"the native backend is unavailable: {error}") from error


class CpuBackend:
    def __init__(self, spec: ModelSpec, weights: ModelWeights, kernels: str):
        self._native = import_native()
        if kernels == "accelerate" and not self._native.accelerate_available():
            raise BackendError("this build does not include Accelerate, use cpu-scalar")
        self._spec = spec
        self.identical_rows = spec.max_positions if kernels == "scalar" else 1
        self.model = self._native.Model(spec, weights, kernels)

    def create_cache(self, capacity_tokens: int):
        return self._native.KeyValueCache(self._spec, capacity_tokens)

    def forward(self, ids: Sequence[int], cache) -> np.ndarray:
        return self.model.forward(np.asarray(ids, dtype=np.int64), cache)

    def score(self, ids: Sequence[int], cache, logit_rows: int) -> np.ndarray:
        return self.model.score(np.asarray(ids, dtype=np.int64), cache, None, logit_rows)

    def score_batch(self, batch: Sequence[BatchItem]) -> list[np.ndarray]:
        return score_in_turn(self, batch)

    def create_storage(self, capacity_pages: int, tokens_per_page: int) -> PagedStorage:
        return self._native.PagedStorage(self._spec, capacity_pages, tokens_per_page)


class MetalBackend:
    def __init__(
        self, spec: ModelSpec, weights: ModelWeights, precision: str, settings: GpuSettings
    ):
        self.identical_rows = settings.direct_rows
        native = import_native()
        if not hasattr(native, "MetalModel"):
            raise BackendError("this build does not include Metal")
        try:
            self.model = native.MetalModel(spec, weights, precision, settings)
        except RuntimeError as error:
            raise BackendError(f"the Metal backend is unavailable: {error}") from error

    def create_cache(self, capacity_tokens: int):
        return self.model.create_cache(capacity_tokens)

    def forward(self, ids: Sequence[int], cache) -> np.ndarray:
        return self.model.forward(np.asarray(ids, dtype=np.int64), cache)

    def score(self, ids: Sequence[int], cache, logit_rows: int) -> np.ndarray:
        return self.model.score(np.asarray(ids, dtype=np.int64), cache, None, logit_rows)

    def score_batch(self, batch: Sequence[BatchItem]) -> list[np.ndarray]:
        return self.model.score_batch(
            [np.asarray(item.ids, dtype=np.int64) for item in batch],
            [item.cache for item in batch],
            [item.logit_rows for item in batch],
        )

    def create_storage(self, capacity_pages: int, tokens_per_page: int) -> PagedStorage:
        return self.model.create_paged_storage(capacity_pages, tokens_per_page)


def open_backend(
    name: str, spec: ModelSpec, weights: ModelWeights, gpu: GpuSettings | None = None
) -> Backend:
    if name == "numpy":
        return NumpyBackend(spec, weights)
    if name in CPU_KERNELS:
        return CpuBackend(spec, weights, CPU_KERNELS[name])
    if name in METAL_PRECISIONS:
        return MetalBackend(spec, weights, METAL_PRECISIONS[name], gpu or GpuSettings())
    raise BackendError(f"unknown backend {name!r}, choose from {', '.join(BACKENDS)}")


def read_weights(name: str, path: Path, spec: ModelSpec) -> ModelWeights:
    if name in METAL_PRECISIONS:
        return map_bf16_weights(path, spec)
    return load_weights(path, spec)
