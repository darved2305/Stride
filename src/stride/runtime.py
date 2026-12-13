import importlib
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from stride.config import ModelSpec
from stride.loading import ModelWeights
from stride.reference import model as reference_model
from stride.reference.kv import KeyValueCache

BACKENDS = ("cpu", "cpu-scalar", "numpy")
NATIVE_KERNELS = {"cpu": "accelerate", "cpu-scalar": "scalar"}


class BackendError(RuntimeError):
    pass


class Cache(Protocol):
    @property
    def committed_tokens(self) -> int: ...


class Backend(Protocol):
    def create_cache(self, capacity_tokens: int) -> Cache: ...

    def forward(self, ids: Sequence[int], cache: Cache) -> np.ndarray: ...


class NumpyBackend:
    def __init__(self, spec: ModelSpec, weights: ModelWeights):
        self._spec = spec
        self._weights = weights

    def create_cache(self, capacity_tokens: int) -> KeyValueCache:
        return KeyValueCache(self._spec, capacity_tokens)

    def forward(self, ids: Sequence[int], cache: KeyValueCache) -> np.ndarray:
        return reference_model.forward(self._spec, self._weights, ids, cache)


class NativeBackend:
    def __init__(self, spec: ModelSpec, weights: ModelWeights, kernels: str):
        try:
            self._native = importlib.import_module("stride._native")
        except ImportError as error:
            raise BackendError(f"the native backend is unavailable: {error}") from error
        if kernels == "accelerate" and not self._native.accelerate_available():
            raise BackendError("this build does not include Accelerate, use cpu-scalar")
        self._spec = spec
        self.model = self._native.Model(spec, weights, kernels)

    def create_cache(self, capacity_tokens: int):
        return self._native.KeyValueCache(self._spec, capacity_tokens)

    def forward(self, ids: Sequence[int], cache) -> np.ndarray:
        return self.model.forward(np.asarray(ids, dtype=np.int64), cache)


def open_backend(name: str, spec: ModelSpec, weights: ModelWeights) -> Backend:
    if name == "numpy":
        return NumpyBackend(spec, weights)
    if name in NATIVE_KERNELS:
        return NativeBackend(spec, weights, NATIVE_KERNELS[name])
    raise BackendError(f"unknown backend {name!r}, choose from {', '.join(BACKENDS)}")
