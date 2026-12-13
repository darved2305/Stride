import numpy as np

from stride.config import ModelSpec


class CacheCapacityError(ValueError):
    pass


class KeyValueCache:
    def __init__(self, spec: ModelSpec, capacity_tokens: int, dtype: type = np.float32):
        if not 0 < capacity_tokens <= spec.max_positions:
            raise CacheCapacityError(f"capacity must be between 1 and {spec.max_positions} tokens")
        self.capacity_tokens = capacity_tokens
        self.committed_tokens = 0
        self._storage = np.zeros(
            (spec.layers, 2, spec.kv_heads, capacity_tokens, spec.head_width), dtype=dtype
        )

    @property
    def storage_bytes(self) -> int:
        return self._storage.nbytes

    def require_capacity(self, rows: int) -> None:
        if self.committed_tokens + rows > self.capacity_tokens:
            raise CacheCapacityError(
                f"{rows} rows do not fit after {self.committed_tokens} of "
                f"{self.capacity_tokens} tokens"
            )

    def append(self, layer: int, k: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.require_capacity(k.shape[1])
        end = self.committed_tokens + k.shape[1]
        keys, values = self._storage[layer]
        keys[:, self.committed_tokens : end] = k
        values[:, self.committed_tokens : end] = v
        return keys[:, :end], values[:, :end]

    def truncate(self, tokens: int) -> None:
        if not 0 <= tokens <= self.committed_tokens:
            raise ValueError(f"cannot keep {tokens} of {self.committed_tokens} cached tokens")
        self.committed_tokens = tokens

    def commit(self, rows: int) -> None:
        self.require_capacity(rows)
        self.committed_tokens += rows
