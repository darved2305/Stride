import numpy as np


def require_matching_dtypes(*arrays: np.ndarray) -> None:
    dtypes = {array.dtype for array in arrays}
    if len(dtypes) != 1 or not np.issubdtype(dtypes.pop(), np.floating):
        raise TypeError(f"expected one floating dtype, got {[str(a.dtype) for a in arrays]}")


def embed(table: np.ndarray, ids: np.ndarray) -> np.ndarray:
    if ids.ndim != 1 or ids.size == 0 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("token IDs must be a nonempty one-dimensional integer array")
    if ids.min() < 0 or ids.max() >= len(table):
        raise ValueError(f"token IDs must be between 0 and {len(table) - 1}")
    return table[ids]


def project(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    if x.ndim != 2 or weight.ndim != 2 or x.size == 0 or x.shape[1] != weight.shape[1]:
        raise ValueError(f"cannot project {x.shape} with weight {weight.shape}")
    require_matching_dtypes(x, weight)
    y = x @ weight.T
    if bias is not None:
        if bias.shape != (weight.shape[0],):
            raise ValueError(f"bias {bias.shape} does not match weight {weight.shape}")
        require_matching_dtypes(y, bias)
        y += bias
    return y


def rms_norm(x: np.ndarray, gain: np.ndarray, epsilon: float) -> np.ndarray:
    if x.ndim != 2 or x.size == 0 or gain.shape != (x.shape[1],):
        raise ValueError(f"cannot normalize {x.shape} with gain {gain.shape}")
    require_matching_dtypes(x, gain)
    mean_square = np.mean(x * x, axis=-1, keepdims=True)
    return x * gain / np.sqrt(mean_square + epsilon)


def silu(x: np.ndarray) -> np.ndarray:
    decay = np.exp(-np.abs(x))
    return np.where(x >= 0, x, x * decay) / (1 + decay)


def rotary_phases(
    positions: np.ndarray, head_width: int, base: float, dtype: np.dtype
) -> tuple[np.ndarray, np.ndarray]:
    if head_width <= 0 or head_width % 2:
        raise ValueError("head width must be positive and even")
    if positions.ndim != 1 or positions.size == 0 or positions.min() < 0:
        raise ValueError("positions must be a nonempty array of nonnegative integers")
    frequencies = base ** (-np.arange(0, head_width, 2, dtype=np.float64) / head_width)
    angles = positions[:, None] * frequencies
    return np.cos(angles).astype(dtype), np.sin(angles).astype(dtype)


def rotate(heads: np.ndarray, cosines: np.ndarray, sines: np.ndarray) -> np.ndarray:
    half = heads.shape[-1] // 2
    if heads.ndim != 3 or cosines.shape != (heads.shape[1], half) or sines.shape != cosines.shape:
        raise ValueError(f"cannot rotate {heads.shape} with phases {cosines.shape}")
    require_matching_dtypes(heads, cosines, sines)
    first, second = heads[..., :half], heads[..., half:]
    return np.concatenate(
        (first * cosines - second * sines, first * sines + second * cosines), axis=-1
    )


def split_heads(x: np.ndarray, head_count: int) -> np.ndarray:
    rows, channels = x.shape
    if channels % head_count:
        raise ValueError(f"cannot split {channels} channels into {head_count} heads")
    return x.reshape(rows, head_count, channels // head_count).transpose(1, 0, 2)


def join_heads(heads: np.ndarray) -> np.ndarray:
    head_count, rows, head_width = heads.shape
    return heads.transpose(1, 0, 2).reshape(rows, head_count * head_width)
