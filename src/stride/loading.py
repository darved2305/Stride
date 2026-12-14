import json
import math
import mmap
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from stride.config import ModelSpec

MAX_HEADER_BYTES = 16 << 20
LENGTH_PREFIX_BYTES = 8
DTYPE_BYTES = {"BF16": 2}


class CheckpointError(ValueError):
    pass


@dataclass(frozen=True)
class TensorDescriptor:
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int


@dataclass(frozen=True)
class LayerWeights:
    input_norm: np.ndarray
    q_weight: np.ndarray
    q_bias: np.ndarray
    k_weight: np.ndarray
    k_bias: np.ndarray
    v_weight: np.ndarray
    v_bias: np.ndarray
    o_weight: np.ndarray
    post_attention_norm: np.ndarray
    gate_weight: np.ndarray
    up_weight: np.ndarray
    down_weight: np.ndarray


@dataclass(frozen=True)
class ModelWeights:
    embedding: np.ndarray
    layers: tuple[LayerWeights, ...]
    final_norm: np.ndarray


LAYER_TENSOR_NAMES = {
    "input_norm": "input_layernorm.weight",
    "q_weight": "self_attn.q_proj.weight",
    "q_bias": "self_attn.q_proj.bias",
    "k_weight": "self_attn.k_proj.weight",
    "k_bias": "self_attn.k_proj.bias",
    "v_weight": "self_attn.v_proj.weight",
    "v_bias": "self_attn.v_proj.bias",
    "o_weight": "self_attn.o_proj.weight",
    "post_attention_norm": "post_attention_layernorm.weight",
    "gate_weight": "mlp.gate_proj.weight",
    "up_weight": "mlp.up_proj.weight",
    "down_weight": "mlp.down_proj.weight",
}


def expected_shapes(spec: ModelSpec) -> dict[str, tuple[int, ...]]:
    channels, kv_channels = spec.channels, spec.kv_channels
    intermediate = spec.intermediate_channels
    layer_shapes = {
        "input_norm": (channels,),
        "q_weight": (channels, channels),
        "q_bias": (channels,),
        "k_weight": (kv_channels, channels),
        "k_bias": (kv_channels,),
        "v_weight": (kv_channels, channels),
        "v_bias": (kv_channels,),
        "o_weight": (channels, channels),
        "post_attention_norm": (channels,),
        "gate_weight": (intermediate, channels),
        "up_weight": (intermediate, channels),
        "down_weight": (channels, intermediate),
    }
    shapes = {
        "model.embed_tokens.weight": (spec.vocabulary_rows, channels),
        "model.norm.weight": (channels,),
    }
    for layer in range(spec.layers):
        for field, shape in layer_shapes.items():
            shapes[f"model.layers.{layer}.{LAYER_TENSOR_NAMES[field]}"] = shape
    return shapes


def unique_fields(pairs: list[tuple[str, object]]) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise CheckpointError("header contains a duplicate field")
    return fields


def is_length(value: object) -> bool:
    return type(value) is int and value >= 0


def parse_descriptor(name: str, entry: object) -> TensorDescriptor:
    if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "data_offsets"}:
        raise CheckpointError(f"{name} has a malformed descriptor")
    dtype, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
    if not isinstance(dtype, str) or dtype not in DTYPE_BYTES:
        raise CheckpointError(f"{name} has unsupported dtype {dtype!r}")
    if not isinstance(shape, list) or not all(map(is_length, shape)):
        raise CheckpointError(f"{name} has an invalid shape")
    if not isinstance(offsets, list) or len(offsets) != 2 or not all(map(is_length, offsets)):
        raise CheckpointError(f"{name} has invalid offsets")
    start, end = offsets
    if end - start != math.prod(shape) * DTYPE_BYTES[dtype]:
        raise CheckpointError(f"{name} byte range does not match its shape")
    if start % DTYPE_BYTES[dtype]:
        raise CheckpointError(f"{name} is misaligned")
    return TensorDescriptor(dtype, tuple(shape), start, end)


def read_header(path: Path) -> tuple[dict[str, TensorDescriptor], int]:
    file_bytes = path.stat().st_size
    with path.open("rb") as file:
        prefix = file.read(LENGTH_PREFIX_BYTES)
        if len(prefix) != LENGTH_PREFIX_BYTES:
            raise CheckpointError("file is too short for a header length")
        header_bytes = int.from_bytes(prefix, "little")
        if header_bytes > min(MAX_HEADER_BYTES, file_bytes - LENGTH_PREFIX_BYTES):
            raise CheckpointError(f"header length {header_bytes} is out of bounds")
        header = file.read(header_bytes)
    data_start = LENGTH_PREFIX_BYTES + header_bytes
    if data_start % LENGTH_PREFIX_BYTES:
        raise CheckpointError("tensor data is misaligned")
    try:
        entries = json.loads(header, object_pairs_hook=unique_fields)
    except CheckpointError:
        raise
    except (ValueError, RecursionError) as error:
        raise CheckpointError("header is not valid JSON") from error
    if not isinstance(entries, dict):
        raise CheckpointError("header is not a JSON object")
    entries.pop("__metadata__", None)
    descriptors = {name: parse_descriptor(name, entry) for name, entry in entries.items()}

    position = 0
    for name, descriptor in sorted(
        descriptors.items(), key=lambda item: (item[1].start, item[1].end)
    ):
        if descriptor.start != position:
            problem = "overlaps another tensor" if descriptor.start < position else "follows a hole"
            raise CheckpointError(f"{name} {problem}")
        position = descriptor.end
    if data_start + position != file_bytes:
        raise CheckpointError("tensor data does not cover the file exactly")
    return descriptors, data_start


def check_inventory(descriptors: dict[str, TensorDescriptor], spec: ModelSpec) -> None:
    shapes = expected_shapes(spec)
    if missing := sorted(shapes.keys() - descriptors.keys()):
        raise CheckpointError(f"missing tensors: {', '.join(missing[:5])}")
    if unexpected := sorted(descriptors.keys() - shapes.keys()):
        raise CheckpointError(f"unexpected tensors: {', '.join(unexpected[:5])}")
    for name, shape in shapes.items():
        if descriptors[name].shape != shape:
            raise CheckpointError(f"{name} has shape {descriptors[name].shape}, expected {shape}")


def widen_bf16(encoded: np.ndarray) -> np.ndarray:
    if encoded.dtype != np.dtype("<u2"):
        raise ValueError(f"expected little-endian 16-bit words, got {encoded.dtype}")
    widened = np.empty(encoded.shape, dtype=np.float32)
    np.left_shift(encoded, 16, out=widened.view(np.uint32), dtype=np.uint32)
    return widened


def map_tensor(mapped: mmap.mmap, descriptor: TensorDescriptor, data_start: int) -> np.ndarray:
    return np.frombuffer(
        mapped,
        dtype="<u2",
        count=math.prod(descriptor.shape),
        offset=data_start + descriptor.start,
    ).reshape(descriptor.shape)


def assemble_weights(spec: ModelSpec, tensors: dict[str, np.ndarray]) -> ModelWeights:
    for tensor in tensors.values():
        tensor.flags.writeable = False
    return ModelWeights(
        embedding=tensors["model.embed_tokens.weight"],
        layers=tuple(
            LayerWeights(
                **{
                    field: tensors[f"model.layers.{layer}.{suffix}"]
                    for field, suffix in LAYER_TENSOR_NAMES.items()
                }
            )
            for layer in range(spec.layers)
        ),
        final_norm=tensors["model.norm.weight"],
    )


def map_tensors(path: Path, spec: ModelSpec) -> dict[str, np.ndarray]:
    descriptors, data_start = read_header(path)
    check_inventory(descriptors, spec)
    with path.open("rb") as file:
        mapped = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
    return {
        name: map_tensor(mapped, descriptor, data_start) for name, descriptor in descriptors.items()
    }


def map_bf16_weights(path: Path, spec: ModelSpec) -> ModelWeights:
    return assemble_weights(spec, map_tensors(path, spec))


def load_weights(path: Path, spec: ModelSpec) -> ModelWeights:
    tensors = {name: widen_bf16(encoded) for name, encoded in map_tensors(path, spec).items()}
    return assemble_weights(spec, tensors)
