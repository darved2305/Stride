import json

import numpy as np
import pytest
import safetensors
from hypothesis import given
from hypothesis import strategies as st

from stride import loading
from stride.loading import (
    CheckpointError,
    load_weights,
    map_bf16_weights,
    read_header,
    widen_bf16,
)
from stride.runtime import BACKENDS, read_weights


def encode_bf16(array):
    return (array.astype(np.float32).view(np.uint32) >> 16).astype("<u2")


def write_file(path, header, data):
    if not isinstance(header, bytes):
        header = json.dumps(header).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(len(header).to_bytes(8, "little") + header + data)
    return path


def entry(shape, start, end, dtype="BF16"):
    return {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}


@pytest.fixture
def write_checkpoint(tmp_path):
    def write(tensors):
        header, chunks, position = {"__metadata__": {"format": "pt"}}, [], 0
        for name, array in tensors.items():
            data = encode_bf16(array).tobytes()
            header[name] = entry(list(array.shape), position, position + len(data))
            chunks.append(data)
            position += len(data)
        return write_file(tmp_path / "model.safetensors", header, b"".join(chunks))

    return write


def test_toy_checkpoint_round_trip(write_checkpoint, toy_spec, toy_tensors):
    path = write_checkpoint(toy_tensors)
    weights = load_weights(path, toy_spec)
    expected = toy_tensors["model.layers.1.self_attn.k_proj.weight"].astype(np.float32)
    expected = (expected.view(np.uint32) & 0xFFFF0000).view(np.float32)
    np.testing.assert_array_equal(weights.layers[1].k_weight, expected)
    assert weights.embedding.dtype == np.float32
    with pytest.raises(ValueError, match="read-only"):
        weights.embedding[0, 0] = 1


def test_mapped_weights_hold_the_stored_words(write_checkpoint, toy_spec, toy_tensors):
    weights = map_bf16_weights(write_checkpoint(toy_tensors), toy_spec)
    name = "model.layers.1.self_attn.k_proj.weight"
    np.testing.assert_array_equal(weights.layers[1].k_weight, encode_bf16(toy_tensors[name]))
    with pytest.raises(ValueError, match="read-only"):
        weights.embedding[0, 0] = 1


@pytest.mark.parametrize("name", BACKENDS)
def test_only_metal_backends_skip_widening(write_checkpoint, toy_spec, toy_tensors, name):
    weights = read_weights(name, write_checkpoint(toy_tensors), toy_spec)
    expected = np.uint16 if name.startswith("metal") else np.float32
    assert weights.embedding.dtype == expected
    assert weights.layers[0].down_weight.dtype == expected


def test_header_matches_an_independent_reader(write_checkpoint, toy_tensors):
    path = write_checkpoint(toy_tensors)
    descriptors, _ = read_header(path)
    with safetensors.safe_open(path, framework="numpy") as reference:
        assert set(descriptors) == set(reference.keys())
        for name, descriptor in descriptors.items():
            tensor = reference.get_slice(name)
            assert descriptor.shape == tuple(tensor.get_shape())
            assert descriptor.dtype == tensor.get_dtype()


@pytest.mark.parametrize(
    ("header", "data_bytes", "message"),
    [
        (b"{", 0, "JSON"),
        (b"[]", 0, "object"),
        (b"[" * 100_000, 0, "JSON"),
        ({"a": entry([2], 0, 4, dtype="F16")}, 4, "dtype"),
        ({"a": entry([2], 0, 4, dtype=["BF16"])}, 4, "dtype"),
        ({"a": entry([-2], 0, 4)}, 4, "shape"),
        ({"a": entry([2.0], 0, 4)}, 4, "shape"),
        ({"a": entry([1 << 62, 1 << 62], 0, 4)}, 4, "byte range"),
        ({"a": entry([2], 4, 0)}, 4, "byte range"),
        ({"a": entry([2], 0, 6)}, 6, "byte range"),
        ({"a": entry([2], -4, 0)}, 4, "offsets"),
        ({"a": entry([2], 0, 4), "b": entry([2], 2, 6)}, 6, "overlaps"),
        ({"a": entry([2], 0, 4), "b": entry([2], 6, 10)}, 10, "hole"),
        ({"a": entry([2], 0, 4)}, 2, "cover"),
        ({"a": entry([2], 0, 4)}, 6, "cover"),
        ({"a": {"dtype": "BF16", "shape": [2]}}, 4, "malformed"),
        ({"a": 5}, 4, "malformed"),
    ],
)
def test_malformed_header_is_rejected(tmp_path, header, data_bytes, message):
    path = write_file(tmp_path / "bad.safetensors", header, bytes(data_bytes))
    with pytest.raises(CheckpointError, match=message):
        read_header(path)


def test_duplicate_tensor_name_is_rejected(tmp_path):
    descriptor = json.dumps(entry([2], 0, 4))
    header = f'{{"a": {descriptor}, "a": {descriptor}}}'.encode()
    with pytest.raises(CheckpointError, match="duplicate"):
        read_header(write_file(tmp_path / "bad.safetensors", header, bytes(4)))


@pytest.mark.parametrize(
    "content", [b"", b"1234", (1 << 63).to_bytes(8, "little"), (100).to_bytes(8, "little") + b"{}"]
)
def test_header_length_is_bounded(tmp_path, content):
    path = tmp_path / "bad.safetensors"
    path.write_bytes(content)
    with pytest.raises(CheckpointError):
        read_header(path)


def test_inventory_is_checked_before_tensors_are_created(
    write_checkpoint, toy_spec, toy_tensors, monkeypatch
):
    def unexpected_conversion(encoded):
        raise AssertionError("converted a tensor from an invalid checkpoint")

    monkeypatch.setattr(loading, "widen_bf16", unexpected_conversion)
    name = "model.layers.1.mlp.up_proj.weight"
    missing = {key: value for key, value in toy_tensors.items() if key != name}
    with pytest.raises(CheckpointError, match="missing"):
        load_weights(write_checkpoint(missing), toy_spec)
    with pytest.raises(CheckpointError, match="unexpected"):
        load_weights(write_checkpoint(toy_tensors | {"extra": np.ones(2)}), toy_spec)
    with pytest.raises(CheckpointError, match="shape"):
        load_weights(write_checkpoint(toy_tensors | {name: toy_tensors[name].T}), toy_spec)


@given(st.lists(st.integers(0, 0xFFFF), min_size=1, max_size=64))
def test_every_bf16_word_becomes_the_upper_half_of_fp32(words):
    encoded = np.array(words, dtype="<u2")
    widened = widen_bf16(encoded)
    assert widened.dtype == np.float32
    assert widened.view(np.uint32).tolist() == [word << 16 for word in words]


def test_bf16_is_not_read_as_float16():
    assert widen_bf16(np.array([0x3F80, 0xC000], dtype="<u2")).tolist() == [1.0, -2.0]
    with pytest.raises(ValueError, match="16-bit"):
        widen_bf16(np.zeros(2, dtype=np.float16))


def test_interrupted_load_propagates_the_interrupt(
    write_checkpoint, toy_spec, toy_tensors, monkeypatch
):
    def interrupt(encoded):
        raise KeyboardInterrupt

    monkeypatch.setattr(loading, "widen_bf16", interrupt)
    with pytest.raises(KeyboardInterrupt):
        load_weights(write_checkpoint(toy_tensors), toy_spec)
