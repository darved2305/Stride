import hashlib
import json
import math

import numpy as np
import pytest
import tokenizers

from stride.config import load_spec
from stride.manifest import PINNED_SNAPSHOTS

CAPTURED_POSITIONS = (0, 1, 15, 16, 17, 127, 511)


@pytest.fixture(scope="module")
def index(oracle_directory):
    return json.loads((oracle_directory / "index.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def text(oracle_directory):
    return json.loads((oracle_directory / "text.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def spec(snapshot_directory):
    return load_spec(snapshot_directory)


@pytest.fixture(scope="module")
def pinned(manifest_path):
    repository = json.loads(manifest_path.read_text(encoding="utf-8"))["repository"]
    return PINNED_SNAPSHOTS[repository]


@pytest.fixture(scope="module")
def tokenizer(snapshot_directory):
    return tokenizers.Tokenizer.from_file(str(snapshot_directory / "tokenizer.json"))


def test_fixture_files_are_intact(oracle_directory, index):
    for name, expected in index["files_sha256"].items():
        assert hashlib.sha256((oracle_directory / name).read_bytes()).hexdigest() == expected, name


def test_oracle_used_the_pinned_checkpoint(index, pinned):
    hashes = {file.name: file.sha256 for file in pinned.files}
    assert index["inputs_sha256"] == {name: hashes[name] for name in index["inputs_sha256"]}
    assert index["environment"]["transformers"] == "4.48.3"
    assert index["environment"]["dtype"] == "float32"
    assert index["environment"]["attention"] == "eager"


def test_checkpoint_inventory(manifest_path, spec):
    tensors = json.loads(manifest_path.read_text(encoding="utf-8"))["tensors"]
    channels, kv, inner = spec.channels, spec.kv_channels, spec.intermediate_channels
    per_layer = 2 * channels * channels + 2 * kv * channels + 3 * channels * inner
    biases, norms = channels + 2 * kv, 2 * channels
    per_layer += biases + norms
    expected = spec.vocabulary_rows * channels + spec.layers * per_layer + channels
    assert len(tensors) == spec.layers * 12 + 2
    assert sum(math.prod(tensor["shape"]) for tensor in tensors.values()) == expected
    assert {tensor["dtype"] for tensor in tensors.values()} == {"BF16"}
    assert "lm_head.weight" not in tensors
    assert tensors["model.embed_tokens.weight"]["shape"] == [spec.vocabulary_rows, channels]
    assert tensors["model.layers.0.self_attn.k_proj.weight"]["shape"] == [kv, channels]
    assert tensors["model.layers.0.mlp.gate_proj.weight"]["shape"] == [inner, channels]
    assert tensors["model.layers.0.mlp.down_proj.weight"]["shape"] == [channels, inner]


def test_tokenizer_reproduces_oracle_ids(tokenizer, text):
    for name, entry in text["texts"].items():
        ids = tokenizer.encode(entry["text"], add_special_tokens=False).ids
        assert ids == entry["ids"], name
        assert tokenizer.decode(ids, skip_special_tokens=False) == entry["decoded"], name
    for name, entry in text["chats"].items():
        ids = tokenizer.encode(entry["rendered"], add_special_tokens=False).ids
        assert ids == entry["ids"], name


def test_decomposed_text_is_normalized_before_encoding(text):
    composed, decomposed = text["texts"]["composed"], text["texts"]["decomposed"]
    assert composed["text"] != decomposed["text"]
    assert composed["ids"] == decomposed["ids"]
    assert decomposed["decoded"] == composed["text"]


def test_joined_text_must_be_tokenized_as_a_whole(text):
    changed = [
        name
        for name, join in text["joins"].items()
        if join["joined_ids"] != join["left_ids"] + join["right_ids"]
    ]
    assert changed


def test_chat_template_bytes(text):
    default_system = text["chats"]["chat_default_system"]["rendered"]
    assert default_system == (
        "<|im_start|>system\n"
        "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nWhy cache keys?<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert text["chats"]["chat_empty_system"]["rendered"].startswith(
        "<|im_start|>system\n<|im_end|>\n"
    )


def test_forward_fixtures_are_complete(oracle_directory, index, spec):
    layers, channels, width = spec.layers, spec.channels, spec.head_width
    for name, summary in index["cases"].items():
        with np.load(oracle_directory / "cases" / f"{name}.npz", allow_pickle=False) as case:
            ids, positions, generated = case["ids"], case["positions"], case["generated_ids"]
            rows = len(positions)
            assert len(ids) == summary["prompt_tokens"], name
            assert len(generated) == summary["generated_tokens"], name
            assert positions[-1] == len(ids) - 1, name
            expected_positions = {p for p in CAPTURED_POSITIONS if p < len(ids)} | {len(ids) - 1}
            assert set(positions.tolist()) == expected_positions, name
            assert case["embedding"].shape == (rows, channels), name
            assert case["q_rotated"].shape == (layers, spec.query_heads, rows, width), name
            assert case["k_rotated"].shape == (layers, spec.kv_heads, rows, width), name
            assert case["v"].shape == (layers, spec.kv_heads, rows, width), name
            assert case["attention_output"].shape == (layers, rows, channels), name
            assert case["mlp_output"].shape == (layers, rows, channels), name
            assert case["layer_output"].shape == (layers, rows, channels), name
            assert case["final_norm"].shape == (rows, channels), name
            step_logits = case["step_logits"]
            assert step_logits.shape == (len(generated), spec.vocabulary_rows), name
            assert step_logits.dtype == np.float32, name
            assert np.isfinite(step_logits).all(), name
            assert np.argmax(step_logits, axis=-1).tolist() == generated.tolist(), name
            assert summary["stopped"] == (generated[-1] in index["stop_ids"]), name
