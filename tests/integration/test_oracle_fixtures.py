import hashlib
import json
import math

import numpy as np
import pytest
import tokenizers

from stride.manifest import QWEN2_5_0_5B_INSTRUCT

LAYERS = 24
VOCABULARY_ROWS = 151936
CAPTURED_POSITIONS = (0, 1, 15, 16, 17, 127, 511)


@pytest.fixture(scope="module")
def index(oracle_directory):
    return json.loads((oracle_directory / "index.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def text(oracle_directory):
    return json.loads((oracle_directory / "text.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def tokenizer(snapshot_directory):
    return tokenizers.Tokenizer.from_file(str(snapshot_directory / "tokenizer.json"))


def test_fixture_files_are_intact(oracle_directory, index):
    for name, expected in index["files_sha256"].items():
        assert hashlib.sha256((oracle_directory / name).read_bytes()).hexdigest() == expected, name


def test_oracle_used_the_pinned_checkpoint(index):
    pinned = {file.name: file.sha256 for file in QWEN2_5_0_5B_INSTRUCT.files}
    assert index["inputs_sha256"] == {name: pinned[name] for name in index["inputs_sha256"]}
    assert index["environment"]["transformers"] == "4.48.3"
    assert index["environment"]["dtype"] == "float32"
    assert index["environment"]["attention"] == "eager"


def test_checkpoint_inventory(manifest_path):
    tensors = json.loads(manifest_path.read_text(encoding="utf-8"))["tensors"]
    assert len(tensors) == LAYERS * 12 + 2
    assert sum(math.prod(tensor["shape"]) for tensor in tensors.values()) == 494_032_768
    assert {tensor["dtype"] for tensor in tensors.values()} == {"BF16"}
    assert "lm_head.weight" not in tensors
    assert tensors["model.embed_tokens.weight"]["shape"] == [VOCABULARY_ROWS, 896]
    assert tensors["model.layers.0.self_attn.k_proj.weight"]["shape"] == [128, 896]
    assert tensors["model.layers.0.mlp.gate_proj.weight"]["shape"] == [4864, 896]
    assert tensors["model.layers.0.mlp.down_proj.weight"]["shape"] == [896, 4864]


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


def test_forward_fixtures_are_complete(oracle_directory, index):
    for name, summary in index["cases"].items():
        with np.load(oracle_directory / "cases" / f"{name}.npz", allow_pickle=False) as case:
            ids, positions, generated = case["ids"], case["positions"], case["generated_ids"]
            rows = len(positions)
            assert len(ids) == summary["prompt_tokens"], name
            assert len(generated) == summary["generated_tokens"], name
            assert positions[-1] == len(ids) - 1, name
            expected_positions = {p for p in CAPTURED_POSITIONS if p < len(ids)} | {len(ids) - 1}
            assert set(positions.tolist()) == expected_positions, name
            assert case["embedding"].shape == (rows, 896), name
            assert case["q_rotated"].shape == (LAYERS, 14, rows, 64), name
            assert case["k_rotated"].shape == (LAYERS, 2, rows, 64), name
            assert case["v"].shape == (LAYERS, 2, rows, 64), name
            assert case["attention_output"].shape == (LAYERS, rows, 896), name
            assert case["mlp_output"].shape == (LAYERS, rows, 896), name
            assert case["layer_output"].shape == (LAYERS, rows, 896), name
            assert case["final_norm"].shape == (rows, 896), name
            step_logits = case["step_logits"]
            assert step_logits.shape == (len(generated), VOCABULARY_ROWS), name
            assert step_logits.dtype == np.float32, name
            assert np.isfinite(step_logits).all(), name
            assert np.argmax(step_logits, axis=-1).tolist() == generated.tolist(), name
            assert summary["stopped"] == (generated[-1] in index["stop_ids"]), name
