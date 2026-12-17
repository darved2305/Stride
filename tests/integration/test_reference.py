import json
from collections import defaultdict

import numpy as np
import pytest

from stride import _native
from stride.config import load_spec
from stride.generation import generate
from stride.loading import load_weights
from stride.manifest import WEIGHTS_NAME
from stride.reference.kv import KeyValueCache
from stride.reference.model import forward
from stride.runtime import open_backend, read_weights
from stride.sampling import SamplingSettings
from stride.text import TextCodec, TextStream

MAX_LOGIT_ERROR = 0.002
MAX_NORMALIZED_RMS = 2e-4
MAX_ACTIVATION_RMS = {
    "Qwen/Qwen2.5-0.5B-Instruct": 2e-4,
    "Qwen/Qwen2.5-1.5B-Instruct": 5e-4,
}
LAYER_ACTIVATIONS = (
    "q_rotated",
    "k_rotated",
    "v",
    "attention_output",
    "mlp_output",
    "layer_output",
)


def normalized_rms(actual, expected):
    reference = max(np.sqrt(np.mean(np.square(expected, dtype=np.float64))), 1e-8)
    return np.sqrt(np.mean(np.square(actual - expected, dtype=np.float64))) / reference


def assert_logits_match(actual, expected, label):
    assert np.max(np.abs(actual - expected)) <= MAX_LOGIT_ERROR, label
    assert normalized_rms(actual, expected) <= MAX_NORMALIZED_RMS, label


@pytest.fixture(scope="module")
def spec(snapshot_directory):
    return load_spec(snapshot_directory)


@pytest.fixture
def backend(request, snapshot_directory, spec):
    if request.param.startswith("metal") and not hasattr(_native, "MetalModel"):
        pytest.skip("this build does not include Metal")
    return open_backend(
        request.param, spec, read_weights(request.param, snapshot_directory / WEIGHTS_NAME, spec)
    )


@pytest.fixture(scope="module")
def activation_limit(manifest_path):
    repository = json.loads(manifest_path.read_text())["repository"]
    if repository not in MAX_ACTIVATION_RMS:
        pytest.fail(f"no activation limit for {repository}")
    return MAX_ACTIVATION_RMS[repository]


@pytest.fixture(scope="module")
def weights(snapshot_directory, spec):
    return load_weights(snapshot_directory / WEIGHTS_NAME, spec)


@pytest.fixture(scope="module")
def codec(snapshot_directory):
    return TextCodec(snapshot_directory)


@pytest.fixture(scope="module")
def text(oracle_directory):
    return json.loads((oracle_directory / "text.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cases(oracle_directory):
    loaded = {}
    for path in sorted((oracle_directory / "cases").glob("*.npz")):
        with np.load(path, allow_pickle=False) as case:
            loaded[path.stem] = {name: case[name] for name in case.files}
    assert loaded
    return loaded


def test_weights_match_the_oracle_bitwise(oracle_directory, weights):
    with np.load(oracle_directory / "weight_samples.npz", allow_pickle=False) as samples:
        loaded = {
            "model.embed_tokens.weight": weights.embedding,
            "model.norm.weight": weights.final_norm,
            "model.layers.0.self_attn.q_proj.weight": weights.layers[0].q_weight,
            "model.layers.5.self_attn.k_proj.bias": weights.layers[5].k_bias,
            "model.layers.11.self_attn.v_proj.weight": weights.layers[11].v_weight,
            "model.layers.12.self_attn.o_proj.weight": weights.layers[12].o_weight,
            "model.layers.17.input_layernorm.weight": weights.layers[17].input_norm,
            "model.layers.18.post_attention_layernorm.weight": weights.layers[
                18
            ].post_attention_norm,
            "model.layers.21.mlp.gate_proj.weight": weights.layers[21].gate_weight,
            "model.layers.22.mlp.up_proj.weight": weights.layers[22].up_weight,
            "model.layers.23.mlp.down_proj.weight": weights.layers[23].down_weight,
        }
        for name, tensor in loaded.items():
            values = tensor.reshape(-1)
            actual = np.concatenate((values[:64], values[-64:]))
            np.testing.assert_array_equal(
                actual.view(np.uint32), samples[name].view(np.uint32), err_msg=name
            )


def test_text_matches_the_oracle(codec, text):
    for name, entry in text["texts"].items():
        assert codec.encode(entry["text"]) == entry["ids"], name
        stream = TextStream(codec)
        deltas = [stream.push(token) for token in entry["ids"]]
        assert "".join(deltas) + stream.finish() == entry["decoded"], name
    for name, entry in text["chats"].items():
        assert codec.render_chat(entry["messages"]) == entry["rendered"], name
        assert codec.encode(entry["rendered"]) == entry["ids"], name


def test_activations_match_the_oracle(spec, weights, cases, activation_limit):
    for case_name, case in cases.items():
        recorded = defaultdict(list)
        forward(
            spec,
            weights,
            case["ids"],
            record=lambda name, activation, recorded=recorded: recorded[name].append(activation),
        )
        positions = case["positions"]
        np.testing.assert_array_equal(recorded["embedding"][0][positions], case["embedding"])
        for name in LAYER_ACTIVATIONS:
            for layer, activation in enumerate(recorded[name]):
                label = f"{case_name} {name} layer {layer}"
                actual, expected = activation[..., positions, :], case[name][layer]
                assert normalized_rms(actual, expected) <= activation_limit, label
        assert (
            normalized_rms(recorded["final_norm"][0][0], case["final_norm"][-1]) <= activation_limit
        ), case_name


@pytest.mark.parametrize("use_cache", [False, True], ids=["uncached", "cached"])
def test_teacher_forced_logits_match_the_oracle(spec, weights, cases, use_cache):
    for name, case in cases.items():
        history = case["ids"].tolist()
        generated = case["generated_ids"].tolist()
        cache = KeyValueCache(spec, len(history) + len(generated)) if use_cache else None
        pending = history
        for step, token in enumerate(generated):
            logits = forward(spec, weights, pending, cache)
            expected = case["step_logits"][step]
            label = f"{name} step {step}"
            assert_logits_match(logits, expected, label)
            second, first = np.sort(expected)[-2:]
            if first - second > 2 * np.max(np.abs(logits - expected)):
                assert int(np.argmax(logits)) == token, label
            history.append(token)
            pending = [token] if use_cache else history


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
def test_native_logits_match_the_oracle(backend, cases):
    for name, case in cases.items():
        cache = backend.create_cache(len(case["ids"]) + len(case["generated_ids"]))
        pending = case["ids"]
        for step, token in enumerate(case["generated_ids"].tolist()):
            logits = backend.forward(pending, cache)
            assert_logits_match(logits, case["step_logits"][step], f"{name} step {step}")
            pending = [token]


@pytest.mark.parametrize(
    ("backend", "max_normalized_rms"),
    [("metal-fp32", 2e-4), ("metal", 0.01)],
    indirect=["backend"],
)
def test_metal_logits_match_the_oracle(backend, cases, max_normalized_rms):
    for name, case in cases.items():
        cache = backend.create_cache(len(case["ids"]) + len(case["generated_ids"]))
        pending = case["ids"]
        for step, token in enumerate(case["generated_ids"].tolist()):
            logits, expected = backend.forward(pending, cache), case["step_logits"][step]
            label = f"{name} step {step}"
            assert normalized_rms(logits, expected) <= max_normalized_rms, label
            second, first = np.sort(expected)[-2:]
            if first - second > 2 * np.max(np.abs(logits - expected)):
                assert int(np.argmax(logits)) == token, label
            pending = [token]


@pytest.mark.parametrize("backend", ["metal-int8"], indirect=True)
def test_int8_choices_agree_with_the_oracle(backend, cases):
    agreed = total = 0
    for name, case in cases.items():
        history = np.concatenate((case["ids"], case["generated_ids"][:-1]))
        steps = len(case["generated_ids"])
        logits = backend.score(history, backend.create_cache(len(history)), steps)
        assert np.isfinite(logits).all(), name
        agreed += int(np.sum(np.argmax(logits, axis=-1) == case["generated_ids"]))
        total += steps
    assert agreed / total >= 0.95


@pytest.mark.parametrize("backend", ["cpu", "metal-fp32", "numpy"], indirect=True)
def test_generation_matches_the_oracle(spec, backend, codec, cases):
    for name, case in cases.items():
        events = list(
            generate(
                spec,
                backend,
                case["ids"].tolist(),
                len(case["generated_ids"]),
                SamplingSettings(),
                TextStream(codec),
                spec.max_positions,
            )
        )
        assert [event.token for event in events] == case["generated_ids"].tolist(), name


@pytest.mark.parametrize("prefix_tokens", [1, 15, 16, 17, 127, 128, 511])
def test_cached_step_matches_recomputation(spec, weights, cases, prefix_tokens):
    ids = cases["passage_512"]["ids"]
    cache = KeyValueCache(spec, prefix_tokens + 1)
    forward(spec, weights, ids[:prefix_tokens], cache)
    cached = forward(spec, weights, ids[prefix_tokens : prefix_tokens + 1], cache)
    assert_logits_match(cached, forward(spec, weights, ids[: prefix_tokens + 1]), prefix_tokens)


def test_full_length_cache_holds_keys_and_values_for_every_layer(spec):
    float_bytes = 4
    expected = 2 * spec.layers * spec.kv_channels * 2048 * float_bytes
    assert KeyValueCache(spec, 2048).storage_bytes == expected
