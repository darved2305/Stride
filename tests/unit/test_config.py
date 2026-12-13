import pytest

from stride.config import ConfigError, parse_spec

CONFIG = {
    "hidden_act": "silu",
    "hidden_size": 896,
    "intermediate_size": 4864,
    "max_position_embeddings": 32768,
    "model_type": "qwen2",
    "num_attention_heads": 14,
    "num_hidden_layers": 24,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "use_sliding_window": False,
    "vocab_size": 151936,
}
GENERATION = {"eos_token_id": [151645, 151643]}


def test_derived_dimensions():
    spec = parse_spec(CONFIG, GENERATION)
    assert (spec.head_width, spec.kv_channels) == (64, 128)
    assert spec.stop_ids == (151645, 151643)


@pytest.mark.parametrize(
    "change",
    [
        {"model_type": "llama"},
        {"hidden_act": "gelu"},
        {"tie_word_embeddings": False},
        {"torch_dtype": "float16"},
        {"use_sliding_window": True},
        {"rope_scaling": {"rope_type": "yarn"}},
        {"hidden_size": 897},
        {"num_key_value_heads": 3},
        {"num_attention_heads": 128},
        {"num_hidden_layers": 0},
        {"num_hidden_layers": True},
        {"vocab_size": "151936"},
        {"rms_norm_eps": 0.0},
        {"rope_theta": float("nan")},
    ],
)
def test_incompatible_configuration_is_rejected(change):
    with pytest.raises(ConfigError):
        parse_spec(CONFIG | change, GENERATION)


def test_missing_field_is_rejected():
    config = {name: value for name, value in CONFIG.items() if name != "vocab_size"}
    with pytest.raises(ConfigError, match="vocab_size"):
        parse_spec(config, GENERATION)


def test_stop_id_outside_the_vocabulary_is_rejected():
    with pytest.raises(ConfigError, match="stop ID"):
        parse_spec(CONFIG, {"eos_token_id": [151936]})
