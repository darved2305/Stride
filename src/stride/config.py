import json
from dataclasses import dataclass
from pathlib import Path


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ModelSpec:
    layers: int
    channels: int
    intermediate_channels: int
    query_heads: int
    kv_heads: int
    vocabulary_rows: int
    max_positions: int
    norm_epsilon: float
    rope_base: float
    stop_ids: tuple[int, ...]

    def __post_init__(self):
        for name in (
            "layers",
            "channels",
            "intermediate_channels",
            "query_heads",
            "kv_heads",
            "vocabulary_rows",
            "max_positions",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ConfigError(f"{name} must be a positive integer, got {value!r}")
        for name in ("norm_epsilon", "rope_base"):
            value = getattr(self, name)
            if type(value) is not float or not 0 < value < float("inf"):
                raise ConfigError(f"{name} must be a positive finite number, got {value!r}")
        if self.channels % self.query_heads:
            raise ConfigError("channels must be divisible by query_heads")
        if self.query_heads % self.kv_heads:
            raise ConfigError("query_heads must be divisible by kv_heads")
        if self.head_width % 2:
            raise ConfigError("head width must be even for rotary embeddings")
        for token in self.stop_ids:
            if type(token) is not int or not 0 <= token < self.vocabulary_rows:
                raise ConfigError(f"stop ID {token!r} is outside the vocabulary")

    @property
    def head_width(self) -> int:
        return self.channels // self.query_heads

    @property
    def kv_channels(self) -> int:
        return self.kv_heads * self.head_width


SUPPORTED_FEATURES = {
    "model_type": "qwen2",
    "hidden_act": "silu",
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "use_sliding_window": False,
}


def parse_spec(config: dict, generation_config: dict) -> ModelSpec:
    for name, expected in SUPPORTED_FEATURES.items():
        if config.get(name) != expected:
            raise ConfigError(f"unsupported {name}: {config.get(name)!r}, expected {expected!r}")
    if config.get("rope_scaling") is not None:
        raise ConfigError("rope_scaling is not supported")
    try:
        return ModelSpec(
            layers=config["num_hidden_layers"],
            channels=config["hidden_size"],
            intermediate_channels=config["intermediate_size"],
            query_heads=config["num_attention_heads"],
            kv_heads=config["num_key_value_heads"],
            vocabulary_rows=config["vocab_size"],
            max_positions=config["max_position_embeddings"],
            norm_epsilon=config["rms_norm_eps"],
            rope_base=config["rope_theta"],
            stop_ids=tuple(generation_config["eos_token_id"]),
        )
    except KeyError as error:
        raise ConfigError(f"missing configuration field {error}") from error


def load_spec(directory: Path) -> ModelSpec:
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    generation_config = json.loads(
        (directory / "generation_config.json").read_text(encoding="utf-8")
    )
    return parse_spec(config, generation_config)
