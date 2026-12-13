import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path


class SettingsError(ValueError):
    pass


def require_positive_integers(settings: object, names: tuple[str, ...]) -> None:
    for name in names:
        value = getattr(settings, name)
        if type(value) is not int or value <= 0:
            raise SettingsError(f"{name} must be a positive integer, got {value!r}")


@dataclass(frozen=True)
class GpuSettings:
    prompt_rows_per_submission: int = 512
    attention_score_bytes: int = 8 << 20
    decode_threads_per_head: int = 128
    quantized_group: int = 128
    working_set_fraction: float = 0.75

    def __post_init__(self):
        require_positive_integers(
            self,
            (
                "prompt_rows_per_submission",
                "attention_score_bytes",
                "decode_threads_per_head",
                "quantized_group",
            ),
        )
        if self.quantized_group % 4:
            raise SettingsError("quantized_group must be a multiple of 4")
        fraction = self.working_set_fraction
        if type(fraction) not in (int, float) or not 0 < fraction <= 1:
            raise SettingsError("working_set_fraction must be greater than 0 and at most 1")


@dataclass(frozen=True)
class RuntimeSettings:
    max_sequence_tokens: int = 2048
    max_prompt_bytes: int = 256 << 10
    gpu: GpuSettings = field(default_factory=GpuSettings)

    def __post_init__(self):
        require_positive_integers(self, ("max_sequence_tokens", "max_prompt_bytes"))


def build(kind: type, values: object):
    if not isinstance(values, dict):
        raise SettingsError("settings must be a JSON object")
    known = {item.name for item in dataclasses.fields(kind)}
    if unknown := sorted(values.keys() - known):
        raise SettingsError(f"unknown settings: {', '.join(unknown)}")
    return kind(**values)


def load_settings(path: Path | None) -> RuntimeSettings:
    if path is None:
        return RuntimeSettings()
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as error:
        raise SettingsError(f"cannot read settings: {error}") from error
    if isinstance(values, dict) and "gpu" in values:
        values = values | {"gpu": build(GpuSettings, values["gpu"])}
    return build(RuntimeSettings, values)


def save_settings(path: Path, settings: RuntimeSettings) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(dataclasses.asdict(settings), file, indent=2)
        file.write("\n")
