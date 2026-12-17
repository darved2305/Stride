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
    prompt_rows_per_submission: int = 2048
    attention_score_bytes: int = 8 << 20
    decode_threads_per_head: int = 256
    decode_split_keys: int = 128
    decode_splits: int = 12
    quantized_group: int = 128
    direct_rows: int = 24
    direct_projection_rows: int = 8
    direct_projection_rows_int8: int = 40
    direct_attention_rows: int = 4
    direct_gate_rows: int = 8
    prompt_attention_rows: int = 8
    prompt_attention_keys: int = 32
    working_set_fraction: float = 0.75
    matrix_accelerators: bool = True
    rotary_prompt: bool = True
    rotary_decode: bool = True
    rotary_pairs: int = 16
    rotary_groups: int = 4

    def __post_init__(self):
        require_positive_integers(
            self,
            (
                "prompt_rows_per_submission",
                "attention_score_bytes",
                "decode_threads_per_head",
                "decode_split_keys",
                "decode_splits",
                "quantized_group",
                "direct_rows",
                "direct_projection_rows",
                "direct_projection_rows_int8",
                "direct_attention_rows",
                "direct_gate_rows",
                "prompt_attention_rows",
                "prompt_attention_keys",
            ),
        )
        for name in ("prompt_attention_rows", "prompt_attention_keys"):
            if getattr(self, name) % 8:
                raise SettingsError(f"{name} must be a multiple of 8")
        if self.quantized_group % 4:
            raise SettingsError("quantized_group must be a multiple of 4")
        fraction = self.working_set_fraction
        if type(fraction) not in (int, float) or not 0 < fraction <= 1:
            raise SettingsError("working_set_fraction must be greater than 0 and at most 1")
        for name in ("matrix_accelerators", "rotary_prompt", "rotary_decode"):
            if type(getattr(self, name)) is not bool:
                raise SettingsError(f"{name} must be true or false")
        require_positive_integers(self, ("rotary_pairs", "rotary_groups"))
        if self.rotary_pairs not in (16, 32) or self.rotary_groups > 32:
            raise SettingsError("rotary_pairs must be 16 or 32 and rotary_groups at most 32")


@dataclass(frozen=True)
class SpeculationSettings:
    shortest_match: int = 2
    longest_match: int = 4
    fewest_draft_tokens: int = 2
    initial_draft_tokens: int = 4
    most_draft_tokens: int = 32
    recheck_margin: float = 0.1

    def __post_init__(self):
        require_positive_integers(
            self,
            (
                "shortest_match",
                "longest_match",
                "fewest_draft_tokens",
                "initial_draft_tokens",
                "most_draft_tokens",
            ),
        )
        if self.shortest_match > self.longest_match:
            raise SettingsError("shortest_match must not exceed longest_match")
        if not self.fewest_draft_tokens <= self.initial_draft_tokens <= self.most_draft_tokens:
            raise SettingsError("initial_draft_tokens must lie between the fewest and the most")
        if type(self.recheck_margin) not in (int, float) or not 0 <= self.recheck_margin < 100:
            raise SettingsError("recheck_margin must be between 0 and 100")


@dataclass(frozen=True)
class ServingSettings:
    most_active: int = 8
    most_waiting: int = 32
    rows_per_step: int = 256
    prompt_rows_per_request: int = 128
    tokens_per_page: int = 16
    capacity_pages: int = 512
    most_new_tokens: int = 1024
    default_new_tokens: int = 128
    most_pending_events: int = 32
    stalled_seconds: float = 2.0
    heartbeat_seconds: float = 15.0
    queue_seconds: float = 30.0
    request_seconds: float = 120.0
    prefix_sharing: bool = True
    prefix_idle_seconds: float = 600.0
    most_active_per_tenant: int = 6
    most_open_per_tenant: int = 12
    most_idle_pages_per_tenant: int = 256
    most_passes: int = 8
    decode_row_cost: float = 10.0
    sampling_threads: int = 4

    def __post_init__(self):
        require_positive_integers(
            self,
            (
                "most_active",
                "most_waiting",
                "rows_per_step",
                "prompt_rows_per_request",
                "tokens_per_page",
                "capacity_pages",
                "most_new_tokens",
                "default_new_tokens",
                "most_pending_events",
                "most_active_per_tenant",
                "most_open_per_tenant",
                "most_idle_pages_per_tenant",
                "most_passes",
                "sampling_threads",
            ),
        )
        if self.most_active >= self.rows_per_step:
            raise SettingsError("rows_per_step must exceed most_active")
        if self.default_new_tokens > self.most_new_tokens:
            raise SettingsError("default_new_tokens must not exceed most_new_tokens")
        if type(self.prefix_sharing) is not bool:
            raise SettingsError("prefix_sharing must be true or false")
        for name in (
            "stalled_seconds",
            "heartbeat_seconds",
            "queue_seconds",
            "request_seconds",
            "prefix_idle_seconds",
            "decode_row_cost",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 < value < float("inf"):
                raise SettingsError(f"{name} must be a positive number")


@dataclass(frozen=True)
class RuntimeSettings:
    max_sequence_tokens: int = 2048
    max_prompt_bytes: int = 256 << 10
    gpu: GpuSettings = field(default_factory=GpuSettings)
    speculation: SpeculationSettings = field(default_factory=SpeculationSettings)
    serving: ServingSettings = field(default_factory=ServingSettings)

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
    if isinstance(values, dict):
        values = dict(values)
        for name, kind in (
            ("gpu", GpuSettings),
            ("speculation", SpeculationSettings),
            ("serving", ServingSettings),
        ):
            if name in values:
                values[name] = build(kind, values[name])
    return build(RuntimeSettings, values)


def save_settings(path: Path, settings: RuntimeSettings) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(dataclasses.asdict(settings), file, indent=2)
        file.write("\n")
