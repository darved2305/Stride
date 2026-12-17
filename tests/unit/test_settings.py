import dataclasses
import json

import pytest

from stride.settings import (
    GpuSettings,
    RuntimeSettings,
    SettingsError,
    load_settings,
    save_settings,
)


def test_settings_round_trip(tmp_path):
    path = tmp_path / "settings.json"
    settings = RuntimeSettings(
        max_sequence_tokens=4096, gpu=GpuSettings(prompt_rows_per_submission=128)
    )
    save_settings(path, settings)
    assert load_settings(path) == settings
    with pytest.raises(FileExistsError):
        save_settings(path, settings)


def test_missing_values_use_defaults(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"gpu": {"decode_threads_per_head": 64}}')
    expected = dataclasses.replace(GpuSettings(), decode_threads_per_head=64)
    assert load_settings(path) == RuntimeSettings(gpu=expected)
    assert load_settings(None) == RuntimeSettings()


@pytest.mark.parametrize(
    "content",
    [
        "{",
        "[]",
        "[" * 200_000,
        '{"max_sequence_tokens": 0}',
        '{"max_sequence_tokens": "8"}',
        '{"max_sequence_tokens": true}',
        '{"unknown": 1}',
        '{"gpu": []}',
        '{"gpu": {"unknown": 1}}',
        '{"gpu": {"prompt_rows_per_submission": -1}}',
        '{"gpu": {"quantized_group": 6}}',
        '{"gpu": {"prompt_attention_rows": 12}}',
        '{"gpu": {"prompt_attention_keys": 0}}',
        '{"gpu": {"working_set_fraction": 1.5}}',
        '{"gpu": {"working_set_fraction": NaN}}',
        '{"gpu": {"working_set_fraction": "1"}}',
        '{"gpu": {"decode_split_keys": 0}}',
        '{"gpu": {"decode_splits": 0}}',
        '{"gpu": {"rotary_prompt": 1}}',
        '{"gpu": {"rotary_decode": 0}}',
        '{"gpu": {"rotary_pairs": 8}}',
        '{"gpu": {"rotary_groups": 33}}',
        '{"gpu": {"matrix_accelerators": 1}}',
        '{"serving": {"prefix_sharing": 1}}',
        '{"serving": {"prefix_idle_seconds": 0}}',
        '{"serving": {"prefix_idle_seconds": "600"}}',
    ],
)
def test_invalid_settings_are_rejected(tmp_path, content):
    path = tmp_path / "settings.json"
    path.write_text(content)
    with pytest.raises(SettingsError):
        load_settings(path)


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(SettingsError):
        load_settings(tmp_path / "missing.json")


def test_saved_file_is_plain_json(tmp_path):
    path = tmp_path / "settings.json"
    save_settings(path, RuntimeSettings())
    assert json.loads(path.read_text()) == dataclasses.asdict(RuntimeSettings())
