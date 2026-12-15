import json
import os
import sys

import pytest

from stride import server
from stride.keys import KeyFileError, add_key, digest, load_keys
from stride.tenants import Tenant


def test_new_keys_are_stored_as_digests(tmp_path):
    path = tmp_path / "keys.json"
    keys = {name: add_key(path, name) for name in ("ana", "ben")}
    assert load_keys(path) == {digest(key): Tenant(name) for name, key in keys.items()}
    assert all(key not in path.read_text() for key in keys.values())
    assert path.stat().st_mode & 0o777 == 0o600
    assert os.listdir(tmp_path) == ["keys.json"]


def test_a_failed_addition_keeps_the_file(tmp_path, monkeypatch):
    path = tmp_path / "keys.json"
    add_key(path, "ana")
    before = path.read_bytes()
    with pytest.raises(KeyFileError, match="already"):
        add_key(path, "ana")
    with pytest.raises(KeyFileError, match="name"):
        add_key(path, "../ana")

    def fail(*arguments):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        add_key(path, "ben")
    assert path.read_bytes() == before
    assert os.listdir(tmp_path) == ["keys.json"]


def test_limits_are_read_and_kept_when_a_key_is_added(tmp_path):
    path = tmp_path / "keys.json"
    limits = {"weight": 2, "most_open": 3, "tokens_per_minute": 500}
    path.write_text(json.dumps({"ana": {"key": "0" * 64, **limits}, "ben": "1" * 64}))
    add_key(path, "cal")
    tenants = {tenant.name: tenant for tenant in load_keys(path).values()}
    assert tenants["ana"] == Tenant("ana", **limits)
    assert tenants["ben"] == Tenant("ben")
    assert tenants["cal"].name == "cal"


@pytest.mark.parametrize(
    "content",
    [
        json.dumps({"ana": {"key": "0" * 64, "speed": 1}}),
        json.dumps({"ana": {"key": "0" * 64, "weight": -1}}),
        json.dumps({"ana": {"weight": 1}}),
        "",
        "{}",
        "[]",
        "[" * 200_000,
        '{"ana": 1}',
        '{"ana": "secret"}',
        json.dumps({"Ana": "0" * 64}),
        json.dumps({"": "0" * 64}),
        json.dumps({"ana": "0" * 64, "ben": "0" * 64}),
        json.dumps({"ana": "0" * 64, "ben": "1" * 64}).replace("ben", "ana"),
    ],
)
def test_broken_key_files_are_rejected(tmp_path, content):
    path = tmp_path / "keys.json"
    path.write_text(content)
    with pytest.raises(KeyFileError):
        load_keys(path)


def test_command_prints_a_new_key_once(tmp_path, monkeypatch, capsys):
    path = tmp_path / "keys.json"
    monkeypatch.setattr(sys, "argv", ["stride-serve", "--keys", str(path), "--new-key", "ana"])
    assert server.main() == 0
    assert load_keys(path) == {digest(capsys.readouterr().out.strip()): Tenant("ana")}
    assert server.main() == 2
    assert "already has a key" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["stride-serve", "--new-key", "ana"])
    with pytest.raises(SystemExit) as stopped:
        server.main()
    assert stopped.value.code == 2


def test_a_broken_key_file_stops_the_server_from_starting(tmp_path, monkeypatch, capsys):
    path = tmp_path / "keys.json"
    path.write_text("{}")
    arguments = ["stride-serve", "--manifest", "missing.json", "--keys", str(path)]
    monkeypatch.setattr(sys, "argv", arguments)
    assert server.main() == 2
    assert "key file" in capsys.readouterr().err
