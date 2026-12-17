import dataclasses
import hashlib
import json

import pytest

from stride import manifest
from stride.manifest import (
    MANIFEST_NAME,
    MAX_MANIFEST_BYTES,
    PinnedFile,
    PinnedSnapshot,
    SnapshotError,
    verify_snapshot,
)

CONTENTS = {"config.json": b'{"layers": 2}', "weights.bin": bytes(range(256)) * 8}


@pytest.fixture
def snapshot():
    return PinnedSnapshot(
        repository="example/toy",
        revision="a" * 40,
        license="MIT",
        files=tuple(
            PinnedFile(name, len(content), hashlib.sha256(content).hexdigest())
            for name, content in CONTENTS.items()
        ),
    )


@pytest.fixture
def toy_manifest_path(tmp_path, snapshot):
    for name, content in CONTENTS.items():
        (tmp_path / name).write_bytes(content)
    path = tmp_path / MANIFEST_NAME
    path.write_text(json.dumps({"repository": snapshot.repository, "revision": snapshot.revision}))
    return path


def test_intact_snapshot_is_accepted(toy_manifest_path, snapshot):
    assert verify_snapshot(toy_manifest_path, snapshot) == toy_manifest_path.parent


def test_single_bit_flip_is_rejected(toy_manifest_path, snapshot):
    weights = toy_manifest_path.parent / "weights.bin"
    content = bytearray(weights.read_bytes())
    content[1000] ^= 1
    weights.write_bytes(content)
    with pytest.raises(SnapshotError, match="SHA-256"):
        verify_snapshot(toy_manifest_path, snapshot)


def test_truncated_file_is_rejected(toy_manifest_path, snapshot):
    weights = toy_manifest_path.parent / "weights.bin"
    weights.write_bytes(weights.read_bytes()[:-1])
    with pytest.raises(SnapshotError, match="bytes"):
        verify_snapshot(toy_manifest_path, snapshot)


def test_missing_file_is_rejected(toy_manifest_path, snapshot):
    (toy_manifest_path.parent / "weights.bin").unlink()
    with pytest.raises(SnapshotError, match="missing"):
        verify_snapshot(toy_manifest_path, snapshot)


def test_symlink_is_rejected(toy_manifest_path, snapshot):
    weights = toy_manifest_path.parent / "weights.bin"
    weights.rename(toy_manifest_path.parent / "elsewhere.bin")
    weights.symlink_to("elsewhere.bin")
    with pytest.raises(SnapshotError, match="regular file"):
        verify_snapshot(toy_manifest_path, snapshot)


def test_wrong_revision_is_rejected(toy_manifest_path, snapshot):
    other = dataclasses.replace(snapshot, revision="b" * 40)
    with pytest.raises(SnapshotError, match="revision"):
        verify_snapshot(toy_manifest_path, other)


@pytest.mark.parametrize("content", ["{", "[]", "[" * 200_000, " " * (MAX_MANIFEST_BYTES + 1)])
def test_malformed_manifest_is_rejected(toy_manifest_path, snapshot, content):
    toy_manifest_path.write_text(content)
    with pytest.raises(SnapshotError, match="manifest"):
        verify_snapshot(toy_manifest_path, snapshot)


def test_the_pin_is_chosen_by_repository(toy_manifest_path, snapshot, monkeypatch):
    monkeypatch.setitem(manifest.PINNED_SNAPSHOTS, snapshot.repository, snapshot)
    assert verify_snapshot(toy_manifest_path) == toy_manifest_path.parent


@pytest.mark.parametrize("repository", ["someone/other-model", None, 7])
def test_unknown_repository_is_rejected(toy_manifest_path, repository):
    toy_manifest_path.write_text(json.dumps({"repository": repository, "revision": "a" * 40}))
    with pytest.raises(SnapshotError, match="not a supported model"):
        verify_snapshot(toy_manifest_path)


def test_every_pin_names_its_own_files():
    for repository, pinned in manifest.PINNED_SNAPSHOTS.items():
        assert pinned.repository == repository
        assert len(pinned.revision) == 40
        assert {file.name for file in pinned.files} >= {"config.json", "model.safetensors"}
