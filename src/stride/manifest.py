import hashlib
import json
import stat
from dataclasses import dataclass
from pathlib import Path

MANIFEST_NAME = "manifest.json"
WEIGHTS_NAME = "model.safetensors"
MAX_MANIFEST_BYTES = 1 << 20
HASH_CHUNK_BYTES = 1 << 22


class SnapshotError(ValueError):
    pass


@dataclass(frozen=True)
class PinnedFile:
    name: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class PinnedSnapshot:
    repository: str
    revision: str
    license: str
    files: tuple[PinnedFile, ...]


QWEN2_5_0_5B_INSTRUCT = PinnedSnapshot(
    repository="Qwen/Qwen2.5-0.5B-Instruct",
    revision="7ae557604adf67be50417f59c2c2f167def9a775",
    license="Apache-2.0",
    files=(
        PinnedFile(
            "LICENSE",
            11343,
            "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
        ),
        PinnedFile(
            "config.json",
            659,
            "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
        ),
        PinnedFile(
            "generation_config.json",
            242,
            "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
        ),
        PinnedFile(
            "tokenizer.json",
            7031645,
            "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        ),
        PinnedFile(
            "tokenizer_config.json",
            7305,
            "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
        ),
        PinnedFile(
            WEIGHTS_NAME,
            988097824,
            "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
        ),
    ),
)


QWEN2_5_1_5B_INSTRUCT = PinnedSnapshot(
    repository="Qwen/Qwen2.5-1.5B-Instruct",
    revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    license="Apache-2.0",
    files=(
        PinnedFile(
            "LICENSE",
            11343,
            "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
        ),
        PinnedFile(
            "config.json",
            660,
            "98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670",
        ),
        PinnedFile(
            "generation_config.json",
            242,
            "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
        ),
        PinnedFile(
            "tokenizer.json",
            7031645,
            "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        ),
        PinnedFile(
            "tokenizer_config.json",
            7305,
            "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
        ),
        PinnedFile(
            WEIGHTS_NAME,
            3087467144,
            "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
        ),
    ),
)

PINNED_SNAPSHOTS = {
    snapshot.repository: snapshot for snapshot in (QWEN2_5_0_5B_INSTRUCT, QWEN2_5_1_5B_INSTRUCT)
}


def verify_file(path: Path, expected: PinnedFile) -> None:
    try:
        status = path.lstat()
    except FileNotFoundError as error:
        raise SnapshotError(f"{expected.name} is missing") from error
    if not stat.S_ISREG(status.st_mode):
        raise SnapshotError(f"{expected.name} is not a regular file")
    if status.st_size != expected.size_bytes:
        raise SnapshotError(
            f"{expected.name} has {status.st_size} bytes, expected {expected.size_bytes}"
        )
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    if digest.hexdigest() != expected.sha256:
        raise SnapshotError(f"{expected.name} does not match its pinned SHA-256")


def verify_files(directory: Path, snapshot: PinnedSnapshot) -> None:
    for expected in snapshot.files:
        verify_file(directory / expected.name, expected)


def verify_snapshot(manifest_path: Path, snapshot: PinnedSnapshot | None = None) -> Path:
    if manifest_path.stat().st_size > MAX_MANIFEST_BYTES:
        raise SnapshotError(f"manifest exceeds {MAX_MANIFEST_BYTES} bytes")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as error:
        raise SnapshotError("manifest is not valid JSON") from error
    if not isinstance(manifest, dict):
        raise SnapshotError("manifest is not a JSON object")
    if snapshot is None:
        repository = manifest.get("repository")
        if not isinstance(repository, str) or repository not in PINNED_SNAPSHOTS:
            raise SnapshotError(f"manifest repository {repository!r} is not a supported model")
        snapshot = PINNED_SNAPSHOTS[repository]
    for field in ("repository", "revision"):
        expected = getattr(snapshot, field)
        if manifest.get(field) != expected:
            raise SnapshotError(
                f"manifest {field} is {manifest.get(field)!r}, expected {expected!r}"
            )
    directory = manifest_path.parent
    verify_files(directory, snapshot)
    return directory
