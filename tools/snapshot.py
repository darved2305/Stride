import argparse
import json
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

from stride.loading import read_header
from stride.manifest import (
    MANIFEST_NAME,
    PINNED_SNAPSHOTS,
    QWEN2_5_0_5B_INSTRUCT,
    WEIGHTS_NAME,
    PinnedSnapshot,
    verify_files,
    verify_snapshot,
)

REQUEST_TIMEOUT_SECONDS = 60


def file_url(snapshot: PinnedSnapshot, name: str) -> str:
    return f"https://huggingface.co/{snapshot.repository}/resolve/{snapshot.revision}/{name}"


def download(url: str, destination: Path) -> None:
    with (
        urllib.request.urlopen(url, timeout=REQUEST_TIMEOUT_SECONDS) as response,
        destination.open("xb") as file,
    ):
        shutil.copyfileobj(response, file, length=1 << 20)


def tensor_inventory(weights_path: Path) -> dict[str, dict]:
    descriptors, _ = read_header(weights_path)
    return {
        name: {"dtype": descriptor.dtype, "shape": list(descriptor.shape)}
        for name, descriptor in sorted(descriptors.items())
    }


def build_manifest(directory: Path, snapshot: PinnedSnapshot) -> dict:
    return {
        "repository": snapshot.repository,
        "revision": snapshot.revision,
        "license": snapshot.license,
        "files": [
            {
                "name": file.name,
                "url": file_url(snapshot, file.name),
                "size_bytes": file.size_bytes,
                "sha256": file.sha256,
            }
            for file in snapshot.files
        ],
        "tensors": tensor_inventory(directory / WEIGHTS_NAME),
    }


def acquire(destination: Path, snapshot: PinnedSnapshot) -> Path:
    manifest_path = destination / MANIFEST_NAME
    if destination.exists():
        verify_snapshot(manifest_path, snapshot)
        return manifest_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / "snapshot"
        staging.mkdir()
        for file in snapshot.files:
            print(f"fetching {file.name} ({file.size_bytes} bytes)", file=sys.stderr)
            download(file_url(snapshot, file.name), staging / file.name)
        verify_files(staging, snapshot)
        manifest = build_manifest(staging, snapshot)
        (staging / MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(destination)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--model", choices=sorted(PINNED_SNAPSHOTS), default=QWEN2_5_0_5B_INSTRUCT.repository
    )
    arguments = parser.parse_args()
    print(acquire(arguments.out, PINNED_SNAPSHOTS[arguments.model]))


if __name__ == "__main__":
    main()
