import hashlib
import json
import os
import re
import secrets
import sys
import tempfile
from pathlib import Path

from stride.tenants import Tenant

KEY_PREFIX = "sk-stride-"
SECRET_BYTES = 32
TENANT_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
DIGEST = re.compile(r"[0-9a-f]{64}")


class KeyFileError(ValueError):
    pass


def digest(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()


def reject_repeats(pairs: list[tuple[str, object]]) -> dict:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise KeyFileError("a name appears twice in the key file")
    return values


def parse_tenant(name: str, entry: object) -> tuple[str, Tenant]:
    values = {"key": entry} if isinstance(entry, str) else entry
    if not isinstance(values, dict):
        raise KeyFileError(f"invalid entry for {name}")
    stored = values.get("key")
    if not isinstance(stored, str) or not DIGEST.fullmatch(stored):
        raise KeyFileError(f"invalid key digest for {name}")
    limits = {item: value for item, value in values.items() if item != "key"}
    if unknown := sorted(limits.keys() - {"weight", "most_open", "tokens_per_minute"}):
        raise KeyFileError(f"unknown settings for {name}: {', '.join(unknown)}")
    try:
        return stored, Tenant(name, **limits)
    except ValueError as error:
        raise KeyFileError(f"{name}: {error}") from error


def read_entries(path: Path) -> dict[str, object]:
    try:
        entries = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_repeats)
    except KeyFileError:
        raise
    except (OSError, ValueError, RecursionError) as error:
        raise KeyFileError(f"cannot read the key file: {error}") from error
    if not isinstance(entries, dict) or not entries:
        raise KeyFileError("the key file must map at least one name to a key digest")
    return entries


def load_keys(path: Path) -> dict[str, Tenant]:
    entries = read_entries(path)
    tenants = {}
    for name, entry in entries.items():
        if not TENANT_NAME.fullmatch(name):
            raise KeyFileError(f"invalid name in the key file: {name!r}")
        stored, tenant = parse_tenant(name, entry)
        if stored in tenants:
            raise KeyFileError("two names in the key file have the same key")
        tenants[stored] = tenant
    return tenants


class KeyFile:
    def __init__(self, path: Path):
        self._path = path
        self._version = self._read_version()
        self._tenants = load_keys(path)

    def _read_version(self) -> tuple[int, int, int] | None:
        try:
            status = self._path.stat()
        except OSError:
            return None
        return status.st_ino, status.st_size, status.st_mtime_ns

    def tenants(self) -> dict[str, Tenant]:
        version = self._read_version()
        if version != self._version:
            self._version = version
            try:
                self._tenants = load_keys(self._path)
            except KeyFileError as error:
                print(f"keeping the previous keys: {error}", file=sys.stderr)
        return self._tenants


def add_key(path: Path, tenant: str) -> str:
    if not TENANT_NAME.fullmatch(tenant):
        raise KeyFileError("a name needs 1 to 64 of a-z, 0-9, - and _, starting with a-z or 0-9")
    entries = {}
    if path.exists():
        load_keys(path)
        entries = read_entries(path)
    if tenant in entries:
        raise KeyFileError(f"{tenant} already has a key")
    key = KEY_PREFIX + secrets.token_urlsafe(SECRET_BYTES)
    entries[tenant] = digest(key)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(entries, file, indent=2)
            file.write("\n")
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise
    return key
