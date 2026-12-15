import hashlib
import json
import os
import re
import secrets
import tempfile
from pathlib import Path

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


def load_keys(path: Path) -> dict[str, str]:
    try:
        tenants = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_repeats)
    except KeyFileError:
        raise
    except (OSError, ValueError, RecursionError) as error:
        raise KeyFileError(f"cannot read the key file: {error}") from error
    if not isinstance(tenants, dict) or not tenants:
        raise KeyFileError("the key file must map at least one name to a key digest")
    for tenant, stored in tenants.items():
        if not TENANT_NAME.fullmatch(tenant):
            raise KeyFileError(f"invalid name in the key file: {tenant!r}")
        if not isinstance(stored, str) or not DIGEST.fullmatch(stored):
            raise KeyFileError(f"invalid key digest for {tenant}")
    names = {stored: tenant for tenant, stored in tenants.items()}
    if len(names) != len(tenants):
        raise KeyFileError("two names in the key file have the same key")
    return names


def add_key(path: Path, tenant: str) -> str:
    if not TENANT_NAME.fullmatch(tenant):
        raise KeyFileError("a name needs 1 to 64 of a-z, 0-9, - and _, starting with a-z or 0-9")
    tenants = {}
    if path.exists():
        tenants = {name: stored for stored, name in load_keys(path).items()}
    if tenant in tenants:
        raise KeyFileError(f"{tenant} already has a key")
    key = KEY_PREFIX + secrets.token_urlsafe(SECRET_BYTES)
    tenants[tenant] = digest(key)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(tenants, file, indent=2)
            file.write("\n")
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise
    return key
