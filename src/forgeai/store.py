"""Immutable revisions with atomic updates of the local name pointer."""
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config import identifier
from .portable import read_model, validate


def _replace(path: Path, raw: bytes):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save(root: Path, name: str, document: dict) -> str:
    raw = json.dumps(validate(document), sort_keys=True, allow_nan=False, indent=2).encode()
    if len(raw) > 4 * 1024**2:
        raise ValueError("Model exceeds 4 MiB. Reduce feature and class label sizes.")
    digest = hashlib.sha256(raw).hexdigest()
    folder = root / "models" / identifier(name)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (digest + ".json")
    if path.exists():
        read_model(path, digest)
    else:
        _replace(path, raw)
    _replace(folder / "current", digest.encode("ascii"))
    return digest


def load(root: Path, name: str, revision: str | None = None) -> tuple[dict, str]:
    folder = root / "models" / identifier(name)
    try:
        if revision is None:
            with (folder / "current").open(encoding="ascii") as f:
                revision = f.read(65)
        if not re.fullmatch("[a-f0-9]{64}", revision):
            raise ValueError("Use a full lowercase SHA-256 model revision.")
        return read_model(folder / (revision + ".json"), revision), revision
    except FileNotFoundError as exc:
        raise ValueError(f"Missing model {name!r}. Train it first and check root and revision.") from exc
