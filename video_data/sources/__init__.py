"""Source manifest and content identity."""
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def remote(value):
    return urlsplit(str(value)).scheme in ("http", "https")


def source_record(input_path, metadata=None, fingerprint=None):
    metadata = metadata or {}
    identity = fingerprint if remote(input_path) else digest(input_path)
    if fingerprint and identity != fingerprint:
        raise ValueError("Source SHA-256 does not match the manifest")
    source_id = metadata.get("source_id") or (
        f"media-{identity[:16]}" if identity else "stream-" +
        hashlib.sha256(str(input_path).encode()).hexdigest()[:16]
    )
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", source_id):
        raise ValueError("source_id must contain only ASCII letters, digits, dot, underscore or dash")
    categories = metadata.get("categories", [])
    if not isinstance(categories, list) or not set(categories) <= set("ABCDEFG"):
        raise ValueError("categories must be a list of A–G labels")
    keys = ("platform", "title", "author", "lineup", "game_version", "game_mode",
            "spawn", "setup", "control", "modifier", "save_load", "edited",
            "speed_changed", "permission", "original_url", "input_kind")
    return dict({key: metadata.get(key) for key in keys}, source_id=source_id,
                input=str(input_path), categories=list(dict.fromkeys(categories)), sha256=identity)
