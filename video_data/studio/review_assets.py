"""Resolve local review samples and published weight identities."""
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path
import re



ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/v17.6/gpu-visual-20261207-ca1e0d8a"
MODELS = ("Z-M", "Z-S") if (RUN / "Z-S/CURRENT").is_file() else ("Z-M",)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
SNAPSHOT = re.compile(r"snapshot-[0-9a-f]{24}")


@dataclass(frozen=True)
class Sample:
    path: Path
    title: str
    truth: tuple = ()
    video: bool = False
    start_us: int = 0
    calibration: Path | None = None



def published(name, run=RUN):
    folder = run / name
    try:
        current = (folder / "CURRENT").read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return None
    if SNAPSHOT.fullmatch(current):
        path = folder / current / "best.pt"
        if path.is_file() and (path.parent / "SHA256SUMS").is_file():
            return path
    return None


def weight_identity(path, require_published):
    manifest = path.parent / "SHA256SUMS"
    expected = None
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf8").splitlines():
            digest, separator, filename = line.partition(" ")
            if separator and filename.lstrip(" *") == path.name:
                expected = digest.lower()
                break
    if require_published and expected is None:
        raise ValueError(f"{path.name} 缺少发布校验记录")
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if expected is not None and expected != digest:
        raise ValueError(f"{path.name} SHA-256 与发布校验记录不符")
    return digest, expected is not None
