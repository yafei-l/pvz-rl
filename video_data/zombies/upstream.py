"""Pins for the official detector and tracker sources."""
from pathlib import Path
import sys
import tarfile

ROOT = Path("build/v17/upstream")
YOLOX = ROOT / "YOLOX-0.3.0"
YOLOX_ARCHIVE_SHA256 = "972ddb9cb13d508fac3738e814449327cec29bc55fbd8a125c67d9080edfc02d"
NANO_COCO_SHA256 = "cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b"
BYTETRACK_COMMIT = "d1bf0191adff59bc8fcfeaa0b33d3d1642552a99"
BYTETRACK = ROOT / "bytetrack-d1bf019"


def load_yolox(path=YOLOX):
    from ..sources import digest

    path = Path(path)
    archive = path.parent / "yolox-0.3.0.tar.gz"
    if not archive.is_file() or digest(archive) != YOLOX_ARCHIVE_SHA256:
        raise ValueError("Expected verified official YOLOX 0.3.0 and its license")
    if not path.exists():
        with tarfile.open(archive, "r:gz") as source:
            source.extractall(path.parent, filter="data")
    if not (path / "LICENSE").is_file():
        raise ValueError(f"Missing pinned YOLOX source and license: {path}")
    sys.path.insert(0, str(path.resolve()))
    from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead
    return YOLOX, YOLOPAFPN, YOLOXHead
