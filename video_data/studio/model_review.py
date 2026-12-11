"""CPU detection and per-frame review cache shared by the video workbench."""
from collections import OrderedDict
import json

import cv2

from scripts.v17_6_preview_zm import Detector
from .review_assets import ROOT, weight_identity

NOTES = ROOT / "runs/perception/notes.jsonl"


def write_review_note(entry):
    NOTES.parent.mkdir(parents=True, exist_ok=True)
    with NOTES.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return NOTES


def file_version(path):
    stat = path.stat()
    return path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def normalize(image):
    height, width = image.shape[:2]
    if (width, height) == (800, 600):
        return image
    scale = min(800/width, 600/height)
    width, height = max(1, round(width*scale)), max(1, round(height*scale))
    scaled = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    x, y = (800-width)//2, (600-height)//2
    return cv2.copyMakeBorder(scaled, y, 600-height-y, x, 800-width-x,
                              cv2.BORDER_CONSTANT, value=(114, 114, 114))


class Predictions:
    def __init__(self):
        self.weights = {}
        self.frames = OrderedDict()

    def run(self, frame_identity, image, selections):
        results, errors = {}, {}
        for name, (path, automatic) in selections.items():
            try:
                if path is None:
                    raise ValueError("没有可用的已发布最佳权重，请刷新或手动选取")
                version = file_version(path), automatic
                if name not in self.weights or self.weights[name][0] != version:
                    digest, verified = weight_identity(path, automatic)
                    detector = Detector(path, name, best_only=automatic)
                    if file_version(path) != version[0]:
                        raise ValueError("权重正在更新，请重试")
                    score = detector.score
                    report = path.parent / f"validation-{detector.epoch:03}.json"
                    if score is None and detector.cursor == 0 and report.is_file() and verified:
                        weight_identity(report, True)
                        score = json.loads(report.read_text(encoding="utf8")).get("score")
                    self.weights[name] = version, detector, digest, verified, score
                _, detector, digest, verified, score = self.weights[name]
                key = frame_identity, name, digest
                cached = key in self.frames
                if not cached:
                    self.frames[key] = detector.predict(image)
                hits, duration = self.frames[key]
                self.frames.move_to_end(key)
                if len(self.frames) > 24:
                    self.frames.popitem(last=False)
                results[name] = dict(hits=hits, duration=duration, cached=cached, path=path, digest=digest,
                                     verified=verified, epoch=detector.epoch, cursor=detector.cursor,
                                     score=score, best=detector.score is not None)
            except (OSError, ValueError, RuntimeError, KeyError, EOFError, TypeError) as exc:
                errors[name] = str(exc)
        return results, errors
