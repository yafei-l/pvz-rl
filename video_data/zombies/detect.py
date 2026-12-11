"""Persistent ONNX Runtime inference and YOLOX coordinate decoding."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from ..sources import digest, read_json
from .registry import CLASSES


@dataclass(frozen=True)
class Detection:
    box: tuple
    class_id: int | None
    score: float
    source: str = "full"
    clipped: bool = False
    class_score: float | None = None
    observable: float | None = None
    lane_hint: int | None = None
    ground: tuple | None = None


def letterbox(image, size):
    h, w = image.shape[:2]
    scale = min(size/h, size/w)
    new_w, new_h = max(1, int(w*scale)), max(1, int(h*scale))
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[:new_h, :new_w] = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return canvas, scale


@lru_cache(maxsize=4)
def grids(size):
    cells, strides = [], []
    for stride in (8, 16, 32):
        ix, iy = np.meshgrid(np.arange(size//stride), np.arange(size//stride))
        cells.append(np.stack((ix, iy), axis=2).reshape(-1, 2))
        strides.append(np.full((ix.size, 1), stride))
    return np.concatenate(cells).astype(np.float32), np.concatenate(strides).astype(np.float32)


def iou(a, b):
    x = max(0., min(a[2], b[2])-max(a[0], b[0]))
    y = max(0., min(a[3], b[3])-max(a[1], b[1]))
    shared = x*y
    area = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - shared
    return shared/area if area > 0 else 0.


def decode(raw, size, scale, shape, confidence=.1, nms=.72, source="full", offset=(0, 0)):
    grid, stride = grids(size)
    scores = raw[:, 4:5] * raw[:, 5:]
    categories = scores.argmax(axis=1)
    scores = scores[np.arange(len(scores)), categories]
    good = (scores >= confidence) & np.isfinite(raw).all(axis=1)
    if not np.any(good):
        return []
    raw, grid, stride = raw[good], grid[good], stride[good]
    scores, categories = scores[good], categories[good]
    centers = (raw[:, :2] + grid) * stride / scale
    extent = np.exp(np.clip(raw[:, 2:4], -10, 8)) * stride / scale
    boxes = np.concatenate((centers-extent/2, centers+extent/2), axis=1)
    limits = np.array([shape[1], shape[0], shape[1], shape[0]])
    clipped = np.any(boxes < 0, axis=1) | np.any(boxes > limits, axis=1)
    boxes = np.clip(boxes, 0, limits)
    output = []
    for category in np.unique(categories):
        indices = np.flatnonzero((categories == category) & np.all(boxes[:, 2:]-boxes[:, :2] >= 3, axis=1))
        if not len(indices):
            continue
        xywh = np.column_stack((boxes[indices, :2], boxes[indices, 2:]-boxes[indices, :2]))
        keep = (range(len(indices)) if nms is None else
                cv2.dnn.NMSBoxes(xywh.tolist(), scores[indices].tolist(), confidence-1e-6, nms, top_k=256))
        for index in indices[np.asarray(keep, dtype=np.int64).reshape(-1)]:
            x1, y1, x2, y2 = boxes[index]
            output.append(Detection((x1+offset[0], y1+offset[1], x2+offset[0], y2+offset[1]),
                                    int(category), float(scores[index]), source, bool(clipped[index])))
    output.sort(key=lambda item: item.score, reverse=True)
    return output if nms is None else output[:256]


class Detector:
    def __init__(self, model, size=640, workers=2, provider='CPUExecutionProvider'):
        model = Path(model)
        self.metadata = read_json(model.with_suffix(".json"))
        if (self.metadata["classes"] != [entry.slug for entry in CLASSES] or
                self.metadata["sha256"] != digest(model)):
            raise ValueError("Zombie model class order or identity is incompatible")
        if size not in (416, 640):
            raise ValueError("YOLOX-Nano supports 416 or 640 here")
        self.size = size
        options = ort.SessionOptions()
        options.intra_op_num_threads = workers
        options.inter_op_num_threads = 1
        if provider=='CUDAExecutionProvider' and hasattr(ort,'preload_dlls'):
            ort.preload_dlls()
        if provider not in ort.get_available_providers():
            raise ValueError(f'ONNX Runtime provider unavailable: {provider}')
        self.session = ort.InferenceSession(str(model), sess_options=options,
                                            providers=[provider])
        if provider not in self.session.get_providers():
            raise RuntimeError(f'ONNX Runtime failed to activate {provider}')
        self.input = self.session.get_inputs()[0].name

    def run(self, image, *, source="full", offset=(0, 0), confidence=.1):
        padded, scale = letterbox(image, self.size)
        tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        raw = self.session.run(None, {self.input: tensor})[0][0]
        return decode(raw, self.size, scale, image.shape, confidence=confidence, source=source, offset=offset)

    def detect(self, image, *, lost=0, supplement=False):
        result = self.run(image)
        confident = [d for d in result if d.score >= .5]
        dense = sum(any(iou(d.box, other.box) >= .45 for other in confident[:i])
                    for i, d in enumerate(confident)) >= 7
        if supplement and (dense or lost >= 4):
            h, w = image.shape[:2]
            left = w//3 if not confident else max(0, int(np.median([d.box[0] for d in confident]))-160)
            right = min(w, left+min(w, 530))
            for item in self.run(image[:h, left:right], source="overlap_tile", offset=(left, 0)):
                if item.score >= .25 and not any(iou(item.box, d.box) >= .68 for d in result):
                    result.append(item)
        return result
