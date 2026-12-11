"""C full-frame inference through the V17 detection interface."""
from pathlib import Path
from time import perf_counter

from ..sources import read_json
from .detect import Detection
from .part_inference import Graph, suppress
from .registry import CLASS_ID


class BasicDetector:
    def __init__(self, config, workers, timings):
        self.config = read_json(config)
        self.graph = Graph(Path(self.config['model']), workers)
        for actual, expected in [('sha256', 'sha256'), ('size', 'input_hw'), ('strides', 'strides')]:
            if self.graph.meta[actual] != self.config[expected]:
                raise ValueError(f'C-Basic graph mismatch for {actual}')
        self.timings = timings
        self.masks = []

    def detect(self, image, **_):
        start = perf_counter()
        h, w = image.shape[:2]
        window = (0, 0, w, h)
        transform, output = self.graph.forward(image, window)
        after = perf_counter()
        settings = self.config
        before = self.graph.decode_arrays(image.shape, window, 'full', settings['decode_floor'],
                                          transform, output, include_parts=False,
                                          observable_gate=settings['observable'])['entity']
        hits = suppress(before, w, {})
        self.masks = [((x, y, x+item.bitmap.shape[1], y+item.bitmap.shape[0]), item.bitmap)
                      for item in hits if item.bitmap is not None and item.score >= settings['score']
                      for x, y in [item.origin]]
        result = []
        for hit in hits:
            confidence = float(hit.probabilities.max())
            kind = CLASS_ID.get(hit.category)
            if settings['class_score'] is not None and confidence < settings['class_score']:
                kind = None
            clipped = hit.box[0] <= 0 or hit.box[1] <= 0 or hit.box[2] >= w or hit.box[3] >= h
            result.append(Detection(hit.box, kind, hit.score, 'c_basic_full', clipped,
                                    confidence, hit.observable, hit.lane, hit.anchor))
        self.timings['zombie_forward'] += after-start
        self.timings['zombie_postprocess'] += perf_counter()-after
        return result
