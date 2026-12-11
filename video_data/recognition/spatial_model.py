"""Cached ONNX dual-scale board inference on CPU."""
from pathlib import Path
from time import perf_counter

import numpy as np

from .geometry import affected_cells, dual_tiles, logical_rect
from .model import decode
from .plants import CELL_HEADS
from .states import STATES
from ..sources import digest, read_json

HEADS = dict(CELL_HEADS, special=tuple(STATES), protection_damage=("intact", "light", "heavy"))
ORDER = tuple((r, c) for r in range(1, 7) for c in range(1, 10))


def spatial_metadata(path):
    return read_json(Path(path).with_suffix(".json")) if path else {}


class SpatialModel:
    def __init__(self, path, workers=2):
        import onnxruntime as ort
        path = Path(path)
        self.meta = spatial_metadata(path)
        if self.meta["heads"] != {name: list(values) for name, values in HEADS.items()}:
            raise ValueError("V16.1 model head classes differ from the registry")
        encoder = path.with_name(self.meta["encoder"])
        if digest(encoder) != self.meta["encoder_sha256"]:
            raise ValueError("Unexpected V16.1 encoder fingerprint")
        options = ort.SessionOptions()
        options.intra_op_num_threads = workers
        options.inter_op_num_threads = 1
        self.encoder = ort.InferenceSession(str(encoder), sess_options=options,
                                                providers=["CPUExecutionProvider"])
        self.grid = ort.InferenceSession(str(path), sess_options=options,
                                             providers=["CPUExecutionProvider"])
        self.reset()
        self.cache_hits = self.computed = 0
        self.inference_seconds = 0.

    def reset(self):
        self.features = np.empty((1, 54, 2, 576), dtype=np.float32)
        self.geometry = np.empty((1, 54, 9), dtype=np.float32)
        self.cal = None
        self.last_refresh = None
        self.spatial_features = None

    def predict(self, image, cal, cells, now=None, changed_cells=None):
        if not cells:
            return cells, []
        started = perf_counter()
        refresh = (self.cal != cal or now is None or self.last_refresh is None
                   or now-self.last_refresh >= 1_000_000)
        if refresh:
            changed = set(ORDER)
            self.last_refresh = now
            self.cal = cal
        else:
            changed = affected_cells(cal, [logical_rect(cal, *cell) for cell in (cells if changed_cells is None else changed_cells)])
        indices = [i for i, loc in enumerate(ORDER) if loc in changed]
        if indices:
            patches, geometry = zip(*(dual_tiles(image, cal, *ORDER[i]) for i in indices))
            rgb = np.ascontiguousarray(np.asarray(patches).reshape(-1, 128, 128, 3)[..., ::-1].transpose(0, 3, 1, 2),
                                      dtype=np.float32) / 255
            self.features[0, indices] = self.encoder.run(None, {"rgb": rgb})[0].reshape(-1, 2, 576)
            self.geometry[0, indices] = geometry
        self.computed += len(indices)
        self.cache_hits += 54-len(indices)
        outputs = self.grid.run(None, {"features": self.features, "geometry": self.geometry})
        self.spatial_features = outputs[-1][0]
        # GroupNorm uses the full grid, so recompute its outputs but only publish
        # rows whose pixels or convolution neighborhood had a new observation.
        updated = [i for i, (r,c) in enumerate(ORDER) if any((r+dy,c+dx) in changed
                   for dy in (-1,0,1) for dx in (-1,0,1))]
        fresh = set(updated)
        if len(cells) == 54:
            updated = list(range(54))
        rows = decode([out[0, updated, :] for out in outputs[:-1]], HEADS, HEADS, self.meta,
                      "v16.1_spatial_onnx")
        for index, row in zip(updated, rows):
            if index not in fresh:
                for value in row.values():
                    value["method"] = "cached_spatial_feature"
        self.inference_seconds += perf_counter()-started
        return [ORDER[i] for i in updated], rows
