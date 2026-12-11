"""Optional CPU ONNX recognition. Classes without labelled support abstain."""
from pathlib import Path

import numpy as np

from ..schema import field
from ..sources import read_json
from .plants import CARD_HEADS, CELL_HEADS


def softmax(values):
    z = np.exp(values - values.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


class Model:
    def __init__(self, path=None, workers=2):
        self.session = None
        self.heads = dict(CELL_HEADS, **{"card_" + k: v for k, v in CARD_HEADS.items()})
        if path:
            import onnxruntime as ort
            path = Path(path)
            self.meta = read_json(path.with_suffix(".json"))
            if list(self.meta["heads"]) != list(self.heads):
                raise ValueError("ONNX metadata heads do not match the V16 class registry")
            if any(self.meta["heads"][name] != list(labels) for name, labels in self.heads.items()):
                raise ValueError("ONNX metadata class order does not match V16")
            options = ort.SessionOptions()
            options.intra_op_num_threads = workers
            options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(path), sess_options=options,
                                                providers=["CPUExecutionProvider"])
            if [out.name for out in self.session.get_outputs()] != list(self.heads):
                raise ValueError("Wrong ONNX outputs for V16")

    def predict(self, tiles, keys):
        if not tiles:
            return []
        if self.session is None:
            return [{key: field(uncertainty="model_not_configured") for key in keys} for _ in tiles]
        # Input is RGB in [0, 1]. The network handles normalization.
        array = np.ascontiguousarray(np.stack(tiles)[..., ::-1].transpose(0, 3, 1, 2), dtype=np.float32) / 255
        logits = self.session.run(keys, {"rgb": array})
        return decode(logits, keys, self.heads, self.meta, "mobilenet_v3_small_onnx")


def decode(logits, keys, heads, meta, method):
    rows = [{} for _ in logits[0]]
    for key, scores in zip(keys, logits):
        labels = heads[key]
        if meta["losses"][key] == "bce":
            positive = 1 / (1 + np.exp(-np.clip(scores, -40, 40)))
            probs = np.concatenate([1-positive, positive], axis=1)
        else:
            probs = softmax(scores)
        supports = meta["counts"][key]
        minimum = meta.get("thresholds", {}).get(key, .75)
        for row, scores in zip(rows, probs):
            candidates = np.argsort(-scores)[:3]
            top = int(candidates[0])
            score = float(scores[top])
            present = supports[top] > 0 and sum(count > 0 for count in supports) > 1
            options = dict(score=score, method=method,
                           candidates=[dict(class_id=str(labels[i]), score=float(scores[i])) for i in candidates])
            row[key] = field(labels[top], "observed", **options) if present and score >= minimum else (
                field(uncertainty="no_training_labels" if not present else "score_below_threshold", **options))
    return rows
