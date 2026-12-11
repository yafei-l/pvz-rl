"""Runtime adapter for validated sequence and joint cannon models."""
from collections import defaultdict, deque
from pathlib import Path
from time import perf_counter

import numpy as np

from .geometry import cob_pair_rect, tile
from .model import softmax
from .spatial_model import ORDER
from .states import SPECIALS, STATES
from ..schema import field
from ..sources import digest, read_json


class Animation:
    def __init__(self, path, spatial, workers):
        import onnxruntime as ort
        self.meta = read_json(path.with_suffix(".json"))
        if self.meta["spatial_sha256"] != digest(spatial) or self.meta["model_sha256"] != digest(path):
            raise ValueError("Temporal model fingerprint does not match this spatial encoder")
        self.classes = tuple(self.meta["states"])
        if len(set(self.classes)) != len(self.classes):
            raise ValueError("Temporal model has repeated output labels")
        self.allowed = set(self.meta["verified_states"])
        self.session = None
        self.seconds = 0.
        if self.allowed:
            options = ort.SessionOptions()
            options.intra_op_num_threads = workers
            self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        self.history = defaultdict(lambda: deque(maxlen=8))

    def apply(self, rows, vectors, now):
        if self.session is None or now is None:
            return
        started = perf_counter()
        batch, positions = [], []
        for pos, cell in rows.items():
            subject = cell["subject"]["value"]
            if not set(SPECIALS.get(subject, ())) & self.allowed or cell["occlusion"]["value"] == "heavy":
                self.history.pop(pos, None)
                continue
            if cell["subject"].get("method") == "cached_spatial_feature":
                continue
            current = vectors[ORDER.index(pos)].copy()
            history = self.history[pos]
            if history and (history[-1][1] != subject or now-history[-1][0] > 2_000_000):
                history.clear()
            if not history or now-history[-1][0] >= 100_000:
                history.append((now, subject, current))
            samples = np.zeros((8,128), dtype=np.float32)
            delta = np.zeros(8,dtype=np.float32)
            valid = np.zeros(8,dtype=np.float32)
            previous = None
            for index, (stamp, _, f) in enumerate(history, 8-len(history)):
                samples[index] = f
                valid[index] = 1.
                delta[index] = 0 if previous is None else (stamp-previous)/1e6
                previous = stamp
            batch.append((samples,delta,valid,current))
            positions.append((pos, history[0][0], subject))
        if batch:
            values = self.session.run(None, {key:np.stack(x) for key,x in zip(
                ("features","delta","valid","current"), zip(*batch))})[0]
            for (pos, start, subject), probability in zip(positions, softmax(values)):
                best = int(probability.argmax())
                name = self.classes[best]
                if name in self.allowed and name in SPECIALS[subject] and probability[best] >= .78:
                    rows[pos]["temporal_special"] = field(name,"inferred",score=float(probability[best]),
                                  method="verified_animation_gru", basis_start_us=start,basis_end_us=now)
        self.seconds += perf_counter()-started


class CannonPair:
    def __init__(self, path, spatial):
        self.meta = read_json(path)
        if self.meta["spatial_sha256"] != digest(spatial):
            raise ValueError("Cannon pair model belongs to a different spatial model")
        self.weights = np.asarray(self.meta["weights"], dtype=np.float32)

    def predict(self, image, cal, pairs, encoder):
        if not pairs:
            return {}
        rgb = np.ascontiguousarray(np.stack([tile(image,cob_pair_rect(cal,*loc))
                for loc in pairs])[...,::-1].transpose(0,3,1,2), dtype=np.float32)/255
        features = encoder.run(None, {"rgb": rgb})[0]
        logits = features @ self.weights + self.meta["bias"]
        return {loc:float(prob) for loc,prob in zip(pairs,1/(1+np.exp(-np.clip(logits,-40,40))))}
