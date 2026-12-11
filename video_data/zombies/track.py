"""ByteTrack's two-score association with presentation-time motion updates."""
from dataclasses import dataclass
from functools import lru_cache
import importlib.util

import lap
import numpy as np

from ..sources import digest
from .detect import iou
from .registry import CLASSES, compatible
from .upstream import BYTETRACK


@lru_cache(maxsize=1)
def filter_type():
    path = BYTETRACK / "kalman_filter.py"
    wanted = "9842d0dd9957c97e312d42e5789441add55082066d87cc051ac768143a46eb39"
    if digest(path) != wanted or not (BYTETRACK/"LICENSE").is_file():
        raise ValueError("Expected pinned official ByteTrack KalmanFilter")
    spec = importlib.util.spec_from_file_location("pvz_bytetrack_kalman", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.KalmanFilter


def xyah(box):
    x1, y1, x2, y2 = box
    h = max(3., y2-y1)
    return np.array(((x1+x2)/2, (y1+y2)/2, max(3., x2-x1)/h, h))


def bounds(mean):
    x, y, a, h = mean[:4]
    w = max(3., a*h)
    h = max(3., h)
    return (x-w/2, y-h/2, x+w/2, y+h/2)


def anchor(item):
    if item.ground is not None:
        return item.ground
    x1, y1, x2, y2 = item.box
    species = CLASSES[item.class_id] if item.class_id is not None else None
    # Rear wheels or feet determine row. A tall sprite's upper body is irrelevant.
    if species and species.slug in ("zamboni", "catapult", "bobsled"):
        return x1 + .60*(x2-x1), y2-4
    return x1 + .55*(x2-x1), y2-2


def lane(item, yards):
    if item.lane_hint in range(1, 7):
        return item.lane_hint
    x, foot = anchor(item)
    species = CLASSES[item.class_id] if item.class_id is not None else None
    if species and species.slug in ("bungee", "balloon") and not item.clipped:
        return None
    possible = (2, 3) if species and species.lane == "water" else tuple(range(6))
    nearby = sorted((abs(foot-(yards[index]+26)), index+1) for index in possible)
    distance, row = nearby[0]
    if distance > 58 or item.clipped and distance > 28:
        return None
    return row


@dataclass
class Track:
    id: int | str
    detection: object
    mean: np.ndarray | None
    covariance: np.ndarray | None
    state_us: int
    seen_us: int
    lane: int | None
    history_class: int | None
    first_us: int
    age: int = 1
    sightings: int = 1
    last_detection: object | None = None


class Tracker:
    def __init__(self, high=.5, low=.1, new=.6, lost_us=1_000_000):
        self.filter = filter_type()()
        self.high, self.low, self.new, self.lost_us = high, low, new, lost_us
        self.ids = 0
        self.tracks = []
        self.now = None

    def reset(self):
        self.tracks.clear()
        self.now = None

    def propagate(self, stamp):
        if self.now is not None and stamp < self.now:
            self.reset()
        self.now = stamp
        self.tracks = [track for track in self.tracks if stamp-track.seen_us <= self.lost_us]
        for track in self.tracks:
            dt = (stamp-track.state_us)/200_000
            if dt <= 0:
                continue
            self.filter._motion_mat[np.arange(4), np.arange(4)+4] = dt
            track.mean, track.covariance = self.filter.predict(track.mean, track.covariance)
            track.state_us = stamp

    def next(self, stamp, detections, yards):
        self.propagate(stamp)
        if detections is None:
            return self.tracks
        high = [item for item in detections if item.score >= self.high]
        low = [item for item in detections if self.low <= item.score < self.high]
        remaining, unmatched = self.associate(self.tracks, high, yards, stamp, .78)
        recent = [track for track in remaining if stamp-track.seen_us <= 420_000]
        self.associate(recent, low, yards, stamp, .64)
        for item in unmatched:
            if item.score < self.new:
                continue
            self.ids += 1
            mean, covariance = self.filter.initiate(xyah(item.box))
            history_class = (item.class_id if item.class_id is not None and
                             CLASSES[item.class_id].slug not in {"normal", "duck"} else None)
            self.tracks.append(Track(self.ids, item, mean, covariance, stamp, stamp,
                                     lane(item, yards), history_class, stamp))
        return self.tracks

    def associate(self, tracks, detections, yards, stamp, limit):
        if not tracks or not detections:
            return tracks, detections
        lanes = [lane(item, yards) for item in detections]
        costs = np.empty((len(tracks), len(detections)), dtype=np.float64)
        for i, track in enumerate(tracks):
            prior = bounds(track.mean)
            for j, item in enumerate(detections):
                kind = track.detection.class_id
                different_type = kind is not None and item.class_id is not None and not compatible(kind, item.class_id)
                airborne = kind is not None and CLASSES[kind].lane in {"air", "subsurface"}
                change_lane = track.lane is not None and lanes[j] is not None and track.lane != lanes[j]
                cost = 1-iou(prior, item.box)
                costs[i, j] = cost + (.30 if different_type else 0.) + (.16 if change_lane and not airborne else 0.)
        _, assignments, reverse = lap.lapjv(costs, extend_cost=True, cost_limit=limit)
        for i, j in enumerate(assignments):
            if j < 0:
                continue
            track, item = tracks[i], detections[j]
            track.mean, track.covariance = self.filter.update(track.mean, track.covariance, xyah(item.box))
            track.last_detection, track.detection = track.detection, item
            track.seen_us = stamp
            track.age += 1
            track.sightings += 1
            track.lane = lanes[j] or track.lane
            if track.history_class is None and item.class_id is not None and CLASSES[item.class_id].slug not in {"normal", "duck"}:
                track.history_class = item.class_id
        return ([track for i, track in enumerate(tracks) if assignments[i] < 0],
                [item for j, item in enumerate(detections) if reverse[j] < 0])
