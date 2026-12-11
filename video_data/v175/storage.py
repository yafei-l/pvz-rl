"""Exact FFV1 BGR frame storage and canonical decoding."""
from collections import OrderedDict
from fractions import Fraction
import hashlib
from pathlib import Path

import av
import cv2
import numpy as np

from ..sources import digest


def rgb_sha(bgr):
    return hashlib.sha256(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).hexdigest()


class VideoSink:
    def __init__(self, path, *, threads=2, timing=None):
        self.container = av.open(str(path), "w", format="matroska")
        self.stream = self.container.add_stream("ffv1", rate=20)
        self.stream.width, self.stream.height = 800, 600
        self.stream.pix_fmt = "bgr0"
        self.stream.time_base = Fraction(1, 1000)
        self.stream.codec_context.time_base = Fraction(1, 1000)
        self.stream.codec_context.options = {"level": "3", "slicecrc": "1", "coder": "1"}
        self.stream.codec_context.thread_count = threads
        self.previous = -1
        self.timing = timing

    def write(self, bgr, pts_ms):
        if bgr.shape != (600, 800, 3) or pts_ms <= self.previous:
            raise ValueError("Invalid V17.5 RGB or non-increasing video PTS")
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(bgr), format="bgr24")
        frame.pts = pts_ms
        frame.time_base = Fraction(1, 1000)
        from time import perf_counter

        started = perf_counter()
        packets = self.stream.encode(frame)
        encoded = perf_counter()
        for packet in packets:
            self.container.mux(packet)
        if self.timing is not None:
            self.timing["ffv1_encode"] += encoded-started
            self.timing["mux_write"] += perf_counter()-encoded
        self.previous = pts_ms

    def __enter__(self):
        return self

    def __exit__(self, kind, reason, stack):
        try:
            if kind is None:
                for packet in self.stream.encode():
                    self.container.mux(packet)
        finally:
            self.container.close()


def frames(path):
    with av.open(str(path), "r") as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        if stream.codec_context.name != "ffv1" or stream.codec_context.pix_fmt != "bgr0":
            raise ValueError("Expected V17.5 FFV1/bgr0")
        for row in container.decode(stream):
            yield int(row.pts * row.time_base * 1000), row.to_ndarray(format="bgr24")


# Per-process tiny LRU keeps repeated ROI reads inexpensive without holding a full clip.
_cache = OrderedDict()


def video_frame(path: Path, index, pts_ms):
    path = path.resolve(strict=True)
    st = path.stat()
    key = (path, st.st_size, st.st_mtime_ns, pts_ms)
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key].copy()
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        if stream.codec_context.name != "ffv1" or stream.codec_context.pix_fmt != "bgr0":
            raise ValueError("Frame reference requires FFV1/bgr0")
        target = Fraction(pts_ms, 1000)/stream.time_base
        container.seek(int(target), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts == target:
                image = frame.to_ndarray(format="bgr24")
                _cache[key] = image
                if len(_cache) > 8:
                    _cache.popitem(last=False)
                return image.copy()
            if frame.pts > target:
                break
    raise ValueError(f"Missing exact FFV1 frame {index} at {pts_ms} ms: {path}")


def verify_video(path, labels):
    from itertools import zip_longest

    for actual, label in zip_longest(frames(path), labels):
        if actual is None or label is None or actual[0] != label["video_pts_ms"] or rgb_sha(actual[1]) != label["rgb_sha256"]:
            raise ValueError(f"RGB/PTS mismatch in {path}")
    return digest(path)
