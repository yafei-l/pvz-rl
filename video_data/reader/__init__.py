"""PyAV reader. Presentation timestamps govern every media-time operation."""
from dataclasses import dataclass
from fractions import Fraction
from time import perf_counter
from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
import sys

import av


def micros(ticks, base):
    return round(ticks * base * 1_000_000)


@dataclass
class DecodedFrame:
    frame_id: int
    native: av.VideoFrame
    pts: int | None
    time_base: Fraction | None
    video_time_us: int | None
    frame_duration_us: int | None
    corrupt: bool

    def image(self):
        return self.native.to_ndarray(format="bgr24")


class VideoReader:
    def __init__(self, input_path, workers=2, options=None):
        self.input = input_path if hasattr(input_path, "read") else str(input_path)
        self.workers = workers
        self.options = options
        self.failures = []
        self.decode_seconds = 0.0

    def __enter__(self):
        self.container = av.open(self.input, timeout=(15, 25), options=self.options)
        try:
            self.stream = self.container.streams.video[0]
            self.stream.codec_context.thread_count = self.workers
            start = self.stream.start_time
            self.origin_us = None if start is None else micros(start, self.stream.time_base)
        except BaseException:
            self.container.close()
            raise
        return self

    def __exit__(self, *exc):
        self.container.close()

    def seek(self, video_time_us):
        origin = (self.origin_us or 0) + video_time_us
        target = int(Fraction(origin, 1_000_000) / self.stream.time_base)
        self.container.seek(target, stream=self.stream, backward=True)

    def frames(self):
        pending = None
        index = 0
        last_time = None
        packets = iter(self.container.demux(self.stream))
        while True:
            before = perf_counter()
            try:
                packet = next(packets)
            except StopIteration:
                self.decode_seconds += perf_counter() - before
                break
            except av.FFmpegError as exc:
                self.failures.append(dict(time_us=last_time, stage="demux", error=str(exc)))
                raise
            try:
                frames = packet.decode()
            except av.FFmpegError as exc:
                self.failures.append(dict(time_us=last_time, stage="decode", error=str(exc)))
                continue
            finally:
                self.decode_seconds += perf_counter() - before
            for frame in frames:
                pts, base = frame.pts, frame.time_base
                stamp = None if pts is None or base is None else micros(pts, base)
                if stamp is not None and self.origin_us is None:
                    self.origin_us = stamp
                time_us = None if stamp is None else stamp - self.origin_us
                duration = micros(frame.duration, base) if frame.duration and base else None
                if frame.is_corrupt:
                    self.failures.append(dict(time_us=time_us, stage="frame", error="corrupt"))
                current = DecodedFrame(index, frame, pts, base, time_us, duration, frame.is_corrupt)
                if pending is not None:
                    if pending.frame_duration_us is None and None not in (pending.video_time_us, time_us):
                        delta = time_us - pending.video_time_us
                        pending.frame_duration_us = delta if delta > 0 else None
                    yield pending
                pending = current
                index += 1
                last_time = time_us
        if pending is not None:
            yield pending

    def at(self, time_us):
        self.seek(time_us)
        last = None
        for frame in self.frames():
            last = frame
            if frame.video_time_us is not None and frame.video_time_us >= time_us:
                break
        if last is None:
            raise EOFError("No video frame found")
        return last


def media_info(reader):
    stream = reader.stream
    duration = (micros(stream.duration, stream.time_base) if stream.duration is not None
                else reader.container.duration)
    return dict(width=stream.width, height=stream.height, codec=stream.codec_context.name,
                average_rate=str(stream.average_rate) if stream.average_rate else None,
                time_base=str(stream.time_base), duration_us=duration, start_time=stream.start_time,
                declared_frame_count=stream.frames or None)


def ffmpeg_binary():
    exe = shutil.which("ffmpeg") or next(Path("build/v16/tools").glob("**/ffmpeg.exe"), None)
    if exe:
        return str(Path(exe).resolve())
    from imageio_ffmpeg import get_ffmpeg_exe
    return get_ffmpeg_exe()


class SequentialPipe:
    """Expose only read to PyAV so it does not try to seek a Windows pipe."""
    def __init__(self, pipe):
        self.pipe = pipe

    def read(self, size):
        return self.pipe.read(size)


@contextmanager
def open_reader(source, workers, options=None, dash=False):
    if not dash:
        with VideoReader(source, workers, options) as reader:
            yield reader
        return
    args = [ffmpeg_binary(), "-nostdin", "-v", "error", "-rw_timeout", "15000000",
            "-protocol_whitelist", "http,https,tcp,tls,crypto"]
    if options and options.get("headers"):
        args.extend(("-headers", options["headers"]))
    args.extend(("-i", str(source), "-map", "0:v:0", "-c:v", "copy", "-f", "matroska", "pipe:1"))
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0) as child:
        try:
            with VideoReader(SequentialPipe(child.stdout), workers) as reader:
                yield reader
                if child.poll() is not None and child.returncode:
                    reader.failures.append(dict(time_us=None, stage="demux", error="dash_remux_failed"))
        finally:
            if child.poll() is None:
                child.kill()
