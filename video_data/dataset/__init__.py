"""Bounded Parquet batches with atomic publication and replay-safe cursors."""
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
import os
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq

from ..schema import SCHEMAS
from ..sources import atomic_json, read_json


@contextmanager
def writer_lock(root):
    root = Path(root).resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    path = root.parent / ("." + root.name + ".writer.lock")
    with path.open("a+b") as stream:
        if not stream.tell():
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Dataset already has an active writer: {root}") from exc
        yield


def put(path, name, rows):
    path = Path(path)
    table = pa.Table.from_pylist(rows, SCHEMAS[name])
    tmp = path.with_suffix("." + uuid4().hex + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)


class Dataset:
    def __init__(self, root):
        self.root = Path(root)

    @property
    def state(self):
        path = self.root / "cursor.json"
        return read_json(path) if path.exists() else {"chunks": [], "last_frame_id": -1}

    def table(self, name, filters=None, columns=None, frame_id=None):
        root_path = self.root / f"{name}.parquet"
        if root_path.exists():
            yield from pq.ParquetFile(root_path).iter_batches(columns=columns)
        chunks = self.state["chunks"]
        if frame_id is not None:
            from bisect import bisect_left
            index = bisect_left(chunks, f"{frame_id:012d}")
            chunks = chunks[index:index+1]
        for chunk in chunks:
            path = self.root / "parts" / chunk / f"{name}.parquet"
            if path.exists():
                for batch in pq.read_table(path, filters=filters, columns=columns).to_batches():
                    yield batch
        if name == "annotations":
            for path in sorted((self.root / "annotations").glob("*.parquet")):
                yield from pq.ParquetFile(path).iter_batches(columns=columns)

    def rows(self, name, filters=None, columns=None, frame_id=None):
        for batch in self.table(name, filters, columns, frame_id):
            yield from batch.to_pylist()


class Writer:
    def __init__(self, root, settings, resume):
        self.dataset = Dataset(root)
        self.root = self.dataset.root
        self.root.mkdir(parents=True, exist_ok=resume)
        (self.root / "parts").mkdir(exist_ok=True)
        settings_path = self.root / "settings.json"
        if settings_path.exists():
            if read_json(settings_path) != settings:
                raise ValueError("Existing dataset settings or media identity differ")
        else:
            atomic_json(settings_path, settings)
        self.cursor = self.dataset.state
        self.rows = defaultdict(list)

    def add(self, name, row):
        self.rows[name].append(row)

    def flush(self, frame_id, time_us):
        if not self.rows:
            return
        chunk = f"{frame_id:012d}-{uuid4().hex[:8]}"
        target = self.root / "parts" / chunk
        target.mkdir()
        for name, rows in self.rows.items():
            put(target / f"{name}.parquet", name, rows)
        self.cursor = dict(chunks=[*self.cursor["chunks"], chunk], last_frame_id=frame_id,
                           last_time_us=time_us)
        atomic_json(self.root / "cursor.json", self.cursor)
        self.rows.clear()

    def metadata(self, name, rows):
        put(self.root / f"{name}.parquet", name, rows)
