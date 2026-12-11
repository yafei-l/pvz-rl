"""Persist per-shard verification and coverage, bound to published bytes."""
import hashlib
import json
from pathlib import Path
from time import monotonic, time

from .storage import verify_video
from ..sources import atomic_json, digest, read_json

INTEGRITY_RULE = "pvz-native-integrity-1"


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_stamp(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Expected a regular published file: {path}")
    stat = path.stat()
    return [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns]


def stamps(path, names):
    for name in names:
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or not (path/rel).resolve().is_relative_to(path.resolve()):
            raise ValueError(f"Unsafe shard file: {name}")
    return {name:file_stamp(path/name) for name in names}


def content(manifest):
    return {field:manifest.get(field) for field in ("plan","frames","storage","files","labels_file",
                "labels_sha256","actions_sha256","version","supervision_version","fingerprint","series_hashes")}


def integrity(path, manifest, rows, receipt_path):
    files = manifest["files"]
    labels = manifest["labels_file"]
    if files.get(labels) != manifest["labels_sha256"] or files.get("actions.json") != manifest.get("actions_sha256"):
        raise ValueError(f"Label or action sidecar identity mismatch: {path}")
    identity = {"rule":INTEGRITY_RULE,"shard":str(path.resolve()),"content":content(manifest),
                "files":stamps(path,files)}
    checks = ["all_file_sha256","label_count_and_source"]
    if manifest["storage"] == "ffv1":
        checks.append("ffv1_exact_rgb_pts")
    if receipt_path and receipt_path.is_file():
        prior = read_json(receipt_path)
        if (prior.get("identity"),prior.get("checks"),prior.get("result")) == (identity,checks,"pass"):
            return True
    current = rows()
    if manifest["storage"] == "ffv1" and verify_video(path/"rgb.mkv",current) != files["rgb.mkv"]:
        raise ValueError(f"Video hash mismatch: {path}")
    for name, expected in files.items():
        if manifest["storage"] == "ffv1" and name == "rgb.mkv":
            continue
        if digest(path/name) != expected:
            raise ValueError(f"Bad shard bytes: {path}/{name}")
    if stamps(path,files) != identity["files"]:
        raise ValueError(f"Shard changed during integrity verification: {path}")
    if receipt_path:
        atomic_json(receipt_path,dict(identity=identity,checks=checks,result="pass",checked_at=time()))
    return False


class Progress:
    def __init__(self, phase, shards, frames, path=None):
        self.phase,self.shards,self.frames,self.path = phase,shards,frames,path
        self.done = self.processed = self.reused = self.checked = self.anomalies = 0
        self.start = self.last = monotonic()
        self.previous = 0
        self.rate = 0.0

    def report(self, name, *, force=False):
        now = monotonic()
        if not force and now-self.last < 5:
            return
        delta = self.processed-self.previous
        if now-self.last >= 1 and delta:
            self.rate = delta/(now-self.last)
            self.last,self.previous = now,self.processed
        elapsed = now-self.start
        speed = self.rate or self.processed/max(elapsed,.001)
        payload = dict(phase=self.phase,shards=self.done,total_shards=self.shards,frames=self.processed,
                       total_frames=self.frames,reused=self.reused,checked=self.checked,anomalies=self.anomalies,
                       current=name,frames_per_second=round(speed,2),seconds=round(elapsed,1),
                       eta_seconds=round((self.frames-self.processed)/speed,1) if speed else None)
        if self.path:
            atomic_json(self.path,payload)
        print(json.dumps(payload,ensure_ascii=False),flush=True)
