"""Artifact lifecycle shared by PPO and behavior cloning."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import traceback
from tempfile import NamedTemporaryFile
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from .storage import GIB, MIB, ROOT, atomic_json, cleanup, file_lock, read_json, safe_path, settings


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_checkpoint(path, data, *, rotate=False):
    with NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(data, stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        loaded = torch.load(temporary, map_location="cpu", weights_only=True)
        if loaded["model"].keys() != data["model"].keys() or loaded.get("step") != data.get("step"):
            raise ValueError(f"Invalid checkpoint: {path}")
        if rotate and path.exists():
            previous = path.with_name("previous.pt")
            if path.is_relative_to(ROOT):
                safe_path(ROOT, previous)
            # Preserve the current latest until the new file passes read verification.
            with NamedTemporaryFile(dir=path.parent, prefix=".previous-", suffix=".tmp", delete=False) as stream:
                copy = Path(stream.name)
            try:
                shutil.copyfile(path, copy)
                copy.replace(previous)
            finally:
                copy.unlink(missing_ok=True)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_rollout(path, batches, indices):
    arrays = {key: np.concatenate([batch["obs"][key] for batch in batches]) for key in batches[0]["obs"]}
    for key in ("mask", "actions", "old_log_prob", "advantage", "return", "reward", "reward_parts", "terminated",
                "truncated", "value", "next_value", "provenance"):
        if key in batches[0]:
            arrays[key] = np.concatenate([batch[key] for batch in batches])
    arrays["mask"] = np.packbits(arrays["mask"], axis=1)
    arrays["worker"] = np.repeat(indices, [len(batch["actions"]) for batch in batches]).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    try:
        with ZipFile(temp, "x", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for key, array in arrays.items():
                with archive.open(key + ".npy", "w") as entry:
                    np.lib.format.write_array(entry, array, allow_pickle=False)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def add_record_arguments(parser):
    parser.add_argument("--record-level", choices=("minimal", "diagnostic", "full"), default="minimal")
    parser.add_argument("--key-step", action="append", type=int, default=[],
                        help="Retain a checkpoint at the first completed update at or past this step")
    parser.add_argument("--scratch", action="store_true", help="Skip formal results archiving and indexing")


def tree_size(root):
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file() and not path.is_symlink())


def provenance():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    sources = {}
    for directory in ("portable", "configs"):
        for path in sorted((ROOT / directory).iterdir()):
            if path.suffix in {".py", ".h", ".inc", ".ps1", ".json"} and not path.name.endswith(".local.json"):
                sources[path.relative_to(ROOT).as_posix()] = sha256(path)
    return {"git_head": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
            "source_sha256": sources}


@contextmanager
def experiment(args, method, *, resume=None):
    args.output = safe_path(ROOT, args.output)
    output = args.output
    if output == ROOT or output.relative_to(ROOT).parts[0] in {'.git', '.venv', 'models', 'portable', 'third_party', 'configs'}:
        raise ValueError("Choose a dedicated experiment output directory")
    rules = settings()
    if args.key_step and (min(args.key_step) < 1 or len(set(args.key_step)) > rules["key_checkpoints"]):
        raise ValueError("Invalid key steps or configured key checkpoint limit exceeded")
    relative = output.relative_to(ROOT)
    if not args.scratch and relative.parts[0] == "checkpoints":
        results = safe_path(ROOT, ROOT / "results" / Path(*relative.parts[1:]))
        if results.exists() and any(results.iterdir()):
            raise ValueError(f"Choose a unique experiment ID; results already exist at {results}")
    output.mkdir(parents=True, exist_ok=True)
    with file_lock(safe_path(ROOT, output / ".training.lock")):
        marker = safe_path(ROOT, output / "run.json")
        existing = any(p.name != ".training.lock" for p in output.iterdir())
        if existing:
            if not marker.is_file() or resume is None or resume.resolve() != output / "latest.pt":
                raise ValueError("Choose a new output directory, or resume this run's latest.pt")
            previous = read_json(marker)
            for item in output.iterdir():
                safe_path(ROOT, item)
            if previous["method"] != method or previous["scratch"] != args.scratch or (output / "final.pt").exists():
                raise ValueError("Finalized or incompatible run; resume into a new output directory")
        guard = RunStorage(output, rules)
        guard.check(force=True, startup=True)
        if not existing:
            atomic_json(marker, {"experiment_id": output.parent.name if output.name in {"ppo", "bc"} else output.name,
                                 "method": method, "scratch": args.scratch, "output": output.relative_to(ROOT).as_posix(),
                                 "storage": rules, **provenance()})
        run = read_json(marker)
        stage = output.name if output.name in {"bc", "ppo"} else None
        log_dir = ROOT / "logs" / run["experiment_id"]
        if stage:
            log_dir /= stage
        if not args.scratch:
            guard.events = safe_path(ROOT, log_dir / "storage.jsonl")
            guard.events.parent.mkdir(parents=True, exist_ok=True)
        guard.emit("started", output=run["output"], method=method)
        try:
            yield guard
        except BaseException:
            guard.emit("failed", traceback=traceback.format_exc())
            raise
        finally:
            guard.check(force=True, finished=True)


class RunStorage:
    def __init__(self, output, rules):
        self.output = output
        self.rules = rules
        self.started_size = tree_size(output)
        self.next_check = 0
        self.warned = False
        self.events = None
        self.paused = False
        self.diagnostic_bytes = (tree_size(output / "rollouts-diagnostic")
                                 if (output / "rollouts-diagnostic").is_dir() else 0)
        self.episodes = {}
        self.diagnostic_memory = 0
        self.best_episode_flags = 0

    def emit(self, event, **details):
        if self.events is not None:
            try:
                with self.events.open("a", encoding="utf-8") as stream:
                    print(json.dumps({"time": time.time(), "event": event, **details}), file=stream)
            except OSError as exc:
                print(f"Storage event log unavailable: {exc}", flush=True)

    def check(self, *, force=False, startup=False, finished=False):
        if not force and time.monotonic() < self.next_check:
            return self.paused
        self.next_check = time.monotonic() + self.rules["check_seconds"]
        free = shutil.disk_usage(self.output).free
        if startup or finished or free < self.rules["warn_free_gib"] * GIB:
            report = cleanup(apply=True)
            if report["files"] or report["skipped"]:
                print(json.dumps({"storage_cleanup": report}), flush=True)
            free = shutil.disk_usage(self.output).free
        delta = tree_size(self.output) - self.started_size
        if free < self.rules["warn_free_gib"] * GIB:
            print(f"Storage warning: {free / GIB:.2f} GiB free", flush=True)
        if delta > self.rules["warn_run_gib"] * GIB and not self.warned:
            print(f"Storage warning: experiment grew by {delta / GIB:.2f} GiB", flush=True)
            self.warned = True
        self.paused = free < self.rules["stop_free_gib"] * GIB
        if startup and self.paused:
            raise OSError("Training paused before launch: free disk space is below the configured stop threshold")
        if finished:
            self.emit("finished", logical_growth=delta, free_bytes=free, paused=self.paused)
            print(f"Experiment output growth: {delta} logical bytes; free: {free} bytes", flush=True)
        return self.paused

    def rotate(self, checkpoint):
        if not self.can_save():
            raise OSError("Insufficient disk reserve to write a verified continuation checkpoint")
        write_checkpoint(safe_path(ROOT, self.output / "latest.pt"), checkpoint, rotate=self.rules["rolling_checkpoints"] == 2)

    def can_save(self):
        return shutil.disk_usage(self.output).free >= self.rules["reserve_free_mib"] * MIB

    def key(self, checkpoint, steps, before, after):
        if any(before < step <= after for step in steps):
            target = self.output / f"key-{after}.pt"
            if target.exists() or len(list(self.output.glob("key-*.pt"))) < self.rules["key_checkpoints"]:
                write_checkpoint(target, checkpoint)

    def record(self, level, batches, indices, step, update, *, key=False):
        if self.paused:
            self.episodes.clear()
            self.diagnostic_memory = 0
        if level == "minimal" or self.paused:
            return
        if level == "full":
            write_rollout(safe_path(ROOT, self.output / "rollouts" / f"step-{step}.npz"), batches, indices)
            return
        early = update <= 8
        noteworthy = any(e["flags"] >= 5 or e["flags"] == 0 for b in batches for e in b["episodes"])
        selected = (update * 2654435761 & 0xffffffff) / 2**32 < self.rules["diagnostic_fraction"]
        if early or key or (noteworthy and self.best_episode_flags == 0) or selected or update % self.rules["diagnostic_every"] == 0:
            self.diagnostic(f"step-{step}.npz", batches, indices)
        self.record_episodes(batches, indices)

    def record_episodes(self, batches, indices):
        """Retain selected actual episodes across rollout boundaries within a bounded buffer."""
        memory_limit = min(64, self.rules["diagnostic_max_mib"]) * MIB
        for batch, worker in zip(batches, indices):
            provenance = batch["provenance"]
            boundaries = np.r_[0, np.flatnonzero(provenance[1:, 0] != provenance[:-1, 0]) + 1, len(provenance)]
            finished = {episode["seed"]: episode for episode in batch["episodes"]}
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                seed = int(provenance[start, 0])
                episode = finished.get(seed)
                sampled = (seed * 2654435761 & 0xffffffff) / 2**32 < self.rules["diagnostic_fraction"]
                if provenance[start, 2] == 0 and (sampled or self.best_episode_flags == 0):
                    self.episodes[seed] = ([], 0)
                if seed in self.episodes:
                    parts, size = self.episodes[seed]
                    arrays = {k: v[start:end] for k, v in batch.items()
                              if isinstance(v, np.ndarray) and v.ndim and len(v) == len(provenance) and k != "rng"}
                    observations = {k: v[start:end] for k, v in batch["obs"].items()}
                    extra = sum(a.nbytes for a in (*arrays.values(), *observations.values()))
                    if self.diagnostic_memory + extra > memory_limit:
                        self.episodes.pop(seed)
                        self.diagnostic_memory -= size
                    else:
                        parts.append({**{k: a.copy() for k, a in arrays.items()},
                                      "obs": {k: a.copy() for k, a in observations.items()}})
                        self.episodes[seed] = (parts, size + extra)
                        self.diagnostic_memory += extra
                if episode:
                    flags = episode["flags"]
                    self.best_episode_flags = max(self.best_episode_flags, flags)
                    if seed in self.episodes:
                        parts, size = self.episodes.pop(seed)
                        self.diagnostic_memory -= size
                        if flags >= 5 or flags <= 1 or sampled:
                            self.diagnostic(f"episode-{seed}-{flags}flags.npz", parts, [worker] * len(parts))

    def diagnostic(self, filename, batches, indices):
        # Uncompressed data size bounds the normal compressed file size, accounting for ZIP headers.
        size = sum(a.nbytes for batch in batches for a in (*batch["obs"].values(), *batch.values())
                   if isinstance(a, np.ndarray)) + 16384
        if self.diagnostic_bytes + size <= self.rules["diagnostic_max_mib"] * MIB:
            path = safe_path(ROOT, self.output / "rollouts-diagnostic" / filename)
            write_rollout(path, batches, indices)
            self.diagnostic_bytes += path.stat().st_size


def archive_run(output):
    run = read_json(output / "run.json")
    if run["scratch"]:
        return output
    prefix = Path(run["output"])
    if prefix.parts[0] != "checkpoints":
        return output
    destination = safe_path(ROOT, ROOT / "results" / Path(*prefix.parts[1:]))
    destination.mkdir(parents=True, exist_ok=True)
    archive_marker = destination / "run.json"
    if archive_marker.exists() and read_json(archive_marker)["output"] != run["output"]:
        raise ValueError(f"Results directory already belongs to another experiment: {destination}")
    if not archive_marker.exists() and any(destination.iterdir()):
        raise ValueError(f"Results directory already contains historical data: {destination}")
    for item in output.iterdir():
        if item.suffix in {".json", ".jsonl", ".csv", ".png"} and item.is_file():
            shutil.copyfile(item, safe_path(ROOT, destination / item.name))
    return destination
