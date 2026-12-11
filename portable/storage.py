"""Storage limits and cleanup of artifacts explicitly owned by this code."""
from contextlib import contextmanager
import ctypes
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
from tempfile import NamedTemporaryFile
import time


ROOT = Path(__file__).resolve().parents[1]
PRESERVED_SESSIONS = "build/portable-sessions"
SESSION_BASES = ("build/managed-sessions", "build/studio-sessions", PRESERVED_SESSIONS)
EVIDENCE_SESSIONS = (PRESERVED_SESSIONS, "build/studio-sessions")
SESSION_MARKER = ".pvz-rl-session.json"
COMPILED_CACHE = Path("profile/cache64/compiled")
CLEANUP_LOG = Path("logs/storage-cleanup.jsonl")
GIB = 1024 ** 3
MIB = 1024 ** 2
SESSION_NAME = re.compile(r"session-[a-z0-9_]+\Z")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


@lru_cache(maxsize=4)
def settings(root=ROOT):
    values = read_json(root / "configs/storage.json")
    local = root / "configs/storage.local.json"
    if local.is_file():
        overrides = read_json(local)
        if overrides.keys() - values.keys():
            raise ValueError("Unknown storage setting")
        values.update(overrides)
    for key, value in values.items():
        if key == "diagnostic_fraction":
            if type(value) not in (int, float) or not 0 < value <= 1:
                raise ValueError("diagnostic_fraction must be in (0, 1]")
        elif type(value) is not int or value < (0 if key in {"key_checkpoints", "studio_replays"} else 1):
            raise ValueError(f"Invalid storage setting {key}")
    if not (values["reserve_free_mib"] * MIB < values["stop_free_gib"] * GIB <= values["warn_free_gib"] * GIB):
        raise ValueError("Expected reserve < stop <= warning disk limits")
    if values["rolling_checkpoints"] not in (1, 2):
        raise ValueError("rolling_checkpoints must be 1 or 2")
    return values


def safe_path(root, path):
    """Check each component using lstat so junctions and symlinks are never followed."""
    root = Path(root).absolute()
    if root.resolve() != root:
        raise ValueError(f"Unsafe root: {root}")
    path = Path(os.path.abspath(path))
    relative = path.relative_to(root)
    cursor = root
    for part in relative.parts:
        cursor /= part
        if part.split(":")[0].rstrip(" .") != part:
            raise ValueError(f"Unsafe path: {cursor}")
        try:
            info = cursor.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
            raise ValueError(f"Reparse point: {cursor}")
    return path


def atomic_text(path, content):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", suffix=".tmp",
                            delete=False, mode="w", encoding="utf-8", newline="\n") as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, data):
    atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


@contextmanager
def file_lock(path, *, wait=False):
    # Keep the lock inode in place even after crashes. The OS releases its lock.
    if os.name == "nt":
        import msvcrt
        lock = lambda stream: msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        lock = lambda stream: fcntl.flock(stream, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    with path.open("a+b") as stream:
        stream.seek(0)
        try:
            lock(stream)
        except OSError as exc:
            raise BlockingIOError(f"Storage lock is in use: {path}") from exc
        yield


def pid_alive(pid):
    if type(pid) is not int or pid <= 0:
        return True
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            pass
        return True
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
    handle = kernel.OpenProcess(0x100000, False, pid)
    if not handle:
        return ctypes.get_last_error() != 87
    try:
        return kernel.WaitForSingleObject(handle, 0) != 0
    finally:
        kernel.CloseHandle(handle)


def protected_paths(root):
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode("utf-8").split("\0")
    result = {name.casefold() for name in tracked if name}
    registry = safe_path(root, root / "models/registry.json")
    if registry.exists():
        data = read_json(registry)
        for model in (*data["models"], *data.get("mechanism_pretraining", []), *data.get("groundwork_pretraining", [])):
            result.update(model[field].replace("\\", "/").casefold() for field in
                          ("weights", "resume", "results", "evaluation_file", "final", "dataset") if model.get(field))
    return result


def log_cleanup(root, entries):
    if not entries:
        return
    path = safe_path(root, root / CLEANUP_LOG)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Append one compact line per transaction. Each line includes the paths and byte counts.
    line = json.dumps({"time": time.time(), "removed": entries}, ensure_ascii=True) + "\n"
    with file_lock(safe_path(root, path.with_suffix(".lock")), wait=True):
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line)


def remove_candidate(root, path, reason, protected, *, apply):
    path = safe_path(root, path)
    relative = path.relative_to(root).as_posix()
    key = relative.casefold()
    if any(p == key or p.startswith(key + "/") or key.startswith(p + "/") for p in protected):
        raise ValueError(f"Protected path: {relative}")
    if path.is_dir():
        # Inventory and validate the entire tree before its first mutation.
        files = []
        directories = [path]
        for directory in directories:
            for entry in directory.iterdir():
                info = entry.lstat()
                if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
                    raise ValueError(f"Reparse point: {entry}")
                if stat.S_ISDIR(info.st_mode):
                    directories.append(entry)
                elif stat.S_ISREG(info.st_mode):
                    name = entry.relative_to(path).as_posix()
                    allowed = (name == "registry.regemu"
                               or name.startswith("cache64/compiled/") and entry.suffix in {".compiled", ".compile"}
                               or name.startswith("userdata/") and (entry.suffix in {".dat", ".sav"}
                                   or re.fullmatch(r"game\d+_\d+\.v\d+", entry.name)))
                    if path.name == "compiled" and entry.suffix not in {".compiled", ".compile"}:
                        raise ValueError(f"Unknown compiled-cache artifact: {entry}")
                    if path.name == "profile" and not allowed:
                        raise ValueError(f"Unknown profile artifact: {entry}")
                    files.append((entry, info.st_size))
                else:
                    raise ValueError(f"Unsupported entry: {entry}")
        size = sum(length for _, length in files)
        if apply:
            shutil.rmtree(safe_path(root, path))
    else:
        size = path.stat().st_size
        if apply:
            path.unlink()
    return {"path": relative, "bytes": size, "reason": reason}


def mark_session(root, directory, child=None):
    safe_path(root, directory)
    atomic_json(directory / SESSION_MARKER, {"version": 1, "owner": os.getpid(), "child": child})


def session_cache_cleanup(root, directory, protected, *, apply):
    path = safe_path(root, directory / COMPILED_CACHE)
    if not path.exists():
        return None
    if not path.is_dir():
        raise ValueError(f"Expected a compiled-cache directory: {path}")
    return remove_candidate(root, path, "closed session engine compiled cache", protected, apply=apply)


def finish_session(root, directory, *, clean_exit, child):
    """Called only after wait() and the stdout reader have finished."""
    if directory.parent not in {root / base for base in SESSION_BASES} or not SESSION_NAME.fullmatch(directory.name):
        raise ValueError(f"Unexpected managed session: {directory}")
    protected = protected_paths(root)
    if directory.parent in {root / base for base in EVIDENCE_SESSIONS}:
        entry = session_cache_cleanup(root, directory, protected, apply=True)
        if entry:
            log_cleanup(root, [entry])
        safe_path(root, directory / SESSION_MARKER).unlink(missing_ok=True)
        return

    marker = safe_path(root, directory / SESSION_MARKER)
    atomic_json(marker, {"version": 1, "owner": os.getpid(), "child": child,
                         "preserve_log": True, "preserve_profile": True, "clean_exit": clean_exit})


def preview_historical_replays(root, protected):
    directory = safe_path(root, root / "logs/studio/rolling")
    if not directory.is_dir():
        return []
    closed = []
    for path in directory.iterdir():
        if not SESSION_NAME.fullmatch(path.stem) or path.suffix != ".jsonl":
            continue
        try:
            path = safe_path(root, path)
            # Files appear here only after closing the journal. All other traces live elsewhere.
            closed.append((path.stat().st_mtime_ns, path))
        except (OSError, ValueError):
            continue
    return [remove_candidate(root, path, "closed rolling studio replay beyond retention",
                             protected, apply=False)
            for _, path in sorted(closed, reverse=True)[settings(root)["studio_replays"]:]
            if path.relative_to(root).as_posix().casefold() not in protected]


def cleanup(root=ROOT, *, apply=False):
    protected = protected_paths(root)
    before = shutil.disk_usage(root).free
    entries, skipped = [], []
    bases = [safe_path(root, root / base) for base in SESSION_BASES]
    for directory in (path for base in bases if base.is_dir() for path in base.iterdir()):
        if not SESSION_NAME.fullmatch(directory.name):
            continue
        try:
            marker = safe_path(root, directory / SESSION_MARKER)
            if not marker.is_file() or time.time() - marker.stat().st_mtime < settings(root)["temp_days"] * 86400:
                continue
            data = read_json(marker)
            if (data.get("version") != 1 or data.get("profile_removed") or data.get("preserve_profile") or pid_alive(data.get("owner"))
                    or pid_alive(data.get("child"))):
                continue
            if directory.parent in {root / base for base in EVIDENCE_SESSIONS}:
                entry = session_cache_cleanup(root, directory, protected, apply=apply)
                if entry:
                    entries.append(entry)
                if apply:
                    marker.unlink()
                continue
            try:
                entries.append(remove_candidate(root, directory / "profile",
                                                "expired managed session; keep startup log",
                                                protected, apply=apply))
            except (ValueError, OSError):
                entry = session_cache_cleanup(root, directory, protected, apply=apply)
                if entry:
                    entries.append(entry)
                raise
            if apply:
                atomic_json(marker, {**data, "profile_removed": True})
        except (OSError, ValueError) as exc:
            skipped.append(str(exc))
    historical_replays = []
    if not apply:
        try:
            historical_replays = preview_historical_replays(root, protected)
        except (OSError, ValueError) as exc:
            skipped.append(str(exc))
    checkpoint_root = safe_path(root, root / "checkpoints")
    for marker in (*checkpoint_root.glob("*/run.json"), *checkpoint_root.glob("*/*/run.json")):
        try:
            marker = safe_path(root, marker)
            if read_json(marker).get("output") != marker.parent.relative_to(root).as_posix():
                continue
            lock = safe_path(root, marker.parent / ".training.lock")
            if not lock.is_file():
                continue
            with file_lock(lock):
                for pattern in (".checkpoint-*.tmp", ".previous-*.tmp"):
                    for path in marker.parent.glob(pattern):
                        path = safe_path(root, path)
                        if path.is_file() and time.time() - path.stat().st_mtime >= settings(root)["temp_days"] * 86400:
                            entries.append(remove_candidate(root, path, "expired interrupted checkpoint write",
                                                            protected, apply=apply))
        except BlockingIOError:
            continue
        except (OSError, ValueError) as exc:
            skipped.append(str(exc))
    if apply:
        log_cleanup(root, entries)
    return {"mode": "cleanup" if apply else "dry-run", "files": entries, "skipped": skipped,
            "logical_bytes": sum(entry["bytes"] for entry in entries),
            "historical_replays": historical_replays,
            "historical_replay_bytes": sum(entry["bytes"] for entry in historical_replays),
            "free_bytes_change": shutil.disk_usage(root).free - before if apply else None}
