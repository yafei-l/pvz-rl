"""Project storage inventory and managed cleanup. Default: status."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import heapq
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def walk(root, skipped=None):
    stack = [os.fspath(root)]
    while stack:
        path = stack.pop()
        try:
            with os.scandir(path) as entries:
                for entry in entries:
                    info = entry.stat(follow_symlinks=False)
                    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
                        if skipped is not None:
                            skipped["reparse_points"] += 1
                    elif stat.S_ISDIR(info.st_mode):
                        stack.append(entry.path)
                    elif stat.S_ISREG(info.st_mode):
                        yield entry.path, info.st_size
        except OSError:
            if skipped is not None:
                skipped["unreadable"] += 1
            else:
                raise


def category(path):
    if path.startswith(".git/"):
        return "Git"
    if path.startswith(".venv/"):
        return "Python environment"
    if path.startswith("third_party/msys64/"):
        return "MSYS2 toolchain and package cache"
    if path.startswith("third_party/") or path.startswith("build/portable-source/"):
        return "Third-party sources and archives"
    if path.startswith("logs/studio/") or path.startswith("build/portable-sessions/"):
        return "Sessions and replays"
    if re.match(r"build/portable-(stock|test)-", path):
        return "Test profiles"
    if path.startswith("build/"):
        return "Build products and caches"
    if "/rollouts/" in path or "/rollouts-diagnostic/" in path:
        return "Raw PPO rollouts"
    if path.startswith("checkpoints/offline-v4-") and "/replay/" in path:
        return "V4 offline experience pools"
    if path.startswith("checkpoints/offline-v5-") and any(
            folder in path for folder in ("/replay/", "/special/", "/online-replay/")):
        return "V5 supplemental and online experience pools"
    if path.endswith(".pt"):
        return "Checkpoints including optimizer"
    if path.startswith("logs/") and ("/expert/" in path or path.startswith("logs/advanced-smoke-expert/")):
        return "Expert data"
    return "Other"


def inventory(root, duplicates=False, min_duplicate_bytes=1):
    sizes, divisions, counts, skipped = Counter(), Counter(), Counter(), Counter()
    top_files = []
    by_size = defaultdict(list)
    for name, size in walk(root, skipped):
        relative = name[len(os.fspath(root)) + 1:].replace(os.sep, "/")
        parts = relative.split("/")
        for i in range(1, len(parts)):
            sizes["/".join(parts[:i])] += size
        if len(parts) == 1:
            sizes[relative] += size
        group = category(relative)
        divisions[group] += size
        counts[group] += 1
        if len(top_files) < 20:
            heapq.heappush(top_files, (size, relative))
        else:
            heapq.heappushpop(top_files, (size, relative))
        if duplicates and size >= min_duplicate_bytes:
            by_size[size].append(relative)
    result = {
        "bytes": sum(divisions.values()), "files": sum(counts.values()),
        "disk": shutil.disk_usage(root)._asdict(), "skipped": dict(skipped),
        "root_entries": {k: v for k, v in sizes.most_common() if "/" not in k},
        "categories": {k: {"bytes": v, "files": counts[k]} for k, v in divisions.most_common()},
        "top_files_or_dirs": sorted(
            [*top_files, *((v, k + "/") for k, v in sizes.items() if "/" in k or (root / k).is_dir())],
            reverse=True,
        )[:20],
        "top_files": sorted(top_files, reverse=True),
    }
    if duplicates:
        def group(item):
            size, relatives = item
            groups = defaultdict(list)
            unreadable = 0
            for relative in relatives:
                try:
                    with (root / relative).open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    groups[digest].append(relative)
                except OSError:
                    unreadable += 1
            return ([(size * (len(paths) - 1), size, digest, paths)
                     for digest, paths in groups.items() if len(paths) > 1], unreadable)

        matched = []
        with ThreadPoolExecutor(max_workers=4) as workers:
            items = ((size, paths) for size, paths in by_size.items() if len(paths) > 1)
            for found, unreadable in workers.map(group, items):
                matched.extend(found)
                skipped["unreadable"] += unreadable
        matched.sort(reverse=True)
        result["duplicates"] = {
            "min_file_bytes": min_duplicate_bytes,
            "groups": len(matched), "copies_beyond_one": sum(len(g[3]) - 1 for g in matched),
            "extra_logical_bytes": sum(g[0] for g in matched),
            "largest_groups": [{"extra_bytes": total, "size": size, "sha256": digest,
                                "count": len(paths), "examples": paths[:6]}
                               for total, size, digest, paths in matched[:20]],
        }
        result["skipped"] = dict(skipped)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--status", action="store_true")
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--cleanup", action="store_true")
    parser.add_argument("--duplicates", action="store_true", help="Read and hash same-sized nonempty files")
    parser.add_argument("--duplicate-min-bytes", type=int, default=1,
                        help="Only hash files at least this large when checking duplicates")
    args = parser.parse_args()
    if args.duplicate_min_bytes < 1:
        parser.error("--duplicate-min-bytes must be positive")
    if args.dry_run or args.cleanup:
        from portable.storage import cleanup
        result = cleanup(ROOT, apply=args.cleanup)
    else:
        result = inventory(ROOT, args.duplicates, args.duplicate_min_bytes)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
