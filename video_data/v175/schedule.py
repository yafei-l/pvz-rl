"""Schedule independent native shards within one bounded generator run."""
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
import shutil
from time import time

from ..sources import atomic_json, read_json

BYTES_PER_FRAME = 2_000_000


def size(root):
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def location(root, job):
    return root/("act" if job["role"] == "act" else "visual")/job["split"]/job["id"]


def validate_jobs(jobs):
    ids, seeds = set(), {}
    for job in jobs:
        key = job["id"]
        partition = ("act" if job["role"] == "act" else "visual", job["split"])
        if (not key or Path(key).name != key or key in (".","..") or key in ids
                or job["role"] not in ("static","evidence","act")
                or job["split"] not in ("train","validation","test") or job["frames"] < 1):
            raise ValueError(f"Invalid or repeated task: {job}")
        if seeds.setdefault(job["seed"],partition) != partition:
            raise ValueError(f"Seed {job['seed']} crosses independent partitions")
        ids.add(key)


def shard_bytes(path):
    return size(path)+sum(size(p) for p in path.parent.glob(path.name+".pending*"))


def schedule(jobs, root, identity, capture, *, workers, retries, resume, max_bytes, free_fraction, stop_file=None):
    status = root/"generation.json"
    if status.exists() and not resume:
        raise FileExistsError(status)
    prior = read_json(status) if status.exists() else {}
    if prior and prior["fingerprint"] != identity:
        raise ValueError("Generation inputs changed; use a fresh output root")
    results = prior.get("results", {})
    validate_jobs(jobs+[r["job"] for k,r in results.items()
                        if "job" in r and k not in {job["id"] for job in jobs}])
    queue = deque((job,1) for job in jobs)
    running = {}
    occupied = size(root)
    selected = {job["id"] for job in jobs}

    def publish():
        summary = {state:sum(results.get(key, {}).get("state","queued") == state for key in selected)
                   for state in ("complete","failed","running","queued","capacity")}
        atomic_json(status, {"results":results,"fingerprint":identity,"planned_jobs":len(jobs),
                             "selected_progress":summary,"workers":workers,"retries":retries})

    with ThreadPoolExecutor(max_workers=workers) as pool:
        while queue or running:
            while queue and len(running)<workers:
                if stop_file is not None and stop_file.exists():
                    queue.clear()
                    break
                job, attempt = queue[0]
                path = location(root, job)
                reuse = resume and path.is_dir()
                reserve = 0 if reuse else job["frames"]*BYTES_PER_FRAME
                outstanding = sum(info[2] for info in running.values())
                disk = shutil.disk_usage(root)
                capacity = (occupied + outstanding + reserve <= max_bytes
                            and disk.free >= disk.total*free_fraction + outstanding + reserve)
                if not (reuse or capacity):
                    if running:
                        break
                    queue.popleft()
                    results[job["id"]] = {"state":"capacity","attempts":attempt-1,"job":job,
                                           "reason":"Output cap or free-space reserve reached"}
                    publish()
                    continue
                queue.popleft()
                before = shard_bytes(path)
                future = pool.submit(capture, job, resume or attempt > 1)
                running[future] = (job,attempt,reserve,path,before,reuse)
                results[job["id"]] = {"state":"running","attempts":attempt,"job":job}
                publish()
            if not running:
                continue
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                job,attempt,_,path,before,reuse = running.pop(future)
                occupied += shard_bytes(path)-before
                record = {"attempts":attempt,"job":job,"finished_at":time()}
                try:
                    manifest = future.result()
                    record.update(state="complete",frames=manifest["frames"],seconds=manifest["seconds"],reused=reuse)
                except Exception as exc:
                    record.update(state="failed",reason=f"{type(exc).__name__}: {exc}")
                    if attempt <= retries and not reuse:
                        queue.append((job,attempt+1))
                        record["state"] = "queued"
                results[job["id"]] = record
                print(job["id"], record["state"], flush=True)
            publish()
    return all(results.get(key, {}).get("state") == "complete" for key in selected)
