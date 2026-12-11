"""Hidden paired Pool Endless evaluation with a common external chooser schedule."""

from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
import json
from queue import Empty, Queue
from statistics import fmean, median
from threading import Thread
from time import perf_counter

import numpy as np

from .v4_collect import MAX_FLAGS, play
from .v4_policy import FORMATIONS


PROFILES = tuple(FORMATIONS)


class EvaluationBatcher:
    """One inference thread batches ready decisions from independent engine sessions."""

    def __init__(self, model, workers):
        self.model, self.workers = model, workers
        self.requests = Queue()
        self.thread = Thread(target=self.run)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.requests.put(None)
        self.thread.join()

    def choose(self, obs, mask, uniforms=None):
        legal = np.flatnonzero(mask)
        if len(legal) <= 1:
            return int(legal.item())
        result = Future()
        self.requests.put((obs, mask, result, uniforms))
        return result.result()

    def run(self):
        while (first := self.requests.get()) is not None:
            pending = [first]
            end = perf_counter() + .002
            try:
                while len(pending) < self.workers and (left := end - perf_counter()) > 0:
                    pending.append(self.requests.get(timeout=left))
            except Empty:
                pass
            observations, masks, replies, uniforms = zip(*pending)
            try:
                batch = {k: np.stack([o[k] for o in observations]) for k in observations[0]}
                if uniforms[0] is None:
                    actions = self.model.choose_batch(batch, np.stack(masks))
                else:
                    actions = self.model.choose_batch(batch, np.stack(masks), uniforms=np.stack(uniforms))
            except Exception as error:
                for reply in replies:
                    reply.set_exception(error)
            else:
                for reply, action in zip(replies, actions):
                    reply.set_result(int(action))


def profile_for(seed):
    return PROFILES[seed % len(PROFILES)]


def summary(rows):
    flags = [row["flags"] for row in rows]
    groups = defaultdict(list)
    plants, actions = Counter(), Counter()
    formations = defaultdict(list)
    for row in rows:
        groups[row["selector"]].append(row["flags"])
        for choice, following in zip(row["choices"], [*row["choices"][1:], {"flags": row["flags"]}]):
            deck = ",".join(f"{c}:{i}" if i >= 0 else str(c) for c, i in choice["deck"])
            formations[deck].append(following["flags"] - choice["flags"])
        plants.update(row["plants"])
        actions.update(row["actions"])
    return {
        "games": len(rows), "valid": len(rows) > 0 and all(r["outcome"] in {"lost", "flag_cap"} for r in rows),
        "mean_flags": fmean(flags), "median_flags": median(flags), "max_flags": max(flags),
        "reach_rate": {str(n): sum(flag >= n for flag in flags) / len(flags) for n in (2, 4, 6, 8, 10)},
        "outcomes": dict(Counter(row["outcome"] for row in rows)),
        "truncation_rate": fmean(r["outcome"] != "lost" for r in rows),
        "mean_battle_seconds": fmean(r["battle_ticks"] for r in rows) / 100.,
        "mean_fire_lanes": fmean(r["mean_fire_lanes"] for r in rows),
        "active_wait_fraction": fmean(r["active_wait_fraction"] for r in rows),
        "failure_lanes": dict(Counter(str(r["failure_lane"] or "unknown") for r in rows if r["outcome"] == "lost")),
        "by_selector": {key: dict(games=len(v), mean_flags=fmean(v), max_flags=max(v)) for key, v in groups.items()},
        "by_actual_deck": {key: dict(stages=len(v), mean_flags_in_stage=fmean(v)) for key, v in formations.items()},
        "plants": dict(plants), "actions": dict(actions),
    }


def paired(a, b, seed=42):
    left = {r["seed"]: r["flags"] for r in a}
    right = {r["seed"]: r["flags"] for r in b}
    if left.keys() != right.keys():
        raise ValueError("Paired cohorts use different seeds")
    delta = np.array([left[s] - right[s] for s in sorted(left)])
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, (10000, len(delta))).mean(1)
    return dict(games=len(delta), mean_delta_flags=float(delta.mean()),
                bootstrap_95=np.quantile(draws, (.025, .975)).tolist(),
                wins_ties_losses=[int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())])


def evaluate(name, seeds, *, exe, workers, q=None, legacy=None, output, max_flags=MAX_FLAGS, storage=None):
    started = perf_counter()

    def run(seed):
        profile = None if name == "legacy-ppo" else profile_for(seed)
        behavior = "ppo" if name == "legacy-ppo" else profile
        return play(behavior, seed, exe=exe, legacy=legacy, q=policy, profile=profile,
                    forced_wait=1, max_flags=max_flags)[1]

    manager = EvaluationBatcher(q, workers) if q is not None and workers > 1 else nullcontext(q)
    with (output.open("x", encoding="utf-8") as stream, manager as policy,
          ThreadPoolExecutor(workers) as work):
        rows = []
        for row in work.map(run, seeds):
            row["policy"] = name
            print(json.dumps(row), file=stream, flush=True)
            rows.append(row)
            if storage is not None and storage.check():
                raise OSError("Free disk space fell below the configured limit during evaluation")
    result = summary(rows)
    result["wall_seconds"] = perf_counter() - started
    print(json.dumps({"evaluation": name, "file": output.name, **{k: result[k] for k in
                     ("mean_flags", "max_flags", "mean_fire_lanes", "truncation_rate", "games", "wall_seconds")}}),
          flush=True)
    return rows, result


def main():
    import argparse
    from pathlib import Path

    from .env import DEFAULT_EXE
    from .experiment_storage import experiment, sha256
    from .ppo_model import cpu_threads, load_model
    from .storage import ROOT, atomic_json
    from .v4_collect import LEGACY, TEST_SEED

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--legacy", type=Path, default=LEGACY)
    parser.add_argument("--test-games", type=int, default=50)
    parser.add_argument("--max-flags", type=int, default=MAX_FLAGS)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.test_games < 50 or min(args.workers, args.max_flags) < 1:
        parser.error("At least 50 seeds and positive game/worker limits are required")
    args.scratch, args.key_step = False, []
    cpu_threads()
    started = perf_counter()
    with experiment(args, "offline-v4-holdout-baselines") as guard:
        seeds = list(range(TEST_SEED, TEST_SEED + args.test_games))
        legacy = load_model(args.legacy)
        config = dict(engine_sha256=sha256(args.exe), legacy_sha256=sha256(args.legacy),
                      test_seeds=seeds, workers=args.workers, max_flags=args.max_flags,
                      decision_frames=50, evaluation_forced_wait=1, auto_sun=True)
        atomic_json(args.output / "config.json", config)
        result = {}
        for name in ("dynamic-rule", "legacy-ppo"):
            output = args.output / f"test-{name}.jsonl"
            _, evaluation = evaluate(name, seeds, exe=args.exe, workers=args.workers, legacy=legacy,
                                     max_flags=args.max_flags, output=output, storage=guard)
            result[name] = dict(**evaluation, sha256=sha256(output))
        atomic_json(args.output / "summary.json", dict(**config, results=result, wall_seconds=perf_counter() - started))
        results = ROOT / "results" / args.output.name
        results.mkdir(exist_ok=False)
        for source in (*args.output.glob("*.json"), *args.output.glob("*.jsonl")):
            (results / source.name).write_bytes(source.read_bytes())


if __name__ == "__main__":
    main()
