"""Independent hidden evaluations for advanced Pool Endless models."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial
import hashlib
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

from .advanced_expert import ENV_CONFIG, TEST_GAME_SEED
from .env import DEFAULT_EXE
from .ppo_evaluate import episode, summarize
from .ppo_model import cpu_threads, load_model


def evaluate(name, model, seeds, workers=4, config=ENV_CONFIG, emit=None, *, exe=DEFAULT_EXE):
    started = perf_counter()
    play = partial(episode, name, model=model, seconds=240, max_decisions=config.max_decisions, config=config, exe=exe)
    with ThreadPoolExecutor(workers) as executor:
        rows = []
        for row in executor.map(play, seeds):
            rows.append(row)
            if emit:
                emit(row)
    summary = summarize(name, rows)
    usable = [r for r in rows if not r["error"]]
    flags = [r["flags"] for r in usable]
    losses = [r for r in usable if r["outcome"] == "lost"]
    lanes = Counter(r["winner"]["row"] + 1 if r["winner"] else "unknown" for r in losses)
    rewards = Counter()
    diagnostics = [r["diagnostics"] for r in usable]
    for d in diagnostics:
        for key, value in d["reward_parts"].items():
            rewards[key] += value
    steps = sum(r["decisions"] for r in usable)
    wave_intervals = [value for d in diagnostics for value in d["wave_intervals_seconds"]]
    summary.update(
        episodes=len(rows),
        reach_rate={str(n): sum(s >= n for s in flags) / len(flags) if flags else None for n in (1, 2, 4, 6, 8, 10)},
        failure_rows={str(lane): count / len(losses) for lane, count in lanes.items()},
        truncation_rate=sum(r["outcome"] not in {"lost", "error"} for r in rows) / len(rows),
        error_rate=sum(r["outcome"] == "error" for r in rows) / len(rows),
        mean_reward_parts={key: value / len(usable) for key, value in rewards.items()},
        mean_wave_seconds=fmean(wave_intervals) if wave_intervals else None,
        high_sun_fraction=sum(d["decisions_sun_at_least_500"] for d in diagnostics) / max(1, steps),
        no_persistent_fire_fraction=sum(d["decisions_without_persistent_fire"] for d in diagnostics) / max(1, steps),
        mean_persistent_fire_lanes=sum(d["persistent_fire_lane_steps"] for d in diagnostics) / max(1, steps),
        wall_seconds=perf_counter() - started,
    )
    if emit:
        emit(summary)
    print(json.dumps(summary, allow_nan=False), flush=True)
    return summary


def score(summary):
    return (summary["error_rate"] == 0, summary["mean_flags"] or 0., summary["mean_battle_seconds"] or 0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, default=TEST_GAME_SEED)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--policy", required=True, help="random, rule, observed_rule or a named model policy")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--register", action="store_true", help="Attach this holdout to its registered model")
    args = parser.parse_args()
    baseline = args.policy in {"random", "rule", "observed_rule"}
    if bool(args.checkpoint) == baseline or min(args.episodes, args.workers) < 1:
        parser.error("Provide a checkpoint for a model policy and positive episode/worker counts")
    if args.first_seed < TEST_GAME_SEED or args.first_seed + args.episodes > 2**32:
        parser.error("Final seeds must be outside the reserved training and validation bands")
    if args.register and not args.checkpoint:
        parser.error("--register requires a model checkpoint")
    cpu_threads()
    model = load_model(args.checkpoint) if args.checkpoint else None
    engine_hash = hashlib.sha256(DEFAULT_EXE.read_bytes()).hexdigest()
    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        def emit(record):
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)

        emit({"kind": "metadata", "policy": args.policy, "seeds": seeds, "engine_sha256": engine_hash,
              "checkpoint": str(args.checkpoint) if args.checkpoint else None,
              "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
              if args.checkpoint else None, "environment": asdict(ENV_CONFIG)})
        result = evaluate(args.policy, model, seeds, args.workers, emit=emit)
    if args.register:
        from .model_registry import register_holdout
        register_holdout(args.checkpoint, args.output, args.policy, seeds, engine_hash, asdict(ENV_CONFIG), result)


if __name__ == "__main__":
    main()
