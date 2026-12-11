"""Compare trained PPO, random legal actions and fixed-deck rules in hidden games."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from statistics import fmean, median, stdev
from time import perf_counter

import numpy as np
import torch

from .env import DEFAULT_EXE
from .ppo_model import ActorCritic, choose_action, cpu_threads, load_checkpoint
from .rl_env import BATTLE_HZ, COLS, DECK, ROWS, PoolEndlessEnv, RLConfig
from .rl_rule import defense_action


POLICIES = ("random", "ppo_sample", "rule", "ppo_greedy")


def episode(policy, seed, model, seconds, max_decisions, *, config=None, exe=DEFAULT_EXE):
    from .advanced_audit import EpisodeAudit, winner as winning_zombie
    from .rl_rule import observation_action

    started = perf_counter()
    rng = np.random.default_rng(seed)
    torch_rng = torch.Generator().manual_seed(seed + 2**32)
    reward_sum, steps, open_steps, skipped = 0., 0, 0, 0
    cards = Counter()
    planted_rows, planted_cols = Counter(), Counter()
    first_plant = None
    info, first_tick, winner, error = None, 0, None, None
    outcome = "wall_time_limit"
    audit = None
    try:
        with PoolEndlessEnv(exe=exe, config=config or RLConfig(max_decisions=max_decisions), managed=True) as env:
            obs, info = env.reset(seed=seed)
            first_tick = info["battle_tick"]
            if config:
                audit = EpisodeAudit(first_tick)
            while perf_counter() - started < seconds:
                mask = info["action_mask"]
                if policy == "observed_rule":
                    action = observation_action(obs, mask)
                elif policy == "rule":
                    action = defense_action(env._state, mask)
                elif policy == "random":
                    action = int(rng.choice(np.flatnonzero(mask)))
                else:
                    action, _, _ = choose_action(model, obs, mask, greedy=policy.endswith("_greedy"), generator=torch_rng)
                obs, reward, term, trunc, next_info = env.step(action)
                if next_info["invalid_action"] or not env._state["window_hidden"]:
                    raise RuntimeError("Evaluation produced a masked action or a non-hidden window")
                info = next_info
                steps += 1
                reward_sum += reward
                available = bool(mask[1:].any())
                if audit:
                    audit.record(action, available, obs, info)
                open_steps += available
                skipped += available and action == 0
                if action:
                    slot, cell = divmod(action - 1, ROWS * COLS)
                    row, col = divmod(cell, COLS)
                    name = DECK[slot].name
                    cards[name] += 1
                    planted_rows[row] += 1
                    planted_cols[col] += 1
                    if first_plant is None:
                        first_plant = {"card": name, "row": row, "col": col, "decision": steps}
                if term:
                    outcome = "lost"
                    winner = winning_zombie(env._state)
                    break
                if trunc:
                    outcome = info["truncation_reason"]
                    break
    except (OSError, RuntimeError, ValueError) as exc:
        outcome, error = "error", str(exc)
    frames = info["battle_tick"] - first_tick if info else 0
    return {
        "kind": "episode", "policy": policy, "seed": seed, "outcome": outcome, "error": error,
        "flags": info["flags"] if info else None, "stage": info["stage"] if info else None, "decisions": steps,
        "battle_frames": frames, "battle_seconds": frames / BATTLE_HZ, "return": reward_sum,
        "wall_seconds": perf_counter() - started, "placements": dict(cards),
        "plant_opportunities": open_steps, "wait_when_plant_available": skipped, "winner": winner,
        "planted_rows": dict(planted_rows), "planted_cols": dict(planted_cols), "first_plant": first_plant,
        **({"diagnostics": audit.result(info["battle_tick"])} if audit else {}),
    }


def summarize(name, rows):
    usable = [row for row in rows if row["outcome"] != "error"]
    flags = [row["flags"] for row in usable]
    placements = Counter()
    for row in usable:
        placements.update(row["placements"])
    opportunities = sum(row["plant_opportunities"] for row in usable)
    return {
        "kind": "summary", "policy": name, "outcomes": Counter(row["outcome"] for row in rows),
        "observed_flag_distribution": Counter(flags), "mean_flags": fmean(flags) if flags else None,
        "median_flags": median(flags) if flags else None, "sample_sd_flags": stdev(flags) if len(flags) > 1 else None,
        "max_flags": max(flags, default=None),
        "mean_battle_seconds": fmean(row["battle_seconds"] for row in usable) if usable else None,
        "mean_return": fmean(row["return"] for row in usable) if usable else None,
        "mean_plants": sum(placements.values()) / len(usable) if usable else None,
        "placements": placements,
        "wait_fraction_given_plant_legal": sum(row["wait_when_plant_available"] for row in usable) / opportunities
        if opportunities else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, default=20001)
    parser.add_argument("--episodes", type=int, default=20, help="Episodes per policy")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-decisions", type=int, default=4000)
    parser.add_argument("--seconds", type=float, default=120., help="Wall time per episode, checked between requests")
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=POLICIES[:3])
    args = parser.parse_args()
    if (min(args.episodes, args.workers, args.max_decisions) < 1 or not 0 < args.seconds < float("inf") or
            not 0 <= args.first_seed <= args.first_seed + args.episodes - 1 < 2**32 or
            len(set(args.policies)) != len(args.policies)):
        parser.error("Invalid episode count, limits, seed range or policies")
    cpu_threads()
    checkpoint = load_checkpoint(args.checkpoint)
    engine_hash = hashlib.sha256(DEFAULT_EXE.read_bytes()).hexdigest()
    from .env import supports_legacy_policy
    if not supports_legacy_policy(DEFAULT_EXE, checkpoint["engine_sha256"]):
        raise ValueError("The Portable build does not support this checkpoint's legacy interface")
    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    train_seed = checkpoint["config"]["seed"]
    train_seed_end = train_seed + checkpoint["config"]["workers"] * max(checkpoint["worker_episodes"])
    if any(train_seed <= seed < train_seed_end for seed in seeds):
        parser.error("Evaluation seeds overlap the training range")
    model = ActorCritic()
    model.load_state_dict(checkpoint["model"])
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream, ThreadPoolExecutor(args.workers) as executor:
        def emit(record):
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)

        emit({
            "kind": "metadata", "checkpoint_step": checkpoint["step"],
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "engine_sha256": engine_hash, "checkpoint_engine_sha256": checkpoint["engine_sha256"],
            "seeds": seeds, "policies": args.policies, "workers": args.workers,
            "max_decisions": args.max_decisions, "max_flags": 100, "wall_seconds_limit": args.seconds,
            "decision_frames": 50, "deck": [card.name for card in DECK],
        })
        started = perf_counter()
        rows = []
        futures = [
            executor.submit(episode, name, seed, model, args.seconds, args.max_decisions)
            for seed in seeds for name in args.policies
        ]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            emit(row)
            print(f"{row['policy']} seed={row['seed']} flags={row['flags']} {row['outcome']}", flush=True)
        for name in args.policies:
            summary = summarize(name, [row for row in rows if row["policy"] == name])
            emit(summary)
            print(json.dumps(summary), flush=True)
        wall = perf_counter() - started
        emit({"kind": "execution", "wall_seconds": wall,
              "decisions_per_second": sum(row["decisions"] for row in rows) / wall})


if __name__ == "__main__":
    main()
