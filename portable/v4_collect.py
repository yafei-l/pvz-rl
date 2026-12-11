"""Collect hidden native Pool Endless episodes and preserve their policy provenance."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import partial
import json
from pathlib import Path
import time

from .advanced_audit import winner
from .env import DEFAULT_EXE
from .experiment_storage import experiment, sha256, tree_size
from .ppo_model import cpu_threads, load_model
from .storage import ROOT, atomic_json, settings
from .v3_env import ACTIONS, PoolV3
from .v4_policy import BEHAVIORS, DAMAGE, Behavior
from .v4_replay import Replay, ReplayWriter


LEGACY = Path("checkpoints/advanced-v2/ppo/best.pt")
DATA_SEED = 42000000
VALIDATION_SEED = 52000000
TEST_SEED = 62000000
MAX_FLAGS = 11
WAIT = 8


def play(name, seed, *, exe=DEFAULT_EXE, legacy=None, q=None, profile=None, keep=False,
         forced_wait=WAIT, max_flags=MAX_FLAGS, seconds=240, epsilon=0., behavior=None):
    started = time.perf_counter()
    env = PoolV3(exe=exe, max_flags=max_flags)
    behavior = behavior or Behavior(name, seed, legacy=legacy, q=q, profile=profile, epsilon=epsilon)
    sources, kinds, plants, flags, deck_steps = (Counter() for _ in range(5))
    covers = active_wait = opportunities = steps = battle = ticks = 0
    time_limit = False
    trajectory, choices = [], []
    previous_deck = None
    try:
        obs, mask = env.reset(seed)
        initial = env.state["board"]
        if initial["sun"] != 50 or initial["plant_details"] or not env.state["window_hidden"]:
            raise RuntimeError("Expected a normal hidden, empty 50-sun start")
        while not env.done:
            state = env.state
            board = state["board"]
            phase = state["phase"]
            time_limit = time_limit or time.perf_counter() - started >= seconds
            index, source = behavior.choose(state, obs, mask)
            action = ACTIONS[index]
            if phase == "battle":
                cards = tuple(tuple(map(int, c)) for c in obs["card_codes"])
                deck_key = ",".join(f"{c}:{i}" if i >= 0 else str(c) for c, i in cards)
                if deck_key != previous_deck:
                    choices.append(dict(flags=board["flags"], stage=board["stage"], deck=cards,
                                        preview=preview, battle_tick=state["battle_tick"]))
                    previous_deck = deck_key
                deck_steps[deck_key] += 1
                battle += 1
                sources[source] += 1
                kinds[action.kind] += 1
                flags[board["flags"]] += 1
                covers += len({p["row"] for p in board["plant_details"] if p["type"] in DAMAGE and not p["asleep"]})
                if mask[1:].any():
                    opportunities += 1
                    active_wait += index == 0
                if action.kind == "plant":
                    seed_id, imitate = map(int, obs["card_codes"][action.slot])
                    plants[f"{seed_id}:{imitate}" if imitate >= 0 else str(seed_id)] += 1
            else:
                preview = state["chooser"]["preview"]
            t = env.step(index, policy_source=source, forced_wait=forced_wait,
                         truncate=time_limit and phase == "battle")
            if keep:
                trajectory.append(t)
            obs, mask = t.next_state, t.next_action_mask
            steps += 1
            ticks += t.ticks if phase == "battle" else 0
        last = env.state
        adjudication = winner(last) if t.terminated else None
        row = dict(seed=seed, behavior=name, selector=behavior.profile, flags=last["board"]["flags"],
                   initial="normal-50-sun", choices=choices, outcome="lost" if t.terminated else (
                       "wall_time_limit" if time_limit else "flag_cap"),
                   battle_ticks=last["battle_tick"], decisions=battle, raw_grid_steps=ticks,
                   chooser_steps=steps - battle, sources=dict(sources), actions=dict(kinds), plants=dict(plants),
                   flag_steps=dict(flags), deck_steps=dict(deck_steps), mean_fire_lanes=covers / max(1, battle),
                   active_wait_fraction=float(active_wait / max(1, opportunities)),
                   failure_lane=adjudication["row"] + 1 if adjudication else None,
                   wall_seconds=time.perf_counter() - started)
        return trajectory, row
    finally:
        env.close()


def measure(replay, started, profiles, games):
    shards = replay.manifest["shards"]
    active_games = [game for s in shards for game in s["games"]]
    result = dict(rows=sum(s["rows"] for s in shards), eligible_battle=replay.count,
                  logical_shard_bytes=sum(s["bytes"] for s in shards),
                  decoded_array_bytes=sum(s["array_bytes"] for s in shards),
                  replay_cache_initial_bytes=replay.memory,
                  seconds=time.perf_counter() - started, behaviors=profiles,
                  collected_games=len(games), retained_games=len(active_games),
                  complete_games=sum(g["outcome"] == "lost" for g in active_games),
                  outcomes=dict(Counter(g["outcome"] for g in active_games)))
    for key in ("actions", "plants", "sources", "flag_steps", "deck_steps"):
        total = Counter()
        for row in active_games:
            total.update(row[key])
        result[key] = dict(total)
    by_behavior = Counter()
    for row in active_games:
        by_behavior[row["behavior"]] += row["decisions"]
    result["behavior_steps"] = dict(by_behavior)
    result["raw_grid_steps"] = sum(g["raw_grid_steps"] for g in active_games)
    result["actual_battle"] = sum(g["decisions"] for g in active_games)
    result["deck_sets"] = len({tuple(sorted(map(tuple, choice["deck"]))) for g in active_games for choice in g["choices"]})
    result["battle_steps_per_second"] = result["actual_battle"] / result["seconds"]
    result["bytes_per_100k"] = round(result["logical_shard_bytes"] * 100000 / result["actual_battle"])
    result["decoded_bytes_per_100k"] = round(result["decoded_array_bytes"] * 100000 / result["actual_battle"])
    result["proportions"] = {k: v / result["actual_battle"] for k, v in by_behavior.items()}
    return result


def collect(args, guard):
    started = time.perf_counter()
    deadline = started + args.seconds
    writer = ReplayWriter(args.output / "replay", args.capacity, args.max_mib << 20, args.shard_rows)
    legacy = load_model(args.legacy)
    profiles = args.behaviors.split(",") if args.behaviors else BEHAVIORS
    if not set(profiles).issubset(BEHAVIORS):
        raise ValueError("Unknown collection policy")
    config = dict(engine_sha256=sha256(args.exe), legacy_sha256=sha256(args.legacy), behavior=list(profiles),
                  seed_from=args.seed, target_battle=args.steps, seconds=args.seconds, workers=args.workers,
                  max_flags=args.max_flags, forced_wait=args.forced_wait, auto_sun=True, decision_frames=50,
                  max_mib=args.max_mib, capacity=args.capacity, shard_rows=args.shard_rows)
    atomic_json(args.output / "config.json", config)
    runner = partial(play, exe=args.exe, legacy=legacy, keep=True, forced_wait=args.forced_wait, max_flags=args.max_flags)
    games, pending = [], {}
    submitted = decisions = 0
    with ThreadPoolExecutor(args.workers) as executor, (args.output / "games.jsonl").open("x", encoding="utf-8") as log:
        while True:
            while (len(pending) < args.workers and decisions < args.steps and time.perf_counter() < deadline
                   and not guard.check()):
                policy = profiles[submitted % len(profiles)]
                seed = args.seed + submitted
                future = executor.submit(runner, policy, seed, seconds=max(1, min(240, deadline - time.perf_counter())))
                pending[future] = (policy, seed)
                submitted += 1
            if not pending:
                break
            complete, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
            for future in complete:
                policy, seed = pending.pop(future)
                try:
                    trace, row = future.result()
                except Exception as error:
                    record = dict(seed=seed, behavior=policy, error=repr(error))
                    print(json.dumps(record), file=log, flush=True)
                    print(json.dumps(record), flush=True)
                    if submitted <= args.workers or submitted - len(games) >= 2 * args.workers:
                        raise
                    continue
                writer.add(trace, row)
                decisions += row["decisions"]
                games.append(row)
                print(json.dumps(row), file=log, flush=True)
                print(f"episode={row['seed']} policy={row['behavior']} flags={row['flags']} total={decisions}", flush=True)
    writer.flush()
    report = measure(Replay(writer.root), started, list(profiles), games)
    report["config"] = config
    report["failures"] = submitted - len(games)
    report["logical_growth"] = tree_size(args.output)
    atomic_json(args.output / "collection.json", report)
    if not args.scratch:
        results = ROOT / "results" / args.output.name
        results.mkdir(exist_ok=False)
        for filename in ("run.json", "config.json", "collection.json", "games.jsonl"):
            (results / filename).write_bytes((args.output / filename).read_bytes())
    print(json.dumps(report), flush=True)


def main():
    storage = settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300000)
    parser.add_argument("--seconds", type=int, default=2100)
    parser.add_argument("--capacity", type=int, default=storage["offline_replay_rows"])
    parser.add_argument("--max-mib", type=int, default=storage["offline_replay_mib"])
    parser.add_argument("--shard-rows", type=int, default=8192)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=DATA_SEED)
    parser.add_argument("--forced-wait", type=int, default=WAIT)
    parser.add_argument("--max-flags", type=int, default=MAX_FLAGS)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--legacy", type=Path, default=LEGACY)
    parser.add_argument("--behaviors")
    parser.add_argument("--scratch", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.seconds, args.workers, args.shard_rows, args.forced_wait, args.max_flags) < 1:
        parser.error("positive limits are required")
    if not 0 <= args.seed < VALIDATION_SEED or args.seed + args.steps + args.workers >= VALIDATION_SEED:
        parser.error("collection seeds must precede the separate validation band")
    args.key_step = []
    cpu_threads()
    with experiment(args, "offline-v4-collection") as guard:
        collect(args, guard)


if __name__ == "__main__":
    main()
