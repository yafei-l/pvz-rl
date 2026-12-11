"""Record fixed-deck rule demonstrations from hidden Pool Endless games."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .env import DEFAULT_EXE
from .rl_env import DECK, N_ACTIONS, PoolEndlessEnv, RLConfig
from .rl_rule import defense_action, observation_action


TRAIN_EXPERT_SEED = 3000000
VALID_EXPERT_SEED = 4000000
PPO_SEED = 5000000
VALID_GAME_SEED = 7000000
TEST_GAME_SEED = 8000000
ENV_CONFIG = RLConfig(max_decisions=4000, reward_per_wave=.02, reward_per_body_hp=.000006)
REWARD_NAMES = ("survival", "flags", "loss", "waves", "damage")


def collect(root, split, worker, workers, count, start_seed, config):
    started = perf_counter()
    seed = start_seed + worker
    actions = np.zeros(N_ACTIONS, dtype=np.int64)
    opportunities = disagreements = done = 0
    columns = {}
    chunk = 0

    def append(name, value):
        columns.setdefault(name, []).append(value)

    def flush():
        nonlocal chunk
        if columns:
            data = {name: np.asarray(values) for name, values in columns.items()}
            np.savez_compressed(root / f"{split}-{worker}-{chunk:03}.npz", **data)
            columns.clear()
            chunk += 1

    with PoolEndlessEnv(config=config, managed=True) as env:
        obs, info = env.reset(seed=seed)
        while done < count:
            mask = info["action_mask"]
            action = observation_action(obs, mask)
            different = bool(action != defense_action(env._state, mask))
            disagreements += different
            actions[action] += 1
            opportunities += bool(mask[1:].any())
            for name, value in obs.items():
                append(name, value)
            append("mask", np.packbits(mask))
            append("action", np.int16(action))
            append("raw_rule_disagrees", np.bool_(different))
            append("seed", np.uint32(seed))
            append("tick", np.int32(info["battle_tick"]))
            obs, reward, term, trunc, info = env.step(action)
            if info["invalid_action"] or not env._state["window_hidden"]:
                raise RuntimeError("Expert action was illegal or the engine was visible")
            append("reward_parts", np.array([info["reward_parts"][key] for key in REWARD_NAMES], np.float32))
            append("damage", np.int32(info["observed_body_damage"]))
            append("flags", np.int16(info["flags"]))
            append("end", np.uint8(term + 2 * trunc))
            done += 1
            if len(columns["action"]) == 2048:
                flush()
                print(f"Expert {split} worker={worker} steps={done}/{count}", flush=True)
            if done < count and (term or trunc):
                seed += workers
                obs, info = env.reset(seed=seed)
        flush()
    return {"split": split, "worker": worker, "count": done, "first_seed": start_seed + worker,
            "last_seed": seed, "actions": actions.tolist(), "legality_opportunities": opportunities,
            "teacher_disagreements_with_raw_v1": disagreements, "seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--validation-steps", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-decisions", type=int, default=ENV_CONFIG.max_decisions)
    args = parser.parse_args()
    if min(args.steps, args.validation_steps) < args.workers or min(args.workers, args.max_decisions) < 1:
        parser.error("Invalid decision limits or worker count")
    args.output.mkdir(parents=True)
    config = RLConfig(**{**asdict(ENV_CONFIG), "max_decisions": args.max_decisions})
    started = perf_counter()
    with ProcessPoolExecutor(args.workers) as executor:
        jobs = [
            executor.submit(collect, args.output, split, index, args.workers,
                            count // args.workers + (index < count % args.workers), seed, config)
            for split, count, seed in (("train", args.steps, TRAIN_EXPERT_SEED),
                                       ("validation", args.validation_steps, VALID_EXPERT_SEED))
            for index in range(args.workers)
        ]
        records = [job.result() for job in jobs]
    manifest = {"engine_sha256": hashlib.sha256(DEFAULT_EXE.read_bytes()).hexdigest(),
                "environment": asdict(config), "deck": [card.name for card in DECK],
                "reward_columns": REWARD_NAMES, "workers": records, "seconds": perf_counter() - started}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
