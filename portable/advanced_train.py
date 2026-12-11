"""Train and evaluate a resumable spatial Maskable PPO policy in hidden games."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter
import traceback


import numpy as np
import torch

from .experiment_storage import add_record_arguments, archive_run, experiment, write_checkpoint
from .model_registry import add_run
from .advanced_evaluate import evaluate, score
from .advanced_expert import ENV_CONFIG, PPO_SEED, REWARD_NAMES, VALID_GAME_SEED
from .advanced_model import MODEL_VERSION, SpatialActorCritic
from .env import DEFAULT_EXE
from .ppo_model import cpu_threads
from .ppo_train import PPOConfig, Sampler, update
from .rl_env import BATTLE_HZ, DECK, N_ACTIONS, PoolEndlessEnv, RLConfig


@dataclass(frozen=True)
class SpatialPPOConfig(PPOConfig):
    rollout: int = 384
    minibatch: int = 128
    epochs: int = 2
    gae_lambda: float = .97
    entropy_coef: float = .02
    max_decisions: int = ENV_CONFIG.max_decisions
    seed: int = PPO_SEED
    target_kl: float = .035
    learner_threads: int = 3


def worker(pipe, config, index, started_episodes, rng, engine):
    try:
        cpu_threads()
        torch.manual_seed(config.seed + index + 1)
        environment = RLConfig(**{**asdict(ENV_CONFIG), "max_decisions": config.max_decisions})
        with PoolEndlessEnv(exe=engine, config=environment, managed=True) as env:
            sampler = Sampler(env, config, index, started_episodes, SpatialActorCritic(), audit=True)
            if rng is not None:
                torch.set_rng_state(torch.from_numpy(rng))
            while (request := pipe.recv()) is not None:
                count, weights = request
                sampler.model.load_state_dict({key: torch.from_numpy(value) for key, value in weights.items()})
                batch = sampler.collect(count)
                batch["rng"] = torch.get_rng_state().numpy()
                pipe.send(("rollout", batch))
                del batch
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        try:
            pipe.send(("error", traceback.format_exc()))
        except BrokenPipeError:
            pass
    finally:
        pipe.close()


def train(args, config, initial, resumed):
    with experiment(args, "spatial-ppo", resume=args.resume) as storage:
        _train(args, config, initial, resumed, storage)


def _train(args, config, initial, resumed, storage):
    torch.set_num_threads(config.learner_threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(config.seed)
    model = SpatialActorCritic()
    model.load_state_dict(initial["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-5)
    engine_hash = hashlib.sha256(args.engine.read_bytes()).hexdigest()
    if initial["engine_sha256"] != engine_hash:
        raise ValueError("Checkpoint requires its original Portable build")
    step = prior_seconds = sampled_seconds = 0
    worker_state = [(0, None)] * config.workers
    best_score = None
    best_summary = None
    updates = 0
    if resumed:
        optimizer.load_state_dict(initial["optimizer"])
        torch.set_rng_state(initial["rng"])
        updates = initial.get("updates", (initial["step"] + config.rollout * config.workers - 1) // (config.rollout * config.workers))
        step, prior_seconds, sampled_seconds = (initial[key] for key in ("step", "seconds", "sampling_seconds"))
        worker_state = list(zip(initial["worker_episodes"],
                                [rng.numpy() if rng is not None else None for rng in initial["worker_rng"]]))
    if step >= args.steps:
        raise ValueError("--steps must exceed the resumed decision count")

    args.output.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output / "metrics.csv"
    episode_path = args.output / "episodes.jsonl"
    validation_path = args.output / "validation.jsonl"
    existing = metrics_path.exists()
    episodes = []
    if existing:
        with metrics_path.open(newline="", encoding="utf-8") as stream:
            records = list(csv.DictReader(stream))
        if not resumed or not records or int(records[-1]["step"]) != step:
            raise ValueError("Resume the last logged step, or use a new directory and preserve existing logs")
        episodes = [json.loads(line) for line in episode_path.read_text(encoding="utf-8").splitlines()]
        if (args.output / "best.pt").exists():
            previous = torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)
            best_summary = previous["validation"]
            best_score = score(best_summary)
    validation_seeds = list(range(VALID_GAME_SEED + 100, VALID_GAME_SEED + 100 + args.validation_games))
    environment = RLConfig(**{**asdict(ENV_CONFIG), "max_decisions": config.max_decisions})
    if existing:
        previous_config = json.loads((args.output / "config.json").read_text(encoding="utf-8"))
        if validation_seeds != previous_config["validation_seeds"]:
            raise ValueError("Resume in the same directory using the original validation seeds")
    metadata = {"ppo": asdict(config), "environment": asdict(environment),
                "engine_sha256": engine_hash, "deck": [card.name for card in DECK], "actions": N_ACTIONS,
                "target_step": args.steps, "start_step": step, "budget_seconds": args.seconds,
                "record_level": args.record_level, "key_steps": args.key_step,
                "validation_seeds": validation_seeds, "rollout_reward_columns": REWARD_NAMES,
                "rollout_provenance_columns": ["seed", "battle_tick", "episode_decision"],
                "source": str(args.resume or args.bc), "torch": str(torch.__version__)}
    config_name = "config.json" if not existing else f"resume-{step}.json"
    (args.output / config_name).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    started = perf_counter()

    def checkpoint():
        return {"stage": "ppo", "model_version": MODEL_VERSION, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "config": asdict(config), "step": step,
                "seconds": prior_seconds + perf_counter() - started, "sampling_seconds": sampled_seconds,
                "worker_episodes": [state[0] for state in worker_state],
                "worker_rng": [torch.from_numpy(state[1]) if state[1] is not None else None for state in worker_state],
                "rng": torch.get_rng_state(), "engine_sha256": engine_hash, "inference_policy": "ppo_sample",
                "updates": updates, "schedule": {"target_step": args.steps, "kind": "linear"},
                "environment": asdict(environment), "deck": [c.name for c in DECK], "actions": N_ACTIONS}

    def validate(emit):
        nonlocal best_score, best_summary
        model.eval()
        result = evaluate("ppo_sample", model, validation_seeds, workers=config.workers, config=environment, exe=args.engine,
                          emit=lambda row: emit({"step": step, **row}))
        evaluated = {**checkpoint(), "validation": result}
        if best_score is None or score(result) > best_score:
            best_score = score(result)
            best_summary = result
            write_checkpoint(args.output / "best.pt", evaluated)
        model.train()
        return result

    context = mp.get_context("spawn")
    processes, pipes = [], []
    next_validation = step + min(args.validate_every, 12288)
    last_validation = None
    initial_step = step
    last_update_seconds = 0.
    validation_seconds = 120.
    final_summary = None
    try:
        for index, (started_episodes, rng) in enumerate(worker_state):
            parent, child = context.Pipe()
            process = context.Process(target=worker, args=(child, config, index, started_episodes, rng, args.engine))
            process.start()
            processes.append(process)
            pipes.append(parent)
            child.close()
        with (metrics_path.open("a", newline="", encoding="utf-8") as metrics,
              episode_path.open("a", encoding="utf-8") as episode_log,
              validation_path.open("a", encoding="utf-8") as validation_log):
            def emit(record):
                print(json.dumps(record, allow_nan=False), file=validation_log, flush=True)

            writer = None
            while step < args.steps and (step == initial_step or
                                         perf_counter() - started + last_update_seconds < args.seconds):
                start_update = perf_counter()
                remaining = min(args.steps - step, config.rollout * config.workers)
                per_worker, extra = divmod(remaining, config.workers)
                active = [(i, pipe, per_worker + (i < extra)) for i, pipe in enumerate(pipes)
                          if per_worker + (i < extra)]
                weights = {name: value.detach().numpy() for name, value in model.state_dict().items()}
                for _, pipe, count in active:
                    pipe.send((count, weights))
                rollouts = []
                for index, pipe, _ in active:
                    if not pipe.poll(300):
                        raise TimeoutError(f"Sampler {index} timed out")
                    status, batch = pipe.recv()
                    if status != "rollout":
                        raise RuntimeError(f"Sampler {index} failed\n{batch}")
                    worker_state[index] = (batch["started_episodes"], batch["rng"])
                    rollouts.append(batch)
                sampling = perf_counter() - start_update
                sampled_seconds += sampling
                for group in optimizer.param_groups:
                    group["lr"] = config.learning_rate * (1. - .9 * step / args.steps)
                result = update(model, optimizer, rollouts, config, verify=step == initial_step,
                                target_kl=config.target_kl)
                step += remaining
                updates += 1
                for batch in rollouts:
                    for episode in batch["episodes"]:
                        episodes.append({"step": step, **episode})
                        print(json.dumps(episodes[-1], allow_nan=False), file=episode_log)
                episode_log.flush()
                recent = episodes[-20:]
                placements = Counter()
                for episode in recent:
                    placements.update(episode["diagnostics"]["placements"])
                denominator = sum(batch["can_plant_count"] for batch in rollouts)
                elapsed = prior_seconds + perf_counter() - started
                last_update_seconds = perf_counter() - start_update
                row = {
                    "step": step, "episodes": len(episodes), "episode_window": len(recent),
                    "mean_flags": float(np.mean([e["flags"] for e in recent])) if recent else None,
                    "max_flags": max((e["flags"] for e in episodes), default=None),
                    "mean_survival_seconds": float(np.mean([e["battle_frames"] for e in recent])) / BATTLE_HZ if recent else None,
                    "mean_episode_reward": float(np.mean([e["reward"] for e in recent])) if recent else None,
                    **result, "learning_rate": optimizer.param_groups[0]["lr"],
                    "wait_probability_when_plant_legal": sum(b["probabilistic_wait"] for b in rollouts) / denominator if denominator else None,
                    "conditional_plant_entropy": sum(b["conditional_entropy"] for b in rollouts) / denominator if denominator else None,
                    "recent_plant_kinds": len(placements), "mean_persistent_fire_lanes": (
                        sum(e["diagnostics"]["persistent_fire_lane_steps"] for e in recent)
                        / sum(e["decisions"] for e in recent) if recent else None
                    ),
                    "sample_steps_per_second": remaining / sampling, "cumulative_sample_sps": step / sampled_seconds,
                    "train_steps_per_second": remaining / last_update_seconds,
                    "cumulative_train_sps": step / elapsed, "total_seconds": elapsed,
                }
                if writer is None:
                    writer = csv.DictWriter(metrics, fieldnames=list(row))
                    if not existing:
                        writer.writeheader()
                writer.writerow(row)
                metrics.flush()
                paused = storage.check()
                storage.rotate(checkpoint())
                if paused:
                    print(f"Paused at {step} decisions; resume from {args.output / 'latest.pt'} after freeing disk space.", flush=True)
                    break
                storage.key(checkpoint(), args.key_step, step - remaining, step)
                storage.record(args.record_level, rollouts, [i for i, _, _ in active], step, updates,
                               key=step >= next_validation or step >= args.steps)
                del rollouts, batch
                print(f"PPO {step}/{args.steps} flags={row['mean_flags']}/{row['max_flags']} "
                      f"wait={row['wait_probability_when_plant_legal']} train={row['cumulative_train_sps']:.1f}/s", flush=True)
                if step >= next_validation and perf_counter() - started < args.seconds - validation_seconds:
                    validation_started = perf_counter()
                    final_summary = validate(emit)
                    validation_seconds = perf_counter() - validation_started
                    last_validation = step
                    next_validation = step + args.validate_every
            if not storage.paused:
                if step != last_validation:
                    final_summary = validate(emit)
                write_checkpoint(args.output / "final.pt", {**checkpoint(), "validation": final_summary})
    finally:
        for pipe in pipes:
            try:
                pipe.send(None)
            except OSError:
                pass
            pipe.close()
        for process in processes:
            process.join(10)
            if process.is_alive():
                process.terminate()
                process.join()

    if not storage.paused:
        results = archive_run(args.output)
        add_run(args.output, "空间 PPO", model, results, asdict(environment), [c.name for c in DECK],
                N_ACTIONS, engine_hash, validation_seeds, {"best": best_summary, "final": final_summary})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bc", type=Path)
    source.add_argument("--resume", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--engine", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--check-resume", action="store_true", help="Read the checkpoint and verify its engine without training")
    parser.add_argument("--steps", type=int, default=1000000)
    parser.add_argument("--seconds", type=float, default=7200, help="Wall-clock budget for this invocation")
    parser.add_argument("--validate-every", type=int, default=50000)
    parser.add_argument("--validation-games", type=int, default=8)
    parser.add_argument("--max-decisions", type=int, default=ENV_CONFIG.max_decisions)
    add_record_arguments(parser)
    args = parser.parse_args()
    if (min(args.steps, args.validate_every, args.validation_games, args.max_decisions) < 1
            or not 0 < args.seconds < float("inf") or args.steps >= VALID_GAME_SEED - PPO_SEED - 4
            or args.validation_games >= 100000):
        parser.error("Invalid decision budget, validation or time limit")
    initial = torch.load(args.resume or args.bc, map_location="cpu", weights_only=True)
    if initial.get("model_version") != MODEL_VERSION or initial.get("stage") != ("ppo" if args.resume else "bc"):
        parser.error("Expected a compatible BC initialization or PPO continuation checkpoint")
    if args.check_resume:
        if not args.resume:
            parser.error("--check-resume requires --resume")
        required = {"optimizer", "rng", "worker_episodes", "worker_rng", "step"}
        if missing := required - initial.keys():
            parser.error(f"Checkpoint is missing continuation state: {', '.join(sorted(missing))}")
        model = SpatialActorCritic()
        model.load_state_dict(initial["model"])
        torch.optim.Adam(model.parameters()).load_state_dict(initial["optimizer"])
        print(f"Checkpoint step {initial['step']}; required engine SHA-256 {initial['engine_sha256']}", flush=True)
        if not args.engine.is_file():
            parser.error(f"Training engine unavailable: {args.engine}")
        actual = hashlib.sha256(args.engine.read_bytes()).hexdigest()
        if actual != initial["engine_sha256"]:
            parser.error(f"Training engine SHA-256 mismatch: {actual}. Supply the original engine with --engine.")
        print("Checkpoint and original engine verified.")
        return
    if args.output is None:
        parser.error("--output is required for training")
    config = SpatialPPOConfig(**initial["config"]) if args.resume else SpatialPPOConfig(max_decisions=args.max_decisions)
    train(args, config, initial, bool(args.resume))


if __name__ == "__main__":
    main()
