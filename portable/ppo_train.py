"""Train a CPU Maskable PPO policy with independent hidden engine workers."""

import argparse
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

from .env import DEFAULT_EXE
from .experiment_storage import add_record_arguments, archive_run, experiment, write_checkpoint
from .model_registry import add_run
from .ppo_model import (
    MODEL_VERSION, ActorCritic, batch_observation, choose_action, cpu_threads, load_checkpoint, masked_distribution,
)
from .rl_env import BATTLE_HZ, DECK, N_ACTIONS, PoolEndlessEnv, RLConfig


@dataclass(frozen=True)
class PPOConfig:
    workers: int = 4
    rollout: int = 256
    minibatch: int = 256
    epochs: int = 4
    gamma: float = .999
    gae_lambda: float = .99
    learning_rate: float = .0003
    clip: float = .2
    entropy_coef: float = .01
    value_coef: float = .5
    max_grad_norm: float = .5
    seed: int = 100000
    max_decisions: int | None = None


def gae(rewards, values, next_values, terminated, truncated, gamma, gae_lambda):
    """Bootstrap time limits with their final state, and stop GAE across all reset boundaries."""
    delta = rewards + gamma * np.where(terminated, 0, next_values) - values
    done = terminated | truncated
    advantages = np.empty_like(delta)
    carry = 0.
    for step in range(len(delta) - 1, -1, -1):
        carry = delta[step] + gamma * gae_lambda * (0 if done[step] else carry)
        advantages[step] = carry
    return advantages, advantages + values


class Sampler:
    """Own one episode stream and keep the live game across rollout boundaries."""

    def __init__(self, env, config, index, started_episodes, model=None, audit=False):
        self.env = env
        self.config = config
        self.index = index
        self.started_episodes = started_episodes
        self.model = ActorCritic().eval() if model is None else model.eval()
        self.audit_enabled = audit
        self.observation = None

    def reset(self):
        self.seed = self.config.seed + self.index + self.config.workers * self.started_episodes
        self.started_episodes += 1
        try:
            self.observation, self.info = self.env.reset(seed=self.seed)
        except TimeoutError:
            if not self.audit_enabled:
                raise
            print(f"Sampler {self.index} retrying engine startup for seed {self.seed}", flush=True)
            self.observation, self.info = self.env.reset(seed=self.seed)
        self.first_tick = self.info["battle_tick"]
        self.episode_steps = 0
        self.episode_reward = 0.
        self.episode_plants = 0
        if self.audit_enabled:
            from .advanced_audit import EpisodeAudit
            self.audit = EpisodeAudit(self.first_tick)

    @torch.no_grad()
    def value(self, observation):
        return float(self.model(batch_observation(observation))[1].item())

    def collect(self, count):
        observations, masks = [], []
        actions = np.empty(count, dtype=np.int64)
        old_log_probs, rewards, values, next_values = (np.empty(count, dtype=np.float32) for _ in range(4))
        terminated, truncated = (np.empty(count, dtype=bool) for _ in range(2))
        episodes = []
        if self.audit_enabled:
            from .advanced_audit import winner
            reward_parts = []
        provenance = []
        can_plant_count = 0
        probabilistic_wait = conditional_entropy = 0.
        for step in range(count):
            if self.observation is None:
                self.reset()
            mask = self.info["action_mask"]
            if self.audit_enabled:
                with torch.inference_mode():
                    logits, prediction = self.model(batch_observation(self.observation))
                    dist = masked_distribution(logits, torch.from_numpy(mask)[None])
                    sampled = dist.sample()
                    action, old_log_prob, value = sampled.item(), dist.log_prob(sampled).item(), prediction.item()
                    can_plant = bool(mask[1:].any())
                    if can_plant:
                        can_plant_count += 1
                        probabilistic_wait += dist.probs[0, 0].item()
                        conditional_entropy += masked_distribution(logits[:, 1:],
                                                                   torch.from_numpy(mask[None, 1:])).entropy().item()
            else:
                action, old_log_prob, value = choose_action(self.model, self.observation, mask)
            provenance.append((self.seed, self.info['battle_tick'], self.episode_steps))
            observations.append(self.observation)
            masks.append(mask)
            actions[step] = action
            old_log_probs[step] = old_log_prob
            values[step] = value

            obs, reward, term, trunc, info = self.env.step(action)
            if info["invalid_action"] or not self.env._state["window_hidden"]:
                raise RuntimeError("Rollout produced a masked action or a non-hidden window")
            rewards[step], terminated[step], truncated[step] = reward, term, trunc
            self.episode_steps += 1
            self.episode_reward += reward
            self.episode_plants += bool(action)
            if self.audit_enabled:
                self.audit.record(action, can_plant, obs, info)
                reward_parts.append(tuple(info["reward_parts"].values()))
            if step and not (terminated[step - 1] or truncated[step - 1]):
                # Still under the rollout's frozen policy. The current value is V(s[t+1]).
                next_values[step - 1] = value
            if term or trunc:
                next_values[step] = 0. if term else self.value(obs)
                episodes.append({
                    "worker": self.index, "seed": self.seed, "flags": info["flags"],
                    "decisions": self.episode_steps, "plants": self.episode_plants,
                    "battle_frames": info["battle_tick"] - self.first_tick, "reward": self.episode_reward,
                    "terminated": term, "truncated": trunc,
                    "reason": info["end_reason"] or info["truncation_reason"],
                })
                if self.audit_enabled:
                    episodes[-1].update(diagnostics=self.audit.result(info["battle_tick"]),
                                        winner=winner(self.env._state) if term else None)
                self.observation = None
            else:
                self.observation, self.info = obs, info
                if step == count - 1:
                    next_values[step] = self.value(obs)
        advantages, returns = gae(rewards, values, next_values, terminated, truncated,
                                  self.config.gamma, self.config.gae_lambda)
        result = {
            "obs": {key: np.stack([observation[key] for observation in observations]) for key in observations[0]},
            "mask": np.stack(masks), "actions": actions, "old_log_prob": old_log_probs,
            "advantage": advantages, "return": returns, "episodes": episodes,
            "started_episodes": self.started_episodes, "provenance": np.asarray(provenance, dtype=np.int32),
            "reward": rewards, "terminated": terminated, "truncated": truncated, "value": values,
            "next_value": next_values,
        }
        if self.audit_enabled:
            result.update(reward_parts=np.asarray(reward_parts, dtype=np.float32),
                          can_plant_count=can_plant_count, probabilistic_wait=probabilistic_wait,
                          conditional_entropy=conditional_entropy)
        return result


def worker(pipe, config, index, started_episodes, rng):
    try:
        cpu_threads()
        torch.manual_seed(config.seed + index + 1)
        with PoolEndlessEnv(config=RLConfig(max_decisions=config.max_decisions), managed=True) as env:
            sampler = Sampler(env, config, index, started_episodes)
            if rng is not None:
                torch.set_rng_state(torch.from_numpy(rng))
            while (request := pipe.recv()) is not None:
                count, weights = request
                sampler.model.load_state_dict({key: torch.from_numpy(value) for key, value in weights.items()})
                batch = sampler.collect(count)
                batch["rng"] = torch.get_rng_state().numpy()
                pipe.send(("rollout", batch))
                del batch
    except EOFError:
        pass
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


def update(model, optimizer, rollouts, config, *, verify=True, target_kl=None):
    obs = {key: torch.from_numpy(np.concatenate([batch["obs"][key] for batch in rollouts]))
           for key in rollouts[0]["obs"]}
    mask, actions, old_log_prob, advantage, returns = (
        torch.from_numpy(np.concatenate([batch[key] for batch in rollouts]))
        for key in ("mask", "actions", "old_log_prob", "advantage", "return")
    )
    if not mask.gather(1, actions[:, None]).all():
        raise RuntimeError("Recorded action was masked in its training observation")
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
    totals = np.zeros(5)
    count = len(actions)
    if verify:
        # Same parameters, observations and masks as sampling. Catch a broken ratio before updating.
        with torch.no_grad():
            for index in torch.arange(count).split(config.minibatch):
                logits, _ = model({key: tensor[index] for key, tensor in obs.items()})
                log_prob = masked_distribution(logits, mask[index]).log_prob(actions[index])
                torch.testing.assert_close(log_prob, old_log_prob[index], atol=2e-5, rtol=2e-5)
    used = 0
    for _ in range(config.epochs):
        for index in torch.randperm(count).split(config.minibatch):
            logits, predicted = model({key: tensor[index] for key, tensor in obs.items()})
            distribution = masked_distribution(logits, mask[index])
            log_ratio = distribution.log_prob(actions[index]) - old_log_prob[index]
            ratio = log_ratio.exp()
            with torch.no_grad():
                kl = ((ratio - 1) - log_ratio).mean()
            if target_kl is not None and used and kl.item() > target_kl:
                break
            unclipped = ratio * advantage[index]
            clipped = ratio.clamp(1 - config.clip, 1 + config.clip) * advantage[index]
            actor_loss = -torch.minimum(unclipped, clipped).mean()
            critic_loss = (predicted - returns[index]).square().mean()
            entropy = distribution.entropy().mean()
            loss = actor_loss + config.value_coef * critic_loss - config.entropy_coef * entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                clip_fraction = ((ratio - 1).abs() > config.clip).float().mean()
                totals += np.array([actor_loss.item(), critic_loss.item(), entropy.item(),
                                   kl.item(), clip_fraction.item()]) * len(index)
                used += len(index)
        else:
            continue
        break
    metrics = dict(zip(("actor_loss", "critic_loss", "entropy", "approx_kl", "clip_fraction"),
                       (totals / used).tolist()))
    if target_kl is not None:
        metrics["update_fraction"] = used / (config.epochs * count)
    can_plant = mask[:, 1:].any(dim=1)
    metrics.update(
        plant_fraction=float((actions != 0).float().mean()),
        wait_when_plant_available=float((actions[can_plant] == 0).float().mean()) if can_plant.any() else None,
        mean_legal_actions=float(mask.sum(dim=1).float().mean()),
    )
    return metrics


def checkpoint_data(model, optimizer, config, step, workers, seconds, sampling_seconds, engine_hash):
    return {
        "model_version": MODEL_VERSION, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "config": asdict(config), "step": step, "worker_episodes": [state[0] for state in workers],
        "worker_rng": [torch.from_numpy(state[1]) if state[1] is not None else None for state in workers],
        "rng": torch.get_rng_state(), "seconds": seconds, "sampling_seconds": sampling_seconds,
        "engine_sha256": engine_hash, "environment": asdict(RLConfig(max_decisions=config.max_decisions)),
        "actions": N_ACTIONS, "deck": [c.name for c in DECK], "schedule": {"kind": "constant"},
    }


def train(args, config, checkpoint):
    with experiment(args, "mlp-ppo", resume=args.resume) as storage:
        _train(args, config, checkpoint, storage)


def _train(args, config, checkpoint, storage):
    from .advanced_evaluate import evaluate, score
    cpu_threads()
    torch.manual_seed(config.seed)
    model = ActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, eps=1e-5)
    engine_hash = hashlib.sha256(DEFAULT_EXE.read_bytes()).hexdigest()
    step, prior_seconds, sampling_seconds = 0, 0., 0.
    worker_state = [(0, None) for _ in range(config.workers)]
    updates = 0
    if checkpoint:
        if checkpoint["engine_sha256"] != engine_hash:
            raise ValueError("Resume requires the checkpoint's Portable build")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["rng"])
        updates = checkpoint.get("updates", (checkpoint["step"] + config.rollout * config.workers - 1) // (config.rollout * config.workers))
        step, prior_seconds, sampling_seconds = (checkpoint[key] for key in ("step", "seconds", "sampling_seconds"))
        worker_state = list(zip(checkpoint["worker_episodes"],
                                [rng.numpy() if rng is not None else None for rng in checkpoint["worker_rng"]]))
    if args.steps <= step:
        raise ValueError("--steps must exceed the checkpoint's decision count")
    args.output.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output / "metrics.csv"
    episode_path = args.output / "episodes.jsonl"
    validation_path = args.output / "validation.jsonl"
    seeds = list(range(7_000_100, 7_000_100 + args.validation_games))
    if config.seed + args.steps + config.workers >= seeds[0] and config.seed <= seeds[-1]:
        raise ValueError("Training seed band overlaps the independent validation seeds")
    environment = RLConfig(max_decisions=config.max_decisions)
    best = None
    final_summary = None
    existing_rows = []
    if metrics_path.exists():
        with metrics_path.open(newline="", encoding="utf-8") as stream:
            existing_rows = list(csv.DictReader(stream))
        if not checkpoint or not existing_rows or int(existing_rows[-1]["step"]) != step:
            raise ValueError("Use a new output directory or resume the last checkpoint of this run")
        previous_config = json.loads((args.output / "config.json").read_text(encoding="utf-8"))
        if seeds != previous_config["validation_seeds"]:
            raise ValueError("Resume using original validation seeds")
        if (args.output / "best.pt").exists():
            best = load_checkpoint(args.output / "best.pt")["validation"]
    else:
        metadata = {"ppo": asdict(config), "environment": asdict(RLConfig(max_decisions=config.max_decisions)),
                    "deck": [card.name for card in DECK], "actions": N_ACTIONS, "torch": str(torch.__version__),
                    "engine_sha256": engine_hash, "start_step": step, "target_step": args.steps,
                    "validation_seeds": seeds, "record_level": args.record_level, "key_steps": args.key_step,
                    "budget_seconds": args.seconds, "save_every": args.save_every, "source": str(args.resume)}
        (args.output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    episodes = []
    if existing_rows:
        episodes = [json.loads(line) for line in episode_path.read_text(encoding="utf-8").splitlines()]

    started = perf_counter()
    next_save = (step // args.save_every + 1) * args.save_every
    next_validation = step + args.validate_every
    initial_step = step
    last_validation = None
    last_saved = None

    def snapshot():
        return {**checkpoint_data(model, optimizer, config, step, worker_state,
                                  prior_seconds + perf_counter() - started, sampling_seconds, engine_hash),
                "updates": updates, "inference_policy": "mlp_sample"}

    def validate():
        nonlocal best, last_validation
        model.eval()
        with validation_path.open("a", encoding="utf-8") as stream:
            result = evaluate("mlp_sample", model, seeds, workers=config.workers, config=environment,
                              emit=lambda row: print(json.dumps({"step": step, **row}), file=stream, flush=True))
        if best is None or score(result) > score(best):
            write_checkpoint(args.output / "best.pt", {**snapshot(), "validation": result})
            best = result
        last_validation = step
        model.train()
        return result
    context = mp.get_context("spawn")
    processes, pipes = [], []
    try:
        for index, (started_episodes, rng) in enumerate(worker_state):
            parent, child = context.Pipe()
            process = context.Process(target=worker, args=(child, config, index, started_episodes, rng))
            process.start()
            processes.append(process)
            pipes.append(parent)
            child.close()
        with (metrics_path.open("a", newline="", encoding="utf-8") as metrics,
              episode_path.open("a", encoding="utf-8") as episode_log):
            writer = None
            while step < args.steps and (step == initial_step or perf_counter() - started < args.seconds):
                start_update = perf_counter()
                weights = {name: tensor.detach().numpy() for name, tensor in model.state_dict().items()}
                remaining = min(args.steps - step, config.rollout * config.workers)
                per_worker, extra = divmod(remaining, config.workers)
                active = [(index, pipe, per_worker + (index < extra)) for index, pipe in enumerate(pipes)
                          if per_worker + (index < extra)]
                for _, pipe, count in active:
                    pipe.send((count, weights))
                rollouts = []
                for index, pipe, _ in active:
                    if not pipe.poll(300):
                        raise TimeoutError(f"Sampler {index} did not finish its rollout")
                    status, data = pipe.recv()
                    if status != "rollout":
                        raise RuntimeError(f"Sampler {index} failed\n{data}")
                    worker_state[index] = (data["started_episodes"], data["rng"])
                    rollouts.append(data)
                sampling = perf_counter() - start_update
                sampling_seconds += sampling
                result = update(model, optimizer, rollouts, config)
                step += remaining
                updates += 1
                fresh = [{"step": step, **episode} for batch in rollouts for episode in batch["episodes"]]
                episodes.extend(fresh)
                for episode in fresh:
                    print(json.dumps(episode, allow_nan=False), file=episode_log)
                episode_log.flush()
                recent = episodes[-20:]
                seconds = prior_seconds + perf_counter() - started
                row = {
                    "step": step, "episodes": len(episodes), "episode_window": len(recent),
                    "mean_flags": float(np.mean([e["flags"] for e in recent])) if recent else None,
                    "max_flags": max((e["flags"] for e in episodes), default=None),
                    "mean_survival_seconds": float(np.mean([e["battle_frames"] for e in recent])) / BATTLE_HZ if recent else None,
                    "mean_episode_reward": float(np.mean([e["reward"] for e in recent])) if recent else None,
                    **result, "learning_rate": optimizer.param_groups[0]["lr"],
                    "sample_steps_per_second": remaining / sampling, "cumulative_sample_sps": step / sampling_seconds,
                    "train_steps_per_second": remaining / (perf_counter() - start_update),
                    "cumulative_train_sps": step / seconds, "total_seconds": seconds,
                }
                if writer is None:
                    writer = csv.DictWriter(metrics, fieldnames=list(row))
                    if not existing_rows:
                        writer.writeheader()
                writer.writerow(row)
                metrics.flush()
                paused = storage.check()
                if paused or step >= next_save or step == args.steps:
                    storage.rotate(snapshot())
                    last_saved = step
                    next_save = (step // args.save_every + 1) * args.save_every
                if paused:
                    print(f"Paused at {step} decisions; resume from {args.output / 'latest.pt'} after freeing disk space.", flush=True)
                    break
                storage.key(snapshot(), args.key_step, step - remaining, step)
                storage.record(args.record_level, rollouts, [i for i, _, _ in active], step, updates,
                               key=step >= next_validation or step >= args.steps)
                del rollouts, data
                if step >= next_validation:
                    final_summary = validate()
                    next_validation = step + args.validate_every
                print(f"{step}/{args.steps} decisions | episodes={len(episodes)} "
                      f"flags={row['mean_flags']}/{row['max_flags']} entropy={row['entropy']:.3f} "
                      f"sample={row['sample_steps_per_second']:.0f}/s train={row['cumulative_train_sps']:.0f}/s", flush=True)
            if not storage.paused:
                if last_saved != step:
                    storage.rotate(snapshot())
                if last_validation != step:
                    final_summary = validate()
                write_checkpoint(args.output / "final.pt", {**snapshot(), "validation": final_summary})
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
        add_run(args.output, "MLP PPO", model, results, asdict(environment), [c.name for c in DECK],
                N_ACTIONS, engine_hash, seeds, {"best": best, "final": final_summary})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100000, help="Total environment decisions, including a resumed prefix")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--save-every", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=100000, help="First training engine seed and learner RNG seed")
    parser.add_argument("--max-decisions", type=int, help="Optional episode limit, useful for a truncation smoke test")
    parser.add_argument("--seconds", type=float, default=7200)
    parser.add_argument("--validate-every", type=int, default=50000)
    parser.add_argument("--validation-games", type=int, default=8)
    add_record_arguments(parser)
    args = parser.parse_args()
    checkpoint = load_checkpoint(args.resume) if args.resume else None
    config = PPOConfig(**checkpoint["config"]) if checkpoint else PPOConfig(
        workers=args.workers, seed=args.seed, max_decisions=args.max_decisions,
    )
    if (min(args.steps, args.save_every, config.workers, args.validate_every, args.validation_games) < 1
            or not 0 < args.seconds < float("inf") or config.seed < 0 or
            config.seed + args.steps + config.workers >= 2**32 or
            (config.max_decisions is not None and config.max_decisions < 1)):
        parser.error("Invalid steps, checkpoint interval, seed, worker count or decision limit")
    train(args, config, checkpoint)


if __name__ == "__main__":
    main()
