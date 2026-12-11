"""Imitate the fixed-deck teacher, then select a checkpoint in hidden games."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .advanced_evaluate import evaluate, score
from .advanced_expert import ENV_CONFIG, VALID_GAME_SEED
from .advanced_model import MODEL_VERSION, SpatialActorCritic
from .env import DEFAULT_EXE
from .experiment_storage import archive_run, experiment, sha256, write_checkpoint
from .model_registry import add_run
from .rl_env import DECK, N_ACTIONS


BC_SEED = 211817
METADATA_COLUMNS = {"mask", "action", "seed", "tick", "reward_parts", "damage", "flags", "end", "raw_rule_disagrees"}


def load_shard(path):
    with np.load(path) as raw:
        obs = {name: torch.from_numpy(raw[name]) for name in raw.files if name not in METADATA_COLUMNS}
        mask = torch.from_numpy(np.unpackbits(raw["mask"], axis=-1, count=N_ACTIONS)).bool()
        acts = torch.from_numpy(raw["action"].astype(np.int64))
    if not mask.gather(1, acts[:, None]).all():
        raise ValueError(f"Illegal teacher label in {path}")
    return obs, mask, acts


def batches(paths, size, rng=None):
    order = rng.permutation(len(paths)) if rng else range(len(paths))
    for shard in order:
        obs, mask, acts = load_shard(paths[shard])
        rows = rng.permutation(len(mask)) if rng else np.arange(len(mask))
        for start in range(0, len(rows), size):
            ids = rows[start:start + size]
            yield {name: data[ids] for name, data in obs.items()}, mask[ids], acts[ids]


def losses(logits, mask, action, plant_weight):
    masked = logits.masked_fill(~mask, -torch.inf)
    open_ = mask[:, 1:].any(1)
    plant = action != 0
    gate = masked[open_, 1:].logsumexp(1) - logits[open_, 0]
    gate_loss = F.binary_cross_entropy_with_logits(
        gate, plant[open_].float(), pos_weight=logits.new_tensor(plant_weight), reduction="sum",
    ) / open_.sum().clamp_min(1)
    conditional = F.cross_entropy(masked[plant, 1:], action[plant] - 1, reduction="sum") / plant.sum().clamp_min(1)
    return gate_loss + conditional


@torch.no_grad()
def validate(model, paths, batch_size):
    totals = np.zeros(8)
    for obs, mask, acts in batches(paths, batch_size):
        logits, _ = model(obs)
        logits = logits.masked_fill(~mask, -torch.inf)
        p = logits.softmax(1)
        predicted = p.argmax(1)
        open_ = mask[:, 1:].any(1)
        plant = acts != 0
        totals += [len(acts), open_.sum(), plant.sum(), ((predicted != 0) & open_).sum(),
                   ((1 - p[:, 0]) * open_).sum(), ((logits[:, 1:].argmax(1) + 1 == acts) & plant).sum(),
                   (acts == predicted).sum(), F.cross_entropy(logits, acts, reduction="sum")]
    count, open_, plant, predicted, probability, conditional_correct, correct, nll = totals
    return {"decisions": int(count), "nll": nll / count, "greedy_accuracy": correct / count,
            "teacher_plant_given_legal": plant / max(open_, 1), "greedy_plant_given_legal": predicted / max(open_, 1),
            "sample_plant_given_legal": probability / max(open_, 1),
            "conditional_plant_accuracy": conditional_correct / max(plant, 1)}


def benchmark(model, paths, output):
    results = []
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    # Use the busiest section of the first training shard and report its actual occupancy.
    obs, _, _ = load_shard(paths[0])
    index = obs["zombie_mask"].sum(1).argsort(descending=True)
    with torch.inference_mode():
        for size in (1, 4, 32, 128):
            sample = {name: tensor[index[:size]] for name, tensor in obs.items()}
            for _ in range(12):
                model(sample)
            repeat = 100 if size <= 32 else 40
            start = perf_counter()
            for _ in range(repeat):
                model(sample)
            elapsed = perf_counter() - start
            results.append({"batch": size, "ms_per_batch": 1000 * elapsed / repeat,
                            "observations_per_second": size * repeat / elapsed,
                            "mean_entities": float(sample["zombie_mask"].sum(1).float().mean())})
    torch.set_num_threads(threads)
    data = {"parameters": sum(parameter.numel() for parameter in model.parameters()),
            "device": "CPU", "torch": str(torch.__version__), "threads": 1, "inference": results}
    (output / "inference.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--validate-every", type=int, default=2)
    parser.add_argument("--games", type=int, default=8, help="Independent seeds per inference mode")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--scratch", action="store_true")
    args = parser.parse_args()
    args.key_step = []
    with experiment(args, "bc", resume=args.resume) as storage:
        train(args, storage)


def train(args, storage):
    if min(args.epochs, args.batch, args.threads, args.validate_every, args.games) < 1:
        parser.error("Numeric arguments must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(BC_SEED)
    rng = np.random.default_rng(BC_SEED)
    train_paths = sorted(args.expert.glob("train-*.npz"))
    valid_paths = sorted(args.expert.glob("validation-*.npz"))
    expert = json.loads((args.expert / "manifest.json").read_text(encoding="utf-8"))
    engine_hash = hashlib.sha256(DEFAULT_EXE.read_bytes()).hexdigest()
    if not train_paths or not valid_paths or expert["engine_sha256"] != engine_hash:
        raise ValueError("Require complete expert shards on this Portable build")
    model = SpatialActorCritic()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    weights = np.sum([w["actions"] for w in expert["workers"] if w["split"] == "train"], axis=0)
    distribution = {card.name: int(count) for card, count in zip(DECK, weights[1:].reshape(len(DECK), -1).sum(1))}
    metadata = {"expert": str(args.expert), "expert_manifest_sha256": sha256(args.expert / "manifest.json"), "seed": BC_SEED, "epochs": args.epochs, "batch": args.batch,
                "threads": args.threads, "plant_gate_positive_weight": 1.35, "training_actions": distribution,
                "training_waits": int(weights[0]), "validation_seeds": list(range(VALID_GAME_SEED, VALID_GAME_SEED + args.games)),
                "environment": asdict(ENV_CONFIG), "engine_sha256": engine_hash}
    config_path = args.output / "config.json"
    first_epoch = 1
    best = best_summary = None
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        old = state["config"]
        if state.get("stage") != "bc" or state.get("model_version") != MODEL_VERSION or any(
                old.get(key) != metadata[key] for key in ("expert_manifest_sha256", "engine_sha256", "batch", "validation_seeds")):
            raise ValueError("BC resume requires the original dataset, build, batch size and validation seeds")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        rng.bit_generator.state = state["numpy_rng"]
        first_epoch = state["epoch"] + 1
        if first_epoch > args.epochs:
            raise ValueError("--epochs must exceed the resumed epoch")
        if (args.output / "best.pt").exists():
            best_summary = torch.load(args.output / "best.pt", weights_only=True)["validation"]
            best = score(best_summary)
    if not config_path.exists():
        config_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        benchmark(model.eval(), train_paths, args.output)
    started = perf_counter()
    with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        def emit(record):
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)

        for epoch in range(first_epoch, args.epochs + 1):
            model.train()
            batch_losses = []
            for obs, mask, action in batches(train_paths, args.batch, rng):
                logits, _ = model(obs)
                loss = losses(logits, mask, action, metadata["plant_gate_positive_weight"])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                batch_losses.append(loss.item())
            model.eval()
            valid = validate(model, valid_paths, args.batch)
            metrics = {"kind": "epoch", "epoch": epoch, "training_loss": float(np.mean(batch_losses)),
                       **valid, "seconds": perf_counter() - started}
            emit(metrics)
            print(json.dumps(metrics), flush=True)
            checkpoint = {"model_version": MODEL_VERSION, "model": model.state_dict(),
                          "optimizer": optimizer.state_dict(), "engine_sha256": engine_hash,
                          "stage": "bc", "epoch": epoch, "config": metadata,
                          "rng": torch.get_rng_state(), "numpy_rng": rng.bit_generator.state}
            paused = storage.check()
            storage.rotate(checkpoint)
            if paused:
                print(f"BC paused after epoch {epoch}; resume from {args.output / 'latest.pt'} after freeing disk space.", flush=True)
                return
            if epoch % args.validate_every == 0 or epoch == args.epochs:
                epoch_best = None
                for name in ("bc_sample", "bc_greedy"):
                    summary = evaluate(name, model, metadata["validation_seeds"],
                                       emit=lambda row: emit({"epoch": epoch, **row}))
                    if epoch_best is None or score(summary) > score(epoch_best["validation"]):
                        epoch_best = {"inference_policy": name, "validation": summary}
                    if best is None or score(summary) > best:
                        best = score(summary)
                        best_summary = summary
                        write_checkpoint(args.output / "best.pt",
                                         {**checkpoint, "inference_policy": name, "validation": summary})

                if epoch == args.epochs:
                    write_checkpoint(args.output / "final.pt", {**checkpoint, **epoch_best})
    results = archive_run(args.output)
    add_run(args.output, "BC", model, results, asdict(ENV_CONFIG), [card.name for card in DECK], N_ACTIONS,
            engine_hash, metadata["validation_seeds"], {"best": best_summary, "final": epoch_best["validation"]})


if __name__ == "__main__":
    main()
