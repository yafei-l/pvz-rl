"""P-r2 initialization and strict label eligibility, independent of the historical P run."""
from hashlib import sha256
import json
import random

import torch

from .models import INITIAL_HASHES, OLD_PLANT, P_CLASSES, PUMPKIN_DAMAGE, Plants
from ..sources import digest


DAMAGE_LABEL = dict(intact="intact", light="damaged", heavy="critical")
CORE_SUBJECTS = (42, 44, 47)
SEED = 176261210
BATCH_CELLS = 128
BASELINE_CHUNK_CELLS = 54


def damage_label(optical, native):
    """Use near-complete image contribution and a consistent same-frame shell stage."""
    if optical.get("protection") != 30 or optical.get("readable_protection") is not True:
        return None
    contribution = optical.get("render_contributions", {}).get("protection", {})
    if contribution.get("visibility", 0) < .95:
        return None
    stage = native.get("protection_damage")
    if stage in ("light", "heavy") and optical.get("visible_protection_damage") != stage:
        return None
    return DAMAGE_LABEL.get(stage)


def initialize_pair(original, old_spatial, original_sha256):
    """Build two independently trainable models with the same random starting tensors."""
    receipts = {}
    models = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        template = Plants(pumpkin_damage=True).state_dict()
        for group, path, required in (("A", original, original_sha256), ("B", old_spatial, INITIAL_HASHES["P"])):
            actual = digest(path)
            if actual != required:
                raise ValueError(f"P-r2-{group} source SHA-256 mismatch")
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if group == "A" and (checkpoint.get("name") != "P" or checkpoint.get("epoch") != 4
                                 or checkpoint.get("diagnostic") is not False):
                raise ValueError("P-r2-A requires the formal P epoch-4 best checkpoint")
            source = checkpoint.get("ema", checkpoint.get("model", checkpoint))
            mapped = {}
            for key, tensor in source.items():
                if group == "B" and key.startswith("grid.heads."):
                    head = key.split(".")[2]
                    if head not in P_CLASSES or tuple(OLD_PLANT[head]) != tuple(P_CLASSES[head]):
                        continue
                    key = key.removeprefix("grid.")
                elif group == "B" and not key.startswith(("encoder.", "grid.detail.", "grid.context.",
                                                            "grid.fusion.", "grid.spatial.")):
                    continue
                if key in template and not key.startswith("heads.pumpkin_damage."):
                    if template[key].shape == tensor.shape:
                        mapped[key] = tensor
            if group == "A" and template.keys() - mapped.keys() != {
                "heads.pumpkin_damage.weight", "heads.pumpkin_damage.bias"
            }:
                raise ValueError("P-r2-A initialization omitted an existing tensor")
            if group == "B" and not any(key.startswith("encoder.features.") for key in mapped):
                raise ValueError("P-r2-B did not inherit the compatible spatial encoder")
            model = Plants(pumpkin_damage=True)
            model.load_state_dict(template | mapped)
            models[group] = model
            total = sum(p.numel() for p in model.parameters())
            inherited = sum(p.numel() for key, p in model.named_parameters() if key in mapped)
            receipts[group] = {"sha256": actual, "source": str(path), "source_epoch": checkpoint.get("epoch"),
                               "seed": SEED, "parameters": total, "trainable": total,
                               "inherited_parameters": inherited, "inherited_fraction": inherited / total,
                               "inherited": sorted(mapped), "new": sorted(template.keys() - mapped.keys()),
                               "heads": {key: str(path) if f"heads.{key}.weight" in mapped else "shared_seed"
                                         for key in model.heads}}
    return models, receipts


def update_plan(natural, hard, epoch):
    """Draw 20% of the fixed cell budget from supervised training-only hard cells."""
    budget = sum(map(len, natural.values()))
    hard_budget = budget // 5
    if hard_budget and sum(map(len, hard.values())) < min(budget, BATCH_CELLS):
        raise ValueError("Too few distinct training hard cells for the fixed sampling plan")
    rng = random.Random(SEED + epoch)

    def draw(pool, count):
        while count:
            boards = list(pool)
            rng.shuffle(boards)
            for board in boards:
                for cell in pool[board]:
                    yield board, cell
                    count -= 1
                    if not count:
                        return

    natural_budget = budget - hard_budget
    ordinary = iter(draw(natural, natural_budget))
    difficult = iter(draw(hard, float("inf")))
    batches = []
    for start in range(0, budget, BATCH_CELLS):
        size = min(BATCH_CELLS, budget - start)
        natural_count = max(0, min(size, natural_budget - start))
        batch = [next(ordinary) for _ in range(natural_count)]
        used = set(batch)
        while len(batch) < size:
            entry = next(difficult)
            if entry not in used:
                batch.append(entry)
                used.add(entry)
        batches.append(batch)
    if budget % BATCH_CELLS:
        full_updates = batches[:-1]
        rng.shuffle(full_updates)
        batches[:-1] = full_updates
    else:
        rng.shuffle(batches)
    signature = sha256(json.dumps(batches, separators=(",", ":")).encode()).hexdigest()
    return batches, signature
