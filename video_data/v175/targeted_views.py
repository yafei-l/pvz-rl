"""Extend an existing P training view without resampling any published index."""
from collections import Counter, defaultdict
from pathlib import Path
import random

from ..sources import digest, read_json
from ..zombies.part_data import read_labels
from .audit_receipts import Progress

LAYERS = ("subject", "base", "protection", "ladder")
SPLITS = ("train", "validation", "test")
EMPTY = (-1, -1, -1, False)


def is_empty(cell):
    return tuple(cell.get(layer) for layer in LAYERS) == EMPTY


def layered_ladder(cell):
    return cell["ladder"] is True and (cell["subject"] != -1 or cell["base"] != -1 or cell["protection"] == 30)


def category(cell):
    values = tuple(cell.get(layer) for layer in LAYERS)
    complete = all(value is not None and cell.get(f"readable_{layer}") is True
                   for value, layer in zip(values, LAYERS))
    shoveled = "layer_shoveled" in cell.get("transition_tags", ())
    visible_shovel = (shoveled and values[0] == -1 and cell.get("readable_subject") is True
                      and cell.get("readable_protection") is True and values[2] is not None
                      and cell.get("readable_base") is False and "base" in cell.get("render_contributions", {}))
    if complete and (shoveled or layered_ladder(cell)):
        return "event"
    if visible_shovel:
        return "event_partial"
    if complete:
        return "empty" if values == EMPTY else "occupied"
    return None


def extend(data, baseline, progress_path=None, previous=None):
    index = read_json(baseline)
    original = index["source_hashes"]
    views = index["views"]
    train = views["train"]["P"]
    maximum = read_json(Path("configs/v17.4/coverage.json"))["plant"]["planned_maximum_cells"]
    hashes = {}
    shards = {}
    for split in SPLITS:
        manifests = sorted((data / split).glob("*/manifest.json"))
        shards[split] = [(file, read_json(file)) for file in manifests if ".pending" not in file.parent.name]
        hashes[split] = {file.parent.name: entry["labels_sha256"] for file, entry in shards[split]}
        if any(hashes[split].get(name) != value for name, value in original[split].items()):
            raise ValueError(f"Base view source changed: {split}")
        if split != "train" and hashes[split] != original[split]:
            raise ValueError(f"Held-out sources changed: {split}")

    old_selection = {key: set(indices) for key, indices in train.items()}
    old_size = sum(map(len, old_selection.values()))
    if old_size != sum(map(len, train.values())) or old_size > maximum:
        raise ValueError("Baseline P view is repeated or exceeds its configured cap")
    older = read_json(previous)["views"]["train"]["P"] if previous else {}
    restored = {key: set(indices) for key, indices in older.items()}
    rng = random.Random(index["seed"])
    progress = Progress("visual:index-p", len(shards["train"]),
                        sum(entry["frames"] for _, entry in shards["train"]), progress_path)
    progress.report("开始", force=True)
    groups = defaultdict(list)
    base_mix = Counter()
    for manifest, entry in shards["train"]:
        for row in read_labels(manifest.parent):
            key = f'{manifest.parent.name}/{row["frame_id"]}'
            selected = old_selection.get(key, ())
            for cell in row["optical"]["cells"]:
                i = (cell["row"] - 1) * 9 + cell["col"] - 1
                group = category(cell)
                if i in selected:
                    if group and group != "event_partial":
                        base_mix["empty" if is_empty(cell) else "occupied"] += 1
                    continue
                if group:
                    # Keep the original positives that were displaced by the first resampling.
                    if group == "occupied" and i in restored.get(key, ()):
                        group = "restored"
                    groups[group].append((key, i))
        progress.done += 1
        progress.processed += entry["frames"]
        progress.report(manifest.parent.name)

    remaining = maximum - old_size
    added = {}
    added_occupied = 0
    for group in ("event", "event_partial", "restored", "occupied", "empty"):
        rng.shuffle(groups[group])
        cap = remaining if group != "empty" else min(
            remaining, added_occupied * base_mix["empty"] // max(1, base_mix["occupied"]))
        selected = groups[group][:cap]
        for key, i in selected:
            train.setdefault(key, []).append(i)
        added[group] = len(selected)
        if group in ("restored", "occupied"):
            added_occupied += len(selected)
        remaining -= len(selected)
    if any(len(indices) != len(set(indices)) for indices in train.values()):
        raise ValueError("Repeated P cell in extended index")
    index["source_hashes"] = hashes
    index["counts"]["train"]["active"]["P"] = sum(map(len, train.values()))
    index["extension"] = {"baseline_sha256": digest(baseline), "P_base": old_size, "P_added": added,
                          "P_baseline_complete_mix": dict(base_mix), "P_added_occupied": added_occupied,
                          "P_added_all_layers": sum(n for group, n in added.items() if group != "event_partial")}
    progress.report("完成", force=True)
    return index
