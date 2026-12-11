"""Audit effective supervision by split and bind readiness to immutable data hashes."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from pycocotools import mask as coco_mask

from .data import (Frames, SPLITS, VERSION, View, action_targets, canonical_image, card_targets, digit_label,
                   evidence_targets, pilot_cell, plant_targets, validate_features, visual_zombies)
from .models import ACTIONS, E_CLASSES, LAYERS, MODELS, Z_SIZE
from .timeline import KEY_Z, STEP_US, WINDOW
CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs/v17.4"
from ..sources import atomic_json, digest, read_json
from ..tools.v17_3_audit import states
from ..tools.v17_3_labels import sun_target
from ..zombies.part_data import Transform, entity_targets
from ..zombies.registry import CLASSES


def mask_counts(counts, prefix, targets):
    for key, target in targets.items():
        if isinstance(target, tuple):
            value, valid = target
            counts[f"{prefix}:{key}"] += int(valid.sum())
            if value.dtype == torch.float32 and value.shape == valid.shape:
                counts[f"{prefix}:{key}:positive"] += int(((value == 1) & valid).sum())
                counts[f"{prefix}:{key}:negative"] += int(((value == 0) & valid).sum())


def cell_stacks(cells, targets, counts):
    for cell in cells:
        row, col = cell["row"], cell["col"]
        i = (row-1)*9+col-1
        if not all(targets[key][1][i] for key in LAYERS):
            if any(cell.get(f"readable_{key}") is False for key in LAYERS):
                counts["plant_stack:layer_occluded"] += 1
            continue
        counts["plant:all_layers"] += 1
        subject = cell["subject"] != -1
        base, pumpkin = cell["base"], cell["protection"] == 30
        if subject and base == -1 and not pumpkin:
            counts["plant_stack:single_subject"] += 1
        if pumpkin:
            counts["plant_stack:subject_pumpkin" if subject else "plant_stack:empty_pumpkin"] += 1
        if base == 16 and subject:
            counts["plant_stack:lily_subject_pumpkin" if pumpkin else "plant_stack:lily_subject"] += 1
        if cell["ladder"] and (subject or pumpkin or base != -1):
            counts["plant_stack:layered_ladder"] += 1
        for tag in ("layer_shoveled", "layer_destroyed"):
            counts[f"plant_stack:{tag}"] += int(tag in cell.get("transition_tags", ()))


def event_counts(counts, events):
    for event in events:
        if event.get("actor") == "natural":
            counts["actions:natural_confusers"] += int(event.get("confuser") is True)
            continue
        if event.get("actor") != "player" or event.get("confirm_us") is None:
            continue
        kind = event["kind"]
        if kind in ("cancel", "failed"):
            counts["actions:cancel_or_failed"] += 1
        if event.get("result") == "success":
            counts[f"actions:{kind}_success"] += 1
            semantic = {35: "coffee", 30: "pumpkin", 14: "ice", 2: "cherry", 15: "doom"}.get(event.get("plant"))
            if kind == "plant" and semantic:
                counts[f"actions:{semantic}_success"] += 1


def audit_split(frames, verify_images):
    counts, scenes = Counter(), defaultdict(set)
    reviewed_windows = set()
    prev = {}
    for path, manifest, labels, events, predictions in frames.shards:
        counts["images"] += len(labels)
        counts["rgb_bytes"] += sum((path/f["image"]).stat().st_size for f in labels)
        counts["labels_bytes"] += (path/"labels.jsonl").stat().st_size
        counts["capture_ms"] += int(1000 * manifest.get("seconds", 0))
        counts["sequence"] += len({row["scene_id"] for row in labels}) if manifest.get("plan", {}).get("kind") == "sequence" else 0
        for row in labels:
            if verify_images and digest(path/row["image"]) != row["sha256"]:
                raise ValueError(f"Image hash changed: {path}/{row['image']}")
            optical = row.get("optical", {})
            sample = row.get("sample_kind")
            if sample in ("static", "real_review_static"):
                counts[sample] += 1
            elif sample == "real_review_action" and row.get("review_window_id"):
                reviewed_windows.add((row.get("source_id"), row["review_window_id"]))
            if sample == "static":
                counts[f"static:{row.get('scenario_group')}"] += 1
            entities = optical.get("zombies", row if frames.pilot else None)
            if entities is not None and entities.get("exhaustive", True):
                for name, size in Z_SIZE.items():
                    transform = Transform((0, 0, 800, 600), size)
                    targets = visual_zombies(row, transform)["entity"]
                    counts[f"{name}:frames"] += 1
                    counts[f"{name}:background"] += int(not len(targets["box"]))
                    for key, value in targets.items():
                        if key in ("box", "mask_valid"):
                            continue
                        if key == "mask":
                            counts[f"{name}:mask"] += int(targets["mask_valid"].sum()) if "mask_valid" in targets else len(value)
                        elif key == "category":
                            counts[f"{name}:category"] += int((value >= 0).sum())
                        else:
                            counts[f"{name}:{key}"] += int(value.isfinite().all(-1).sum())
                    plants = (coco_mask.decode(row["plant_mask"]) if frames.pilot and row.get("plant_mask") else None)
                    observed = ([item for item in entities["entities"] if item.get("visible_box") is not None]
                                if entities.get("layout") == "optical_boxes" else
                                [item for item, *_ in entity_targets(entities, transform)])
                    for i, item in enumerate(observed):
                        counts[f"{name}:loc"] += 1
                        category = int(targets["category"][i])
                        if category >= 0:
                            counts[f"{name}:class:{CLASSES[category].slug}"] += 1
                        native = item.get("native_slug")
                        tags = set(item.get("state_tags", ()))
                        if frames.pilot:
                            native, tags = states(item, prev.get((row["scene_id"], item["id"])), plants, row)
                            if native == "digger" and "eating" in tags and item["x"] < 125:
                                tags.add("left_eating")
                        for tag in tags:
                            key = f"{name}:state:{native}:{tag}"
                            counts[f"{key}:loc"] += 1
                            if category >= 0 and CLASSES[category].slug == native:
                                counts[f"{key}:class"] += 1
                                scenes[key].add(row["scene_id"])
                    if name == "Z-S":
                        prev.update({(row["scene_id"], item["id"]): item for item in entities["entities"]})
            cells = pilot_cell(row) if frames.pilot else optical.get("cells")
            if cells is not None:
                target = plant_targets(cells)
                mask_counts(counts, "P", target)
                cell_stacks(cells, target, counts)
            entries = optical.get("digits", ())
            if frames.pilot:
                _, sun = sun_target(row, canonical_image(path, row))
                entries = [{"text": str(sun), "value": sun, "readable": True}] if sun is not None else []
            for entry in entries:
                target = digit_label(entry)
                counts["digits"] += int(target["text_valid"])
                mask_counts(counts, "H-Digit", target)
            cards = ([dict(identity=card["plant"]) for card in row["native_truth"]["cards"]]
                     if frames.pilot else optical.get("cards", ()))
            for card in cards:
                mask_counts(counts, "H-Card", card_targets(card))
            if "evidence" in optical:
                target = evidence_targets(optical["evidence"])
                mask_counts(counts, "E", target)
                counts["E:collisions"] += int(target["collisions"])
                for i, key in enumerate(E_CLASSES):
                    counts[f"E:{key}:offset"] += int(target["offset"][1][i].sum())
                    counts[f"E:{key}:heatmap"] += int(target["heatmap"][1][i].sum())
                    if target["presence"][1][i]:
                        counts[f"E:{key}:presence:{int(target['presence'][0][i])}"] += 1
        if events:
            if predictions is None:
                counts["ACT:sequences_without_predictions"] += len(events["segments"])
                continue
            validate_features(predictions, frames.split, {r[key] for r in labels for key in ("source_id", "scene_id")})
            observed_segments = {row["segment"] for row in predictions["observations"]}
            for segment in events["segments"]:
                if segment["id"] not in observed_segments or segment["grid_positions"] < 1:
                    counts["ACT:sequences_without_predictions"] += 1
                    continue
                counts["ACT:sequences_with_predictions"] += 1
                event_counts(counts, segment["events"])
                counts["actions:multi_cob_sequences"] += int(segment.get("projectile_overlap_verified") is True)
                for offset in range(0, segment["grid_positions"], WINDOW):
                    start = segment["start_us"] + offset*STEP_US
                    target = action_targets(segment["events"], start, min(WINDOW, segment["grid_positions"]-offset),
                                            segment["exhaustive"])
                    mask_counts(counts, "ACT", target)
                    counts["ACT:collisions"] += int(target["collisions"])
    counts.update({f"{k}:sequences": len(values) for k, values in scenes.items()})
    counts["real_review_action"] = len(reviewed_windows)
    return counts


def requirements(config, split, model):
    training = split == "train"
    required = {}
    if model.startswith("Z-"):
        required["static"] = config["splits"][split]["static"]
        required["real_review_static"] = config["splits"][split]["real_review_static"]
        for species in CLASSES:
            if training or species.slug in KEY_Z:
                required[f"{model}:class:{species.slug}"] = config["zombie"]["per_class"] if training else 1
        for field in ("loc", "category", "amodal", "anchor", "lane", "visibility", "observable", "mask"):
            required[f"{model}:{field}"] = 1
        if training:
            required.update({f"static:{key}": value for key, value in config["static_train"].items()})
            states = read_json(Path(config["zombie"]["state_registry"]))
            by_key = {f"{kind}:{tag}": config["zombie"]["state_default"]
                      for kind, tags in states["required"].items() for tag in tags}
            by_key.update(config["zombie"]["states"])
            for key, quota in by_key.items():
                criteria = "loc" if key in states["state_localization_requirements"] or key.endswith(":equipment_absent") else "class"
                required[f"{model}:state:{key}:{criteria}"] = quota
    elif model == "P":
        required["plant:all_layers"] = config["plant"]["minimum_cells"] if training else 1
        required.update({f"plant_stack:{key}": config["plant"]["per_stack"] if training else 1
                         for key in config["plant"]["stacks"]})
        required.update({f"P:{key}": 1 for key in (*LAYERS, "sleep", "potato", "cob", "special", "cob_side",
                                                  *(f"readable_{k}" for k in LAYERS))})
    elif model == "H-Digit":
        required["digits"] = config["splits"][split]["digits"]
        required["H-Digit:readable:positive"] = required["H-Digit:readable:negative"] = 1
    elif model == "H-Card":
        required.update({f"H-Card:{key}": 1 for key in ("identity", "ready", "progress", "selected", "readable")})
        required.update({f"H-Card:{key}:{polarity}": 1 for key in ("ready", "selected", "readable")
                         for polarity in ("positive", "negative")})
    elif model == "E":
        required.update({f"E:{key}:{head}": 1 for key in E_CLASSES
                         for head in ("heatmap", "offset", "presence:0", "presence:1")})
    else:
        required["ACT:sequences_with_predictions"] = config["splits"][split]["sequence"]
        required["real_review_action"] = config["splits"][split]["real_review_action"]
        for key in ("event", "type", "target", "plant", "slot", "cob_source", "aim", "offset", "success", "observable"):
            required[f"ACT:{key}"] = 1
        required.update({f"actions:{key}": quota if training else 1 for key, quota in config["actions"].items()})
    return required


def run(args):
    started = perf_counter()
    config = read_json(args.config)
    views = {split: Frames(args.data, split, pilot=args.pilot) for split in SPLITS}
    for i, split in enumerate(SPLITS):
        for other in SPLITS[:i]:
            views[split].require_disjoint(views[other])
    totals = {split: audit_split(view, args.verify_images or not args.pilot) for split, view in views.items()}
    missing = {model: {} for model in MODELS}
    for model in MODELS:
        for split in SPLITS:
            missing[model][split] = {key: {"valid": totals[split][key], "minimum": minimum}
                                     for key, minimum in requirements(config, split, model).items()
                                     if totals[split][key] < minimum}
            if model == "ACT" and not args.pilot and not len(View("ACT", views[split])):
                missing[model][split]["frozen_features"] = {"valid": 0, "minimum": 1}
    ready = [name for name in MODELS if not any(missing[name].values()) and not args.pilot]
    key_state_scene_target = config["zombie"]["key_scene_target"]
    scene_warnings = {name: {state: totals["train"][f"{name}:state:{state}:sequences"]
                              for state in config["zombie"]["states"]
                              if totals["train"][f"{name}:state:{state}:sequences"] < key_state_scene_target}
                      for name in Z_SIZE}
    captured = sum(row["images"] for row in totals.values())
    rgb_bytes = sum(row["rgb_bytes"] for row in totals.values())
    label_bytes = sum(row["labels_bytes"] for row in totals.values())
    planned_frames = [26_000 + 1800*20*seconds for seconds in (6, 8, 10)]
    return {"version": VERSION, "pilot": args.pilot, "ready_models": ready, "counts": totals, "missing": missing,
            "data": {split: view.metadata for split, view in views.items()}, "coverage_sha256": digest(args.config),
            "seconds": perf_counter()-started, "z_key_state_scene_warnings": scene_warnings,
            "storage_estimate": {"observed_frames": captured, "rgb_bytes": rgb_bytes, "labels_bytes": label_bytes,
                                 "planned_frames_6_8_10_seconds": planned_frames,
                                 "projected_gib_rgb_and_label": [(rgb_bytes+label_bytes)*n/captured/1024**3
                                                                  for n in planned_frames]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG_DIR/"coverage.json")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify-images", action="store_true")
    parser.add_argument("--require", choices=MODELS)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Coverage output already exists")
    torch.set_num_threads(args.threads)
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, result)
    if args.require and args.require not in result["ready_models"]:
        raise SystemExit(f"{args.require} coverage gate failed: {args.output}")


if __name__ == "__main__":
    main()
