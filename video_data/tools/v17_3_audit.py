"""Audit active detector supervision and reject missing formal coverage."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from pycocotools import mask

from ..sources import atomic_json, digest, read_json
from ..zombies.part_data import Transform, data_shards, entity_targets, iter_labels
from ..zombies.registry import CLASSES, CLASS_ID


def native_class(row):
    if row["type"] in (2, 4):
        prefix = "duck_" if row["row"] in (2, 3) else ""
        return prefix + ("cone" if row["type"] == 2 else "bucket")
    return next((c.slug for c in CLASSES if int(c.kind) == row["type"]), row["native_appearance"])


def states(row, previous, plants, frame):
    kind = native_class(row)
    phase = row["phase_name"]
    tags = {"all", phase or "unknown_phase"}
    if not row["alive"]:
        return kind, {"dead_or_debris"}
    moving = row["velocity_x"] and not row["not_walking"] and not row["eating"] and row["frozen_ticks"] == 0
    if row["eating"]:
        tags.add("eating")
    if moving:
        tags.add("moving")
        if phase == "zombie_normal":
            tags.add("walking")
        if phase == "digger_walking" and row["backwards"]:
            tags.add("right_walk")
    if kind == "digger" and row["x"] < 125 and phase in ("digger_stunned", "digger_walking", "digger_walking_without_axe"):
        tags.add("left_above_ground")
    if row["hp"] < row["max_hp"]:
        tags.add("damaged")
    missing_gear = ((kind in ("cone", "bucket", "duck_cone", "duck_bucket", "football", "digger") and not row["helm"])
                    or (kind == "digger" and not row["has_object"]) or (kind == "screen" and not row["shield"])
                    or (kind == "pogo" and phase == "zombie_normal" and not row["has_object"]))
    if missing_gear:
        tags.add("equipment_absent")
    if kind == "ladder" and not row["ladder_carrying"] and not row["ladder_placing"] and phase == "zombie_normal":
        tags.add("ladder_lost")
    if previous and previous["backwards"] != row["backwards"]:
        tags.add("turn_observed")
    if row["visible_box"] and (row["visible_box"][0] == 0 or sum(row["visible_box"][::2]) == 800
                               or row["visible_box"][1] == 0 or sum(row["visible_box"][1::2]) == 600):
        tags.add("edge_clipped")
    if row["visibility"] is not None and row["visibility"] < .25:
        tags.add("heavy_occlusion")
    if (plants is not None and row["full_pixels"] > row["visible_pixels"] and row["full_pixels"]
            and np.count_nonzero(mask.decode(row["amodal"]) & ~mask.decode(row["modal"]).astype(bool) & plants) >= 12):
        tags.add("plant_occluded")
    if kind == "imp":
        tags.add("small_body")
    if row["additive_mean"] and row["additive_mean"] >= .1:
        tags.add("additive_effect")
    board = frame.get("board") or {}
    if kind in ("zamboni", "catapult") and any(p["row"] == row["row"] and
            abs((p["col"]*80+80)-(row["x"]+55)) <= 110 for p in board.get("plant_details", ())):
        tags.add("near_plant")
    return kind, tags


def audit(root, splits, config, *, validate_images=False, sequences=False):
    start = perf_counter()
    transform = Transform((0, 0, 800, 600), (736, 960))
    counts = defaultdict(Counter)
    scene_ids, instance_ids = defaultdict(set), defaultdict(set)
    partitions = {k: set() for k in ("seed", "scene_id", "rgb_sha256")}
    hashes, errors, pilot, frames = {}, [], False, Counter()
    board_counts = Counter()
    observed = set()
    for split in splits:
        keys = {k: set() for k in partitions}
        folders = list(data_shards([root/split], sequences))
        if not folders:
            errors.append(f"missing_shards:{split}")
        for folder in folders:
            manifest = read_json(folder/"manifest.json")
            sha = digest(folder/"labels.jsonl")
            hashes[str(folder.relative_to(root))] = sha
            if sha != manifest["labels_sha256"]:
                errors.append(f"label_hash:{folder}")
                continue
            pilot |= manifest["label_status"] != "reviewed"
            used = retained = 0
            history = {}
            last = {}
            local_rgb = set()
            thumbnails = {}
            events_path = folder/"events.json"
            saved = read_json(events_path) if validate_images and events_path.exists() else None
            crush = set()
            if isinstance(saved, dict):
                board_counts['event_drops'] += saved["event_drops"]
                for item in saved["inputs"]:
                    board_counts[f'input:{item["kind"]}:{item["accepted"]}'] += 1
                for event in saved["native_events"]:
                    board_counts[f'event:{event[1]}'] += 1
                    if event[1] == "plant_loss" and event[11] == 12:
                        crush.add((event[0], event[10]))
            for frame in iter_labels(folder):
                used += 1
                if frame["split"] != split:
                    errors.append(f"wrong_split:{folder}:{frame['frame_id']}")
                scene = frame["scene_id"]
                stamp = frame["pts_us"]
                if scene in last and stamp <= last[scene]:
                    errors.append(f"non_increasing_time:{folder}:{frame['frame_id']}")
                previous_stamp = last.get(scene, -1)
                last[scene] = stamp
                for key in keys:
                    keys[key].add(frame[key])
                retained += frame["rgb_sha256"] not in local_rgb
                local_rgb.add(frame["rgb_sha256"])
                if validate_images:
                    path = folder/frame["image"]
                    image = cv2.imread(str(path))
                    if image is None or image.shape != (600, 800, 3) or digest(path) != frame["sha256"]:
                        errors.append(f"image_geometry_or_hash:{path}")
                    else:
                        thumb = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (80, 60),
                                           interpolation=cv2.INTER_AREA)
                        previous = thumbnails.get(scene)
                        if previous is not None and cv2.absdiff(thumb, previous).mean() < .30:
                            board_counts["within_scene_neighbor_near_duplicate"] += 1
                        thumbnails[scene] = thumb
                support = {e["id"]: (box, cat) for e, box, _, _, cat in entity_targets(frame, transform)}
                raw_plants = frame["effects"].get("5")
                needs_mask = any(e["full_pixels"] > e["visible_pixels"] > 0 for e in frame["entities"])
                plants = mask.decode(raw_plants).astype(bool) if raw_plants and needs_mask else None
                for e in frame["entities"]:
                    identifier = (scene, e["id"])
                    native, tags = states(e, history.get(identifier), plants, frame)
                    history[identifier] = e
                    if any(actor == e["id"] and previous_stamp < tick*10_000 <= stamp for tick, actor in crush):
                        tags.add("crush_event")
                    target = support.get(e["id"])
                    for tag in tags:
                        key = split, native, tag
                        counts[key]["raw"] += 1
                        scene_ids[key].add(scene)
                        instance_ids[key].add(identifier)
                        counts[key][f'row:{e["row"]+1}'] += 1
                        if not target:
                            counts[key]["no_localization"] += 1
                            continue
                        box, cat = target
                        w, h = box[2]-box[0], box[3]-box[1]
                        size = "le32²" if w*h <= 32**2 else "le64²" if w*h <= 64**2 else "gt64²"
                        counts[key][f"size:{size}"] += 1
                        counts[key][f'x:{min(7, int(max(0, e["x"])/100))}'] += 1
                        counts[key]["localization"] += 1
                        counts[key]["observable_negative" if cat < 0 else "observable_positive"] += 1
                        if cat >= 0:
                            counts[key]["class:"+CLASSES[cat].slug] += 1
                            if CLASS_ID.get(native) == cat:
                                counts[key]["correct_class"] += 1
                                observed.add((key, scene))
                board = frame.get("native_truth")
                if board is not None:
                    board_counts["board_frames"] += 1
                    if len(board["cells"]) != 54 or len({(c["row"], c["col"]) for c in board["cells"]}) != 54:
                        errors.append(f"board_cell_geometry:{folder}:{frame['frame_id']}")
                    for cell in board["cells"]:
                        for layer in ("subject", "base", "protection", "ladder", "special"):
                            board_counts[f'{layer}:{cell[layer]}'] += 1
                    board_counts[f'sun:{board["sun"]}'] += 1
                    for card in board["cards"]:
                        for key in ("plant", "cooling", "affordable", "available", "selected", "cooldown_ratio"):
                            board_counts[f'card:{key}:{card[key]}'] += 1
            if used != manifest["frames"]:
                errors.append(f"frame_count:{folder}")
            frames[split] += used
            board_counts["exact_duplicate_frames_within_shard"] += used-retained
        for key in keys:
            overlap = partitions[key] & keys[key]
            if overlap:
                errors.append(f"split_overlap:{split}:{key}:{len(overlap)}")
            partitions[key].update(keys[key])
    class_scenes = Counter(key for key, _ in observed)
    missing, low = [], []
    for split in splits:
        for kind, required in config["required"].items():
            for state in ("all", *required):
                key = split, kind, state
                name = ":".join(key)
                task = "localization" if f"{kind}:{state}" in config["state_localization_requirements"] else "correct_class"
                n = counts[key][task]
                if not n:
                    missing.append(name)
                elif n < config["minimum_class_frames_warning"] or (
                        class_scenes[key] if task == "correct_class" else len(scene_ids[key])
                        ) < config["minimum_independent_scenes_warning"]:
                    low.append(name)
    return dict(frames=dict(frames), labels_sha256=hashes, pilot=pilot, errors=errors, missing=missing,
                low_support=low, eligible=not (pilot or errors or missing), board_and_input_counts=dict(board_counts),
                seconds=perf_counter()-start, group_rows=[
                    dict(split=k[0], category=k[1], state=k[2], counts=dict(c), scenes=len(scene_ids[k]),
                         instances=len(instance_ids[k]), class_scenes=class_scenes[k])
                    for k,c in sorted(counts.items())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/video-v17.3-coverage.json"))
    parser.add_argument("--split", action="append", choices=("train", "validation", "test"))
    parser.add_argument("--sequences", action="store_true")
    parser.add_argument("--verify-images", action="store_true")
    parser.add_argument("--require-formal", action="store_true")
    args = parser.parse_args()
    if args.require_formal and (args.sequences or set(args.split or ()) not in (set(), {"train", "validation", "test"})):
        parser.error("Formal detector coverage must check all three static splits")
    if args.output.exists():
        parser.error("Use a new output file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    report = audit(args.data, args.split or ("train", "validation", "test"), read_json(args.config),
                   validate_images=args.verify_images, sequences=args.sequences)
    report["config_sha256"] = digest(args.config)
    atomic_json(args.output, report)
    print({k: report[k] for k in ("frames", "eligible", "seconds")}, "missing", len(report["missing"]))
    if report["errors"] or args.require_formal and not report["eligible"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
