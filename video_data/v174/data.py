"""Read shared canonical frames through task-specific, masked dataset views."""
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pycocotools import mask as coco_mask

from .models import ACTIONS, ACT_CLASSES, E_CLASSES, LAYERS, P_BINARY, P_CLASSES, RESULTS, Z_NAMES, Z_SIZE
from .timeline import FEATURES, STEP_US, WINDOW, feature_grid, window_starts
from ..recognition.geometry import card_rect, dual_tiles, tile
from ..recognition.hud import SUN
from ..recognition.states import SPECIALS, MUSHROOMS
from ..sources import digest, read_json
from ..tools.v17_3_labels import CAL, sun_target, visual_cells
from ..zombies.part_data import Transform, read_labels, labels_for
from ..zombies.registry import CLASS_ID

VERSION = "pvz-v17.4.1"
NATIVE_SUPERVISION_VERSION = "pvz-v17.6-optical-2"
P_KEYS = tuple(P_CLASSES) + tuple(f"readable_{key}" for key in LAYERS)
CARD_KEYS = ("identity", "ready", "progress", "selected", "readable")
ACT_REGRESSION = {"aim", "offset", "observable"}
SPLITS = ("train", "validation", "test")


def tensorize(values, binary):
    valid = torch.tensor([value is not None for value in values], dtype=torch.bool)
    truth = torch.tensor([0 if value is None else value for value in values],
                         dtype=torch.float32 if binary else torch.int64)
    return truth, valid


def color_tensor(pixels, scale=255):
    if pixels.ndim == 2:
        return torch.from_numpy(pixels.copy())[None].float().div_(scale)
    return torch.from_numpy(pixels[..., ::-1].transpose(2, 0, 1).copy()).float().div_(scale)


_update_images = None


@contextmanager
def cache_update_images():
    global _update_images
    previous, _update_images = _update_images, OrderedDict()
    try:
        yield
    finally:
        _update_images = previous


def canonical_image(directory, frame):
    if _update_images is None:
        return read_canonical_image(directory, frame)
    key = (directory, frame.get("video"), frame.get("video_pts_ms"), frame.get("image"))
    if key not in _update_images:
        _update_images[key] = read_canonical_image(directory, frame)
        if len(_update_images) > 24:
            _update_images.popitem(last=False)
    else:
        _update_images.move_to_end(key)
    # Independent augmentations and crops must see the original decoded pixels.
    return _update_images[key].copy()


def read_canonical_image(directory, frame):
    if frame.get("video") is not None:
        from ..v175.storage import video_frame
        return video_frame(directory/frame["video"], frame["video_index"], frame["video_pts_ms"])
    image = cv2.imdecode(np.fromfile(directory / frame["image"], dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (600, 800):
        raise ValueError(f"Expected calibrated 800x600 image: {directory / frame['image']}")
    return image


def digit_patch(image, box):
    x, y, right, bottom = map(int, box)
    if not 0 <= x < right <= image.shape[1] or not 0 <= y < bottom <= image.shape[0]:
        raise ValueError(f"Invalid digit ROI {box}")
    gray = cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2GRAY)
    transform = Transform((0, 0, gray.shape[1], gray.shape[0]), (32, 128))
    return color_tensor(transform.image(gray, cv2.INTER_LINEAR))


def digit_label(row):
    text = row.get("text")
    readable = row.get("readable")
    if text is not None and (readable is not True or not text or not text.isascii() or not text.isdigit()
                             or len(text) + sum(x == y for x, y in zip(text, text[1:])) > 32
                             or int(text) != row.get("value")):
        raise ValueError(f"Invalid optical numeric label: {row}")
    codes = [int(x) for x in text] if text else []
    compression = row.get("compression")
    return {"text": torch.tensor(codes + [10] * (32-len(codes))),
            "text_length": torch.tensor(len(codes)), "text_valid": torch.tensor(bool(codes)),
            "compression": torch.tensor(-1 if compression is None else compression),
            "readable": (torch.tensor(float(readable or False)), torch.tensor(readable is not None))}


def plant_targets(cells):
    grid = {(cell["row"], cell["col"]): cell for cell in cells}
    if len(grid) != len(cells) or any(not 1 <= r <= 6 or not 1 <= c <= 9 for r, c in grid):
        raise ValueError("Invalid or duplicate 1-based grid cell")
    rows = []
    for r in range(1, 7):
        for c in range(1, 10):
            cell = grid.get((r, c), {})
            values = {key: cell.get(key) for key in P_CLASSES}
            for key in LAYERS:
                readable = cell.get(f"readable_{key}")
                if readable is False or ("observation" in cell and readable is not True):
                    values[key] = None
            seed = values["subject"]
            if seed is None:
                for key in ("sleep","potato","cob","special","cob_side"):
                    values[key] = None
            values.update({f"readable_{key}": cell.get(f"readable_{key}") for key in LAYERS})
            values["sleep"] = values["sleep"] if seed in MUSHROOMS else None
            values["potato"] = values["potato"] if seed == 4 else None
            values["cob"] = values["cob"] if seed == 47 else None
            values["special"] = (values["special"] if values["special"] in P_CLASSES["special"]
                                 and values["special"] in SPECIALS.get(seed, ()) else None)
            rows.append({key: (P_CLASSES[key].index(value) if value is not None and key not in P_BINARY else value)
                         for key, value in values.items()})
    return {key: tensorize([row[key] for row in rows], key in P_BINARY) for key in P_KEYS}


def card_availability_context(native, slot):
    """Recover evaluation-only context from same-frame engine state."""
    packet = next((c for c in native.get("board", {}).get("cards", ())
                   if c["slot"] + 1 == slot), {})
    recorded = next((c for c in native.get("cards", ()) if c["slot"] == slot), {})
    sun, cost = native.get("sun"), packet.get("cost", recorded.get("cost"))
    if type(sun) is not int or type(cost) is not int:
        return {}
    cooling = packet["cooldown"] > 0 if "cooldown" in packet else recorded.get("cooling")
    available = packet.get("available", recorded.get("available"))
    return {"sun":sun, "cost":cost, "other":available if sun >= cost and cooling is False else None,
            "available":available}


def card_targets(card):
    for key in ("identity", "ready", "progress", "selected"):
        if card.get("readable") is False and card.get(key) is not None:
            raise ValueError(f"Unreadable card has {key} supervision")
    value = card.get("progress")
    if value is not None and not 0 <= value <= 1:
        raise ValueError("Optical cooldown progress must be in [0, 1]")
    labels = {key: tuple(value.squeeze(0) for value in tensorize([card.get(key)], key != "identity"))
              for key in CARD_KEYS}
    context = card.get("availability_context") or {}
    labels["availability_context"] = tensorize([context.get(key) for key in ("sun", "cost", "other", "available")], True)
    return labels


def evidence_targets(frame):
    verified = set(frame.get("verified_classes", ()))
    positives = set()
    heatmap = torch.zeros(len(E_CLASSES), 120, 160)
    offset = torch.zeros(len(E_CLASSES), 120, 160, 2)
    valid_heat = torch.zeros_like(heatmap, dtype=torch.bool)
    valid_offset = torch.zeros_like(heatmap, dtype=torch.bool)
    locations, collisions = set(), set()
    for kind in verified:
        valid_heat[E_CLASSES.index(kind)] = True
    for obj in frame.get("objects", ()):
        if obj.get("visible") is not True:
            continue
        kind = obj["kind"]
        if kind in ("carried_plant", "shovel_cursor", "cob_aim") and obj.get("rendered") is not True:
            raise ValueError("Pointer evidence requires rendered pixels")
        positives.add(kind)
        index = E_CLASSES.index(kind)
        x, y = np.asarray(obj["center"], dtype=float) / 5
        if not 0 <= x < 160 or not 0 <= y < 120:
            raise ValueError("Evidence center outside canonical image")
        cx, cy = int(x), int(y)
        left, top, right, bottom = obj["box"]
        if not (0 <= left <= x*5 <= right <= 800 and 0 <= top <= y*5 <= bottom <= 600
                and left < right and top < bottom):
            raise ValueError("Evidence box does not contain center")
        sigma = max(.5, min(right-left, bottom-top)/30)
        radius = math.ceil(3*sigma)
        xs = torch.arange(max(0, cx-radius), min(160, cx+radius+1))
        ys = torch.arange(max(0, cy-radius), min(120, cy+radius+1))
        gaussian = (-(xs[None]-cx).square().add((ys[:, None]-cy).square()) / (2*sigma*sigma)).exp()
        region = heatmap[index, ys[:, None], xs]
        heatmap[index, ys[:, None], xs] = torch.maximum(region, gaussian)
        # Incomplete class annotations mark known center positives only.
        valid_heat[index, cy, cx] = True
        location = (index, cy, cx)
        if location in locations:
            collisions.add(location)
            valid_offset[location] = False
        else:
            valid_offset[location] = True
            offset[location] = torch.tensor((x-cx, y-cy))
        locations.add(location)
    presence = tensorize([True if c in positives else False if c in verified else None for c in E_CLASSES], True)
    return {"heatmap": (heatmap, valid_heat), "offset": (offset, valid_offset), "presence": presence,
            "collisions": torch.tensor(len(collisions))}


def cell_index(cell):
    r, c = cell
    if not (1 <= r <= 6 and 1 <= c <= 9):
        raise ValueError(f"Invalid 1-based cell: {cell}")
    return (r-1)*9+c-1


def action_attributes(row, start):
    return {
        "plant": row.get("plant"), "slot": row["slot"]-1 if row.get("slot") is not None else None,
        "cob_source": cell_index(row["cob_source"]) if row.get("cob_source") is not None else None,
        "target": cell_index(row["target"]) if row.get("target") is not None else None,
        "success": RESULTS.index(row["result"]) if row.get("result") is not None else None,
        "aim": row.get("aim"), "offset": (row["confirm_us"]-start) / STEP_US,
        "observable": row.get("observable"),
    }


ACTION_FIELDS = {
    "plant": {"plant", "slot", "target"},
    "shovel": {"target"},
    "fire_cob": {"cob_source", "aim"},
    "collect_sun": {"aim"},
    "cancel": {"plant", "slot", "cob_source", "target", "aim"},
    "failed": {"plant", "slot", "cob_source", "target", "aim"},
}


def action_targets(events, start, step_count, exhaustive):
    length = max(WINDOW, step_count)
    total = (length, len(ACTIONS))
    event = torch.zeros(length), torch.zeros(length, dtype=torch.bool)
    kind = torch.zeros(total), torch.zeros(total, dtype=torch.bool)
    if exhaustive:
        event[1][:step_count] = True
    grouped = defaultdict(list)
    natural = torch.zeros(length, dtype=torch.bool)
    for row in events:
        if row.get("confirm_us") is None:
            continue
        position = (row["confirm_us"]-start)//STEP_US
        if 0 <= position < step_count:
            if row.get("actor") == "player":
                grouped[position, ACTIONS.index(row["kind"])].append(row)
            elif row.get("actor") == "natural" and row.get("confuser"):
                natural[position] = True
    values = {"event": event, "type": kind}
    for key in (*ACT_CLASSES, "aim", "offset", "observable"):
        shape = (*total, 2) if key == "aim" else total
        values[key] = torch.zeros(shape, dtype=torch.float32 if key in ACT_REGRESSION else torch.long),                       torch.zeros(total, dtype=torch.bool)
    for (position, category), rows in grouped.items():
        event[0][position] = 1
        event[1][position] = True
        if exhaustive:
            kind[1][position] = True
        kind[0][position, category] = 1
        kind[1][position, category] = True
        if len(rows) != 1:
            continue
        applicable = ACTION_FIELDS[ACTIONS[category]] | {"success", "offset", "observable"}
        for key, value in action_attributes(rows[0], start+position*STEP_US).items():
            if value is None or key not in applicable:
                continue
            if key in ACT_CLASSES and not 0 <= value < ACT_CLASSES[key]:
                raise ValueError(f"Invalid action field {key}: {value}")
            if key == "aim" and (len(value) != 2 or any(not 0 <= coord <= 1 for coord in value)):
                raise ValueError("ACT aim must be normalized")
            values[key][0][position, category] = torch.as_tensor(value)
            values[key][1][position, category] = True
    values["collisions"] = torch.tensor(sum(len(rows) > 1 for rows in grouped.values()))
    values["natural"] = natural
    return values


class Frames:
    def __init__(self, root, split, *, pilot=False, development=False, feature_root=None, view_index=None):
        self.split = split
        self.pilot = pilot
        self.development = development
        self.shards = []
        self.metadata = []
        self.groups = set()
        self.images = set()
        split_path = Path(root)/split
        manifests = [split_path/"manifest.json"] if (split_path/"manifest.json").is_file() else sorted(
            path for path in split_path.glob("*/manifest.json") if ".pending" not in path.parent.name)
        for manifest_path in manifests:
            path = manifest_path.parent
            manifest = read_json(manifest_path)
            labels = read_labels(path)
            label_path = path/manifest.get("labels_file", "labels.jsonl")
            actual = digest(label_path)
            if len(labels) != manifest["frames"] or actual != manifest["labels_sha256"]:
                raise ValueError(f"Bad frame manifest: {path}")
            statuses = ("reviewed", "development") if development else ("reviewed",)
            if not pilot and (manifest.get("version") != VERSION or manifest.get("label_status") not in statuses):
                raise ValueError(f"Formal dataset requires reviewed {VERSION}: {path}")
            if (not pilot and not development and "role" in manifest.get("plan", {})
                    and manifest.get("supervision_version") != NATIVE_SUPERVISION_VERSION):
                raise ValueError(f"Native formal data requires {NATIVE_SUPERVISION_VERSION}: {path}")
            if any(row["split"] != split for row in labels):
                raise ValueError(f"Split mismatch: {path}")
            if not pilot and any(not row.get("source_id") for row in labels):
                raise ValueError(f"Missing source identity: {path}")
            if not pilot:
                keys = ("frame_id", "segment_id", "pts", "time_base", "time_us")
                if any(any(row.get(key) is None for key in keys) for row in labels):
                    raise ValueError(f"Missing PTS, time base, segment or frame identity: {path}")
                if any(len(row["time_base"]) != 2 or any(not isinstance(n, int) or n <= 0 for n in row["time_base"])
                       for row in labels):
                    raise ValueError(f"Invalid time base: {path}")
            events = self.sidecar(path, manifest, "actions")
            predictions = self.sidecar(path, manifest, "predictions")
            features_sha = manifest.get("predictions_sha256")
            if feature_root is not None:
                from ..v175.cache import load_cache
                predictions, features_sha = load_cache(Path(feature_root)/split/path.name, path, manifest)
            self.metadata.append({"manifest": digest(manifest_path), "labels": actual,
                                  "actions": manifest.get("actions_sha256"),
                                  "predictions": features_sha})
            self.groups.update(row.get("source_id", row["scene_id"]) for row in labels)
            self.groups.update(row["scene_id"] for row in labels)
            self.groups.update(row["parent_source_id"] for row in labels if row.get("parent_source_id"))
            self.groups.update((row.get("engine_sha256", manifest.get("engine_sha256")), row["seed"])
                               for row in labels if row.get("seed") is not None)
            self.images.update(row.get("rgb_sha256", row["sha256"]) for row in labels)
            self.shards.append((path, manifest, labels, events, predictions))
        if not self.shards:
            raise ValueError(f"No shards found in {root}/{split}")
        self.selection = None
        self.p_r2 = False
        if view_index is not None:
            index = read_json(view_index)
            actual = {path.name:manifest["labels_sha256"] for path,manifest,*_ in self.shards}
            if index["source_hashes"][split] != actual:
                raise ValueError("View index labels differ from these shards")
            self.selection = index["views"].get(split)
            self.p_r2 = index.get("kind") == "P-r2-frozen-view"
            self.metadata.append({"view_index":digest(view_index)})

    @staticmethod
    def sidecar(path, manifest, name):
        filename = path / f"{name}.json"
        declared = manifest.get(f"{name}_sha256")
        if declared is None:
            return None
        if digest(filename) != declared:
            raise ValueError(f"Invalid {name} hash: {path}")
        return read_json(filename)

    def require_disjoint(self, other):
        if self.groups & other.groups or self.images & other.images:
            raise ValueError(f"Source sequence, native seed, or image across {self.split}/{other.split}")


def pilot_cell(frame):
    rows = visual_cells(frame)
    for row in rows:
        state = row.get("special")
        if row["subject"] == 4 and state in P_CLASSES["potato"]:
            row["potato"] = state
        if row["subject"] == 47 and state in P_CLASSES["cob"]:
            row["cob"] = state
    return rows


def visual_zombies(frame, transform, exclusion=None):
    annotated = frame.get("optical", {}).get("zombies", frame)
    if annotated is None or not annotated.get("exhaustive", True):
        return None
    if annotated.get("layout") == "optical_boxes":
        return {"entity": optical_boxes(annotated["entities"], transform)}
    # Formal detection views use the same raster/observable transform as V17.1.
    output = labels_for({"entities": annotated["entities"], "parts": []}, transform, exclusion)["entity"]
    if "valid" in annotated:
        from ..zombies.part_data import entity_targets
        ids = [entity["id"] for entity, *_ in entity_targets(annotated, transform, exclusion)]
        for key, valid in annotated["valid"].items():
            selected = torch.as_tensor([valid.get(str(i), False) for i in ids], dtype=torch.bool)
            if key == "mask":
                output["mask_valid"] = selected
            elif key == "category":
                output[key][~selected] = -1
            else:
                output[key][~selected] = torch.nan
    return {"entity": output}


def optical_boxes(rows, transform):
    """Formal optical annotations may have a box without a reviewed mask."""
    size = transform.height, transform.width
    axes = np.array((transform.width, transform.height), dtype=np.float32)

    def project(points, *, normalized):
        if points is None:
            return (float("nan"),)*4
        left, top, right, bottom = points
        coords = np.asarray([transform.point((left, top)), transform.point((right, bottom))])
        return (coords/axes if normalized else coords).reshape(4)

    values = []
    for row in rows:
        if row.get("visible_box") is None:
            continue
        box = project(row["visible_box"], normalized=False)
        if not (box[0] < box[2] and box[1] < box[3]):
            raise ValueError(f"Empty optical box: {row['id']}")
        valid = row.get("valid", {})
        visible_type = row.get("visible_class")
        observable = row.get("observable")
        category = (CLASS_ID[visible_type] if visible_type is not None and observable is True
                    and valid.get("category", True) else -1)
        use_mask = row.get("mask") is not None and valid.get("mask", True)
        mask = (transform.image(coco_mask.decode(row["mask"]), cv2.INTER_NEAREST) if use_mask
                else np.zeros(size, dtype=np.uint8))
        attributes = {key: row.get(key) if valid.get(key, True) else None
                      for key in ("amodal_box", "anchor", "lane", "visibility", "observable")}
        values.append((box, category, mask, use_mask, project(attributes["amodal_box"], normalized=True),
                       np.asarray(transform.point(attributes["anchor"]))/axes,
                       *[(float(attributes[key]) if attributes[key] is not None else float("nan"),)
                         for key in ("lane", "visibility", "observable")]))
    return {key: torch.as_tensor(np.asarray([row[column] for row in values], dtype=dtype).reshape(len(values), *shape))
            for column, (key, shape, dtype) in enumerate((
                ("box", (4,), np.float32), ("category", (), np.int64), ("mask", size, np.uint8),
                ("mask_valid", (), bool), ("amodal", (4,), np.float32), ("anchor", (2,), np.float32),
                ("lane", (1,), np.float32), ("visibility", (1,), np.float32), ("observable", (1,), np.float32)))}


class View(Dataset):
    def __init__(self, name, frames: Frames, *, training=False):
        self.name = name
        self.frames = frames
        self.samples = []
        self.training = training
        self.p_r2 = getattr(frames, "p_r2", False)
        self.segments = []
        self.cell_selection = [] if frames.selection and "P" in frames.selection and name=="P" else None
        for path, manifest, labels, events, predictions in frames.shards:
            if name == "ACT":
                if predictions is None or events is None:
                    continue
                validate_features(predictions, frames.split, {r[key] for r in labels for key in ("scene_id", "source_id")},
                                  development=frames.development)
                observed_segments = {row["segment"] for row in predictions["observations"]}
                for segment in events["segments"]:
                    if segment["id"] not in observed_segments:
                        continue
                    self.segments.append((segment, predictions["observations"]))
                    starts = window_starts(segment["grid_positions"])
                    self.samples.extend((segment, start, predictions["observations"]) for start in starts)
                continue
            for row in labels:
                if manifest.get("plan", {}).get("role") == "act":
                    continue
                optical = row.get("optical", {})
                if name in Z_NAMES and (frames.pilot or "zombies" in optical):
                    self.samples.append((path, row, None))
                if name == "P" and (frames.pilot or "cells" in optical):
                    if self.cell_selection is not None:
                        chosen = frames.selection["P"].get(f'{path.name}/{row["frame_id"]}',())
                        if not chosen:
                            continue
                        self.cell_selection.append(chosen)
                    self.samples.append((path, row, None))
                if name == "H-Digit":
                    entries = [None] if frames.pilot else optical.get("digits", ())
                    if frames.selection and "H-Digit" in frames.selection:
                        indices = frames.selection["H-Digit"].get(f'{path.name}/{row["frame_id"]}',())
                        entries = [entries[i] for i in indices]
                    self.samples.extend((path, row, label) for label in entries)
                if name == "H-Card":
                    entries = ([{"identity": c["plant"], "slot": c["slot"]} for c in row["native_truth"]["cards"]]
                               if frames.pilot else optical.get("cards", ()))
                    self.samples.extend((path, row, label | {"slots": label.get("slots", len(entries))}) for label in entries)
                if name == "E" and "evidence" in optical:
                    self.samples.append((path, row, optical["evidence"]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        name = self.name
        path, row, extra = self.samples[index]
        if name == "ACT":
            segment, offset, records = path, row, extra
            start = segment["start_us"] + offset*STEP_US
            length = min(WINDOW, segment["grid_positions"] - offset)
            sequence = feature_grid(records, segment["id"], start, length)
            if self.training:
                from .augment import drop_observations
                sequence = drop_observations(sequence, random)
            sequence = np.pad(sequence, ((0, WINDOW-length), (0, 0)))
            labels = action_targets(segment["events"], start, length, segment["exhaustive"])
            return (torch.from_numpy(sequence),), labels
        image = canonical_image(path, row)
        if self.training:
            from .augment import degrade
            image = degrade(image, random)
        if name in Z_NAMES:
            h, w = Z_SIZE[name]
            transform = Transform((0, 0, 800, 600), (h, w))
            pixels = transform.image(image, cv2.INTER_LINEAR, 114)
            labels = visual_zombies(row, transform)
            return (torch.from_numpy(pixels.transpose(2, 0, 1).copy()).float(),), labels
        if name == "P":
            cells = pilot_cell(row) if self.frames.pilot else row["optical"]["cells"]
            tiles, geometry = zip(*(dual_tiles(image, CAL, r, c) for r in range(1, 7) for c in range(1, 10)))
            if getattr(self, "p_r2", False):
                pixels = np.asarray(tiles, dtype=np.uint8)
                planar = np.ascontiguousarray(pixels[..., ::-1].transpose(0, 1, 4, 2, 3))
                x = torch.from_numpy(planar).float().div_(255)
            else:
                x = torch.stack([torch.stack([color_tensor(patch) for patch in pair]) for pair in tiles])
            targets = plant_targets(cells)
            if getattr(self, "p_r2", False):
                from .models import PUMPKIN_DAMAGE
                from .p_r2 import damage_label

                native = {(cell["row"], cell["col"]): cell for cell in row["native_truth"]["cells"]}
                labels = [None] * 54
                for cell in cells:
                    position = cell["row"], cell["col"]
                    value = damage_label(cell, native[position])
                    if value is not None:
                        labels[(position[0] - 1) * 9 + position[1] - 1] = PUMPKIN_DAMAGE.index(value)
                targets["pumpkin_damage"] = tensorize(labels, False)
            if self.cell_selection is not None:
                active = torch.zeros(54,dtype=torch.bool)
                active[self.cell_selection[index]] = True
                targets = {key:(value,mask & active) for key,(value,mask) in targets.items()}
            return (x, torch.as_tensor(np.asarray(geometry), dtype=torch.float32)), targets
        if name == "H-Digit":
            if extra is None:
                _, sun = sun_target(row, image)
                extra = {"box": SUN, "text": str(sun) if sun is not None else None,
                         "value": sun, "readable": True if sun is not None else None}
            return (digit_patch(image, extra["box"]),), digit_label(extra)
        if name == "H-Card":
            region = extra.get("box") or card_rect(extra["slot"], extra["slots"])
            context = extra.get("availability_context")
            if context is None:
                context = card_availability_context(row.get("native_truth", {}), extra["slot"])
            return (color_tensor(tile(image, region)),), card_targets(extra | {"availability_context":context})
        return (color_tensor(cv2.resize(image, (640, 480))),), evidence_targets(extra)


def validate_features(cache, split, scenes, *, development=False):
    sources = ("prediction", "development_prediction") if development else ("prediction",)
    if (cache.get("version") != VERSION or cache.get("split") != split or cache.get("source") not in sources
            or tuple(cache.get("fields", ())) != FEATURES):
        raise ValueError("ACT requires frozen visual prediction features with the V17.4 schema")
    lineage = cache["models"]
    if set(lineage) != {"P", "Z", "H-Digit", "H-Card", "E"}:
        raise ValueError("Missing ACT upstream model lineage")
    for model in lineage.values():
        if len(model["sha256"]) != 64 or (cache["source"] == "prediction" and
                (not model["frozen"] or model.get("diagnostic", True))):
            raise ValueError("Invalid frozen model lineage")
        if scenes.intersection(model["training_scenes"]) and (split != "train" or not cache.get("in_sample")):
            raise ValueError("ACT source sequence also used for visual training")
