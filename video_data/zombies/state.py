"""Visible zombie phase vocabulary and a recurrent local ONNX recognizer."""
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from ..sources import digest, read_json


POSE_ALIASES = {
    "zombie_normal": "moving", "zombie_dying": "dying", "zombie_burned": "dying",
    "zombie_mowered": "dying", "rising_from_grave": "emerging",
    "bungee_diving": "bungee_descending", "bungee_diving_screaming": "bungee_descending",
    "bungee_at_bottom": "bungee_at_bottom", "bungee_grabbing": "bungee_grab",
    "bungee_rising": "bungee_rising", "bungee_hit_ouchy": "bungee_rising",
    "polevaulter_pre_vault": "pole_held", "polevaulter_in_vault": "pole_vault",
    "polevaulter_post_vault": "moving", "jack_in_the_box_running": "jack_closed",
    "jack_in_the_box_popping": "jack_opening", "bobsled_sliding": "sled_sliding",
    "bobsled_boarding": "sled_boarding", "bobsled_crashing": "sled_crash",
    "newspaper_reading": "newspaper_reading", "newspaper_maddening": "newspaper_break",
    "newspaper_mad": "newspaper_charging", "digger_tunneling": "digger_tunneling",
    "digger_rising": "digger_emerging", "digger_tunneling_pause_without_axe": "digger_tunneling",
    "digger_rise_without_axe": "digger_emerging", "digger_stunned": "digger_emerging",
    "digger_walking": "digger_walking", "digger_walking_without_axe": "digger_walking",
    "dolphin_walking": "dolphin_held", "dolphin_into_pool": "dolphin_riding",
    "dolphin_riding": "dolphin_riding", "dolphin_in_jump": "dolphin_jump",
    "dolphin_walking_in_pool": "dolphin_dismounted", "dolphin_walking_without_dolphin": "dolphin_dismounted",
    "snorkel_walking": "moving", "snorkel_into_pool": "snorkel_submerged",
    "snorkel_walking_in_pool": "snorkel_submerged", "snorkel_up_to_eat": "snorkel_eating",
    "snorkel_eating_in_pool": "snorkel_eating", "snorkel_down_from_eat": "snorkel_submerged",
    "catapult_launching": "catapult_launching", "catapult_reloading": "catapult_reloading",
    "gargantuar_throwing": "gargantuar_throwing", "gargantuar_smashing": "gargantuar_smashing",
    "imp_getting_thrown": "imp_airborne", "imp_landing": "imp_landing",
    "balloon_flying": "balloon_flying", "balloon_popping": "balloon_popping",
    "balloon_walking": "moving", "ladder_carrying": "ladder_carried", "ladder_placing": "ladder_placing",
}
POSES = ("moving", "eating", "pogo_bouncing", "dancer_summoning", *sorted(
    set(POSE_ALIASES.values())-{"moving"}))
CONDITIONS = ("clear", "chilled", "frozen")
OBJECTS = ("none", "held")
VISIBLE = "observed"
SIZE = 64
HIDDEN = 64


def truth_pose(row):
    phase = row.get("phase")
    value = POSE_ALIASES.get(phase)
    if value == "moving" and row.get("eating"):
        return "eating"
    if phase and phase.startswith("pogo_"):
        return "pogo_bouncing"
    if phase and phase.startswith(("dancer_snapping", "dancer_raise", "dancer_rising")):
        return "dancer_summoning"
    if phase and phase.startswith("dancer_"):
        return "moving"
    return value


def bounded_box(box, shape):
    x1, y1, x2, y2 = box
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    return x1, y1, min(shape[1], int(np.ceil(x2))), min(shape[0], int(np.ceil(y2)))


def patch(image, box):
    x1, y1, x2, y2 = bounded_box(box, image.shape)
    if x2-x1 < 3 or y2-y1 < 3:
        return None
    return cv2.resize(image[y1:y2, x1:x2], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


class States:
    def __init__(self, model, workers):
        model = Path(model)
        self.meta = read_json(model.with_suffix(".json"))
        if digest(model) != self.meta["sha256"] or self.meta["poses"] != list(POSES):
            raise ValueError("Local zombie state model does not match its metadata")
        options = ort.SessionOptions()
        options.intra_op_num_threads = workers
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
        self.memory = {}

    def reset(self):
        self.memory.clear()

    def advance(self, image, requests):
        crops, ids, boxes, classes = [], [], [], []
        for identity, box, species in requests:
            pixels = patch(image, box)
            if pixels is None:
                continue
            crops.append(pixels)
            ids.append(identity)
            boxes.append(bounded_box(box, image.shape))
            classes.append(species)
        self.memory = {key: self.memory[key] for key in ids if key in self.memory}
        if not ids:
            return {}
        inputs = np.stack(crops).transpose(0, 3, 1, 2).astype(np.float32)/255
        hidden = np.stack([self.memory.get(identity, np.zeros(HIDDEN, np.float32)) for identity in ids])
        feed = {"image": inputs, "prior": hidden}
        if self.meta.get("typed"):
            feed["species"] = np.asarray(classes, dtype=np.int64)
        pose, condition, held, masks, memories = self.model.run(None, feed)
        result = {}
        for i, identity in enumerate(ids):
            self.memory[identity] = memories[i]
            entry = {}
            for key, choices, scores in (("pose", POSES, pose[i]), ("condition", CONDITIONS, condition[i]),
                                         ("object", OBJECTS, held[i])):
                best = int(scores.argmax())
                name = choices[best]
                if name in self.meta["enabled"].get(key, []) and scores[best] >= .8:
                    entry[key] = name, float(scores[best])
            if self.meta.get("mask_enabled"):
                x1, y1, x2, y2 = boxes[i]
                entry["mask"] = (boxes[i], cv2.resize(masks[i], (x2-x1, y2-y1)) >= self.meta.get("mask_threshold", .8))
            result[identity] = entry
        return result


def occlusion_fractions(image, cal, board, mask_entries):
    """Intersections with per-attribute regions of a validated pixel mask."""
    from ..recognition.geometry import logical_rect

    if not mask_entries:
        return {}
    union = np.zeros(image.shape[:2], dtype=bool)
    for (x1, y1, x2, y2), mask in mask_entries:
        union[y1:y2, x1:x2] |= mask
    coverage = {}
    for row, col in board:
        x1, y1, x2, y2 = logical_rect(cal, row, col)
        groups = (
            ((x1+10, y1-12, x2-10, y2-16), ("subject", "special", "sleep", "damage", "cob_ready")),
            ((x1+8, y2-26, x2-8, y2-6), ("base", "crater")),
            ((x1+4, y2-46, x2-4, y2-8), ("protection", "ladder", "protection_damage")),
        )
        for rect, attributes in groups:
            left, top, right, bottom = bounded_box(rect, image.shape)
            patch_mask = union[top:bottom, left:right]
            if patch_mask.size:
                ratio = float(patch_mask.mean())
                if ratio >= .45:
                    coverage.update({(row, col, key): ratio for key in attributes})
    return coverage
