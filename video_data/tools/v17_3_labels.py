"""Read shared native captures as masked visual targets and native action truth."""
from bisect import bisect_left, bisect_right

import cv2
import numpy as np
from pycocotools import mask

from ..calibration import Calibration, crop
from ..recognition.geometry import card_rect, scale_rects, tile
from ..recognition.hud import SUN
from .truth import card_truth

CAL = Calibration((0, 0, 800, 600))
LAYERS = ("subject", "base", "protection", "ladder")


def visual_cells(frame):
    """Candidate optical supervision excludes opaque external coverage by region."""
    excluded = np.zeros((600, 800), dtype=bool)
    for name in ("2", "9", "11", "13", "explosion", "doom_smoke", "additive"):
        rle = frame["effects"].get(name)
        if rle:
            excluded |= mask.decode(rle).astype(bool)
    labels = []
    for source in frame["native_truth"]["cells"]:
        cell = dict(source)
        detail, _ = scale_rects(CAL, cell["row"], cell["col"])
        region = crop(excluded, detail)
        if region.mean() >= .10:
            for key in (*LAYERS, "crater", "special", "sleep", "damage", "protection_damage", "cob_ready", "cob_side"):
                cell[key] = None
        labels.append(cell)
    return labels


def visual_cards(frame, image):
    cards = frame["board"]["cards"]
    for card in cards:
        labels = card_truth(card)
        # CanPickUp also depends on the current cursor. It can disagree with the packet's visible tint.
        labels["card_available"] = None
        yield tile(image, card_rect(card["slot"]+1, len(cards))), labels


def sun_target(frame, image):
    patch = crop(image, SUN)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # Require a visible packet-like number background. Keep raw numerical truth in the native record.
    paper = (hsv[..., 0] >= 12) & (hsv[..., 0] <= 48) & (hsv[..., 2] >= 150)
    return patch, frame["native_truth"]["sun"] if paper.mean() >= .45 else None


def input_truth(rows, evidence):
    """Bind inputs to exact engine events and strictly bracketing captured frames."""
    events_by_tick = {}
    for event in evidence["native_events"]:
        events_by_tick.setdefault(event[0], []).append(event)
    ticks = [r["tick"] for r in rows]
    results = []
    expected = {"plant": "plant_placed", "coffee": "plant_placed", "pumpkin": "plant_placed",
                "cherry": "plant_placed", "fire_cob": "cob_fire", "shovel": "plant_loss"}
    for command in evidence["inputs"]:
        at, kind = command["tick"], command["kind"]
        candidates = [e for e in events_by_tick.get(at, ()) if e[1] == expected.get(kind)
                      and (kind != "shovel" or e[9] == "shovel")]
        event = candidates[0] if len(candidates) == 1 else None
        success = True if event else False if not command["accepted"] else None
        i, j = bisect_left(ticks, at)-1, bisect_right(ticks, at)
        basis = "native_event" if event else "rejected_input" if success is False else None
        if kind == "collect_sun" and command["accepted"] and j < len(rows):
            target = int(command["command"].split()[-1])
            last = rows[j-1]["board"]
            following = rows[j]["board"]
            if (any(s["id"] == target for s in last["sun_pickups"])
                    and all(s["id"] != target for s in following["sun_pickups"])
                    and following["sun_pending"] > last["sun_pending"]):
                success, basis = True, "pickup_removed_and_pending_sun_increased"
        results.append(dict(**command, success=success, confirmed_event=event, earliest_us=at*10_000,
                            latest_us=at*10_000, proof=basis, scene_id=rows[0]["scene_id"],
                            before_frame=rows[i]["frame_id"] if i >= 0 else None,
                            after_frame=rows[j]["frame_id"] if j < len(rows) else None))
    return results
