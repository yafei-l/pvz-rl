"""Reject context-only plant hypotheses when the last empty anchor stays visible."""
import cv2
import numpy as np

from .geometry import plant_anchor
from ..calibration import crop
from ..schema import field


class Anchors:
    def __init__(self):
        self.reset()

    def reset(self):
        self.empty = {}

    def apply(self, image, cal, board, now, peripheral_motion):
        if image is None or now is None:
            return
        for loc, row in board.items():
            subject = row["subject"]
            if not subject["valid"] or subject["method"] == "cached_spatial_feature":
                continue
            confidence = subject["score"] or 0
            x, y = plant_anchor(cal, *loc)
            region = crop(image, (x-20, y-48, x+20, y+4))
            if subject["value"] == -1:
                if confidence >= .83 and row["occlusion"]["value"] not in ("partial", "heavy"):
                    self.empty[loc] = now, region.copy()
                continue
            ref = self.empty.get(loc)
            if not ref or now - ref[0] > 12_000_000 or region.shape != ref[1].shape:
                continue
            delta = cv2.absdiff(region, ref[1]) > 25
            center = float(delta[:30].mean())
            bottom = float(delta[30:].mean())
            if confidence < .93 and (loc in peripheral_motion or center < .16 and bottom > .27):
                row["subject"] = field(status="unknown", method="motion_outside_anchor", score=confidence,
                                       candidates=subject["candidates"], basis_start_us=ref[0], basis_end_us=now,
                                       uncertainty="plant_anchor_lacks_change_evidence")
            elif center > .20:
                self.empty.pop(loc, None)
