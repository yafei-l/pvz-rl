"""Local visible interference candidates in canonical game pixels."""
import cv2
import numpy as np

from .geometry import logical_rect
from ..calibration import crop
from ..schema import field

CAUSES = ("fixed_overlay", "game_prompt", "sun_or_projectile", "self_animation", "neighbor_plant",
          "zombie", "destructive_effect", "unknown")


class Effects:
    def __init__(self):
        self.sun_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.reset()

    def reset(self):
        self.bands = []
        self.stable = []
        self.effects = None

    def detect(self, image, now=None):
        h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
        bright = (v > 247) & (s < 26)
        yellow = (h >= 18) & (h <= 35) & (s > 170) & (v > 241)
        sun = cv2.morphologyEx(yellow.astype(np.uint8), cv2.MORPH_CLOSE, self.sun_kernel)
        count, _, boxes, _ = cv2.connectedComponentsWithStats(sun, connectivity=8)
        objects = []
        mask = np.zeros(h.shape, dtype=bool)
        for x, y, w, height, area in boxes[1:count]:
            if not (12 <= w <= 68 and 12 <= height <= 68 and area >= 80 and .65 <= w/height <= 1.5 and y > 65):
                continue
            rect = (int(x), int(y), int(x+w), int(y+height))
            objects.append(dict(kind="sun_candidate", rect=rect))
            mask[y:y+height, x:x+w] |= sun[y:y+height, x:x+w].astype(bool)
        cores = cv2.boxFilter((bright | yellow).astype(np.float32), -1, (17, 17))
        effects = cores > .62
        effects[:86] = False
        effects[578:] = False
        self.effects = effects
        mask[86:578] |= effects[86:578]
        dark = (v < 75) & (s < 85)
        dark[0:86] = False
        dark[568:] = False
        closed = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3,17), dtype=np.uint8))
        count, _, boxes, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        white_text = (v > 170) & (s < 80)
        bands = []
        self.stable = []
        for x,y,w,hh,area in boxes[1:count]:
            if not (w >= 120 and 11 <= hh <= 90 and w/hh >= 3.1 and area >= .45*w*hh):
                continue
            rect = int(x), int(y), int(x+w), int(y+hh)
            roi = crop(white_text, rect)
            if not .008 <= roi.mean() <= .40:
                continue
            glyph_rows = np.count_nonzero(roi.mean(axis=1) > .015)
            if glyph_rows < 5:
                continue
            bars = np.flatnonzero(dark[y:y+hh,x:x+w].mean(axis=1) >= .52)
            if len(bars) < 10:
                continue
            y1, y2 = int(y+bars[0]), int(y+bars[-1]+1)
            mask[y1:y2,x:x+w] = True
            rect = (int(x), y1, int(x+w), y2)
            first = next((stamp for old, stamp in self.bands if max(abs(a-b) for a,b in zip(old,rect)) <= 8), now)
            bands.append((rect, first))
            stable = now is not None and first is not None and now - first >= 500_000
            if stable:
                self.stable.append(rect)
            objects.append(dict(kind="fixed_overlay" if stable else "subtitle_candidate", rect=rect))
        self.bands = bands
        return mask, objects

    def annotate(self, mask, cal, board):
        stable_mask = np.zeros_like(mask)
        for x1, y1, x2, y2 in self.stable:
            stable_mask[y1:y2, x1:x2] = True
        for (row, col), fields in board.items():
            left, top, right, bottom = logical_rect(cal, row, col)
            rect = (left+10, top-14, right-10, bottom-12)
            panel = crop(mask, rect)
            ratio = float(panel.mean()) if panel.size else 0.
            if ratio < .08:
                continue
            fixed = crop(stable_mask, rect)
            destructive = crop(self.effects, rect)
            def cause(overlay, flash, threshold):
                if flash.mean() >= threshold:
                    return "destructive_effect"
                if overlay.mean() >= threshold:
                    return "stable_text_band"
                return "local_bright_interference"
            fields["occlusion"] = field("heavy" if ratio >= .30 else "partial", "estimated",
                                        score=ratio, method=cause(fixed, destructive, .30))
            groups = (
                (slice(None), .30, ("subject", "sleep", "special", "damage", "cob_ready", "cob_side", "cob_entity_id")),
                (slice(-22, None), .42, ("base", "crater")),
                (slice(-42, None), .43, ("protection", "protection_damage", "ladder")),
            )
            for region, threshold, attrs in groups:
                if panel[region].mean() < threshold:
                    continue
                method = cause(fixed[region], destructive[region], threshold)
                for name in attrs:
                    prior = fields[name]
                    fields[name] = field(status="occluded", score=prior["score"], candidates=prior["candidates"],
                                         method=method, uncertainty="attribute_region_obscured")


def apply_entity_occlusion(board, fractions, destruction=()):
    """Consume V17 measured per-attribute mask coverage, never bounding boxes."""
    for (row, col, attr), ratio in fractions.items():
        cell = board.get((row, col))
        if cell and attr in cell and ratio >= .45:
            old = cell[attr]
            cell[attr] = field(status="occluded", method="zombie_occlusion", score=old["score"],
                               candidates=old["candidates"],
                               uncertainty="plant_destruction_evidence" if (row, col, attr) in destruction
                               else "attribute_region_obscured")
