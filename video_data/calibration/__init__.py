"""800×600 Pool calibration using multiple fixed rendered anchors."""
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from ..sources import read_json

WIDTH, HEIGHT = 800, 600
# Board::GridToPixelX/Y, GameConstants.h, PvZ-Portable-0.3.0.
X = tuple(80 + c * 80 for c in range(9))
Y = tuple(120 + r * 85 for r in range(6))
# Stable patterns exclude sun digits, card slots and dynamic actors.
ANCHORS = ((27, 12, 70, 51), (684, 1, 792, 29), (34, 266, 150, 285),
           (350, 265, 450, 286), (749, 311, 774, 390))
SUN = (15, 61, 68, 85)
FLAGS = (568, 554, 800, 576)
CARD_BOX = (74, 9, 123, 78)
CARD_STEP = 50


def crop(image, rect):
    x1, y1, x2, y2 = map(int, rect)
    return image[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]


@dataclass(frozen=True)
class Calibration:
    rect: tuple
    x: tuple = X
    y: tuple = Y
    method: str = "manual"
    score: float | None = None

    def __post_init__(self):
        x1, y1, x2, y2 = self.rect
        if x2 <= x1 or y2 <= y1 or not all(np.isfinite(self.rect)):
            raise ValueError("Calibration rectangle must have positive size")
        for points, size, limit in ((self.x, 9, WIDTH), (self.y, 6, HEIGHT)):
            if len(points) != size or list(points) != sorted(set(points)) or not all(0 <= p < limit for p in points):
                raise ValueError("Invalid Pool cell anchors")

    @cached_property
    def affine(self):
        x1, y1, x2, y2 = self.rect
        sx, sy = WIDTH / (x2 - x1), HEIGHT / (y2 - y1)
        return [[sx, 0, -x1 * sx], [0, sy, -y1 * sy]]

    def normalize(self, image):
        return cv2.warpAffine(image, np.array(self.affine), (WIDTH, HEIGHT))

    def raw_rect(self, box):
        x1, y1, x2, y2 = box
        (sx, _, tx), (_, sy, ty) = self.affine
        return [(x1-tx)/sx, (y1-ty)/sy, (x2-tx)/sx, (y2-ty)/sy]

    def cell_rect(self, row, col):
        x, y = self.x[col - 1], self.y[row - 1]
        return (x - 51, y - 66, x + 51, y + 36)

    def data(self):
        return dict(asdict(self), affine=self.affine)


def load_calibrations(path):
    data = read_json(path) if path else []
    return [(item.get("start_us", 0), item.get("end_us"),
             Calibration(tuple(item["rect"]), tuple(item.get("x", X)), tuple(item.get("y", Y))))
            for item in ([data] if isinstance(data, dict) else data)]


class Locator:
    def __init__(self, assets):
        self.references = []
        if assets:
            for path in sorted(Path(assets).glob("anchor*.png")):
                reference = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if reference is not None and reference.shape == (HEIGHT, WIDTH):
                    self.references.append([crop(reference, box) for box in ANCHORS])

    @staticmethod
    def similarity(patch, template):
        if patch.size == 0 or patch.shape != template.shape or patch.std() < 3 or template.std() < 3:
            return -1.0
        return float(cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)[0, 0])

    def score(self, image, cal):
        gray = cv2.cvtColor(cal.normalize(image), cv2.COLOR_BGR2GRAY)
        scores = []
        for reference in self.references:
            values = [self.similarity(crop(gray, box), p) for box, p in zip(ANCHORS, reference)]
            # At least one HUD anchor and one independent lawn anchor.
            hud = max(values[0], values[1])
            lawn = max(values[2], values[3], values[4])
            scores.append(min(hud, lawn, sorted(values, reverse=True)[2]))
        return max(scores, default=-1)

    def locate(self, image):
        if not self.references:
            return None
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Edge-connected black bars, then native canvas and bounded template hypotheses.
        active = cv2.findNonZero(np.uint8(gray > 15))
        rects = [(0, 0, w, h)]
        if active is not None:
            x, y, rw, rh = cv2.boundingRect(active)
            if rw > 100 and rh > 100:
                rects.append((x, y, x+rw, y+rh))
        span = min(w / WIDTH, h / HEIGHT)
        for scale in np.linspace(span * .5, span * 1.2, 20):
            x1, y1, _, _ = ANCHORS[1]
            for reference in self.references:
                template = cv2.resize(reference[1], None, fx=scale, fy=scale)
                th, tw = template.shape
                if min(th, tw) < 5 or th > h or tw > w:
                    continue
                response = cv2.matchTemplate(gray[:min(h, int(h * .25 + th))], template, cv2.TM_CCOEFF_NORMED)
                _, value, _, pos = cv2.minMaxLoc(response)
                if value >= .68:
                    left, top = pos[0]-x1*scale, pos[1]-y1*scale
                    rects.append((left, top, left+WIDTH*scale, top+HEIGHT*scale))
        best = max(((self.score(image, Calibration(rect)), rect) for rect in dict.fromkeys(rects)),
                   key=lambda item: item[0])
        return Calibration(best[1], method="multi_anchor", score=best[0]) if best[0] >= .68 else None
