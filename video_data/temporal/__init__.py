"""Cheap scan and bounded pre/post change windows."""
from collections import deque
from dataclasses import dataclass, field
import hashlib

import cv2
import numpy as np

from ..calibration import crop


@dataclass
class Scan:
    duplicate: bool
    cut: bool
    hud: bool
    sun: bool
    cards: bool
    cells: set
    occlusion: bool
    peripheral_motion: set = field(default_factory=set)

    @property
    def triggered(self):
        return self.hud or self.sun or self.cards or bool(self.cells)


class Scanner:
    def __init__(self):
        self.previous = None
        self.signature = None
        self.flash_guard = 0

    def scan(self, raw, image, calibration):
        # Exact decoded image equality. Sampled visual differences have separate flags.
        signature = hashlib.blake2b(memoryview(raw), digest_size=16).digest()
        duplicate = signature == self.signature
        self.signature = signature
        gray = cv2.cvtColor(cv2.resize(image if image is not None else raw, (160, 120),
                                       interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        previous = self.previous
        self.previous = gray
        if previous is None or duplicate:
            return Scan(duplicate, False, False, False, False, set(), False)
        delta = cv2.absdiff(previous, gray)
        board_jump = np.mean(delta[17:112, :] > 30)
        hud_jump = np.mean(delta[:16, :] > 30)
        deck_jump = np.mean(delta[2:15, 15:115] > 30)
        perimeter_jump = np.mean(delta[110:, :] > 30)
        # A white flash and its fade are transient, even when the game also
        # tints the interface. Explicit cut timestamps bypass the guard.
        flash = bool(np.mean(gray[17:112] > 225) > .48)
        self.flash_guard = 5 if flash else max(0, self.flash_guard-1)
        cut = not self.flash_guard and bool(hud_jump > .185 and board_jump > .13 and
                                           deck_jump > .26 and perimeter_jump > .10)
        if calibration is None or cut:
            return Scan(duplicate, bool(cut), False, False, False, set(), False)
        cells = set()
        peripheral_motion = set()
        for row, y in enumerate(calibration.y, 1):
            for col, x in enumerate(calibration.x, 1):
                patch = crop(delta, ((x-30)//5, (y-39)//5, (x+30)//5, (y+23)//5))
                if patch.size and np.mean(patch > 34) > .2:
                    cells.add((row, col))
                top = crop(delta, ((x-40)//5, (y-74)//5, (x+40)//5, (y-28)//5))
                anchor = crop(delta, ((x-22)//5, (y-16)//5, (x+22)//5, (y+24)//5))
                if top.size and anchor.size and np.mean(top > 30) >= .32 and np.mean(anchor > 30) <= .05:
                    peripheral_motion.add((row, col))
        sun = np.mean(delta[12:16, 4:15]) > 10
        cards = np.mean(delta[2:15, 18:120] > 25) > .035
        return Scan(duplicate, False, bool(np.mean(delta[:16, :] > 30) > .12), bool(sun),
                    bool(cards), cells, bool(len(cells) >= 20 or self.flash_guard), peripheral_motion)


@dataclass
class Pending:
    frame: object
    image: np.ndarray | None
    scan: Scan
    calibration: object
    episode: str
    boundary: str | None
    full: bool
    fine_cells: set
    fine_hud: bool
    fine_window: bool = False


class Windows:
    def __init__(self, max_frames=90, retrospective=False):
        self.pending = deque()
        self.max_frames = max_frames
        self.retrospective = retrospective
        self.future = {}
        self.hud_until = None

    def drain(self):
        while self.pending:
            yield self.pending.popleft()

    def add(self, entry):
        t = entry.frame.video_time_us
        if entry.boundary:
            yield from self.drain()
            self.future.clear()
            self.hud_until = None
        if t is not None:
            self.future = {cell: end for cell, end in self.future.items() if end >= t}
            self.future.update({cell: t + 2_000_000 for cell in entry.scan.cells})
            if entry.scan.hud or entry.scan.sun or entry.scan.cards:
                self.hud_until = t + 2_000_000
            entry.fine_hud = self.hud_until is not None and t <= self.hud_until
            entry.fine_cells = set(self.future)
            entry.fine_window = bool(entry.fine_cells or entry.fine_hud)
            for old in reversed(self.pending) if self.retrospective else ():
                if old.frame.video_time_us is None or t - old.frame.video_time_us > 1_000_000:
                    break
                old.fine_cells.update(entry.scan.cells)
                old.fine_hud |= entry.scan.hud or entry.scan.sun or entry.scan.cards
                old.fine_window |= entry.scan.triggered
        if not self.retrospective:
            yield entry
            return
        self.pending.append(entry)
        while self.pending:
            oldest = self.pending[0].frame.video_time_us
            mature = None not in (t, oldest) and t - oldest > 1_000_000
            if not mature and len(self.pending) <= self.max_frames:
                break
            yield self.pending.popleft()
