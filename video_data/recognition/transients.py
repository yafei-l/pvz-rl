"""Short-lived sprite evidence anchored to the supporting plant."""
import cv2
import numpy as np

from .geometry import logical_rect
from .steam_art import archive_images
from ..calibration import crop
from ..schema import field


class Attachments:
    def __init__(self):
        names = {f"reanim/coffeebean_head{i}.png": i for i in (1, 2, 7, 8)}
        self.templates = []
        try:
            images = archive_images(names)
        except (OSError, ValueError):
            images = {}
        for name, image in images.items():
            rgba = np.asarray(image)
            _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(rgba[..., 3] > 218))
            component = 1 + stats[1:, -1].argmax()
            x, y, w, h, _ = stats[component]
            solid = np.uint8(labels[y:y+h, x:x+w] == component)
            color = np.ascontiguousarray(rgba[y:y+h, x:x+w, 2::-1])
            for scale in (.7, .85):
                pixels = cv2.resize(color, None, fx=scale, fy=scale)
                mask = cv2.resize(solid, pixels.shape[1::-1], interpolation=cv2.INTER_NEAREST)
                self.templates.append((names[name], pixels, mask))
        self.reset()

    def reset(self):
        self.tracks = {}

    def coffee(self, image, cal, loc):
        x, y, right, bottom = logical_rect(cal, *loc)
        roi = crop(image, (x - 5, y - 40, right + 5, bottom - 13))
        best = (.17, None)
        for idx, pixels, mask in self.templates:
            if any(t > s for t, s in zip(pixels.shape, roi.shape)):
                continue
            match = cv2.matchTemplate(roi, pixels, cv2.TM_SQDIFF_NORMED, mask=mask)
            score, _, pos, _ = cv2.minMaxLoc(np.nan_to_num(match, nan=1, posinf=1, neginf=1))
            # Match the attachment over its host even if the early sprite leans.
            if 23 <= pos[0] <= 50 and 25 <= pos[1] <= 72 and score < best[0]:
                best = (score, idx)
        score, idx = best
        if idx is not None:
            return "attached" if idx <= 2 else "waking", 1 - score
        return None

    def read(self, image, cal, now, subjects):
        results = {}
        if image is None or now is None:
            return results
        for loc, subject in subjects.items():
            if subject not in (8, 9, 10, 12, 13, 14, 15, 24, 31, 42):
                continue
            match = self.coffee(image, cal, loc)
            key = (*loc, "coffee_bean")
            previous = self.tracks.get(key)
            if not match:
                if previous and now - previous["last_seen_us"] > 250_000:
                    self.tracks.pop(key, None)
                continue
            state, score = match
            first = previous["first_seen_us"] if previous and now - previous["last_seen_us"] <= 250_000 else now
            item = dict(kind="coffee_bean", state=state, first_seen_us=first, last_seen_us=now,
                        score=score, target=subject)
            self.tracks[key] = item
            results[loc] = field([item], "observed", score=score, method="coffee_attachment_template")
        for key, item in tuple(self.tracks.items()):
            if now - item["last_seen_us"] > 250_000:
                self.tracks.pop(key)
        return results
