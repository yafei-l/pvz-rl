"""Recognize visible descending cob projectiles from their rendered sprite."""
import cv2
import numpy as np

from .steam_art import archive_images


class CobProjectiles:
    def __init__(self):
        key = "reanim/cobcannon_cob.png"
        sprite = archive_images({key}).get(key)
        self.templates = []
        if sprite is not None:
            artwork = np.asarray(sprite)
            for turn in (-1, 1):
                rotated = np.rot90(artwork, turn)
                mask = cv2.resize(np.uint8(rotated[..., 3] > 215), (28, 56))
                rgb = cv2.resize(rotated[..., 2::-1], (28, 56))
                self.templates.append((mask.astype(bool), rgb.astype(np.float32)))
        self.reset()

    def reset(self):
        self.active = []
        self.next_id = 0

    def components(self, image):
        if not self.templates:
            return []
        reduced = cv2.resize(image, (400, 300), interpolation=cv2.INTER_AREA)
        b, g, r = cv2.split(reduced)
        yellow = np.uint8((r > 175) & (g > 112) & (b < 101) & (r.astype(np.int16)-b > 110))
        count, _, stats, _ = cv2.connectedComponentsWithStats(yellow)
        matches = []
        for x, y, w, h, area in stats[1:count]:
            if not (13 <= w <= 49 and 23 <= h <= 105 and .28 <= w/h <= .73 and area >= w*h*.52):
                continue
            patch = cv2.resize(reduced[y:y+h, x:x+w], (28, 56)).astype(np.float32)
            error = min(float(np.abs(patch[mask]-sprite[mask]).mean()/255) for mask, sprite in self.templates)
            if error <= .115:
                matches.append(dict(box=[int(t)*2 for t in (x,y,x+w,y+h)], x=float(x+w/2)*2,
                                    y=float(y+h/2)*2, score=1-error))
        return matches

    def read(self, image, stamp):
        if image is None or stamp is None:
            self.reset()
            return []
        hits = self.components(image)
        output = []
        used = set()
        next_tracks = []
        for item in self.active:
            candidates = [(abs(hit["x"]-item["x"])+abs(hit["y"]-item["y"])/5, j, hit)
                          for j, hit in enumerate(hits) if j not in used and abs(hit["x"]-item["x"]) <= 26
                          and 2 <= hit["y"]-item["y"] <= 125 and 0 < stamp-item["stamp"] <= 140_000]
            if candidates:
                _, j, hit = min(candidates)
                used.add(j)
                found = dict(hit, stamp=stamp, start=item["start"], last=item["stamp"],
                             id=item["id"], sightings=item["sightings"]+1)
                if found["sightings"] == 2:
                    output.append(("cob_projectile_visible", found, item["start"], stamp))
                next_tracks.append(found)
            elif item["sightings"] >= 2 and 0 < stamp-item["stamp"] <= 100_000:
                x, y = int(item["x"]), int(item["y"])
                area = image[max(0,y-13):min(600,y+120), max(0,x-70):min(800,x+70)]
                bright = np.mean((area[..., 1] > 225) & (area[..., 2] > 235)) if area.size else 0.
                if bright > .12 and y >= 130:
                    output.append(("cob_impact_candidate", item, item["stamp"], stamp))
            elif stamp == item["stamp"]:
                next_tracks.append(item)
        for j, hit in enumerate(hits):
            if j not in used:
                self.next_id += 1
                next_tracks.append(dict(hit, stamp=stamp, start=stamp, id=self.next_id, sightings=1))
        self.active = next_tracks
        return output
