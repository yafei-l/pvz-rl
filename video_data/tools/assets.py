"""Build local rendered templates from an explicitly labelled fixture directory."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from ..calibration import crop
from ..recognition.geometry import card_rect
from ..recognition.hud import SUN, card_icon, cost_patch, glyphs, gray
from ..sources import atomic_json, digest


def image_file(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    text = a.dataset / "truth.jsonl"
    rows = [json.loads(line) for line in text.read_text(encoding="utf-8").splitlines()]
    empty = next(row for row in rows if not row["board"]["plant_details"])
    a.output.mkdir(parents=True, exist_ok=False)
    source = a.dataset / empty["image"]
    shutil.copyfile(source, a.output / "anchor-clear.png")
    digits = defaultdict(list)
    costs = defaultdict(list)
    edges = []
    icons = defaultdict(list)
    for row in rows:
        image = image_file(a.dataset / row["image"])
        label = str(row["board"]["sun"])
        patch = crop(image, SUN)
        for scale in (1., .75, .6, .5):
            reduced = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            start = glyphs(cv2.resize(reduced, (patch.shape[1], patch.shape[0]), interpolation=cv2.INTER_LINEAR))
            if len(label) == len(start):
                for number, glyph in zip(label, start):
                    if not any(np.mean(np.abs(glyph-other)) < .012 for other in digits[number]):
                        digits[number].append(glyph)
        for card in row["board"]["cards"]:
            kind = card["type"]
            if kind != 48 and len(icons[kind]) < 8:
                icon = card_icon(image,card["slot"]+1,10)
                scale = np.linalg.norm(icon)
                if scale > 1:
                    icon /= scale
                    if not any(np.dot(icon,other) > .99 for other in icons[kind]):
                        icons[kind].append(icon)
            patch = cost_patch(image, card["slot"]+1, 10)
            if patch.size and np.median(patch) > 140:
                glyph_list = glyphs(patch, 5)
                label = str(card["cost"])
                if len(glyph_list) == len(label):
                    for number, glyph in zip(label, glyph_list):
                        if not any(np.mean(np.abs(glyph-other)) < .02 for other in costs[number]):
                            costs[number].append(glyph)
            if len(edges) < 45:
                x1, y1, x2, _ = card_rect(card["slot"]+1, 10)
                edge = gray(crop(image, (x1, y1, x2, y1+8)))
                if not edges or all(np.mean(cv2.absdiff(edge, other)) >= 7 for other in edges):
                    edges.append(edge)
    np.savez_compressed(a.output / "digits.npz", **{key: np.stack(value) for key, value in digits.items()})
    np.savez_compressed(a.output / "cost-digits.npz", **{key: np.stack(value) for key, value in costs.items()})
    np.savez_compressed(a.output / "card-edges.npz", edges=np.stack(edges))
    if any(icons.values()):
        np.savez_compressed(a.output / "card-icons.npz", labels=[k for k,x in icons.items() for _ in x],
                            templates=np.stack([item for shapes in icons.values() for item in shapes]))
    atomic_json(a.output / "manifest.json", dict(source=str(a.dataset), truth_sha256=digest(text),
                anchor_sha256=digest(source), glyph_counts={k: len(v) for k, v in digits.items()},
                card_glyph_counts={k: len(v) for k, v in costs.items()},
                card_icon_counts={k:len(v) for k,v in icons.items()}))


if __name__ == "__main__":
    main()
