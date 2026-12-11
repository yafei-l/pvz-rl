"""Recover visible shovel and aiming cues from source frames using local game art."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ..calibration import Calibration
from ..dataset import Dataset
from ..reader import VideoReader
from ..recognition.geometry import logical_rect
from ..recognition.steam_art import archive_images
from ..schema import field
from ..sources import atomic_json, digest


class PointerMarkers:
    def __init__(self):
        self.templates = {}
        for mode, path in (("shovel", "images/shovel.png"), ("cob_aim", "images/cobcannon_target.png")):
            assets = archive_images({path})
            if path not in assets:
                continue
            sprite = assets[path]
            box = sprite.getbbox()
            image = np.asarray(sprite.crop(box))
            small = cv2.resize(image, ((image.shape[1]+1)//2, (image.shape[0]+1)//2),
                               interpolation=cv2.INTER_AREA)
            self.templates[mode] = small[..., 2::-1].copy(), np.uint8(small[..., 3] > 228)*255

    def find(self, image, name, region):
        if name not in self.templates:
            return None
        x, y, r, b = region
        view = image[y:b, x:r]
        small = cv2.resize(view, ((r-x)//2, (b-y)//2), interpolation=cv2.INTER_AREA)
        template, mask = self.templates[name]
        scores = cv2.matchTemplate(small, template, cv2.TM_SQDIFF_NORMED, mask=mask)
        error, _, pos, _ = cv2.minMaxLoc(scores)
        if not 0 <= error <= .09:
            return None
        left, top = x+2*pos[0], y+2*pos[1]
        return (left, top, left+2*template.shape[1], top+2*template.shape[0]), 1-error

    def read(self, image):
        marks = {}
        # The normal toolbar shovel screens most gameplay frames cheaply.
        if self.find(image, "shovel", (375, 0, 735, 78)) is None:
            hit = self.find(image, "shovel", (0, 65, 780, 583))
            if hit:
                box, score = hit
                marks["shovel"] = box, score, (box[0]+3, box[1]+57)
        # Aiming uses a red shape. Keep the precise template match separate.
        red = image[92:576:3, 40:780:3]
        if np.count_nonzero((red[..., 2] > 155) & (red[..., 1] < 80)) >= 10:
            hit = self.find(image, "cob_aim", (2, 77, 798, 594))
            if hit:
                box, score = hit
                marks["cob_aim"] = box, score, ((box[0]+box[2])/2, (box[1]+box[3])/2)
        return marks


def location(point, calibration):
    x, y = point
    return next(((r, c) for r in range(1, 7) for c in range(1, 10)
                 if (rect := logical_rect(calibration, r, c))[0] <= x < rect[2]
                 and rect[1] <= y < rect[3]), (None, None))


def local_change(before, after, calibration, point):
    row, col = location(point, calibration)
    if row is None:
        return None

    def difference(c):
        l, t, r, b = map(round, logical_rect(calibration, row, c))
        area = (slice(max(70, t-18), b-8), slice(l+7, r-7))
        change = cv2.absdiff(before[area], after[area]).max(axis=2)
        return float((change > 55).mean())

    target = difference(col)
    neighbors = [difference(c) for c in (col-1, col+1) if 1 <= c <= 9]
    return target if target >= .48 and target-max(neighbors, default=0.) >= .18 else None


def collect(root, *, seek_exact=False):
    data = Dataset(root)
    source = next(data.rows("sources"))
    if not source.get("input") or digest(source["input"]) != source["sha256"]:
        raise ValueError("Interaction cues require the original local video")
    lookup = {f["frame_id"]: f for f in data.rows("frames") if f.get("scene_value") == "battle"}
    last_eligible_frame = max(lookup, default=-1)
    by_stamp = {(f["pts"], f["video_time_us"]): f for f in lookup.values()}
    seek_exact = seek_exact and bool(lookup) and len(by_stamp) == len(lookup)
    if seek_exact:
        first_us, last_us = min(f["video_time_us"] for f in lookup.values()), max(
            f["video_time_us"] for f in lookup.values())
    calibrations = {}
    for segment in data.rows("segments"):
        if segment.get("calibration_json"):
            doc = json.loads(segment["calibration_json"])
            calibrations[segment["segment_id"]] = Calibration(tuple(doc["rect"]), tuple(doc["x"]), tuple(doc["y"]))
    markers = PointerMarkers()
    events, crops, counts = [], [], Counter()
    prior, last_ref = {}, None
    last_image = shovel_baseline = shovel_check = None
    started = perf_counter()

    def add(ref, kind, box, score, point, lo, hi, other_frames=()):
        frame = {k: ref[k] for k in ("source_id", "episode_id", "frame_id")}
        eid = f"{ref['source_id']}:{ref['frame_id']}:{kind}"
        cal = calibrations[ref["segment_id"]]
        row, col = location(point, cal)
        crops.append(dict(evidence_id=eid, **frame, video_time_us=ref["video_time_us"], pts=ref["pts"],
                          standard_box=box, raw_box=cal.raw_rect(box), standard_point=point,
                          comparison_frame_ids=list(other_frames)))
        events.append(dict(**frame, event_id=eid, video_time_us=lo, end_us=hi, entity_id="pointer",
            entity_layer="cursor", visual_x=point[0], visual_y=point[1], row=field(row, "estimated") if row else field(),
            col=field(col, "estimated") if col else field(),
            event_type=field(kind, "inferred", method="native_pointer_sprite", score=score, evidence_id=eid),
            visual_time_evidence=[eid]))
        counts[kind] += 1

    with VideoReader(source["input"]) as reader:
        if seek_exact:
            reader.seek(first_us)
        for frame in reader.frames():
            if ((frame.video_time_us is not None and frame.video_time_us > last_us) if seek_exact
                    else frame.frame_id > last_eligible_frame):
                break
            counts["decoded"] += 1
            ref = by_stamp.get((frame.pts,frame.video_time_us)) if seek_exact else lookup.get(frame.frame_id)
            if (ref is None or frame.corrupt or frame.pts != ref["pts"] or
                    ref["segment_id"] not in calibrations):
                prior, last_ref = {}, None
                last_image = shovel_baseline = shovel_check = None
                continue
            if last_ref is not None and ref["segment_id"] != last_ref["segment_id"]:
                prior, last_ref = {}, None
                last_image = shovel_baseline = shovel_check = None
            calibration = calibrations[ref["segment_id"]]
            normalized = calibration.normalize(frame.image())
            now = ref["video_time_us"]
            cues = markers.read(normalized)
            counts["battle_scanned"] += 1
            if shovel_check:
                basis, released, hit, start, end, score = shovel_check
                if now-end >= 70_000:
                    corroborated = local_change(basis[1], normalized, calibration, hit[2])
                    if now-end <= 160_000 and corroborated and "shovel" not in cues:
                        add(released, "shovel_local_change_candidate", hit[0], min(score, corroborated),
                            hit[2], start, end, (basis[0]["frame_id"], ref["frame_id"]))
                    shovel_check = None
            for kind, hit in cues.items():
                if kind not in prior:
                    add(ref, kind+"_pointer_visible", *hit, now, now)
                    if kind == "shovel" and last_ref and last_image is not None:
                        shovel_baseline = last_ref, last_image
            for kind, hit in prior.items():
                if kind not in cues and last_ref and 0 < now-last_ref["video_time_us"] <= 120_000:
                    add(last_ref, kind+"_pointer_released_candidate", *hit, last_ref["video_time_us"], now)
                    if kind == "shovel" and shovel_baseline and now-shovel_baseline[0]["video_time_us"] <= 900_000:
                        score = local_change(shovel_baseline[1], normalized, calibration, hit[2])
                        if score:
                            shovel_check = shovel_baseline, last_ref, hit, last_ref["video_time_us"], now, score
                        shovel_baseline = None
            prior, last_ref, last_image = cues, ref, normalized
    return dict(source_id=source["source_id"], source_sha256=source["sha256"], evidence=[],
                visual_events=events, visual_crops=crops, counts=dict(counts), seconds=perf_counter()-started)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    cv2.setNumThreads(1)
    result = collect(a.dataset)
    atomic_json(a.output, result)
    print(result["counts"])


if __name__ == "__main__":
    main()
