"""Export source-bound human boxes as partial COCO evidence."""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2

from . import Review
from ..reader import VideoReader
from ..sources import atomic_json, digest
from ..zombies.registry import CLASSES, CLASS_ID


def export(review, output):
    source = review.source["input"]
    if not source or digest(source) != review.source["sha256"]:
        raise ValueError("COCO evidence requires the exact original video")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    frames = {row["frame_id"]: row for row in review.frames}
    edits = {(row["frame_id"], row["track_id"]): row for row in review.zombie_revisions
             if row["kind"] in ("add", "update", "delete")}
    groups = defaultdict(list)
    for (fid, _), row in edits.items():
        if row.get("training_visible") and row["raw_box"] and row["class_slug"] in CLASS_ID:
            groups[fid].append(row)
    images, labels = [], []
    with VideoReader(source) as reader:
        for fid, rows in sorted(groups.items()):
            if fid not in frames:
                continue
            wanted = frames[fid]
            decoded = reader.at(wanted["video_time_us"])
            if decoded.pts != wanted["pts"]:
                raise ValueError("COCO source PTS does not match the human label")
            image = decoded.image()
            name = f"{fid:012d}.jpg"
            if not cv2.imwrite(str(output/name), image, [cv2.IMWRITE_JPEG_QUALITY, 96]):
                raise OSError("Cannot save workbench evidence sample")
            images.append(dict(id=fid, file_name=name, width=image.shape[1], height=image.shape[0],
                               pts=decoded.pts, video_time_us=decoded.video_time_us, partial=True))
            seen = set()
            for row in rows:
                x, y, r, b = row["raw_box"]
                category = CLASS_ID[row["class_slug"]]+1
                signature = (x, y, r, b, category)
                if signature in seen:
                    continue
                seen.add(signature)
                labels.append(dict(id=len(labels)+1, image_id=fid, category_id=category,
                    bbox=[x, y, r-x, b-y], area=(r-x)*(b-y), iscrowd=0, revision_id=row["revision_id"]))
    report = dict(source_id=review.source["source_id"], source_sha256=review.source["sha256"],
        partial_regions=True, images=images, annotations=labels,
        categories=[dict(id=i+1, name=entry.slug) for i, entry in enumerate(CLASSES)])
    atomic_json(output/"partial-coco.json", report)
    return {"images": len(images), "boxes": len(labels)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(export(Review(args.dataset), args.output))


if __name__ == "__main__":
    main()
