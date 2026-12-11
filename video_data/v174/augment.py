"""Conservative pixel and prediction augmentations that preserve coordinates and action truth."""
import cv2
import numpy as np

from .timeline import FEATURES, GROUPS


def degrade(image, rng):
    if rng.random() < .30:
        return image
    h, w = image.shape[:2]
    size = rng.uniform(.60, 1.)
    intermediate = (round(w*size), round(h*size))
    shrunk = cv2.resize(image, intermediate, interpolation=cv2.INTER_AREA)
    contrast, brightness = rng.uniform(.85, 1.15), rng.uniform(.85, 1.15)
    contrast_adjusted = (shrunk.astype(np.float32)-127.5)*contrast+127.5
    changed = np.uint8(np.clip(contrast_adjusted*brightness, 0, 255))
    if rng.random() < .25:
        changed = cv2.GaussianBlur(changed, (3, 3), rng.uniform(.3, .9))
    success, compressed = cv2.imencode(".jpg", changed, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 95)])
    if not success:
        raise RuntimeError("JPEG augmentation failed")
    return cv2.resize(cv2.imdecode(compressed, cv2.IMREAD_COLOR), (w, h), interpolation=cv2.INTER_LINEAR)


def drop_observations(sequence, rng):
    if not len(sequence) or rng.random() >= .20:
        return sequence
    group = rng.choice(tuple(GROUPS))
    start = rng.randrange(len(sequence))
    count = rng.randint(1, 4)
    indices = [FEATURES.index(f"{group}.age_s"), FEATURES.index(f"{group}.fresh")]
    for key in GROUPS[group]:
        indices.extend(FEATURES.index(f"{key}.{field}")
                       for field in ("value", "valid", "confidence", "change", "change_valid", "age_s", "fresh"))
    sequence[start:start+count, indices] = 0.
    # An observed change immediately after a masked block can reference a hidden observation.
    if start+count < len(sequence):
        change_indices = [i for i in indices if FEATURES[i].endswith((".change", ".change_valid"))]
        sequence[start+count, change_indices] = 0.
    return sequence
