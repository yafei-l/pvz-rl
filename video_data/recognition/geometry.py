"""Rendered cell, dual-cell and seed packet crops."""
import cv2
import numpy as np

from ..calibration import crop

SIZE = 128
CARD_LAYOUTS = {n: (95, 59) if n <= 7 else (91, 54) if n == 8 else
                (90, 52) if n == 9 else (89, 51) for n in range(1, 11)}


def card_rect(slot, count):
    x, step = CARD_LAYOUTS[count]
    x += (slot-1)*step
    return (x, 8, x+49, 78)


def tile(image, rect):
    x1, y1, x2, y2 = map(int, rect)
    patch = np.zeros((y2-y1, x2-x1, 3), dtype=np.uint8)
    valid = crop(image, rect)
    if valid.size:
        y, x = max(0, -y1), max(0, -x1)
        h, w = valid.shape[:2]
        patch[y:y+h, x:x+w] = valid
    return cv2.resize(patch, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def plant_tile(image, cal, row, col, wide=False):
    x1, y1, x2, y2 = cal.cell_rect(row, col)
    if wide:
        x1, x2 = x1 - 40, x2 + 40
    return tile(image, (x1, y1, x2, y2))


def _boundaries(anchors, stride):
    midpoints = [(a+b)/2 for a, b in zip(anchors, anchors[1:])]
    return (anchors[0]-stride/2, *midpoints, anchors[-1]+stride/2)


def logical_rect(cal, row, col):
    xs = _boundaries(cal.x, cal.x[1]-cal.x[0])
    ys = _boundaries(cal.y, cal.y[1]-cal.y[0])
    return xs[col-1], ys[row-1], xs[col], ys[row]


def plant_anchor(cal, row, col):
    _, top, _, bottom = logical_rect(cal, row, col)
    return cal.x[col-1], cal.y[row-1] + .32*(bottom-top)


def scale_rects(cal, row, col):
    left, top, right, bottom = logical_rect(cal, row, col)
    x, y = plant_anchor(cal, row, col)
    w, h = right-left, bottom-top
    return (
        (round(x-.6*w), round(y-1.18*h), round(x+.6*w), round(y+.22*h)),
        (round(x-.9*w), round(y-1.76*h), round(x+.9*w), round(y+.24*h)),
    )


def dual_tiles(image, cal, row, col):
    x, y = plant_anchor(cal, row, col)
    vectors, tiles = [], []
    for rect in scale_rects(cal, row, col):
        x1, y1, x2, y2 = rect
        mask = np.zeros((y2-y1, x2-x1), dtype=np.uint8)
        h, w = image.shape[:2]
        valid = (max(x1, 0), max(y1, 0), min(x2, w), min(y2, h))
        a, b, c, d = valid
        if c > a and d > b:
            mask[b-y1:d-y1, a-x1:c-x1] = 1
        vectors.extend(((x-x1)/(x2-x1), (y-y1)/(y2-y1), mask.mean()))
        tiles.append(tile(image, rect))
    vectors.extend((float(row in (3, 4)), (row-1)/5, (col-1)/8))
    return tiles, vectors


def affected_cells(cal, changed_boxes):
    return {(row, col) for row in range(1, 7) for col in range(1, 10)
            if any(x1 < b[2] and x2 > b[0] and y1 < b[3] and y2 > b[1]
                   for x1, y1, x2, y2 in scale_rects(cal, row, col) for b in changed_boxes)}

def cob_pair_rect(cal, row, left):
    a, b = (scale_rects(cal, row, col)[0] for col in (left, left+1))
    return a[0], min(a[1], b[1]), b[2], max(a[3], b[3])
