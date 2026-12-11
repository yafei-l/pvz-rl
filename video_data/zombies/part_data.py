"""Native joint-label datasets with scene isolation and shared RGB/mask transforms."""
import json
import math
from pathlib import Path
import random

import cv2
import numpy as np
from pycocotools import mask as coco_mask
import torch

from .parts import NEGATIVE_PARTS, PART_ID
from .registry import CLASS_ID
from ..sources import digest, read_json


def read_labels(directory):
    return list(iter_labels(directory))


def iter_labels(directory):
    import gzip
    path = directory/'labels.jsonl'
    stream = path.open(encoding='utf8') if path.exists() else gzip.open(
        directory/'labels.jsonl.gz', 'rt', encoding='utf8')
    with stream as file:
        for line in file:
            yield json.loads(line)


def data_shards(directories, sequences=False):
    for path in map(Path, directories):
        if (path/'manifest.json').is_file():
            yield path
        else:
            for manifest in sorted(path.glob('*/manifest.json')):
                record = read_json(manifest)
                if (record.get('plan', {}).get('kind') == 'sequence') == sequences:
                    yield manifest.parent


class PartData:
    def __init__(self, directories, *, allow_pilot=False,sequences=False):
        self.samples = []
        self.identities = []
        self.label_versions = set()
        self.scenes = set()
        self.seeds = set()
        self.images = set()
        for directory in data_shards(directories,sequences=sequences):
            manifest = read_json(directory/'manifest.json')
            if manifest['label_status'] != 'reviewed' and not allow_pilot:
                raise ValueError(f'Label review is pending for {directory}')
            self.label_versions.add(manifest.get('label_version'))
            labels = read_labels(directory)
            sha256 = digest(directory/'labels.jsonl')
            if sha256 != manifest['labels_sha256'] or len(labels) != manifest['frames']:
                raise ValueError(f'Shard label hash or frame count changed: {directory}')
            self.identities.append(sha256)
            self.samples.extend((directory, row) for row in labels)
            self.scenes.update(row['scene_id'] for row in labels)
            self.seeds.update(row['seed'] for row in labels)
            self.images.update(row['sha256'] for row in labels)
        if not self.samples:
            raise ValueError('Dataset has no frames')

    def require_disjoint(self, other):
        for key in ('scenes', 'seeds', 'images'):
            if getattr(self, key) & getattr(other, key):
                raise ValueError(f'Native data partitions overlap on {key}')

    def __len__(self):
        return len(self.samples)

    def sample(self, index, size, rng=None, tile=False, video_zoom=False):
        directory, record = self.samples[index]
        image = cv2.imread(str(directory/record['image']), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(directory/record['image'])
        h, w = image.shape[:2]
        windows = tile_windows((0, 0, w, h)) if tile else [(0, 0, w, h)]
        window = rng.choice(windows) if rng else windows[0]
        augment = rng is not None and rng.random() < .5
        if augment and video_zoom:
            x, y, right, bottom = window
            zoom = rng.uniform(.65, 1.25)
            w, h = (right-x)/zoom, (bottom-y)/zoom
            cx, cy = (x+right)/2, (y+bottom)/2
            window = round(cx-w/2), round(cy-h/2), round(cx+w/2), round(cy+h/2)
        transform = Transform(window, size)
        image = transform.image(image, interpolation=cv2.INTER_LINEAR, fill=114)
        exclusion = None
        if augment:
            image = np.clip(image.astype(np.float32)*rng.uniform(.85, 1.15)
                            + 255*rng.uniform(-.15, .15), 0, 255).astype(np.uint8)
            sigma = rng.uniform(0, 1.2)
            if sigma > .05:
                image = cv2.GaussianBlur(image, (0, 0), sigma)
            if rng.random() < .5:
                ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 95)])
                if not ok:
                    raise RuntimeError('JPEG augmentation failed')
                image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if rng.random() < .25:
                height = rng.randint(1, max(1, int(transform.scaled_h*.12)))
                top = rng.randint(0, transform.scaled_h-height)
                exclusion = np.s_[top:top+height, :transform.scaled_w]
                image[exclusion] = rng.randrange(0, 256)
        tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32))
        return tensor, labels_for(record, transform, exclusion)


def tile_windows(rect, overlap=.25):
    x, y, end_x, end_y = rect

    def starts(begin, end):
        extent = end-begin
        size = max(1, round(extent/2))
        stride = max(1, round(size*(1-overlap)))
        final = end-size
        return [(start, start+size) for start in sorted(set(range(begin, final, stride)) | {final})]

    return [(left, top, right, bottom) for top, bottom in starts(y, end_y)
            for left, right in starts(x, end_x)]


class Transform:
    def __init__(self, window, size):
        self.x, self.y, self.right, self.bottom = window
        self.height, self.width = size
        h, w = self.bottom-self.y, self.right-self.x
        scale = min(self.height/h, self.width/w)
        self.scaled_w, self.scaled_h = max(1, int(w*scale)), max(1, int(h*scale))
        self.sx, self.sy = self.scaled_w/w, self.scaled_h/h

    def image(self, image, interpolation, fill=0):
        h, w = image.shape[:2]
        crop = image[max(0, self.y):min(h, self.bottom), max(0, self.x):min(w, self.right)]
        padding = max(0, -self.y), max(0, self.bottom-h), max(0, -self.x), max(0, self.right-w)
        if any(padding):
            value = (fill,)*image.shape[2] if image.ndim == 3 else fill
            crop = cv2.copyMakeBorder(crop, *padding, cv2.BORDER_CONSTANT, value=value)
        resized = cv2.resize(crop, (self.scaled_w, self.scaled_h), interpolation=interpolation)
        canvas = np.full((self.height, self.width, *image.shape[2:]), fill, dtype=image.dtype)
        canvas[:self.scaled_h, :self.scaled_w] = resized
        return canvas

    def point(self, p):
        return ((p[0]-self.x)*self.sx, (p[1]-self.y)*self.sy) if p else (math.nan, math.nan)

    def original(self, p):
        return (p[0]/self.sx+self.x, p[1]/self.sy+self.y)


def visible_target(row, transform, exclusion=None):
    if not row['visible_pixels']:
        return None
    mask = transform.image(coco_mask.decode(row['modal']), cv2.INTER_NEAREST)
    if exclusion is not None:
        mask[exclusion] = 0
    x, y, w, h = cv2.boundingRect(mask)
    if not w or not h:
        return None
    visibility = min(1., float(cv2.countNonZero(mask)/(row['full_pixels']*transform.sx*transform.sy)))
    return (x, y, x+w, y+h), visibility, mask


def entity_targets(record, transform, exclusion=None):
    for row in record['entities']:
        if not row['alive']:
            continue
        result = visible_target(row, transform, exclusion)
        if result is None:
            continue
        box, visibility, mask = result
        observable = row['visible_class'] is not None and visibility >= .25
        category = CLASS_ID[row['visible_class']] if observable else -1
        yield row, box, visibility, mask, category


def labels_for(record, transform, exclusion):
    size = transform.height, transform.width
    canvas = np.array([transform.width, transform.height], np.float32)
    entities, parts = [], []
    parents = {row['id']: row for row in record['entities'] if row['alive']}

    for row, box, visibility, mask, category in entity_targets(record, transform, exclusion):
        x, y, w, h = row['amodal_box']
        amodal = np.concatenate((transform.point((x, y)), transform.point((x+w, y+h)))) / np.tile(canvas, 2)
        entities.append((box, category, mask, amodal, np.array(transform.point(row['anchor']))/canvas,
                         (row['row'],), (visibility,), (float(category >= 0),)))
    for row in record['parts']:
        result = visible_target(row, transform, exclusion)
        if result is None:
            continue
        box, visibility, mask = result
        parent = parents.get(row['parent'])
        if parent and parent['amodal_box'] and row['category'] not in NEGATIVE_PARTS:
            x, y, w, h = parent['amodal_box']
            offset = (np.array(transform.point((x+w/2, y+h/2))) - (np.array(box[:2])+box[2:])/2)/canvas
            ownership = 1.
        else:
            offset = (math.nan, math.nan)
            ownership = 0. if row['category'] in NEGATIVE_PARTS else math.nan
        parts.append((box, PART_ID[row['category']], mask, offset, (ownership,), (visibility,)))

    def tensor(rows, fields):
        sizes = (('box', (4,), np.float32), ('category', (), np.int64), ('mask', size, np.uint8)) + fields
        return {key: torch.from_numpy(np.asarray([row[i] for row in rows], dtype=dtype).reshape(len(rows), *dims))
                for i, (key, dims, dtype) in enumerate(sizes)}

    def extra(fields):
        return tuple((key, (dims,), np.float32) for key, dims in fields)

    return dict(entity=tensor(entities, extra((('amodal', 4), ('anchor', 2), ('lane', 1),
                                             ('visibility', 1), ('observable', 1)))),
                part=tensor(parts, extra((('offset', 2), ('ownership', 1), ('visibility', 1)))))
