"""Explicit V17.1 candidate inference in original video pixel coordinates."""
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from pycocotools import mask as coco_mask
from scipy.optimize import linear_sum_assignment
from scipy.special import expit

from ..sources import digest, read_json
from .detect import iou
from .part_data import Transform, tile_windows
from .part_model import ENTITY_FIELDS, PART_FIELDS
from .parts import NEGATIVE_PARTS, PARTS, PART_CAPACITY
from .registry import CLASSES


@dataclass
class Hit:
    id: str
    box: tuple
    score: float
    category: str | None
    probabilities: np.ndarray
    source: str
    amodal: tuple | None = None
    anchor: tuple | None = None
    lane: int | None = None
    parent_point: tuple | None = None
    ownership: float | None = None
    visibility: float | None = None
    bitmap: np.ndarray | None = None
    origin: tuple = (0, 0)
    parent: str | None = None
    group: str | None = None
    sources: tuple = ()
    evidence: tuple = ()
    merged_candidates: tuple = ()
    observable: float | None = None


def center(box):
    return ((box[0]+box[2])/2, (box[1]+box[3])/2)


def rect_mask_iou(a, b):
    if a.bitmap is None or b.bitmap is None:
        return None
    ax, ay = a.origin
    bx, by = b.origin
    x, y = max(ax, bx), max(ay, by)
    right = min(ax+a.bitmap.shape[1], bx+b.bitmap.shape[1])
    bottom = min(ay+a.bitmap.shape[0], by+b.bitmap.shape[0])
    shared = 0
    if x < right and y < bottom:
        shared = int(np.count_nonzero(a.bitmap[y-ay:bottom-ay, x-ax:right-ax]
                                      & b.bitmap[y-by:bottom-by, x-bx:right-bx]))
    return shared/max(1, int(a.bitmap.sum()+b.bitmap.sum())-shared)


def clip_box(box, width, height):
    return (max(0., min(width, box[0])), max(0., min(height, box[1])),
            max(0., min(width, box[2])), max(0., min(height, box[3])))


def mask_at(hit_box, coefficients, prototype, transform, shape):
    # Crop before projecting the prototype mixture to avoid making one full image
    # raster per candidate. Interpolate the logits before applying the threshold.
    x, y, right, bottom = clip_box(hit_box, shape[1], shape[0])
    x, y = int(np.floor(x)), int(np.floor(y))
    right, bottom = int(np.ceil(right)), int(np.ceil(bottom))
    if x >= right or y >= bottom:
        return None, (0, 0)
    scale_x, scale_y = prototype.shape[2]/transform.width, prototype.shape[1]/transform.height
    px = ((np.arange(x, right, dtype=np.float32)+.5-transform.x)*transform.sx*scale_x-.5)
    py = ((np.arange(y, bottom, dtype=np.float32)+.5-transform.y)*transform.sy*scale_y-.5)
    min_x = max(0, int(np.floor(px.min())))
    min_y = max(0, int(np.floor(py.min())))
    max_x = min(prototype.shape[2], int(np.ceil(px.max()))+1)
    max_y = min(prototype.shape[1], int(np.ceil(py.max()))+1)
    bank = prototype[:, min_y:max_y, min_x:max_x]
    if not bank.size:
        return None, (0, 0)
    logits = np.einsum('c,chw->hw', coefficients, bank, optimize=False)
    map_x, map_y = np.meshgrid(px-min_x, py-min_y)
    local = cv2.remap(logits, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) > 0
    return local, (x, y)


class Graph:
    def __init__(self, path, threads, provider='CPUExecutionProvider'):
        self.meta = read_json(path.with_suffix('.json'))
        if (digest(path) != self.meta['sha256'] or self.meta['entity_classes'] != [c.slug for c in CLASSES]
                or self.meta['part_classes'] not in ([], list(PARTS))):
            raise ValueError('Candidate graph identity or class order changed')
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        if provider == 'CUDAExecutionProvider' and hasattr(ort,'preload_dlls'):
            ort.preload_dlls()
        if provider not in ort.get_available_providers():
            raise ValueError(f'ONNX Runtime execution provider is unavailable: {provider}')
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=[provider])
        if provider not in self.session.get_providers():
            raise RuntimeError(f'ONNX Runtime failed to activate {provider}')
        self.latest = None
        self.size = tuple(self.meta['size'])
        if list(self.session.get_inputs()[0].shape) != [1, 3, *self.size]:
            raise ValueError('Candidate graph input size differs from its manifest')

    def decode(self, image, window, source, threshold):
        trans, result = self.forward(image, window)
        return self.decode_arrays(image.shape, window, source, threshold, trans, result)

    def forward(self, image, window):
        trans = Transform(window, self.size)
        padded = trans.image(image, cv2.INTER_LINEAR, 114)
        pixels = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        result = dict(zip(self.meta['outputs'], self.session.run(None, {'images': pixels})))
        self.latest = (result.get('roi_features'),trans)
        return trans, result

    def decode_arrays(self, shape, window, source, threshold, trans, result, *, include_parts=True,
                      observable_gate=.50):
        proto = result['prototypes'][0] if 'prototypes' in result else None
        h, w = shape[:2]
        decoded = {}
        for key, vocabulary, layout, cap in [('entity', [c.slug for c in CLASSES], ENTITY_FIELDS, 1000),
                                             ('part', PARTS, PART_FIELDS, 4000)]:
            if key == 'part' and (proto is None or not include_parts):
                continue
            candidates = []
            for stride in self.meta['strides']:
                output = result[f'{key}_{stride}'][0]
                raw = output.reshape(output.shape[0], -1).T
                cls = expit(raw[:, 5:5+len(vocabulary)])
                cls_index = cls.argmax(-1)
                confidence = expit(raw[:, 4])
                if key == 'part' or proto is None:
                    confidence *= cls[np.arange(len(cls)), cls_index]
                auxiliary = raw[:, 5+len(vocabulary):]
                fields = (dict(zip(layout, np.split(auxiliary, np.cumsum(list(layout.values()))[:-1], axis=1)))
                          if proto is not None else {})
                for index in np.flatnonzero((confidence >= threshold) & np.isfinite(raw).all(axis=1)):
                    y, x = divmod(int(index), output.shape[2])
                    px, py = (raw[index, :2]+(x, y))*stride
                    half_x, half_y = np.exp(raw[index, 2:4].clip(-10, 8))*stride/2
                    net_box = (px-half_x, py-half_y, px+half_x, py+half_y)
                    box = clip_box((*trans.original(net_box[:2]), *trans.original(net_box[2:])), w, h)
                    box = (max(window[0], box[0]), max(window[1], box[1]),
                           min(window[2], box[2]), min(window[3], box[3]))
                    if box[2]-box[0] < 1 or box[3]-box[1] < 1:
                        continue
                    name = vocabulary[cls_index[index]]
                    hit = Hit(f'{source}:{key}:{stride}:{index}', box, float(confidence[index]), name,
                              cls[index], source)
                    if proto is not None:
                        hit.visibility = float(expit(fields['visibility'][index, 0]))
                        if key == 'entity':
                            hit.observable = float(expit(fields['observable'][index, 0]))
                            if hit.observable < observable_gate:
                                hit.category = None
                            ax, ay = fields['anchor'][index]*(trans.width, trans.height)
                            hit.anchor = trans.original((ax, ay))
                            hit.lane = 1+int(fields['lane'][index].argmax())
                            corners = fields['amodal'][index]*np.tile((trans.width, trans.height), 2)
                            if corners[0] < corners[2] and corners[1] < corners[3]:
                                hit.amodal = (*trans.original(corners[:2]), *trans.original(corners[2:]))
                        else:
                            dx, dy = fields['offset'][index]*(trans.width, trans.height)
                            hit.parent_point = trans.original((px+dx, py+dy))
                            hit.ownership = float(expit(fields['ownership'][index, 0]))
                    candidates.append((hit, fields['coefficients'][index] if proto is not None else None))
            candidates.sort(key=lambda item: item[0].score, reverse=True)
            for hit, coeff in candidates[:cap]:
                if coeff is not None:
                    hit.bitmap, hit.origin = mask_at(hit.box, coeff, proto, trans, shape)
            decoded[key] = [hit for hit, _ in candidates[:cap]]
            decoded[key+'_count'] = len(candidates)
        return decoded


def geometry_prior(priors, species, category):
    table = priors.get('part_geometry', {})
    specific = table.get(species or '', {}).get(category)
    return specific if specific and specific['n'] >= 20 else table.get('*', {}).get(category)


def associate(entities, parts, width, previous=None, priors=None):
    previous = previous or {}
    priors = priors or {}
    for category in PARTS:
        if category in NEGATIVE_PARTS:
            continue
        eligible = [p for p in parts if p.category == category and p.parent_point and p.ownership >= .50]
        if not eligible or not entities:
            continue
        columns = [e for e in entities for _ in range(PART_CAPACITY.get(category, 1))]
        cost = np.full((len(eligible), len(columns)+len(eligible)), .55, dtype=np.float32)
        for i, part in enumerate(eligible):
            px, py = center(part.box)
            for j, entity in enumerate(columns):
                full = entity.amodal or entity.box
                parent = min(1., np.linalg.norm(np.subtract(part.parent_point, center(full)))/(width/9))
                # Distance outside the full rectangle. Visible part masks remain
                # independent even when full rectangles from adjacent rows overlap.
                outside = min(1., np.hypot(max(full[0]-px, px-full[2], 0),
                                           max(full[1]-py, py-full[3], 0))/(width/9))
                trained = geometry_prior(priors, entity.category, category)
                fw, fh = full[2]-full[0], full[3]-full[1]
                if trained and fw > 0 and fh > 0:
                    rel = ((px-full[0])/fw, (py-full[1])/fh)
                    d = np.abs(np.subtract(rel, trained['median'][:2]))/trained['mad'][:2]
                    outside = .35*outside+.65*min(1., float(d.mean())/4)
                old = previous.get(entity.id)
                cost[i, j] = (.60*parent+.25*outside)/.85 if old is None else (
                    .60*parent+.25*outside+.15*min(1., np.linalg.norm(np.subtract(old, part.parent_point))/(width/9)))
        rows, choices = linear_sum_assignment(cost)
        for i, j in zip(rows, choices):
            if j < len(columns) and cost[i, j] < .55:
                eligible[i].parent = columns[j].id


def union_box(a, b):
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def merge_tiles(a, b, same_source=False):
    if not same_source and (a.source == b.source or b.source in a.sources):
        return a
    box = union_box(a.box, b.box)
    masks = [d for d in (a,b) if d.bitmap is not None]
    if masks:
        left = min(d.origin[0] for d in masks)
        top = min(d.origin[1] for d in masks)
        right = max(d.origin[0]+d.bitmap.shape[1] for d in masks)
        bottom = max(d.origin[1]+d.bitmap.shape[0] for d in masks)
        bitmap = np.zeros((bottom-top, right-left), bool)
        for hit in masks:
            x, y = hit.origin
            h, w = hit.bitmap.shape
            bitmap[y-top:y-top+h, x-left:x-left+w] |= hit.bitmap
    else:
        bitmap, left, top = None, 0, 0
    return replace(a, box=box, bitmap=bitmap, origin=(left,top),
                   sources=tuple(dict.fromkeys((a.source, *a.sources, b.source, *b.sources))),
                   merged_candidates=(a.merged_candidates or ((a.id,a.box),))+
                                     (b.merged_candidates or ((b.id,b.box),)) if not same_source else a.merged_candidates)


def from_parts(parts, entities, shape, priors, track_hints):
    """Recover an entity with corroborating parts or a recent independent track."""
    h, w = shape[:2]
    radius = w/9*.38
    eligible = sorted((p for p in parts if not p.parent and p.category not in NEGATIVE_PARTS
                       and p.parent_point and p.ownership is not None and p.ownership >= .60 and p.score >= .35),
                      key=lambda p: -p.score)
    recovered = []
    claimed = set()
    for first in eligible:
        if first.id in claimed:
            continue
        nearby = [p for p in eligible if p.id not in claimed and p.category != first.category and
                  np.linalg.norm(np.subtract(p.parent_point, first.parent_point)) <= radius]
        weak_hint = next((t for t in track_hints if np.linalg.norm(np.subtract(t['center'], first.parent_point)) <= radius), None)
        body_evidence = first.category in ('head', 'torso', 'driver', 'ice_vehicle','catapult_body','sled')
        corroborates = next((p for p in nearby if body_evidence or p.category in ('head','torso','driver')), None)
        if not corroborates and not (weak_hint and body_evidence and first.score >= .65):
            continue
        members = [first, corroborates] if corroborates else [first]
        px, py = np.mean([p.parent_point for p in members], axis=0)
        if any(np.linalg.norm(np.subtract(center(d.amodal or d.box), (px,py))) < radius*.75 for d in (*entities,*recovered)):
            continue
        extent = []
        for p in members:
            prior = geometry_prior(priors, weak_hint.get('category') if weak_hint else None, p.category)
            if prior:
                extent.append(np.asarray((p.box[2]-p.box[0], p.box[3]-p.box[1])) / np.exp(prior['median'][2:]))
        visible = union_box(first.box, corroborates.box) if corroborates else first.box
        sw, sh = np.median(extent, axis=0) if extent else (visible[2]-visible[0], visible[3]-visible[1])
        amodal = union_box(visible, clip_box((px-sw/2, py-sh/2, px+sw/2, py+sh/2), w, h))
        output = Hit(f'recovered:{first.id}', visible, min(.95, float(np.mean([p.score for p in members]))),
                     weak_hint.get('category') if weak_hint else None, np.zeros(len(CLASSES)), 'parts',
                     amodal=amodal, anchor=(px,amodal[3]), evidence=tuple(p.id for p in members))
        for p in members:
            output = merge_tiles(output, p, same_source=True)
            p.parent = output.id
            claimed.add(p.id)
        recovered.append(output)
    return recovered


def suppress(hits, width, heads, threshold=.05):
    kept = []
    work = sorted(hits, key=lambda d: d.score, reverse=True)
    while work:
        top, *rest = work
        kept.append(top)
        work = []
        for other in rest:
            overlap = iou(top.box, other.box)
            if overlap < .1 or top.category and other.category and top.category != other.category:
                work.append(other)
                continue
            mask_overlap = rect_mask_iou(top, other)
            anchor_close = (top.anchor is not None and other.anchor is not None
                            and np.linalg.norm(np.subtract(top.anchor, other.anchor)) < .15*(width/9))
            first, second = heads.get(top.id), heads.get(other.id)
            if first is not None and second is not None and iou(first.box, second.box) < .3:
                work.append(other)
                continue
            center_close = np.linalg.norm(np.subtract(center(top.amodal or top.box),
                                                       center(other.amodal or other.box))) < .25*(width/9)
            tile_duplicate = (top.source != other.source and anchor_close and center_close
                              and (overlap >= .70 or (mask_overlap or 0) >= .55))
            if tile_duplicate or (mask_overlap is not None and mask_overlap > .70 and anchor_close and center_close):
                if tile_duplicate:
                    top = kept[-1] = merge_tiles(top, other)
                continue
            score = other.score*np.exp(-(overlap if mask_overlap is None else mask_overlap)**2/.5)
            if score >= threshold:
                work.append(replace(other, score=float(score)))
        work.sort(key=lambda d: d.score, reverse=True)
    return kept


def nms_kind(hits):
    selected = []
    for category in sorted({h.category for h in hits}, key=str):
        group = [h for h in hits if h.category == category]
        boxes = [(x, y, right-x, bottom-y) for x, y, right, bottom in (h.box for h in group)]
        keep = cv2.dnn.NMSBoxes(boxes, [h.score for h in group], .05-1e-6, .72)
        selected.extend(group[i] for i in np.asarray(keep, dtype=int).reshape(-1))
    return sorted(selected, key=lambda h: h.score, reverse=True)


class Predictor:
    def __init__(self, directory, *, tiles=True, use_parts=True, hard_nms=False, threads=4, priors=None,
                 provider='CPUExecutionProvider'):
        directory = Path(directory)
        self.full = Graph(directory/'full.onnx', threads,provider)
        self.tile = Graph(directory/'tile.onnx', threads,provider) if tiles and self.full.meta['part_classes'] else None
        if self.tile and self.tile.meta['source_sha256'] != self.full.meta['source_sha256']:
            raise ValueError('Full and tile graph weights differ')
        self.use_parts, self.hard_nms = use_parts, hard_nms
        self.priors = read_json(Path(priors)) if priors is not None else {}

    def __call__(self, image, battlefield=None, *, include_before=False, track_hints=()):
        h, w = image.shape[:2]
        runs = [self.full.decode(image, (0, 0, w, h), 'full', .05)]
        if self.tile:
            for index, tile in enumerate(tile_windows(battlefield or (0, 0, w, h))):
                runs.append(self.tile.decode(image, tile, f'tile{index}', .05))
        return self.postprocess(runs, image.shape, include_before=include_before, track_hints=track_hints)

    def postprocess(self, runs, shape, *, include_before=False, track_hints=(), use_parts=None):
        """Use the production fusion on a set of reusable decoded graph outputs."""
        w = shape[1]
        use_parts = self.use_parts if use_parts is None else use_parts
        entities = sorted((p for run in runs for p in run['entity']), key=lambda item: item.score, reverse=True)[:1000]
        parts = [replace(p) for p in nms_kind(sorted((p for run in runs for p in run.get('part', [])),
                                key=lambda item: item.score, reverse=True)[:4000])] if use_parts else []
        associate(entities, parts, w, priors=self.priors)
        heads = {p.parent: p for p in parts if p.category == 'head' and p.parent}
        kept = (nms_kind(entities) if self.hard_nms or not self.full.meta['part_classes']
                else suppress(entities, w, heads))
        for p in parts:
            p.parent = None
        associate(kept, parts, w, priors=self.priors)
        recovered = from_parts(parts, kept, shape, self.priors, track_hints)[:max(0,1000-len(kept))]
        kept.extend(recovered)
        counts = dict(entity_before=len(entities), entity_after=len(kept),
                      entity_raw=sum(r['entity_count'] for r in runs),
                      part_raw=sum(r.get('part_count', 0) for r in runs), part_after=len(parts),
                      recovered_from_parts=len(recovered))
        return (kept, parts, counts, entities) if include_before else (kept, parts, counts)


def rle(bitmap):
    packed = coco_mask.encode(np.asfortranarray(bitmap, dtype=np.uint8))
    return dict(size=packed['size'], counts=packed['counts'].decode('ascii'))


def serialize(hit, shape):
    mask = None
    if hit.bitmap is not None:
        x, y = hit.origin
        height, width = hit.bitmap.shape
        mask = np.zeros(shape, np.uint8)
        mask[y:y+height, x:x+width] = hit.bitmap
    return dict(id=hit.id, box=tuple(map(float, hit.box)), score=hit.score, class_slug=hit.category,
                mask=rle(mask) if mask is not None else None,
                anchor=tuple(map(float, hit.anchor)) if hit.anchor is not None else None, lane=hit.lane,
                amodal=tuple(map(float, hit.amodal)) if hit.amodal is not None else None,
                visibility=hit.visibility, category=hit.category, parent=hit.parent, uncertain_group=hit.group,
                sources=hit.sources or (hit.source,), source=hit.source, evidence=hit.evidence,
                merged_candidates=hit.merged_candidates)
