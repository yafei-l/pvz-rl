"""SimOTA and masked pixel/attribute supervision for the joint detector."""
import torch
from torch.nn import functional as F

from .part_model import ENTITY_FIELDS, PART_FIELDS, flatten
from .parts import PARTS
from .registry import CLASSES


WEIGHTS = dict(entity=1., part=1., offset=.5, amodal=.5, anchor=.5, lane=.5,
               visibility=.25, entity_mask=2., part_mask=1., observable=.25)


def overlap(a, b):
    lo, hi = torch.maximum(a[:, None, :2], b[None, :, :2]), torch.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = (hi-lo).clamp_min(0).prod(-1)
    area_a = (a[:, 2:]-a[:, :2]).clamp_min(0).prod(-1)
    area_b = (b[:, 2:]-b[:, :2]).clamp_min(0).prod(-1)
    return intersection / (area_a[:, None]+area_b[None]-intersection).clamp_min(1e-8)


@torch.no_grad()
def assign(simota, box, raw, centers, strides, truth, categories):
    if not len(truth):
        empty = torch.empty(0, dtype=torch.long, device=box.device)
        return empty, empty, box.new_empty(0)
    midpoint = (truth[:, :2]+truth[:, 2:])/2
    inside = ((centers[None] > truth[:, None, :2]) & (centers[None] < truth[:, None, 2:])).all(-1)
    near = ((centers[None]-midpoint[:, None]).abs() < 2.5*strides[None]).all(-1)
    selected = inside.any(0) | near.any(0)
    if not torch.any(selected):
        selected[(centers[None]-midpoint[:, None]).square().sum(-1).argmin(1)] = True
    ious = overlap(truth, box[selected])
    probability = (raw[selected, 5:].sigmoid()*raw[selected, 4:5].sigmoid()).sqrt().clamp(1e-7, 1-1e-7)
    # BCE against a one-hot vector without expanding a GT x anchors x classes tensor.
    negative = -torch.log1p(-probability)
    safe = categories.clamp_min(0)
    cls_cost = negative.sum(-1)[None] - negative[:, safe].T - probability[:, safe].T.log()
    cls_cost *= (categories >= 0)[:, None]
    cost = cls_cost-3*(ious+1e-8).log()+100000*~(inside[:, selected] & near[:, selected])
    _, _, quality, identities = simota.dynamic_k_matching(cost, ious, safe, len(truth), selected)
    return selected.nonzero().flatten(), identities, quality


def fields(raw, classes, layout):
    names = tuple(layout)
    return dict(zip(names, raw[:, 5+classes:].split(tuple(layout.values()), -1)))


def mask_loss(proto, coefficients, targets, boxes, shape):
    if not len(targets):
        return proto.sum(dtype=torch.float32)*0
    logits = torch.einsum('nc,chw->nhw', coefficients, proto.float())
    masks = targets.to(torch.float32)
    masks = F.interpolate(masks[:, None], size=logits.shape[-2:], mode='area')[:, 0]
    # Include fractional occupancy at part edges, including sub-stride objects.
    h, w = logits.shape[-2:]
    y = torch.arange(h, device=logits.device)*shape[0]/h
    x = torch.arange(w, device=logits.device)*shape[1]/w
    region_x = (x[None] < boxes[:, 2:3]) & (x[None]+shape[1]/w > boxes[:, 0:1])
    region_y = (y[None] < boxes[:, 3:4]) & (y[None]+shape[0]/h > boxes[:, 1:2])
    region = region_y[:, :, None] & region_x[:, None, :]
    denom = region.sum((-1, -2)).clamp_min(1)
    bce = (F.binary_cross_entropy_with_logits(logits, masks, reduction='none')*region).sum((-1, -2))/denom
    estimate, expected = logits.sigmoid()*region, masks*region
    shared = (estimate*expected).sum((-1, -2))
    dice = 1-(2*shared+1)/(estimate.sum((-1, -2))+expected.sum((-1, -2))+1)
    return .5*(bce+dice).sum()


def joint_loss(model, outputs, targets, image_shape, normalizers=None):
    # A full P2 feature map can overflow an FP16 reduction before it is zeroed.
    zero = outputs['entity'][0].sum(dtype=torch.float32)*0
    totals = {name: zero for name in WEIGHTS}
    components = {}
    counts = {}

    def record(name, value, count):
        components[name] = components.get(name, zero) + value
        counts[name] = counts.get(name, 0) + count

    def attribute(name, predictions, expected, loss):
        valid = torch.isfinite(expected).all(-1)
        if valid.any():
            record(name, loss(predictions[valid], expected[valid]), int(valid.sum()))

    def smooth(predictions, expected):
        return F.smooth_l1_loss(predictions, expected, reduction='none').mean(-1).sum()

    for kind, classes, layout in [('entity', len(CLASSES), ENTITY_FIELDS), ('part', len(PARTS), PART_FIELDS)]:
        if kind not in outputs:
            continue
        raw, boxes, centers, scales = flatten(outputs[kind], model.strides)
        for index, sample in enumerate(targets):
            rows = {key: value.to(raw.device) for key, value in sample[kind].items()}
            prediction = raw[index]
            indices, ids, quality = assign(model.head, boxes[index], prediction[:, :5+classes], centers,
                                           scales, rows['box'], rows['category'])
            positive = torch.zeros_like(prediction[:, 4])
            positive[indices] = 1
            record(kind+'_obj', F.binary_cross_entropy_with_logits(prediction[:, 4], positive, reduction='sum'),
                   len(indices))
            if not len(indices):
                continue
            matched = rows['box'][ids]
            overlaps = overlap(matched, boxes[index, indices]).diag()
            record(kind+'_iou', (1-overlaps.square()).sum(), len(indices))
            known = rows['category'][ids] >= 0
            if known.any():
                desired = F.one_hot(rows['category'][ids][known], classes).float()*quality[known, None]
                record(kind+'_cls', F.binary_cross_entropy_with_logits(
                    prediction[indices[known], 5:5+classes], desired, reduction='sum'), int(known.sum()))
            if not model.with_parts:
                continue
            auxiliary = fields(prediction[indices], classes, layout)
            valid_mask = rows['mask_valid'][ids] if 'mask_valid' in rows else torch.ones_like(ids, dtype=torch.bool)
            if valid_mask.any():
                record(kind+'_mask', mask_loss(outputs['prototypes'][index], auxiliary['coefficients'][valid_mask],
                                               rows['mask'][ids[valid_mask]], matched[valid_mask], image_shape),
                       int(valid_mask.sum()))
            if kind == 'part':
                attribute('offset', auxiliary['offset'], rows['offset'][ids], smooth)
                attribute('ownership', auxiliary['ownership'], rows['ownership'][ids],
                          lambda p, t: F.binary_cross_entropy_with_logits(p, t, reduction='sum'))
                attribute('part_visibility', auxiliary['visibility'].sigmoid(), rows['visibility'][ids], smooth)
                continue
            for attr in ('amodal', 'anchor', 'visibility'):
                # A ground anchor or full extent may lie out of a tile, so these
                # regressions use signed, unbounded normalized coordinates.
                estimate = auxiliary[attr].sigmoid() if attr == 'visibility' else auxiliary[attr]
                attribute(attr, estimate, rows[attr][ids], smooth)
            attribute('lane', auxiliary['lane'], rows['lane'][ids],
                      lambda p, t: F.cross_entropy(p, t[:, 0].long(), reduction='sum'))
            attribute('observable', auxiliary['observable'], rows['observable'][ids],
                      lambda p, t: F.binary_cross_entropy_with_logits(p, t, reduction='sum'))
    denominators = counts if normalizers is None else normalizers
    averages = {name: value/max(1, denominators[name]) for name, value in components.items()}
    for kind in ('entity', 'part'):
        totals[kind] = sum(averages.get(kind+'_'+key, zero)*weight
                           for key, weight in [('obj', 1), ('iou', 5), ('cls', 1)])
    totals['part'] += averages.get('ownership', zero)+averages.get('part_visibility', zero)
    totals.update({key: averages.get(key, zero) for key in WEIGHTS if key not in ('entity', 'part')})
    return sum(WEIGHTS[key]*value for key, value in totals.items()), totals | averages, counts
