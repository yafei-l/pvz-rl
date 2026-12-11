"""Masked FP32 losses. Every result includes the denominator used for supervision."""
import torch
from torch.nn import functional as F

from .models import ACT_CLASSES, LAYERS, P_BINARY, Z_HEADS, Z_NAMES
from ..zombies.part_loss import joint_loss

P_WEIGHTS = dict(subject=2., base=1., protection=1.5, ladder=1., state=1.5, readable=1.)
CARD_WEIGHTS = dict(identity=1., ready=1., progress=.5, selected=1., readable=.5)
ACT_WEIGHTS = dict(event=2., type=1., target=1., source=.5, success=1., observable=.5)


def focal(logit, truth):
    ce = F.binary_cross_entropy_with_logits(logit, truth, reduction="none")
    alpha = torch.where(truth == 1, .25, .75)
    return (alpha * (-ce.expm1()).square() * ce).mean()


def heat_focal(logit, truth):
    positive = truth.eq(1)
    negative = ~positive
    probability = logit.sigmoid()
    terms = positive * ((1 - probability).square() * F.softplus(-logit))
    terms += negative * (probability.square() * (1 - truth).pow(4) * F.softplus(logit))
    return terms.sum() / positive.sum().clamp_min(1)


def support(name, targets):
    counts = {key: int(value[1].sum()) for key, value in targets.items() if isinstance(value, (tuple, list))}
    if name == "E":
        heatmap, known = targets["heatmap"]
        counts["heatmap_centers"] = int((heatmap.eq(1) & known).sum())
    if name == "H-Digit":
        counts["text"] = int(targets["text_valid"].sum())
    return counts


def loss_for(name, model, output, targets, shape=None, normalizers=None):
    if name in Z_NAMES:
        if isinstance(model, torch.nn.DataParallel):
            model = model.module
        return joint_loss(model, {"entity": tuple(output[key] for key in Z_HEADS),
                                  "prototypes": output["prototypes"]}, targets, shape, normalizers)
    output = {key: value.float() for key, value in output.items()}
    zero = sum(value.sum() for value in output.values()) * 0
    values, counts = {}, support(name, targets)
    denominators = counts if normalizers is None else normalizers

    def record(key, operation, scalar=False):
        expected, valid = targets[key]
        out = output[key].squeeze(-1) if scalar else output[key]
        if not counts[key]:
            values[key] = zero
            return
        denominator = "heatmap_centers" if key == "heatmap" else key
        scale = max(1, counts[denominator])/max(1, denominators[denominator])
        values[key] = operation(out[valid], expected[valid]) * scale

    def binary(key, scalar=True):
        record(key, F.binary_cross_entropy_with_logits, scalar)

    def regression(key, scalar=False):
        record(key, F.smooth_l1_loss, scalar)

    def group(*keys):
        valid = [values[key] for key in keys if denominators[key]]
        return sum(valid) / len(valid) if valid else zero

    if name == "P":
        for key in output:
            if key in P_BINARY:
                binary(key)
            else:
                record(key, F.cross_entropy)
        totals = {key: values[key] for key in LAYERS} | {
            "state": group("sleep", "potato", "cob", "special", "cob_side"),
            "readable": group(*(f"readable_{key}" for key in LAYERS))}
        weights = P_WEIGHTS
        if "pumpkin_damage" in output:
            totals["pumpkin_damage"] = values["pumpkin_damage"]
            weights = P_WEIGHTS | {"pumpkin_damage": .2}
    elif name == "H-Digit":
        binary("readable")
        valid = targets["text_valid"]
        values["text"] = zero
        if counts["text"]:
            out = output["text"][valid]
            lengths = targets["text_length"][valid]
            values["text"] = F.ctc_loss(out.log_softmax(-1).transpose(0, 1).contiguous(),
                                       targets["text"][valid], torch.full_like(lengths, out.shape[1]), lengths,
                                       blank=10, reduction="mean") * (counts["text"]/max(1, denominators["text"]))
        totals, weights = values, {"text": 1., "readable": .5}
    elif name == "H-Card":
        record("identity", F.cross_entropy)
        for key in ("ready", "selected", "readable"):
            binary(key)
        regression("progress", True)
        totals, weights = values, CARD_WEIGHTS
    elif name == "E":
        batch, _, height, width = output["offset"].shape
        output["offset"] = output["offset"].reshape(batch, -1, 2, height, width).permute(0, 1, 3, 4, 2)
        record("heatmap", heat_focal)
        regression("offset")
        binary("presence", False)
        totals, weights = values, dict(heatmap=1., offset=1., presence=.5)
    else:
        record("event", focal, True)
        binary("type", False)
        for key in ACT_CLASSES:
            record(key, F.cross_entropy)
        for key in ("aim", "offset"):
            output[key] = output[key].sigmoid()
        regression("aim")
        regression("offset", True)
        binary("observable")
        totals = {key: values[key] for key in ("event", "type", "success", "observable")} | {
            "target": group("target", "aim", "offset"), "source": group("slot", "cob_source", "plant")}
        weights = ACT_WEIGHTS
    return sum(weights[key]*value for key, value in totals.items()), values, counts
