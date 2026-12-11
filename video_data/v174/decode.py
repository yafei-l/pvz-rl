"""Convert raw outputs to canonical observations and offline action records."""
from collections import defaultdict

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.special import expit, softmax

from .data import ACTION_FIELDS
from .models import ACTIONS, E_CLASSES, LAYERS, P_BINARY, P_CLASSES, PUMPKIN_DAMAGE, RESULTS, Z_STRIDES
from .timeline import KEY_Z, STEP_US
from ..schema import field
from ..zombies.part_data import Transform
from ..zombies.part_inference import Graph, suppress


def ctc(logits):
    prior = None
    chars = []
    for token in np.argmax(logits, axis=-1):
        if token != prior and token != 10:
            chars.append(str(token))
        prior = token
    return "".join(chars)


def digits(logits, gates=.5):
    text = ctc(logits["text"])
    readable = float(expit(logits["readable"].item()))
    # Keep the raw string for CER and diagnostics even when text is rejected.
    accepted = bool(text) and readable >= gates and (len(text) == 1 or text[0] != "0")
    return {"text": text, "readable": readable, "value": int(text) if accepted else None}


def decode_class(logit, labels=None):
    if labels is None:
        positive = float(expit(logit.item()))
        return positive >= .5, max(positive, 1-positive)
    probability = softmax(logit, axis=-1)
    index = int(np.argmax(probability))
    return labels[index], float(probability[index])


def layers(output, confidence=.5, read_gate=.5):
    cells = []
    for index in range(54):
        row, col = divmod(index, 9)
        cell = {"row": row+1, "col": col+1}
        for key, labels in P_CLASSES.items():
            value, score = decode_class(output[key][index], None if key in P_BINARY else labels)
            observed = score >= confidence
            if key in LAYERS:
                score_readable = float(expit(output[f"readable_{key}"][index].item()))
                observed &= score_readable >= read_gate
                cell[f"readable_{key}"] = score_readable
            elif key in ("special", "potato", "cob", "sleep", "cob_side"):
                observed &= cell["subject"]["value"] not in (None, -1)
                if key in ("potato", "cob", "cob_side"):
                    observed &= cell["subject"]["value"] == (4 if key == "potato" else 47)
            cell[key] = field(value if observed else None, "observed" if observed else "unknown",
                              confidence=score)
        cells.append(cell)
    return cells


def pumpkin_damage(logit, protection, confidence):
    stage, score = decode_class(logit, PUMPKIN_DAMAGE)
    if protection["value"] == -1:
        return field(status="not_applicable")
    if protection["value"] != 30 or score < confidence:
        return field(confidence=score)
    return field(stage, "observed", confidence=score)


def tri_all(*conditions):
    if any(condition is False for condition in conditions):
        return False
    return True if all(condition is True for condition in conditions) else None


def availability(ready, sun, cost, other):
    affordable = None if sun is None or cost is None else sun >= cost
    return affordable, tri_all(ready, affordable, other)


def cards(output, slot, *, sun=None, cost=None, other=None, threshold=.5, ready_gate=.5):
    readable = float(expit(output["readable"].item()))
    result = {"slot": slot, "readable": readable}
    for key in ("identity", "ready", "selected"):
        labels = tuple(range(len(output[key]))) if key == "identity" else None
        value, confidence = decode_class(output[key], labels)
        good = readable >= threshold and confidence >= threshold
        if key == "ready":
            probability = float(expit(output[key].item()))
            value = probability >= ready_gate
            confidence = probability if value else 1-probability
            good = readable >= threshold
        result[key] = field(value if good else None, "observed" if good else "unknown", confidence=confidence)
    result["progress"] = (field(float(output["progress"].item()), "observed", confidence=readable)
                          if readable >= threshold else field(confidence=readable))
    affordable, available = availability(result["ready"]["value"], sun, cost, other)
    result.update(cost=field(cost, "observed" if cost is not None else "unknown"),
                  affordable=field(affordable, "inferred" if affordable is not None else "unknown"),
                  available=field(available, "inferred" if available is not None else "unknown"))
    return result


def evidence(output, threshold=.5):
    heatmap = expit(output["heatmap"])
    offsets = output["offset"].reshape(len(E_CLASSES), 2, 120, 160)
    peaks = maximum_filter(heatmap, size=(1, 3, 3), mode="nearest") == heatmap
    points = []
    for category, kind in enumerate(E_CLASSES):
        rows, cols = np.nonzero(peaks[category] & (heatmap[category] >= threshold))
        for order in np.argsort(-heatmap[category, rows, cols], kind="stable"):
            x, y = cols[order], rows[order]
            dx, dy = offsets[category, :, y, x].clip(0, 1)
            points.append({"kind": kind, "x": float((x+dx)*5), "y": float((y+dy)*5),
                           "confidence": float(heatmap[category, y, x])})
    return {"objects": points, "presence": dict(zip(E_CLASSES, map(float, expit(output["presence"]))))}


def zombies(output, size, score=.5, observable=.5):
    decoder = Graph.__new__(Graph)
    decoder.meta = {"strides": Z_STRIDES}
    window = (0, 0, 800, 600)
    transform = Transform(window, size)
    hits = decoder.decode_arrays((600, 800, 3), window, "full", score, transform,
                                 {key: value[None] for key, value in output.items()},
                                 include_parts=False, observable_gate=observable)["entity"]
    return suppress(hits, 800, {})


def loc(index):
    row, col = divmod(index, 9)
    return row+1, col+1


def action_row(output, segment, time_us, event_gate=.5, type_gate=.5):
    event = float(expit(output["event"].item()))
    if event < event_gate:
        return
    for index, name in enumerate(ACTIONS):
        score = float(expit(output["type"][index]))
        if score < type_gate:
            continue
        position = int(round(float(expit(output["offset"][index, 0])) * (STEP_US-1)))
        attrs = {}
        if name != "cancel" and name != "failed":
            for key in ACTION_FIELDS[name]:
                if key == "aim":
                    attrs[key] = expit(output[key][index]).tolist()
                    continue
                value = int(output[key][index].argmax())
                attrs[key] = loc(value) if key in ("target", "cob_source") else value+1 if key == "slot" else value
        yield dict(action_id=f"{segment}:{time_us}:{name}", segment=segment, kind=name, grid_time_us=time_us,
                   video_time_us=time_us+position, earliest_video_time_us=time_us,
                   latest_video_time_us=time_us+STEP_US-1, confidence=event*score,
                   result=RESULTS[int(output["success"][index].argmax())],
                   observable=float(expit(output["observable"][index, 0])),
                   evidence_source="ACT_offline_prediction", **attrs)


def observation_values(group, data):
    """Dense schema uses a stable numeric category code with an independent valid bit."""
    values = {}

    def add(key, value, confidence=1., timestamp=None):
        if value is not None:
            values[key] = [float(value), float(confidence)] if timestamp is None else [
                float(value), float(confidence), int(timestamp)]

    def observed(key, entry, labels=None):
        value = entry.get("value")
        code = labels.index(value) if value is not None and labels else value
        if code is not None:
            confidence = entry.get("confidence")
            add(key, code, 1. if confidence is None else confidence, entry.get("evidence_time_us"))

    if group == "P":
        for cell in data:
            index = (cell["row"]-1)*9 + cell["col"]-1
            for key, labels in P_CLASSES.items():
                observed(f"cell.{index}.{key}", cell.get(key, {}), labels if key not in P_BINARY else None)
    elif group == "Z":
        lanes = defaultdict(list)
        for item in data:
            row = item["lane"] if isinstance(item, dict) else item.lane
            lanes[row].append(item)
        for row in range(1, 7):
            add(f"lane.{row}.count", len(lanes[row]))
            for key in KEY_Z:
                matches = [item["score"] if isinstance(item, dict) else item.score for item in lanes[row]
                           if (item["category"] if isinstance(item, dict) else item.category) == key]
                add(f"lane.{row}.{key}", max(matches, default=0.))
    elif group == "H-Digit":
        add("sun", data["value"], data["readable"])
    elif group == "H-Card":
        for card in data:
            for key in ("identity", "ready", "progress", "selected", "available", "affordable"):
                observed(f"card.{card['slot']}.{key}", card[key])
    elif group == "E":
        for key in E_CLASSES:
            add(f"presence.{key}", data["presence"].get(key))
            candidates = sorted((row for row in data["objects"] if row["kind"] == key),
                                key=lambda row: -row["confidence"])
            for rank, point in enumerate(candidates[:3]):
                for field_name, value in (("x", point["x"]/800), ("y", point["y"]/600),
                                          ("score", point["confidence"])):
                    add(f"evidence.{key}.{rank}.{field_name}", value, point["confidence"])
    else:
        for key, value in data.items():
            add(f"rule.{key}", value)
    return values
