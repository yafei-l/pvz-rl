"""Offline ACT features and strict causal observation selection."""
from bisect import bisect_right

import numpy as np

from .models import ACTIONS, E_CLASSES, LAYERS
from ..zombies.registry import CLASSES

STEP_US = 50_000
WINDOW = 160
HOP = 80
KEY_Z = tuple(c.slug for c in CLASSES if c.priority or c.slug == "balloon")
RATES = {"P": 5, "Z": 5, "H-Digit": 10, "H-Card": 10, "E": 20, "rules": 20}
GROUPS = {
    "P": tuple(f"cell.{index}.{key}" for index in range(54)
               for key in (*LAYERS, "sleep", "potato", "cob", "special", "cob_side")),
    "Z": tuple(f"lane.{row}.{key}" for row in range(1, 7) for key in ("count", *KEY_Z)),
    "H-Digit": ("sun",),
    "H-Card": tuple(f"card.{slot}.{key}" for slot in range(1, 11)
                    for key in ("identity", "ready", "progress", "selected", "available", "affordable")),
    "E": tuple(f"evidence.{key}.{rank}.{field}" for key in E_CLASSES for rank in range(3)
               for field in ("x", "y", "score")) + tuple(f"presence.{key}" for key in E_CLASSES),
    "rules": tuple(f"rule.{key}" for key in ("shovel", "carrying", "aiming", "cancel")),
}
FEATURES = tuple(field for group, fields in GROUPS.items() for field in (
    f"{group}.age_s", f"{group}.fresh",
    *(f"{key}.{component}" for key in fields
      for component in ("value", "valid", "confidence", "change", "change_valid", "age_s", "fresh"))))
def causal_views(records, segment, at):
    """At most one accepted observation per group, with evidence timestamps checked."""
    views = {}
    for record in records:
        group, time_us = record["group"], record["time_us"]
        if (record["segment"] != segment or time_us > at or
                record["evidence_end_us"] > time_us or record.get("offline", False)):
            continue
        if group not in RATES:
            raise ValueError(f"Unknown observation group: {group}")
        if group not in views or views[group]["time_us"] < time_us:
            views[group] = record
    return views


def feature_grid(records, segment, start_us, length=WINDOW):
    """Latest-past group snapshots. Missing fields invalidate earlier values."""
    by_group = {group: [] for group in GROUPS}
    for record in records:
        if (record["segment"] == segment and record["evidence_end_us"] <= record["time_us"]
                and not record.get("offline", False)):
            by_group[record["group"]].append(record)
    for observations in by_group.values():
        observations.sort(key=lambda row: row["time_us"])
    times = {group: [r["time_us"] for r in rows] for group, rows in by_group.items()}
    result = np.zeros((length, len(FEATURES)), dtype=np.float32)
    previous = {}
    last_valid = {}
    last_source = {}
    changed = {}
    indices = dict.fromkeys(GROUPS, -1)
    for index in range(length):
        at = start_us + index * STEP_US
        vector = []
        for group, fields in GROUPS.items():
            rows = by_group[group]
            j = bisect_right(times[group], at) - 1
            if j < 0 or at - rows[j]["time_us"] >= 2_000_000 / RATES[group]:
                vector.extend((0., 0., *([0.] * (7 * len(fields)))))
                continue
            record = rows[j]
            updated = indices[group] != j
            for k in range(indices[group]+1, j+1):
                for key in fields:
                    value = rows[k]["values"].get(key)
                    source_time = (value[2] if len(value) == 3 else rows[k]["time_us"]) if value is not None else None
                    if value is not None and source_time != last_source.get(key):
                        lower = last_valid.get(key)
                        changed[key] = value[0] - lower if lower is not None else None
                        last_valid[key] = value[0]
                        last_source[key] = source_time
                indices[group] = k
            vector.extend(((at-record["time_us"])/1_000_000, float(updated)))
            for key in fields:
                value = record["values"].get(key)
                if value is None:
                    vector.extend((0., 0., 0., 0., 0., 0., 0.))
                    continue
                source_time = int(value[2]) if len(value) == 3 else record["time_us"]
                if source_time > record["time_us"]:
                    raise ValueError(f"Future field timestamp: {key}")
                if updated:
                    previous[key] = (source_time, previous.get(key, (None, None))[0])
                new_observation = updated and previous[key][0] != previous[key][1]
                if new_observation:
                    valid_change = changed.get(key)
                else:
                    valid_change = None
                vector.extend((value[0], 1., value[1], valid_change or 0.,
                               float(valid_change is not None), (at-source_time)/1_000_000,
                               float(new_observation)))
        result[index] = vector
    if not np.isfinite(result).all():
        raise ValueError("Non-finite ACT observation")
    return result


def window_starts(length):
    if length <= 0:
        return ()
    return range(0, max(0, length-WINDOW)+HOP, HOP)


def fuse_logits(sequence, infer):
    """Choose the highest-context window for each real grid position."""
    length = len(sequence)
    selected = {}
    for start in window_starts(length):
        end = min(length, start+WINDOW)
        chunk = np.zeros((WINDOW, sequence.shape[1]), dtype=np.float32)
        chunk[:end-start] = sequence[start:end]
        outputs = infer(chunk[None])
        for local in range(end-start):
            offset = start+local
            context = min(local, end-start-1-local)
            if offset not in selected or selected[offset][0] < context:
                selected[offset] = (context, {key: value[0, local] for key, value in outputs.items()})
    return selected


def fuse_actions(sequence, infer, decode, segment, start_us):
    selected = fuse_logits(sequence, infer)
    candidates = []
    for index, (context, values) in sorted(selected.items()):
        for event in decode(values, segment, start_us + index*STEP_US):
            candidates.append(event | {"boundary_context": context < 63})
    return deduplicate(candidates)


def deduplicate(actions):
    """Merge only repeated predictions for the same event/time cell and target."""
    unique = {}
    for a in actions:
        key = (a["segment"], a["kind"], a["grid_time_us"], a.get("target"), a.get("cob_source"),
               a.get("slot"), tuple(a.get("aim") or ()))
        if key not in unique or a["confidence"] > unique[key]["confidence"]:
            unique[key] = a
    return sorted(unique.values(), key=lambda a: (a["video_time_us"], a["kind"]))


def strictly_pair(frames, actions):
    from ..tools.v17_2_strategy import pair_frames

    by_id = {row["frame_id"]: row for row in frames}
    causal = [row for row in frames if row.get("evidence_end_us") is not None and
              row.get("video_time_us") is not None and row["evidence_end_us"] <= row["video_time_us"] and
              not row.get("offline", False)]
    excluded = set()
    # Segment lookup is independent of whether the action's own frame is usable as state.
    for action in actions:
        origin = by_id.get(action["frame_id"])
        if origin and origin not in causal:
            causal.append(origin | {"corrupt": True})
    return list(pair_frames(causal, actions, excluded))
