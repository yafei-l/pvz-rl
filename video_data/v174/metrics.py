"""Coverage-aware validation and frozen weighted model selection."""
from collections import Counter, defaultdict

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import expit

from . import decode
from .data import CARD_KEYS, P_KEYS
from .models import ACTIONS, E_CLASSES, LAYERS, P_BINARY, P_CLASSES, RESULTS, Z_NAMES, Z_SIZE
from .timeline import KEY_Z, STEP_US
from ..zombies.detect import iou
from ..zombies.part_metrics import RankedAP
from ..zombies.registry import CLASSES

SCORES = {
    "Z": dict(F1_loc=.25, R_key=.20, F1_key=.20, R_known=.15, A_lane=.10, S_count=.10),
    "P": dict(F1_subject_macro=.40, F1_layers_macro=.30, F1_state_macro=.20, Acc_visible_layers_joint=.10),
    "H-Digit": dict(ExactMatch=.80, F1_readable=.20),
    "H-Card": dict(Acc_identity=.35, F1_ready=.30, F1_selected=.15, S_progress=.10, F1_readable=.10),
    "E": dict(F1_location_macro=.60, F1_presence_macro=.40),
    "ACT": dict(F1_core_event_macro=.40, F1_joint_action_macro=.20, Acc_target=.15,
                Acc_source=.15, F1_success_macro=.10),
}


def match(cost, allowed):
    if not cost.size:
        return []
    invalid = 1 + (float(cost[allowed].max(initial=0))+1)*min(cost.shape)
    row, col = linear_sum_assignment(np.where(allowed, cost, invalid))
    return [(i, j) for i, j in zip(row, col) if allowed[i, j]]


def edit_distance(a, b):
    previous = list(range(len(b)+1))
    for i, char in enumerate(a, 1):
        current = [i]
        for j, other in enumerate(b, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(char != other)))
        previous = current
    return previous[-1]


class Metrics:
    def __init__(self, name, gates=None, auxiliary=False):
        self.name = name
        self.counts = defaultdict(Counter)
        self.values = Counter()
        self.denominators = Counter()
        self.gates = gates or {}
        self.ranked = RankedAP(tuple(c.slug for c in CLASSES)) if name in Z_NAMES and auxiliary else None

    def ratio(self, key, value, n=1):
        self.values[key] += value
        self.denominators[key] += n

    def confusion(self, key, actual, guess):
        self.counts[key].update(zip(map(int, np.ravel(actual)), map(int, np.ravel(guess))))

    def prf(self, key, true_positive, guesses, real):
        self.ratio(key+"_precision", true_positive, guesses)
        self.ratio(key+"_recall", true_positive, real)
        self.ratio(key, 2*true_positive, real+guesses)

    def rate(self, key):
        n = self.denominators[key]
        return self.values[key]/n if n else None

    def macro(self, key, positive=None):
        counter = self.counts[key]
        labels = {actual for actual, _ in counter} if positive is None else {positive}
        return self.average([
            2*counter[label, label]/den if den and any(a == label for a, _ in counter) else None
            for label in sorted(labels)
            for den in [sum(n*((a == label)+(b == label)) for (a, b), n in counter.items())]])

    @staticmethod
    def average(values):
        return sum(values)/len(values) if values and all(value is not None for value in values) else None

    def update(self, output, truth):
        if self.name in Z_NAMES:
            if truth is not None:
                self.zombie(output, {key: val.cpu().numpy() for key, val in truth["entity"].items()})
            return
        truth = {key: tuple(item.cpu().numpy() for item in value) if isinstance(value, (tuple, list)) else value.cpu().numpy()
                 for key, value in truth.items()}
        if self.name == "P":
            self.plants(output, truth)
        elif self.name == "H-Digit":
            self.digit(output, truth)
        elif self.name == "H-Card":
            self.card(output, truth)
        elif self.name == "E":
            self.evidence(output, truth)
        else:
            self.actions(output, truth)

    def classifier(self, key, output, truth, binary=False):
        target, mask = truth[key]
        mask = np.asarray(mask, dtype=bool)
        gate = self.gates.get(key, .5)
        guess = expit(output[key][..., 0]) >= gate if binary else output[key].argmax(-1)
        self.confusion(key, target[mask], guess[mask])
        self.ratio(f"acc_{key}", int(np.count_nonzero((target == guess) & mask)), int(mask.sum()))
        self.ratio(f"coverage_{key}", int(mask.sum()), mask.size)
        return target == guess, mask

    def plants(self, output, truth):
        rows = None
        if "plant" in self.gates:
            threshold = self.gates["plant"]
            rows = decode.layers(output, threshold, threshold)
        groups = {}
        for key in P_KEYS:
            if rows is not None and key in P_CLASSES:
                expected, mask = truth[key]
                answers = [row[key]["value"] for row in rows]
                predicted = np.asarray([-1 if value is None else int(value) if key in P_BINARY else P_CLASSES[key].index(value)
                                        for value in answers])
                self.ratio(f"deployed_coverage_{key}", int(((predicted >= 0) & mask).sum()), int(mask.sum()))
                self.confusion(key, expected[mask], predicted[mask])
                groups[key] = predicted == expected, mask
            else:
                groups[key] = self.classifier(key, output, truth, key in P_BINARY)
        applicable = np.stack([groups[key][1] for key in LAYERS])
        correct = np.stack([groups[key][0] for key in LAYERS])
        joint = applicable.all(0)
        self.ratio("Acc_visible_layers_joint", int(np.count_nonzero(correct.all(0) & joint)), int(joint.sum()))
        nonempty = truth["subject"][1] & (truth["subject"][0] != 0)
        self.ratio("acc_nonempty", int(np.count_nonzero(groups["subject"][0] & nonempty)), int(nonempty.sum()))
        empty_shell = joint & (truth["subject"][0] == 0) & (truth["protection"][0] == 1)
        self.ratio("acc_empty_shell", int(np.count_nonzero(correct.all(0) & empty_shell)), int(empty_shell.sum()))

    def digit(self, output, truth):
        self.classifier("readable", output, truth, True)
        pred = decode.digits(output, self.gates.get("readable", .5))
        if truth["text_valid"]:
            actual = "".join(map(str, truth["text"][:int(truth["text_length"])]))
            self.ratio("ExactMatch", int(pred["value"] is not None and pred["text"] == actual))
            self.ratio("CER", edit_distance(actual, pred["text"]), len(actual))
            self.ratio(f"ExactMatch_digits_{len(actual)}", int(pred["value"] is not None and pred["text"] == actual))
            if truth.get("compression", -1) >= 0:
                self.ratio(f"ExactMatch_compression_{int(truth['compression'])}",
                           int(pred["value"] is not None and pred["text"] == actual))
            self.ratio("readable_output_coverage", int(pred["value"] is not None))
        if truth["readable"][1] and not truth["readable"][0]:
            self.ratio("unreadable_false_output", int(pred["value"] is not None))

    def card(self, output, truth):
        for key in CARD_KEYS:
            if key != "progress":
                self.classifier(key, output, truth, key != "identity")
        value, valid = truth["progress"]
        if valid:
            self.ratio("MAE_progress", abs(float(value)-float(output["progress"][0])))
        if "availability_context" in truth:
            context, valid_context = truth["availability_context"]
            if valid_context[3]:
                sun, cost, other = (val.item() if valid else None for val, valid in zip(context, valid_context))
                ready = bool(expit(output["ready"][0]) >= self.gates.get("ready", .5)) if expit(output["readable"][0]) >= .5 else None
                _, available = decode.availability(ready, sun, cost, bool(other) if other is not None else None)
                self.ratio("available_coverage_with_known_context", int(available is not None))
                self.ratio("available_acc_with_known_context", int(available is not None and available == bool(context[3])))

    def evidence(self, output, truth):
        decoded = decode.evidence(output, self.gates.get("evidence", .5))
        for index, key in enumerate(E_CLASSES):
            actual, mask = truth["presence"]
            if mask[index]:
                self.confusion(f"presence_{key}", [actual[index]], [decoded["presence"][key] >= .5])
                detected = decoded["presence"][key] >= .5
                self.prf(f"presence_f1_{key}", int(actual[index] and detected), int(detected), int(actual[index]))
            if not truth["heatmap"][1][index].all():
                continue
            y, x = np.nonzero(truth["offset"][1][index])
            present = int(np.count_nonzero(truth["heatmap"][0][index] == 1))
            # Ambiguous centers are excluded from position evaluation.
            if present != len(x):
                continue
            expected = (np.stack((x, y), axis=-1)+truth["offset"][0][index, y, x])*5
            predicted = np.array([(p["x"], p["y"]) for p in decoded["objects"] if p["kind"] == key]).reshape(-1, 2)
            distances = cdist(expected, predicted)
            pairs = match(distances, distances <= 12)
            self.prf(f"loc_{key}", len(pairs), len(predicted), len(expected))
            if len(expected) > 1:
                self.ratio(f"multiple_location_recall_{key}", len(pairs), len(expected))
            self.ratio(f"location_support_{key}", len(expected))
            for i, j in pairs:
                self.ratio("center_error_px", float(distances[i, j]))

    def zombie(self, output, truth):
        size = Z_SIZE[self.name]
        hits = decode.zombies(output, size, self.gates.get("z_score", .5), self.gates.get("z_observable", .5))
        h, w = size
        scale = min(w/800, h/600)
        boxes = truth["box"] / scale
        overlaps = np.asarray([[iou(box, hit.box) for hit in hits] for box in boxes]).reshape(len(boxes), len(hits))
        pairs = match(1-overlaps, overlaps >= .50)
        self.prf("F1_loc", len(pairs), len(hits), len(boxes))
        known = [CLASSES[i].slug if i >= 0 else None for i in truth["category"]]
        lanes = [int(value)+1 if np.isfinite(value) else None for value in truth["lane"].ravel()]
        self.ratio("R_known", sum(hits[j].category == known[i] for i, j in pairs if known[i] is not None),
                   sum(c is not None for c in known))
        self.ratio("A_lane", sum(hits[j].lane == lanes[i] for i, j in pairs if lanes[i] is not None),
                   sum(lanes[i] is not None for i, _ in pairs))
        if all(lane is not None for lane in lanes):
            expected, guessed = Counter(lanes), Counter(hit.lane for hit in hits)
            self.ratio("MAE_lane", sum(abs(expected[row]-guessed[row]) for row in range(1, 7)), 6)
        if "observable" in truth:
            for i, j in pairs:
                value = truth["observable"][i, 0]
                if np.isfinite(value):
                    self.confusion("observable", [value], [hits[j].observable >= .5])
        for key in (c.slug for c in CLASSES):
            self.ratio(f"recall_{key}", sum(known[i] == hits[j].category == key for i, j in pairs), known.count(key))
            if key in KEY_Z and all(lane is not None for lane in lanes):
                expected = {r for r, slug in zip(lanes, known) if slug == key}
                guessed = {hit.lane for hit in hits if hit.category == key}
                self.prf(f"threat_{key}", len(expected & guessed), len(guessed), len(expected))
        if self.ranked is not None:
            floor = .05
            ranked = decode.zombies(output, size, floor, self.gates.get("z_observable", .5))
            self.ranked.add([{"box": hit.box, "category": hit.category, "score": hit.score} for hit in ranked],
                            [{"visible_box": (a, b, c-a, d-b), "visible_class": label}
                             for (a, b, c, d), label in zip(boxes, known)])
            matches = dict(pairs)
            mask_valid = truth.get("mask_valid", np.ones(len(lanes), dtype=bool))
            for i in np.flatnonzero(mask_valid):
                expected = cv2.resize(truth["mask"][i, :round(600*scale), :round(800*scale)], (800, 600),
                                      interpolation=cv2.INTER_NEAREST).astype(bool)
                hit = hits[matches[i]] if i in matches else None
                if hit is None or hit.bitmap is None:
                    self.ratio("modal_mask_iou", 0.)
                    continue
                x, y = map(int, hit.origin)
                h, w = hit.bitmap.shape
                common = int(np.sum(expected[y:y+h, x:x+w] & hit.bitmap))
                union = int(expected.sum())+int(hit.bitmap.sum())-common
                self.ratio("modal_mask_iou", common/max(1, union))
            for i, j in pairs:
                gap = (np.array(hits[j].box[:2])+hits[j].box[2:]-boxes[i, :2]-boxes[i, 2:])/2.
                self.ratio("box_center_error_px", float(np.linalg.norm(gap)))

    def actions(self, output, truth):
        evaluated = np.flatnonzero(truth["event"][1])
        expected = defaultdict(list)
        predicted = defaultdict(list)
        for step, kind in zip(*np.nonzero(truth["type"][0])):
            expected[kind].append(int(step))
        for step in evaluated:
            for action in decode.action_row({key: value[step] for key, value in output.items()}, "eval",
                                            int(step)*STEP_US, self.gates.get("act_event", .5),
                                            self.gates.get("act_type", .5)):
                category = ACTIONS.index(action["kind"])
                if not truth["event"][0][step] or truth["type"][1][step, category]:
                    predicted[category].append(action)
        for kind, name in enumerate(ACTIONS):
            ref = expected[kind]
            pred = predicted[kind]
            time_truth = [step*STEP_US + truth["offset"][0][step, kind]*STEP_US for step in ref]
            times = np.asarray(time_truth, dtype=float).reshape(-1, 1)
            delta = abs(times - np.array([r["video_time_us"] for r in pred]))
            for tolerance in (100_000, 250_000, 500_000):
                pairs = match(delta, delta <= tolerance)
                self.prf(f"event_{name}_{tolerance}", len(pairs), len(pred), len(ref))
            position_ok = np.zeros(delta.shape, dtype=bool)
            position_known = np.zeros(len(ref), dtype=bool)
            for i, step in enumerate(ref):
                target_key = "target" if name in ("plant", "shovel") else "aim" if name in ("fire_cob", "collect_sun") else None
                position_known[i] = target_key is None or truth[target_key][1][step, kind]
                for j, row in enumerate(pred):
                    if position_known[i]:
                        position_ok[i, j] = target_key is None or self.action_correct(
                            target_key, truth[target_key][0][step, kind], row)
            matches = match(delta, (delta <= 500_000) & position_ok)
            if position_known.all():
                self.prf(f"joint_{name}", len(matches), len(pred), len(ref))
            self.ratio(f"support_event_{name}", len(ref))
            for i, j in match(delta, delta <= 500_000):
                step, row = ref[i], pred[j]
                if position_known[i] and name in ("plant", "shovel", "fire_cob", "collect_sun"):
                    self.ratio("Acc_target", int(position_ok[i, j]))
                if name=="fire_cob" and truth["aim"][1][step,kind]:
                    error = float(np.linalg.norm((truth["aim"][0][step,kind] - np.asarray(row["aim"]))*(800.,600.)))
                    self.ratio("cob_aim_error_px",error)
                    for radius in (6,12,24):
                        self.ratio(f"cob_aim_within_{radius}px",int(error<=radius))
                for key in ("slot", "cob_source"):
                    if truth[key][1][step, kind]:
                        self.ratio("Acc_source", int(self.action_correct(key, truth[key][0][step, kind], row)))
                if truth["success"][1][step, kind]:
                    self.confusion("success", [truth["success"][0][step, kind]], [RESULTS.index(row["result"])])
                if truth["offset"][1][step, kind]:
                    self.ratio("time_error_ms", float(delta[i, j])/1000.)
        background = sum(not truth["event"][0][step] for step in evaluated)
        false_alarm = sum(not truth["event"][0][row["grid_time_us"]//STEP_US]
                          for items in predicted.values() for row in items)
        self.ratio("background_predictions_per_position", int(false_alarm), int(background))
        natural = truth["natural"] & (truth["event"][0] == 0) & truth["event"][1]
        false_natural = {row["grid_time_us"]//STEP_US for items in predicted.values() for row in items
                         if natural[row["grid_time_us"]//STEP_US]}
        self.ratio("natural_event_false_alarm_rate", len(false_natural), int(natural.sum()))

    @staticmethod
    def action_correct(key, value, row):
        if key == "aim":
            return bool(np.linalg.norm((value-np.asarray(row[key])) * (800., 600.)) <= 12)
        actual = int(value)+1 if key == "slot" else decode.loc(int(value))
        return actual == row[key]

    def report(self):
        ratios = {key: self.rate(key) for key in self.denominators}
        name = "Z" if self.name in Z_NAMES else self.name
        if name == "Z":
            lane_error = self.rate("MAE_lane")
            chosen = {key: self.rate(key) for key in ("F1_loc", "R_known", "A_lane")} | {
                "R_key": self.average([self.rate(f"recall_{k}") for k in KEY_Z]),
                "F1_key": self.average([self.rate(f"threat_{k}") if self.denominators[f"threat_{k}_recall"] else None
                                        for k in KEY_Z]),
                "S_count": None if lane_error is None else 1/(1+lane_error)}
        elif name == "P":
            chosen = dict(F1_subject_macro=self.macro("subject"),
                          F1_layers_macro=self.average([self.macro(key, 1 if key in ("protection", "ladder") else None)
                                                       for key in LAYERS[1:]]),
                          F1_state_macro=self.average([self.macro(key) for key in ("sleep", "potato", "cob", "special")]),
                          Acc_visible_layers_joint=self.rate("Acc_visible_layers_joint"))
        elif name == "H-Digit":
            chosen = dict(ExactMatch=self.rate("ExactMatch"), F1_readable=self.macro("readable", 1))
        elif name == "H-Card":
            mae = self.rate("MAE_progress")
            chosen = dict(Acc_identity=self.rate("acc_identity"), F1_ready=self.macro("ready", 1),
                          F1_selected=self.macro("selected", 1), F1_readable=self.macro("readable", 1),
                          S_progress=1-mae if mae is not None else None)
        elif name == "E":
            chosen = dict(F1_location_macro=self.average([self.rate(f"loc_{k}")
                                                          if self.denominators[f"loc_{k}_recall"] else None for k in E_CLASSES]),
                          F1_presence_macro=self.average([self.macro(f"presence_{k}", 1) for k in E_CLASSES]))
        else:
            chosen = dict(F1_core_event_macro=self.average([
                self.rate(f"event_{k}_500000") if self.values[f"support_event_{k}"] else None for k in ACTIONS[:3]]),
                F1_joint_action_macro=self.average([
                    self.rate(f"joint_{k}") if self.values[f"support_event_{k}"] else None for k in ACTIONS]),
                Acc_target=self.rate("Acc_target"), Acc_source=self.rate("Acc_source"),
                F1_success_macro=self.macro("success"))
        missing = [key for key, value in chosen.items() if value is None]
        return {"score": None if missing else sum(SCORES[name][key]*value for key, value in chosen.items()),
                "components": chosen, "missing": missing, "metrics": ratios,
                "ranked_ap": self.ranked.report() if self.ranked is not None else None,
                "denominators": dict(self.denominators),
                "confusion": {key: {f"{a}/{b}": n for (a, b), n in counts.items()}
                              for key, counts in self.counts.items()}}
