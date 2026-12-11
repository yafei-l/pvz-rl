"""Fixed HUD regions, digit templates and opt-in local PaddleOCR."""
import re
from pathlib import Path

import cv2
import numpy as np

from ..calibration import ANCHORS, crop
from ..schema import field
from .geometry import CARD_LAYOUTS, card_rect

SUN = (23, 63, 74, 80)
FLAGS = (220, 578, 799, 600)
MOWER_BOXES = [(0, y-12, 41, y+35) for y in (145, 230, 315, 400, 485, 570)]
MENU = ANCHORS[1]
PROGRESS = (594, 553, 796, 596)


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def glyphs(patch, min_height=6, offset=0, *, with_geometry=False):
    if patch.size == 0:
        return []
    grayscale = gray(patch)
    threshold, binary = cv2.threshold(grayscale, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if offset:
        _, binary = cv2.threshold(grayscale, np.clip(threshold + offset, 0, 255), 1, cv2.THRESH_BINARY_INV)
    columns = np.where(binary.sum(axis=0) > 0)[0]
    runs = np.split(columns, np.where(np.diff(columns) > 1)[0]+1)
    digits = []
    for run in runs:
        if not len(run) or (len(run) < 2 and not with_geometry):
            continue
        box = binary[:, run[0]:run[-1]+1]
        occupied = np.where(box.sum(axis=1) > 0)[0]
        if len(occupied) < min_height:
            continue
        if len(occupied) > 18 or len(run) > 15:
            return []
        digit = box[occupied[0]:occupied[-1]+1]
        resized = cv2.resize(digit.astype(np.float32), (14, 20), interpolation=cv2.INTER_AREA)
        digits.append((resized, digit.shape[1]/digit.shape[0], float(digit.mean())) if with_geometry else resized)
    return digits


def card_icon(image, slot, count):
    x, y, _, _ = card_rect(slot, count)
    pixels = gray(crop(image, (x+3, y+10, x+47, y+53)))
    pixels = cv2.resize(pixels, (32,32), interpolation=cv2.INTER_AREA).astype(np.float32)
    pixels -= pixels.mean()
    return pixels.ravel()


class HUD:
    def __init__(self, assets, paddle=False):
        self.digits = {}
        self.cost_digits = {}
        self.mowers = []
        self.packet_edges = []
        self.card_labels = self.card_templates = None
        self.shovel = None
        self.ocr = None
        self.progress_head = None
        if assets:
            assets = Path(assets)
            for path, attr in (("digits.npz", "digits"), ("cost-digits.npz", "cost_digits")):
                template = assets / path
                if template.exists():
                    with np.load(template, allow_pickle=False) as data:
                        setattr(self, attr, {int(key): data[key] for key in data.files})
            progress = assets / "progress-head.png"
            if progress.exists():
                self.progress_head = cv2.imdecode(np.fromfile(progress, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            edge_path = assets / "card-edges.npz"
            if edge_path.is_file():
                with np.load(edge_path, allow_pickle=False) as data:
                    self.packet_edges = list(data["edges"])
            bank = assets / "card-icons.npz"
            if bank.is_file():
                with np.load(bank, allow_pickle=False) as data:
                    self.card_labels = data["labels"]
                    self.card_templates = data["templates"]
            path = assets / "anchor-clear.png"
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR) if path.is_file() else None
            if image is not None:
                self.mowers = [gray(crop(image, rect)) for rect in MOWER_BOXES]
                if not self.packet_edges:
                    for slot in range(1, 11):
                        x1, y1, x2, _ = card_rect(slot, 10)
                        self.packet_edges.append(gray(crop(image, (x1, y1, x2, y1+8))))
                self.shovel = gray(crop(image, (612, 7, 675, 70)))
        if paddle:
            from paddleocr import PaddleOCR
            self.ocr = PaddleOCR(device="cpu", text_detection_model_name="PP-OCRv5_mobile_det",
                                 text_recognition_model_name="PP-OCRv5_mobile_rec", enable_mkldnn=False,
                                 use_doc_orientation_classify=False, use_doc_unwarping=False,
                                 use_textline_orientation=False)

    def number(self, image):
        patch = crop(image, SUN)
        prediction = self.match_number(glyphs(patch, with_geometry=True), self.digits)
        if prediction:
            return prediction
        alternatives = [self.match_number(glyphs(patch, offset=offset, with_geometry=True), self.digits)
                        for offset in (-15, -8, 8, 15)]
        observed = [value for value in alternatives if value]
        if len(observed) >= 2 and len({value["value"] for value in observed}) == 1:
            return dict(observed[0], method="digit_threshold_consensus",
                        score=min(value["score"] for value in observed))
        return self.read_text(patch, r"^\s*([0-9]{1,5})\s*$")

    @staticmethod
    def match_number(digits, templates):
        if templates and 1 <= len(digits) <= 5:
            values = []
            for digit in digits:
                if isinstance(digit, tuple):
                    digit, aspect, fill = digit
                    # The font's thin "1" can become a solid rectangle after resizing.
                    # Some low-resolution zero templates collapse to that same rectangle.
                    if aspect <= .28 and fill >= .90:
                        values.append((fill, 1))
                        continue
                scores = sorted(((float(np.max(1 - np.mean(np.abs(variants-digit), axis=(1, 2)))), kind)
                                 for kind, variants in templates.items()), reverse=True)
                if scores[0][0] < .82 or len(scores) < 2 or scores[0][0] - scores[1][0] < .04:
                    break
                values.append(scores[0])
            if len(values) == len(digits) and (len(values) == 1 or values[0][1] != 0):
                return field(int("".join(str(kind) for _, kind in values)), "observed",
                             score=min(score for score, _ in values), method="digit_template")

    def cooldown(self, image, slot, count, card, sun, references, trend, now):
        plant = card["plant"]["value"]
        if plant is None:
            return
        x, y, _, _ = card_rect(slot, count)
        patch = crop(image, (x+5, y+4, x+40, y+54)).astype(np.float32)
        if patch.shape != (50, 35, 3):
            return
        key = (slot, plant, card["imitater"]["value"], count)
        reference = references.get(key)
        available = card["available"]["value"]
        cooling = card["cooling"]["value"]
        known_cost = card["cost"]["valid"] and sun["valid"]
        short = known_cost and sun["value"] < card["cost"]["value"]
        if known_cost:
            card["affordable"] = field(not short, "inferred", method="visible_sun_and_price")
            if short and available is True:
                card["available"] = field(uncertainty="packet_and_visible_cost_disagree")
                available = None
        if available is True and cooling is False:
            if reference is None or patch.mean() > reference.mean():
                references[key] = patch
            card["cooldown_ratio"] = field(1., "observed", method="ready_card")
            trend.pop(key, None)
            return
        if reference is not None:
            rows = np.median((patch+3)/(reference+3), axis=(1, 2))
            indices = np.arange(6, len(rows)-5)
            separation = np.array([np.median(rows[i:])-np.median(rows[:i]) for i in indices])
            boundary = int(indices[np.argmax(separation)])
            above, below = np.median(rows[:boundary]), np.median(rows[boundary:])
            consistent = np.mean(rows[:boundary] < .45) >= .78 and np.mean(
                (rows[boundary:] > .42) & (rows[boundary:] < .79)) >= .78
            if consistent and below-above >= .18:
                ratio = float(np.clip(1-(boundary+4-2)/68, 0, 1))
                previous = trend.get(key)
                if previous is None or now is None or now <= previous[0] or ratio >= previous[1]-.08:
                    card["cooldown_ratio"] = field(ratio, "estimated", method="packet_mask_boundary")
                    card["cooling"] = field(True, "observed", method="packet_mask_boundary")
                    card["available"] = field(False, "observed", method="packet_mask_boundary")
                    card["unavailable_reason"] = field("cooling", "inferred", method="packet_mask_boundary")
                    if now is not None:
                        trend[key] = (now, ratio)
                    return
        if cooling is False and available is False and short:
            card["unavailable_reason"] = field("insufficient_sun", "inferred", method="visible_sun_and_price")
        elif available is False:
            card["unavailable_reason"] = field(uncertainty="unavailable_reason_ambiguous")

    def cost(self, image, slot, count):
        patch = cost_patch(image, slot, count)
        if patch.size and np.median(patch) > 140:
            return self.match_number(glyphs(patch, 5), self.cost_digits) or field(uncertainty="unreadable_cost")
        return field(uncertainty="unreadable_cost")

    def card_type(self, image, slot, count):
        if self.card_templates is None:
            return None
        icon = card_icon(image,slot,count)
        norm = np.linalg.norm(icon)
        if norm <= 1:
            return None
        scores = self.card_templates @ (icon/norm)
        candidates = []
        labels = set()
        for i in np.argsort(-scores):
            label = int(self.card_labels[i])
            if label not in labels:
                candidates.append(dict(class_id=str(label), score=float(scores[i])))
                labels.add(label)
            if len(candidates) == 3:
                break
        if len(candidates) < 2:
            return None
        best, second = candidates[:2]
        if best["score"] >= .89 and best["score"]-second["score"] >= .045:
            return field(int(best["class_id"]),"observed",score=best["score"],
                         candidates=candidates,method="card_icon_template")

    def progress(self, image):
        patch = gray(crop(image, PROGRESS))
        head = self.progress_head
        if head is None or any(d > p for d, p in zip(head.shape, patch.shape)):
            return field(uncertainty="no_progress_reference")
        response = cv2.matchTemplate(patch, head, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(response)
        # Board::DrawProgressMeter draws the head right-to-left over 135 pixels.
        offset = PROGRESS[0] + location[0]
        if score >= .85 and 594 <= offset <= 770:
            return field(float(np.clip((754-offset)/135, 0, 1)), "estimated", score=score,
                         method="progress_head_template", uncertainty="visible_bar_position")
        return field(uncertainty="progress_marker_unreadable")

    def read_text(self, patch, regex):
        if self.ocr is not None and patch.size:
            enlarged = cv2.resize(patch, None, fx=3, fy=3)
            for result in self.ocr.predict(enlarged):
                for text, score in zip(result.get("rec_texts", ()), result.get("rec_scores", ())):
                    match = re.search(regex, text, re.IGNORECASE)
                    if match and score >= .8:
                        return field(int(match[1]), "observed", score=float(score), method="paddleocr")
        return field(uncertainty="no_reliable_text")

    def flags(self, image):
        patch = crop(image, FLAGS)
        return self.read_text(patch, r"([0-9]+)\s*(?:flags?\s+completed|面?旗)") if self.ocr else field(
            uncertainty="flags_require_visible_caption")

    def slots(self, image):
        if not self.packet_edges or self.shovel is None:
            return None
        # The shovel moves with SeedBankExtraWidth. Packet tops independently verify it.
        positions = {6: 459, 7: 519, 8: 535, 9: 571, 10: 612}
        gray_img = gray(image)
        options = []
        for count, x in positions.items():
            patch = crop(gray_img, (x, 7, x+63, 70))
            shovel = match(patch, self.shovel)
            if shovel < .77:
                continue
            edges = []
            for slot in range(1, count+1):
                x1, y1, x2, _ = card_rect(slot, count)
                edge = crop(gray_img, (x1, y1, x2, y1+8))
                edges.append((max(match(edge, template) for template in self.packet_edges), float(edge.std())))
            primary = sum(score >= .55 for score, _ in edges)
            visible = [s for s, (score, variation) in enumerate(edges, 1)
                       if score >= .55 or (shovel >= .84 and primary >= 3 and score >= .29 and 2 < variation < 9)]
            if primary:
                options.append((shovel, count, visible))
        return max(options)[1:] if options else None

    def mower_states(self, image):
        states = []
        for i, rect in enumerate(MOWER_BOXES):
            score = match(gray(crop(image, rect)), self.mowers[i]) if self.mowers else -1.0
            states.append(field("visible", "observed", score=score, method="mower_template") if score >= .85
                          else field(uncertainty="not_visible_or_occluded"))
        return states


def match(patch, template):
    if patch.shape != template.shape or patch.std() < 2 or template.std() < 2:
        return -1.0
    return float(cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)[0, 0])


def cost_patch(image, slot, count):
    x, _, _, _ = card_rect(slot, count)
    return crop(image, (x+9, 63, x+39, 74))
