"""Current-image observation only. Temporal evidence is added by extraction."""
from pathlib import Path

import cv2

from ..calibration import crop
from ..schema import CARD_TYPES, CELL_TYPES, HUD_TYPES, PHASES, field
from .geometry import card_rect, plant_tile, tile
from .hud import HUD, FLAGS, SUN, match
from .model import Model
from .plants import CELL_HEADS
from .spatial_model import SpatialModel, spatial_metadata
from .states import applicable, SPECIALS
from .occlusion import Effects
from .animation import Animation, CannonPair


class Recognizer:
    def __init__(self, assets=None, model=None, workers=2, paddle=False, sequence=None, pairs=None):
        self.hud = HUD(assets, paddle)
        meta = spatial_metadata(model)
        self.spatial = SpatialModel(model, workers) if meta.get("architecture") == "v16.1-vision" else None
        if (sequence or pairs) and not self.spatial:
            raise ValueError("Animation and cannon pair models require V16.1")
        self.animation = Animation(sequence, model, workers) if sequence else None
        self.pairs = CannonPair(pairs, model) if pairs else None
        self.model = Model(meta["card_model"] if self.spatial else model, workers)
        self.card_reference = {}
        self.card_trend = {}
        self.deck = {}
        self.deck_votes = {}
        self.deck_count = None
        self.effects = Effects()
        self.visual_objects = []
        self.module_errors = []
        self.phase_templates(assets)

    def reset(self):
        self.card_reference.clear()
        self.card_trend.clear()
        self.deck.clear()
        self.deck_votes.clear()
        self.deck_count = None
        self.effects.reset()
        if self.spatial:
            self.spatial.reset()
        if self.animation:
            self.animation.reset()

    def phase_templates(self, assets):
        self.phases = []
        if assets:
            for phase in PHASES:
                path = Path(assets) / f"phase-{phase}.png"
                if path.is_file():
                    sample = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                    if sample is not None:
                        self.phases.append((phase, cv2.resize(sample, (160, 120))))

    def phase(self, image, normalized, slots):
        sample = normalized if normalized is not None else image
        if self.phases and sample is not None:
            small = cv2.cvtColor(cv2.resize(sample, (160, 120)), cv2.COLOR_BGR2GRAY)
            score, name = max((match(small, template), phase) for phase, template in self.phases)
            if score >= .91:
                return field(name, "observed", score=score, method="phase_template")
        if normalized is not None and slots:
            return field("battle", "observed", method="pool_hud_anchors")
        return field(uncertainty="phase_not_verified")

    def read(self, image, cal, cells, read_hud, phase, now=None, changed_cells=None):
        self.visual_objects = []
        hud = {key: field() for key in HUD_TYPES}
        hud["phase"] = dict(phase)
        if phase["value"] == "paused":
            hud["paused"] = field(True, "observed", method=phase["method"])
        elif phase["value"] == "choose_cards" and self.deck_count is not None:
            self.deck.clear()
            self.deck_votes.clear()
            self.card_reference.clear()
            self.card_trend.clear()
            self.deck_count = None
        slots = None
        mowers = [field() for _ in range(6)]
        if image is None or (phase["valid"] and phase["value"] != "battle"):
            return hud, mowers, {}, {}, slots
        if phase["method"] == "phase_template":
            hud["paused"] = field(False, "observed", method=phase["method"])
        if read_hud:
            hud["sun"] = self.isolate("sun", self.hud.number, hud["sun"], image)
            hud["flags"] = self.isolate("flags", self.hud.flags, hud["flags"], image)
            hud["progress"] = self.isolate("progress", self.hud.progress, hud["progress"], image)
            mowers = self.isolate("mowers", self.hud.mower_states, mowers, image)
            slots = self.isolate("slots", self.hud.slots, None, image)
        board = self.isolate("board", self.read_board, {}, image, cal, cells, now, changed_cells)
        cards = self.isolate("cards", self.read_cards, {}, slots, image, hud, now) if read_hud else {}
        return hud, mowers, board, cards, slots

    def isolate(self, name, function, fallback, *args):
        from time import perf_counter
        clocks = getattr(self, "timings", None)
        start = perf_counter() if clocks is not None else None
        try:
            return function(*args)
        except (RuntimeError, cv2.error) as exc:
            self.module_errors.append((name, type(exc).__name__))
            return fallback
        finally:
            if clocks is not None:
                clocks["recognition_" + name] += perf_counter()-start

    def read_board(self, image, cal, cells, now, changed_cells):
        if self.spatial:
            cells, values = self.spatial.predict(image, cal, cells, now, changed_cells)
        else:
            patches = [plant_tile(image, cal, r, c) for r, c in cells]
            values = self.model.predict(patches, list(CELL_HEADS))
        board = {cell: dict(zip(CELL_TYPES, (field() for _ in CELL_TYPES))) | row
                 for cell, row in zip(cells, values)}
        cob_context = [cell for cell, row in board.items() if row["subject"]["value"] == 47 or
                       row["cob_side"]["value"] in ("left", "right")]
        wide = [plant_tile(image, cal, r, c, wide=True) for r, c in cob_context] if not self.spatial else []
        for cell, row in zip(cob_context, self.model.predict(wide, ["cob_side", "cob_ready"])):
            board[cell].update(row)
        for cell, row in board.items():
            if row["occlusion"]["value"] == "heavy":
                for name in ("subject", "base", "protection", "ladder", "sleep", "damage", "protection_damage",
                             "special", "cob_side", "cob_ready", "cob_entity_id"):
                    prior = row[name]
                    row[name] = field(status="occluded", method="occlusion_head", score=prior["score"],
                                      candidates=prior["candidates"], uncertainty="current_cell_obscured")
                continue
            subject = row["subject"]
            if subject["value"] == 35:
                row["subject"] = field(status="unknown", method="attachment_candidate",
                                       score=subject["score"], candidates=subject["candidates"],
                                       uncertainty="coffee_requires_visible_host")
                subject = row["subject"]
            if subject["valid"]:
                for name in ("sleep", "damage", "special", "protection_damage", "imitater_target"):
                    if not applicable(subject["value"], name, row["protection"]["value"]):
                        row[name] = field(status="not_applicable")
                if row["special"]["valid"] and row["special"]["value"] not in SPECIALS.get(subject["value"], ()):
                    row["special"] = field(uncertainty="special_subject_disagrees")
            if row["subject"]["value"] != 47:
                row["cob_ready"] = field(status="not_applicable") if row["subject"]["valid"] else field()
                if row["cob_side"]["value"] in ("right", "left"):
                    row["cob_side"] = field(uncertainty="cob_subject_disagrees")
        if self.spatial and board:
            mask, self.visual_objects = self.effects.detect(image, now)
            self.effects.annotate(mask, cal, board)
        if self.animation and board:
            self.isolate("animation", self.animation.apply, None, board, self.spatial.spatial_features, now)
        if self.pairs and board:
            pair_cells = [pos for pos, result in board.items()
                          if result["cob_side"]["value"] == "left" and pos[1] < 9]
            for pos, score in self.pairs.predict(image, cal, pair_cells, self.spatial.encoder).items():
                board[pos]["cob_pair"] = field(score >= .5, "observed", score=max(score,1-score),
                                              method="joint_cannon_tile")
        return board

    def read_cards(self, slots, image, hud, now):
        cards = {}
        if slots:
            count, indices = slots
            if self.deck_count is None:
                self.deck_count = count
            if self.deck_count != count:
                return dict(self.deck_fields(slot, None) for slot in self.deck)
            for slot in set(range(1,count+1))-set(indices):
                cards[slot] = {key: field(uncertainty="card_slot_unreadable") for key in CARD_TYPES}
            patches = [tile(image, card_rect(slot, count)) for slot in indices]
            keys = ["card_" + key for key in ("plant", "imitater", "cooling", "available")]
            for slot, row in zip(indices, self.model.predict(patches, keys)):
                cards[slot] = {key: row.get("card_" + key, field()) for key in CARD_TYPES}
                if cards[slot]["imitater"]["value"] is False:
                    candidate = self.hud.card_type(image,slot,count)
                    if candidate:
                        cards[slot]["plant"] = candidate
                cards[slot]["cost"] = self.hud.cost(image, slot, count)
                self.observe_deck(slot, cards[slot], now)
                self.deck_fields(slot, cards[slot])
                self.hud.cooldown(image, slot, count, cards[slot], hud["sun"], self.card_reference, self.card_trend, now)
        if self.deck_count:
            for slot in self.deck:
                slot, values = self.deck_fields(slot, cards.get(slot))
                cards[slot] = values
        return cards

    def observe_deck(self, slot, card, now):
        plant, imitater = card["plant"], card["imitater"]
        if not plant["valid"] or (plant["score"] or 0) < .85 or not imitater["valid"]:
            return
        identity = (plant["value"], imitater["value"])
        prior, repeats = self.deck_votes.get(slot, (None, 0))
        self.deck_votes[slot] = identity, repeats + 1 if prior == identity else 1
        if (slot not in self.deck and self.deck_votes[slot][1] >= 2 or
                slot in self.deck and identity == self.deck[slot][:2]):
            self.deck[slot] = (*identity, now, plant["score"])

    def deck_fields(self, slot, card):
        values = card if card is not None else {key: field(status="not_processed") for key in CARD_TYPES}
        if slot in self.deck:
            plant, imitater, seen, score = self.deck[slot]
            if values["plant"]["value"] != plant or values["imitater"]["value"] != imitater:
                for key in ("cooling", "available"):
                    values[key] = field(uncertainty="current_identity_conflicts")
                values["plant"] = field(plant, "inferred", score=score, method="battle_deck_identity", basis_start_us=seen)
                values["imitater"] = field(imitater, "inferred", method="battle_deck_identity", basis_start_us=seen)
        return slot, values
