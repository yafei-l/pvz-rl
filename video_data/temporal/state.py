"""Episode-scoped sparse observations and reproducible state queries."""
from collections import defaultdict
from dataclasses import dataclass, field as default

from ..schema import CARD_TYPES, CELL_TYPES, HUD_TYPES, field
from ..recognition.states import EVENTS, SPECIALS

PERSISTENT = {"subject", "base", "protection", "ladder", "crater", "cob_side", "cob_entity_id"}
HOLD_US = 2_000_000
WEIGHTS = (1, .7, .49, .343, .2401)
OVERLAY_HOLD_US = 10_000_000
TRANSIENT_US = 250_000
HUD_DYNAMIC_US = 600_000


def hold_duration(raw):
    if raw.get("method") == "stable_text_band":
        return OVERLAY_HOLD_US
    if raw.get("method") in ("destructive_effect", "zombie_occlusion"):
        return 600_000
    return HOLD_US


@dataclass(frozen=True)
class RawObservation:
    hud: dict
    cells: dict
    cards: dict
    calibration: object = None

    def update(self):
        hud = self.hud
        legacy_hud = hud.get("hud_processed")
        if legacy_hud is None:
            legacy_hud = hud["kind"] == "full" or bool(self.cards) or any(
                (hud.get(k) or {}).get("valid") for k in ("sun", "flags", "progress")
            ) or any(value["valid"] for value in (hud.get("mowers") or []))
        values = [
            (("hud", key), hud.get(key)) for key in HUD_TYPES
            if legacy_hud or key in ("phase", "paused")
        ]
        if legacy_hud:
            values.extend((("mowers", i), v) for i, v in enumerate(hud.get("mowers") or (), 1))
        for namespace, rows, types in (("cells", self.cells, CELL_TYPES), ("cards", self.cards, CARD_TYPES)):
            for key, row in rows.items():
                pos = key if isinstance(key, tuple) else (key,)
                values.extend(((namespace, *pos, k), row.get(k)) for k in types)
        return StateUpdate(
            hud["episode_id"], hud["video_time_us"], hud,
            {addr: value for addr, value in values if value and value["status"] != "not_processed"
             and value.get("method") != "cached_spatial_feature"},
            self.calibration,
        )


@dataclass(frozen=True)
class StateUpdate:
    episode: str
    time_us: int
    observation: dict
    fields: dict
    calibration: object = None


@dataclass
class FusedState:
    episode: str
    latest: dict = default(default_factory=dict)
    reliable: dict = default(default_factory=dict)
    votes: dict = default(default_factory=dict)
    observation: dict | None = None
    calibration: object = None

    def apply(self, update):
        if update.episode != self.episode:
            raise ValueError("State updates cannot cross episodes")
        self.observation = update.observation
        self.calibration = update.calibration or self.calibration
        phase = update.fields.get(("hud", "phase"), {})
        if phase.get("value") == "choose_cards":
            for addr in tuple(address for address in self.latest if address[0] == "cards"):
                self.latest.pop(addr, None)
                self.reliable.pop(addr, None)
        for addr, raw in update.fields.items():
            self.latest[addr] = (update.time_us, raw)
            if raw["status"] == "not_applicable":
                self.reliable.pop(addr, None)
                self.votes.pop(addr, None)
            if not raw["valid"]:
                continue
            previous = self.reliable.get(addr)
            if addr[-1] not in PERSISTENT or addr[0] != "cells":
                self.reliable[addr] = self.latest[addr]
                continue
            votes = tuple(v for v in self.votes.get(addr, ()) if update.time_us - v[0] <= HOLD_US)
            votes = (self.latest[addr], *votes[:4])
            self.votes[addr] = votes
            counts = defaultdict(float)
            for weight, (_, value) in zip(WEIGHTS, votes):
                counts[value["value"]] += weight
            new = raw["value"]
            old = previous[1]["value"] if previous else None
            support = len(votes) > 1 and votes[1][1]["value"] == new
            strong = (raw["score"] or 0) >= .99
            if previous is None or old == new or strong or support:
                self.reliable[addr] = self.latest[addr]
            elif counts[new] > counts.get(old, 0) and (raw["score"] or 0) >= .90:
                self.reliable[addr] = self.latest[addr]

    def copy(self):
        return FusedState(self.episode, self.latest.copy(), self.reliable.copy(),
                          self.votes.copy(), self.observation, self.calibration)

    def encode(self):
        import json
        return json.dumps(dict(latest=list(self.latest.items()), reliable=list(self.reliable.items()),
            votes=list(self.votes.items()), observation=self.observation,
            calibration=self.calibration.data() if self.calibration else None), separators=(",", ":"))

    @classmethod
    def decode(cls, episode, payload):
        import json
        from ..calibration import Calibration
        data = json.loads(payload)
        cal = data["calibration"]
        state = cls(episode, observation=data["observation"],
                    calibration=Calibration(tuple(cal["rect"]), tuple(cal["x"]), tuple(cal["y"]),
                                            cal["method"], cal["score"]) if cal else None)
        for name in ("latest", "reliable", "votes"):
            setattr(state, name, {tuple(addr): value for addr, value in data[name]})
        return state

    def value(self, addr, now):
        latest = self.latest.get(addr)
        if latest is None:
            return field(status="not_processed", uncertainty="not_processed")
        seen, raw = latest
        reliable = self.reliable.get(addr)
        accepted, known = reliable if reliable else (None, None)
        occluded = raw["status"] == "occluded"
        conflict = bool(known and raw["valid"] and raw["value"] != known["value"])
        age = max(0, now - seen)
        current = raw
        event = addr[0] == "cells" and (
            addr[-1] == "transient_objects" or addr[-1] in ("special", "temporal_special") and
            (raw["value"] in EVENTS or raw["method"] == "coffee_attachment_template"))
        if event and age > TRANSIENT_US:
            current = field(uncertainty="transient_evidence_expired")
        hud_dynamic = addr in (("hud", "sun"), ("hud", "progress")) or (
            addr[0] == "cards" and addr[-1] not in ("plant", "imitater", "cost"))
        board_dynamic = addr[0] == "cells" and addr[-1] in ("sleep", "special", "temporal_special",
            "damage", "protection_damage", "cob_ready", "cob_pair")
        if raw["valid"] and ((hud_dynamic and age > HUD_DYNAMIC_US) or (board_dynamic and age > HOLD_US)
                or (addr[0] == "cells" and addr[-1] in PERSISTENT and age > hold_duration(raw))):
            current = field(uncertainty="evidence_expired")
        if known and addr[0] == "cells" and addr[-1] in PERSISTENT and (occluded or conflict or raw["status"] == "unknown"):
            # A past empty cell cannot certify that an obscured layer is still empty.
            empty = (addr[-1] in ("subject", "base", "protection") and known["value"] == -1
                     or addr[-1] in ("ladder", "crater") and known["value"] is False)
            if (now - accepted <= hold_duration(raw) and raw.get("uncertainty") != "plant_destruction_evidence"
                    and not (empty and not raw["valid"])):
                current = field(known["value"], "inferred", score=known["score"],
                                method="prior_state", prior_evidence_id=known["evidence_id"],
                                basis_start_us=accepted, basis_end_us=seen,
                                uncertainty=raw["status"] if not conflict else "conflicting_observation")
            elif conflict:
                current = field(uncertainty="unresolved_conflict")
        elif age and current["valid"]:
            current = dict(raw, status="inferred", method="last_observation",
                           basis_start_us=seen, basis_end_us=seen)
        return dict(current, last_observed_us=seen, last_reliable_us=accepted,
                    last_reliable_value=known["value"] if known else None,
                    last_reliable_evidence_id=known["evidence_id"] if known else None,
                    age_us=age, occluded=occluded, conflict=conflict, raw_score=raw["score"],
                    last_attempt_status=raw["status"], time_basis="media")

    def view(self, now):
        if self.observation is None:
            return None, {}, {}, None
        hud = dict(self.observation)
        hud.update({key: self.value(("hud", key), now) for key in HUD_TYPES})
        hud["mowers"] = [self.value(("mowers", row), now) for row in range(1, 7)]
        cells = {}
        cards = {}
        for addr in self.latest:
            if addr[0] == "cells":
                cells.setdefault(addr[1:3], {})[addr[-1]] = self.value(addr, now)
            elif addr[0] == "cards":
                cards.setdefault(addr[1], {})[addr[-1]] = self.value(addr, now)
        for types, rows in ((CELL_TYPES, cells), (CARD_TYPES, cards)):
            for row in rows.values():
                for key in types:
                    row.setdefault(key, field(status="not_processed"))
        for pos, cell in cells.items():
            special = cell.get("temporal_special")
            overlay = cell.get("transient_objects")
            if (special and special["valid"] and special.get("age_us", 0) <= 250_000
                    and special["value"] in SPECIALS.get(cell["subject"]["value"], ())
                    and not cell["subject"].get("occluded") and not (overlay and overlay["valid"])):
                cell["special"] = special
            if not cell["cob_entity_id"]["valid"]:
                continue
            r, c = pos
            role = cell["cob_side"]["value"]
            other = cells.get((r,c+(1 if role == "left" else -1)), {})
            if (cell["subject"]["value"] != 47 or (other.get("subject") or {}).get("value") != 47 or
                    cell["cob_entity_id"]["value"] != (other.get("cob_entity_id") or {}).get("value")):
                cell["cob_entity_id"] = field(uncertainty="cannon_pair_unresolved")
        return hud, cells, cards, self.calibration
