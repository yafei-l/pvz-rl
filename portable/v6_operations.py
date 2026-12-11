"""Optional short plans and tactical advice over native V3 actions."""

from dataclasses import dataclass

import numpy as np

from .pool import Seed as S
from .v3_env import ACTIONS, ACTION_ID, Action
from .v6_knowledge import (BASE, FLAGS, NATURAL_WATER, UPGRADES, BoardFacts, active,
                           covered_rows, seed_of, valid_cell)


@dataclass(frozen=True)
class Intent:
    kind: str
    row: int
    col: int
    seed: S
    target: tuple = ()


@dataclass(frozen=True)
class Step:
    kind: str
    seed: S
    row: int
    col: int


def native(facts, mask, kind, row, col, seed=None):
    if kind != "plant":
        i = ACTION_ID[Action(kind, row=row, col=col)]
        return i if mask[i] else None
    return next((i for c in facts.cards.get(seed, ())
                 if mask[i := ACTION_ID[Action("plant", slot=c["slot"], row=row, col=col)]]), None)


def replacement(facts, target, row, col):
    old = facts.subject(row, col)
    if not old or seed_of(old) == target or target in UPGRADES:
        return False
    seed = seed_of(old)
    if (seed in {S.COBCANNON, S.IMITATER} or "protect" in FLAGS[seed]
            or old["type"] == S.IMITATER or not old["grounded"]
            or facts.find(S.INSTANT_COFFEE, row, col)):
        return False
    cards = facts.cards.get(target, ())
    if not any(c["available"] and c["cost"] <= facts.sun for c in cards):
        return False
    if facts.board["terrain"][row] == "pool" and (target in NATURAL_WATER or
            not facts.find(S.LILYPAD, row, col)):
        return False
    if facts.board["terrain"][row] == "roof" and not facts.find(S.FLOWERPOT, row, col):
        return False
    if target in {S.POTATOMINE, S.SPIKEWEED} and facts.board["terrain"][row] != "land":
        return False
    if "sustained" not in FLAGS[target] or ("sleep" in FLAGS[target] and not facts.night):
        return False
    if "sun" in FLAGS[seed]:
        other_income = sum(active(p) and "sun" in FLAGS[seed_of(p)] for p in facts.plants if p != old)
        return other_income >= 4 and facts.sun - facts.cost(target) >= 75
    if not active(old):
        return True
    others = {r for p in facts.plants if p != old for r in covered_rows(p)}
    if set(covered_rows(old)) - others or facts.front(row) < 290:
        return False
    # A deliberately narrow policy prior. Upgrade cards use the ordinary direct upgrade.
    return target in {S.MELONPULT, S.REPEATER} and seed in {
        S.PEASHOOTER, S.CABBAGEPULT, S.KERNELPULT, S.SCAREDYSHROOM, S.PUFFSHROOM}


def compile_plan(facts, intent):
    if intent.kind not in {"build", "wake", "upgrade", "protect", "repair", "replace", "fire"}:
        raise ValueError("Unknown plan kind")
    r, c, seed = intent.row, intent.col, S(intent.seed)
    if not valid_cell(facts.state, r, c):
        raise ValueError("Invalid plan cell")
    if intent.kind == "fire":
        if (seed != S.COBCANNON or not facts.find(seed, r, c)
                or len(intent.target) != 2 or not valid_cell(facts.state, *intent.target)):
            raise ValueError("Fire requires a cannon and a board target")
        return [Step("aim_cob", seed, r, c), Step("fire_cob", seed, *intent.target)]
    if intent.kind == "wake":
        plant = facts.find(seed, r, c)
        if not plant or "sleep" not in FLAGS[seed]:
            raise ValueError("Wake requires a nocturnal subject")
        return [Step("wake", seed, r, c)]
    steps = []

    def add(kind, what, col=c):
        steps.append(Step(kind, what, r, col))

    def ensure(what, col):
        if facts.find(what, r, col):
            return
        support = facts.support(what, r)
        if support and not facts.find(support, r, col):
            add("plant", support, col)
        add("plant", what, col)

    if intent.kind == "replace":
        if not replacement(facts, seed, r, c):
            raise ValueError("Replacement fails the reserve or coverage policy")
        add("shovel", seed_of(facts.subject(r, c)))
    if seed in UPGRADES and not facts.find(seed, r, c):
        for offset, base in enumerate(UPGRADES[seed]):
            if not valid_cell(facts.state, r, c + offset):
                raise ValueError("Upgrade footprint extends outside the lawn")
            ensure(base, c + offset)
        add("plant", seed)
    else:
        ensure(seed, c)
    if "sleep" in FLAGS[seed] and not facts.night:
        add("wake", seed)
    if intent.kind in {"protect", "repair"}:
        if seed == S.COBCANNON:
            raise ValueError("Pumpkin does not fit on a cob cannon")
        if not facts.find(S.PUMPKINSHELL, r, c):
            add("plant", S.PUMPKINSHELL)
        elif intent.kind == "repair":
            add("renew", S.PUMPKINSHELL)
    return steps


def required_cards(facts, steps):
    return [S.INSTANT_COFFEE if s.kind == "wake" else s.seed
            for s in steps if s.kind in {"wake", "plant", "renew"}
            and not (s.kind == "wake" and facts.find(s.seed, s.row, s.col)
                     and active(facts.find(s.seed, s.row, s.col)))]


def plan_requirements(state, intent):
    """Make the current card, sun and cooldown requirements inspectable."""
    facts = BoardFacts(state)
    steps = compile_plan(facts, intent)
    cards = required_cards(facts, steps)
    return dict(steps=[(s.kind, s.seed.name, s.row, s.col) for s in steps],
                cards=[s.name for s in dict.fromkeys(cards)], sun=sum(map(facts.cost, cards)),
                missing=[s.name for s in dict.fromkeys(cards) if s not in facts.cards],
                cooldown={s.name: min(c["cooldown"] for c in facts.cards[s])
                          for s in dict.fromkeys(cards) if s in facts.cards})


class Executor:
    """A plan advances only when a later public snapshot confirms its effect."""

    def __init__(self, timeout_frames=9000):
        self.timeout = timeout_frames
        self.status = "idle"
        self.intent = None
        self.events = []

    def start(self, facts, intent):
        if self.status == "running":
            raise ValueError("Cancel the running plan before replacing it")
        self.steps = compile_plan(facts, intent)
        self.intent = intent
        self.started = facts.state["battle_tick"]
        self.stage = facts.board["stage"]
        self.pending = None
        self.status = "running"
        self.events = []
        if any(seed not in facts.cards for seed in required_cards(facts, self.steps)):
            self.stop("card_missing")

    def stop(self, reason):
        self.status = reason

    def next(self, facts, mask):
        if self.status != "running":
            return None
        state = facts.state
        tick = state["battle_tick"]
        if state["terminated"] or state["phase"] != "battle" or facts.board["stage"] != self.stage:
            self.stop("phase_changed")
            return None
        if tick - self.started >= self.timeout:
            self.stop("timeout")
            return None
        while self.steps:
            step = self.steps[0]
            kind, seed, r, c = step.kind, step.seed, step.row, step.col
            plant = facts.find(seed, r, c)
            aim = state["cob_aim"]
            if kind == "fire_cob":
                cannon = facts.find(S.COBCANNON, self.intent.row, self.intent.col)
                if not cannon or (aim and aim["id"] != cannon["id"]):
                    self.stop("cannon_changed")
                    return None
            old_id, old_hp = self.pending if self.pending is not None else (None, None)
            done = ((kind == "plant" and plant and plant["type"] != S.IMITATER)
                    or (kind == "renew" and plant and old_id is not None and
                        (plant["id"] != old_id or plant["hp"] > old_hp))
                    or (kind == "wake" and plant and active(plant))
                    or (kind == "shovel" and self.pending is not None and not plant)
                    or (kind == "aim_cob" and aim and plant and aim["id"] == plant["id"])
                    or (kind == "fire_cob" and self.pending is not None and not aim and not any(
                        p["id"] == old_id and p["can_aim_cob"] for p in facts.plants)))
            if done:
                self.steps.pop(0)
                self.pending = None
                self.events.append((tick, kind, "confirmed"))
                continue
            if kind == "wake" and not plant:
                self.stop("subject_missing")
                return None
            if self.pending is not None:
                if kind == "wake" or (kind == "plant" and plant and plant["type"] == S.IMITATER):
                    return 0
                self.stop("action_unconfirmed")
                return None
            if kind == "shovel" and not replacement(facts, self.intent.seed, r, c):
                self.stop("replacement_unsafe")
                return None
            card = S.INSTANT_COFFEE if kind == "wake" else seed
            is_plant = kind in {"plant", "wake", "renew"}
            index = native(facts, mask, "plant" if is_plant else kind, r, c, card)
            if index is None:
                if kind == "wake" and facts.find(S.INSTANT_COFFEE, r, c):
                    return 0
                if is_plant and not facts.cards.get(card):
                    self.stop("card_missing")
                    return None
                if is_plant and not any(p["available"] for p in facts.cards[card]):
                    return 0
                if (kind == "aim_cob" and plant and not aim) or (kind == "fire_cob" and aim and aim["guard_ticks"] > 0):
                    return 0
                self.stop("blocked")
                return None
            self.pending = (aim["id"] if kind == "fire_cob" else plant["id"] if plant else None,
                            plant["hp"] if plant else None)
            self.events.append((tick, kind, index))
            return index
        self.stop("completed")
        return None


def tactical_constraints(state, engine_mask, mode="off", intent=None):
    """Return a separate admissibility mask and an additive preference for soft mode."""
    if mode not in {"hard", "soft", "off"}:
        raise ValueError("Unknown tactical mode")
    admissible = engine_mask.copy()
    score = np.zeros_like(engine_mask, dtype=np.float32)
    if mode == "off" or state["phase"] != "battle":
        return admissible, score
    facts = BoardFacts(state)
    by_slot = {c["slot"]: c for c in facts.board["cards"]}
    coffee = facts.cards.get(S.INSTANT_COFFEE, ())
    try:
        steps = compile_plan(facts, intent) if intent else []
        required = required_cards(facts, steps)
        planned = intent is not None and all(s in facts.cards for s in required) and sum(
            map(facts.cost, required)) <= facts.sun
    except ValueError:
        planned = False
    for index in np.flatnonzero(engine_mask):
        a = ACTIONS[index]
        cell = (a.row, a.col)
        if a.kind == "shovel":
            if not (planned and intent.kind == "replace" and cell == (intent.row, intent.col)):
                score[index] = -4
        elif a.kind == "plant":
            card = by_slot[a.slot]
            seed = seed_of(card)
            old = facts.subject(*cell) if seed == S.GLOOMSHROOM else None
            if (not facts.night and "sleep" in FLAGS[seed] and not (old and active(old))):
                followup = planned and any(s.kind == "plant" and s.seed == seed and
                                           (s.row, s.col) == cell for s in steps)
                if not followup or not coffee:
                    score[index] = -3
            if seed == S.INSTANT_COFFEE:
                score[index] = 1
    if mode == "hard":
        admissible &= score >= 0
        score.fill(0)
    return admissible, score
