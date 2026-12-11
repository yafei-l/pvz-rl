"""Six teacher skills and non-blocking plans over the unchanged native mask."""

from dataclasses import dataclass, field

from .pool import Seed as S
from .v3_env import ACTIONS
from .v6_knowledge import FLAGS, UPGRADES, active, seed_of
from .v6_operations import Step, native

SKILLS = ("BUILD", "UPGRADE", "MAINTAIN", "CONSUMABLE", "ACTIVATE", "WAIT")


@dataclass(frozen=True, slots=True)
class Skill:
    name: str
    seed: S | None = None
    row: int = -1
    col: int = -1
    target: tuple = ()
    variant: str = ""

    @property
    def semantic_id(self):
        return ":".join(map(str, (self.name, self.seed.name if self.seed is not None else "-",
                                  self.row, self.col, *self.target, self.variant)))

    def describe(self):
        return dict(skill=self.name, semantic_id=self.semantic_id,
                    plant=self.seed.name if self.seed is not None else None,
                    cell=(self.row, self.col) if self.row >= 0 else None, target=self.target,
                    variant=self.variant)


def dependencies(facts, skill):
    seed, r, c = skill.seed, skill.row, skill.col
    steps = []

    def add(kind, what, col=c):
        steps.append(Step(kind, what, r, col))

    def ensure(what, col):
        if facts.find(what, r, col):
            return
        old = facts.subject(r, col)
        if old and what != S.PUMPKINSHELL:
            add("shovel", seed_of(old), col)
        support = S.LILYPAD if what == S.CATTAIL else facts.support(what, r)
        if support and not facts.find(support, r, col):
            add("plant", support, col)
        add("plant", what, col)

    current = facts.find(seed, r, c)
    if skill.variant == "renew":
        add("renew", seed)
    elif skill.variant == "wake":
        if current and current["asleep"] and not facts.find(S.INSTANT_COFFEE, r, c):
            add("coffee", seed)
    else:
        if not current:
            if seed in UPGRADES:
                for offset, base in enumerate(UPGRADES[seed]):
                    ensure(base, c + offset)
                add("plant", seed)
            else:
                ensure(seed, c)
        if "sleep" in FLAGS[seed] and not facts.night and skill.variant != "store":
            base = facts.find(S.FUMESHROOM, r, c) if seed == S.GLOOMSHROOM else None
            if not any(p and active(p) for p in (current, base)):
                add("coffee", seed)
    return steps


def card_for(step):
    return S.INSTANT_COFFEE if step.kind == "coffee" else step.seed


def costs(facts, steps):
    return sum(facts.cost(card_for(s)) for s in steps if s.kind != "shovel")


def next_native(facts, mask, step):
    return native(facts, mask, "shovel" if step.kind == "shovel" else "plant",
                  step.row, step.col, card_for(step))


@dataclass(slots=True)
class Plan:
    skill: Skill
    steps: list
    started: int
    stage: int
    pending: tuple | None = None
    status: str = "running"
    footprints: set = field(init=False)

    def __post_init__(self):
        self.footprints = {(step.row, step.col) for step in self.steps}
        if self.skill.seed == S.COBCANNON:
            self.footprints.add((self.skill.row, self.skill.col + 1))

    def observe(self, facts):
        tick = facts.state["battle_tick"]
        if self.stage != facts.board["stage"] or facts.state["phase"] != "battle":
            self.status = "phase_changed"
        elif tick - self.started > 7000:
            self.status = "timeout"
        if self.status != "running":
            return
        if self.pending is not None:
            index, prior, sent = self.pending
            step = self.steps[0]
            plant = facts.find(step.seed, step.row, step.col)
            if step.kind == "shovel":
                done = plant is None or plant["id"] != prior
            elif step.kind == "coffee":
                coffee = facts.find(S.INSTANT_COFFEE, step.row, step.col)
                done = bool(coffee or (plant and not plant["asleep"]))
            elif step.kind == "renew":
                done = plant is not None and (plant["id"], plant["hp"]) != prior and (
                    plant["id"] != prior[0] or plant["hp"] > prior[1])
            else:
                card = next((c for c in facts.board["cards"] if c["slot"] == ACTIONS[index].slot), None)
                done = bool(plant or (card and card["cooldown"] > 0 and
                                      step.seed in {S.POTATOMINE, S.SQUASH, S.TANGLEKELP, S.BLOVER}))
            if done:
                self.steps.pop(0)
                self.pending = None
            elif tick > sent:
                self.status = "unconfirmed"
        if not self.steps and self.status == "running":
            self.status = "completed"

    def submit(self, facts, index):
        step = self.steps[0]
        plant = facts.find(step.seed, step.row, step.col)
        prior = (plant["id"], plant["hp"]) if step.kind == "renew" else plant["id"] if plant else None
        self.pending = (index, prior, facts.state["battle_tick"])
