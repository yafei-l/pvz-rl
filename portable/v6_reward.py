"""Observable battle potential and variable-duration V3 reward shaping."""

from dataclasses import dataclass, replace
from math import exp

from .pool import Seed as S
from .v3_env import PoolV3
from .v6_knowledge import FLAGS, BoardFacts, active, covered_rows, seed_of


def potential(state):
    facts = BoardFacts(state)
    lanes = [r for r, t in enumerate(facts.board["terrain"]) if t != "inactive"]
    attack = dict.fromkeys(lanes, 0.)
    economy = defense = control = synergy = 0.
    for p in facts.plants:
        if not active(p):
            continue
        s, r, c = seed_of(p), p["row"], p["col"]
        hp = max(0., min(1., p["hp"] / max(1, p["max_hp"])))
        if "sun" in FLAGS[s]:
            economy += hp * (2 if s == S.TWINSUNFLOWER else .75 if s == S.SUNSHROOM else 1)
        coverage = tuple(i for i in covered_rows(p) if i in attack)
        strength = (1.4 if s in {S.GATLINGPEA, S.WINTERMELON, S.MELONPULT, S.GLOOMSHROOM}
                    else .85 if s == S.COBCANNON else 1.)
        for lane in coverage:
            attack[lane] += hp * strength / len(coverage)
        if "protect" in FLAGS[s]:
            if s != S.PUMPKINSHELL or (subject := facts.subject(r, c)) and active(subject):
                defense += hp
                synergy += hp * (s == S.PUMPKINSHELL)
        if coverage and FLAGS[s] & {"slow", "stun"}:
            control += hp
        if s == S.TORCHWOOD and any(active(other) and other["row"] == r and other["col"] < c and
                                    seed_of(other) in {S.PEASHOOTER, S.REPEATER, S.GATLINGPEA}
                                    for other in facts.plants):
            synergy += hp
    pressure = sum(sum(min(1., max(0., (740 - z["x"]) / 640)) ** 2 *
                       (1 + min(3, (z["hp"] + z["helmet_hp"] + z["shield_hp"]) / 1200))
                       for z in facts.enemies if z["row"] == lane) for lane in lanes)
    return dict(economy=1 - exp(-economy / 7), attack=1 - exp(-sum(attack.values()) / 7),
                coverage=sum(1 - exp(-x) for x in attack.values()) / max(1, len(lanes)),
                defense=1 - exp(-defense / 6), control=1 - exp(-control / 4),
                synergy=1 - exp(-synergy / 4), pressure=1 - exp(-pressure / 5),
                mowers=sum(m["present"] for m in facts.board["mowers"]) / max(1, len(lanes)))


@dataclass(frozen=True)
class Reward:
    gamma: float = .995
    decision_frames: int = 50
    economy: float = .13
    attack: float = .19
    coverage: float = .17
    defense: float = .09
    control: float = .10
    synergy: float = .07
    pressure: float = -.23
    mowers: float = .10
    enabled: bool = True

    def value(self, parts):
        return sum(getattr(self, name) * value for name, value in parts.items()) if self.enabled else 0.

    def apply(self, original, before, after, elapsed_frames, *, terminated, truncated):
        if not 0 < self.gamma <= 1 or self.decision_frames <= 0 or elapsed_frames < 0:
            raise ValueError("Invalid shaping time or discount")
        if terminated and truncated:
            raise ValueError("A transition cannot be both terminated and truncated")
        initial = potential(before)
        future = potential(after)
        discount = self.gamma ** (elapsed_frames / self.decision_frames)
        phi_before = self.value(initial)
        phi_after = 0. if terminated else self.value(future)
        shaping = discount * phi_after - phi_before
        return dict(original=original, discount=discount, before=initial, after=future,
                    phi_before=phi_before, phi_after=phi_after, shaping=shaping, reward=original + shaping)


class ShapedPool(PoolV3):
    """Opt-in transition reward while preserving PoolV3 masks and game time."""

    def __init__(self, *, shaping=Reward(enabled=False), **kwargs):
        super().__init__(**kwargs)
        if shaping.decision_frames != self.frames:
            raise ValueError("Shaping discount interval must match the environment")
        self.shaping = shaping
        self.last_shaping = None

    def reset(self, seed=None):
        self.last_shaping = None
        return super().reset(seed)

    def step(self, index, **kwargs):
        before = self.state
        transition = super().step(index, **kwargs)
        if not self.shaping.enabled:
            return transition
        self.last_shaping = self.shaping.apply(transition.reward, before, self.state,
                                               transition.elapsed_frames, terminated=transition.terminated,
                                               truncated=transition.truncated)
        return replace(transition, reward=self.last_shaping["reward"],
                       reward_parts=(*transition.reward_parts, self.last_shaping["shaping"]))
