"""Threat and tactical estimates from the currently observed lawn."""

from dataclasses import dataclass
from math import exp

from .pool import Seed as S
from .v6_knowledge import Zombie as Z, active, seed_of

CELL_X = tuple(80 + 80*c for c in range(9))
CELL_Y = tuple(120 + 85*r for r in range(6))
# Timings are checked by the engine probe. A decision can only observe a 50-frame interval.
COB_IMPACT = 400
COB_RELOAD = 3500
DPS = {S.REPEATER: (28, 0), S.CABBAGEPULT: (13, 3), S.MELONPULT: (35, 3),
       S.WINTERMELON: (35, 3), S.KERNELPULT: (12, 3), S.CATTAIL: (23, 2),
       S.GLOOMSHROOM: (65, 1), S.FUMESHROOM: (14, 1), S.SPIKEWEED: (20, 0),
       S.SPIKEROCK: (40, 0), S.CACTUS: (13, 0)}
SPECIAL = {Z.BUNGEE, Z.DIGGER, Z.IMP, Z.JACK, Z.ZAMBONI, Z.CATAPULT, Z.DOLPHIN,
           Z.GARGANTUAR, Z.REDEYE, Z.POGO, Z.BALLOON, Z.SNORKEL}


def hp(z):
    return sum(max(0, z[k]) for k in ("hp", "helmet_hp", "shield_hp", "flying_hp"))


def compatible(z, index):
    flags = z.get("targetable")
    if flags is not None:
        return flags[index]
    return index in {2, 4} or not z["flying_hp"]


def rect(z):
    return z.get("rect", (z["x"] + 25, z["y"], 45, 90))


def circle_hit(z, x, y, radius, shift):
    l, t, w, h = rect(z)
    l += shift
    dx = max(l - x, x - l - w, 0)
    dy = max(t - y, y - t - h, 0)
    return dx * dx + dy * dy <= radius * radius


def potential_dps(positions):
    result = [0.] * 6
    for p, seed, value, _ in positions:
        r, c = p["row"], p["col"]
        if seed == S.CATTAIL:
            for row in range(6):
                result[row] += 5
        elif seed != S.GLOOMSHROOM or c >= 4:
            result[r] += value
    return result


@dataclass(slots=True)
class Threat:
    zombie: dict
    health: int
    dps: float
    arrive: float | None
    kill: float | None
    margin: float | None
    weight: float
    direction: int
    speed: float
    important: bool
    urgent: bool
    reliable: bool

    def shift(self, frames):
        z = self.zombie
        if z["eating"] or z["type"] in {Z.CATAPULT, Z.BUNGEE}:
            return 0
        stopped = max(z["frozen_ticks"], z["buttered_ticks"])
        slowed = min(max(0, frames - stopped), z["chilled_ticks"]) if z["type"] != Z.ZAMBONI else 0
        return self.direction * self.speed * (max(0, frames - stopped) - .45 * slowed) / 100

    def describe(self):
        z = self.zombie
        return dict(id=z["id"], type=Z(z["type"]).name, row=z["row"], x=z["x"], hp=self.health,
                    dps=round(self.dps, 2), arrive=self.arrive, kill=self.kill, margin=self.margin,
                    reliable=self.reliable, important=self.important, urgent=self.urgent, phase=z["phase"],
                    eating=z["eating"], airborne=z["flying_hp"] > 0,
                    controlled=max(z["frozen_ticks"], z["buttered_ticks"]),
                    submerged=z["type"] == Z.SNORKEL and z["in_pool"] and not z["eating"])


def threats(facts, positions, urgency):
    lane_plants = [[] for _ in range(6)]
    umbrella = [(p["row"], p["col"]) for p in facts.plants if seed_of(p) == S.UMBRELLA and active(p)]
    for p in facts.plants:
        seed = seed_of(p)
        if seed in DPS or seed in {S.SUNFLOWER, S.TWINSUNFLOWER, S.COBCANNON}:
            lane_plants[p["row"]].append((p["col"], seed))
            if seed == S.COBCANNON:
                lane_plants[p["row"]].append((p["col"] + 1, seed))
    result = []
    for z in facts.enemies:
        r, x, kind = z["row"], z["x"], z["type"]
        direction = 1 if kind == Z.DIGGER and z["phase"] in {36, 37, 38} else -1
        attack = 0.
        for p, seed, value, flag in positions:
            pr, pc = p["row"], p["col"]
            px = CELL_X[pc]
            dx = x + 35 - px
            if not compatible(z, flag):
                continue
            if seed == S.CATTAIL:
                attack += value / (1 if z["flying_hp"] else 4)
            elif seed == S.GLOOMSHROOM and abs(r - pr) <= 1 and abs(dx) <= 105:
                attack += value
            elif r == pr and (
                (seed == S.FUMESHROOM and -25 <= dx <= 310)
                or (seed in {S.SPIKEWEED, S.SPIKEROCK} and abs(dx) <= 52)
                or (seed not in {S.FUMESHROOM, S.GLOOMSHROOM, S.SPIKEWEED, S.SPIKEROCK} and dx >= -28)
            ):
                attack += value
        near = [(c, seed) for c, seed in lane_plants[r] if (CELL_X[c] - (x + 30)) * direction >= -28]
        boundary = (min if direction > 0 else max)((CELL_X[c] for c, _ in near), default=-45)
        if z["flying_hp"]:
            boundary = -45
        raw_speed = abs(z.get("velocity_x", 0.)) * 100
        reliable = bool(raw_speed) and kind not in SPECIAL and not z["eating"]
        arrive = max(0, (boundary - (x + 30)) * direction) / raw_speed if reliable else None
        health = hp(z)
        kill = health / (attack + .001) if reliable else None
        margin = arrive - kill if reliable else None
        important = bool(near) and abs(x + 30 - boundary) < 135 and not z["flying_hp"]
        if kind in {Z.BUNGEE, Z.CATAPULT}:
            important = any(not any(abs(ur-r) <= 1 and abs(uc-c) <= 1 for ur, uc in umbrella)
                            for c, _ in lane_plants[r] if kind == Z.CATAPULT or abs(CELL_X[c]-x) < 100)
        if kind == Z.DIGGER and direction < 0:
            important = False
        water_bypass = ((kind == Z.DOLPHIN and z["phase"] in {51, 52, 53, 54, 55})
                        or (kind == Z.SNORKEL and z["in_pool"] and not z["eating"]))
        special_urgent = ((important and kind in {Z.ZAMBONI, Z.JACK, Z.CATAPULT, Z.IMP, Z.DIGGER})
                          or (kind in {Z.GARGANTUAR, Z.REDEYE, Z.DOLPHIN, Z.POGO, Z.SNORKEL} and
                              x < 575 and attack < max(45, health / 9))
                          or (kind == Z.BALLOON and z["flying_hp"] > 0 and x < 530 and attack < 75))
        urgent = bool((reliable and arrive <= urgency and margin < 0)
                      or special_urgent or (z["eating"] and important and attack < health / 2)
                      or (x < 250 and not z["flying_hp"] and attack < health / 3)
                      or (water_bypass and x < 465 and attack < health/5))
        weight = 1 + 2 * exp(-max(arrive if arrive is not None else 12, 0) / 10) + int(important)
        result.append(Threat(z, health, attack, arrive, kill, margin, weight, direction,
                             raw_speed, important, urgent, reliable))
    return result


def blast_damage(t, row, col, frames, mode):
    z = t.zombie
    zr = z["row"]
    if mode == S.BLOVER:
        return t.health if z["type"] == Z.BALLOON and z["flying_hp"] > 0 else 0
    if mode == S.ICESHROOM:
        return 0 if z["type"] in {Z.ZAMBONI, Z.BUNGEE} or z["frozen_ticks"] > 150 else min(300, t.health)
    shift = t.shift(frames)
    if mode == S.JALAPENO:
        hit = zr == row
    elif mode == S.SQUASH:
        hit = zr == row and compatible(z, 3) and abs(z["x"] + 35 + shift - CELL_X[col]) < 82
    elif mode == S.POTATOMINE:
        hit = (zr == row and compatible(z, 0) and
               z["x"] + 35 + shift >= CELL_X[col] - 12 and z["x"] + 35 - CELL_X[col] <= 540)
    elif mode == S.TANGLEKELP:
        hit = zr == row and not z["flying_hp"] and abs(z["x"] + 35 + shift - CELL_X[col]) < 120
    else:
        # CobCannonFire subtracts 47 pixels. The projectile lands with a net -7 offset.
        x = CELL_X[col] - (7 if mode == S.COBCANNON else 0)
        radius, lanes = (250, 3) if mode == S.DOOMSHROOM else (115, 1)
        hit = abs(zr - row) <= lanes and circle_hit(z, x, CELL_Y[row], radius, shift)
    if not hit or (mode not in {S.POTATOMINE, S.SQUASH, S.TANGLEKELP} and not compatible(z, 4)):
        return 0
    if mode == S.TANGLEKELP or (mode in {S.COBCANNON, S.CHERRYBOMB, S.DOOMSHROOM, S.JALAPENO}
                                   and z["hp"] < 1800):
        return t.health
    return min(t.health, 1800)


def scored_blast(pressure, row, col, delay, mode, incoming):
    score = 0.
    predicted = {}
    repeated = 0
    for t in pressure:
        damage = blast_damage(t, row, col, delay, mode)
        if not damage:
            continue
        ident = t.zombie["id"]
        net = min(damage, max(0, t.health - incoming.get(ident, 0)))
        if net:
            predicted[ident] = net
            score += t.weight * net
        repeated += damage - net
    return score, predicted, repeated
