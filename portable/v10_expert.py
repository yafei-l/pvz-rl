"""V10 construction over the frozen V9 opening and native V7 tactics."""

from dataclasses import dataclass, replace

from .pool import Seed as S
from .v3_env import ACTIONS
from .v6_knowledge import BoardFacts, Zombie as Z, active, seed_of
from .v6_operations import native
from .v7_expert import Expert as TacticalExpert, Goal, parameters
from .v7_skills import Skill, card_for, costs, dependencies, next_native
from .v7_tactics import CELL_X, COB_IMPACT, DPS, blast_damage, compatible, potential_dps, rect
from .v8_evidence import SUN_PER_SECOND, production
from .v9_expert import (CATS, COBS, FUMES, GLOOMS, LAND, NATURAL, PERMANENT, WINTERS,
                        Expert as OpeningExpert, contact, operational)

LAND_COBS = ((0, 4), (5, 4), (1, 4), (4, 4))
GROUPS = (COBS[:2], COBS[2:], LAND_COBS[:2], LAND_COBS[2:])
WATER_ECON = tuple((r, c) for c in range(4) for r in (2, 3))
UMBRELLAS = ((1, 0), (4, 0), (1, 3), (4, 3))
TWINS = ((0, 0), (5, 0), (0, 3), (5, 3))
WATER_DECK = (S.KERNELPULT, S.COBCANNON, S.LILYPAD, S.PUMPKINSHELL, S.UMBRELLA,
              S.ICESHROOM, S.INSTANT_COFFEE, S.CHERRYBOMB, S.SQUASH, S.SUNFLOWER)
LAND_DECK = (S.KERNELPULT, S.COBCANNON, S.PUMPKINSHELL, S.UMBRELLA, S.ICESHROOM,
             S.INSTANT_COFFEE, S.CHERRYBOMB, S.SQUASH, S.JALAPENO, S.PUFFSHROOM)
THRESHOLDS = {"A": (1500, 500, 4), "B": (3000, 1000, 4), "C": (4500, 1500, 6), "D": (6000, 1000, 0)}
PROFILES = ("v10-four", "v10-eight")
IMPORTANT = PERMANENT | {S.TWINSUNFLOWER, S.SUNFLOWER, S.UMBRELLA}
EXPECTED = {"upgrade", "morph", "first_aid", "shovel", "natural"}
SPECIAL = {Z.ZAMBONI, Z.CATAPULT, Z.REDEYE, Z.GARGANTUAR, Z.JACK, Z.DIGGER,
           Z.IMP, Z.DOLPHIN, Z.SNORKEL, Z.BUNGEE, Z.BALLOON}


@dataclass(frozen=True)
class Params:
    economy: str = "E0"
    timing: str = "B"
    reserve: int | None = None
    cannon: str = "P0"
    maintenance: str = "M0"
    transition_cannon: str = "P0"

    def __post_init__(self):
        if (self.economy not in ("E0", "E1") or self.timing not in THRESHOLDS
                or self.reserve not in (None, 500, 1000, 1500)
                or self.cannon not in ("P0", "P1", "V9") or self.maintenance not in ("M0", "M1")
                or self.transition_cannon not in ("P0", "V9")):
            raise ValueError(self)

    @property
    def cash(self):
        return self.reserve if self.reserve is not None else THRESHOLDS[self.timing][1]


def layout(eight):
    groups = [(S.CATTAIL, CATS), (S.WINTERMELON, WINTERS), (S.UMBRELLA, UMBRELLAS),
              (S.TWINSUNFLOWER, TWINS), (S.GLOOMSHROOM, tuple(cell for cell in GLOOMS
               if not eight or cell not in LAND_COBS)), (S.COBCANNON, COBS + (LAND_COBS if eight else ()))]
    if not eight:
        groups.append((S.FUMESHROOM, FUMES))
    return tuple(Goal(r, c, seed, "v10") for seed, cells in groups for r, c in cells)


def covered(cell, umbrellas):
    return any(abs(cell[0] - r) <= 1 and abs(cell[1] - c) <= 1 for r, c in umbrellas)


class Expert(OpeningExpert):
    def __init__(self, profile, params=Params(), mature=False):
        if profile not in PROFILES:
            raise ValueError(profile)
        self.variant = profile
        self.eight = profile == "v10-eight"
        self.params = params
        self.goals = layout(self.eight)
        self.ice_cells = ((1, 6), (4, 6)) if self.eight else ((1, 5), (4, 5))
        self.tactical = TacticalExpert("expert8" if self.eight else "expert4", parameters()["B"])
        super().__init__("v9-cattail", mature)

    def reset(self):
        super().reset()
        self.tactical.reset()
        self.prepared = self.mature
        self.deck_phase = "开局"
        self.cob_project = None
        self.temporary = None
        self.last_cob_progress = 0
        self.cob_operation = None
        self.high_since = None
        self.stall_stage = None
        self.last_stall = None
        self.stalls = []
        self.plan_events = []
        self.current_cobs = set()
        self.built_cobs = set()
        self.rebuild = set()
        self.last_losses = []
        self.ice_pending = None
        self.volley_tick = -3600
        self.volley_group = 0
        self.volley_shots = set()
        self.last_fire = {}
        self.pending_fire = None
        self.ice_car_damage = False

    @staticmethod
    def complete(facts, goal):
        return operational(facts, goal.seed, goal.cell)

    def observe_events(self, events):
        super().observe_events(events)
        for e in events:
            if self.cob_operation and (e[4], e[5]) == self.cob_operation:
                if e[1] == "plant_placed" or e[1] == "plant_loss" and e[9] == "shovel":
                    self.last_cob_progress = e[0]
                    self.stall_stage = None
                    self.last_stall = None
                    self.cob_operation = None
            if e[1] == "cob_fire":
                self.last_fire[e[2]] = e[0]
                if self.pending_fire and self.pending_fire[0] == e[2]:
                    _, row, col, cell, group = self.pending_fire
                    self.launched.append((e[0] + COB_IMPACT, row, col))
                    if group is not None:
                        if not self.volley_shots:
                            self.volley_tick = e[0]
                        self.volley_shots.add(cell)
                    self.pending_fire = None
            if e[1] != "plant_loss" or e[9] in EXPECTED or e[3] not in IMPORTANT:
                continue
            if e[11] == Z.ZAMBONI:
                self.ice_car_damage = True
            self.last_losses.append(dict(tick=e[0], plant=S(e[3]).name, row=e[4]+1, col=e[5]+1,
                                         cause=e[9], source=e[11], source_id=e[10]))
            self.last_losses = self.last_losses[-6:]

    def targets(self, f):
        water = tuple(cell for cell in COBS if not operational(f, S.COBCANNON, cell))
        if water or not self.eight:
            return water
        return tuple(cell for cell in LAND_COBS if not operational(f, S.COBCANNON, cell))

    def coverage(self, f):
        positions = [(p, seed_of(p), *DPS[seed_of(p)]) for p in f.plants
                     if active(p) and seed_of(p) in DPS]
        direct = {p["row"] for p, seed, *_ in positions if seed in {S.MELONPULT, S.WINTERMELON}}
        cats = sum(operational(f, S.CATTAIL, cell) for cell in CATS)
        return positions, [r in direct or r in (2, 3) and cats >= 2 or
                           operational(f, S.GLOOMSHROOM, (r, 1)) for r in range(6)]

    def prepare(self, f, coverage, urgent):
        if self.prepared or f.board["stage"] <= 1:
            return
        threshold, _, lanes = THRESHOLDS[self.params.timing]
        candidates = self.targets(f)
        full = min((costs(f, dependencies(f, Skill("BUILD", S.COBCANNON, *cell)))
                    for cell in candidates), default=0)
        if f.sun >= max(threshold, full + self.params.cash) and sum(coverage) >= lanes and not urgent:
            self.prepared = True
            self.plan_events.append(dict(tick=f.state["battle_tick"], stage=f.board["stage"],
                                         event="准备建炮", sun=f.sun, coverage=coverage))

    def chooser(self, state):
        f = BoardFacts(state)
        stage = f.board["stage"]
        if stage == 1 and not self.mature:
            return super().chooser(state)
        if self.deck_stage == stage:
            return self.deck
        preview = {kind: count for kind, count in state["chooser"]["preview"] if count}
        _, coverage = self.coverage(f)
        self.prepare(f, coverage, ())
        cells = self.targets(f)
        cats = sum(operational(f, S.CATTAIL, cell) for cell in CATS)
        air = Z.BALLOON in preview and cats < 2
        missing = sum(not operational(f, S.WINTERMELON, cell) for cell in WINTERS)
        # A repair uses a full firing package and only defers an existing artillery plan for one segment.
        repair = not self.mature and missing >= 5 and sum(coverage) < 4 and self.deck_phase in {"水路建炮", "陆路建炮"}
        imitate = S.ICESHROOM
        if self.prepared and cells and not repair:
            land = cells[0][0] in LAND
            deck = list(LAND_DECK if land else WATER_DECK)
            phase = "陆路建炮" if land else "水路建炮"
            if land and any(not f.find(S.LILYPAD, *cell) for cell in (*CATS, *WINTERS[-2:], *GLOOMS[-2:])):
                deck[-1] = S.LILYPAD
            if not land and production(f.plants) / SUN_PER_SECOND >= 8:
                deck[-1] = S.IMITATER
            if land and preview.get(Z.ZAMBONI, 0) >= 2 and self.ice_car_damage:
                deck[7] = S.SPIKEWEED
            if air:
                deck[-1 if deck[-1] != S.LILYPAD else 7] = S.BLOVER
        elif (self.prepared and not cells) and (self.mature or missing <= 2 and stage % 2 == 0):
            deck = [S.ICESHROOM, S.IMITATER, S.INSTANT_COFFEE, S.CHERRYBOMB, S.JALAPENO,
                    S.PUMPKINSHELL, S.UMBRELLA, S.LILYPAD, S.SQUASH, S.PUFFSHROOM]
            if air:
                deck[-1] = S.BLOVER
            if self.mature:
                deck[-2] = S.KERNELPULT
                deck[-1] = S.COBCANNON
            phase = "成熟维护"
        else:
            deck = list(NATURAL)
            phase = "关键防线修复" if repair else "自然输出建设"
            if air:
                deck[1] = S.BLOVER
            live_umbrellas = [cell for cell in UMBRELLAS if operational(f, S.UMBRELLA, cell)]
            vulnerable = any(not covered((p["row"], p["col"]), live_umbrellas) for p in f.plants
                             if active(p) and seed_of(p) in IMPORTANT)
            if vulnerable and preview.keys() & {Z.BUNGEE, Z.CATAPULT}:
                deck[1 if not air else -1] = S.UMBRELLA
        if air and not cats and S.CATTAIL not in deck and S.LILYPAD in deck and phase == "关键防线修复":
            deck[-1 if deck[-1] != S.UMBRELLA else 0] = S.CATTAIL
            if S.SUNFLOWER not in deck and S.TWINSUNFLOWER in deck:
                deck[1] = S.BLOVER
        self.deck_stage, self.deck_phase = stage, phase
        self.deck = tuple((seed, imitate if seed == S.IMITATER else -1) for seed in deck)
        self.deck_reason = dict(stage=stage, phase=phase, preview=preview, anti_air=air, prepared=self.prepared,
                                next_cannon=[x+1 for x in cells[0]] if cells else None,
                                reason="保留建炮计划，本段先修复火力" if repair else phase)
        return self.deck

    def opening(self, state, mask, f):
        chosen = super().choose(state, mask)
        if self.params.economy == "E0":
            return chosen
        pressure = self.pressure(f)
        threshold = THRESHOLDS[self.params.timing][0]
        return self.water_economy(f, mask, pressure, chosen, threshold)

    def water_economy(self, f, mask, pressure, chosen, threshold):
        if self.temporary and f.find(S.SUNFLOWER, *self.temporary):
            self.temporary = None
        safe = not any(t.urgent and not self.defended(f, t) for t in pressure)
        if not safe or not any(operational(f, S.CATTAIL, cell) for cell in CATS):
            return chosen
        if chosen and self.decision.get("plant") != S.SUNFLOWER.name:
            return chosen
        if self.project or self.prepared or f.sun >= threshold or production(f.plants) / SUN_PER_SECOND >= 16:
            if not self.temporary:
                return chosen
        cell = self.temporary or next((cell for cell in WATER_ECON if not f.subject(*cell)), None)
        if cell:
            i = self.build(f, mask, S.SUNFLOWER, cell, pressure, 200)
            if i is not None:
                self.temporary = cell
                return i
        return chosen

    def build(self, f, mask, seed, cell, pressure, reserve, *, variant="", replacements=()):
        steps = dependencies(f, Skill("BUILD", seed, *cell, variant=variant))
        if not steps or not self.safe_package(f, steps, cell, seed, pressure, replacements):
            return None
        fee = costs(f, steps)
        if fee + reserve > f.sun or any(card_for(s) not in f.cards for s in steps if s.kind != "shovel"):
            return None
        # Never clear a cell while the replacement packet is still cooling.
        first = next((s for s in steps if s.kind != "shovel"), None)
        if steps[0].kind == "shovel" and first and all(card["cooldown"] for card in f.cards[card_for(first)]):
            return None
        i = next_native(f, mask, steps[0])
        if i is not None:
            return self.emit(i, "安全建设" if seed != S.COBCANNON else "推进单门玉米炮",
                             plant=steps[0].seed.name, target=seed.name, remaining_cost=fee, reserve=reserve,
                             project_cell=[x+1 for x in cell])
        return None

    def safe_package(self, f, steps, cell, seed, pressure, replacements):
        cells = (cell, (cell[0], cell[1]+1)) if seed == S.COBCANNON else (cell,)
        if any(self.unsafe(*location, pressure) for location in cells):
            return False
        for step in steps:
            if step.kind != "shovel":
                continue
            if step.seed not in replacements:
                return False
            if seed == S.COBCANNON and step.seed in DPS and not (
                    operational(f, S.WINTERMELON, (cell[0], 2))
                    and sum(operational(f, S.COBCANNON, q) for q in COBS) == 4):
                return False
        return True

    def cannon_status(self, f, cell, pressure, urgent):
        steps = dependencies(f, Skill("BUILD", S.COBCANNON, *cell))
        r, c = cell
        cards = {card_for(s) for s in steps if s.kind != "shovel"}
        missing = sorted(s.name for s in cards - f.cards.keys())
        cooldown = {s.name: min(card["cooldown"] for card in f.cards[s]) for s in cards if s in f.cards}
        fee = costs(f, steps)
        conflicts = [t for t in pressure if t.zombie["row"] == r and any(
                     self.unsafe(r, q, [t]) for q in (c, c+1)) or t.zombie["type"] == Z.JACK and any(
                     self.unsafe(r, q, [t]) for q in (c, c+1))]
        base = self.safe_package(f, steps, cell, S.COBCANNON, pressure, self.cob_replace)
        reason = ("缺少完整建炮卡组" if missing else "建炮费用及应急储备不足" if f.sun < fee + self.params.cash
                  else "炮位附近有威胁" if conflicts else "炮位占用或防守不可替换" if not base
                  else "等待卡片冷却" if any(cooldown.values()) else "紧急防守优先" if urgent
                  else "可尝试原生建造动作")
        return dict(cell=[r+1, c+1], missing=missing, cooldown=cooldown, fee=fee, reserve=self.params.cash,
                    occupants=[seed_of(p).name if (p := f.subject(r, q)) else None for q in (c, c+1)],
                    enemies=[t.describe() for t in (conflicts or urgent)[:4]], reason=reason,
                    last_progress=self.last_cob_progress)

    cob_replace = (S.SUNFLOWER, S.TWINSUNFLOWER, S.FUMESHROOM, S.GLOOMSHROOM, S.ICESHROOM)

    def artillery(self, f, mask, pressure, positions, urgent):
        aim = f.state["cob_aim"]
        tick = f.state["battle_tick"]
        mature_eight = self.eight and self.current_cobs.issuperset((*COBS, *LAND_COBS))
        cannon = self.params.transition_cannon if self.eight and not self.built_cobs.issuperset(COBS) else self.params.cannon
        if cannon == "V9":
            return self.cannon(f, mask, self.expected_incoming(f, [t for t in pressure if not self.defended(f, t)]))
        ready = [p for p in f.plants if p["can_aim_cob"]]
        if not aim and (not ready or not pressure):
            return None
        if cannon == "P1":
            n = 4 if mature_eight or self.built_cobs.issuperset((*COBS, *LAND_COBS)) else 2
            interval = 3600 // n
            if self.volley_group >= n:
                self.volley_group, self.volley_shots = 0, set()
            if len(self.volley_shots) >= 2 or self.volley_shots and tick-self.volley_tick >= interval:
                self.volley_group = (self.volley_group + 1) % n
                self.volley_shots.clear()
            regular_ready = [p for p in ready if (p["row"], p["col"]) in GROUPS[self.volley_group]
                             and (p["row"], p["col"]) not in self.volley_shots]
            if not aim and not urgent and not self.volley_shots and tick-self.volley_tick < interval:
                return None
            if not urgent and (not aim or any(p["id"] == aim["id"] and
                    (p["row"], p["col"]) in GROUPS[self.volley_group] for p in f.plants)):
                options = regular_ready or sorted(ready, key=lambda p: self.last_fire.get(p["id"], -1))
                if aim:
                    options = [p for p in f.plants if p["id"] == aim["id"]]
                targets = self.expected_incoming(f, pressure)
                for p in options:
                    cell = p["row"], p["col"]
                    row = 1 if cell[0] in (0, 1, 2) else 4
                    choices = [(col, sum(blast_damage(t, row, col, COB_IMPACT+(0 if aim else 50),
                                S.COBCANNON) for t in targets)) for col in (7, 6, 8)]
                    col, value = max(choices, key=lambda q: q[1])
                    if not value:
                        continue
                    i = native(f, mask, "fire_cob", row, col) if aim else native(f, mask, "aim_cob", *cell)
                    if i is not None:
                        if aim:
                            self.pending_fire = (p["id"], row, col, cell, self.volley_group)
                        return self.emit(i, "双炮组实际命中目标", cannon=p["id"], group=self.volley_group,
                                         target_cell=[row+1, col+1])
                if not aim and regular_ready:
                    return None
        tactic = self.tactical
        tactic.last_fired = self.last_fire
        tactic.flights = [dict(seed=S.COBCANNON, target=(row, col), until=end)
                          for end, row, col in self.launched if end > tick]
        for p in f.board["cob_projectiles"]:
            col = min(range(9), key=lambda c: abs(p["target_x"] - (CELL_X[c]-87)))
            target = (p["target_row"], col)
            if not any(s["target"] == target for s in tactic.flights):
                tactic.flights.append(dict(seed=S.COBCANNON, target=target,
                                            until=tick+max(0, COB_IMPACT-p["age"])))
        candidates, _ = tactic.tactics(f, mask, pressure, potential_dps(positions), (), {"free": 0, "forecast_60": 0},
                                       [min((t.zombie["x"] for t in pressure if t.zombie["row"] == r),
                                            default=1000) for r in range(6)])
        shot = max((c for c in candidates if c.skill.seed == S.COBCANNON), default=None,
                   key=lambda c: (-c.priority, c.score))
        if shot:
            payload = shot.payload or {}
            if ACTIONS[shot.index].kind == "fire_cob":
                cell = shot.skill.row, shot.skill.col
                self.pending_fire = (payload["cannon"], *shot.skill.target, cell, None)
                if cannon == "P1":
                    groups = GROUPS[:n]
                    group = next((i for i, cells in enumerate(groups) if cell in cells), self.volley_group)
                    self.volley_group, self.volley_shots = group, set()
                    self.pending_fire = (payload["cannon"], *shot.skill.target, cell, group)
            return self.emit(shot.index, shot.reason, **payload)
        return None

    def protect_v10(self, f, mask, pressure):
        if self.params.maintenance == "M1":
            return self.protect(f, mask, pressure)
        for p in f.plants:
            r, c, seed = p["row"], p["col"], seed_of(p)
            if seed not in {S.WINTERMELON, S.GLOOMSHROOM, S.CATTAIL, S.TWINSUNFLOWER, S.UMBRELLA}:
                continue
            shell = f.find(S.PUMPKINSHELL, r, c)
            near = any(t.zombie["row"] == r and t.zombie["type"] not in
                       {Z.BUNGEE, Z.ZAMBONI, Z.GARGANTUAR, Z.REDEYE, Z.JACK} and not t.zombie["flying_hp"]
                       and abs(t.zombie["x"]+30-CELL_X[c]) < 120 for t in pressure)
            proactive = seed in {S.CATTAIL, S.GLOOMSHROOM} and r in (2, 3) and f.sun >= 650
            if shell and shell["hp"] >= .4*shell["max_hp"] or not (shell or near or proactive):
                continue
            low = shell and shell["hp"] < .2*shell["max_hp"]
            if not (near and (not shell or low)) and f.sun < 200 + f.cost(S.PUMPKINSHELL):
                continue
            i = native(f, mask, "plant", r, c, S.PUMPKINSHELL)
            if i is not None:
                return self.emit(i, "原生南瓜保护或续罩", plant=S.PUMPKINSHELL.name)
        return None

    def intercept(self, f, mask, urgent, targets, pressure):
        ice = [t for t in urgent if blast_damage(t, 0, 0, 350, S.ICESHROOM) and t.zombie["frozen_ticks"] < 50]
        if urgent:
            for t in urgent:
                z = t.zombie
                s, r = Z(z["type"]), z["row"]
                if s == Z.BALLOON:
                    for row in LAND:
                        for c in (8, 7, 0, 6):
                            if (i := native(f, mask, "plant", row, c, S.BLOVER)) is not None:
                                return self.emit(i, "三叶草反制飞行气球", plant=S.BLOVER.name, zombie=z["id"])
                if s == Z.ZAMBONI:
                    important = [p["col"] + (p["type"] == S.COBCANNON) for p in f.plants
                                 if p["row"] == r and seed_of(p) in IMPORTANT]
                    for c in (6, 7, 8, 5, 4, 3):
                        if c <= max(important, default=2) or not 0 < z["x"]+25-CELL_X[c] < 140:
                            continue
                        for seed in (S.SPIKEROCK, S.SPIKEWEED):
                            if (i := native(f, mask, "plant", r, c, seed)) is not None:
                                return self.emit(i, "在重要植物前刺破冰车", plant=seed.name, zombie=z["id"])
                if s in {Z.ZAMBONI, Z.REDEYE, Z.GARGANTUAR, Z.JACK}:
                    for c in range(8, -1, -1):
                        if (i := native(f, mask, "plant", r, c, S.JALAPENO)) is not None:
                            return self.emit(i, "同路辣椒阻止关键植物损失", plant=S.JALAPENO.name, zombie=z["id"])
                if s in {Z.REDEYE, Z.GARGANTUAR} and not z["eating"]:
                    for c in range(8, 0, -1):
                        if self.cob_project and self.cob_project[0] == r and c in (
                                self.cob_project[1], self.cob_project[1]+1):
                            continue
                        eta = contact(t, c)
                        if eta is not None and -70 <= eta <= 325 and any(
                                p["row"] == r and p["col"] < c and seed_of(p) in IMPORTANT for p in f.plants):
                            if (i := native(f, mask, "plant", r, c, S.PUFFSHROOM)) is not None:
                                return self.emit(i, "在巨人实际路径使用垫材", plant=S.PUFFSHROOM.name, zombie=z["id"])
            for response in (lambda: self.squash(f, mask, urgent), lambda: self.blast(f, mask, targets)):
                if (i := response()) is not None:
                    return i
        if self.ice_pending:
            p = f.subject(*self.ice_pending)
            if p and seed_of(p) == S.ICESHROOM and p["asleep"]:
                if (i := native(f, mask, "plant", *self.ice_pending, S.INSTANT_COFFEE)) is not None:
                    return self.emit(i, "完成紧急寒冰菇唤醒", plant=S.INSTANT_COFFEE.name)
            else:
                self.ice_pending = None
        if len(ice) >= 2 or any(t.zombie["type"] == Z.JACK for t in ice):
            for p in f.plants:
                if seed_of(p) == S.ICESHROOM and p["asleep"]:
                    if (i := native(f, mask, "plant", p["row"], p["col"], S.INSTANT_COFFEE)) is not None:
                        return self.emit(i, "对未覆盖的当前威胁唤醒存冰", plant=S.INSTANT_COFFEE.name)
            if any(c["available"] for c in f.cards.get(S.INSTANT_COFFEE, ())):
                for cell in (*self.ice_cells, (0, 7), (5, 7), (1, 8), (4, 8)):
                    if not f.subject(*cell) and not self.unsafe(*cell, pressure) and f.sun >= (
                            f.cost(S.ICESHROOM) + f.cost(S.INSTANT_COFFEE)):
                        i = native(f, mask, "plant", *cell, S.ICESHROOM)
                        if i is not None:
                            self.ice_pending = cell
                            return self.emit(i, "安排两次原生操作完成紧急冰冻", plant=S.ICESHROOM.name)
        return None

    def choose(self, state, mask):
        if state["phase"] == "choose_cards":
            self.ice_pending = None
            return self.select_cards(state, mask)
        if state["phase"] != "battle":
            return 0
        f = BoardFacts(state)
        stage = f.board["stage"]
        tick = state["battle_tick"]
        if stage == 1 and not self.mature:
            return self.opening(state, mask, f)
        positions, coverage = self.coverage(f)
        pressure = self.pressure(f)
        # Income and construction decisions use confirmed board changes.
        present = {(p["row"], p["col"]) for p in f.plants if p["type"] == S.COBCANNON and p["grounded"]}
        newly_built = present - self.current_cobs
        if newly_built and self.current_cobs or newly_built and not self.mature:
            self.plan_events.extend(dict(tick=tick, stage=stage, event="炮身建成", cell=[r+1,c+1])
                                    for r, c in sorted(newly_built))
        self.rebuild.update(self.current_cobs-present)
        self.rebuild.difference_update(present)
        self.built_cobs.update(present)
        self.current_cobs = present
        if self.cob_project in present:
            self.cob_project = None
        cells = self.targets(f)
        if self.rebuild:
            cells = tuple(cell for cell in cells if cell in self.rebuild) or cells
        if self.cob_project and self.cob_project not in cells:
            self.cob_project = None
        candidates = (self.cob_project,) if self.cob_project else cells
        umbrellas = [cell for cell in UMBRELLAS if operational(f, S.UMBRELLA, cell)]
        shots_at = {}
        for t in pressure:
            z = t.zombie
            if z["type"] != Z.CATAPULT or z["x"] > 650:
                continue
            r = z["row"]
            cell = next(((r,c) for c in range(9) if z["x"] >= CELL_X[c]+80 and f.subject(r,c)), None)
            if cell is not None and not covered(cell, umbrellas):
                shots_at[z["id"]] = cell
        pressure = [replace(t, urgent=t.zombie["id"] in shots_at) if t.zombie["type"] == Z.CATAPULT else t
                    for t in pressure]
        targets = self.expected_incoming(f, [t for t in pressure if not self.defended(f, t)])
        urgent = [t for t in targets if t.urgent]
        self.prepare(f, coverage, urgent)
        eq = round(production(f.plants)/SUN_PER_SECOND, 2)
        phase = ("MATURE" if not cells else "LAND_COBS" if self.prepared and cells[0][0] in LAND else
                 "WATER_COBS" if self.prepared else "NATURAL")
        complete = sum(self.complete(f, goal) for goal in self.goals)
        self.dashboard = dict(stage=phase, flags=f.board["flags"], coverage=coverage,
                              economy=dict(equivalent=eq, sun=f.sun),
                              formation=dict(complete=complete, total=len(self.goals), cobs=len(present),
                                             ready_cobs=sum(p["can_aim_cob"] for p in f.plants)),
                              next_cannon=[x+1 for x in candidates[0]] if candidates else None,
                              deck_phase=self.deck_phase, losses=self.last_losses, flights=f.board["cob_projectiles"],
                              catapult_targets=shots_at)
        if f.sun < 8000 or not candidates:
            self.high_since = None
            self.stall_stage = None
        elif self.high_since is None:
            self.high_since = tick
        if candidates and (self.prepared or self.high_since is not None):
            status = self.cannon_status(f, candidates[0], targets, urgent)
            self.dashboard["construction"] = status
            if self.high_since is not None and tick-max(self.high_since, self.last_cob_progress) >= 3000:
                if self.last_stall is None or tick-self.last_stall >= 3000:
                    self.stall_stage = stage if self.stall_stage is None else self.stall_stage
                    self.stalls.append(dict(tick=tick, stage=stage, consecutive_segments=stage-self.stall_stage,
                                            **status))
                    self.last_stall = tick
        fire = self.artillery(f, mask, pressure, positions, urgent)
        if fire is not None:
            return fire
        if state["cob_aim"]:
            return self.emit(0, "等待原生合法发射或取消")
        i = self.intercept(f, mask, urgent, targets, pressure)
        if i is not None:
            return i
        i = self.protect_v10(f, mask, targets if f.sun < 8000 else urgent)
        if i is not None:
            return i
        if urgent:
            threatened = {t.zombie["row"] for t in urgent if t.zombie["type"] in {Z.DIGGER, Z.IMP}}
            for r in threatened & set(LAND):
                if (i := self.build(f, mask, S.GLOOMSHROOM, (r, 1), targets, 0,
                                    replacements=self.cob_replace)) is not None:
                    return i
        if self.prepared and not urgent:
            for cell in candidates:
                if cell[0] in LAND and not all(q in present for q in COBS):
                    break
                i = self.build(f, mask, S.COBCANNON, cell, targets, self.params.cash,
                               replacements=self.cob_replace)
                if i is not None:
                    self.cob_project = cell
                    self.cob_operation = ACTIONS[i].row, ACTIONS[i].col
                    self.plan_events.append({**self.decision, "tick": tick, "segment": stage, "event": "建炮操作"})
                    return i
        for t in targets:
            if t.zombie["type"] in {Z.CATAPULT, Z.BUNGEE}:
                for cell in UMBRELLAS:
                    target = shots_at.get(t.zombie["id"], (t.zombie["row"], cell[1]))
                    if not f.find(S.UMBRELLA, *cell) and covered(target, (cell,)):
                        if (i := self.build(f, mask, S.UMBRELLA, cell, targets, 100,
                                            replacements=self.cob_replace)) is not None:
                            return i
        if self.project:
            if operational(f, self.project[0], self.project[1:]) or not dependencies(f, Skill("BUILD", *self.project)):
                self.project = None
            elif (i := self.build(f, mask, self.project[0], self.project[1:], targets, 150,
                                  replacements=self.cob_replace)) is not None:
                return i
        if self.temporary:
            if f.find(S.SUNFLOWER, *self.temporary):
                self.temporary = None
            elif not self.prepared and (i := self.build(f, mask, S.SUNFLOWER, self.temporary, targets, 200)) is not None:
                return i
            elif self.prepared:
                self.temporary = None
        if not urgent:
            goals = [(S.CATTAIL, CATS), (S.WINTERMELON, WINTERS), (S.UMBRELLA, UMBRELLAS),
                     (S.GLOOMSHROOM, tuple(cell for cell in GLOOMS if cell not in LAND_COBS)),
                     (S.TWINSUNFLOWER, TWINS)]
            if not self.eight and not cells:
                goals += [(S.GLOOMSHROOM, GLOOMS[4:6]), (S.FUMESHROOM, FUMES)]
            for seed, locations in goals:
                for cell in locations:
                    if operational(f, seed, cell):
                        continue
                    if self.project and self.project[0] in {S.GLOOMSHROOM, S.FUMESHROOM} and seed in (
                            S.GLOOMSHROOM, S.FUMESHROOM):
                        continue
                    if self.cob_project and cell[0] == self.cob_project[0] and cell[1] in (
                            self.cob_project[1], self.cob_project[1]+1):
                        continue
                    if (i := self.build(f, mask, seed, cell, targets, 200, replacements=self.cob_replace)) is not None:
                        if seed in {S.GLOOMSHROOM, S.FUMESHROOM}:
                            self.project = (seed, *cell)
                        return i
            if self.params.economy == "E1" and f.sun < 8000:
                i = self.water_economy(f, mask, targets, 0, THRESHOLDS[self.params.timing][0])
                if i:
                    return i
            if S.INSTANT_COFFEE in f.cards:
                for cell in self.ice_cells:
                    if not f.subject(*cell) and (i := self.build(f, mask, S.ICESHROOM, cell, targets, 250,
                                                                 variant="store")) is not None:
                        return i
            if not self.prepared and f.sun < 8000:
                i = self.economy(f, mask, targets, 200, eq)
                if i is not None:
                    return i
        status = self.dashboard.get("construction", {})
        return self.emit(0, status.get("reason", "暂时没有可行的紧急反制" if urgent else
                         "等待安全位置、卡片或阳光"), threats=[t.describe() for t in urgent[:4]])
