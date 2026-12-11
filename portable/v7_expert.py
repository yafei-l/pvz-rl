"""V7-Expert Pool Endless teachers and workbench diagnostics."""

import json
from collections import Counter, deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .env import DEFAULT_EXE, ROOT
from .pool import Seed as S
from .v3_env import ACTIONS, ACTION_ID, Action, action_mask, battle_command
from .v6_knowledge import FLAGS, UPGRADES, BoardFacts, Zombie as Z, active, seed_of
from .v6_operations import native
from .v7_skills import Plan, Skill, card_for, costs, dependencies, next_native
from .v7_tactics import (CELL_X, COB_IMPACT, COB_RELOAD, DPS, blast_damage, hp,
                         potential_dps, scored_blast, threats)

EXPERT_EXE = DEFAULT_EXE.with_name("pvz-portable-v7-expert.exe")
LAND = (0, 1, 4, 5)
WATER = (2, 3)
OPENING = (S.SUNFLOWER, S.IMITATER, S.POTATOMINE, S.SQUASH, S.LILYPAD,
           S.REPEATER, S.CATTAIL, S.MELONPULT, S.PUMPKINSHELL, S.BLOVER)
FIRE_IDS = tuple(ACTION_ID[Action("fire_cob", row=r, col=c)] for r in range(6) for c in range(9))
CANCEL = ACTION_ID[Action("cancel_cursor")]


@dataclass(frozen=True, slots=True)
class Params:
    economy: int
    reserve: int
    urgency: int
    coverage: int


@dataclass(frozen=True, slots=True)
class Goal:
    row: int
    col: int
    seed: S
    role: str

    @property
    def cell(self):
        return self.row, self.col


@dataclass(slots=True)
class Candidate:
    priority: int
    score: float
    skill: Skill
    module: str
    reason: str
    index: int
    plan: Plan | None = None
    payload: dict | None = None


@lru_cache
def configuration():
    return json.loads((ROOT / "configs/v7-expert.json").read_text(encoding="utf-8"))


def parameters():
    config = configuration()
    return {"base": Params(**config["base"]),
            **{k: Params(**(config["base"] | v)) for k, v in config["contrasts"].items()}}


class Economy:
    def __init__(self):
        self.window = deque()
        self.income = self.spent = 0
        self.previous = None
        self.stage_history = []
        self.stage_totals = [0, 0]
        self.deficit = False
        self.predicted_total = 0.
        self.window_actual = self.window_spent = 0
        self.last_stage = None
        self.spending = Counter()

    def update(self, facts, reserved, last):
        tick = facts.state["battle_tick"]
        stage = facts.board["stage"]
        eq = sum((2 if seed_of(p) == S.TWINSUNFLOWER else 1) for p in facts.plants
                 if active(p) and seed_of(p) in {S.SUNFLOWER, S.TWINSUNFLOWER})
        produced = eq  # Sunflower: 25 sun per 2500 battle frames.
        if self.previous:
            prev_sun, prev_tick, prev_produced = self.previous
            if tick > prev_tick:
                step = last.get("index", 0)
                action = ACTIONS[step]
                cost = last.get("native_cost", 0)
                if action.kind == "plant" and not (facts.find(S(last["native_seed"]), action.row, action.col)
                        or any(c["slot"] == action.slot and c["cooldown"] > 0 for c in facts.board["cards"])):
                    cost = 0
                gain = max(0, facts.sun - prev_sun + cost)
                forecast = (tick - prev_tick) / 100 * prev_produced
                self.window.append((tick, gain, cost, forecast))
                self.window_actual += gain
                self.window_spent += cost
                self.predicted_total += forecast
                self.income += gain
                self.spent += cost
                self.stage_totals[0] += gain
                self.stage_totals[1] += cost
            while self.window and self.window[0][0] <= tick - 12000:
                _, gain, cost, prediction = self.window.popleft()
                self.window_actual -= gain
                self.window_spent -= cost
                self.predicted_total -= prediction
        if self.last_stage is not None and self.last_stage != stage:
            self.stage_history.append(tuple(self.stage_totals))
            self.stage_totals = [0, 0]
            self.deficit = len(self.stage_history) >= 2 and all(i < s for i, s in self.stage_history[-2:])
        self.last_stage = stage
        self.previous = (facts.sun, tick, produced)
        duration = min(tick / 100, 120)
        spending = self.window_spent / duration if duration else 0
        net = produced - spending
        free = facts.sun - reserved
        return dict(balance=facts.sun, reserved=reserved, free=free, equivalent=eq, production=produced,
                    spending_rate=spending, net_rate=net, forecast_60=free + 60 * net,
                    actual_income=self.window_actual, income_error_with_sky=self.window_actual-self.predicted_total,
                    window_seconds=duration, sample_incomplete=duration < 120, stage_deficit=self.deficit)


class Expert:
    def __init__(self, profile, params=None):
        self.profile = profile
        self.params = params or parameters()["base"]
        config = configuration()
        self.goals = tuple(Goal(r-1, c-1, S[seed], role)
                           for r, c, seed, role in config["common"] + config[profile])
        self.ice_cells = tuple((r-1, c-1) for r, c in config[
            "ice_storage" if profile == "expert4" else "ice_storage_expert8"])
        self.tactical = set((r, c-1) for terrain, rows in (("land", LAND), ("pool", WATER))
                            for r in rows for c in config["tactical_columns"][terrain])
        self.cells = {(g.row, g.col): g for g in self.goals}
        self.cob_cells = {cell for g in self.goals if g.seed == S.COBCANNON
                          for cell in (g.cell, (g.row, g.col+1))}
        self.reset()

    def reset(self):
        self.plans = []
        self.plan_events = []
        self.tactical_events = []
        self.flights = []
        self.last_fired = {}
        self.deck = ()
        self.deck_stage = None
        self.deck_reason = {}
        self.stage = "BOOTSTRAP"
        self.economy = Economy()
        self.decision = {}
        self.dashboard = {}
        self.achieved = set()
        self.recovery = set()
        self.pending_shot = None
        self.pending_consumables = []
        self.last_evidence = ()

    def complete(self, f, g):
        p = f.find(g.seed, *g.cell)
        return bool(p and active(p))

    def chooser(self, state):
        f = BoardFacts(state)
        available = set(state["chooser"]["available"])
        preview = {z for z, n in state["chooser"]["preview"] if n}
        if self.deck_stage == f.board["stage"]:
            return self.deck
        if f.board["stage"] == 1:
            groups = [(s.name, (s,)) for s in OPENING]
            groups += [("legal opening fallback", (S.CHERRYBOMB,)), ("legal opening fallback", (S.TANGLEKELP,))]
        else:
            missing = [g for g in self.goals if not self.complete(f, g)]
            count = Counter(g.role for g in missing)
            needs_slow = count["slow"] + count["pool_slow"]
            wealth = sum(2 if p["type"] == S.TWINSUNFLOWER else 1 for p in f.plants
                         if p["type"] in {S.TWINSUNFLOWER, S.SUNFLOWER})
            cats = 2 - count["anti_air"]
            groups = [("low-cost emergency", (S.SQUASH,)), ("area emergency", (S.CHERRYBOMB,))]
            if Z.BALLOON in preview and cats < 2:
                groups.append(("balloon preview", (S.BLOVER,)))
            if count["pool_slow"] or preview & {Z.DOLPHIN, Z.SNORKEL}:
                groups.append(("pool splash foundations", (S.LILYPAD,)))
            if Z.DOLPHIN in preview and count["pool_slow"]:
                groups.append(("pool rush preview", (S.TANGLEKELP,)))
            if preview & {Z.ZAMBONI, Z.REDEYE, Z.JACK}:
                groups.append(("heavy or destructive preview", (S.JALAPENO,)))
            if needs_slow:
                groups.append(("splash and slow", (S.MELONPULT, S.WINTERMELON)))
            else:
                groups.append(("restore splash if lost", (S.MELONPULT,)))
            if cats < 2:
                groups.append(("pool and anti-air", (S.LILYPAD, S.CATTAIL)))
            if wealth < min(8, self.params.economy):
                groups.append(("recover income", (S.SUNFLOWER,)))
            if preview & {Z.BUNGEE, Z.CATAPULT} and count["support"]:
                groups.append(("umbrella coverage", (S.UMBRELLA,)))
            if count["pool_front"] and f.board["stage"] in {2, 4}:
                groups.append(("establish sustained pool splash", (S.LILYPAD, S.FUMESHROOM, S.GLOOMSHROOM,
                                                                    S.INSTANT_COFFEE)))
            if count["pool_cob"] and (needs_slow <= 2 or f.sun >= 2200):
                groups.append(("pool cannon footprint", (S.LILYPAD, S.KERNELPULT, S.COBCANNON)))
            elif not count["pool_cob"] and count["land_cob"]:
                groups.append(("land cannon footprint", (S.KERNELPULT, S.COBCANNON)))
            if count["rear"] or count["pool_front"] or count["penetration"]:
                rear_group = ("rear and pool gloom", (S.FUMESHROOM, S.GLOOMSHROOM, S.INSTANT_COFFEE))
                if Z.DIGGER in preview and count["rear"] >= 2 and f.board["stage"] % 2 == 0 and count["slow"] < 4:
                    groups.insert(3, rear_group)
                else:
                    groups.append(rear_group)
            groups.append(("maintain threatened protection", (S.PUMPKINSHELL,)))
            if wealth < self.params.economy or count["economy"]:
                groups.append(("income upgrade", (S.SUNFLOWER, S.TWINSUNFLOWER)))
            if not needs_slow or sum(p["type"] == S.COBCANNON for p in f.plants) >= 2:
                groups.append(("store and wake ice", (S.ICESHROOM, S.INSTANT_COFFEE)))
                groups.append(("doom off the formation", (S.DOOMSHROOM, S.INSTANT_COFFEE)))
            if Z.ZAMBONI in preview:
                groups.append(("ice machine interception", (S.SPIKEWEED,)))
            groups.append(("immediate pool defense", (S.TANGLEKELP,)))
            groups.append(("low-cost permanent defense", (S.REPEATER,)))
        deck = []
        why = {}
        deferred = []
        for reason, combo in groups:
            add = tuple(s for s in combo if s not in deck)
            if not all(s in available for s in combo) or len(deck) + len(add) > state["chooser"]["slots"]:
                deferred.append(dict(reason=reason, combo=[s.name for s in combo]))
                continue
            for s in add:
                deck.append(s)
                why[s.name] = reason
        for s in sorted(available - set(deck) - {S.IMITATER}):
            if len(deck) >= state["chooser"]["slots"]:
                break
            deck.append(S(s))
            why[S(s).name] = "legal remaining slot"
        self.deck, self.deck_stage = tuple(deck), f.board["stage"]
        self.deck_reason = dict(cards=why, deferred=deferred, stage=f.board["stage"],
                                preview=sorted(Z(z).name for z in preview))
        return self.deck

    def choose_cards(self, state, mask):
        deck = [(s, S.SUNFLOWER if s == S.IMITATER else -1) for s in self.chooser(state)]
        selected = [tuple(c) for c in state["chooser"]["selected"]]
        if selected != deck[:len(selected)]:
            action = Action("unpick_card", seed=selected[-1][0])
        elif len(selected) == len(deck):
            action = Action("commit_cards")
        else:
            seed, imitates = deck[len(selected)]
            action = Action("pick_card", seed=seed, imitates=imitates)
        index = ACTION_ID[action]
        if not mask[index]:
            raise RuntimeError(f"Illegal V7 chooser operation: {action}")
        return index

    def studio(self, state):
        if state["phase"] == "choose_cards":
            deck = self.chooser(state)
            return {"type": "choose_cards", "cards": deck,
                    "imitates": S.SUNFLOWER if S.IMITATER in deck else None}
        if state["phase"] == "battle":
            return battle_command(state, ACTIONS[self.choose(state, action_mask(state))])
        return None

    def reserve(self, f):
        return sum(costs(f, plan.steps) for plan in self.plans)

    def plan_event(self, f, plan):
        self.plan_events.append(dict(tick=f.state["battle_tick"], id=plan.skill.semantic_id, status=plan.status,
                                     remaining=[(s.kind, s.seed.name, s.row, s.col) for s in plan.steps]))

    def refresh_plans(self, f):
        for plan in self.plans:
            plan.observe(f)
            if plan.status != "running":
                self.plan_event(f, plan)
        self.plans = [p for p in self.plans if p.status == "running"]

    def update_stage(self, f, coverage, eq, pressure):
        complete = {g for g in self.goals if self.complete(f, g)}
        self.recovery |= {g for g in self.achieved - complete if g.role not in {"support", "economy"}
                          and not f.find(g.seed, *g.cell)}
        self.recovery -= complete
        self.achieved |= complete
        if self.recovery or (self.stage in {"MATURE", "TRANSITION", "RECOVERY"} and
                             any(p.urgent and p.zombie["x"] < 200 for p in pressure)):
            self.stage = "RECOVERY"
        elif complete == set(self.goals):
            self.stage = "MATURE"
        elif sum(coverage) >= self.params.coverage and eq >= min(8, self.params.economy):
            self.stage = "TRANSITION"
        elif eq >= 4 or sum(coverage) >= 3:
            self.stage = "DEFENSE"
        else:
            self.stage = "BOOTSTRAP"
        return complete

    def can_replace(self, f, old, goal, coverage, unsafe, eq):
        r, c = old["row"], old["col"]
        seed = seed_of(old)
        if seed in {S.COBCANNON, S.IMITATER} or not active(old) or (r, c) in unsafe or f.find(S.PUMPKINSHELL, r, c):
            return False
        if seed in {S.SUNFLOWER, S.TWINSUNFLOWER}:
            return goal in {S.WINTERMELON, S.GLOOMSHROOM, S.COBCANNON, S.UMBRELLA, S.FUMESHROOM} and eq >= 7
        if seed in DPS:
            return (goal in {S.WINTERMELON, S.COBCANNON, S.GLOOMSHROOM, S.FUMESHROOM}
                    and coverage[r] - DPS[seed][0] >= 25)
        return seed == S.UMBRELLA and goal == S.WINTERMELON

    def construct(self, f, mask, g, priority, score, reason, coverage, unsafe, economy, exempt=False):
        r, c, seed = g.row, g.col, g.seed
        kind = "MAINTAIN" if g in self.recovery else "UPGRADE" if seed in UPGRADES else "BUILD"
        skill = Skill(kind, seed, r, c)
        raw = dependencies(f, skill)
        if not raw:
            return None
        footprint = {s.col for s in raw}
        if len(self.plans) == 3 or any((r, col) in p.footprints for p in self.plans for col in footprint):
            return None
        if any((r, col) in unsafe for col in footprint):
            return None
        if any(not self.can_replace(f, f.subject(r, step.col), seed, coverage, unsafe, economy["equivalent"])
               for step in raw if step.kind == "shovel"):
            return None
        if any(card_for(step) not in f.cards for step in raw if step.kind != "shovel"):
            return None
        total = costs(f, raw)
        if economy["free"] - total < (0 if exempt or priority <= 2 else self.params.reserve):
            return None
        index = next_native(f, mask, raw[0])
        if index is None:
            return None
        # A single kernel card can cool down between placements. All other dependent
        # cards must be ready soon enough to avoid an idle, exposed build footprint.
        if any(min(c["cooldown"] for c in f.cards[card_for(s)]) > 1250
               for s in raw[1:] if s.kind not in {"shovel", "coffee"}):
            return None
        plan = Plan(skill, raw, f.state["battle_tick"], f.board["stage"])
        return Candidate(priority, score, skill, "formation", reason, index, plan,
                         dict(remaining_cost=total, reserve_exception=exempt or priority <= 2))

    def strategy(self, f, mask, pressure, power, coverage, complete, economy):
        eq = economy["equivalent"]
        fronts = [1000.] * 6
        for t in pressure:
            z = t.zombie
            if not z["flying_hp"] and z["type"] not in {Z.BUNGEE, Z.DIGGER}:
                r = z["row"]
                fronts[r] = min(fronts[r], z["x"])
        unsafe = {(r,c) for r in range(6) for c in range(9) if fronts[r] < CELL_X[c] + 83}
        occupied = {cell for p in self.plans for cell in p.footprints}
        offered = []

        def propose(g, priority, score, reason, exempt=False):
            candidate = self.construct(f, mask, g, priority, score, reason, power, unsafe, economy, exempt)
            if candidate:
                offered.append(candidate)

        for p in self.plans:
            if p.pending or not p.steps:
                continue
            step = p.steps[0]
            if step.kind == "shovel" and ((step.row, step.col) in unsafe or
                    not (old := f.subject(step.row, step.col)) or
                    not self.can_replace(f, old, p.skill.seed, power, unsafe, eq)):
                p.status = "replacement_unsafe"
                continue
            if step.kind == "coffee" and not f.find(step.seed, step.row, step.col):
                p.status = "subject_missing"
                continue
            if (step.row, step.col) not in unsafe or step.kind == "coffee":
                index = next_native(f, mask, step)
                if index is not None:
                    offered.append(Candidate(3, 80, p.skill, "executor", "finish funded prerequisites", index, p))
        exposed = any(x.urgent and x.zombie["x"] < 520 and not coverage[x.zombie["row"]] for x in pressure)
        threats_by_row = Counter(t.zombie["row"] for t in pressure if not t.zombie["flying_hp"])
        cats = sum(p["type"] == S.CATTAIL for p in f.plants)
        for r in WATER:
            col = 5
            if not f.subject(r, col) and (eq >= 5 or fronts[r] < 680):
                propose(Goal(r, col, S.MELONPULT, "pool_slow"), 4,
                        68 if threats_by_row[r] else 58, "anchor sustained pool damage before the cannon build",
                        power[r] < 24 and (eq >= 5 or 240 < fronts[r] < 650))
            if (S.LILYPAD in f.cards and f.sun >= 175 and not exposed and eq >= 6 and
                    fronts[r] > CELL_X[7] + 90 and not f.find(S.LILYPAD, r, 7)):
                propose(Goal(r, 7, S.LILYPAD, "tactical support"), 7, 43,
                        "prepare a legal response cell in the pool")
        for r in sorted(LAND, key=lambda r: (power[r], fronts[r])):
            if power[r] >= 23 or not (threats_by_row[r] or eq >= 6):
                continue
            for c in (2, 5, 3, 0, 4):
                if f.subject(r, c) or (r, c) in occupied or (r, c) in self.tactical:
                    continue
                for s in (S.MELONPULT, S.REPEATER, S.CABBAGEPULT, S.KERNELPULT):
                    urgency = fronts[r] < 700 and (eq >= 3 or fronts[r] < 420)
                    if s == S.MELONPULT and eq < 5 and S.REPEATER in f.cards:
                        continue
                    propose(Goal(r, c, s, "temporary"), 4, (60 if urgency else 28) +
                            (11 if s == S.MELONPULT else 0) + (9 if c == 2 and s == S.MELONPULT else 0) +
                            (7 if c == 5 and s == S.REPEATER else 0),
                            "establish natural fire in weak land lane", urgency or (eq >= 5 and eq < 8))
        if eq < self.params.economy and (not exposed or eq < 4):
            ecells = [(r, c) for c in (3, 0, 4, 1) for r in LAND] + [(r, 5) for r in WATER]
            for rank, (r, c) in enumerate(ecells):
                if f.subject(r, c) or (r, c) in occupied or (r, c) in self.cob_cells:
                    continue
                if (r,c) in self.ice_cells or (fronts[r] < 570 and power[r] < 23):
                    continue
                propose(Goal(r, c, S.SUNFLOWER, "economy"), 4 if eq < 6 else 5,
                        (65 if eq < 3 else 42) - rank * .3, "develop safe sun production", True)
        eligible = sum(coverage) >= self.params.coverage and eq >= min(7, self.params.economy)
        allow_land_cob = all(g in complete for g in self.goals if g.role == "pool_cob") and all(coverage)
        for g in self.goals:
            if g in complete:
                continue
            r, c, seed = g.row, g.col, g.seed
            if seed == S.CATTAIL:
                if cats < 2 and (eq >= 4 or r in threats_by_row):
                    propose(g, 4, 51 - cats * 6 + (3 if threats_by_row[r] else 0),
                            "pool coverage and anti-air", eq < 7)
                continue
            if g.role == "land_cob" and (not allow_land_cob or any(
                    p.skill.seed == S.COBCANNON and p.skill.row in LAND for p in self.plans)):
                continue
            if g.role == "pool_cob" and any(p.skill.seed == S.COBCANNON for p in self.plans):
                continue
            if not eligible and g not in self.recovery and g.role not in {"support", "economy", "pool_slow"}:
                continue
            if g.role == "economy" and not f.find(S.SUNFLOWER, r, c) and eq > self.params.economy + 2:
                continue
            if g.role in {"pool_front", "penetration"} and fronts[r] < CELL_X[c] + 140:
                continue
            if any(t.urgent and t.zombie["row"] == r and t.zombie["x"] < CELL_X[c] + 175 for t in pressure):
                continue
            if economy["stage_deficit"] and economy["forecast_60"] < self.params.reserve and g.role not in {
                    "economy", "slow", "rear"} and g not in self.recovery:
                continue
            score = {"slow": 78, "pool_slow": 95, "rear": 65, "pool_cob": 68, "land_cob": 52, "support": 79,
                     "economy": 72, "penetration": 44, "pool_front": 87}[g.role]
            if g.role == "rear" and any(t.zombie["row"] == r and t.zombie["type"] == Z.DIGGER for t in pressure):
                score += 20
            propose(g, 2 if g in self.recovery else 6, score, f"formation target {g.role}")
        # Use temporary splash behind the front whenever the hand lacks a complete permanent package.
        if eq >= 8 and S.MELONPULT in f.cards:
            for r in range(6):
                if power[r] > 90:
                    continue
                for c in ((2, 3, 0, 4) if r in LAND else (5, 6)):
                    if f.subject(r, c) or ((r, c) in self.cells and self.cells[r, c].seed not in
                                           {S.WINTERMELON, S.GLOOMSHROOM}):
                        continue
                    if (r, c) in self.cob_cells or (r, c) in self.ice_cells:
                        continue
                    propose(Goal(r, c, S.MELONPULT, "temporary"), 6, 57 - power[r] / 3,
                            "reinforce persistent splash where a permanent package is unavailable")
        return offered, fronts

    def incoming(self, pressure, tick):
        incoming = {}
        for flight in self.flights:
            remaining = flight["until"] - tick
            if remaining < 0:
                continue
            targets = flight["target"]
            _, hits, _ = scored_blast(pressure, *targets, remaining, flight["seed"], {})
            for i, damage in hits.items():
                # Reserve confidently projected central hits first. Other hits retain a partial estimate.
                incoming[i] = incoming.get(i, 0) + int(.8 * damage)
        return incoming

    def record_impacts(self, f, pressure):
        tick = f.state["battle_tick"]
        projectiles = f.board.get("cob_projectiles", ())
        prev = {z["id"]: z for z in self.last_evidence}
        after = {z["id"]: z for z in f.board["zombie_details"]}
        remaining = []
        for shot in self.flights:
            if shot["seed"] == S.COBCANNON:
                r, c = shot["target"]
                projectile = next((p for p in projectiles if p["target_row"] == r and
                                  abs(p["target_x"] - (CELL_X[c] - 87)) < 3 and
                                  not any(o is not shot and o.get("projectile") == p["id"] for o in self.flights)), None)
                if not shot.get("projectile") and projectile:
                    shot["projectile"] = projectile["id"]
                if shot.get("projectile"):
                    landed = not any(p["id"] == shot["projectile"] for p in projectiles)
                else:
                    landed = tick > shot["until"] + 100
            else:
                landed = tick >= shot["until"]
            if landed:
                previous = set(shot["hits"]) & prev.keys()
                changes = {i: max(0, hp(prev[i]) - (hp(after[i]) if i in after and not after[i]["dying"] else 0))
                           for i in previous}
                self.tactical_events.append(dict(tick=tick, event="impact_window", source=shot["seed"].name,
                                                 target=shot["target"], observed_hp_drop=sum(changes.values()),
                                                 observed_hits=sum(v > 0 for v in changes.values()),
                                                 estimated_targets=len(shot["hits"]),
                                                 observed_overlap_miss=sum(v == 0 for v in changes.values()),
                                                 projectile_id=shot.get("projectile"),
                                                 attribution="overlapping_damage_possible"))
            else:
                remaining.append(shot)
        self.flights = remaining
        self.last_evidence = tuple(f.board["zombie_details"])

    def tactics(self, f, mask, pressure, power, complete, economy, fronts):
        tick = f.state["battle_tick"]
        incoming = self.incoming(pressure, tick)
        offered = []
        urgent = [t for t in pressure if t.urgent and incoming.get(t.zombie["id"], 0) < t.health * .75]
        ready = sorted((p for p in f.plants if p["can_aim_cob"]), key=lambda p: self.last_fired.get(p["id"], -1))
        aim = f.state["cob_aim"]
        if aim or ready:
            cannon = next((p for p in f.plants if aim and p["id"] == aim["id"]), None) if aim else ready[0]
            if cannon and pressure:
                index_to_skill = {}
                for i in FIRE_IDS:
                    if aim and not mask[i]:
                        continue
                    a = ACTIONS[i]
                    value, hits, repeat = scored_blast(
                        pressure, a.row, a.col, COB_IMPACT + (0 if aim else 50), S.COBCANNON, incoming)
                    index_to_skill[i] = (value, hits, repeat)
                if index_to_skill:
                    covered_halves = {flight["target"][0] >= 3 for flight in self.flights
                                      if flight["seed"] == S.COBCANNON}
                    best = max(value for value, _, _ in index_to_skill.values())
                    i = max(index_to_skill, key=lambda k: (
                        index_to_skill[k][0] - .35 * index_to_skill[k][2] +
                        (.22 * best if covered_halves and (ACTIONS[k].row >= 3) not in covered_halves
                         and index_to_skill[k][0] >= .56 * best else 0),
                        -abs(ACTIONS[k].row - (4 if ACTIONS[k].row >= 3 else 1)), -k))
                    score, hits, repeat = index_to_skill[i]
                    urgent_hit = any(t.zombie["id"] in hits for t in urgent)
                    threatening = sum(t.zombie["id"] in hits and (t.urgent or t.health >= 1300 or
                                     (t.dps < t.health / 10 and t.zombie["x"] < 670)) for t in pressure)
                    # Hold a shot while sustainable fire can clear the current group.
                    if (score >= 1400 and threatening >= 1) or (urgent_hit and score >= 280) or (
                        score >= 3200 and len(hits) >= 4
                    ):
                        a = ACTIONS[i]
                        skill = Skill("ACTIVATE", S.COBCANNON, cannon["row"], cannon["col"], (a.row, a.col))
                        index = i if aim else native(f, mask, "aim_cob", cannon["row"], cannon["col"])
                        if index is not None:
                            offered.append(Candidate(1 if urgent_hit else 3, 75 if urgent_hit else 35,
                                                     skill, "cob", "projected blast after existing damage",
                                                     index, payload=dict(cannon=cannon["id"], predicted=score,
                                                                         hits=hits, repeat=repeat)))
            if aim:
                if not offered and mask[CANCEL]:
                    skill = Skill("ACTIVATE", S.COBCANNON, variant="cancel_aim")
                    offered.append(Candidate(1, 0, skill, "cob", "release aim when no useful legal shot remains",
                                             CANCEL))
                return offered, incoming
        balloons = [t for t in pressure if t.zombie["type"] == Z.BALLOON and t.zombie["flying_hp"] > 0]
        cats = sum(p["type"] == S.CATTAIL for p in f.plants)
        occupied = {cell for p in self.plans for cell in p.footprints}

        def spell(s, r, c, priority, score, why, *, variant="", delay=0, hits=None, repeat=0):
            if (r, c) in occupied:
                return
            skill = Skill("ACTIVATE" if variant == "wake" else "CONSUMABLE", s, r, c, variant=variant)
            raw = dependencies(f, skill)
            if not raw or any(step.kind == "shovel" or card_for(step) not in f.cards for step in raw):
                return
            total = costs(f, raw)
            if len(self.plans) == 3 or total > (f.sun if priority == 1 else economy["free"] - (
                    self.params.reserve if priority > 4 else 0)):
                return
            if any(step.kind != "coffee" and step.seed in {S.LILYPAD, S.FLOWERPOT} for step in raw) and (
                    r not in WATER or c < 6 or fronts[r] < CELL_X[c] + 80 or
                    not any(card["available"] for card in f.cards[s])):
                return
            index = next_native(f, mask, raw[0])
            if index is None:
                return
            plan = Plan(skill, raw, tick, f.board["stage"])
            offered.append(Candidate(priority, score, skill, "consumables", why, index, plan,
                                     dict(delay=delay, hits=hits or {}, repeat=repeat, remaining_cost=total,
                                          reserve_exception=priority == 1)))

        if balloons and (not cats or len(balloons) >= cats * 3 or any(t.zombie["x"] < 345 for t in balloons)):
            for r in LAND:
                for c in (6, 7, 8, 0):
                    if not f.subject(r,c) and fronts[r] > CELL_X[c] + 50:
                        spell(S.BLOVER, r, c, 1, 130, "airborne load exceeds current anti-air coverage",
                              delay=50, hits={t.zombie["id"]: t.health for t in balloons})
        # Cheap early defense. A land mine is planted with at least its full 1500-frame lead.
        for t in pressure:
            z = t.zombie
            r = z["row"]
            if z["flying_hp"] > 0 or z["type"] in {Z.BUNGEE, Z.DIGGER} or incoming.get(z["id"], 0) >= t.health*.75:
                continue
            if f.board["stage"] <= 2 and r in LAND and power[r] < 23 and z["x"] < 825 and t.speed:
                mines = [p for p in f.plants if p["row"] == r and seed_of(p) == S.POTATOMINE]
                if not mines and (z["x"] > 425 or t.urgent):
                    projected = z["x"] + 35 + t.shift(1700)
                    for c in (6, 5, 4, 3, 2, 1, 0):
                        if f.subject(r,c) or not 65 <= projected - CELL_X[c] <= 205:
                            continue
                        spell(S.POTATOMINE, r, c, 1 if t.urgent else 4, 93 if t.urgent else 75,
                              "arm ahead of the first uncovered enemy", delay=1900)
                        break
            front_mine = any(p["row"] == r and p["type"] == S.POTATOMINE and
                             CELL_X[p["col"]] < z["x"] + 48 and
                             z["x"] + 35 + t.shift(p["state_ticks"]) >= CELL_X[p["col"]] - 45
                             for p in f.plants)
            if front_mine and t.health <= 1800 and z["type"] not in {Z.POLE, Z.POGO, Z.ZAMBONI}:
                continue
            if t.urgent or (power[r] < 23 and z["x"] < 540):
                for c in range(9):
                    if f.subject(r,c):
                        continue
                    for s, delay in ((S.SQUASH, 140), (S.TANGLEKELP, 100)):
                        if s not in f.cards or (s == S.TANGLEKELP and r not in WATER):
                            continue
                        if blast_damage(t, r, c, delay, s):
                            spell(s, r, c, 1, 61 + t.weight * 7 - abs(CELL_X[c] - z["x"] - 25) * .06,
                                  "intercept a lane before it loses protection", delay=delay,
                                  hits={z["id"]: min(1800, t.health)})
                if z["type"] == Z.ZAMBONI and r in LAND:
                    for c in (6, 7, 8, 5, 4):
                        index = native(f, mask, "plant", r, c, S.SPIKEWEED)
                        if index is not None and not f.subject(r,c) and 0 < z["x"] + 25 - CELL_X[c] < 140:
                            skill = Skill("BUILD", S.SPIKEWEED, r, c)
                            offered.append(Candidate(1, 111, skill, "special", "puncture an approaching ice machine",
                                                     index))
        for s, delay in ((S.CHERRYBOMB, 100), (S.JALAPENO, 100), (S.DOOMSHROOM, 250)):
            if not any(c["available"] for c in f.cards.get(s, ())) or not urgent:
                continue
            for r in range(6):
                for c in range(9):
                    if f.subject(r,c) or (r not in WATER and native(f, mask, "plant", r, c, s) is None):
                        continue
                    if s == S.DOOMSHROOM and ((r,c) not in self.tactical or not all(
                            abs(CELL_X[c]-CELL_X[g.col]) > 110 or abs(r-g.row) > 1 for g in complete)):
                        continue
                    value, hits, repeat = scored_blast(pressure, r, c, delay, s, incoming)
                    if value >= 550 and any(t.zombie["id"] in hits for t in urgent):
                        spell(s,r,c,1, min(122, 58 + value/100) - (5 if s == S.DOOMSHROOM else 0),
                              "range attack on uncovered dangerous targets", delay=delay, hits=hits, repeat=repeat)
        stored = [p for p in f.plants if seed_of(p) == S.ICESHROOM]
        ice_urgent = [t for t in urgent if t.zombie["type"] not in {Z.BUNGEE, Z.ZAMBONI} and
                      t.zombie["frozen_ticks"] < 50]
        if len(ice_urgent) >= 3 and len(ready) <= 1:
            for p in stored:
                hits = {t.zombie["id"]: min(t.health, 20) for t in ice_urgent}
                spell(S.ICESHROOM, p["row"], p["col"], 1, 92, "cover a gap in available artillery",
                      variant="wake", delay=300, hits=hits)
        if len(stored) < 2 and S.INSTANT_COFFEE in f.cards and economy["forecast_60"] > self.params.reserve + 150:
            for r, c in self.ice_cells:
                if not f.subject(r,c) and fronts[r] > CELL_X[c]+150:
                    spell(S.ICESHROOM, r, c, 7, 30, "store a dormant ice mushroom with coffee available",
                          variant="store")
        for p in f.plants:
            r, c, seed = p["row"], p["col"], seed_of(p)
            if seed not in {S.WINTERMELON, S.GLOOMSHROOM, S.CATTAIL, S.TWINSUNFLOWER, S.UMBRELLA}:
                continue
            shell = f.find(S.PUMPKINSHELL, r, c)
            near = any(t.zombie["row"] == r and t.zombie["type"] != Z.BUNGEE and not t.zombie["flying_hp"]
                       and abs(t.zombie["x"] + 30 - CELL_X[c]) < 120 for t in pressure)
            proactive = seed in {S.CATTAIL, S.GLOOMSHROOM} and r in WATER and economy["free"] >= 650
            if shell and shell["hp"] >= .4 * shell["max_hp"] or not (shell or near or proactive):
                continue
            emergency = near and (not shell or shell["hp"] < .2 * shell["max_hp"])
            if not emergency and economy["free"] < self.params.reserve + f.cost(S.PUMPKINSHELL):
                continue
            index = native(f, mask, "plant", r, c, S.PUMPKINSHELL)
            if index is not None:
                skill = Skill("MAINTAIN", S.PUMPKINSHELL, r, c, variant="renew" if shell else "")
                offered.append(Candidate(1 if emergency else 7, 68 if emergency else 20, skill,
                                         "maintenance", "protect a threatened permanent plant", index))
        return offered, incoming

    def choose(self, state, mask):
        f = BoardFacts(state)
        if state["phase"] == "choose_cards":
            self.refresh_plans(f)
            self.pending_shot = None
            self.flights.clear()
            self.economy.update(f, 0, self.decision)
            self.decision = {}
            return self.choose_cards(state, mask)
        if state["phase"] != "battle":
            return 0
        tick = state["battle_tick"]
        self.refresh_plans(f)
        positions = [(p, s, *DPS[s]) for p in f.plants if (s := seed_of(p)) in DPS and active(p)]
        power = potential_dps(positions)
        direct = {p["row"] for p, s, _, _ in positions if s not in {S.CATTAIL, S.GLOOMSHROOM, S.FUMESHROOM}}
        cats = sum(s == S.CATTAIL for _, s, _, _ in positions)
        coverage = [p >= 20 or r in WATER and cats > 0 or r in direct and p >= 12 for r, p in enumerate(power)]
        pressure = threats(f, positions, self.params.urgency)
        if self.pending_shot and not state["cob_aim"]:
            shot = self.pending_shot
            if any(p["id"] == shot["cannon"] and not p["can_aim_cob"] for p in f.plants):
                self.last_fired[shot["cannon"]] = shot["tick"]
                self.flights.append(shot)
                self.tactical_events.append(dict(shot, seed=shot["seed"].name, event="fire_confirmed"))
            self.pending_shot = None
        for shot in self.pending_consumables:
            r, c = shot["target"]
            if f.find(shot["seed"], r, c) or (shot["seed"] == S.BLOVER and any(
                    card["cooldown"] > 0 for card in f.cards.get(S.BLOVER, ()))):
                self.flights.append(shot)
        self.pending_consumables.clear()
        self.record_impacts(f, pressure)
        economy = self.economy.update(f, self.reserve(f), self.decision)
        complete = self.update_stage(f, coverage, economy["equivalent"], pressure)
        least_safe = sorted(pressure, key=lambda t: (not t.urgent, -t.weight, t.zombie["x"]))
        strategy, fronts = self.strategy(f, mask, pressure, power, coverage, complete, economy)
        tactical, incoming = self.tactics(f, mask, pressure, power, complete, economy, fronts)
        candidates = tactical if state["cob_aim"] else tactical + strategy
        if candidates:
            winner = max(candidates, key=lambda p: (-p.priority, p.score, -p.index))
        else:
            reason = ("engine allows only WAIT" if np.count_nonzero(mask) == 1 else
                      "wait for a funded plan or packet cooldown" if self.plans else
                      "hold while a projected attack is in flight" if self.flights else
                      "preserve resources for an available dependency package" if economy["free"] < self.params.reserve else
                      "urgent threat has no safe affordable response" if any(t.urgent for t in pressure) else
                      "natural fire or current board needs no legal intervention")
            winner = Candidate(8, 0, Skill("WAIT"), "arbiter", reason, 0)
        index = winner.index
        if not mask[index]:
            raise RuntimeError(f"Arbiter selected masked action {index}")
        a = ACTIONS[index]
        payload = winner.payload or {}
        if winner.plan:
            if winner.plan not in self.plans:
                if len(self.plans) == 3:
                    raise RuntimeError("Plan capacity exceeded")
                self.plans.append(winner.plan)
                self.plan_event(f, winner.plan)
            winner.plan.submit(f, index)
        if a.kind == "fire_cob":
            self.pending_shot = dict(tick=tick, cannon=payload["cannon"], target=winner.skill.target,
                                     hits=payload["hits"], predicted=payload["predicted"],
                                     repeat=payload["repeat"], seed=S.COBCANNON, until=tick+COB_IMPACT)
        if a.kind == "plant" and payload.get("delay") and winner.skill.variant != "store":
            self.pending_consumables.append(dict(seed=winner.skill.seed, target=(a.row,a.col),
                                                 hits=payload["hits"], until=tick+payload["delay"]))
        card = next((c for c in f.board["cards"] if a.kind == "plant" and c["slot"] == a.slot), None)
        self.decision = dict(winner.skill.describe(), stage=self.stage, module=winner.module,
                             reason=winner.reason, index=index, atomic=a.vector(),
                             native_cost=card["cost"] if card else 0, native_seed=int(seed_of(card)) if card else None,
                             reserve=economy["reserved"], balance=f.sun, priority=winner.priority,
                             target_role=self.cells[winner.skill.row,winner.skill.col].role
                             if (winner.skill.row,winner.skill.col) in self.cells else None,
                             threats=[t.describe() for t in least_safe[:2]], **payload)
        cobs = [p for p in f.plants if p["type"] == S.COBCANNON]
        self.dashboard = dict(stage=self.stage, flags=f.board["flags"], economy=economy,
                              formation=dict(complete=len(complete), total=len(self.goals), recovery=len(self.recovery),
                                             ready_cobs=sum(p["can_aim_cob"] for p in cobs), cobs=len(cobs)),
                              coverage=coverage, power=power, threats=[t.describe() for t in least_safe[:6]],
                              incoming=incoming, cannons=[dict(id=p["id"], cell=(p["row"],p["col"]),
                              ready=p["can_aim_cob"], state_ticks=p["state_ticks"], last_fire=self.last_fired.get(p["id"]),
                              estimated_reload=max(0, self.last_fired.get(p["id"], tick-COB_RELOAD)+COB_RELOAD-tick))
                              for p in cobs], artillery_pair_seconds=(2*COB_RELOAD/100/len(cobs) if cobs else None),
                              aim=state["cob_aim"], flights=f.board.get("cob_projectiles", ()),
                              plans=[dict(p.skill.describe(), remaining=costs(f,p.steps)) for p in self.plans],
                              decision=self.decision)
        return index

    def goal_details(self, state):
        f = BoardFacts(state)
        output = []
        for g in self.goals:
            current = f.subject(*g.cell)
            complete = self.complete(f, g)
            raw = [] if complete else dependencies(f, Skill("BUILD", g.seed, *g.cell))
            cards = {card_for(step) for step in raw if step.kind != "shovel"}
            output.append(dict(goal=g.seed.name, cell=g.cell, role=g.role, complete=complete,
                               current=seed_of(current).name if current else None,
                               hp=current["hp"] if current else None,
                               asleep=current["asleep"] if current else None,
                               remaining=costs(f, raw), cooldowns={s.name: min(
                                   (c["cooldown"] for c in f.cards.get(s, ())), default=None) for s in sorted(cards)},
                               operation_steps=[(s.kind, s.seed.name, s.row, s.col) for s in raw],
                               tactical=g.cell in self.tactical, damaged=g in self.recovery,
                               risk="enemy near footprint" if f.front(g.row) < CELL_X[g.col]+130 else "clear",
                               depends_on="four pool cannon footprints" if g.role == "land_cob" else None))
        return output
