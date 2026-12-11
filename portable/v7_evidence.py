"""Bounded match evidence shared by V7 development and legacy diagnosis."""

from collections import Counter, deque
from pathlib import Path

from .pool import Seed as S
from .v3_env import ACTIONS
from .v6_knowledge import BoardFacts, active, covered_rows, seed_of

ATTACK = {S.WINTERMELON, S.MELONPULT, S.CATTAIL, S.GLOOMSHROOM, S.FUMESHROOM,
          S.COBCANNON, S.REPEATER, S.CABBAGEPULT, S.KERNELPULT, S.SPIKEROCK}
IMPORTANT = ATTACK | {S.TWINSUNFLOWER, S.PUMPKINSHELL, S.LILYPAD, S.UMBRELLA}
EMERGENCY = {S.POTATOMINE, S.SQUASH, S.CHERRYBOMB, S.JALAPENO, S.ICESHROOM,
             S.DOOMSHROOM, S.BLOVER, S.TANGLEKELP}
LEGACY_PARAMS = Path("results/groundwork-v6-20261128-expert-recheck/best-params.json")


def attack_coverage(facts):
    coverage = [0] * 6
    for p in facts.plants:
        if seed_of(p) in ATTACK - {S.COBCANNON}:
            for row in covered_rows(p):
                coverage[row] += 1
    return coverage


def spend_kind(seed, skill):
    if skill == "CONSUMABLE" or seed in EMERGENCY:
        return "emergency"
    if skill == "MAINTAIN" and seed != S.PUMPKINSHELL:
        return "repair"
    if seed in {S.SUNFLOWER, S.TWINSUNFLOWER}:
        return "economy"
    if seed in {S.PUMPKINSHELL, S.UMBRELLA}:
        return "protection"
    if seed.value >= 40 or seed == S.INSTANT_COFFEE:
        return "upgrade"
    return "attack"


class MatchEvidence:
    def __init__(self):
        self.tail = deque(maxlen=145)
        self.losses = []
        self.mowers = []
        self.flags = []
        self.choices = []
        self.spending = Counter()
        self.stage_income = Counter()
        self.stage_spending = Counter()
        self.actions = Counter()
        self.plants = Counter()
        self.strategic_income = Counter()
        self.strategic_spending = Counter()
        self.phase_entries = []
        self.max_targets = 0
        self.max_cobs = 0
        self.cob_milestones = {}
        self.last_shots = {}
        self.shot_intervals = []
        self.exclusive_events = []

    def observe(self, before, after, index, decision, expert=None):
        a = ACTIONS[index]
        b, n = before["board"], after["board"]
        tick = after["battle_tick"]
        cost = 0
        self.actions[a.kind] += 1
        if before["phase"] == "choose_cards" and a.kind == "commit_cards":
            self.choices.append(dict(stage=b["stage"], selected=before["chooser"]["selected"],
                                     preview=before["chooser"]["preview"],
                                     explanation=getattr(expert, "deck_reason", None)))
        if before["phase"] != "battle":
            return
        old_plants = {p["id"]: p for p in b["plant_details"]}
        new_plants = {p["id"]: p for p in n["plant_details"]}
        if a.kind == "plant":
            card = next(c for c in b["cards"] if c["slot"] == a.slot)
            if any(p["id"] not in old_plants and (p["row"], p["col"]) == (a.row, a.col)
                   for p in new_plants.values()):
                seed = seed_of(card)
                self.plants[seed.name] += 1
                cost = card["cost"]
                self.spending[spend_kind(seed, decision.get("skill"))] += cost
        income = max(0, n["sun"] - b["sun"] + cost)
        self.stage_income[b["stage"]] += income
        self.stage_spending[b["stage"]] += cost
        stage = decision.get("stage", "V6")
        self.strategic_income[stage] += income
        self.strategic_spending[stage] += cost
        if not self.phase_entries or self.phase_entries[-1]["stage"] != stage:
            self.phase_entries.append(dict(stage=stage, tick=before["battle_tick"], flags=b["flags"]))
        result = after.get("action")
        if result and a.kind != "wait":
            self.exclusive_events.append(dict(tick=tick, action=a.vector(), result=result))
        enemy_rows = [[] for _ in range(6)]
        for z in b["zombie_details"]:
            if not z["dying"] and not z["hypnotized"]:
                enemy_rows[z["row"]].append([z["id"], z["type"], z["x"], z["phase"]])
        for old, new in zip(b["mowers"], n["mowers"], strict=True):
            if old["present"] and (not new["present"] or new.get("state") != old.get("state")):
                if not any(event["row"] == old["row"] for event in self.mowers):
                    self.mowers.append(dict(tick=tick, row=old["row"], nearby=enemy_rows[old["row"]]))
        for ident in old_plants.keys() - new_plants.keys():
            p = old_plants[ident]
            seed = seed_of(p)
            if seed in IMPORTANT:
                intentional = a.kind in {"shovel", "plant"} and a.row == p["row"] and (
                    a.col == p["col"] or (a.kind == "plant" and p["type"] in {S.KERNELPULT, S.LILYPAD}
                                       and a.col + 1 == p["col"]))
                if not intentional:
                    self.losses.append(dict(tick=tick, plant=seed.name, row=p["row"], col=p["col"], hp=p["hp"],
                                            nearby=enemy_rows[p["row"]]))
        if a.kind == "fire_cob" and before["cob_aim"] and not after["cob_aim"]:
            ident = before["cob_aim"]["id"]
            if ident in self.last_shots:
                self.shot_intervals.append(tick - self.last_shots[ident])
            self.last_shots[ident] = tick
        cobs = sum(seed_of(p) == S.COBCANNON for p in new_plants.values())
        self.max_cobs = max(self.max_cobs, cobs)
        for goal in (4, 8):
            if cobs >= goal and goal not in self.cob_milestones:
                self.cob_milestones[goal] = dict(flags=n["flags"], tick=tick)
        formation = getattr(expert, "dashboard", {}).get("formation", {})
        self.max_targets = max(self.max_targets, formation.get("complete", 0))
        self.tail.append(dict(tick=tick, flags=n["flags"], sun=n["sun"], action=a.vector(),
                              decision=decision, enemies=enemy_rows,
                              sleeping=[[p["type"], p["row"], p["col"]] for p in n["plant_details"] if p["asleep"]],
                              aim=after["cob_aim"], cost=cost))
        if n["flags"] != b["flags"]:
            facts = BoardFacts(after)
            self.flags.append(dict(tick=tick, flags=n["flags"], sun=n["sun"], cobs=cobs, formation=formation,
                                   coverage=attack_coverage(facts), key_losses=len(self.losses),
                                   equity=sum((2 if seed_of(p) == S.TWINSUNFLOWER else 1)
                                              for p in facts.plants if active(p) and seed_of(p) in
                                              {S.SUNFLOWER, S.TWINSUNFLOWER}),
                                   mowers=len(self.mowers), income=sum(self.stage_income.values()),
                                   spending=sum(self.spending.values()), shots=self.actions["fire_cob"],
                                   emergency_spending=self.spending["emergency"]))

    def result(self):
        final_tick = self.tail[-1]["tick"] if self.tail else 0
        return dict(losses=self.losses, mowers=self.mowers, deck=self.choices, flag_snapshots=self.flags,
                    actions=dict(self.actions), plants=dict(self.plants), spending=dict(self.spending),
                    stage_income=dict(self.stage_income), stage_spending=dict(self.stage_spending),
                    strategic_income=dict(self.strategic_income), strategic_spending=dict(self.strategic_spending),
                    strategic_entries=self.phase_entries, max_targets=self.max_targets, max_cobs=self.max_cobs,
                    cob_milestones=self.cob_milestones, cob_intervals=self.shot_intervals,
                    tail=[r for r in self.tail if r["tick"] >= final_tick - 6000])
