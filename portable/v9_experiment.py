"""Resumable hidden V9 opening, development, mature and frozen control runs."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import partial
from itertools import product
import json
from pathlib import Path
from statistics import fmean
from time import time

from .env import DEFAULT_CONFIG
from .experiment_storage import sha256
from .pool import Seed as S
from .storage import ROOT
from .v6_knowledge import active, seed_of
from .v7_experiment import paired
from .v7_expert import Goal
from .v8_evidence import CONSUMABLES, SUN_PER_SECOND, Evidence, production
from .v8_experiment import Job as BaseJob, aggregate, apply_preset, make_expert, play, run
from .v8_verify import EXE
from .v9_expert import COBS, FUMES, GLOOMS, PROFILES, WINTERS, PERMANENT, Expert, operational

SPLITS = {
    "opening-dev": (90000000, 12, 2, (*PROFILES, "winter")),
    "opening": (90100000, 30, 2, PROFILES),
    "development": (90200000, 12, 20, PROFILES),
    "formal": (90300000, 30, 40, (*PROFILES, "winter", "expert4")),
    "mature": (90600000, 8, 20, ("expert4", "v9-cattail")),
}


@dataclass(frozen=True)
class Job(BaseJob):
    detail: bool = False

    @property
    def group(self):
        return self.profile if not self.preset_sun else f"{self.profile}-preset-{self.pressure}"


def policy(job):
    if job.profile in PROFILES:
        return Expert(job.profile, mature=bool(job.preset_sun))
    return make_expert(job)


class MatureLayout:
    goals = [Goal(r, c, seed, "preset") for seed, cells in (
        (S.WINTERMELON, WINTERS), (S.GLOOMSHROOM, GLOOMS), (S.FUMESHROOM, FUMES),
        (S.COBCANNON, COBS), (S.UMBRELLA, ((1, 3), (4, 3))),
        (S.TWINSUNFLOWER, ((0, 3), (5, 3))), (S.CATTAIL, ((2, 4), (3, 4))),
        (S.SUNFLOWER, tuple((r, c) for r in (0, 1, 4, 5) for c in (0, 3, 4, 5)
                            if (r, c) not in {(0, 3), (5, 3), (1, 3), (4, 3), (0, 4), (5, 4), (1, 4), (4, 4), (1, 5), (4, 5)}))
    ) for r, c in cells]

    @staticmethod
    def complete(facts, goal):
        return operational(facts, goal.seed, goal.cell)


def preset(engine, state, expert, pressure, sun):
    return apply_preset(engine, state, MatureLayout(), pressure, sun)


class V9Evidence(Evidence):
    def __init__(self, trace):
        super().__init__(trace)
        self.mines = {}
        self.positions = Counter()
        self.use = Counter()
        self.nonactive = {}
        self.pad_attached = set()
        self.pad_placements = set()
        self.idle = set()
        self.violations = []
        self.last = {}
        self.gates = Counter()
        self.actual_spend = Counter()
        self.final_board = []

    def observe(self, before, after, events, action, decision, dashboard):
        super().observe(before, after, events, action, decision, dashboard)
        board = after["board"]
        if before["phase"] != "battle":
            return
        tick = after["battle_tick"]
        plants = board["plant_details"]
        subjects = {(p["row"], p["col"]): p for p in plants
                    if seed_of(p) not in {S.LILYPAD, S.PUMPKINSHELL, S.INSTANT_COFFEE}}
        for p in plants:
            seed = seed_of(p)
            if seed == S.LILYPAD and (p["row"], p["col"]) in subjects:
                self.pad_attached.add(p["id"])
            if seed in PERMANENT and p["asleep"]:
                joined = self.nonactive.setdefault(p["id"], tick)
                if tick - joined >= 3000:
                    self.idle.add(p["id"])
        if action.kind == "plant":
            card = next(c for c in before["board"]["cards"] if c["slot"] == action.slot)
            seed = seed_of(card)
            if decision.get("action") == "plant":
                restricted = {S.PEASHOOTER, S.REPEATER, S.GATLINGPEA, S.TORCHWOOD}
                if seed in restricted or seed == S.MELONPULT and (action.row, action.col) not in WINTERS:
                    self.violations.append(dict(tick=tick, plant=seed.name, cell=decision.get("cell")))
            for e in events:
                if e[1] == "sun_spent":
                    self.actual_spend[seed.name] += e[8]
                if e[1] != "plant_placed":
                    continue
                self.use[seed.name] += 1
                self.positions[f"{seed.name}/{action.row + 1}/{action.col + 1}"] += 1
                if seed == S.LILYPAD:
                    self.pad_placements.add(e[2])
                if seed == S.POTATOMINE:
                    protected = [p["id"] for p in before["board"]["plant_details"]
                                 if p["row"] == action.row and seed_of(p) in PERMANENT | {S.SUNFLOWER, S.TWINSUNFLOWER}]
                    self.mines[e[2]] = dict(tick=e[0], cell=[action.row + 1, action.col + 1],
                                             target=decision.get("target"), eta_frames=decision.get("eta_frames"),
                                             arm_frames=decision.get("arm_frames"), front_col=decision.get("front_col"),
                                             protected=protected, result="still_on_board", hit_ids=[], loss_ids=[])
        for e in events:
            if e[1] == "zombie_damage" and e[10] in self.mines:
                self.mines[e[10]]["hit_ids"].append(e[2])
            if e[1] == "plant_loss":
                if e[3] == S.LILYPAD and e[9] == "upgrade":
                    self.pad_attached.add(e[2])
                if e[2] in self.mines:
                    result = "activated" if e[9] == "special" and e[2] == e[10] else e[9]
                    self.mines[e[2]].update(result=result, end_tick=e[0])
                if e[9] not in {"upgrade", "morph", "first_aid", "shovel", "natural"}:
                    for record in self.mines.values():
                        if e[2] in record["protected"] and "end_tick" not in record:
                            record["loss_ids"].append(e[2])
        counts = Counter(seed_of(p).name for p in plants if active(p))
        self.last = dict(sun=board["sun"], equivalent=round(production(plants) / SUN_PER_SECOND),
                         sunflowers=counts[S.SUNFLOWER.name], twins=counts[S.TWINSUNFLOWER.name],
                         attack={s.name: counts[s.name] for s in sorted(PERMANENT)},
                         awake_winters=counts[S.WINTERMELON.name],
                         naked_pads=[[p["row"] + 1, p["col"] + 1] for p in plants if p["type"] == S.LILYPAD and
                                     (p["row"], p["col"]) not in subjects],
                         asleep=[[seed_of(p).name, p["row"] + 1, p["col"] + 1] for p in plants
                                 if seed_of(p) in PERMANENT and p["asleep"]])
        if self.flags and self.flags[-1]["tick"] == tick:
            self.flags[-1].update(self.last)
        self.gates.update(key for key, passed in dashboard.get("cannon_gates", {}).items() if not passed)

    def result(self, frames, dropped):
        base = super().result(frames, dropped)
        for loss in base["losses"]:
            loss["row"] += 1
            loss["col"] += 1
        return dict(base, last_battle=self.last, mines=list(self.mines.values()), placement_counts=self.use,
                    placement_positions=self.positions, unexplained_pads=len(self.pad_placements - self.pad_attached),
                    idle_sleepers=len(self.idle), rule_violations=self.violations, cannon_gate_decisions=self.gates,
                    spend_by_plant=self.actual_spend, final_board=self.final_board,
                    consumable_spend=sum(self.actual_spend[s.name] for s in CONSUMABLES))

    def finish(self, state):
        self.final_board = [dict(plant=seed_of(p).name, row=p["row"] + 1, col=p["col"] + 1,
                                 asleep=p["asleep"], grounded=p["grounded"])
                            for p in state["board"]["plant_details"]]


def summarize(jobs, rows, elapsed):
    report = aggregate(jobs, rows, elapsed)
    for group, result in report["groups"].items():
        complete = [r for r in rows if r["group"] == group and r["outcome"] != "wall_limit"]
        if not complete:
            continue
        result.update(reached={str(n): sum(r["flags"] >= n for r in complete) for n in (2, 4, 6, 10, 20, 30, 40)},
                      mowers=sum(len(r["mowers"]) for r in complete),
                      mean_equivalent=fmean(r["last_battle"].get("equivalent", 0) for r in complete),
                      economy_16=sum(r["last_battle"].get("equivalent", 0) >= 16 for r in complete),
                      economy_24=sum(r["last_battle"].get("equivalent", 0) >= 24 for r in complete),
                      mean_consumable_spend=fmean(r["consumable_spend"] for r in complete),
                      mines=sum(len(r["mines"]) for r in complete),
                      mine_hits=sum(bool(m["hit_ids"]) for r in complete for m in r["mines"]),
                      unexplained_pads=sum(r["unexplained_pads"] for r in complete),
                      rule_violations=sum(len(r["rule_violations"]) for r in complete),
                      idle_sleepers=sum(r["idle_sleepers"] for r in complete))
    report["pairs"] = {f"{v}-vs-{old}": value for v, old in product(PROFILES, ("winter", "expert4"))
                       if (value := paired(rows, v, old)) is not None}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=(*SPLITS, "long"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exe", type=Path, default=EXE)
    parser.add_argument("--seconds", type=int, default=7200)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--qualifier", choices=PROFILES)
    parser.add_argument("--formal-summary", type=Path)
    parser.add_argument("--development-summary", type=Path)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 10800 or not 1 <= args.workers <= 6:
        parser.error("V9 permits at most six engines and three hours")
    policy_hash = sha256(ROOT / "portable/v9_expert.py")
    metadata = {"split": args.split, "policy_sha256": policy_hash,
                "v7_config_sha256": sha256(ROOT / "configs/v7-expert.json")}
    if args.split == "formal":
        if not args.development_summary:
            parser.error("Freeze a completed development run with --development-summary")
        dev = json.loads(args.development_summary.read_text(encoding="utf-8"))
        dev_manifest = args.development_summary.with_name("manifest.json")
        provenance = json.loads(dev_manifest.read_text(encoding="utf-8"))
        if (dev["complete"] != 24 or provenance["split"] != "development" or
                provenance["policy_sha256"] != policy_hash or provenance["engine_sha256"] != sha256(args.exe)):
            parser.error("Development results must contain all 24 games and match this policy and engine")
        metadata.update(development_sha256=sha256(args.development_summary),
                        development_manifest_sha256=sha256(dev_manifest))
    if args.split == "long":
        if not args.qualifier or not args.formal_summary:
            parser.error("Long requires a qualified V9 expert and formal summary")
        group = json.loads(args.formal_summary.read_text(encoding="utf-8"))["groups"][args.qualifier]
        if group["games"] != 30 or group["mean_flags"] < 30 or group["reach"]["20"] < .8:
            parser.error("The formal teacher gate has not passed")
        start, count, cap, profiles = 90400000, 8, 100, (args.qualifier,)
    else:
        start, count, cap, profiles = SPLITS[args.split]
    is_mature = args.split == "mature"
    conditions = ("normal", "mixed") if is_mature else ("none",)
    jobs = [Job(seed, profile, cap, trace=seed == start and cap > 2, pressure=pressure,
                preset_sun=3000 if is_mature else 0, detail=cap == 2)
            for seed, pressure, profile in product(range(start, start + count), conditions, profiles)]
    run(args.output, jobs, time() + args.seconds, args.workers, args.exe, DEFAULT_CONFIG, args.resume,
        worker=partial(play, expert_factory=policy, evidence_type=V9Evidence, preset_factory=preset),
        summary=summarize, experiment="v9-expert", metadata=metadata)


if __name__ == "__main__":
    main()
