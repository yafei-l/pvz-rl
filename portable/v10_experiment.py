"""V10 paired and resumable rule-only experiment batches."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import partial
from itertools import product
import json
from pathlib import Path
from statistics import fmean
from time import time

from .env import DEFAULT_CONFIG, DEFAULT_EXE
from .experiment_storage import sha256
from .pool import Seed as S
from .storage import ROOT
from .v7_experiment import paired
from .v8_experiment import aggregate, make_expert, play, run
from .v9_experiment import Job as BaseJob, V9Evidence
from .v9_expert import Expert as V9Expert
from .v10_expert import Expert, Params, PROFILES, SPECIAL, THRESHOLDS, WATER_ECON, covered

EXE = DEFAULT_EXE.with_name("pvz-portable-v10.exe")
CONFIG = ROOT / "configs/v10-expert.json"
SPLITS = ("opening", "economy", "mature-four", "maintenance", "mature-eight", "timing",
          "validation", "reserve", "development", "formal", "long")


@dataclass(frozen=True)
class Job(BaseJob):
    label: str = ""
    params: Params = Params()

    @property
    def group(self):
        return self.label or self.profile


def factory(job):
    if job.profile in PROFILES:
        return Expert(job.profile, job.params, bool(job.preset_sun))
    return V9Expert(job.profile) if job.profile.startswith("v9") else make_expert(job)


class Evidence(V9Evidence):
    def __init__(self, trace):
        super().__init__(trace)
        self.cannon_steps = Counter()
        self.water_economy = Counter()
        self.special_losses = []
        self.baskets = Counter()
        self.shots = []
        self.cob_hits = Counter()
        self.first_formation = {}
        self.coverage_gaps = set()

    def observe(self, before, after, events, action, decision, dashboard):
        super().observe(before, after, events, action, decision, dashboard)
        board = after["board"]
        plants = board["plant_details"]
        cobs = sum(p["type"] == S.COBCANNON and p["grounded"] for p in plants)
        for n in (4, 8):
            if cobs >= n:
                self.first_formation.setdefault(n, dict(tick=after["battle_tick"], flags=board["flags"]))
        for e in events:
            if e[1] == "cob_fire":
                self.shots.append(dict(tick=e[0], id=e[2], cell=[e[4]+1, e[5]+1], target_pixels=e[6:8]))
            if e[1] == "zombie_damage" and e[11] == S.COBCANNON and e[12]:
                self.cob_hits[e[12]] += 1
            if e[1] == "plant_placed":
                if decision.get("target") == "COBCANNON":
                    key = ",".join(map(str, decision["project_cell"]))
                    self.cannon_steps[key] += e[8]
                if (e[4], e[5]) in WATER_ECON and decision.get("target") == "SUNFLOWER":
                    self.water_economy[S(e[3]).name] += e[8]
            if e[9] == "catapult" and e[1] == "plant_damage":
                self.baskets[f"{e[10]}/{S(e[3]).name}/{e[4]+1}/{e[5]+1}"] += e[8]
            if e[1] == "plant_loss" and e[11] in SPECIAL:
                self.special_losses.append(dict(tick=e[0], plant=S(e[3]).name, cell=[e[4]+1,e[5]+1],
                                                cause=e[9], source_type=e[11], source_id=e[10]))
        if events or not self.coverage_gaps:
            umbrellas = {(p["row"], p["col"]) for p in plants if p["type"] == S.UMBRELLA and p["grounded"]}
            if umbrellas:
                self.coverage_gaps.update((S(p["type"]).name, p["row"]+1, p["col"]+1) for p in plants
                                          if p["type"] in (S.COBCANNON, S.CATTAIL, S.WINTERMELON, S.GLOOMSHROOM,
                                                           S.TWINSUNFLOWER, S.SUNFLOWER)
                                          and not covered((p["row"], p["col"]), umbrellas))

    def result(self, frames, dropped):
        result = super().result(frames, dropped)
        ticks = [s["tick"] for s in self.shots]
        return dict(result, cannon_steps=self.cannon_steps, temporary_water_economy=self.water_economy,
                    formation_milestones=self.first_formation, special_losses=self.special_losses,
                    confirmed_shots=self.shots, projectile_hits=self.cob_hits, shot_intervals=[
                        b-a for a, b in zip(ticks, ticks[1:])], umbrella_uncovered_observed=sorted(self.coverage_gaps),
                    basketball_damage=self.baskets)


def worker(job, deadline, exe, config):
    def make(j):
        nonlocal expert
        expert = factory(j)
        return expert

    expert = None
    row = play(job, deadline, exe, config, expert_factory=make, evidence_type=Evidence)
    row["construction_stalls"] = getattr(expert, "stalls", [])
    return row


def summarize(jobs, rows, elapsed):
    report = aggregate(jobs, rows, elapsed)
    for group, data in report["groups"].items():
        games = [r for r in rows if r["group"] == group and r["outcome"] != "wall_limit"]
        if not games:
            continue
        n = len(games)
        first = [r["cob_milestones"]["1" if "1" in r["cob_milestones"] else 1] for r in games if r["max_cobs"]]
        losses = Counter(loss["seed"] for r in games for loss in r["losses"])
        formation = sum(r["max_cobs"] >= 8 for r in games)
        data.update(reached={flag: sum(r["flags"] >= flag for r in games)/n
                             for flag in (2,4,6,8,10,20,30,40,50,80,100,200)},
                    first_cannon=len(first)/n, first_cannon_mean_tick=fmean(m["tick"] for m in first) if first else None,
                    first_cannon_mean_flag=fmean(m["flags"] for m in first) if first else None,
                    two_cannon=sum(r["max_cobs"] >= 2 for r in games)/n,
                    four_cannon=sum(r["max_cobs"] >= 4 for r in games)/n, eight_cannon=formation/n,
                    losses=losses, special_losses=sum(len(r["special_losses"]) for r in games),
                    mowers=sum(len(r["mowers"]) for r in games), cannons_fired=sum(len(r["confirmed_shots"]) for r in games),
                    tracked_cob_hits=sum(r["event_counts"].get("cob_hit", 0) for r in games),
                    actual_cob_damage=sum(r["damage"].get("cob_hp_removed",0) for r in games),
                    mean_final_equivalent=fmean(r["last_battle"].get("equivalent",0) for r in games),
                    mean_water_econ_spend=fmean(sum(r["temporary_water_economy"].values()) for r in games),
                    mean_cannon_spend=fmean(sum(r["cannon_steps"].values()) for r in games),
                    mean_net=fmean(r["credits"].get("actual",0)-sum(r["spending"].values()) for r in games),
                    stalls=sum(len(r["construction_stalls"]) for r in games),
                    two_segment_stalls=sum(any(s["consecutive_segments"] >= 2 for s in r["construction_stalls"])
                                           for r in games))
    groups = list(report["groups"])
    report["pairs"] = {}
    for idx, a in enumerate(groups):
        for b in groups[:idx]:
            data = paired([dict(r, profile=r["group"]) for r in rows], a, b)
            if data:
                report["pairs"][f"{a}-vs-{b}"] = data
    return report


def split_jobs(args):
    p = Params(args.economy, args.timing, args.reserve, args.cannon, args.maintenance)
    def jobs(start, count, cap, entries, pressure="none"):
        return [Job(seed, profile, cap, label=label, params=params, pressure=pressure,
                    preset_sun=3000 if pressure != "none" else 0, trace=seed == start and cap > 4,
                    detail=cap <= 4) for seed, (profile, label, params) in
                product(range(start, start+count), entries)]
    four, eight = PROFILES
    if args.split == "opening":
        return jobs(91000000, 12, 2, ((four, "E0", Params()), ("v9-cattail", "", Params())))
    if args.split == "economy":
        return jobs(91000000, 12, 4, [(four, e, Params(economy=e)) for e in ("E0", "E1")])
    if args.split == "mature-four":
        return jobs(91100000, 6, 20, ((four, "V7-P0-M0", Params()), (four, "V9-V9-M1",
                    Params(cannon="V9", maintenance="M1"))), "normal")
    if args.split == "maintenance":
        return jobs(91100100, 6, 20, [(four, m, Params(cannon=p.cannon, maintenance=m)) for m in ("M0", "M1")], "normal")
    if args.split == "mature-eight":
        entries = [(eight, c, Params(cannon=c, maintenance=p.maintenance)) for c in ("P0", "P1")]
        return jobs(91100200, 8, 40, [(a, b+"-normal", c) for a,b,c in entries], "normal") + jobs(
            91100300, 4, 40, [(a, b+"-mixed", c) for a,b,c in entries], "mixed")
    if args.split in ("timing", "validation"):
        start = 91200000 if args.split == "timing" else 91300000
        timings = tuple(THRESHOLDS) if args.split == "timing" else args.finalists
        if len(timings) != (4 if args.split == "timing" else 2) or len(set(timings)) != len(timings):
            raise ValueError("Validation requires two distinct --finalists")
        return jobs(start, 12, 30, [(four, t, Params(p.economy, t, cannon=p.cannon, maintenance=p.maintenance))
                                    for t in timings])
    if args.split == "reserve":
        return jobs(91400000, 8, 30, [(four, str(r), Params(p.economy,p.timing,r,p.cannon,p.maintenance))
                                    for r in (500,1000,1500)])
    if args.split == "development":
        return jobs(91500000, 12, 40, ((four, "", p), (eight, "", Params(p.economy, p.timing, p.reserve,
                                                                 args.eight_cannon, p.maintenance, p.cannon))))
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    policies = {profile: Params(**freeze["strategies"][profile]) for profile in PROFILES}
    if args.split == "formal":
        return jobs(91600000+args.offset, args.count, 40, ((four, "", policies[four]), (eight, "", policies[eight]),
                    ("winter", "", p), ("expert4", "", p), ("v9-cattail", "", p)))
    report = json.loads(args.formal_summary.read_text(encoding="utf-8"))
    group = report["groups"][args.qualifier]
    if group["games"] < 30 or group["mean_flags"] < 30 or group["reached"]["20"] < .8:
        raise ValueError("Formal teacher gate has not passed")
    return jobs(91700000, 10, 100, ((args.qualifier, "", policies[args.qualifier]),))


def fingerprints():
    names = ("portable/v10_expert.py", "portable/v10_experiment.py", "portable/v9_expert.py",
             "portable/v7_expert.py", "portable/v7_tactics.py", "configs/v7-expert.json")
    return {name: sha256(ROOT / name) for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exe", type=Path, default=EXE)
    parser.add_argument("--workers", type=int, choices=(4,5,6), default=6)
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--economy", choices=("E0", "E1"), default="E0")
    parser.add_argument("--timing", choices=THRESHOLDS, default="B")
    parser.add_argument("--reserve", type=int, choices=(500,1000,1500))
    parser.add_argument("--cannon", choices=("P0","V9"), default="P0")
    parser.add_argument("--eight-cannon", choices=("P0","P1"), default="P0")
    parser.add_argument("--maintenance", choices=("M0","M1"), default="M0")
    parser.add_argument("--finalists", choices=THRESHOLDS, nargs=2)
    parser.add_argument("--freeze", type=Path, default=CONFIG)
    parser.add_argument("--count", choices=(20,30,50), type=int, default=50)
    parser.add_argument("--offset", choices=(0,30), type=int, default=0)
    parser.add_argument("--qualifier", choices=PROFILES)
    parser.add_argument("--formal-summary", type=Path)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 14400 or args.offset+args.count > 50:
        parser.error("Invalid budget or formal seed range")
    hashes = fingerprints()
    metadata = dict(split=args.split, v10_source_sha256=hashes)
    if args.split in ("formal", "long"):
        freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
        if freeze["source_sha256"] != hashes or freeze["engine_sha256"] != sha256(args.exe):
            parser.error("Frozen configuration requires the exact evaluated engine and policy builds")
        metadata["freeze_sha256"] = sha256(args.freeze)
    run(args.output, split_jobs(args), time()+args.seconds, args.workers, args.exe, DEFAULT_CONFIG, args.resume,
        worker=worker, summary=summarize, experiment="v10-expert", metadata=metadata)


if __name__ == "__main__":
    main()
