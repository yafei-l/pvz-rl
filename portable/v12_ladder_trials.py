"""Run isolated single-cell and sequential half-board native ladder trials."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter, time

from .env import DEFAULT_CONFIG, PortableEnv, steam_resources
from .experiment_storage import sha256
from .pool import Seed as S
from .v6_knowledge import Zombie as Z
from .v7_verify import setup
from .v8_experiment import run
from .v11_expert import plant_action
from .v11_lineups import EXE, cells
from .v11_verify import engine_options

TARGETS = {(r,c): S[p["plant"]] for r,c,p in cells("classic-eight") if p["ladder"]}
PRECURSOR = {S.WINTERMELON: S.MELONPULT, S.GLOOMSHROOM: S.FUMESHROOM}
ADJACENT = {0:1, 1:0, 4:5, 5:4}


def order(half, style):
    edge, shore = ((0,1), (5,4))[half]
    if style == "S0":
        return [(r,c) for c in (1,2,3) for r in (edge,shore)]
    return [(r,c) for r in (edge,shore) for c in (1,2,3)]


@dataclass(frozen=True)
class Job:
    seed: int
    profile: str
    targets: tuple
    routes: tuple
    modes: tuple

    @property
    def group(self):
        return "ladder-" + self.profile

    @property
    def filename(self):
        return f"{self.seed}-{self.group}.json"


class Trial:
    def __init__(self, engine, state):
        self.engine = engine
        self.state = state
        self.events = engine.drain_events()
        self.actions = []

    @property
    def tick(self):
        return self.state["battle_tick"]

    def subject(self, cell, seed):
        return next((p for p in self.state["board"]["plant_details"] if
                     (p["row"],p["col"],p["type"]) == (*cell,seed)), None)

    def read(self, state):
        self.state = state
        events = self.engine.drain_events()
        self.events.extend(e for e in events if e[1] in {"ladder_started","ladder_added","ladder_lost",
                           "plant_placed","plant_loss","activation","zombie_death","sun_spent"})

    def plant(self, seed, cell):
        action = plant_action(self.state["board"], seed, *cell)
        if not action:
            return False
        return self.act(action, seed.name)

    def act(self, action, label):
        self.actions.append(dict(frame=self.tick, operation=label, action=action))
        self.read(self.engine.act(action))
        return True

    def advance(self, frames, until, stride=10):
        end = self.tick + frames
        while self.tick < end and not self.state["terminated"] and not until():
            self.read(self.engine.advance(min(stride, end-self.tick)))
        return until()

    def holder(self, ident):
        return next((z for z in self.state["board"]["zombie_details"] if z["id"] == ident), None)

    def attempt(self, cell, route, mode, spawn=True):
        row, col = cell
        subject = TARGETS[cell]
        start = len(self.events)
        source = ADJACENT[row] if route == "R1" else row
        # Use a fresh, full-strength native actor for each opportunity. Contact
        # starts closer than a natural spawn to isolate placement from exposure.
        x = 565 if route == "R1" else 80*(col+1)+85
        if spawn:
            before = {z["id"] for z in self.state["board"]["zombie_details"]}
            self.read(self.engine._call(f"lab_zombie {int(Z.LADDER)} {source} {x} 100 0"))
            ident = next(z["id"] for z in self.state["board"]["zombie_details"] if z["id"] not in before)
        else:
            ident = self.state["board"]["zombie_details"][0]["id"]
        garlic = (source,5) if route == "R1" else None
        if garlic and not self.plant(S.GARLIC,garlic):
            return dict(cell=cell, mode=mode, route=route, carrier=ident, success=False, reason="garlic_unavailable")

        def event(kind):
            return next((e for e in self.events[start:] if e[1] == kind and tuple(e[4:6]) == cell
                         and (e[2] if kind == "ladder_started" else e[10]) == ident), None)

        def unavailable():
            z = self.holder(ident)
            return not z or z["dying"] or not (z["ladder_carrying"] or z["ladder_placing"])

        if mode in {"W1", "G1"}:
            self.advance(2000, lambda: event("ladder_started") or unavailable(), stride=1)
            begun = event("ladder_started")
            if begun and self.tick == begun[0]:
                self.read(self.engine.advance(1))
            upgraded = bool(begun and self.tick == begun[0]+1 and self.plant(subject,cell))
        else:
            upgraded = None
        self.advance(2400, lambda: event("ladder_added") or unavailable())
        placed = event("ladder_added")
        if garlic and self.subject(garlic,S.GARLIC):
            self.act(dict(type="shovel", row=garlic[0], col=garlic[1]), "remove_garlic")
        woke = None
        if placed and subject == S.GLOOMSHROOM:
            woke = self.plant(S.INSTANT_COFFEE,cell) and self.advance(
                350, lambda: bool((mushroom := self.subject(cell,subject)) and not mushroom["asleep"]))
        # Squash placement stays behind the protected tile. It does not have a
        # grid-item blast and can finish a carrier that climbed over the shell.
        dead = bool(self.holder(ident) and self.holder(ident)["dying"])
        if placed and not dead:
            self.plant(S.SQUASH,(row,col-1))
            self.advance(950, lambda: self.holder(ident) is None or self.holder(ident)["dying"])
            dead = self.holder(ident) is None or self.holder(ident)["dying"]
        retained = list(cell) in self.state["board"]["ladders"]
        return dict(cell=cell, mode=mode, route=route, carrier=ident, garlic=garlic, placed=bool(placed),
                    started_frame=event("ladder_started")[0] if event("ladder_started") else None,
                    completed_frame=placed[0] if placed else None, upgraded=upgraded, awake=woke,
                    cleared=dead, retained=retained, final_row=self.holder(ident)["row"] if self.holder(ident) else None,
                    success=bool(placed and retained and upgraded is not False and woke is not False))


def worker(job, deadline, exe, config):
    start = perf_counter()
    cards = [S.GARLIC,S.WINTERMELON,S.GLOOMSHROOM,S.INSTANT_COFFEE,S.SQUASH]
    base = []
    for cell, mode in zip(job.targets,job.modes,strict=True):
        goal = TARGETS[cell]
        if goal in PRECURSOR:
            base.append((PRECURSOR[goal],*cell))
        if mode not in {"W1","G1"}:
            base.append((goal,*cell))
        base.append((S.PUMPKINSHELL,*cell))
    with PortableEnv(exe,steam_resources(config),mechanism=True,diagnostic_events=True,**engine_options()) as engine:
        engine.reset(job.seed)
        trial = Trial(engine,setup(engine,job.seed,cards,base,sun=3000))
        results = []
        for cell, route, mode in zip(job.targets,job.routes,job.modes,strict=True):
            if time() >= deadline:
                break
            if results:
                wait = max((c["cooldown"] for c in trial.state["board"]["cards"] if c["type"] in cards), default=0)
                if wait:
                    trial.read(engine.advance(wait))
            if trial.state["terminated"]:
                break
            results.append(trial.attempt(cell,route,mode))
        outcome = "wall_limit" if time() >= deadline and len(results) < len(job.targets) else "trial"
        return dict(profile=job.profile, group=job.group, seed=job.seed, outcome=outcome, flags=0,
                    wall_seconds=perf_counter()-start, initial_sun=3000, final_sun=trial.state["board"]["sun"],
                    targets=len(job.targets), results=results, native_ladders=trial.state["board"]["ladders"],
                    actions=trial.actions, events=trial.events, event_drops=engine.event_drops)


def summarize(jobs, rows, elapsed):
    cases = {}
    for row in rows:
        counts = cases.setdefault(row["group"],Counter())
        counts.update(games=1, attempts=len(row["results"]), complete_boards=int(len(row["native_ladders"]) == row["targets"]))
        for trial in row["results"]:
            for key in ("placed","retained","success","cleared","upgraded","awake"):
                counts[key] += bool(trial.get(key))
    return dict(expected=len(jobs), complete=sum(r["outcome"] != "wall_limit" for r in rows), elapsed=elapsed, groups=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("single","half","smoke"))
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--workers",default=4,type=int,choices=range(1,7))
    parser.add_argument("--seconds",default=3600,type=int,choices=range(1,21601),metavar="1..21600")
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    jobs = []
    if args.split == "half":
        for style in ("S0","S1"):
            for half in range(2):
                target = order(half,style)
                modes = tuple({S.WINTERMELON:"W1",S.GLOOMSHROOM:"G1",S.UMBRELLA:"U"}[TARGETS[cell]] for cell in target)
                for i in range(6):
                    jobs.append(Job(93000600+half*6+i,f"half-{half}-{style}",tuple(target),("R0",)*6,modes))
    else:
        for idx,(cell,plant) in enumerate(TARGETS.items()):
            variants = {S.WINTERMELON:("W0","W1"),S.GLOOMSHROOM:("G0","G1"),S.UMBRELLA:("U",)}[plant]
            for route in ("R0","R1"):
                for mode in variants:
                    for i in range(1 if args.split == "smoke" else 5):
                        jobs.append(Job(93000000+idx*5+i,f"single-R{cell[0]+1}C{cell[1]+1}-{mode}-{route}",
                                        (cell,),(route,),(mode,)))
        if args.split == "smoke":
            jobs = [j for j in jobs if j.targets[0] in {(0,1),(1,1),(1,2)}]
    run(args.output,jobs,time()+args.seconds,args.workers,EXE,DEFAULT_CONFIG,args.resume,worker=worker,
        summary=summarize,experiment="v12-expert",metadata=dict(split=args.split,specialty=True,
        auto_sun=False,decision_frames=None,trial_sha256=sha256(Path(__file__)),
        jobs=json.loads(json.dumps([asdict(j) for j in jobs]))))


if __name__ == "__main__":
    main()
