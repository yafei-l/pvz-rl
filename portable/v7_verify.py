"""Run rule-preserving engine probes and keep specialty evidence out of normal scores."""

import argparse
from pathlib import Path
from time import perf_counter

from .env import DEFAULT_CONFIG, PortableEnv, steam_resources
from .mechanism_data import prepare
from .pool import Seed as S
from .storage import ROOT, atomic_json, safe_path
from .v3_env import ACTIONS, action_mask, execute
from .v6_knowledge import BoardFacts, Zombie as Z, active
from .v6_operations import native
from .v7_expert import EXPERT_EXE, Expert
from .v7_skills import Plan, Skill, dependencies, next_native
from .v7_tactics import hp


def setup(engine, seed, cards, plants=(), enemies=(), sun=1500):
    return prepare(engine, dict(seed=seed, terrain=2, sun=sun, mowers=1, auto_sun=False, imitates=-1,
                                deck=[*cards, *([-1] * (10-len(cards)))], grave=None,
                                setup=plants, enemies=enemies, warmup=0))


def tick(engine, state, index=0):
    mask = action_mask(state)
    if not mask[index]:
        raise AssertionError(f"Unmasked operation required: {ACTIONS[index]}")
    execute(engine, state, ACTIONS[index])
    return engine.advance(50)


def plan_probe(engine, state, skill):
    f = BoardFacts(state)
    plan = Plan(skill, dependencies(f, skill), state["battle_tick"], f.board["stage"])
    actions = []
    for _ in range(145):
        f = BoardFacts(state)
        plan.observe(f)
        if plan.status != "running":
            break
        i = next_native(f, action_mask(state), plan.steps[0])
        if i is not None:
            actions.append((state["battle_tick"], ACTIONS[i].vector()))
            plan.submit(f, i)
        state = tick(engine, state, i or 0)
    return state, dict(status=plan.status, actions=actions, tick=state["battle_tick"])


def engine_probes(engine):
    r = 2
    state = setup(engine, 87910000, [S.LILYPAD, S.KERNELPULT, S.COBCANNON])
    state, cob = plan_probe(engine, state, Skill("UPGRADE", S.COBCANNON, r, 0))
    yield "lily_kernel_cob", cob["status"] == "completed" and bool(BoardFacts(state).find(S.COBCANNON,r,0)), cob

    state = setup(engine, 87910001, [S.MELONPULT,S.WINTERMELON])
    state, winter = plan_probe(engine, state, Skill("UPGRADE", S.WINTERMELON,0,2))
    yield "complete_winter", bool(BoardFacts(state).find(S.WINTERMELON,0,2)), winter

    state = setup(engine, 87910002, [S.FUMESHROOM,S.GLOOMSHROOM,S.INSTANT_COFFEE])
    state, gloom = plan_probe(engine, state, Skill("UPGRADE",S.GLOOMSHROOM,0,1))
    for _ in range(6):
        state = tick(engine, state)
    plant = BoardFacts(state).find(S.GLOOMSHROOM,0,1)
    yield "complete_gloom_and_coffee", bool(plant and active(plant)), gloom

    enemy = [(Z.BUCKET,0,810,100,0)]
    state = setup(engine,87910003,[S.ICESHROOM,S.INSTANT_COFFEE],enemies=enemy)
    state, store = plan_probe(engine,state,Skill("CONSUMABLE",S.ICESHROOM,0,1,variant="store"))
    slept = BoardFacts(state).find(S.ICESHROOM,0,1)
    state, wake = plan_probe(engine,state,Skill("ACTIVATE",S.ICESHROOM,0,1,variant="wake"))
    delay = None
    for _ in range(10):
        if any(z["frozen_ticks"] for z in state["board"]["zombie_details"]):
            delay = state["battle_tick"]-wake["actions"][0][0]
            break
        state = tick(engine,state)
    yield "store_and_activate_ice", bool(slept and slept["asleep"] and delay), dict(store=store,wake=wake,delay=delay)

    state = setup(engine,87910004,[S.SUNFLOWER],sun=25)
    expert = Expert("expert4")
    i = expert.choose(state,action_mask(state))
    yield "budget_and_empty_wait", i == 0 and not expert.plans, expert.decision
    state = setup(engine,87910005,[S.SUNFLOWER],sun=50)
    expert.reset()
    i = expert.choose(state,action_mask(state))
    state = tick(engine,state,i)
    yield "opening_50_sun", bool(BoardFacts(state).plants), expert.decision

    state = setup(engine,87910006,[S.PUMPKINSHELL],
                  plants=[(S.SUNFLOWER,0,2),(S.PUMPKINSHELL,0,2)],
                  enemies=[(Z.NORMAL,0,245,100,0)])
    shell = BoardFacts(state).find(S.PUMPKINSHELL,0,2)
    for _ in range(85):
        if shell is None or shell["hp"] < shell["max_hp"]*.4:
            break
        state = tick(engine,state)
        shell = BoardFacts(state).find(S.PUMPKINSHELL,0,2)
    if shell:
        f = BoardFacts(state)
        legal = native(f,action_mask(state),"plant",0,2,S.PUMPKINSHELL)
        # The normal isolated profile lacks the First Aid purchase. Keep the shell
        # and wait for the engine to permit replacement in the now-empty layer.
        old_id = shell["id"]
        if legal is None:
            for _ in range(60):
                state = tick(engine,state)
                f = BoardFacts(state)
                legal = native(f,action_mask(state),"plant",0,2,S.PUMPKINSHELL)
                if legal is not None:
                    break
        if legal is not None:
            state = tick(engine,state,legal)
        renewed = BoardFacts(state).find(S.PUMPKINSHELL,0,2)
        yield "pumpkin_renewal", bool(renewed and renewed["id"] != old_id and
                                      BoardFacts(state).find(S.SUNFLOWER,0,2)), dict(
            damaged_hp=shell["hp"], max_hp=shell["max_hp"], replaced_at=state["battle_tick"],
            native_placement=legal)
    else:
        yield "pumpkin_renewal", False, {"reason": "shell missing"}

    for n in (1,2,4,8):
        layout = [(2,0),(3,0),(2,2),(3,2),(0,4),(1,4),(4,4),(5,4)][:n]
        plants = []
        for rr, cc in layout:
            for col in (cc, cc+1):
                if rr in (2,3):
                    plants.append((S.LILYPAD,rr,col))
                plants.append((S.KERNELPULT,rr,col))
            plants.append((S.COBCANNON,rr,cc))
        enemies = [(kind,row, x, 100, 0) for row,kind in
                   ((0,Z.REDEYE),(1,Z.FOOTBALL),(4,Z.REDEYE),(5,Z.FOOTBALL)) for x in (760, 790, 820)]
        state = setup(engine,87910010+n,[S.CHERRYBOMB],plants,enemies)
        expert = Expert("expert8" if n == 8 else "expert4")
        first_ready = first_reload = None
        records = []
        for _ in range(155):
            if state["terminated"]:
                break
            ready = {p["id"] for p in BoardFacts(state).plants if p["can_aim_cob"]}
            if ready and first_ready is None:
                first_ready = state["battle_tick"]
            if records and first_reload is None and records[0][1] in ready:
                first_reload = state["battle_tick"]-records[0][0]
            i = expert.choose(state,action_mask(state))
            if ACTIONS[i].kind == "fire_cob":
                records.append((state["battle_tick"],state["cob_aim"]["id"],ACTIONS[i].row,ACTIONS[i].col))
            state = tick(engine,state,i)
        impact = [e for e in expert.tactical_events if e["event"] == "impact_window" and e["source"] == "COBCANNON"]
        flight_times = [e["tick"]-start for e,(start,*_) in zip(impact,records)]
        ok = len(records) >= min(n,2) and any(e["observed_hits"] for e in impact)
        if n == 2:
            ok = ok and {int(e[2]>2) for e in records} == {0,1}
        yield f"cob_{n}_pressure", ok, dict(shots=records, impact=impact, fire_to_observed_impact=flight_times,
                                            first_ready=first_ready, first_reload=first_reload,
                                            surviving_cobs=sum(p["type"] == S.COBCANNON for p in BoardFacts(state).plants))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    output = safe_path(ROOT, args.output)
    if output.exists():
        raise ValueError("Use a fresh output file")
    from .experiment_storage import RunStorage, provenance, sha256
    from .storage import settings
    output.parent.mkdir(parents=True,exist_ok=True)
    guard = RunStorage(output.parent, settings())
    guard.check(force=True, startup=True)
    start=perf_counter()
    rows=[]
    with PortableEnv(EXPERT_EXE,steam_resources(DEFAULT_CONFIG),mechanism=True,managed=True) as engine:
        engine.reset(87910000)
        for name,passed,details in engine_probes(engine):
            rows.append(dict(name=name,passed=passed,details=details))
            print(name,passed,flush=True)
            guard.check()
    atomic_json(output,dict(specialty_only=True, decision_frames=50,
                           engine_sha256=sha256(EXPERT_EXE),wall_seconds=perf_counter()-start,
                           tests=rows, **provenance()))
    guard.check(force=True, finished=True)


if __name__ == "__main__":
    main()
