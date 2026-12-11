"""Hidden V8 mechanism tests against live engine calls."""

import argparse
from pathlib import Path

from .env import DEFAULT_CONFIG, PortableEnv, steam_resources
from .experiment_storage import sha256
from .pool import Seed as S
from .storage import ROOT, atomic_json, safe_path
from .v3_env import ACTIONS, action_mask, execute
from .v6_knowledge import BoardFacts, Zombie as Z
from .v6_operations import native
from .v7_verify import setup, tick

EXE = ROOT / "build/portable-native/pvz-portable-v8-study.exe"


def aid_probe(engine, unlocked, seed, barrier):
    target = [(S.SUNFLOWER, 0, 3)] if barrier == S.PUMPKINSHELL else []
    initial = setup(engine, seed, [barrier], [*target, (barrier, 0, 3)],
                    [(Z.NORMAL, 0, 340, 100, 0)], sun=1500)
    engine.drain_events()
    facts = BoardFacts(initial)
    full = facts.find(barrier, 0, 3)
    assert initial["board"]["v8_first_aid"] == unlocked
    assert native(facts, action_mask(initial), "plant", 0, 3, barrier) is None
    state = initial
    for _ in range(250):
        state = tick(engine, state)
        facts = BoardFacts(state)
        damaged = facts.find(barrier, 0, 3)
        assert damaged, "Barrier lost before the probe reached the renewal threshold"
        action = native(facts, action_mask(state), "plant", 0, 3, barrier)
        if damaged["hp"] < full["max_hp"] * 2 // 3:
            break
        assert action is None
    assert damaged["hp"] < full["max_hp"] * 2 // 3
    damage_events = engine.drain_events()
    assert any(e[1] == "plant_damage" and e[2] == full["id"] and e[9] == "bite" for e in damage_events)
    assert (action is not None) == unlocked
    result = dict(barrier=barrier.name, unlocked=unlocked, damaged=damaged, placement_legal=action is not None,
                  bite_example=next(e for e in damage_events if e[1] == "plant_damage"), tick=state["battle_tick"])
    if unlocked:
        body = facts.find(S.SUNFLOWER, 0, 3)
        cost = facts.cost(barrier)
        after = execute(engine, state, ACTIONS[action])
        final = BoardFacts(after)
        renewed = final.find(barrier, 0, 3)
        next_action = native(final, action_mask(after), "plant", 1, 3, barrier)
        events = engine.drain_events()
        assert renewed["id"] != damaged["id"] and renewed["hp"] == renewed["max_hp"]
        assert facts.sun - final.sun == cost and next_action is None
        assert final.find(S.SUNFLOWER, 0, 3) == body
        assert any(e[1] == "plant_loss" and e[2] == damaged["id"] and e[9] == "first_aid" for e in events)
        result.update(renewed=renewed, actual_cost=facts.sun-final.sun, cooldown=final.cards[barrier][0]["cooldown"],
                      subject=body, events=events)
    return result


def production_probe(engine):
    samples = {}
    for seed, kind in enumerate((S.SUNFLOWER, S.TWINSUNFLOWER), 88991000):
        plants = [(S.SUNFLOWER, 0, 0)]
        if kind == S.TWINSUNFLOWER:
            plants.append((kind, 0, 0))
        state = setup(engine, seed, [S.SUNFLOWER], plants)
        engine.drain_events()
        schedule = {}
        for _ in range(205):
            state = tick(engine, state)
            for event in engine.drain_events():
                if event[1] == "sun_produced" and event[9] == "production":
                    schedule[event[0]] = schedule.get(event[0], 0) + event[8]
        assert len(schedule) >= 4
        cycles = [b-a for a, b in zip(schedule, list(schedule)[1:])]
        assert all(2350 <= length <= 2500 for length in cycles)
        assert set(schedule.values()) == {25 if kind == S.SUNFLOWER else 50}
        samples[kind.name] = dict(production=schedule, cycle_frames=cycles)
    return samples


def event_probes(engine):
    cases = (
        ("bite", [(S.SUNFLOWER, 0, 3)], [(Z.NORMAL, 0, 345, 100, 0)], [], (), "plant_loss", "bite"),
        ("gargantuar", [(S.TALLNUT, 0, 3)], [(Z.GARGANTUAR, 0, 465, 100, 0)], [], (), "plant_loss", "gargantuar"),
        ("zamboni", [(S.TALLNUT, 0, 3)], [(Z.ZAMBONI, 0, 465, 100, 0)], [], (), "plant_loss", "zamboni"),
        ("jack", [(S.TALLNUT, 0, 3)], [(Z.JACK, 0, 415, 100, 0)], [], (), "plant_loss", "jack"),
        ("bungee", [(S.WALLNUT, 0, 3)], [(Z.BUNGEE, 0, 0, 100, 0)], [], (), "plant_loss", "bungee"),
        ("shovel", [(S.SUNFLOWER, 0, 3)], [], [], ("shovel", 0, 3), "plant_loss", "shovel"),
        ("upgrade", [(S.MELONPULT, 0, 3)], [], [S.WINTERMELON], ("plant", 0, 3, S.WINTERMELON),
         "plant_loss", "upgrade"),
        ("cherry", [], [(Z.GARGANTUAR, 0, 345, 100, 0)], [S.CHERRYBOMB], ("plant", 0, 3, S.CHERRYBOMB),
         "zombie_damage", "special"),
        ("catapult", [(S.SUNFLOWER, 0, 3)], [(Z.CATAPULT, 0, 700, 100, 0)], [], (),
         "plant_damage", "catapult"),
    )
    for n, (name, plants, zombies, cards, operation, kind, source) in enumerate(cases):
        state = setup(engine, 88993000+n, cards, plants, zombies)
        engine.drain_events()
        index = native(BoardFacts(state), action_mask(state), *operation) if operation else 0
        assert index is not None
        evidence = []
        for i in range(220):
            state = tick(engine, state, index if i == 0 else 0)
            evidence.extend(engine.drain_events())
            if state["terminated"] or any(e[1] == kind and e[9] == source for e in evidence):
                break
        witness = [e for e in evidence if e[1] == kind and e[9] == source]
        yield dict(name=name, passed=bool(witness), witness=witness[:3], event_count=len(evidence))

    from .v7_verify import engine_probes
    for name, passed, record in engine_probes(engine):
        events = engine.drain_events()
        if name == "cob_1_pressure":
            yield dict(name="cob_native_fire_impact_hit", passed=passed and all(
                any(e[1] == target for e in events) for target in ("cob_fire", "cob_impact", "cob_hit")),
                witness=[e for e in events if e[1] in {"cob_fire", "cob_impact", "cob_hit"}][:15])


def mower_probe(exe, cache):
    with PortableEnv(exe, steam_resources(DEFAULT_CONFIG), scenario="pool_endless", managed=True,
                     first_aid=True, diagnostic_events=True, compiled_cache=cache) as engine:
        state = engine.reset(88993090)
        cards = [s for s in state["chooser"]["available"] if s != S.IMITATER][:10]
        state = engine.choose_cards(cards)
        engine.drain_events()
        for _ in range(450):
            state = engine.advance(50)
            events = [e for e in engine.drain_events() if e[1] == "mower_trigger"]
            if events:
                return dict(name="mower", passed=True, witness=events, normal_spawn=True)
            if state["phase"] != "battle":
                break
        return dict(name="mower", passed=False, witness=[], normal_spawn=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exe", type=Path, default=EXE)
    parser.add_argument("--events-only", action="store_true")
    args = parser.parse_args()
    output = safe_path(ROOT, args.output)
    if output.exists():
        raise ValueError("Use a new output")
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "build" / ("v8-compiled-" + sha256(args.exe)[:16] + ".zip")
    cache = cache if cache.is_file() else None
    if args.events_only:
        with PortableEnv(args.exe, steam_resources(DEFAULT_CONFIG), mechanism=True, managed=True,
                         first_aid=True, diagnostic_events=True, compiled_cache=cache) as engine:
            engine.reset(88993000)
            events = list(event_probes(engine))
        events.append(mower_probe(args.exe, cache))
        atomic_json(output, dict(specialty_only=True, engine_sha256=sha256(args.exe), events=events))
        return
    probes = []
    for enabled in (False, True):
        with PortableEnv(args.exe, steam_resources(DEFAULT_CONFIG), mechanism=True, managed=True,
                         first_aid=enabled, diagnostic_events=True, compiled_cache=cache) as engine:
            engine.reset(88990000)
            for i, kind in enumerate((S.PUMPKINSHELL, S.WALLNUT, S.TALLNUT)):
                probes.append(aid_probe(engine, enabled, 88990000+i, kind))
                print(enabled, kind.name, probes[-1].get("actual_cost"), flush=True)
            if enabled:
                production = production_probe(engine)
    atomic_json(output, dict(specialty_only=True, engine_sha256=sha256(args.exe), first_aid=probes, production=production))


if __name__ == "__main__":
    main()
