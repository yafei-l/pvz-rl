"""Exercise Pool Endless with an ordinary, deterministic planting policy."""

import json

from .env import DEFAULT_CONFIG, DEFAULT_EXE, PortableEnv, steam_resources
from .pool import Seed
from .rule_policy import deck_for, policy


def choose(env, stage):
    return env.choose_cards(deck_for(stage), imitates=Seed.SUNFLOWER)


def formation(state):
    return {(p["id"], p["type"], p["row"], p["col"], p["hp"]) for p in state["board"]["plant_details"]}


def run_smoke(env, seed=42):
    initial = env.reset(seed=seed)
    assert initial["window_hidden"] and initial["battle_tick"] == 0
    assert initial["phase"] == "choose_cards" and initial["chooser"]["slots"] == 10
    assert len(initial["chooser"]["available"]) == 49 and initial["board"]["sun"] == 50
    assert initial["board"]["terrain"] == ["land", "land", "pool", "pool", "land", "land"]
    assert env.advance(20000)["advanced"] == 0
    try:
        env.choose_cards([Seed.SUNFLOWER] * 10)
    except ValueError:
        assert env.observe()["phase"] == "choose_cards"
    else:
        raise AssertionError("Duplicate cards were accepted")
    state = choose(env, 1)
    assert state["board"]["sun"] == 50 and all(m["present"] for m in state["board"]["mowers"])
    assert state["board"]["cards"][-1]["type"] == Seed.BLOVER
    assert state["board"]["cards"][1]["imitates"] == Seed.SUNFLOWER
    try:
        env.step({"type": "plant", "slot": 0, "row": 2, "col": 0}, frames=50)
    except ValueError:
        assert env.observe()["battle_tick"] == state["battle_tick"]
    else:
        raise AssertionError("Sunflower was accepted on bare pool water")
    # Exercise the shovel without spending the opening budget a second time.
    test = env.act({"type": "plant", "slot": 0, "row": 0, "col": 0})
    assert test["board"]["sun"] == 0 and len(formation(test)) == 1
    test = env.act({"type": "shovel", "row": 0, "col": 0})
    assert not formation(test) and test["battle_tick"] == state["battle_tick"]
    cooldown = test["board"]["cards"][0]["cooldown"]
    almost = env.advance(cooldown - 1)["board"]["cards"][0]
    assert not almost["active"] and almost["cooldown"] == 1
    ready = env.advance(1)["board"]["cards"][0]
    assert ready["active"] and ready["cooldown"] == 0
    state = choose_after_reset(env, seed)

    evidence = {"flags": [], "transitions": [], "max_plants": 0, "max_zombies": 0, "plant_sun": False,
                "sky_sun": False, "single_sun_collected": False, "sun_spent": False,
                "zombie_damaged": False, "cob_fired": False}
    for _ in range(2400):
        board = state["board"]
        evidence["max_plants"] = max(evidence["max_plants"], len(board["plant_details"]))
        evidence["max_zombies"] = max(evidence["max_zombies"], len(board["zombie_details"]))
        evidence["zombie_damaged"] |= any(0 < z["hp"] < z["max_hp"] for z in board["zombie_details"])
        if board["flags"] not in evidence["flags"]:
            evidence["flags"].append(board["flags"])
        action = policy(state)
        single_sun = None
        if action and action["type"] == "collect_sun":
            evidence["plant_sun"] |= any(sun["motion"] == 2 for sun in board["sun_pickups"])
            evidence["sky_sun"] |= any(sun["motion"] in (0, 1) for sun in board["sun_pickups"])
            if not evidence["single_sun_collected"] and len(board["sun_pickups"]) == 1:
                single_sun = board["sun_pickups"][0]
                action = {"type": "collect_sun", "id": single_sun["id"]}
        after = env.step(action, frames=50)
        assert after["battle_tick"] - state["battle_tick"] == after["advanced"]
        if single_sun:
            assert all(sun["id"] != single_sun["id"] for sun in after["board"]["sun_pickups"])
            assert after["board"]["sun"] + after["board"]["sun_pending"] >= board["sun"] + single_sun["value"]
            evidence["single_sun_collected"] = True
        evidence["sun_spent"] |= bool(action and action["type"] == "plant" and after["board"]["sun"] < board["sun"])
        evidence["cob_fired"] |= bool(action and action["type"] == "fire_cob")
        if after["stop"] == "phase":
            assert after["phase"] == "intro" and not after["terminated"] and after["advanced"] <= 50
            assert env.advance(20000)["battle_tick"] == after["battle_tick"]
            chooser = env.wait_for_cards()
            assert chooser["battle_tick"] == after["battle_tick"] and formation(chooser) == formation(after)
            next_state = choose(env, chooser["board"]["stage"])
            assert formation(next_state) == formation(chooser)
            assert next_state["board"]["sun"] == chooser["board"]["sun"] == after["board"]["sun"]
            assert [(m["present"], m.get("type")) for m in next_state["board"]["mowers"]] == [
                (m["present"], m.get("type")) for m in chooser["board"]["mowers"]
            ]
            assert next_state["board"]["cards"][0]["type"] != board["cards"][0]["type"]
            evidence["transitions"].append({
                "stage": next_state["board"]["stage"], "flags": next_state["board"]["flags"],
                "sun": next_state["board"]["sun"], "plants": len(formation(next_state)),
            })
            if len(evidence["transitions"]) == 2:
                break
            after = next_state
        assert not after["terminated"], f"Policy lost at stage {after['board']['stage']}: {evidence}"
        state = after
    assert len(evidence["transitions"]) == 2 and evidence["transitions"][-1]["flags"] == 4, evidence
    assert all(evidence[key] for key in (
        "plant_sun", "sky_sun", "single_sun_collected", "sun_spent", "zombie_damaged", "cob_fired",
    )), evidence

    state = choose_after_reset(env, seed)
    triggered = False
    for _ in range(500):
        state = env.advance(100)
        triggered |= any(mower.get("state") == 2 for mower in state["board"]["mowers"])
        if state["terminated"]:
            break
    assert triggered and state["end_reason"] == "zombies_reached_house"
    assert env.advance(20000)["advanced"] == 0 and any(not mower["present"] for mower in state["board"]["mowers"])
    evidence["loss"] = {"tick": state["battle_tick"], "wave": state["board"]["wave"], "mower_triggered": triggered}
    directory = env.directory
    fresh = env.reset(seed=seed)
    assert env.directory != directory and fresh["phase"] == "choose_cards" and fresh["battle_tick"] == 0
    assert fresh["board"]["sun"] == 50 and fresh["board"]["flags"] == 0 and not formation(fresh)
    evidence["reset"] = True
    return evidence


def choose_after_reset(env, seed):
    env.reset(seed=seed)
    return choose(env, 1)


if __name__ == "__main__":
    with PortableEnv(DEFAULT_EXE, steam_resources(DEFAULT_CONFIG), scenario="pool_endless") as env:
        print(json.dumps(run_smoke(env)), flush=True)
