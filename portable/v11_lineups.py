"""Transcribed community boards and their isolated native PvZ presets."""

from functools import lru_cache
import json

from .env import DEFAULT_EXE
from .pool import Seed as S
from .storage import ROOT
from .v6_knowledge import UPGRADES

EXE = DEFAULT_EXE.with_name("pvz-portable-v11.exe")
CONFIG = ROOT / "configs/v11-lineups.json"


@lru_cache
def lineups():
    return json.loads(CONFIG.read_text(encoding="utf-8"))["lineups"]


def cells(name):
    rows = lineups()[name]["cells"]
    return [(r, c, cell) for r, row in enumerate(rows) for c, cell in enumerate(row)]


def ladder_cells(name):
    return {(r, c) for r, c, cell in cells(name) if cell["ladder"]}


def preset_args(name, sun, ladders):
    return layout_args(cells(name), sun, ladders)


def layout_args(targets, sun, ladders):
    setup = [(S[cell["base"]], r, c, 0) for r, c, cell in targets if cell["base"]]
    for r, c, cell in targets:
        if not cell["plant"]:
            continue
        seed = S[cell["plant"]]
        for offset, prerequisite in enumerate(UPGRADES.get(seed, ())):
            setup.append((prerequisite, r, c + offset, 0))
        setup.append((seed, r, c, int(cell["asleep"] is False)))
    setup.extend((S.PUMPKINSHELL, r, c, 0) for r, c, cell in targets if cell["pumpkin"])
    ladder = sorted((r, c) for r, c, cell in targets if cell["ladder"]) if ladders else []
    return (sun, len(setup), 0, *(v for plant in setup for v in plant),
            len(ladder), *(v for cell in ladder for v in cell))


def differences(name, state, ladders, *, allow_bait=False):
    return layout_differences(cells(name), state, ladders, allow_bait=allow_bait)


def layout_differences(targets, state, ladders, *, allow_bait=False):
    board = state["board"]
    plants = {(p["row"], p["col"], S(p["type"]).name): p for p in board["plant_details"]
              if p["grounded"]}
    actual_ladders = {tuple(cell) for cell in board["ladders"]}
    expected_ladders = {(r, c) for r, c, cell in targets if cell["ladder"]} if ladders else set()
    result = []
    for r, c, cell in targets:
        expected = {v for v in (cell["plant"], cell["base"], S.PUMPKINSHELL.name if cell["pumpkin"] else None) if v}
        found = {t for row, col, t in plants if (row, col) == (r, c)}
        sleep = plants.get((r, c, cell["plant"]), {}).get("asleep")
        wrong_sleep = cell["asleep"] is not None and sleep != cell["asleep"]
        wrong_ladder = ((r, c) in actual_ladders) != ((r, c) in expected_ladders)
        if allow_bait and cell["pad"] and found - expected == {cell["pad"]}:
            found.remove(cell["pad"])
        if expected != found or wrong_sleep or wrong_ladder:
            result.append(dict(cell=[r+1, c+1], missing=sorted(expected-found), extra=sorted(found-expected),
                               wrong_sleep=wrong_sleep, wrong_ladder=wrong_ladder))
    return result


def initialize(engine, state, name, sun=3000, ladders=True):
    if state["phase"] != "battle" or state["battle_tick"] > 1 or state["board"]["flags"] != 0:
        raise ValueError("Mature presets require the first frame of a fresh specialty match")
    args = preset_args(name, sun, ladders)
    state = engine._call("v8_preset " + " ".join(map(str, args)))
    verify(name, state, sun, ladders)
    engine.drain_events()
    return state


def verify(name, state, sun, ladders):
    diff = differences(name, state, ladders)
    if diff or state["board"]["sun"] != sun or state["board"]["wave"] != 0:
        raise RuntimeError(f"Native preset differs from the recorded source: {diff}")
