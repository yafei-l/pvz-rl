"""Native-state labels for the independent rendered fixtures."""
from collections import defaultdict

from ..recognition.plants import EMPTY

SLEEPING = {8, 9, 10, 12, 13, 14, 15, 24, 31, 42}
VISIBLE_NATIVE = {
    4: {0: "unarmed", 15: "rising", 16: "armed", 17: "triggered"},
    6: {1: "waiting", 10: "consuming", 11: "consuming", 12: "consuming", 13: "digesting", 14: "swallowing"},
    11: {8: "landing", 9: "consuming"},
    13: {20: "hiding", 21: "hidden", 22: "resurfacing"},
    17: {0: "waiting", 3: "triggered", 4: "triggered", 5: "jumping", 6: "jumping", 7: "impact"},
    19: {0: "waiting", 34: "grabbing"},
    21: {18: "attack", 19: "attack"},
    26: {30: "low", 31: "rising", 32: "extended", 33: "retracting"},
    31: {26: "pulling"},
    37: {40: "opening", 41: "retracting"},
    45: {26: "pulling"},
    46: {18: "attack", 19: "attack"},
    47: {35: "recovering", 36: "loading", 37: "ready", 38: "firing"},
    48: {0: "pre_transform", 42: "transforming"},
}


def board_truth(board):
    result = {}
    by_cell = defaultdict(list)
    for plant in board["plant_details"]:
        if plant["grounded"]:
            loc = (plant["row"] + 1, plant["col"] + 1)
            by_cell[loc].append((plant, "left"))
            if plant["type"] == 47:
                by_cell[loc[0], loc[1]+1].append((plant, "right"))
    ladders = {tuple(cell) for cell in board["ladders"]} if "ladders" in board else None
    craters = {tuple(cell[:2]) for cell in board["obstacles"] if cell[2] == 2}
    for r in range(1, 7):
        for c in range(1, 10):
            labels = dict(subject=EMPTY, base=EMPTY, protection=EMPTY,
                          ladder=None if ladders is None else (r-1, c-1) in ladders,
                          crater=(r-1, c-1) in craters, sleep=None, imitating=False,
                          damage=None, cob_side="none", cob_ready=None, occlusion="clear")
            for plant, side in by_cell[r, c]:
                kind = plant["type"]
                if kind in (16, 33):
                    labels["base"] = kind
                elif kind == 30:
                    labels["protection"] = kind
                else:
                    labels["subject"] = kind
                    labels["imitating"] = kind == 48
                    if kind in SLEEPING:
                        labels["sleep"] = plant["asleep"]
                    if kind == 47:
                        labels["cob_side"] = side
                        labels["cob_ready"] = plant["can_aim_cob"]
                # Native visual crack states apply to these three renderers only.
                if kind in (3, 23, 30):
                    hp = plant["hp"] / plant["max_hp"]
                    labels["damage"] = "heavy" if hp < 1/3 else "light" if hp < 2/3 else "intact"
            result[r, c] = labels
    return result


def card_truth(card):
    return dict(card_plant=card["type"], card_imitater=card["type"] == 48,
                card_cooling=card["cooldown"] > 0, card_available=card["available"])


def visible_special(plant):
    """Native animation states whose gross visible poses have explicit labels."""
    kind, state = plant["type"], plant["state"]
    if kind in SLEEPING and plant["asleep"]:
        return "dormant"
    if state in VISIBLE_NATIVE.get(kind, {}):
        return VISIBLE_NATIVE[kind][state]
    if kind == 9:
        return {23: "small", 24: "growing", 25: "grown"}.get(state)
    if kind in SLEEPING:
        return "dormant" if plant["asleep"] else "awake"
    return None
