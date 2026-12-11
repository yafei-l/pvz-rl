"""Fixed-deck rule comparison for RL v1, independent of the workbench baseline."""

import numpy as np

from .pool import Seed
from .rl_env import DECK, action_id


def defense_action(state, mask):
    """Choose one legal planting action or wait, using current battle state."""
    board = state["board"]
    plants = [(p["row"], p["type"]) for p in board["plant_details"]]
    threats = sorted(((z["x"], z["row"], z["type"]) for z in board["zombie_details"] if not z["dying"]),
                     key=lambda z: z[0])
    return _defend(plants, threats, mask)


def observation_action(obs, mask):
    """The v1 rule with its inputs reconstructed from the student's observation."""
    fighters = (Seed.REPEATER, Seed.MELONPULT, Seed.WINTERMELON, Seed.CATTAIL)
    plant_types = obs["plant_codes"][..., 0]
    present = obs["plants"][..., 0].astype(bool)
    rows, cols, layers = np.where(present & np.isin(plant_types, fighters))
    plants = zip(rows, plant_types[rows, cols, layers])
    living = obs["zombie_mask"].astype(bool) & (obs["zombies"][:, 9] == 0)
    entities = obs["zombies"][living]
    threats = sorted(zip(entities[:, 1].astype(float) * 1250 - 250,
                         np.rint(entities[:, 0] * 5).astype(int), obs["zombie_codes"][living, 0]),
                     key=lambda z: z[0])
    return _defend(plants, threats, mask)


def _defend(plants, threats, mask):
    land = (0, 5, 1, 4)
    pool = (2, 3)
    fighters = {Seed.REPEATER, Seed.MELONPULT, Seed.WINTERMELON, Seed.CATTAIL}
    covered = {row for row, kind in plants if kind in fighters}
    by_threat = sorted(land, key=lambda row: min((x for x, lane, _ in threats if lane == row), default=999))

    def plant(seed, cells):
        for row, col in cells:
            action = action_id(DECK.index(seed), row, col)
            if mask[action]:
                return int(action)
        return 0

    def squash_col(x):
        return max(0, min(8, int((x - 100) / 80)))

    emergency = plant(Seed.SQUASH, ((row, squash_col(x)) for x, row, _ in threats if x < 390))
    if not emergency and any(kind == 16 and x < 600 for x, _, kind in threats):
        emergency = plant(Seed.BLOVER, ((row, 8) for row in land))
    if emergency:
        return emergency
    economy = plant(Seed.SUNFLOWER, ((row, col) for col in (0, 1) for row in land))
    if economy:
        return economy
    wet = [(row, 3) for row in pool if row not in covered]
    if wet:
        return plant(Seed.CATTAIL, wet) or plant(Seed.LILYPAD, wet)
    for seed, columns in ((Seed.REPEATER, (2,)), (Seed.TALLNUT, (6,)),
                          (Seed.WINTERMELON, (3, 4, 5)), (Seed.MELONPULT, (3, 4, 5))):
        action = plant(seed, ((row, col) for col in columns for row in by_threat))
        if action:
            return action
    return plant(Seed.REPEATER, ((row, col) for col in (3, 4, 5) for row in by_threat))
