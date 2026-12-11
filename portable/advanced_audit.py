"""Per-episode reward, progress, economy and defense diagnostics."""

from collections import Counter

import numpy as np

from .rl_env import BATTLE_HZ, COLS, DECK, ROWS
from .pool import Seed


ATTACKERS = (Seed.REPEATER, Seed.MELONPULT, Seed.WINTERMELON, Seed.CATTAIL)


class EpisodeAudit:
    def __init__(self, tick):
        self.start_tick = self.wave_tick = tick
        self.wave_intervals = []
        self.rewards = Counter()
        self.placements = Counter()
        self.damage = self.high_sun = self.no_fire = self.coverage = self.steps = 0
        self.plant_opportunities = self.waits = 0

    def record(self, action, can_plant, obs, info):
        for name, amount in info["reward_parts"].items():
            self.rewards[name] += amount
        self.steps += 1
        self.plant_opportunities += bool(can_plant)
        self.waits += bool(can_plant) and action == 0
        self.damage += info["observed_body_damage"]
        self.high_sun += bool(obs["global"][0] >= .75)
        attacking = np.isin(obs["plant_codes"][..., 0], ATTACKERS).any(axis=(1, 2))
        self.coverage += int(attacking.sum())
        self.no_fire += not attacking.any()
        if action:
            self.placements[DECK[(action - 1) // (ROWS * COLS)].name] += 1
        if info["waves_gained"]:
            self.wave_intervals.append((info["battle_tick"] - self.wave_tick) / BATTLE_HZ)
            self.wave_tick = info["battle_tick"]

    def result(self, tick):
        return {"reward_parts": dict(self.rewards), "observed_body_damage": self.damage,
                "placements": dict(self.placements), "decisions_sun_at_least_500": self.high_sun,
                "decisions_without_persistent_fire": self.no_fire, "persistent_fire_lane_steps": self.coverage,
                "plant_opportunities": self.plant_opportunities, "waits_when_plant_legal": self.waits,
                "wave_intervals_seconds": self.wave_intervals, "tail_wave_seconds": (tick - self.wave_tick) / BATTLE_HZ}


def winner(state):
    return next(({"row": z["row"], "type": z["type"]}
                 for z in state["board"]["zombie_details"] if z["wave"] == -4), None)
