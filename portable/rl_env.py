"""Gymnasium environment for hidden Portable Pool Endless."""

from dataclasses import dataclass
from math import isfinite

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .env import DEFAULT_CONFIG, DEFAULT_EXE, DEFAULT_RUNTIME, PortableEnv, steam_resources
from .pool import Seed


ROWS, COLS = 6, 9
BATTLE_HZ = 100
DECK = (
    Seed.SUNFLOWER, Seed.LILYPAD, Seed.REPEATER, Seed.TALLNUT, Seed.MELONPULT,
    Seed.WINTERMELON, Seed.SQUASH, Seed.PUMPKINSHELL, Seed.CATTAIL, Seed.BLOVER,
)
ZOMBIE_SLOTS, SUN_SLOTS = 128, 64
N_ACTIONS = 1 + len(DECK) * ROWS * COLS
COL_BITS = 1 << np.arange(COLS)


@dataclass(frozen=True)
class RLConfig:
    decision_frames: int = 50
    max_flags: int | None = 100
    max_decisions: int | None = None
    survival_per_second: float = 0.002
    reward_per_flag: float = 1.0
    loss_penalty: float = 2.0
    reward_per_wave: float = 0.
    reward_per_body_hp: float = 0.
    damage_budget_per_wave: float = .01

    def __post_init__(self):
        PortableEnv._validate_frames(self.decision_frames)
        for limit in (self.max_flags, self.max_decisions):
            if limit is not None and (type(limit) is not int or limit <= 0):
                raise ValueError("Episode limits must be positive integers or None")
        for weight in (self.survival_per_second, self.reward_per_flag, self.loss_penalty,
                       self.reward_per_wave, self.reward_per_body_hp, self.damage_budget_per_wave):
            if not isfinite(weight) or weight < 0:
                raise ValueError("Reward weights must be finite and nonnegative")


def absolute_wave(board):
    return (board["stage"] - 1) * board["waves_per_stage"] + board["wave"]


class DamageReward:
    """Count new body HP lows on continuously observed, living hostile entities."""

    def __init__(self, config):
        self.config = config
        self.low_hp = {}
        self.spent = 0.

    def advance(self, board, waves):
        current = {}
        damage = 0
        for z in board["zombie_details"]:
            if z["dying"] or z["hypnotized"] or z["hp"] <= 0:
                continue
            identity = (z["id"], z["type"], z["max_hp"], z["wave"])
            hp = min(z["hp"], self.low_hp.get(identity, z["hp"]))
            current[identity] = hp
            damage += self.low_hp.get(identity, hp) - hp
        self.low_hp = current
        reward = min(damage * self.config.reward_per_body_hp,
                     max(0., self.config.damage_budget_per_wave - self.spent))
        self.spent = 0. if waves else self.spent + reward
        return damage, reward


def action_id(slot, row, col):
    if not (0 <= slot < len(DECK) and 0 <= row < ROWS and 0 <= col < COLS):
        raise ValueError("Plant action coordinates are outside the fixed loadout or board")
    return 1 + (slot * ROWS + row) * COLS + col


def action_mask(state):
    mask = np.zeros(N_ACTIONS, dtype=np.int8)
    if state["phase"] == "battle" and state["legal"]["advance"] and not state["terminated"]:
        mask[0] = 1
        cells = mask[1:].reshape(len(DECK), ROWS, COLS)
        for card in state["board"]["cards"]:
            if card["available"]:
                rows = np.asarray(card["plant_rows"])[:, None]
                cells[card["slot"]] = (rows & COL_BITS) != 0
    return mask


def _scale(value, typical):
    """Bound a nonnegative count without clipping its high end."""
    value = max(0, value)
    return value / (value + typical)


def _clamp(value, minimum, maximum):
    return (min(maximum, max(minimum, value)) - minimum) / (maximum - minimum)


def _encode(state, steps):
    board = state["board"]
    plant_codes = np.full((ROWS, COLS, 3, 4), -1, np.int32)
    plants = np.zeros((ROWS, COLS, 3, 4), np.float32)
    plant_overflow = 0
    for plant in sorted(board["plant_details"], key=lambda p: p["id"]):
        seed = plant["type"]
        effective = plant["imitates"] if seed == Seed.IMITATER else seed
        layer = 0 if effective in (Seed.LILYPAD, Seed.FLOWERPOT) else 2 if effective == Seed.PUMPKINSHELL else 1
        cell = (plant["row"], plant["col"], layer)
        plant_overflow += int(plants[cell][0])
        plant_codes[cell] = [seed, plant["imitates"], plant["state"], plant["bungee_state"]]
        plants[cell] = [1, _clamp(plant["hp"], 0, max(1, plant["max_hp"])),
                        _scale(plant["state_ticks"], 500), plant["asleep"]]

    zombie_codes = np.full((ZOMBIE_SLOTS, 2), -1, np.int32)
    zombies = np.zeros((ZOMBIE_SLOTS, 16), np.float32)
    zombie_mask = np.zeros(ZOMBIE_SLOTS, np.int8)
    enemies = sorted(board["zombie_details"],
                     key=lambda z: (z["dying"] or z["hypnotized"], z["x"], z["row"], z["id"]))
    for index, z in enumerate(enemies[:ZOMBIE_SLOTS]):
        zombie_mask[index] = 1
        zombie_codes[index] = [z["type"], z["phase"]]
        zombies[index] = [
            _clamp(z["row"], 0, ROWS - 1), _clamp(z["x"], -250, 1000),
            _clamp(z["y"], -100, 650), _clamp(z["altitude"], -100, 300),
            _clamp(z["hp"], 0, max(1, z["max_hp"])), _scale(z["max_hp"], 1000),
            *(_scale(z[key], 1000) for key in ("helmet_hp", "shield_hp", "flying_hp")),
            z["dying"], z["eating"], z["hypnotized"], z["in_pool"],
            *(_scale(z[key], 500) for key in ("chilled_ticks", "frozen_ticks", "buttered_ticks")),
        ]

    card_codes = np.full((len(DECK), 2), -1, np.int32)
    cards = np.zeros((len(DECK), 4), np.float32)
    for card in board["cards"]:
        slot = card["slot"]
        card_codes[slot] = [card["type"], card["imitates"]]
        cards[slot] = [_scale(card["cost"], 250), _scale(card["cooldown"], 1000),
                       card["active"], card["available"]]

    sun_motion = np.full(SUN_SLOTS, -1, np.int32)
    sun = np.zeros((SUN_SLOTS, 4), np.float32)
    sun_mask = np.zeros(SUN_SLOTS, np.int8)
    pickups = sorted(board["sun_pickups"], key=lambda s: (not s["collectible"], s["x"], s["y"], s["id"]))
    for index, s in enumerate(pickups[:SUN_SLOTS]):
        sun_mask[index] = 1
        sun_motion[index] = s["motion"]
        sun[index] = [_clamp(s["x"], -250, 1000), _clamp(s["y"], -100, 650),
                      _scale(s["value"], 25), s["collectible"]]

    mower_codes = np.full((ROWS, 2), -1, np.int32)
    mowers = np.zeros((ROWS, 3), np.float32)
    for mower in board["mowers"]:
        if mower["present"]:
            row = mower["row"]
            mower_codes[row] = [mower["type"], mower["state"]]
            mowers[row] = [1, _clamp(mower["x"], -250, 1000), mower["visible"]]

    obs = {
        "plant_codes": plant_codes, "plants": plants,
        "pool_rows": np.asarray([row == "pool" for row in board["terrain"]], dtype=np.int8),
        "zombie_codes": zombie_codes, "zombies": zombies, "zombie_mask": zombie_mask,
        "card_codes": card_codes, "cards": cards,
        "sun_motion": sun_motion, "sun": sun, "sun_mask": sun_mask,
        "mower_codes": mower_codes, "mowers": mowers,
        "global": np.asarray([
            .5 + .5 * board["sun"] / (abs(board["sun"]) + 500), _scale(board["sun_pending"], 100),
            _scale(board["flags"], 20), _scale(board["stage"] - 1, 10),
            _clamp(board["wave"], 0, max(1, board["waves_per_stage"])),
            _scale(board["stage_end_countdown"], 500), _scale(state["battle_tick"], 50000),
            _scale(steps, 1000), state["terminated"],
        ], dtype=np.float32),
    }
    overflow = {
        "plants": plant_overflow,
        "zombies": max(0, len(enemies) - ZOMBIE_SLOTS),
        "sun": max(0, len(pickups) - SUN_SLOTS),
    }
    return obs, overflow


class PoolEndlessEnv(gym.Env):
    """One episode spans all survival stages up to loss or a configured limit."""

    metadata = {"render_modes": []}

    def __init__(self, resources=None, *, exe=DEFAULT_EXE, runtime=DEFAULT_RUNTIME, config=None, managed=False,
                 render="hidden"):
        super().__init__()
        if render not in ("hidden","hidden-draw"):
            raise ValueError("PoolEndlessEnv supports hidden state sampling and hidden rendering for parity checks")
        self.config = RLConfig() if config is None else config
        self._engine = PortableEnv(
            exe, steam_resources(DEFAULT_CONFIG) if resources is None else resources,
            runtime=runtime, render=render, scenario="pool_endless", managed=managed,
        )
        self._state = None
        self._mask = None
        self._done = True
        self._steps = 0
        self._engine_seed = None
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Dict({
            name: spaces.Box(low, high, shape=shape, dtype=dtype)
            for dtype, low, high, tensors in (
                (np.float32, 0., 1., {
                    "plants": (ROWS, COLS, 3, 4), "zombies": (ZOMBIE_SLOTS, 16), "cards": (len(DECK), 4),
                    "sun": (SUN_SLOTS, 4), "mowers": (ROWS, 3), "global": (9,),
                }),
                (np.int32, -1, np.iinfo(np.int32).max, {
                    "plant_codes": (ROWS, COLS, 3, 4), "zombie_codes": (ZOMBIE_SLOTS, 2),
                    "card_codes": (len(DECK), 2), "sun_motion": (SUN_SLOTS,), "mower_codes": (ROWS, 2),
                }),
                (np.int8, 0, 1, {"pool_rows": (ROWS,), "zombie_mask": (ZOMBIE_SLOTS,), "sun_mask": (SUN_SLOTS,)}),
            )
            for name, shape in tensors.items()
        })

    def _observation(self):
        obs, overflow = _encode(self._state, self._steps)
        self._mask = action_mask(self._state)
        board = self._state["board"]
        return obs, {
            "action_mask": self._mask.copy(), "overflow": overflow, "seed": self._engine_seed,
            "stage": board["stage"], "flags": board["flags"], "battle_tick": self._state["battle_tick"],
            "phase": self._state["phase"], "end_reason": self._state["end_reason"],
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._done = True
        self._steps = 0
        # Preserve the normal direct Portable seed for unsigned 32-bit inputs.
        self._engine_seed = (int(seed) if seed is not None and 0 <= seed <= 0xFFFFFFFF
                             else int(self.np_random.integers(0, 2**32)))
        try:
            self._engine.reset(seed=self._engine_seed)
            self._state = self._engine.choose_cards(DECK)
            self._damage = None
            if self.config.reward_per_body_hp:
                self._damage = DamageReward(self.config)
                self._damage.advance(self._state["board"], 0)
            result = self._observation()
        except BaseException:
            self.close()
            raise
        self._done = False
        return result

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset() before stepping a new episode")
        if not self.action_space.contains(action):
            raise ValueError(f"Expected a discrete action in 0..{N_ACTIONS - 1}")
        action = int(action)
        valid = bool(self._mask[action])
        plant = None
        if action and valid:
            slot, cell = divmod(action - 1, ROWS * COLS)
            row, col = divmod(cell, COLS)
            plant = {"type": "plant", "slot": slot, "row": row, "col": col}

        previous = self._state
        state = previous
        try:
            if any(s["collectible"] for s in previous["board"]["sun_pickups"]):
                # Apply the masked action first. Auto-collection cannot finance that choice.
                if plant:
                    state = self._engine.act(plant)
                if any(s["collectible"] for s in state["board"]["sun_pickups"]):
                    plant = {"type": "collect_sun"}
                else:
                    plant = None
            state = self._engine.step(plant, self.config.decision_frames)
            if state["stop"] not in {"limit", "phase", "terminal"}:
                raise RuntimeError(f"Unexpected battle stop: {state['stop']}")
            stage_ended = state["phase"] == "intro"
            if stage_ended:
                self._engine.wait_for_cards()
                state = self._engine.choose_cards(DECK)
            if state["phase"] != "battle" and not state["terminated"]:
                raise RuntimeError(f"Unexpected Pool Endless phase: {state['phase']}")
        except BaseException:
            self.close()
            raise

        self._steps += 1
        self._state = state
        board = state["board"]
        frames = state["battle_tick"] - previous["battle_tick"]
        flags = board["flags"] - previous["board"]["flags"]
        terminated = bool(state["terminated"])
        limit = None
        if not terminated:
            if self.config.max_flags is not None and board["flags"] >= self.config.max_flags:
                limit = "flag_limit"
            elif self.config.max_decisions is not None and self._steps >= self.config.max_decisions:
                limit = "decision_limit"
        self._done = terminated or limit is not None
        reward_parts = {
            "survival": self.config.survival_per_second * frames / BATTLE_HZ,
            "flags": self.config.reward_per_flag * flags,
            "loss": -self.config.loss_penalty if terminated else 0.,
        }
        waves = max(0, absolute_wave(board) - absolute_wave(previous["board"]))
        damage = 0
        if self.config.reward_per_wave:
            reward_parts["waves"] = self.config.reward_per_wave * waves
        if self._damage is not None:
            damage, reward_parts["damage"] = self._damage.advance(board, waves)
        obs, info = self._observation()
        info.update(advanced_frames=frames, flags_gained=flags, stage_ended=stage_ended, invalid_action=not valid,
                    truncation_reason=limit, reward_parts=reward_parts, waves_gained=waves, observed_body_damage=damage)
        return obs, sum(reward_parts.values()), terminated, limit is not None, info

    def close(self):
        self._done = True
        self._engine.close()

    def __exit__(self, exc_type, *_):
        self._done = True
        self._engine.close(graceful=exc_type is None)
