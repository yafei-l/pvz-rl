"""Versioned Pool Endless observation and action interface."""

from dataclasses import dataclass

import numpy as np

from .env import DEFAULT_CONFIG, DEFAULT_EXE, PortableEnv, steam_resources
from .pool import Seed
from .rl_env import COLS, ROWS, _encode, _scale


VERSION = 3
N_CELLS = ROWS * COLS
SLOTS = 10
PHASES = ("battle", "choose_cards", "intro", "lost")
KINDS = ("wait", "plant", "shovel", "aim_cob", "fire_cob", "cancel_cursor",
         "pick_card", "unpick_card", "commit_cards", "collect_sun")
TERRAINS = ("inactive", "land", "pool", "roof")
CELL_BITS = 1 << np.arange(COLS)


@dataclass(frozen=True)
class Action:
    kind: str
    slot: int = -1
    row: int = -1
    col: int = -1
    seed: int = -1
    imitates: int = -1

    def vector(self):
        return (KINDS.index(self.kind), self.slot, self.row, self.col, self.seed, self.imitates)


ACTIONS = (
    Action("wait"),
    *(Action("plant", slot, row, col) for slot in range(SLOTS) for row in range(ROWS) for col in range(COLS)),
    *(Action(kind, row=row, col=col) for kind in ("shovel", "aim_cob", "fire_cob")
      for row in range(ROWS) for col in range(COLS)),
    Action("cancel_cursor"),
    *(Action("pick_card", seed=seed) for seed in range(48)),
    *(Action("pick_card", seed=48, imitates=seed) for seed in range(40)),
    *(Action("unpick_card", seed=seed) for seed in range(49)),
    Action("commit_cards"), Action("collect_sun"),
)
ACTION_ID = {action: index for index, action in enumerate(ACTIONS)}
N_ACTIONS = len(ACTIONS)


def action_mask(state, auto_sun=True):
    mask = np.zeros(N_ACTIONS, dtype=np.bool_)

    def allow(action):
        mask[ACTION_ID[action]] = True

    if state["terminated"]:
        return mask
    legal = state["legal"]
    if state["phase"] == "choose_cards" and legal["choose_cards"]:
        chooser = state["chooser"]
        selected = {card[0] for card in chooser["selected"]}
        available = set(chooser["available"])
        for seed in selected:
            allow(Action("unpick_card", seed=seed))
        if len(selected) == chooser["slots"]:
            allow(Action("commit_cards"))
        else:
            for seed in available - selected:
                if seed == Seed.IMITATER:
                    for target in sorted(available.intersection(range(40))):
                        allow(Action("pick_card", seed=seed, imitates=target))
                else:
                    allow(Action("pick_card", seed=seed))
    elif state["phase"] == "battle" and legal["advance"]:
        allow(Action("wait"))
        board = state["board"]
        if legal["cancel_cursor"]:
            allow(Action("cancel_cursor"))
        if not auto_sun and any(s["collectible"] for s in board["sun_pickups"]):
            allow(Action("collect_sun"))
        plant_masks = mask[1:1 + SLOTS * N_CELLS].reshape(SLOTS, ROWS, COLS)
        for card in board["cards"]:
            plant_masks[card["slot"]] = np.asarray(card["plant_rows"])[:, None] & CELL_BITS
        for kind, key in (("shovel", "shovel_rows"), ("fire_cob", "cob_target_rows")):
            start = ACTION_ID[Action(kind, row=0, col=0)]
            mask[start:start + N_CELLS] = (np.asarray(legal[key])[:, None] & CELL_BITS).ravel()
        for plant in board["plant_details"]:
            if plant["can_aim_cob"]:
                allow(Action("aim_cob", row=plant["row"], col=plant["col"]))
    return mask


def execute(engine, state, action):
    """Apply one explicit action. Timing remains a caller decision."""
    if action.kind == "wait":
        return state
    if action.kind in {"pick_card", "unpick_card", "commit_cards"}:
        parts = [action.kind]
        if action.kind != "commit_cards":
            parts.append(str(action.seed))
        if action.imitates >= 0:
            parts.append(str(action.imitates))
        return engine._call(" ".join(parts))
    return engine.act(battle_command(state, action))


def battle_command(state, action):
    if action.kind == "wait":
        return None
    payload = {"type": action.kind}
    if action.kind == "aim_cob":
        payload["id"] = next(p["id"] for p in state["board"]["plant_details"]
                             if p["can_aim_cob"] and (p["row"], p["col"]) == (action.row, action.col))
    elif action.kind in {"plant", "shovel", "fire_cob"}:
        payload.update(row=action.row, col=action.col)
        if action.kind == "plant":
            payload["slot"] = action.slot
    return payload


def encode(state, *, auto_sun=True):
    """Encode only player-observable quantities and derived engine legality."""
    base = _encode(state, 0)[0]
    board = state["board"]
    codes = np.full((ROWS, COLS, 5, 3), -1, np.int16)
    plants = np.zeros((ROWS, COLS, 5, 5), np.float32)
    aim = state["cob_aim"]
    aimed_cell = (-1, -1)
    for plant in sorted(board["plant_details"], key=lambda p: p["id"]):
        seed = plant["type"]
        effective = plant["imitates"] if seed == Seed.IMITATER else seed
        layer = 0 if effective in {Seed.LILYPAD, Seed.FLOWERPOT} else 2 if effective == Seed.PUMPKINSHELL else 1
        layer = 3 if effective == Seed.INSTANT_COFFEE else 4 if not plant["grounded"] else layer
        row, col = plant["row"], plant["col"]
        if not (0 <= row < ROWS and 0 <= col < COLS):
            continue
        if aim and plant["id"] == aim["id"]:
            aimed_cell = (row, col)
        for offset in range(2 if effective == Seed.COBCANNON and col + 1 < COLS else 1):
            key = (row, col + offset, layer)
            codes[key] = [seed, plant["imitates"], plant["state"]]
            plants[key] = [plant["hp"] / max(1, plant["max_hp"]), _scale(plant["state_ticks"], 500),
                           plant["asleep"], plant["can_aim_cob"], offset]
    grid = np.zeros((ROWS, COLS, 3), np.uint8)
    for row, col, kind in board["obstacles"]:
        if 0 <= row < ROWS and 0 <= col < COLS:
            grid[row, col] = [kind == 1, kind == 2, kind == 3]
    chooser = state["chooser"]
    candidates = np.zeros(49, np.uint8)
    selected = np.full((SLOTS, 2), -1, np.int16)
    preview = np.zeros(64, np.uint8)
    if chooser:
        candidates[chooser["available"]] = 1
        if chooser["selected"]:
            selected[:len(chooser["selected"])] = chooser["selected"]
        for kind, count in chooser["preview"]:
            preview[kind] = count
    globals_ = np.asarray([
        _scale(board["sun"], 500), _scale(board["sun_pending"], 100),
        _scale(board["flags"], 10), _scale(board["stage"], 5),
        board["wave"] / max(1, board["waves_per_stage"]), board["night"],
        *(state["phase"] == phase for phase in PHASES), auto_sun,
        (aimed_cell[0] + 1) / ROWS, (aimed_cell[1] + 1) / COLS, _scale(aim["guard_ticks"], 25) if aim else 0,
    ], np.float32)
    return {**{key: base[key] for key in ("card_codes", "cards", "zombie_codes", "zombies", "zombie_mask",
                                          "mowers", "mower_codes", "sun", "sun_mask", "sun_motion")},
            "plant_codes": codes, "plants": plants, "grid": grid, "global": globals_,
            "terrain": np.asarray([TERRAINS.index(t) for t in board["terrain"]], np.uint8),
            "candidates": candidates, "selected": selected, "preview": preview}


@dataclass
class Transition:
    state: dict
    action: int
    reward: float
    next_state: dict
    terminated: bool
    truncated: bool
    action_mask: np.ndarray
    next_action_mask: np.ndarray
    elapsed_frames: int
    phase: str
    policy_source: str
    version: int = VERSION
    reward_parts: tuple = ()
    ticks: int = 1
    stage: int = 0
    flags: int = 0
    battle_tick: int = 0


class PoolV3:
    """Phase-aware environment. Each step emits the offline replay contract."""

    def __init__(self, *, exe=DEFAULT_EXE, config=DEFAULT_CONFIG, decision_frames=50, auto_sun=True, max_flags=100):
        PortableEnv._validate_frames(decision_frames)
        self.engine = PortableEnv(exe, steam_resources(config), scenario="pool_endless", managed=True)
        self.frames = decision_frames
        self.auto_sun = auto_sun
        self.max_flags = max_flags
        self.state = None
        self.done = True

    def reset(self, seed=None):
        self.state = self.engine.reset(seed)
        self.observation = encode(self.state, auto_sun=self.auto_sun)
        self.mask = action_mask(self.state, self.auto_sun)
        self.done = False
        return self.observation, self.mask

    def action_masks(self):
        return np.zeros(N_ACTIONS, bool) if self.done else self.mask

    def step(self, index, *, policy_source="unspecified", forced_wait=1, truncate=False):
        index = int(index)
        mask = self.action_masks()
        if not 0 <= index < N_ACTIONS or not mask[index]:
            raise ValueError(f"Illegal V3 action {index}")
        initial = self.state
        ticks = 1
        if initial["phase"] == "battle":
            command = battle_command(initial, ACTIONS[index])
            collect = self.auto_sun and any(s["collectible"] for s in initial["board"]["sun_pickups"])
            if command is not None and collect:
                self.state = self.engine.act(command)
                command = None
            self.state = self.engine.step({"type": "collect_sun"} if collect else command, self.frames)
            while (not truncate and index == 0 and mask.sum() == 1 and ticks < forced_wait
                   and self.state["stop"] == "limit"
                   and self.state["phase"] == "battle" and not self.state["terminated"]
                   and (self.max_flags is None or self.state["board"]["flags"] < self.max_flags)
                   and self.state["board"]["flags"] == initial["board"]["flags"]
                   and action_mask(self.state, self.auto_sun).sum() == 1):
                collect = self.auto_sun and any(s["collectible"] for s in self.state["board"]["sun_pickups"])
                self.state = self.engine.step({"type": "collect_sun"} if collect else None, self.frames)
                ticks += 1
            if self.state["phase"] == "intro":
                self.state = self.engine.wait_for_cards()
        else:
            self.state = execute(self.engine, initial, ACTIONS[index])
            if ACTIONS[index].kind == "commit_cards":
                self.state = self.engine.advance_ui(20000)
        elapsed = self.state["battle_tick"] - initial["battle_tick"]
        flags = self.state["board"]["flags"]
        terminated = self.state["terminated"]
        truncated = not terminated and (truncate or (self.max_flags is not None and flags >= self.max_flags))
        next_mask = action_mask(self.state, self.auto_sun)
        next_obs = encode(self.state, auto_sun=self.auto_sun)
        parts = (flags - initial["board"]["flags"], elapsed * .00002, -2 * terminated)
        if elapsed < 0 or (initial["phase"] == "battle" and elapsed == 0 and not terminated):
            raise RuntimeError("Portable did not advance battle time")
        transition = Transition(self.observation, index, sum(parts), next_obs, terminated, truncated, mask,
                                next_mask, elapsed, initial["phase"], policy_source, reward_parts=parts,
                                ticks=ticks, stage=initial["board"]["stage"], flags=initial["board"]["flags"],
                                battle_tick=initial["battle_tick"])
        self.observation, self.mask = next_obs, next_mask
        self.done = terminated or truncated
        return transition

    def close(self):
        self.engine.close()
