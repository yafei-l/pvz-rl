"""Visible-event P4/P6 adaptations for the verified community presets."""

from collections import defaultdict
from functools import lru_cache
import json

from .pool import Seed as S
from .storage import ROOT
from .v6_knowledge import UPGRADES, Zombie as Z
from .v11_lineups import cells, ladder_cells


TACTICS = ROOT / "configs/v11-tactics.json"


@lru_cache
def tactics():
    return json.loads(TACTICS.read_text(encoding="utf-8"))["mature_presets"]


def plant_action(board, seed, row, col):
    for card in board["cards"]:
        if card["type"] == seed and card["available"] and card["plant_rows"][row] & (1 << col):
            return {"type": "plant", "slot": card["slot"], "row": row, "col": col}
    return None


class MatureExpert:
    def __init__(self, lineup, precision="T1", reference="dancer", ladders=True, *, layout_only=False):
        self.lineup = lineup
        self.precision = precision
        self.reference = reference
        self.tactics = tactics()[lineup]
        self.period = None if layout_only else self.tactics["pair_period_frames"]
        self.ladders = ladders
        self.targets = cells(lineup)
        top = [(r, c) for r, c, p in self.targets if r < 3 and p["cob"] == "left"]
        bottom = [(r, c) for r, c, p in self.targets if r >= 3 and p["cob"] == "left"]
        self.groups = tuple(zip(top, reversed(bottom), strict=True))
        self.reset()

    def reset(self):
        self.group = 0
        self.pending = []
        self.next_exact = None
        self.last_group = None
        self.wave = None
        self.stage = None
        self.wave_tick = 0
        self.scheduled = []
        self.awaiting_impact = defaultdict(list)
        self.last_impact = None
        self.last_shot = None
        self.last_loss = None

    def observe_events(self, events):
        for e in events:
            tick, kind, ident, seed, row, col = e[:6]
            if kind == "wave_spawn":
                self.wave, self.stage, self.wave_tick = e[6], e[7], tick
            elif kind == "cob_fire":
                self.last_shot = dict(frame=tick, cannon=[row + 1, col + 1], mouse=e[6:8])
                record = self.scheduled[-1] if self.scheduled else None
                if record and record["operation"] == "fire" and record["cannon_id"] == ident:
                    record.update(actual_frame=tick, error_frames=tick-record["planned_frame"], reason=None)
                    self.awaiting_impact[ident].append(record)
            elif kind == "cob_impact":
                queue = self.awaiting_impact[e[10]]
                if queue:
                    queue.pop(0).update(effect_frame=tick, impact_x=e[6])
                self.last_impact = dict(frame=tick, row=row + 1, projectile_x=e[6])
            elif kind == "plant_loss" and seed in (S.COBCANNON, S.WINTERMELON, S.GLOOMSHROOM, S.TWINSUNFLOWER):
                self.last_loss = dict(frame=tick, cell=[row+1, col+1], plant=S(seed).name, cause=e[9])

    def deck(self, state):
        board = state["board"]
        preview = {kind for kind, count in state["chooser"]["preview"] if count}
        existing = {(p["row"], p["col"], p["type"]) for p in board["plant_details"]}
        deck = [S.PUMPKINSHELL, S.CHERRYBOMB]
        if Z.BALLOON in preview:
            deck.append(S.BLOVER)
        for seed in (S.COBCANNON, S.GLOOMSHROOM, S.WINTERMELON, S.TWINSUNFLOWER, S.UMBRELLA):
            missing = board["stage"] > 1 and any(p["plant"] == seed.name and (r,c,seed) not in existing
                                                 for r,c,p in self.targets)
            if missing:
                need = [*UPGRADES.get(seed, ()), seed]
                if seed == S.GLOOMSHROOM:
                    need.append(S.INSTANT_COFFEE)
                if len(set([*deck, *need])) <= 9:
                    deck.extend(need)
        fallback = [S.LILYPAD, S.KERNELPULT, S.COBCANNON, S.FUMESHROOM, S.GLOOMSHROOM,
                    S.INSTANT_COFFEE, S.TANGLEKELP, S.BLOVER, S.ICESHROOM, S.SQUASH, S.WALLNUT]
        return list(dict.fromkeys([*deck, *fallback]))[:10]

    def studio(self, state):
        if state["phase"] == "choose_cards":
            self.pending.clear()
            self.next_exact = None
            self.last_group = None
            return {"type": "choose_cards", "cards": self.deck(state)}
        if state["phase"] != "battle" or self.period is None:
            return None
        tick = state["battle_tick"]
        if self.pending and (self.next_exact is None or tick >= self.next_exact):
            return self.cannon_action(state)
        board = state["board"]
        zombies = [z for z in board["zombie_details"] if not z["dying"] and not z["hypnotized"]]
        if any(z["type"] == Z.BALLOON and z["x"] < 390 for z in zombies):
            for r, c, _ in reversed(self.targets):
                if (action := plant_action(board, S.BLOVER, r, c)):
                    return action
        if self.pending:
            return None
        wave = self.wave if board["stage"] == self.stage else 0
        since_wave = tick - self.wave_tick
        due = self.last_group is None or tick >= self.last_group + self.period
        turning = any(z["type"] == Z.DANCER and z["dancer_turning"] and z["wave"] == wave-1 for z in zombies)
        dancers = any(z["type"] == Z.DANCER and z["wave"] == wave-1 for z in zombies)
        # Community gives a visible turn reference and a period. The no-dancer
        # and new-wave offsets here are observable-event adaptations.
        late = self.last_group is not None and self.wave_tick <= self.last_group
        from_wave = 0 if self.lineup == "classic-twelve" else self.tactics.get("no_dancer_wave_age",280)
        timed = since_wave >= from_wave or late
        if self.reference == "dancer" and dancers and not late:
            timed = turning or since_wave >= self.tactics.get("dancer_fallback_age",550)
        if wave and due and timed and zombies:
            if self.plan_pair(state, tick, "dancer_turn" if turning else "repeat" if late else "observed_wave"):
                return self.cannon_action(state)
        return self.maintenance(state, zombies)

    def plan_pair(self, state, tick, trigger):
        plants = {(p["row"], p["col"]): p for p in state["board"]["plant_details"]
                  if p["type"] == S.COBCANNON and p["can_aim_cob"]}
        ranked = [((self.group + i) % len(self.groups)) for i in range(len(self.groups))]
        chosen = next((i for i in ranked if all(cell in plants for cell in self.groups[i])), None)
        if chosen is None:
            return False
        col = self.tactics["target_column"]
        self.last_group = tick
        self.group = (chosen + 1) % len(self.groups)
        stride = 50 if self.precision == "T0" else 0
        rows = (r-1 for r in self.tactics["target_rows"])
        for number, (target_r, key) in enumerate(zip(rows, self.groups[chosen], strict=True)):
            for part, operation in enumerate(("aim", "fire")):
                self.pending.append(dict(operation=operation, cannon_id=plants[key]["id"],
                                         cannon=[key[0]+1, key[1]+1], target=[target_r+1, col],
                                         planned_frame=tick + (number*2+part)*stride, actual_frame=None,
                                         effect_frame=None, error_frames=None, group=chosen+1,
                                         trigger=trigger, wave=self.wave, stage=self.stage, reason=None))
        self.next_exact = tick if self.precision == "T1" else None
        return True

    def cannon_action(self, state):
        tick = state["battle_tick"]
        task = self.pending[0]
        ident = task["cannon_id"]
        source = next((p for p in state["board"]["plant_details"] if p["id"] == ident), None)
        aim = state["cob_aim"]
        if task["operation"] == "aim":
            action = {"type": "aim_cob", "id": ident} if source and source["can_aim_cob"] else None
        else:
            row, col = task["target"]
            x = round(col * 80)
            r, c = task["cannon"]
            dy = abs(row-r) * 85
            if aim and aim["id"] == ident and (x-c*80)**2+dy**2 < 100**2 and aim["guard_ticks"] > 0:
                if self.precision == "T1":
                    self.next_exact = tick + aim["guard_ticks"]
                task["reason"] = "native 30-frame misclick guard"
                return None
            action = {"type": "fire_cob_pixel", "row": row-1, "x": x} if source and aim and aim["id"] == ident else None
        self.scheduled.append(self.pending.pop(0))
        self.next_exact = tick if self.pending and self.precision == "T1" else None
        if not action:
            task["reason"] = "cannon unavailable or cursor lost"
            return {"type": "cancel_cursor"} if aim else None
        if task["operation"] == "aim":
            task.update(actual_frame=tick, effect_frame=tick, error_frames=tick-task["planned_frame"])
        return action

    def maintenance(self, state, zombies):
        board = state["board"]
        plants = {(p["row"], p["col"], p["type"]): p for p in board["plant_details"]}
        ladders = {tuple(cell) for cell in board["ladders"]}
        for r, c, cell in self.targets:
            if not cell["pumpkin"] or (r,c) in ladders:
                continue
            shell = plants.get((r,c,S.PUMPKINSHELL))
            if not shell or shell["hp"] <= shell["max_hp"] // 3:
                if (action := plant_action(board, S.PUMPKINSHELL, r, c)):
                    return action
        for r, c, cell in self.targets:
            if not cell["plant"] or cell["plant"] == "SPIKEROCK":
                continue
            seed = S[cell["plant"]]
            current = plants.get((r,c,seed))
            if current:
                if current["asleep"] and cell["asleep"] is False:
                    if (action := plant_action(board, S.INSTANT_COFFEE, r, c)):
                        return action
                continue
            if any(z["row"] == r and z["rect"][0] <= c*80+160 and z["rect"][0] >= c*80
                   for z in zombies):
                continue
            needs = []
            for offset, predecessor in enumerate(UPGRADES.get(seed, (seed,))):
                if cell["base"] and not (r,c+offset,S.LILYPAD) in plants:
                    needs.append((S.LILYPAD, c+offset))
                if not (r,c+offset,predecessor) in plants:
                    needs.append((predecessor, c+offset))
            needs.append((seed,c))
            for kind, col in needs:
                if (action := plant_action(board, kind, r, col)):
                    return action
        return None

    def status(self, state):
        current = {tuple(cell) for cell in state["board"]["ladders"]}
        return dict(period_frames=self.period, next_group=self.group + 1,
                    next_shot_frame=next((p["planned_frame"] for p in self.pending if p["operation"]=="fire"),
                                         None if self.last_group is None else self.last_group+self.period),
                    last_shot=self.last_shot, last_impact=self.last_impact, last_loss=self.last_loss,
                    missing_ladders=sorted([r+1,c+1] for r,c in ladder_cells(self.lineup)-current))
