"""Event-based partial port of the Zoysia C4-IO source sequence."""

from .pool import Seed as S
from .v6_knowledge import Zombie as Z
from .v11_expert import plant_action
from .v12_classic import scoped_ladders
from .v13_expert import TrackExpert, visible_state
from .v13_tracks import Move

DIGGER_NEAR_EXIT = {32, 33}  # Native tunneling and rising phases.


class Zoysia(TrackExpert):
    observation = "visible_event"
    # The source gives operators and targets for cherry and jalapeno. These
    # front-pool nuclear cells are local choices checked by engine legality.
    nuclear_cells = ((3, 9), (4, 9), (3, 8), (4, 8))

    def __init__(self):
        super().__init__("zoysia-no-cob")

    def reset(self):
        super().reset()
        self.nuclear_cursor = 0
        self.wave_moves = set()
        self.secondary = None

    def deck(self, state):
        self.preview = dict(state["chooser"]["preview"])
        utility = (S.BLOVER if Z.BALLOON in self.preview else
                   S.SPIKEWEED if Z.ZAMBONI in self.preview else S.PUFFSHROOM)
        return dict(type="choose_cards", cards=[S.DOOMSHROOM, S.LILYPAD, S.INSTANT_COFFEE, S.ICESHROOM,
                    S.CHERRYBOMB, S.JALAPENO, S.SQUASH, S.PUMPKINSHELL, utility, S.IMITATER],
                    imitates=S.DOOMSHROOM)

    def schedule(self, state):
        # Ordinary visible-event observation ignores the V13 timer field.
        self.queued = []
        return None

    def attempt(self, state, kind, seed, destination, delay, event):
        board, tick = state["board"], state["battle_tick"]
        stage, wave = board["stage"], board["wave"]
        origin = self.starts[stage, wave]
        move = Move(kind, tick-origin, delay, delay, destination, seed)
        self.begin(state, (tick, (stage, wave, event), move, origin, origin))
        self.receipts[-1].update(original_relative=None, original_effect=None, trigger=event)
        if self.steps:
            self.next_exact = tick
            return self.dispatch_step(state)
        return None

    def nuclear_target(self, board, seed=S.DOOMSHROOM, require_base=False):
        for shift in range(len(self.nuclear_cells)):
            i = (self.nuclear_cursor+shift) % len(self.nuclear_cells)
            r,c = self.nuclear_cells[i]
            base = any(p["type"] == S.LILYPAD and (p["row"],p["col"]) == (r-1,c-1)
                       for p in board["plant_details"])
            if require_base and not base:
                continue
            if plant_action(board, seed if base else S.LILYPAD, r-1, c-1):
                self.nuclear_cursor = (i+1) % len(self.nuclear_cells)
                return r,c
        return None

    def studio(self, state):
        state = visible_state(state)
        self.executing = None
        if state["phase"] != "battle" or self.steps:
            if state["phase"] == "choose_cards":
                self.secondary = None
            return super().studio(state)
        self.next_exact = None
        board, tick = state["board"], state["battle_tick"]
        stage, wave = board["stage"], board["wave"]
        self.stage = stage
        if self.secondary and self.secondary[:2] != (stage,wave):
            self.secondary = None
        origin = self.starts.get((stage, wave))
        live = [z for z in board["zombie_details"] if not (z["dying"] or z["hypnotized"])]
        current = [z for z in live if z["wave"] == wave-1]
        phase = (wave-1)%4
        ready = {c["type"] for c in board["cards"] if c["available"]}
        diggers = [z for z in live if z["type"] == Z.DIGGER and z["phase"] in DIGGER_NEAR_EXIT
                   and (z["phase"] == 33 or z["x"]+z["velocity_x"]*99 <= 10)]
        if origin is not None and current:
            def go(kind, seed, cell, delay, label):
                self.wave_moves.add((stage, wave, label))
                return self.attempt(state, kind, seed, cell, delay, label)

            if phase == 2 and any(z["row"] == 1 for z in diggers) and (stage,wave,"jalapeno") not in self.wave_moves:
                if not any(r == 1 for r,c in board["ladders"]):
                    for col in range(8, -1, -1):
                        if plant_action(board,S.JALAPENO,1,col):
                            return go("plant", S.JALAPENO, (2,col+1), 99, "jalapeno")
            if (wave in (10,20) or phase == 2) and (stage,wave,"ice") not in self.wave_moves:
                threat = (any(z["type"] == Z.BUNGEE for z in current) if wave in (10,20) else
                          bool(diggers))
                if threat and S.INSTANT_COFFEE in ready:
                    return go("ice", S.ICESHROOM, None, 298, "ice")
            if (wave in (9,10,20) or phase in (0,1)) and (stage,wave,"nuclear") not in self.wave_moves:
                if any(z["x"] < 755 for z in current) and {S.DOOMSHROOM,S.INSTANT_COFFEE} <= ready:
                    if position := self.nuclear_target(board):
                        return go("doom", S.DOOMSHROOM, position, 298, "nuclear")
            if wave in (9,20) and (stage,wave,"nuclear") in self.wave_moves:
                extra = wave == 20 or any(z["type"] == Z.REDEYE for z in current)
                if extra and self.secondary is None and (stage,wave,"imitater") not in self.wave_moves:
                    if position := self.nuclear_target(board, S.IMITATER, require_base=True):
                        self.secondary = (stage,wave,position)
                        return go("plant", S.IMITATER, position, 0, "imitater")
                    if position := self.nuclear_target(board):
                        r,c = position
                        if action := plant_action(board,S.LILYPAD,r-1,c-1):
                            return action
                if self.secondary and self.secondary[:2] == (stage,wave):
                    r,c = self.secondary[2]
                    doom = any(p["type"] == S.DOOMSHROOM and p["asleep"] and (p["row"],p["col"]) == (r-1,c-1)
                               for p in board["plant_details"])
                    if doom and plant_action(board,S.INSTANT_COFFEE,r-1,c-1):
                        self.secondary = None
                        return go("wake_doom", S.DOOMSHROOM, (r,c), 298, "second nuclear")
            if phase == 2 and (stage,wave,"cherry") not in self.wave_moves:
                if any(z["row"] >= 3 and z["x"] < 790 for z in current) and plant_action(board,S.CHERRYBOMB,4,8):
                    return go("plant", S.CHERRYBOMB, (5,9), 99, "cherry")
            if phase == 3:
                for z in live:
                    if z["type"] != Z.ZAMBONI or z["x"] > 660:
                        continue
                    col = max(0,min(8,int(z["x"]-95)//80))
                    for seed in (S.SPIKEWEED, S.SQUASH):
                        if not scoped_ladders(board,z["row"],col,0):
                            if action := plant_action(board,seed,z["row"],col):
                                return action
        return super().studio(state)
