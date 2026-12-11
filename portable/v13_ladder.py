"""Prepare one classic-eight half at a time and reuse V12 native placement."""

from .pool import Seed as S
from .v6_knowledge import BoardFacts, Zombie as Z
from .v3_env import ACTIONS
from .v7_tactics import CELL_X
from .v11_expert import plant_action
from .v11_lineups import cells
from .v12_classic import CORE, Classic, Route, TARGETS, shovel_action
from .v12_ladder_trials import PRECURSOR, order
from .v13_expert import visible_state


class HalfRoute(Route):
    def __init__(self, settings):
        super().__init__(settings)
        self.half = None
        self.guide_first = None
        self.evidence = {}
        self.shell_jobs = {}

    @property
    def shell_due(self):
        return min((job[0] for job in self.shell_jobs.values()), default=None)

    def clear(self, reason):
        if self.guide_first:
            self.cleanup.add(self.guide_first)
        self.guide_first = None
        super().clear(reason)

    def observe_events(self, events):
        for e in events:
            frame, kind, ident, seed, row, col = e[:6]
            cell = (row, col)
            if kind == "ladder_started" and cell in TARGETS and self.half == int(row > 3):
                self.shell_jobs[cell] = (frame+2, ident)
            elif kind in {"ladder_added", "ladder_lost"}:
                self.shell_jobs.pop(cell, None)
            if seed == Z.LADDER and kind in {"zombie_death", "zombie_removed", "ladder_started"}:
                if ident in self.candidates or kind == "ladder_started":
                    entry = self.evidence.setdefault(ident, {})
                    if kind == "ladder_started":
                        entry["started_at"] = (row, col)
                        if self.target is not None and self.carrier == ident and self.target != (row, col):
                            self.record(frame, "wrong_ladder_position", actual=(row, col))
                    elif "death" not in entry:
                        entry["death"] = dict(frame=frame, cause=e[9], source_id=e[10], source_type=e[11])
        super().observe_events(events)

    def react_to_shell(self, state):
        tick = state["battle_tick"]
        facts = BoardFacts(state)
        for cell, (due, carrier) in list(self.shell_jobs.items()):
            if due > tick:
                continue
            self.shell_jobs.pop(cell)
            if tick != due or not facts.find(S.PUMPKINSHELL, *cell):
                continue
            z = next((z for z in facts.enemies if z["id"] == carrier and z["ladder_placing"]), None)
            if z is None:
                continue
            goal = TARGETS[cell]
            plant = facts.subject(*cell)
            if plant and plant["type"] != PRECURSOR.get(goal):
                continue
            seed = goal
            if plant is None and goal in PRECURSOR:
                seed = PRECURSOR[goal]
                if not any(c["active"] and not c["cooldown"] for c in facts.cards.get(goal, ())) or (
                        facts.sun < facts.cost(seed) + facts.cost(goal)):
                    continue
                self.shell_jobs[cell] = (due, carrier)
            if action := plant_action(facts.board, seed, *cell):
                self.history.append(dict(frame=tick, event="reactive_shell_plant", cell=cell,
                                         carrier=carrier, seed=seed.name))
                return action
            self.shell_jobs.pop(cell, None)
        return None

    def choose(self, facts, holders, threats):
        if self.half is None:
            return None
        lanes = (0, 1) if self.half == 0 else (4, 5)
        return super().choose(facts, [z for z in holders if z["row"] in lanes], threats)

    def prepare_half(self, facts, threats):
        if self.carrier is not None or self.half is None:
            return None
        board = facts.board
        tick = facts.state["battle_tick"]
        if sum(p["type"] == S.COBCANNON and p["row"] in (2, 3) for p in facts.plants) < 4:
            return None
        edge, shore = ((0,1),(5,4))[self.half]
        ladders = {tuple(p) for p in board["ladders"]}
        target = next((cell for cell in order(self.half, "S1") if cell not in ladders), None)
        if target is None or any(t.zombie["row"] in (edge, shore) and t.zombie["x"] < 520 for t in threats):
            return None
        row, col = target
        for plant in reversed(sorted(facts.plants, key=lambda p: p["col"])):
            r, c, seed = plant["row"], plant["col"], S(plant["type"])
            if r not in (edge, shore) or (r,c) in ladders or (r,c) == target:
                continue
            can_restore = bool(facts.cards.get(S.MELONPULT)) and bool(facts.cards.get(S.WINTERMELON))
            if seed in {S.MELONPULT, S.WINTERMELON} and can_restore:
                if action := shovel_action(facts.state, r, c):
                    self.record(tick, "half_firepower_removed", removed=(r,c), seed=seed.name, next_target=target)
                    return action
            if seed == S.GARLIC and row == shore:
                if action := shovel_action(facts.state, r, c):
                    self.record(tick, "shore_garlic_removed", removed=(r,c), next_target=target)
                    return action
        if row != edge or col == 1:
            return None
        # Two turns use two already grown garlics. The first must be ready
        # before a carrier reaches it, with the second planted after recharge.
        inner, outer = (shore, col+1), (edge, 7)
        if not facts.find(S.GARLIC, *inner) and not facts.subject(*inner):
            if action := plant_action(board, S.GARLIC, *inner):
                self.record(tick, "prepare_garlic", garlic=inner, next_target=target)
                return action
        if facts.find(S.GARLIC, *inner) and not facts.find(S.GARLIC, *outer) and not facts.subject(*outer):
            if action := plant_action(board, S.GARLIC, *outer):
                self.record(tick, "prepare_garlic", garlic=outer, next_target=target)
                return action
        if not (facts.find(S.GARLIC, *inner) and facts.find(S.GARLIC, *outer)):
            return None
        for zombie in facts.enemies:
            if zombie["row"] not in (edge, shore):
                continue
            first = outer if zombie["row"] == edge else inner
            if (zombie["id"] not in self.retired and zombie["ladder_carrying"]
                    and zombie["x"] >= CELL_X[first[1]]+45 and facts.find(S.PUMPKINSHELL, *target)):
                self.target, self.carrier = target, zombie["id"]
                self.source, self.last_row, self.guide = shore, edge, inner
                self.guide_first = outer if zombie["row"] == edge else None
                self.last_seen = self.snapshot(zombie)
                self.evidence.setdefault(zombie["id"], {})["route_selected"] = True
                self.record(tick, "select", path="R2" if self.guide_first else "R1",
                            garlic=(outer, inner) if self.guide_first else (inner,), holder_state=self.last_seen)
                break
        return None

    def decision(self, facts, enabled, threats, *, exact=False):
        if self.carrier is not None and not exact:
            lanes = {self.source, self.target[0]}
            threat = next((t for t in threats if t.zombie["row"] in lanes and
                           (t.zombie["x"] < 375 or t.zombie["type"] in self.BLOCKING)), None)
            if threat:
                z = threat.zombie
                self.record(facts.state["battle_tick"], "return_to_defense",
                            enemy=z["id"], enemy_type=z["type"], x=z["x"], row=z["row"],
                            defense_cell=self.target, reason="urgent after existing V11 defense checks")
        if enabled and not exact and self.carrier is None:
            if action := self.prepare_half(facts, threats):
                return action
        action = super().decision(facts, enabled, threats, exact=exact)
        if self.carrier is not None:
            entry = self.evidence.setdefault(self.carrier, {})
            entry["route_selected"] = True
            if self.last_row == self.target[0] and not self.guide_first:
                entry["entered_target_lane"] = True
            if self.guide_first and self.last_row == self.source:
                entry["first_garlic_turn"] = True
            if entry.get("first_garlic_turn") and self.last_row == self.target[0]:
                entry["entered_target_lane"] = True
        if action:
            return action
        return None


class ClassicEight(Classic):
    observation = "visible_event"

    def __init__(self):
        self.target_cells = cells("classic-eight")
        super().__init__(sequence="S1")

    def reset(self):
        super().reset()
        self.ladder_route = HalfRoute(self.settings)
        self.previous_half = 1

    @property
    def next_exact(self):
        return min((frame for frame in (super().next_exact, self.ladder_route.shell_due)
                    if frame is not None), default=None)

    def studio(self, state):
        state = visible_state(state)
        if state["phase"] == "battle" and self.ladder_route.shell_due is not None:
            if action := self.ladder_route.react_to_shell(state):
                return action
        return super().studio(state)

    def deck_for(self, state, facts, opening):
        choice = super().deck_for(state, facts, opening)
        self.ladder_route.shell_jobs.clear()
        self.ladder_route.half = None
        preview = {z:n for z,n in state["chooser"]["preview"] if n}
        water_cobs = sum(p["type"] == S.COBCANNON and p["row"] in (2,3) for p in facts.plants)
        if (not self.enabled and water_cobs == 4 and facts.sun >= self.settings.budget and
                Z.LADDER in preview and Z.JACK not in preview and
                any(list(cell) not in facts.board["ladders"] for cell in TARGETS)):
            # A dangerous preview in the opposite half is handled in live
            # defense. Only a real local emergency retires the carrier.
            utility = [S.UMBRELLA, S.SPIKEWEED, S.SQUASH]
            if Z.BALLOON in preview:
                utility[-1] = S.BLOVER
            self.enabled = True
            self.ladder_route.reason = "selected_with_water_defense"
            self.deck_reason = dict(preview=preview)
            choice = dict(type="choose_cards", cards=[*CORE, *utility])
            self.deck_log[-1] = dict(stage=facts.board["stage"], cards=choice["cards"], enabled=True,
                                     reason=self.ladder_route.reason)
        if not self.enabled:
            return choice
        ladders = {tuple(p) for p in facts.board["ladders"]}
        for half in (1-self.previous_half, self.previous_half):
            if any(cell not in ladders for cell in order(half, "S1")):
                self.ladder_route.half = half
                self.previous_half = half
                break
        if self.ladder_route.half is None:
            self.enabled = False
            return dict(type="choose_cards", cards=self.construction_deck(state))
        # Retain all seven core dependencies and leave a real recovery slot
        # for the source umbrella when its half still needs that ladder.
        marks = order(self.ladder_route.half, "S1")
        if any(TARGETS[p] == S.UMBRELLA and not facts.subject(*p) for p in marks):
            cards = list(choice["cards"])
            if S.UMBRELLA not in cards and S.SQUASH in cards:
                cards[cards.index(S.SQUASH)] = S.UMBRELLA
                choice = dict(choice, cards=cards)
        return choice

    def p4_action(self, state, holder):
        half = self.ladder_route.half
        if self.enabled and half is not None and holder is None:
            rows = (0, 1) if half == 0 else (4, 5)
            holder = next((target for target in self.pressure(BoardFacts(state))
                           if target.zombie["row"] in rows and target.zombie["ladder_carrying"]), None)
        return super().p4_action(state, holder)

    def build_stage(self, state, facts, mask):
        half = self.ladder_route.half
        if self.enabled and half is not None:
            lanes = (0, 1) if half == 0 else (4, 5)
            # During a ladder deck only the active land routes defer natural
            # output. Construction and defense in the other half advance.
            for idx, op in enumerate(ACTIONS):
                if op.kind != "plant":
                    continue
                card = next((c for c in facts.board["cards"] if c["slot"] == op.slot), None)
                if not card:
                    continue
                seed = card["type"]
                if (op.row in lanes and (op.row,op.col) != self.ladder_route.target and
                        seed in (S.MELONPULT, S.WINTERMELON, S.FUMESHROOM, S.GLOOMSHROOM)):
                    mask[idx] = False
                if self.ladder_route.carrier is not None and (
                        seed == S.CHERRYBOMB and any(abs(op.row-row) <= 1 for row in lanes) or
                        seed == S.JALAPENO and op.row in lanes):
                    mask[idx] = False
        return super().build_stage(state, facts, mask)

    def status(self, state):
        status = super().status(state)
        status["track"] = "P4"
        status["observation"] = self.observation
        status["wave"] = state["board"]["wave"]
        status["relative"] = (state["battle_tick"]-self.track.wave_tick
                              if self.track.stage == state["board"]["stage"] else None)
        status["ladder_route"]["half"] = self.ladder_route.half
        return status
