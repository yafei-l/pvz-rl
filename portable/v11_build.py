"""Normal B0 development toward the transcribed 3C board."""

from .pool import Seed as S
from .v3_env import ACTIONS, ACTION_ID, Action, action_mask, battle_command
from .v6_knowledge import BoardFacts, UPGRADES, Zombie as Z
from .v6_operations import native
from .v7_skills import Skill, dependencies
from .v8_evidence import SUN_PER_SECOND, production
from .v9_expert import CATS, operational
from .v10_expert import Expert as V10Expert, Params
from .v11_expert import MatureExpert
from .v11_ladder import LadderRoute
from .v11_lineups import cells, differences


class Builder(V10Expert):
    def __init__(self, precision="T1", reference="dancer", plan="B0", lineup="3c-eight"):
        self.lineup = lineup
        self.precision = precision
        self.plan = plan
        self.track = MatureExpert(self.lineup, precision, reference, plan=="B1")
        self.target = {(r,c): p for r,c,p in cells(self.lineup)}
        self.order = tuple(sorted(((r,c,S[p["plant"]]) for (r,c),p in self.target.items() if p["plant"]),
                                  key=lambda x: self.build_priority(*x)))
        super().__init__("v10-eight", Params("E0","D",500,"V9","M0","V9"))
        if self.plan=="B1":
            self.profile, self.gloom = "v9-gloom", True

    def reset(self):
        super().reset()
        self.track.reset()
        self.ladder_route = LadderRoute(self.lineup) if self.plan=="B1" else None
        self.first_full = None
        self.mature_at = None
        self.transitioned = False

    @property
    def next_exact(self):
        return self.track.next_exact

    @property
    def scheduled(self):
        return self.track.scheduled

    def observe_events(self, events):
        super().observe_events(events)
        self.track.observe_events(events)
        if self.ladder_route:
            self.ladder_route.observe_events(events)

    def status(self, state):
        result = dict(self.track.status(state), construction=self.plan, first_full=self.first_full,
                      mature_at=self.mature_at)
        if self.ladder_route:
            result["ladder_route"] = self.ladder_route.status(state["board"])
        return result

    @staticmethod
    def build_priority(row, col, seed):
        if seed == S.WINTERMELON and col == 2:
            return 0
        if seed == S.TWINSUNFLOWER:
            return 1
        if seed == S.COBCANNON:
            return 2
        if seed == S.GLOOMSHROOM and row in (2,3):
            return 3
        return {S.GLOOMSHROOM:4, S.UMBRELLA:5, S.WINTERMELON:6, S.SPIKEROCK:7}[seed]

    def can_remove(self, f, plant):
        seed, r, c = S(plant["type"]), plant["row"], plant["col"]
        if seed in {S.SUNFLOWER, S.PUFFSHROOM, S.SUNSHROOM, S.SQUASH, S.ICESHROOM, S.POTATOMINE}:
            return True
        if seed == S.GARLIC:
            return self.ladder_route is None or self.ladder_route.guide != (r,c)
        if seed in {S.TWINSUNFLOWER,S.WINTERMELON} and self.target[r,c]["plant"] != seed.name:
            return (sum(p["type"]==S.COBCANNON for p in f.plants)>=4
                    and (r not in (2,3) or operational(f,S.GLOOMSHROOM,(r,6))))
        if seed == S.GLOOMSHROOM and self.plan=="B1" and r in (2,3):
            return (c!=6 and operational(f,S.GLOOMSHROOM,(r,6))
                    and sum(p["type"]==S.COBCANNON for p in f.plants)>=4)
        if seed == S.CATTAIL:
            return (sum(operational(f,S.GLOOMSHROOM,(r,j)) for j in (6,7,8)) >= 2
                    and sum(p["type"] == S.COBCANNON for p in f.plants) >= 4
                    and (Z.BALLOON not in self.deck_reason.get("preview", {}) or S.BLOVER in f.cards))
        return (seed == S.MELONPULT and self.target[r,c]["plant"] != S.WINTERMELON.name
                and sum(p["type"] == S.COBCANNON for p in f.plants) >= 4)

    def construction_deck(self, state):
        f = BoardFacts(state)
        card_set = [S.PUMPKINSHELL, S.CHERRYBOMB, S.LILYPAD]
        preview = dict(state["chooser"]["preview"])
        if Z.BALLOON in preview:
            card_set.append(S.BLOVER)
        if self.ladder_route:
            if Z.LADDER in preview and not self.ladder_route.BLOCKING.intersection(preview):
                card_set.extend((S.GARLIC,S.UMBRELLA))
            if any(not operational(f,S.GLOOMSHROOM,cell) for cell in ((2,6),(3,6))):
                card_set.extend((S.FUMESHROOM,S.GLOOMSHROOM,S.INSTANT_COFFEE))
        self.track.pending.clear()
        self.track.next_exact = None
        self.track.last_group = None
        if self.mature_at and self.ladder_route is None:
            return self.track.deck(state)
        if self.ladder_route is None and any(not f.find(S.CATTAIL,*cell)
                and not f.find(S.GLOOMSHROOM,cell[0],6) and not f.subject(*cell) for cell in CATS):
            card_set.append(S.CATTAIL)
        if f.sun >= 6000 or self.plan == "B2" and f.sun >= 1500 and all(operational(f,S.CATTAIL,c) for c in CATS):
            if any(seed==S.COBCANNON and not f.find(seed,r,c) for r,c,seed in self.order):
                if len(set([*card_set,S.KERNELPULT,S.COBCANNON])) <= 10:
                    card_set.extend([S.KERNELPULT,S.COBCANNON])
        priorities = self.order
        if f.sun < 3500:
            priorities = sorted(priorities, key=lambda p: p[2] not in {S.WINTERMELON,S.TWINSUNFLOWER})
            if len(set([*card_set,S.SUNFLOWER])) <= 10:
                card_set.append(S.SUNFLOWER)
        for r,c,seed in priorities:
            if operational(f,seed,(r,c)):
                continue
            if seed==S.TWINSUNFLOWER and (plant := f.subject(r,c)) and not self.can_remove(f,plant):
                continue
            deps = [*UPGRADES.get(seed,()), seed]
            if seed==S.GLOOMSHROOM:
                deps.append(S.INSTANT_COFFEE)
            if len(set([*card_set,*deps])) <= 10:
                card_set.extend(deps)
        self.deck_reason = dict(preview=preview)
        filler = [S.SUNFLOWER,S.POTATOMINE,S.SQUASH,S.TANGLEKELP,S.BLOVER,S.WALLNUT,S.PUFFSHROOM]
        return list(dict.fromkeys([*card_set,*filler]))[:10]

    def opening_active(self, f):
        if self.transitioned or self.plan=="B1":
            return False
        shared = ((2,0),(2,2),(3,0),(3,2))
        ready = all(operational(f,S.COBCANNON,cell) for cell in shared)
        early = (self.plan=="B2" and f.sun>=1500 and all(operational(f,S.CATTAIL,cell) for cell in CATS)
                 and all(operational(f,S.MELONPULT,(r,2)) or operational(f,S.WINTERMELON,(r,2)) for r in (0,1,4,5)))
        self.transitioned = ready or early
        return not self.transitioned

    def studio(self, state):
        if state["board"]["stage"] <= 1:
            return super().studio(state)
        f = BoardFacts(state)
        if self.opening_active(f):
            return super().studio(state)
        if state["phase"] == "choose_cards":
            return dict(type="choose_cards", cards=self.construction_deck(state))
        if state["phase"] != "battle":
            return None
        guns = sum(p["type"]==S.COBCANNON for p in f.plants)
        if guns == 8 and not self.first_full:
            if not differences(self.lineup, state, self.ladder_route is not None):
                self.first_full = dict(flags=f.board["flags"], frame=state["battle_tick"])
                self.mature_at = self.first_full
        if self.ladder_route and not self.track.pending:
            preview = self.deck_reason.get("preview",{})
            danger = [t.zombie["id"] for t in self.pressure(f) if t.urgent and not self.defended(f,t)]
            if (action := self.ladder_route.decision(state,preview,danger)):
                return action
        if self.mature_at:
            return self.track.studio(state)
        if self.track.pending:
            return self.track.studio(state)
        if guns==8 and not (self.ladder_route and self.ladder_route.carrier is not None):
            tick = state["battle_tick"]
            if (self.track.last_group is None or tick >= self.track.last_group + self.track.period) and (
                    self.track.stage == f.board["stage"] and any(not z["dying"] for z in f.board["zombie_details"])):
                if self.track.plan_pair(state,tick,"construction_defense"):
                    return self.track.cannon_action(state)
        mask = action_mask(state)
        if self.ladder_route:
            for row,col in f.board["ladders"]:
                for card in f.cards.get(S.PUMPKINSHELL,()):
                    mask[ACTION_ID[Action("plant",slot=card["slot"],row=row,col=col)]] = False
        idx = self.build_stage(state, f, mask)
        return battle_command(state, ACTIONS[idx or 0])

    def build_stage(self, state, f, mask):
        pressure = self.pressure(f)
        targets = self.expected_incoming(f, [t for t in pressure if not self.defended(f,t)])
        if self.ladder_route:
            targets = [t for t in targets if t.zombie["id"] != self.ladder_route.carrier]
        urgent = [t for t in targets if t.urgent]
        if sum(p["type"]==S.COBCANNON for p in f.plants) < 8:
            if (idx := self.cannon(f,mask,targets)) is not None:
                return idx
        if state["cob_aim"]:
            return None
        if (idx := self.intercept(f,mask,urgent,targets,pressure)) is not None:
            return idx
        if (idx := self.protect_v10(f,mask,targets)) is not None:
            return idx
        if self.ladder_route is None:
            for cell in CATS:
                if not f.subject(*cell) and not f.find(S.GLOOMSHROOM,cell[0],6):
                    if (idx := self.build(f,mask,S.CATTAIL,cell,pressure,200)) is not None:
                        return idx
        for threat in targets:
            if threat.zombie["flying_hp"] and threat.zombie["x"] < 420:
                for r,c in self.target:
                    if (idx := native(f,mask,"plant",r,c,S.BLOVER)) is not None:
                        return idx
        prepared = f.sun >= (1500 if self.plan=="B2" else 6000) or self.prepared
        self.prepared = prepared
        if (self.ladder_route and Z.LADDER in self.deck_reason.get("preview",{})
                and not self.ladder_route.BLOCKING.intersection(self.deck_reason["preview"])):
            for r in (1,4):
                if (r,2) in self.ladder_route.completed or any(t.zombie["row"]==r for t in urgent):
                    continue
                if not f.find(S.UMBRELLA,r,2) and not f.subject(r,2):
                    if (idx := self.build(f,mask,S.UMBRELLA,(r,2),pressure,200)) is not None:
                        return idx
                if f.find(S.UMBRELLA,r,2) and not f.find(S.PUMPKINSHELL,r,2):
                    if (idx := native(f,mask,"plant",r,2,S.PUMPKINSHELL)) is not None:
                        return idx
        for r,c,seed in self.order:
            if seed==S.COBCANNON and not prepared or operational(f,seed,(r,c)):
                continue
            steps = dependencies(f,Skill("BUILD",seed,r,c))
            if any(step.kind=="shovel" and (
                   not (p := f.find(step.seed,step.row,step.col)) or not self.can_remove(f,p)) for step in steps):
                continue
            replacements = {step.seed for step in steps if step.kind=="shovel"}
            if (idx := self.build(f,mask,seed,(r,c),pressure,500,replacements=replacements)) is not None:
                return idx
        # Build final shells, including under fire when the native card is available.
        for (r,c), goal in self.target.items():
            if not goal["pumpkin"] or not f.find(S[goal["plant"]],r,c):
                continue
            if f.find(S.PUMPKINSHELL,r,c) is None:
                if (idx := native(f,mask,"plant",r,c,S.PUMPKINSHELL)) is not None:
                    return idx
        if not urgent:
            for p in f.plants:
                r,c,seed = p["row"],p["col"],S(p["type"])
                goal = self.target[r,c]
                if seed==S.PUMPKINSHELL and not goal["pumpkin"] or (
                        goal["empty"] and seed in {S.SUNFLOWER,S.PUFFSHROOM} and f.sun>=8500):
                    if not f.subject(r,c) or seed!=S.PUMPKINSHELL:
                        if (idx := native(f,mask,"shovel",r,c,seed)) is not None:
                            return idx
            eq = production(f.plants)/SUN_PER_SECOND
            if f.sun < 6500 and eq < 16:
                self.dashboard["coverage"] = self.coverage(f)[1]
                return self.economy(f,mask,targets,200,eq)
        return None
