"""Fixed V9 Pool Endless experts over the normal chooser and native battle mask."""

from .pool import Seed as S
from .v3_env import ACTIONS, ACTION_ID, Action, action_mask, battle_command
from .v6_knowledge import BoardFacts, Zombie as Z, active, seed_of
from .v6_operations import native
from .v7_skills import Skill, card_for, costs, dependencies, next_native
from .v7_tactics import CELL_X, COB_IMPACT, DPS, blast_damage, compatible, hp, rect, threats
from .v8_evidence import SUN_PER_SECOND, production

PROFILES = ("v9-cattail", "v9-gloom")
LAND = (0, 1, 4, 5)
ECONOMY = tuple((r, c) for c in (0, 1, 3, 4, 5) for r in LAND)
MELONS = ((0, 2), (5, 2), (1, 2), (4, 2))
CATS = ((2, 4), (3, 4))
WATER_GLOOMS = ((2, 6), (3, 6), (2, 5), (3, 5))
ICE = ((1, 5), (4, 5))
COBS = ((2, 0), (3, 0), (2, 2), (3, 2))
FUMES = ((0, 4), (5, 4))
UMBRELLAS = ((1, 3), (4, 3))
WINTERS = (*MELONS, (2, 5), (3, 5))
GLOOMS = (*((r, 1) for r in LAND), (1, 4), (4, 4), *WATER_GLOOMS[:2])
PERMANENT = {S.CATTAIL, S.MELONPULT, S.WINTERMELON, S.FUMESHROOM, S.GLOOMSHROOM, S.COBCANNON}
WALKERS = {Z.NORMAL, Z.FLAG, Z.CONE, Z.BUCKET, Z.SCREEN}
MINE_ARM = 1620  # The hidden probe first observes full arming at frame 1611.
MINE_ARMED = 16
CORE = (S.SUNFLOWER, S.IMITATER, S.POTATOMINE, S.SQUASH, S.LILYPAD)
OPENING = {
    PROFILES[0]: (*CORE, S.CATTAIL, S.MELONPULT, S.PUMPKINSHELL, S.CHERRYBOMB, S.BLOVER),
    PROFILES[1]: (*CORE, S.FUMESHROOM, S.GLOOMSHROOM, S.INSTANT_COFFEE, S.PUMPKINSHELL, S.CHERRYBOMB),
}
NATURAL = (S.SUNFLOWER, S.TWINSUNFLOWER, S.MELONPULT, S.WINTERMELON, S.FUMESHROOM,
           S.GLOOMSHROOM, S.INSTANT_COFFEE, S.LILYPAD, S.PUMPKINSHELL, S.CHERRYBOMB)
ARTILLERY = (S.KERNELPULT, S.COBCANNON, S.LILYPAD, S.SUNFLOWER, S.PUMPKINSHELL,
             S.ICESHROOM, S.INSTANT_COFFEE, S.CHERRYBOMB, S.SQUASH, S.BLOVER)


def operational(facts, seed, cell):
    plant = facts.find(seed, *cell)
    return bool(plant and active(plant))


def contact(threat, col):
    """Earliest leftward contact using the current hitbox and unchilled velocity."""
    if threat.direction != -1 or threat.speed <= 0:
        return None
    return (rect(threat.zombie)[0] - (CELL_X[col] + 55)) * 100 / threat.speed


def squash_range(t, col):
    z = t.zombie
    if not compatible(z, 3) or z["hypnotized"] or z["flying_hp"]:
        return False
    if z["phase"] in {12, 51, 52, 53, 57}:
        return False
    left, _, width, _ = rect(z)
    x = CELL_X[col]
    if z["type"] == Z.POLE and z["phase"] == 11 and left >= x + 20:
        return False
    trigger = 110 if z["eating"] else 70
    return left <= x + 65 + trigger and left + width >= x + 20


class Expert:
    def __init__(self, profile, mature=False):
        if profile not in PROFILES:
            raise ValueError(profile)
        self.profile = profile
        self.mature = mature
        self.gloom = profile == PROFILES[1]
        self.reset()

    def reset(self):
        self.deck = ()
        self.deck_stage = None
        self.deck_reason = {}
        self.project = None
        self.project_stage = None
        self.last_key_loss = -3000
        self.last_pair = -1800
        self.group = 0
        self.group_shots = set()
        self.last_wave = None
        self.wave_pending = False
        self.launched = []
        self.decision = {}
        self.dashboard = {}

    def observe_events(self, events):
        for e in events:
            if (e[1] == "plant_loss" and e[3] in PERMANENT
                    and e[9] not in {"upgrade", "shovel", "first_aid", "morph", "natural"}):
                self.last_key_loss = e[0]

    def chooser(self, state):
        f = BoardFacts(state)
        stage = f.board["stage"]
        if self.deck_stage == stage:
            return self.deck
        self.deck_stage = stage
        preview = {kind for kind, count in state["chooser"]["preview"] if count}
        cats = any(operational(f, S.CATTAIL, cell) for cell in CATS)
        anti_air = Z.BALLOON in preview and not cats
        tech = all(operational(f, S.WINTERMELON, cell) for cell in WINTERS)
        artillery = self.mature or (stage >= 4 and tech and (production(f.plants) / SUN_PER_SECOND >= 20
                     or any(f.find(S.COBCANNON, *cell) for cell in COBS)))
        if stage <= 1 and not self.mature:
            deck = list(OPENING[self.profile])
            if self.gloom and anti_air:
                deck[-1] = S.BLOVER
        elif artillery:
            deck = list(ARTILLERY)
            if Z.BALLOON not in preview and cats:
                deck[-1] = S.IMITATER
        else:
            deck = list(NATURAL)
            if anti_air:
                deck[1] = S.BLOVER
            if preview & {Z.BUNGEE, Z.CATAPULT} and not all(operational(f, S.UMBRELLA, c) for c in UMBRELLAS):
                index = 1 if deck[1] == S.TWINSUNFLOWER else 8
                deck[index] = S.UMBRELLA
        target = S.ICESHROOM if artillery else S.SUNFLOWER
        self.deck = tuple((seed, target if seed == S.IMITATER else -1) for seed in deck)
        self.deck_reason = dict(stage=stage, preview=sorted(preview), anti_air=anti_air, artillery=artillery)
        return self.deck

    def studio(self, state):
        if state["phase"] == "choose_cards":
            deck = self.chooser(state)
            return dict(type="choose_cards", cards=[s for s, _ in deck],
                        imitates=next((t for s, t in deck if s == S.IMITATER), None))
        if state["phase"] == "battle":
            return battle_command(state, ACTIONS[self.choose(state, action_mask(state))])
        return None

    def select_cards(self, state, mask):
        deck = self.chooser(state)
        selected = tuple(map(tuple, state["chooser"]["selected"]))
        if selected != deck[:len(selected)]:
            action = Action("unpick_card", seed=selected[-1][0])
        elif selected == deck:
            action = Action("commit_cards")
        else:
            seed, target = deck[len(selected)]
            action = Action("pick_card", seed=int(seed), imitates=int(target))
        index = ACTION_ID[action]
        if not mask[index]:
            raise RuntimeError(f"V9 chooser rejected {action}")
        return index

    def emit(self, i, reason, **data):
        a = ACTIONS[i]
        self.decision = dict(stage=self.dashboard["stage"], action=a.kind, reason=reason,
                             cell=[a.row + 1, a.col + 1] if a.row >= 0 else None, **data)
        self.dashboard.update(decision=self.decision, plan=self.project_label())
        return i

    def project_label(self):
        if self.project is None:
            return None
        seed, r, c = self.project
        return [seed.name, r + 1, c + 1]

    def pressure(self, f):
        guns = [(p, seed_of(p), *DPS[seed_of(p)]) for p in f.plants
                if active(p) and seed_of(p) in DPS]
        return threats(f, guns, 4)

    def unsafe(self, row, col, pressure):
        x = CELL_X[col]
        for t in pressure:
            z = t.zombie
            if not z["flying_hp"] and z["row"] == row:
                left, _, width, _ = rect(z)
                if left + width >= x - 45 and left + min(0, t.shift(450)) <= x + 110:
                    return True
            if z["type"] == Z.JACK and abs(z["row"] - row) <= 1 and abs(z["x"] - x) < 150:
                return True
        return False

    def defended(self, f, t):
        z = t.zombie
        if t.reliable and t.dps > 0:
            # One distant lane cannot count the full throughput of shared cattails.
            cats = sum(operational(f, S.CATTAIL, cell) for cell in CATS)
            extra = cats * 23 / max(1, len(f.enemies)) - cats * 23 / 4
            dps = max(0, t.dps + extra) if compatible(z, 2) and not z["flying_hp"] else t.dps
            if dps and t.health / dps + 2 < t.arrive:
                return True
        for p in f.plants:
            if p["row"] != z["row"] or z["flying_hp"]:
                continue
            col = p["col"]
            if p["type"] == S.POTATOMINE and compatible(z, 0) and t.health <= 1800:
                eta = contact(t, col)
                if (eta is not None and eta >= -100 and
                        (p["state"] == MINE_ARMED or (not z["eating"] and eta >= p["state_ticks"] + 100))):
                    return True
            if p["type"] == S.SQUASH and t.health <= 1800 and squash_range(t, col):
                return True
        return False

    def mine(self, f, mask, targets, pressure):
        if S.POTATOMINE not in f.cards:
            return None
        for t in sorted(targets, key=lambda t: t.zombie["x"]):
            z = t.zombie
            row = z["row"]
            if row not in LAND or z["type"] not in WALKERS or not compatible(z, 0) or t.health > 1800:
                continue
            front = max((p["col"] for p in f.plants if p["row"] == row and
                         seed_of(p) in PERMANENT | {S.SUNFLOWER, S.TWINSUNFLOWER}), default=-1)
            for col in range(front + 1, 9):
                eta = contact(t, col)
                if eta is None or eta < MINE_ARM + 200:
                    break
                early = any(other is not t and other.zombie["row"] == row and compatible(other.zombie, 0)
                            and not other.zombie["flying_hp"] and
                            ((arrival := contact(other, col)) is None or -200 <= arrival < MINE_ARM + 200)
                            for other in pressure)
                i = native(f, mask, "plant", row, col, S.POTATOMINE)
                if i is not None and not early:
                    return self.emit(i, "地雷在受保护植物前方，预计能完成武装", plant=S.POTATOMINE.name,
                                     target=z["id"], eta_frames=round(eta), arm_frames=MINE_ARM,
                                     front_col=front + 1)
        return None

    def squash(self, f, mask, targets):
        options = []
        for row in sorted({t.zombie["row"] for t in targets}):
            for col in range(9):
                i = native(f, mask, "plant", row, col, S.SQUASH)
                if i is None:
                    continue
                hits = [t for t in targets if t.zombie["row"] == row and squash_range(t, col)]
                if hits:
                    options.append((len(hits), col >= 7, -abs(rect(hits[0].zombie)[0] - CELL_X[col]), i, hits))
        if options:
            _, _, _, i, hits = max(options, key=lambda x: x[:-1])
            return self.emit(i, "窝瓜触发范围内有未处理的敌人", plant=S.SQUASH.name,
                             targets=[t.zombie["id"] for t in hits])
        return None

    def blast(self, f, mask, targets):
        for seed, delay in ((S.DOOMSHROOM, 100), (S.CHERRYBOMB, 100), (S.JALAPENO, 100)):
            if seed not in f.cards or seed == S.DOOMSHROOM and not f.night:
                continue
            best = None
            for r in range(6):
                for c in range(9):
                    i = native(f, mask, "plant", r, c, seed)
                    if i is None:
                        continue
                    hits = [t for t in targets if blast_damage(t, r, c, delay, seed)]
                    if not hits or len(hits) == 1 and not hits[0].urgent:
                        continue
                    entry = (sum(t.urgent for t in hits), len(hits), c >= 7, i)
                    if best is None or entry > best[0]:
                        best = (entry, hits)
            if best:
                return self.emit(best[0][-1], "范围消耗植物处理迫近威胁或敌群", plant=seed.name,
                                 targets=[t.zombie["id"] for t in best[1]])
        return None

    def expected_incoming(self, f, targets):
        predicted = {}
        tick = f.state["battle_tick"]
        self.launched = [shot for shot in self.launched if shot[0] > tick]
        sources = [(row, col, end - tick) for end, row, col in self.launched]
        for p in f.board["cob_projectiles"]:
            col = min(range(9), key=lambda c: abs(p["target_x"] - (CELL_X[c] - 87)))
            if not any(row == p["target_row"] and c == col for row, c, _ in sources):
                sources.append((p["target_row"], col, max(0, COB_IMPACT - p["age"])))
        for row, col, remaining in sources:
            for t in targets:
                ident = t.zombie["id"]
                predicted[ident] = predicted.get(ident, 0) + blast_damage(
                    t, row, col, remaining, S.COBCANNON)
        return [t for t in targets if predicted.get(t.zombie["id"], 0) < t.health]

    def cannon(self, f, mask, targets):
        tick = f.state["battle_tick"]
        wave = max((z["wave"] for z in f.enemies if z["wave"] >= 0), default=None)
        if wave is not None and (f.board["stage"], wave) != self.last_wave:
            self.wave_pending = True
            self.last_wave = (f.board["stage"], wave)
        ready = [p for p in f.plants if p["can_aim_cob"]]
        aim = f.state["cob_aim"]
        if aim:
            ready = [p for p in f.plants if p["id"] == aim["id"]]
        for p in sorted(ready, key=lambda p: ((p["col"] >= 2) != bool(self.group), p["row"])):
            cell = (p["row"], p["col"])
            if cell not in COBS:
                continue
            group = int(p["col"] >= 2)
            regular = group == self.group and cell not in self.group_shots and (
                self.group_shots or (self.wave_pending and tick - self.last_pair >= 1800))
            row = 1 if p["row"] == 2 else 4
            options = []
            for col in (7, 6, 8):
                hits = [t for t in targets if blast_damage(t, row, col,
                        COB_IMPACT + (0 if aim else 50), S.COBCANNON)]
                if hits and (any(t.urgent for t in hits) or regular and (len(hits) >= 2 or hits[0].health >= 1300)):
                    options.append((col, hits))
            if not options:
                continue
            col, hits = max(options, key=lambda x: len(x[1]))
            i = native(f, mask, "fire_cob", row, col) if aim else native(f, mask, "aim_cob", *cell)
            if i is None:
                continue
            if aim:
                self.launched.append((tick + COB_IMPACT, row, col))
            if aim and group == self.group:
                self.group_shots.add(cell)
                if len(self.group_shots) == 2:
                    self.group ^= 1
                    self.group_shots.clear()
                    self.last_pair = tick
                    self.wave_pending = False
            return self.emit(i, "固定半场炮击", cannon=p["id"], target_cell=[row + 1, col + 1],
                             targets=[t.zombie["id"] for t in hits], group=group)
        if aim:
            i = ACTION_ID[Action("cancel_cursor")]
            if mask[i]:
                return self.emit(i, "没有可命中的目标，取消瞄准")
        return None

    def combo(self, f, mask, target, pressure, reserve, equivalent, continuing=False):
        seed, r, c = target
        cells = ((r, c), (r, c + 1)) if seed == S.COBCANNON else ((r, c),)
        if any(self.unsafe(*cell, pressure) for cell in cells):
            return None
        steps = dependencies(f, Skill("BUILD", seed, r, c))
        if not steps or any(card_for(s) not in f.cards for s in steps if s.kind != "shovel"):
            return None
        if seed in {S.FUMESHROOM, S.GLOOMSHROOM} and f.find(S.INSTANT_COFFEE, r, c):
            return None
        for s in steps:
            if s.kind != "shovel":
                continue
            old = f.subject(s.row, s.col)
            if not old or f.find(S.PUMPKINSHELL, s.row, s.col):
                return None
            if s.seed in {S.SUNFLOWER, S.TWINSUNFLOWER} and equivalent - (2 if s.seed == S.TWINSUNFLOWER else 1) >= 16:
                continue
            if s.seed == S.GLOOMSHROOM and seed == S.WINTERMELON and self.gloom and operational(f, S.GLOOMSHROOM, (r, 6)):
                continue
            return None
        cost = costs(f, steps)
        if cost + reserve > f.sun:
            return None
        if not continuing:
            distinct = {card_for(s) for s in steps if s.kind != "shovel"}
            # CanPickUp is false for an upgrade before its base exists. Its
            # refresh counter still describes whether the packet is ready.
            if any(not any(card["cooldown"] == 0 for card in f.cards[key]) for key in distinct):
                return None
        i = next_native(f, mask, steps[0])
        if i is not None:
            if len(steps) > 1 and not continuing:
                self.project = target
                self.project_stage = f.board["stage"]
            return self.emit(i, "完成固定格位防线组合" if continuing else "建设固定格位防线",
                             plant=steps[0].seed.name, remaining_cost=cost, reserve=reserve)
        return None

    def economy(self, f, mask, pressure, reserve, equivalent):
        if equivalent >= 24:
            return None
        if f.sun < f.cost(S.SUNFLOWER) + reserve:
            return None
        for r, c in ECONOMY:
            if f.subject(r, c):
                continue
            if self.unsafe(r, c, pressure) or c >= 5 and not self.dashboard["coverage"][r]:
                continue
            if equivalent >= 16 and not self.dashboard["coverage"][r]:
                continue
            i = native(f, mask, "plant", r, c, S.SUNFLOWER)
            if i is not None:
                return self.emit(i, "安全发展等效经济", plant=S.SUNFLOWER.name, reserve=reserve)
        if self.gloom and f.board["stage"] > 1:
            for r, c in CATS:
                if not f.subject(r, c) and self.dashboard["coverage"][r]:
                    i = self.combo(f, mask, (S.SUNFLOWER, r, c), pressure, reserve, equivalent)
                    if i is not None:
                        return i
        return None

    def protect(self, f, mask, pressure):
        if S.PUMPKINSHELL not in f.cards:
            return None
        for t in pressure:
            z = t.zombie
            if z["flying_hp"] or z["type"] in {Z.GARGANTUAR, Z.REDEYE, Z.JACK, Z.ZAMBONI}:
                continue
            r = z["row"]
            for c in range(8, -1, -1):
                p = f.subject(r, c)
                if not p or seed_of(p) not in PERMANENT - {S.COBCANNON} or f.find(S.PUMPKINSHELL, r, c):
                    continue
                left, _, width, _ = rect(z)
                x = CELL_X[c]
                if left > x + 160 or left + width < x - 15:
                    continue
                i = native(f, mask, "plant", r, c, S.PUMPKINSHELL)
                if i is not None:
                    return self.emit(i, "当前近身威胁需要保护永久火力", plant=S.PUMPKINSHELL.name,
                                     target=z["id"])
        for p in f.plants:
            if p["type"] != S.PUMPKINSHELL:
                continue
            r, c = p["row"], p["col"]
            nearby = [t for t in pressure if t.zombie["row"] == r and abs(t.zombie["x"] - CELL_X[c]) < 110]
            if any(t.zombie["type"] in {Z.GARGANTUAR, Z.REDEYE, Z.JACK, Z.ZAMBONI} for t in nearby):
                continue
            subject = f.subject(r, c)
            critical = subject and seed_of(subject) in PERMANENT
            if p["hp"] * 2 >= p["max_hp"] or not (nearby or critical and p["hp"] * 4 < p["max_hp"]):
                continue
            i = native(f, mask, "plant", r, c, S.PUMPKINSHELL)
            if i is not None:
                return self.emit(i, "First Aid 原生续罩", plant=S.PUMPKINSHELL.name)
        return None

    def choose(self, state, mask):
        if state["phase"] == "choose_cards":
            return self.select_cards(state, mask)
        f = BoardFacts(state)
        tick = state["battle_tick"]
        stage = f.board["stage"]
        equivalent = round(production(f.plants) / SUN_PER_SECOND)
        own_defense = {p["row"] for p in f.plants if active(p) and seed_of(p) in PERMANENT - {S.CATTAIL, S.COBCANNON}}
        two_cats = all(operational(f, S.CATTAIL, q) for q in CATS)
        coverage = [r in own_defense or (not self.gloom and two_cats) for r in range(6)]
        defensive = [(S.WINTERMELON, *c) for c in WINTERS] + [(S.GLOOMSHROOM, *c) for c in GLOOMS]
        defensive += [(S.FUMESHROOM, *c) for c in FUMES]
        formation = [*defensive, *((S.COBCANNON, *c) for c in COBS)]
        complete = sum(operational(f, seed, (r, c)) for seed, r, c in formation)
        self.dashboard = dict(stage="MATURE" if complete == len(formation) else "OPENING" if stage <= 1 else "NATURAL",
                              economy=dict(equivalent=equivalent, sun=f.sun), coverage=coverage,
                              formation=dict(complete=complete, total=len(formation)))
        pressure = self.pressure(f)
        targets = self.expected_incoming(f, [t for t in pressure if not self.defended(f, t)])
        urgent = [t for t in targets if t.urgent]
        flyers = [t for t in targets if t.zombie["flying_hp"]]
        i = self.cannon(f, mask, targets)
        if i is not None:
            return i
        if flyers and (not any(operational(f, S.CATTAIL, cell) for cell in CATS) or any(t.urgent for t in flyers)):
            if any(t.zombie["x"] < 550 for t in flyers):
                for r, c in ECONOMY:
                    i = native(f, mask, "plant", r, c, S.BLOVER)
                    if i is not None:
                        return self.emit(i, "三叶草处理实际飞行气球", plant=S.BLOVER.name)
        if urgent:
            if len(urgent) >= 2:
                for r, c in ICE:
                    ice = f.find(S.ICESHROOM, r, c)
                    if ice and ice["type"] == S.ICESHROOM and ice["asleep"] and ice["grounded"]:
                        i = native(f, mask, "plant", r, c, S.INSTANT_COFFEE)
                        if i is not None:
                            return self.emit(i, "炮击空窗唤醒存冰", plant=S.INSTANT_COFFEE.name)
            for operation in (lambda: self.squash(f, mask, urgent), lambda: self.blast(f, mask, targets),
                              lambda: self.protect(f, mask, urgent)):
                i = operation()
                if i is not None:
                    return i

        reserve = 200 if stage > 1 or self.mature else 0
        # Match available countermeasures to visible threats before spending on construction.
        counter_reserve = max((f.cost(s) for t in targets for s in (
            (S.BLOVER,) if t.zombie["flying_hp"] else (S.SQUASH, S.CHERRYBOMB))
            if s in f.cards and any(card["cooldown"] <= 500 for card in f.cards[s])), default=0)
        if targets and not urgent and S.POTATOMINE in f.cards and all(t.zombie["type"] in WALKERS for t in targets):
            counter_reserve = min(counter_reserve, f.cost(S.SQUASH))
        reserve = max(reserve, counter_reserve)
        if self.project and (self.project_stage != stage or operational(f, self.project[0], self.project[1:])):
            self.project = None
        if self.project:
            i = self.combo(f, mask, self.project, pressure, max(500, reserve) if self.project[0] == S.COBCANNON else reserve,
                           equivalent, continuing=True)
            if i is not None:
                return i
        if targets:
            i = self.mine(f, mask, targets, pressure)
            if i is None:
                i = self.squash(f, mask, targets)
            if i is not None:
                return i
        if stage <= 1 and not self.mature:
            goals = ([(S.GLOOMSHROOM, *c) for c in WATER_GLOOMS] if self.gloom
                     else [(S.CATTAIL, *c) for c in CATS])
            if self.gloom:
                goals += [(S.FUMESHROOM, *c) for c in FUMES if any(t.zombie["row"] == c[0] for t in targets)]
            else:
                endangered = {t.zombie["row"] for t in urgent}
                goals = [(S.MELONPULT, *c) for c in MELONS if c[0] in endangered] + goals
                if all(operational(f, S.CATTAIL, cell) for cell in CATS):
                    goals += [(S.MELONPULT, *c) for c in MELONS]
            if equivalent < 4:
                goals = []
        else:
            goals = defensive
            if S.UMBRELLA in f.cards:
                umbrellas = [(S.UMBRELLA, *c) for c in UMBRELLAS]
                goals = umbrellas + goals if any(t.zombie["type"] in {Z.BUNGEE, Z.CATAPULT} for t in targets) else goals + umbrellas
            if self.gloom:
                goals += [(S.TWINSUNFLOWER, *c) for c in CATS if f.find(S.SUNFLOWER, *c)]
            goals += [(S.TWINSUNFLOWER, r, 3) for r in (0, 5) if f.find(S.SUNFLOWER, r, 3)]
        if not self.project:
            for target in goals:
                if operational(f, target[0], target[1:]):
                    continue
                i = self.combo(f, mask, target, pressure, reserve, equivalent)
                if i is not None:
                    return i
                # Keep opening water builds and consecutive ice upgrades in their prescribed order.
                if target[0] in {S.CATTAIL, S.WINTERMELON} or target[0] == S.GLOOMSHROOM and stage <= 1:
                    break
            cannon_gates = dict(six_lanes=all(coverage), six_winters=all(operational(f, S.WINTERMELON, c) for c in WINTERS),
                                no_urgent=not urgent, recent_losses_clear=tick - self.last_key_loss >= 3000,
                                economy=equivalent >= 20, complete_deck=all(s in f.cards for s in ARTILLERY[:3]))
            self.dashboard["cannon_gates"] = cannon_gates
            if all(cannon_gates.values()):
                for r, c in COBS:
                    if not operational(f, S.COBCANNON, (r, c)):
                        i = self.combo(f, mask, (S.COBCANNON, r, c), pressure, 500, equivalent)
                        if i is not None:
                            return i
                        break
        if S.ICESHROOM in f.cards and S.INSTANT_COFFEE in f.cards:
            for r, c in ICE:
                if not f.subject(r, c) and not self.unsafe(r, c, pressure) and f.sun >= reserve + f.cost(S.ICESHROOM):
                    i = native(f, mask, "plant", r, c, S.ICESHROOM)
                    if i is not None:
                        return self.emit(i, "固定存冰位", plant=S.ICESHROOM.name)
        project_reserve = 0
        if self.project:
            s, r, c = self.project
            project_reserve = costs(f, dependencies(f, Skill("BUILD", s, r, c)))
        i = self.economy(f, mask, pressure, reserve + project_reserve, equivalent)
        if i is None:
            i = self.protect(f, mask, targets)
        if i is not None:
            return i
        return self.emit(0, "等待组合冷却、安全格位或保留防守阳光" if self.project else "等待资源、合法格位或实际威胁")
