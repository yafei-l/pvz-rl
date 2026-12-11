"""Formation experts using visible threats, economy, and ordinary board input."""

from dataclasses import asdict, dataclass
from statistics import fmean
from time import perf_counter

from .pool import Seed as S
from .v3_env import ACTIONS, ACTION_ID, Action, PoolV3, action_mask, battle_command
from .v6_knowledge import FLAGS, BoardFacts, Zombie as Z, active, covered_rows, seed_of
from .v6_operations import Executor, Intent, compile_plan, native, required_cards, replacement


PROFILES = {
    "winter": (S.CABBAGEPULT, S.CATTAIL, S.MELONPULT, S.WINTERMELON),
    "gloom": (S.CABBAGEPULT, S.FUMESHROOM, S.INSTANT_COFFEE, S.GLOOMSHROOM),
    "cob": (S.KERNELPULT, S.COBCANNON, S.CATTAIL, S.MELONPULT),
    "mixed": (S.REPEATER, S.CATTAIL, S.MELONPULT, S.TWINSUNFLOWER),
}


@dataclass(frozen=True)
class Params:
    economy: int = 10
    reserve: int = 125
    urgency: int = 335
    opening_col: int = 2
    cob_min: int = 3


def choose_deck(state, profile):
    facts = BoardFacts(state)
    chooser = state["chooser"]
    available = set(chooser["available"])
    preview = {z for z, n in chooser["preview"] if n}
    current = {seed_of(p) for p in facts.plants}
    opening, *core = PROFILES[profile]
    required = [S.SUNFLOWER, S.LILYPAD, opening, *core, S.SQUASH]
    if Z.BALLOON in preview and (S.CATTAIL not in current or profile == "gloom"):
        required.append(S.BLOVER)
    special = []
    if preview & {Z.BUNGEE, Z.CATAPULT} and facts.board["stage"] > 1:
        special.append(S.UMBRELLA)
    if preview & {Z.ZAMBONI, Z.CATAPULT}:
        special.append(S.JALAPENO)
    if facts.board["stage"] == 1:
        special.append(S.POTATOMINE)
    preferred = [*required, *special, S.PUMPKINSHELL, S.CHERRYBOMB, S.MELONPULT,
                 S.CATTAIL, S.TANGLEKELP, S.SNOWPEA, S.TALLNUT]
    ordered = list(dict.fromkeys(s for s in preferred if s in available))
    ordered.extend(sorted(available.difference(ordered, {S.IMITATER})))
    return tuple(ordered[:chooser["slots"]])


class Expert:
    def __init__(self, profile, params=Params()):
        self.profile, self.params = profile, params
        self.reset()

    def reset(self):
        self.plan = Executor()
        self.plans = []
        self._deck = None

    def chooser(self, state):
        self.plan.stop("phase_changed")
        self._deck = choose_deck(state, self.profile)
        return self._deck

    def choose(self, state, mask):
        if state["phase"] == "choose_cards":
            selected = tuple(c[0] for c in state["chooser"]["selected"])
            deck = self._deck if selected and self._deck is not None else self.chooser(state)
            if selected != deck[:len(selected)]:
                return ACTION_ID[Action("unpick_card", seed=selected[-1])]
            if len(selected) == len(deck):
                return ACTION_ID[Action("commit_cards")]
            return ACTION_ID[Action("pick_card", seed=deck[len(selected)])]
        facts = BoardFacts(state)
        before = self.plan.status
        follow = self.plan.next(facts, mask)
        if before == "running" and self.plan.status != before:
            self.plans.append((self.plan.intent.kind, self.plan.status))
        if follow:
            return follow
        if state["cob_aim"]:
            cancel = ACTION_ID[Action("cancel_cursor")]
            return cancel if follow is None and mask[cancel] else 0

        def first(seed, cells):
            if not any(c["available"] for c in facts.cards.get(seed, ())):
                return None
            return next((i for r, c in cells if (i := native(facts, mask, "plant", r, c, seed)) is not None), None)

        def start(intent, reserve=0):
            if self.plan.status == "running":
                return None
            try:
                steps = compile_plan(facts, intent)
            except ValueError:
                return None
            required = required_cards(facts, steps)
            if not steps or any(s not in facts.cards for s in required) or sum(
                    map(facts.cost, required)) + reserve > facts.sun:
                return None
            self.plan.start(facts, intent)
            action = self.plan.next(facts, mask)
            if action is None:
                self.plans.append((intent.kind, self.plan.status))
            return action

        params = self.params
        threats = facts.enemies
        lanes = [r for r, terrain in enumerate(facts.board["terrain"]) if terrain != "inactive"]
        fronts = {r: facts.front(r) for r in lanes}
        land = [r for r in lanes if facts.board["terrain"][r] == "land"]
        water = [r for r in lanes if facts.board["terrain"][r] == "pool"]
        strength = dict.fromkeys(lanes, 0.)
        income = 0
        n_cattail = 0
        for p in facts.plants:
            if not active(p):
                continue
            s = seed_of(p)
            income += 2 if s == S.TWINSUNFLOWER else int("sun" in FLAGS[s])
            n_cattail += s == S.CATTAIL
            for row in covered_rows(p):
                if row in strength:
                    strength[row] += (.48 if s == S.CATTAIL else 0.52 if s in {S.COBCANNON, S.GLOOMSHROOM}
                                      else 1.8 if s in {S.MELONPULT, S.WINTERMELON, S.REPEATER} else 1.)
        ordered = sorted(lanes, key=lambda r: (fronts[r] + 140 * min(strength[r], 3), r))
        # Respond to threats that ignore conventional front defenses.
        if any(z["type"] == Z.BALLOON and z["flying_hp"] > 0 for z in threats):
            action = first(S.BLOVER, ((r, c) for c in (8, 7, 6, 0) for r in land))
            if action:
                return action
        cannon = next((p for p in facts.plants if p["can_aim_cob"]), None)
        if cannon and threats:
            targets = [(r, c) for r in lanes for c in range(9)]
            def blast(cell):
                r, c = cell
                return sum(1 + .7 * (z["type"] in {Z.GARGANTUAR, Z.REDEYE}) + .5 * (z["x"] < 350)
                           for z in threats if abs(z["row"] - r) <= 1 and
                           abs(z["x"] - (c * 80 + 95)) < 120)
            target = max(targets, key=blast)
            if blast(target) >= params.cob_min:
                action = start(Intent("fire", cannon["row"], cannon["col"], S.COBCANNON, target))
                if action:
                    return action
        urgent = [z for z in threats if z["x"] < params.urgency + (95 if strength[z["row"]] < 1 else 0)
                  and z["flying_hp"] <= 0 and z["type"] != Z.BUNGEE]
        urgent.sort(key=lambda z: z["x"])
        emergency = [(z["row"], max(0, min(8, int((z["x"] - 85) / 80)))) for z in urgent]
        for seed in (S.SQUASH, S.TANGLEKELP, S.JALAPENO, S.CHERRYBOMB):
            cells = emergency if seed != S.JALAPENO else [(r, c) for r, _ in emergency for c in (8, 7, 6, 5, 1)]
            action = first(seed, cells)
            if action:
                return action
        wake = first(S.INSTANT_COFFEE, ((p["row"], p["col"]) for p in facts.plants
                                        if p["asleep"] and "sustained" in FLAGS[seed_of(p)]
                                        and not (self.plan.status == "running" and
                                                 (p["row"], p["col"]) == (self.plan.intent.row, self.plan.intent.col))))
        if wake:
            return wake
        econ_cells = [(r, c) for c in (0, 1, 3, 4, 5, 2) for r in reversed(ordered)
                      if r in land and (fronts[r] >= 525 or strength[r] >= 1.4)]
        if income < 3 and not any(fronts[r] < 480 and strength[r] < 1 for r in lanes):
            action = first(S.SUNFLOWER, econ_cells)
            if action:
                return action
        opening = PROFILES[self.profile][0]
        if self.profile != "gloom" and water and n_cattail < 2:
            wet = [(r, c) for c in (3, 2, 4, 1) for r in water]
            action = first(S.CATTAIL, wet)
            if action:
                return action
            if S.CATTAIL in facts.cards and (income >= 3 or facts.sun >= 250):
                action = first(S.LILYPAD, ((r, c) for r, c in wet if not facts.cells.get((r, c))))
                if action:
                    return action
        for r in ordered:
            if fronts[r] >= 790 or strength[r] >= 1.25:
                continue
            cols = tuple(dict.fromkeys((params.opening_col, 1, 2, 0, 3, 4, 5, 6)))
            cells = [(r, c) for c in cols if c * 80 + 125 < fronts[r]]
            if fronts[r] < 680 or income >= 4:
                action = first(opening, cells)
                if action:
                    return action
            action = first(S.POTATOMINE, [(r, c) for c in (5, 4, 3, 2, 1) if c * 80 + 230 < fronts[r]])
            if action:
                return action
            if r in water and fronts[r] < 700 and not any(facts.find(S.LILYPAD, r, c) and not facts.subject(r, c)
                                                          for _, c in cells):
                action = first(S.LILYPAD, cells)
                if action:
                    return action
        if income < params.economy:
            pressure = any(fronts[r] < 570 and strength[r] < 1 for r in lanes)
            if not pressure or income < 3:
                action = first(S.SUNFLOWER, econ_cells)
                if action:
                    return action
        # Preserve a plant budget while filling weak lanes and upgrading established cells.
        savings = params.reserve if income >= 5 else 0
        for s in (S.WINTERMELON, S.TWINSUNFLOWER):
            action = first(s, ((r, c) for r in ordered for c in range(8)))
            if action and facts.sun >= facts.cost(s) + savings:
                return action
        if self.profile == "gloom" and facts.sun >= 300:
            for r in ordered:
                for c in (4, 5, 3, 2):
                    if facts.subject(r, c) or fronts[r] < c * 80 + 100:
                        continue
                    action = start(Intent("protect", r, c, S.GLOOMSHROOM), savings)
                    if action:
                        return action
        if self.profile == "cob" and income >= 5:
            for r in ordered:
                for c in (0, 3, 5):
                    occupants = [facts.subject(r, c + i) for i in range(2)]
                    if any(p and seed_of(p) != S.KERNELPULT for p in occupants):
                        continue
                    action = start(Intent("upgrade", r, c, S.COBCANNON), savings)
                    if action:
                        return action
        if facts.sun >= facts.cost(S.MELONPULT) + savings:
            cells = [(r, c) for r in ordered for c in (2, 1, 3, 4, 0, 5)
                     if strength[r] < 5 and fronts[r] > c * 80 + 145]
            action = first(S.MELONPULT, cells)
            if action:
                return action
            if self.plan.status != "running":
                for r, c in cells:
                    if replacement(facts, S.MELONPULT, r, c):
                        action = start(Intent("replace", r, c, S.MELONPULT), savings)
                        if action:
                            return action
        valuable = [(p["row"], p["col"]) for p in facts.plants
                    if seed_of(p) in {S.WINTERMELON, S.GLOOMSHROOM, S.CATTAIL, S.TWINSUNFLOWER}
                    and fronts[p["row"]] < 650]
        action = first(S.PUMPKINSHELL, valuable)
        if action:
            return action
        if any(z["type"] in {Z.BUNGEE, Z.CATAPULT} for z in threats):
            cluster = tuple(valuable)
            valuable.sort(key=lambda cell: -sum(abs(r - cell[0]) <= 1 and abs(c - cell[1]) <= 1
                                                 for r, c in cluster))
            action = first(S.UMBRELLA, ((r, c + offset) for r, c in valuable for offset in (-1, 1)
                                        if 0 <= c + offset < 9))
            if action:
                return action
        if facts.sun >= facts.cost(opening) + savings:
            action = first(opening, ((r, c) for r in ordered for c in (2, 3, 4, 5, 1, 0, 6)
                                     if strength[r] < 3 and fronts[r] > c * 80 + 145))
            if action:
                return action
        return 0

    def studio(self, state):
        if state["phase"] == "choose_cards":
            return {"type": "choose_cards", "cards": self.chooser(state)}
        if state["phase"] != "battle":
            return None
        return battle_command(state, ACTIONS[self.choose(state, action_mask(state))])


def play(profile, params, seed, max_flags, seconds, exe, config):
    from collections import Counter
    from .v6_reward import potential

    env = PoolV3(exe=exe, config=config, max_flags=max_flags)
    expert = Expert(profile, params)
    started = perf_counter()
    actions, plants, trace = Counter(), Counter(), []
    final = "wall_limit"
    try:
        env.reset(seed)
        n = 0
        while perf_counter() - started < seconds:
            index = expert.choose(env.state, env.mask)
            a = ACTIONS[index]
            actions[a.kind] += 1
            if a.kind == "plant":
                card = next(c for c in env.state["board"]["cards"] if c["slot"] == a.slot)
                plants[seed_of(card).name] += 1
            previous = env.state["board"]["flags"]
            t = env.step(index, policy_source=f"v6:{profile}", forced_wait=5)
            n += 1
            if previous != env.state["board"]["flags"] or n % 500 == 0 or t.terminated or t.truncated:
                trace.append({"tick": env.state["battle_tick"], "flags": env.state["board"]["flags"],
                              "parts": potential(env.state), "sun": env.state["board"]["sun"]})
            if t.terminated or t.truncated:
                final = "lost" if t.terminated else "flag_cap"
                break
        return dict(profile=profile, params=asdict(params), seed=seed, flags=env.state["board"]["flags"],
                    outcome=final, battle_frames=env.state["battle_tick"], wall_seconds=perf_counter() - started,
                    actions=dict(actions), plants=dict(plants), plans=dict(Counter(
                        f"{kind}:{status}" for kind, status in expert.plans)), trace=trace)
    finally:
        env.close()


def summarize(rows):
    flags = [r["flags"] for r in rows]
    return dict(games=len(rows), mean_flags=fmean(flags), max_flags=max(flags),
                reach_10=sum(f >= 10 for f in flags) / len(flags),
                wall_limits=sum(r["outcome"] == "wall_limit" for r in rows))
