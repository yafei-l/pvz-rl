"""V8 aggregation of native events and visible board state."""

from collections import Counter, deque

from .pool import Seed as S
from .v6_knowledge import FLAGS, PLANTS, UPGRADES, active, seed_of
from .v7_evidence import IMPORTANT, spend_kind

SUN_PER_SECOND = 25 / 24.25
PRODUCERS = {S.SUNFLOWER: SUN_PER_SECOND, S.TWINSUNFLOWER: 2 * SUN_PER_SECOND}
EXPECTED_REMOVALS = {"shovel", "first_aid", "upgrade", "morph", "natural"}
CONSUMABLES = {S.ICESHROOM, S.DOOMSHROOM, S.BLOVER, S.POTATOMINE, S.SQUASH,
               S.CHERRYBOMB, S.TANGLEKELP, S.JALAPENO, S.INSTANT_COFFEE}


def production(plants):
    return sum(PRODUCERS.get(seed_of(p), 0) for p in plants if active(p))


def replacement_cost(seed, row, prices):
    cost = prices[seed] + sum(PLANTS[s]["cost"] for s in UPGRADES.get(seed, ()))
    if row in (2, 3) and seed not in {S.LILYPAD, S.CATTAIL, S.TANGLEKELP, S.SEASHROOM}:
        cost += PLANTS[S.LILYPAD]["cost"] * (2 if seed == S.COBCANNON else 1)
    if "sleep" in FLAGS[seed]:
        cost += PLANTS[S.INSTANT_COFFEE]["cost"]
    return cost


def prices(board):
    counts = Counter(p["type"] for p in board["plant_details"] if p["grounded"])
    actual = {seed_of(c): c["cost"] for c in board["cards"]}
    return [actual.get(s, (PLANTS[s]["cost"] or 0) + 50 * counts[s] * (s in UPGRADES)) for s in S]


class Evidence:
    def __init__(self, trace=False):
        self.trace = [] if trace else None
        self.timeline = deque()
        self.event_counts = Counter()
        self.loss_causes = Counter()
        self.loss_costs = Counter()
        self.spent = Counter()
        self.credits = Counter()
        self.generated = Counter()
        self.repairs = Counter()
        self.assets = {}
        self.losses = []
        self.mowers = []
        self.actions = Counter()
        self.flags = []
        self.econ_milestones = {}
        self.balance_milestones = {}
        self.cob_milestones = {}
        self.strategic_entries = []
        self.covered_frames = [0] * 6
        self.reported_frames = 0
        self.max_cobs = 0
        self.first_mature = None
        self.max_formation = 0
        self.min_formation = 1.
        self.damage = Counter()
        self.plan_payments = []
        self.current_payment = {}

    def observe(self, before, after, events, action, decision, dashboard):
        board = after["board"]
        tick = after["battle_tick"]
        self.actions[action.kind] += 1
        quote = prices(before["board"]) if any(e[1] == "plant_loss" for e in events) else None
        repair = any(e[1] == "plant_loss" and e[9] == "first_aid" for e in events)
        placements = [e for e in events if e[1] == "plant_placed"]
        semantic = decision.get("semantic_id")
        if "estimated_cost" in decision:
            record = dict(tick=before["battle_tick"], unit=semantic, forecast=decision["estimated_cost"],
                          forecast_seconds=decision["expected_seconds"], paid=0)
            self.current_payment[semantic] = record
            self.plan_payments.append(record)
        for e in placements:
            seed = S(e[3])
            if seed == S.IMITATER and action.kind == "plant":
                card = next((c for c in before["board"]["cards"] if c["slot"] == action.slot), None)
                if card:
                    seed = seed_of(card)
            if seed in PRODUCERS:
                self.assets[e[2]] = dict(tick=e[0], seed=seed.name, cost=e[8], produced=0, collected=0)
        pickup_source = getattr(self, "pickup_source", {})
        self.pickup_source = pickup_source
        for event in events:
            t, kind, ident, typ, r, c, hp, hp_after, amount, source, origin, source_type, shot = event
            self.event_counts[kind] += 1
            if self.trace is not None:
                self.trace.append(event)
            if kind in {"plant_loss", "cob_impact", "cob_fire", "activation", "mower_trigger", "burn_kill"}:
                self.timeline.append(event)
            if kind == "mower_trigger":
                self.mowers.append(event)
            elif kind == "sun_produced":
                self.generated[source] += amount
                if origin in self.assets and source == "production":
                    asset = self.assets[origin]
                    asset["produced"] += amount
                    pickup_source[ident] = origin
            elif kind == "sun_credit":
                self.credits["actual"] += hp_after - hp
                self.credits["cap_loss"] += amount - (hp_after - hp)
                if (owner := pickup_source.pop(origin, None)) is not None:
                    asset = self.assets[owner]
                    asset["collected"] += hp_after - hp
                    if asset["collected"] >= asset["cost"]:
                        asset.setdefault("payback_frames", t - asset["tick"])
            elif kind == "sun_uncollected":
                self.credits["uncollected"] += amount
                pickup_source.pop(ident, None)
            elif kind == "sun_spent":
                if semantic in self.current_payment:
                    self.current_payment[semantic]["paid"] += amount
                if placements:
                    card = next((c for c in before["board"]["cards"] if c["slot"] == action.slot), None)
                    seed = seed_of(card) if card else S(placements[-1][3])
                    self.spent["repair" if repair else spend_kind(seed, decision.get("skill"))] += amount
                else:
                    self.spent["unknown"] += amount
            elif kind == "plant_damage" and typ == S.PUMPKINSHELL:
                self.damage["pumpkin_absorbed"] += amount
            elif kind == "zombie_damage" and shot and source_type == S.COBCANNON:
                self.damage["cob_hp_removed"] += max(0, amount)
            elif kind == "plant_loss":
                asset = self.assets.get(ident)
                if asset and source == "morph":
                    amended = next((p["id"] for p in board["plant_details"] if p["row"] == r and p["col"] == c
                                    and p["type"] in PRODUCERS and p["imitates"] == S.IMITATER), None)
                    if amended is not None:
                        self.assets[amended] = self.assets.pop(ident)
                elif asset:
                    asset.update(end=t, exit=source)
                seed = S(typ)
                if source == "first_aid":
                    self.repairs[f"{r + 1},{c + 1}"] += 1
                cause = ("natural" if (source == "special" and ident == origin and seed in CONSUMABLES)
                         else source)
                self.loss_causes[f"{seed.name}/{cause}"] += 1
                if seed in IMPORTANT and cause not in EXPECTED_REMOVALS:
                    cost = replacement_cost(seed, r, quote)
                    self.loss_costs[f"{seed.name}/{cause}"] += cost
                    self.losses.append(dict(tick=t, seed=seed.name, row=r, col=c, cause=cause,
                                            source_id=origin, source_type=source_type, cost=cost))
        while self.timeline and self.timeline[0][0] < tick - 6000:
            self.timeline.popleft()
        if before["phase"] != "battle":
            return
        plants = board["plant_details"]
        cobs = sum(p["type"] == S.COBCANNON and p["grounded"] for p in plants)
        self.max_cobs = max(self.max_cobs, cobs)
        equivalent = round(production(plants) / SUN_PER_SECOND, 6)
        for levels, value, bag in ((range(1, 5), cobs, self.cob_milestones),
                                   ((16, 24, 32), equivalent, self.econ_milestones),
                                   ((1000, 2000, 4000), board["sun"], self.balance_milestones)):
            for n in levels:
                if value >= n:
                    bag.setdefault(n, dict(tick=tick, flags=board["flags"]))
        stage = decision.get("stage", "legacy")
        if not self.strategic_entries or self.strategic_entries[-1]["stage"] != stage:
            self.strategic_entries.append(dict(tick=tick, flags=board["flags"], stage=stage,
                                               reason=dashboard.get("recovery_reason")))
        if stage == "MATURE" and self.first_mature is None:
            self.first_mature = dict(tick=tick, flags=board["flags"])
        formation = dashboard.get("formation", {})
        if formation.get("total"):
            self.max_formation = max(self.max_formation, formation["complete"] / formation["total"])
            self.min_formation = min(self.min_formation, formation["complete"] / formation["total"])
        dt = tick - before["battle_tick"]
        coverage = dashboard.get("coverage")
        if coverage:
            self.covered_frames = [a + dt * bool(b) for a, b in zip(self.covered_frames, coverage)]
            self.reported_frames += dt
        if board["flags"] != before["board"]["flags"]:
            self.flags.append(dict(tick=tick, flags=board["flags"], cobs=cobs, sun=board["sun"],
                                   equivalent=equivalent, credit=dict(self.credits), spend=dict(self.spent),
                                   formation=formation, coverage=coverage, loss_cost=sum(self.loss_costs.values())))

    def result(self, frames, dropped):
        loss_cost = sum(self.loss_costs.values())
        return dict(event_counts=self.event_counts, event_drops=dropped, loss_causes=self.loss_causes,
                    loss_costs=self.loss_costs, key_loss_cost=loss_cost,
                    loss_cost_per_minute=loss_cost * 6000 / max(frames, 1), plan_payments=self.plan_payments,
                    spending=self.spent, credits=self.credits, produced=self.generated, repairs=self.repairs,
                    damage=self.damage, assets=self.assets, losses=self.losses, mowers=self.mowers,
                    max_cobs=self.max_cobs, first_mature=self.first_mature, max_formation=self.max_formation,
                    min_formation=self.min_formation if self.max_formation else None,
                    cob_milestones=self.cob_milestones, economy_milestones=self.econ_milestones,
                    balance_milestones=self.balance_milestones, strategic_entries=self.strategic_entries,
                    coverage_fraction=[f/self.reported_frames for f in self.covered_frames] if self.reported_frames else [],
                    actions=self.actions, flag_snapshots=self.flags, tail=list(self.timeline), trace=self.trace)
