"""Frozen Pool Endless workbench rule policy (version 1)."""

from .pool import Seed, cell_allowed


LAND = (0, 5, 1, 4)
POOL = (2, 3)
DECK = (
    Seed.SUNFLOWER, Seed.IMITATER, Seed.LILYPAD, Seed.KERNELPULT, Seed.CATTAIL,
    Seed.SQUASH, Seed.MELONPULT, Seed.WINTERMELON, Seed.COBCANNON, Seed.BLOVER,
)


def deck_for(stage):
    return DECK if stage % 2 else (*DECK[1:], DECK[0])


def plant_action(cards, seed, cells):
    card = cards.get(seed)
    if card is None or not card["available"]:
        return None
    for row, col in cells:
        if cell_allowed(card["plant_rows"], row, col):
            return {"type": "plant", "slot": card["slot"], "row": row, "col": col}
    return None


def policy(state):
    board = state["board"]
    if board["sun_pickups"]:
        return {"type": "collect_sun"}
    cards = {card["type"]: card for card in board["cards"]}
    plants = board["plant_details"]
    enemies = [z for z in board["zombie_details"] if not z["dying"] and not z["hypnotized"]]

    def build(seed, cells):
        return plant_action(cards, seed, cells)

    squash = build(Seed.SQUASH, ((z["row"], max(0, min(7, int((z["x"] - 100) / 80))))
                                for z in sorted(enemies, key=lambda z: z["x"]) if z["x"] < 390))
    if squash:
        return squash
    if any(z["type"] == 16 and z["x"] < 540 for z in enemies):
        action = build(Seed.BLOVER, ((row, 8) for row in LAND))
        if action:
            return action

    for row, mask in enumerate(state["legal"]["cob_target_rows"]):
        candidates = sorted((z for z in enemies if z["row"] == row and 0 < z["x"] < 750), key=lambda z: z["x"])
        if candidates:
            col = max(0, min(8, int((candidates[0]["x"] - 20) / 80)))
            if mask & (1 << col):
                return {"type": "fire_cob", "row": row, "col": col}
    if len(enemies) >= 4:
        cannon = next((plant["id"] for plant in plants if plant["can_aim_cob"]), None)
        if cannon is not None:
            return {"type": "aim_cob", "id": cannon}

    def has(seed, row, col=None):
        return any(p["type"] == seed and p["row"] == row and (col is None or p["col"] == col) for p in plants)

    if any(state["legal"]["cob_target_rows"]):
        return None
    # Fill the back with economy, then cover every threatened lane.
    for seed in (Seed.SUNFLOWER, Seed.IMITATER):
        action = build(seed, ((row, col) for col in range(3) for row in LAND))
        if action:
            return action

    land_needs = sorted(
        (row for row in LAND if not any(has(seed, row) for seed in
                                      (Seed.KERNELPULT, Seed.MELONPULT, Seed.WINTERMELON, Seed.COBCANNON))),
        key=lambda row: min((z["x"] for z in enemies if z["row"] == row), default=999),
    )
    wet = [(row, 4) for row in POOL]
    action = build(Seed.CATTAIL, wet)
    if action:
        return action
    action = build(Seed.LILYPAD, ((row, col) for row, col in wet if not has(Seed.CATTAIL, row, col)))
    if action:
        return action
    action = build(Seed.KERNELPULT, ((row, 3) for row in land_needs))
    if action:
        return action
    if land_needs or not any(p["type"] == Seed.CATTAIL for p in plants):
        return None

    # One cannon upgrade exercises the two-Kernel-pult prerequisite.
    if not has(Seed.COBCANNON, 0):
        action = build(Seed.COBCANNON, [(0, 3)]) or build(Seed.KERNELPULT, [(0, 4)])
        if action:
            return action
        if board["sun"] < 525:
            return None

    defense = [(row, col) for col in (3, 2, 5, 6, 7) for row in POOL] + [
        (row, col) for col in (5, 6, 7) for row in LAND
    ]
    for seed, cells in (
        (Seed.WINTERMELON, defense),
        (Seed.MELONPULT, defense),
        (Seed.LILYPAD, ((row, col) for col in (3, 2, 5) for row in POOL)),
        (Seed.LILYPAD, ((row, col) for col in (0, 1, 2, 3, 5, 6, 7) for row in POOL)),
        (Seed.SUNFLOWER, ((row, col) for col in (0, 1) for row in POOL)),
        (Seed.KERNELPULT, ((row, col) for col in (4, 7, 8) for row in LAND)),
    ):
        action = build(seed, cells)
        if action:
            return action
    return None


def test_policy(state):
    if state["phase"] == "choose_cards":
        return {"type": "choose_cards", "cards": deck_for(state["board"]["stage"]), "imitates": Seed.SUNFLOWER}
    return policy(state) if state["phase"] == "battle" else None
