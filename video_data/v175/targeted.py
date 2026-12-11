"""Native starting conditions and observation windows for V17.6 visual recapture."""
from portable.zombie_types import Zombie

PLANTS = {"all_layers", "layered_ladder", "layer_shoveled"}
WATER = {"duck", "duck_cone", "dolphin"}
BODY = {
    "backup": "dancer", "imp": "gargantuar", "duck": "normal",
    "duck_cone": "duck_cone",
}
KINDS = {
    "duck": Zombie.DUCKY, "duck_cone": Zombie.CONE,
    **{actor.name.lower(): actor for actor in Zombie if actor not in (Zombie.DUCKY, Zombie.CONE)},
    "cone": Zombie.CONE,
}


def recipe_for(target):
    parts = target.split(":")
    if parts[0] in ("plant", "plant_stack") and parts[1] in PLANTS:
        return {"actor": "plant", "state": parts[1]}
    if parts[0] == "class" and parts[1] in KINDS:
        return {"actor": parts[1], "state": "class"}
    if parts[0] == "state" and parts[1] in KINDS:
        return {"actor": parts[1], "state": parts[2]}
    raise ValueError(f"No native recapture recipe for {target}")


def seen(c, actor, slug, state):
    phase = c.phases[actor["phase"]]
    if state == "right_walk":
        return phase == "digger_walking" and actor["x"] < 200 and not actor["eating"]
    if state == "left_eating":
        return actor["x"] < 125 and actor["eating"]
    if state == "walking":
        return phase == "zombie_normal" and not actor["eating"]
    if state == "eating":
        return actor["eating"]
    return phase == state


def start(c, job, rng):
    recipe = job["targeted"]
    slug, state = recipe["actor"], recipe["state"]
    land = [0, 1, 4, 5]
    rng.shuffle(land)
    water = [2, 3]
    rng.shuffle(water)
    rows = water if slug in WATER else land
    col = rng.choice((3, 4, 5))
    sun = rng.choice((75, 225, 500, 825, 1225, 3000))
    jitter = rng.randint(-16, 16)
    near = col * 80 + 162 + jitter
    nut = rng.choice((3, 23))
    c.command("v17_clear")
    if slug == "plant":
        if state == "layered_ladder":
            # The portable ladder setup supplies the actor. Native Update places the ladder.
            c.preset(sun, [(rng.choice((3, 23, 39)), r, 3, 0) for r in land]
                     + [(30, r, 3, 0) for r in land] + [(16, r, col, 0) for r in water])
            for r in land:
                c.command(f"v12_supply_ladder {r} {422 + jitter}")
        elif state == "all_layers":
            deck = (0, 1, 3, 6, 7, 9, 18, 21, 23, 28, 31, 39)
            plants = [(rng.choice(deck), r, p, 0) for r in land for p in rng.sample(range(8), 6)]
            for r in water:
                for p in rng.sample(range(8), 5):
                    plants.append((16, r, p, 0))
                    if rng.random() < .65:
                        plants.append((rng.choice((0, 1, 6, 7, 18, 28)), r, p, 0))
            c.preset(sun, plants)
        else:
            sites = [(r, (col + step) % 6 + 1) for r in water for step in range(3)]
            plants = [(16, r, p, 0) for r, p in sites]
            plants += [(rng.choice((3, 23, 39)), r, p, 0) for r, p in sites]
            plants += [(30, r, p, 0) for r, p in sites]
            plants += [(rng.choice((1, 3, 23, 30, 39)), r, rng.randint(1, 6), 0) for r in land]
            c.preset(sun, plants)
            c.targeted_shovels = sites if state == "layer_shoveled" else []
        return 0

    if slug == "bobsled":
        c.preset(sun, [(3, land[3], 0, 0)])
        for r in land[:3]:
            c.spawn("zamboni", r, 550 + jitter)
        c.env.advance(100)
        c.command("v17_clear")
        for r in land[:3]:
            c.spawn("bobsled", r, 620 + jitter)
        for actor in c.env.observe()["board"]["zombie_details"]:
            if actor["type"] == Zombie.BOBSLED and actor["helmet_hp"]:
                c.command(f'v17_damage {actor["id"]} {actor["helmet_hp"]}')
        return 100

    plants = ([] if state == "crush_event" else
              [(rng.choice((1, 3, 23, 30)), r, rng.randint(0, 3), 0) for r in land[2:]])
    if state in ("eating", "polevaulter_in_vault", "gargantuar_smashing",
                 "ladder_placing", "dolphin_in_jump", "left_eating"):
        for r in rows[:2]:
            p = 0 if state == "left_eating" else col
            if r in water:
                plants.append((16, r, p, 0))
            plants.append((3 if slug == "dolphin" else nut, r, p, 0))
    if state == "crush_event":
        plants.extend((nut, r, p, 0) for r in rows for p in range(col + 1))
    if slug == "jack":
        plants.extend((kind, r, p, 0) for r in rows[:2] for p in (5, 6, 7) for kind in (23, 30))
    if slug == "bungee":
        plants.extend((3, r, p, 0) for r in rows[:2] for p in range(2, 7))
    if slug == "imp":
        plants.extend((1, r, 0, 0) for r in rows[:2])
    if state == "ladder_placing":
        plants.extend((30, r, col, 0) for r in rows[:2])
    c.preset(sun, plants)

    if slug == "ladder":
        for r in rows[:2]:
            c.command(f"v12_supply_ladder {r} {col * 80 + 182 + jitter}")
    else:
        spawn_rows = rows if state in ("right_walk", "crush_event") else rows[:1] if slug in (
            "dancer", "backup", "bungee") else rows[:2]
        for i, r in enumerate(spawn_rows):
            x = 65 + i * 18 + jitter if slug == "digger" else near + 13 * i
            if slug == "dolphin":
                x = 736 + jitter // 2 + i * 13
            if state == "crush_event":
                x = col * 80 + 115 + jitter + i * 10
            if slug == "jack":
                x = 755 + jitter + i * 15
            if slug in ("dancer", "backup"):
                x = 480 + jitter
                r = rng.choice((1, 4))
            if slug in ("imp", "redeye") and state != "gargantuar_smashing":
                x = 600 + i * 40 + jitter
            c.spawn(BODY.get(slug, slug), r, x)

    for actor in c.env.observe()["board"]["zombie_details"]:
        damage = 0
        if state == "damaged" and actor["type"] == Zombie.ZAMBONI:
            # Cross an actual sprite damage threshold and stay alive.
            damage = int(actor["max_hp"] * rng.choice((.45, .70)))
        if slug in ("imp", "redeye") and actor["type"] in (Zombie.GARGANTUAR, Zombie.REDEYE):
            damage = int(actor["max_hp"] * .52)
        if state == "equipment_absent" and actor["type"] == Zombie.CONE:
            damage = actor["helmet_hp"]
        if state == "balloon_popping" and actor["type"] == Zombie.BALLOON:
            damage = actor["flying_hp"]
        while damage > 0:
            amount = min(1900, damage)
            c.command(f'v17_damage {actor["id"]} {amount}')
            damage -= amount

    if state == "damaged":
        # Let hit flash finish so actual changed body textures are visible.
        c.env.advance(28)
        return 28
    if state == "class" and slug == "backup":
        state = "dancer_rising"
    if state in ("class", "walking", "crush_event", "equipment_absent", "balloon_popping"):
        return 0
    caps = {"jack": 6200, "digger": 3750, "bungee": 3750, "dancer": 3750, "backup": 3750}
    return seek(c, slug, state, caps.get(slug, 1800))


def seek(c, slug, state, cap):
    for ticks in range(0, cap, 4):
        board = c.env.observe()["board"]
        if any(a["type"] == KINDS[slug] and not a["dying"] and seen(c, a, slug, state)
               for a in board["zombie_details"]):
            return ticks
        c.env.advance(4)
    return ((cap + 3) // 4) * 4


def before_frame(c, job, index):
    sites = getattr(c, "targeted_shovels", ())
    if index % 5 == 2 and index // 5 < len(sites):
        row, col = sites[index // 5]
        c.command(f"shovel {row} {col}", kind="shovel")
