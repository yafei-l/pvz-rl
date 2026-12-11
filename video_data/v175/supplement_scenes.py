"""V17.6 supplemental fixtures using the existing native capture and input paths."""
from ..recognition.geometry import card_rect
from ..recognition.hud import glyphs
from .augment import optical_exclusion
import cv2
import numpy as np

LAND = (0, 1, 4, 5)
WATER = (2, 3)
LAYOUTS = ("opening", "transition", "mature_four", "mature_eight", "mature_ten",
           "mixed", "ladder", "damage", "dense", "effects", "special")
SUN_VALUES = (0, 5, 25, 40, 60, 80, 145, 280, 465, 680, 845, 1485, 2645, 4680, 6445,
              8645, 8860, 9465, 9645, 9840, 9865, 9880, 9965, 9990)
ACTIONS = ("plant", "shovel", "fire_cob", "collect_sun", "cancel", "failed")


def degrade_hud(image, optical, frame):
    """Apply typical HUD degradations without promoting labels after evidence is lost."""
    case = frame % 8
    if case not in (2, 3, 4):
        return image, optical
    pixels = image.copy()
    if case == 4:
        excluded = np.zeros(image.shape[:2], dtype=bool)
        for digit in optical["digits"]:
            if digit.get("text"):
                left, top, right, bottom = digit["box"]
                excluded[top:bottom,left:left+max(1,(right-left)//4)] = True
        pixels[excluded] = 24
        target = optical_exclusion(optical, excluded)
        for before, after in zip(optical["digits"], target["digits"]):
            if before.get("text") and not after.get("text"):
                after["supplement_appearance"] = "partial"
        return pixels,target
    for digit in optical["digits"]:
        if not digit.get("text"):
            continue
        left,top,right,bottom = digit["box"]
        roi = image[top:bottom,left:right]
        if case == 2:
            transformed = cv2.GaussianBlur(roi,(3,3),.55)
        else:
            ok, jpg = cv2.imencode(".jpg",roi,[cv2.IMWRITE_JPEG_QUALITY,58])
            if not ok:
                raise ValueError("Could not encode compressed HUD example")
            transformed = cv2.imdecode(jpg,cv2.IMREAD_COLOR)
        pixels[top:bottom,left:right] = transformed
        digit["compression"] = 0 if case == 2 else 2
        digit["supplement_appearance"] = "blur" if case == 2 else "compressed"
        expected = len(digit["text"])
        matched = any(len(glyphs(roi,offset=offset)) == expected and
                      len(glyphs(transformed,offset=offset)) == expected for offset in (-8,0,8))
        if not matched:
            digit.update(text=None,value=None,readable=None)
    return pixels,optical


def deck_for(job):
    spec = job["supplement_v176"]
    if spec.get("closeout"):
        from .closeout_scenes import deck

        return deck(spec)
    if spec["category"] in {"ACT", "E", "H-Card"}:
        return [1, 3, 4, 16, 14, 35, 30, 2, 15, 0], None
    cards = [1, 35, 30, 14, 16, 4, 47, 44, 8, 48]
    return cards, (4, 8, 1, 3, 30)[spec["variant"] % 5]


def layout(c, spec, rng):
    name = spec["layout"]
    style = spec["style"]
    land = list(LAND if style == 0 else (5, 0, 4, 1) if style == 1 else (1, 4, 0, 5))
    water = list(WATER if style != 1 else reversed(WATER))
    rng.shuffle(land)
    plants = []
    occupied = set()

    def put(kind, row, col, awake=0):
        plants.append((kind, row, col, awake))
        occupied.add((row, col))

    cobs = {"mature_four": 4, "mature_eight": 8, "mature_ten": 10, "transition": 2,
            "dense": 6, "effects": 4, "mixed": 4, "ladder": 4, "damage": 4}.get(name, 0)
    blocks = [(r, p) for p in ((0, 2, 4) if style == 0 else (1, 3, 5) if style == 1 else (0, 3, 5))
              for r in land + water]
    if name == "mature_eight":
        blocks = [(r, p) for r in water + land for p in ((0, 2) if style != 1 else (1, 4))]
    for row, col in blocks[:cobs]:
        for half in (col, col+1):
            if row in WATER:
                put(16, row, half)
            put(34, row, half)
        put(47, row, col)

    candidates = [(r, p) for p in (6, 7, 5, 4, 3, 2, 1, 0) for r in land]
    plants_by_scene = {
        "opening": (1, 1, 1, 1, 4, 3, 8),
        "transition": (41, 1, 34, 39, 8, 10, 37, 23, 21, 3, 4),
        "special": (8, 10, 42, 14, 15, 2, 20, 4, 4, 23, 3, 37, 21),
    }
    fill = plants_by_scene.get(name, (42, 44, 39, 10, 8, 37, 23, 3, 46, 21, 41, 34) *
                               (2 if name in ("dense", "mature_ten", "effects", "ladder") else 1))
    available = [pos for pos in candidates if pos not in occupied]
    if name != "ladder":
        rng.shuffle(available)
    ladder_sites = {}
    for kind, (row, col) in zip(fill, available):
        if kind in (42, 44, 46, 41):
            put({42: 10, 44: 39, 46: 21, 41: 1}[kind], row, col)
        put(kind, row, col, int(kind in (8, 10, 42) and (row+col) % 2 == 0))
        if name in ("ladder", "mixed", "damage", "dense") and kind not in (21, 46):
            put(30, row, col)
            if col < 7:
                ladder_sites[row] = col
    water_fill = (43, 43) if name == "opening" else (43, 42, 44, 10, 39, 43, 42, 44)
    available = [(r, p) for p in (6, 7, 4, 5, 1, 2, 3) for r in water if (r, p) not in occupied]
    for kind, (row, col) in zip(water_fill, available):
        put(16, row, col)
        if kind in (42, 44):
            put(10 if kind == 42 else 39, row, col)
        put(kind, row, col, int(kind in (42, 10) and name != "special"))
        if name != "opening":
            put(30, row, col)
    c.preset(spec["sun"], plants)
    c.ladder_sites = ladder_sites
    if name == "ladder":
        for row, col in ladder_sites.items():
            c.command(f"v12_supply_ladder {row} {max(310, col*80+161)}")
    if name in ("damage", "dense", "effects", "special", "ladder"):
        for i, row in enumerate(land):
            c.spawn(("jack", "football", "normal", "gargantuar")[i], row, 510 + 34*i)
        for row in water:
            c.spawn("duck_cone", row, 710+row*8)
    if name == "ladder":
        c.env.advance(220)
        return 220
    return 0


def start(c, job, rng):
    spec = job["supplement_v176"]
    if spec.get("closeout") not in (None, "repair", "digit"):
        from .closeout_scenes import start_scene

        return start_scene(c, spec, rng)
    category = spec["category"]
    if category in {"P", "H-Digit"}:
        return layout(c, spec, rng)
    row = LAND[(spec["style"] + spec["variant"]) % len(LAND)]
    column = (2, 3, 4)[spec["style"]]
    c.action_cell = row, column
    c.cob_cell = row, 0
    plants = [(34,row,0,0), (34,row,1,0), (47,row,0,0),
              (1, (row+1)%2, 1, 0), (10, row, 7, 0), (3, row, 6, 0),
              (16, 2, 4, 0), (43, 2, 4, 0), (30, 2, 4, 0)]
    if spec["target"] == "shovel":
        plants.append((1,row,column,0))
    if spec["target"] == "zero":
        plants += [(16, 3, 4, 0), (39, 3, 4, 0), (16, 3, 5, 0), (3, 3, 5, 0)]
    c.preset(spec["sun"], plants)
    if spec["target"] == "zero":
        c.spawn("normal", row, 96 + 80*6 + spec["variant"] % 34)
        c.spawn("duck_cone", 3, 625 + spec["variant"] % 56)
        c.spawn("pole", LAND[(LAND.index(row)+1)%4], 660)
    elif category == "E":
        c.spawn("jack" if spec["variant"] % 2 else "normal", row, 655)
        c.spawn("duck_cone", 3, 700)
    prep = (3400 + (spec["variant"] % 19)*5 if spec["target"] in ("fire_cob", "collect_sun")
            or category == "E" else 0)
    if prep:
        c.env.advance(prep)
    if spec["target"] == "zero" and spec["variant"] % 4 == 0:
        c.env.advance(420)
        prep += 420
    return prep


def choose_cob(c):
    row, col = c.cob_cell
    cannon = next(p for p in c.env.observe()["board"]["plant_details"]
                  if (p["type"], p["row"], p["col"]) == (47,row,col))
    c.command(f'aim_cob {cannon["id"]}', kind="select", selector="cob_aim")
    c.active_kind = "cob_aim"
    c.move(565, 437)


def select_card(c, slot, target):
    box = card_rect(slot+1, 10)
    c.select((box[0]+box[2])//2, (box[1]+box[3])//2, "carried_plant", target)


def perform(c, target, i, at, start, step):
    row,col = c.action_cell
    point = (80*col + 80, 125 + 85*row)
    started = start + (at-2)*step
    if i == at-2:
        if target == "shovel":
            c.select(635, 30, "shovel_cursor", point)
        elif target in ("cancel", "plant"):
            select_card(c, 0, point)
        elif target == "fire_cob":
            choose_cob(c)
    if i != at:
        return
    if target == "plant":
        c.command(f"click {point[0]} {point[1]}", kind="plant", started=started,
                  slot=1, plant=1, target=[row+1,col+1])
    elif target == "shovel":
        c.command(f"click {point[0]} {point[1]}", kind="shovel", started=started, target=[row+1,col+1])
    elif target == "cancel":
        c.command("cancel_cursor", kind="cancel", started=started, selector="carried_plant", slot=1, plant=1)
    elif target == "fire_cob":
        c.command("click 565 437", kind="fire_cob", started=started,
                  cob_source=[c.cob_cell[0]+1, c.cob_cell[1]+1], aim=[565/800,437/600])
    elif target == "failed":
        c.command(f"plant 0 {row} 0", kind="failed", slot=1, plant=1, target=[row+1,1])
    elif target == "collect_sun":
        coin = next(iter(c.env.observe()["board"]["sun_pickups"]), None)
        if coin is None:
            raise ValueError("No natural sun pickup at the planned collection tick")
        c.command(f'collect_sun {coin["id"]}', kind="collect_sun", entity_id=coin["id"],
                  aim=[min(1,max(0,coin["x"]/800)),min(1,max(0,coin["y"]/600))])
    c.active_kind = None


def before_frame(c, job, index, start_tick):
    spec = job["supplement_v176"]
    if spec.get("closeout") not in (None, "repair", "digit"):
        from .closeout_scenes import play

        play(c, spec, index, start_tick, job["sample_ticks"])
        return
    category = spec["category"]
    if category == "ACT":
        target = spec["target"]
        if target != "zero":
            at = 42 if target == "collect_sun" else (3, 43, 98, 151)[spec["variant"] % 4]
            perform(c, target, index, at, start_tick, job["sample_ticks"])
    elif category == "E":
        for case, at in (("cancel", 5), ("shovel", 14), ("fire_cob", 24)):
            if case == "shovel":
                if index == at-2:
                    c.select(635, 30, "shovel_cursor", (412, 278))
                elif index == at:
                    c.command("cancel_cursor", kind="cancel", selector="shovel_cursor")
                    c.active_kind = None
            else:
                perform(c, case, index, at, start_tick, job["sample_ticks"])
    elif category == "H-Card" and index == 1:
        row,col = c.action_cell
        if spec["sun"] < 50:
            # Use a free Puff-shroom to observe cooldown while other cards remain unaffordable.
            return
        c.command(f"plant 0 {row} {col}", kind="plant", slot=1, plant=1, target=[row+1,col+1])
    elif category == "P":
        if spec["layout"] == "special":
            if index == 4:
                card = next(x for x in c.env.observe()["board"]["plant_details"] if x["type"] == 14)
                c.command(f'plant 1 {card["row"]} {card["col"]}', kind="plant", slot=2, plant=35)
            elif index == 10:
                from .closeout_scenes import plant_legal

                plant_legal(c, 48, 0, 8)
        if spec["layout"] == "damage" and index == 8:
            c.command("shovel 2 6", kind="shovel")
