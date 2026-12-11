"""Targeted closeout scenes using legal packets, real updates and rendered state."""
import numpy as np

from .supplement_scenes import LAND, choose_cob, perform


def deck(spec):
    scene = spec["closeout"]
    if scene in ("repair", "digit"):
        return [1,35,30,14,16,4,47,44,8,48], 8
    return [1,35,30,14,16,4,2,20,8,48], 8


def plant_legal(c, kind, row, col):
    board = c.env.observe()["board"]
    packet = next(card for card in board["cards"] if card["type"] == kind)
    if not packet["plant_rows"][row] & (1 << col):
        occupants = [p["type"] for p in board["plant_details"] if (p["row"], p["col"]) == (row,col)]
        raise ValueError(f"Illegal plant {kind} at {(row,col)}: occupants={occupants}, "
                         f"cooldown={packet['cooldown']}, cost={packet['cost']}, sun={board['sun']}")
    c.command(f"plant {packet['slot']} {row} {col}", kind="plant", slot=packet["slot"]+1,
              plant=kind, target=[row+1,col+1])


def start_scene(c, spec, rng):
    name = spec["closeout"]
    variant, style = spec["variant"],spec["style"]
    row = LAND[(variant+style)%4]
    other = LAND[(LAND.index(row)+1+style)%4]
    col = 3+(variant//4+style)%3
    c.action_cell = row,col
    c.cob_cell = row,0
    c.alt_cob = other,0
    plants = [(1, row, 8, 0)]
    prep = 0
    if name == "instant":
        plants += [(2,row,1,0),(20,other,2,0),(15,row,6,0),(4,other,7,0)]
        plants += [(16,2,4,0),(3,2,4,0),(30,2,4,0)]
    elif name == "ladder":
        plants += [(3,row,col,0),(30,row,col,0),(23,other,col,0)]
        plants += [(16,r,p,0) for r,p in ((2,3),(3,5))]
        plants += [(3,r,p,0) for r,p in ((2,3),(3,5))]
        plants += [(30,r,p,0) for r,p in ((2,3),(3,5))]
    elif name in ("effects", "complex"):
        plants += [(34,r,p,0) for r in (row,other) for p in (0,1)]
        plants += [(47,r,0,0) for r in (row,other)]
        plants += [(39,row,5,0),(10,other,5,0),(23,other,6,0)]
        prep = 3450
    elif name == "potato":
        plants += [(4,row,col,0),(23,other,5,0),(30,other,5,0)]
        prep = 1450
    elif name == "cooldown":
        plants += [(3,other,7,0)]
    c.preset(spec["sun"],plants)
    if name == "ladder":
        c.command(f"v12_supply_ladder {row} {col*80+170}")
        c.spawn("normal",other,col*80+205)
    if name == "cooldown":
        plant_legal(c,1,row,col)
        prep = 730
    if name == "potato":
        for delta in (0,11,22,33):
            c.spawn("bucket",other,528+delta)
    if prep:
        c.env.advance(prep)
    if name in ("effects","complex"):
        c.spawn("football",row,290+16*style)
        c.spawn("cone",other,550)
        if name == "effects":
            c.closeout_confusers = True
            c.spawn("bungee",other,395)
    elif name == "potato":
        c.spawn("normal",row,col*80+187)
    return prep


def optical_confusers(layers, board, image, evidence):
    """Verified target negatives with native alternate sprites in the RGB."""
    verified = set(evidence["verified_classes"])
    absent = verified - {o["kind"] for o in evidence["objects"]}
    cobs = {obj["id"] for obj in board["cob_projectiles"]}
    negatives = []
    for (source, actor, _), layer in layers.items():
        if not layer["box"] or layer["visible_pixels"] < 36 or layer["visibility"] < .40:
            continue
        name = None
        if source == 4 and "cob_aim" in absent:
            name = ("cob_aim","bungee_target_marker")
        elif source == 1 and actor not in cobs and "cob_projectile" in absent:
            name = ("cob_projectile","non_cob_flying_projectile")
        elif source == 9 and "sun" in absent:
            l,t,r,b = layer["box"]
            blue,green,red = image[t:b,l:r].transpose(2,0,1)
            yellow = (red>220)&(green>175)&(blue<130)
            if np.count_nonzero(yellow) >= 45 and 7 <= r-l <= 180 and 7 <= b-t <= 180:
                name = ("sun","yellow_native_particle_effect")
        if name:
            negatives.append({"kind":name[0],"confuser":name[1],"box":layer["box"]})
    return negatives


def fire(c, location):
    original = c.cob_cell
    c.cob_cell = location
    choose_cob(c)
    row,col = location
    c.command("click 565 437", kind="fire_cob", cob_source=[row+1,col+1], aim=[565/800,437/600])
    c.active_kind = None
    c.cob_cell = original


def play(c, spec, index, start, step):
    case = spec["closeout"]
    row,col = c.action_cell
    if case == "instant":
        if index == 1:
            plant_legal(c,35,row,6)
        elif index == 6:
            plant_legal(c,48,row,col)
    elif case == "ladder":
        if index > 15 and index < 65 and not getattr(c,"closeout_removed",False):
            if (row,col) in {tuple(pos) for pos in c.env.observe()["board"]["ladders"]}:
                c.ladder_seen = getattr(c,"ladder_seen",0)+1
                if c.ladder_seen == 12:
                    c.command(f"shovel {row} {col}",kind="shovel",target=[row+1,col+1])
                    c.closeout_removed = True
    elif case in ("effects","complex"):
        if index == (10 if case == "effects" else 31):
            fire(c,c.cob_cell)
        elif index == (17 if case == "effects" else 36):
            fire(c,c.alt_cob)
        if case == "effects" and index in (0,72):
            c.command("collect_sun all")
        if case == "complex":
            if index == 3:
                plant_legal(c,1,row,col)
            elif index == 47:
                c.command(f"shovel {row} {col}",kind="shovel",target=[row+1,col+1])
            elif index == 49:
                plant_legal(c,8,row,col)
            elif index == 65:
                plant_legal(c,30,row,col)
            elif index == 80:
                r,_ = c.alt_cob
                plant_legal(c,35,r,5)
            elif index in (154,156):
                perform(c,"cancel",index,156,start,step)
            elif index == 157:
                perform(c,"failed",index,157,start,step)
