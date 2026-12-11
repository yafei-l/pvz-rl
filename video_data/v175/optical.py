"""Label render contributions from tagged native draws and explicit state rules."""
from collections import defaultdict

import cv2
import numpy as np
from pycocotools import mask

from ..recognition.geometry import card_rect, logical_rect, plant_anchor
from ..recognition.hud import SUN, glyphs
from ..recognition.states import MUSHROOMS, SPECIALS
from ..tools.v17_1_capture import SHAPE
from ..tools.v17_3_audit import states
from ..tools.v17_3_labels import CAL, LAYERS
from ..v174.models import E_CLASSES, P_CLASSES

E_SOURCES = {101: "shovel_cursor", 102: "cob_aim", 103: "carried_plant", 0: "sun", 1: "cob_projectile"}
TAGGED = {0, 1, 5, 104, 105, 106, 107, 108, 101, 102, 103}
# Each layer has its own minimum contribution and external obstruction condition.
LAYER_LIMITS = {"subject": (.30, .20, 32), "base": (.20, .16, 14),
                "protection": (.22, .23, 25), "ladder": (.34, .12, 9)}
FOREGROUND = {2, 9, 11, 13}  # Zombies, particles, ice, fog.
GROUND_BANDS = {"subject": (.30, -.65, .08), "base": (.32, -.16, .12),
                "protection": (.36, -.52, .10), "ladder": (.28, -.62, .08)}


def draw_key(layer):
    actor, source, order, *_ = layer
    if source not in TAGGED:
        return None
    if source <= 5 and not actor:
        return None
    return source, actor, order if source in (106, 107, 108) else 0


def geometry(layers, bgr, *, confusers=False, sources=None, need_blocked=True):
    bounds = {}
    keys = [(layer[1],layer[0],layer[2]) if confusers and layer[1] in (4,9) else draw_key(layer)
            for layer in layers]
    if sources is not None:
        keys = [key if key is not None and (key[0] in sources or confusers and key[0] in (4,9)) else None
                for key in keys]
    white = (np.all(bgr >= 245, axis=2) if sources is None
             else cv2.inRange(bgr,(245,245,245),(255,255,255)).astype(bool))
    flash = white.mean() >= .90
    need_glare = sources is None or (not flash and white.any())
    trans = np.ones(SHAPE, dtype=np.float32)
    foreground = np.zeros(SHAPE, dtype=np.float32) if need_blocked else None
    additive = np.zeros(SHAPE, dtype=np.float32) if need_glare else None
    for key, layer in zip(keys, layers):
        if key is None:
            continue
        x, y, pixels = layer[5], layer[6], layer[-1]
        h, w = pixels.shape
        l, t, r, b = bounds.get(key, (x, y, x+w, y+h))
        bounds[key] = (min(l,x),min(t,y),max(r,x+w),max(b,y+h))
    planes = {key: np.zeros((2,b-t,r-l), np.float32) for key,(l,t,r,b) in bounds.items()}
    for key, layer in zip(reversed(keys), reversed(layers)):
        if additive is None and layer[4] == 2 and key is None:
            continue
        x,y,pixels = layer[5],layer[6],layer[-1]
        h,w = pixels.shape
        remaining = trans[y:y+h,x:x+w]
        a = pixels.astype(np.float32)/255.
        if key is not None:
            l,t,_,_ = bounds[key]
            full, visible = planes[key][:,y-t:y-t+h,x-l:x-l+w]
            full += (1-full)*a
            visible += a*remaining
        if layer[4] == 1:
            if foreground is not None and layer[1] in FOREGROUND:
                foreground[y:y+h,x:x+w] += a*remaining
            remaining *= 1-a
        elif layer[4] == 2 and additive is not None:
            contribution = additive[y:y+h,x:x+w]
            contribution += (1-contribution)*a*remaining
    # Additive layers do not occlude geometrically. Only use them as glare where
    # the final pixels have actually clipped. The engine also emits full flashes.
    washout = white if flash or additive is None else white & (additive >= .20)
    blocked = (foreground >= .70) | washout if foreground is not None else None
    result = {}
    for key, (left, top, _, _) in bounds.items():
        full, visible = planes[key] >= .1
        height, width = full.shape
        visible &= ~washout[top:top+height,left:left+width]
        count, retained = int(full.sum()), int(visible.sum())
        x,y,w,h = cv2.boundingRect(visible.astype(np.uint8))
        result[key] = {"box": [left+x, top+y,left+x+w,top+y+h] if retained else None,
                       "full_pixels": count, "visible_pixels": retained,
                       "visibility": retained/max(1,count)}
        if retained and key[0] in (5,104):
            encoded = mask.encode(np.asfortranarray(visible[y:y+h,x:x+w], dtype=np.uint8))
            result[key]["visible_support"] = {"size": encoded["size"], "counts": encoded["counts"].decode("ascii")}
    return result, blocked


def pad(box, amount):
    l,t,r,b = box
    return [max(0,l-amount),max(0,t-amount),min(800,r+amount),min(600,b+amount)]


def fraction(blocked, box):
    l,t,r,b = box
    roi = blocked[max(0,t):min(600,b),max(0,l):min(800,r)]
    return float(roi.mean()) if roi.size else 0.


def digits_and_cards(draws, board, bgr, evidence, blocked):
    digits, cards = [], []
    types = list(board["cards"])
    cursors = [obj["entity_id"] for obj in evidence["objects"] if obj["kind"] == "carried_plant"]
    cursor_known = bool(cursors) or "carried_plant" in evidence["verified_classes"]
    observed_digits = set()
    for (source, actor, order), item in draws.items():
        if source not in (107, 108):
            continue
        box = pad(item["box"],3) if item["box"] else None
        if box is None:
            continue
        l,t,r,b = box
        roi = bgr[t:b,l:r]
        text = str(order)
        contrast = int(roi.max())-int(roi.min()) >= 38
        readable = item["visibility"] >= .82 and item["visible_pixels"] >= 5 and contrast
        method = "tagged_glyph_draw"
        # The sun bank's own render layers can reduce tagged alpha while all
        # dark digits remain clear in the final fixed ROI.
        if not readable and source == 108 and contrast and item["visibility"] >= .50 and fraction(blocked,SUN) <= .02:
            a,c,d,e = SUN
            patch = bgr[c:e,a:d]
            if all(len(glyphs(patch,offset=offset,with_geometry=True)) == len(text) for offset in (-8,0,8)):
                readable = True
                method = "tagged_glyph_and_clear_sun_strokes"
        observed_digits.add((source, actor))
        digits.append(dict(box=box, kind="sun" if source == 108 else "price", slot=actor or None,
                           text=text if readable else None,
                           value=order if readable else None, readable=readable, compression=0,
                           evidence=method))
    expected_digits = [(108, 0, SUN)]
    for entry in types:
        slot = entry["slot"]+1
        l,t,r,b = card_rect(slot,len(types))
        expected_digits.append((107,slot,(l,b-20,r,b)))
    for source, actor, box in expected_digits:
        if (source, actor) not in observed_digits:
            obscured = fraction(blocked, box) >= .80
            digits.append(dict(box=box, kind="sun" if source == 108 else "price", slot=actor or None,
                               text=None, value=None, readable=False if obscured else None, compression=0,
                               evidence="occluded_roi" if obscured else "missing_glyph_support"))
    shades = {actor: (order, draw) for (source,actor,order), draw in draws.items() if source == 106}
    for entry in types:
        slot = entry["slot"]+1
        item = draws.get((105,slot,0))
        box = card_rect(slot,len(types))
        if not item:
            cards.append(dict(slot=slot, slots=len(types), box=box, identity=None, ready=None,
                              progress=None, selected=None, readable=False if fraction(blocked,box)>=.85 else None))
            continue
        shade, material = shades.get(slot, (None, None))
        # The dark layer redraws the same packet art with the clipped mask.
        # Its contributed pixels count towards total visible packet coverage.
        shade_pixels = material["visible_pixels"] if material is not None else 0
        readable = ((item["visible_pixels"]+shade_pixels) >= max(180,.20*item["full_pixels"])
                    and fraction(blocked,box) < .85)
        progress = None
        ready = None
        if readable and material and material["visible_pixels"] >= 6 and entry["cooldown"] > 0:
            progress = float(np.clip(1-(shade-2)/68, 0, 1))
            ready = False
        elif readable and shade is None and entry["cooldown"] == 0 and entry["active"]:
            progress, ready = 1., True
        cards.append(dict(slot=slot, slots=len(types), box=box, identity=entry["type"] if readable else None,
                          readable=readable, ready=ready, progress=progress,
                          selected=slot in cursors if readable and cursor_known else None,
                          appearance={"support": item, "shadow": material, "shade_height":shade,
                                      "native_cooldown": entry["cooldown"]}))
    return digits, cards


def evidence_rows(draws, board, tick, active_kind):
    objects = []
    ids = {0: {p["id"] for p in board["sun_pickups"]},
           1: {p["id"] for p in board["cob_projectiles"]}}
    complete = set(E_CLASSES)
    # Active input with no render proof is unknown; darkness/occlusion cannot certify background.
    for (source, actor, order), data in draws.items():
        kind = E_SOURCES.get(source)
        if not kind or (source in ids and actor not in ids[source]):
            continue
        if data["visible_pixels"] < 5 or data["box"] is None:
            complete.discard(kind)
            continue
        l,t,r,b = data["box"]
        objects.append(dict(kind=kind, entity_id=actor, box=data["box"], center=[(l+r-1)/2,(t+b-1)/2],
                            visible=True, rendered=True, tick=tick,
                            occluded=data["visibility"] < .80, visible_pixels=data["visible_pixels"]))
    for source, native_ids in ids.items():
        if native_ids - {o["entity_id"] for o in objects if o["kind"] == E_SOURCES[source]}:
            complete.discard(E_SOURCES[source])
    if active_kind and not any(o["kind"] == active_kind for o in objects):
        complete.discard(active_kind)
    seen = defaultdict(list)
    for obj in objects:
        x,y=obj["center"]
        seen[obj["kind"],int(x/5),int(y/5)].append(obj)
    for group in seen.values():
        for item in group:
            item["heatmap_collision"] = len(group)>1
    return {"objects":objects, "verified_classes":sorted(complete)}


def ground_region(row, col, layer):
    l,t,r,b = logical_rect(CAL,row,col)
    x,y = plant_anchor(CAL,row,col)
    half,top,bottom = GROUND_BANDS[layer]
    return (round(x-half*(r-l)),round(y+top*(b-t)),
            round(x+half*(r-l)),round(y+bottom*(b-t)))


def plant_rows(native, board, draws, blocked, action_tags):
    plants = {(p["type"],p["row"]+1,p["col"]+1): p for p in board["plant_details"] if p["grounded"]}
    beans = {(p["row"]+1,p["col"]+1): draws.get((5,p["id"],0))
             for p in board["plant_details"] if p["type"] == 35}
    result = []
    for cell in native["cells"]:
        r,c = cell["row"],cell["col"]
        row = dict(row=r,col=c)
        render_info = {}
        observation = {}
        for key in LAYERS:
            value = cell[key]
            floor, obstacle, pixels = LAYER_LIMITS[key]
            present = value not in (False,-1,None) if key == "ladder" else value not in (-1,None)
            information = None
            if present:
                if key == "ladder":
                    information = draws.get((104,1+(r-1)*9+c-1,0))
                else:
                    col = c-1 if key == "subject" and value == 47 and cell["cob_side"]=="right" else c
                    plant = plants.get((value,r,col))
                    information = draws.get((5,plant["id"],0)) if plant else None
                labeled = (information["visibility"] >= floor and information["visible_pixels"] >= pixels
                           if information else None)
                state = "visible" if labeled is True else "obscured" if information else "missing_render"
            else:
                cover = fraction(blocked,ground_region(r,c,key))
                labeled = (True if cover <= obstacle else False if cover >= .80 else None) if value is not None else None
                state = ("missing_native" if value is None else "clear_empty" if labeled is True else
                         "obscured" if labeled is False else "uncertain_coverage")
            row[f"readable_{key}"] = labeled
            row[key] = value if labeled is True else None
            observation[key] = state
            if information:
                render_info[key] = information
        if row["subject"] is not None:
            st, seed = cell["special"],row["subject"]
            bean = beans.get((r,c))
            if seed in MUSHROOMS and st == "dormant" and bean and bean["visibility"] >= .30 and bean["visible_pixels"] >= 32:
                st = "waking"
                row["visible_coffee_attachment"] = bean["box"]
            row["sleep"] = cell["sleep"] if seed in MUSHROOMS else None
            row["special"] = st if st in SPECIALS.get(seed, ()) else None
            row["potato"] = st if seed == 4 and st in P_CLASSES["potato"] else None
            row["cob"] = st if seed == 47 and st in P_CLASSES["cob"] else None
            row["cob_side"] = cell["cob_side"]
            if seed == 47:
                row["cob_entity_id"] = cell["cob_entity_id"]
        for key, field in (("subject","damage"),("protection","protection_damage")):
            if row.get(key) not in (None,-1) and cell.get(field) in ("light","heavy"):
                row[f"visible_{field}"] = cell[field]
        row["transition_tags"] = action_tags.get((r,c), [])
        row["render_contributions"] = render_info
        row["observation"] = observation
        result.append(row)
    return result


def zombie_rows(annotation, board, previous, crush):
    plants = annotation["effects"].get("5")
    plants = mask.decode(plants).astype(bool) if plants else None
    output = []
    for entity in annotation["entities"]:
        identifier = entity["id"]
        kind,tags = states(entity, previous.get(identifier), plants, {"board":board})
        if kind == "normal" and entity["native_appearance"] == "duck":
            kind = "duck"
        old = previous.get(identifier)
        if kind == "digger":
            delta = entity["x"]-old["x"] if old else 0.
            if delta > .25 and entity["backwards"] and entity["phase_name"] == "digger_walking":
                tags.add("right_walk")
            else:
                tags.discard("right_walk")
            if entity["x"] < 125 and entity["eating"]:
                tags.add("left_eating")
        if kind=="dolphin" and entity["phase_name"] in ("dolphin_walking_in_pool","dolphin_walking_without_dolphin"):
            tags.add("dolphin_dismounted")
        if identifier in crush:
            tags.add("crush_event")
        previous[identifier] = entity
        output.append(entity | {"native_slug":kind,"state_tags":sorted(tags)})
    return {"exhaustive":True,"entities":output}
