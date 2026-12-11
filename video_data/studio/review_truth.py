"""Display vocabulary and geometry for native and optical acceptance frames."""
from ..calibration import Calibration
from ..recognition.geometry import logical_rect
from ..recognition.plants import display
from ..zombies.registry import CLASSES

NATIVE = "原生真值"
OPTICAL = "光学真值"
PREDICTION = "模型预测"
CAL = Calibration((0, 0, 800, 600))
LAYERS = {"subject": "主体", "base": "底座", "protection": "南瓜", "ladder": "梯子"}
COLORS = {"plant":"#58efa8", "zombie":"#61dfff", "hud":"#bda6ff",
          "evidence":"#ff82ce", "unknown":"#ffad42", "candidate":"#b2a2fa"}
NATIVE_ZOMBIES = {int(entry.kind):entry.slug for entry in reversed(CLASSES)}
EVIDENCE = {"carried_plant":"携带植物", "shovel_cursor":"铲子", "cob_aim":"瞄准",
            "sun":"阳光对象", "cob_projectile":"炮弹"}
OBSERVATION = {"visible":"可见", "clear_empty":"可确认空白", "obscured":"遮挡或不可判读",
               "uncertain_coverage":"遮挡程度不确定", "missing_render":"缺少渲染证据",
               "missing_native":"缺少原生状态"}


def cell_box(row, col):
    return logical_rect(CAL,row,col)


def cell_text(cell, layer):
    if layer not in cell:
        return "缺失"
    value = cell[layer]
    if value is None:
        return "未知"
    if layer == "ladder":
        return "有梯" if value else "空"
    return display(value)


def paint_review_board(canvas, record, width, height, *, effective):
    """Render cached ground truth with the regular Studio text board."""
    from types import SimpleNamespace
    from . import LAYERS as CONTROLS, Studio
    from .labels import value_name
    from ..schema import field

    source = record["v175_optical" if effective else "native_truth"]["cells"]
    masks = record["effective_plant_masks"]
    cells = {}
    for raw in source:
        row,col = raw["row"],raw["col"]
        index = (row-1)*9+col-1
        values = {}
        for key in (*LAYERS,"special","potato","cob","cob_side","cob_entity_id","sleep"):
            value = raw.get(key)
            if effective and key != "cob_entity_id" and index not in masks.get(key,()):
                value = None
            state = "observed" if value is not None else "unknown"
            values[key] = field(value,state)
        details = []
        if values["sleep"]["value"] is True:
            details.append("睡眠")
        state = next((values[k]["value"] for k in ("special","potato","cob") if values[k]["value"]),None)
        if state is not None:
            details = [value_name("special",state)]
        if not effective:
            if "coffee_bean" in raw.get("transient_objects",()):
                details.append("咖啡豆附着")
            for key in ("damage","protection_damage"):
                if raw.get(key) in ("light","heavy"):
                    details.append(value_name(key,raw[key]))
        values["review_state"] = " · ".join(details)
        values["review_layers"] = [
            short+cell_text({key:values[key]["value"]},key)
            for key,short in (("base","底"),("protection","瓜"),("ladder","梯"))]
        cells[row,col] = values
    enabled = SimpleNamespace(get=lambda: True)
    panel = SimpleNamespace(board=canvas,plants=False,selection=set(),sprite_pixels={},
                            art_mode=SimpleNamespace(get=lambda: "文字棋盘"),
                            layer_vars=dict.fromkeys(CONTROLS,enabled))
    Studio.display_board(panel,cells,width,height)
    return cells


def plant_label(cell):
    labels = [cell_text(cell,"subject")] if cell.get("subject") not in (None,-1) else []
    if cell.get("base") not in (None,-1):
        labels.append({16:"莲",33:"盆"}.get(cell["base"], cell_text(cell,"base")))
    if cell.get("protection") not in (None,-1):
        labels.append("南瓜")
    if cell.get("ladder") is True:
        labels.append("梯")
    return "·".join(labels)


def xywh(box):
    x,y,w,h = box
    return x,y,x+w,y+h


def truth_labels(row, mode, zombie_names):
    if mode == NATIVE:
        truth = row.get("native_truth") or {}
        cells = truth.get("cells",())
        for zombie in truth.get("board",{}).get("zombie_details",()):
            if zombie.get("rect") and not zombie.get("dying"):
                slug = NATIVE_ZOMBIES.get(zombie["type"])
                yield "zombie", xywh(zombie["rect"]), zombie_names.get(slug,f'类型 {zombie["type"]}')
        if "sun" in truth:
            yield "hud",(23,63,74,80),f'原生阳光 {truth["sun"]}'
    else:
        optical = row.get("v175_optical") or {}
        cells = optical.get("cells",())
        for zombie in optical.get("zombies",{}).get("entities",row.get("entities",())):
            if zombie.get("visible_box") and zombie.get("alive"):
                slug = zombie.get("visible_class")
                yield ("zombie" if slug else "unknown"), xywh(zombie["visible_box"]), zombie_names.get(slug,"类别未知")
        for digit in optical.get("digits",()):
            if digit.get("readable") is True and digit.get("text") is not None:
                price = digit["kind"] == "price"
                yield "hud",digit["box"],digit["text"] if price else f'阳光 {digit["text"]}'
            elif digit["kind"] == "sun" and digit.get("readable") is False:
                yield "unknown",digit["box"],"阳光不可读"
        for item in optical.get("evidence",{}).get("objects",()):
            if item.get("visible") is True:
                yield "evidence",item["box"],EVIDENCE.get(item["kind"],item["kind"])
    for cell in cells:
        label = plant_label(cell)
        if label:
            yield "plant",cell_box(cell["row"],cell["col"]),label


def unknown_groups(cells):
    pending = {(cell["row"],cell["col"]) for cell in cells
               if any(cell.get(f"readable_{key}") is not True for key in LAYERS)}
    while pending:
        group = {min(pending)}
        pending.difference_update(group)
        queue = list(group)
        for row,col in queue:
            for neighbor in ((row-1,col),(row+1,col),(row,col-1),(row,col+1)):
                if neighbor in pending:
                    pending.remove(neighbor)
                    group.add(neighbor)
                    queue.append(neighbor)
        yield group


def outline(group):
    for row,col in sorted(group):
        l,t,r,b = cell_box(row,col)
        for neighbor,line in (((row-1,col),(l,t,r,t)),((row+1,col),(l,b,r,b)),
                              ((row,col-1),(l,t,l,b)),((row,col+1),(r,t,r,b))):
            if neighbor not in group:
                yield line
