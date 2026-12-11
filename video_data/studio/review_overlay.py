"""Display-only overlays for the local V17.6 zombie review."""
from functools import lru_cache
from pathlib import Path
import os

from PIL import Image, ImageDraw, ImageFont

from ..zombies.registry import CLASSES


TITLES = {entry.slug: entry.title for entry in CLASSES}
TITLES["gargantuar"] += "（白眼）"
PALETTE = ("#ffe168", "#ff87be", "#6ae3ff", "#ffab70", "#e4b2ff", "#fff5ee",
           "#80aaff", "#ff9191", "#cbdaff", "#ffbeea", "#ffd087")
COLORS = {entry.slug: PALETTE[index % len(PALETTE)] for index, entry in enumerate(CLASSES)}
OPTIONS = ("检测框", "类别", "置信度", "行号", "编号")


def title(category):
    return TITLES.get(category, "类别未知")


@lru_cache(maxsize=24)
def font(size):
    directory = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for path in (directory / "msyhbd.ttc", directory / "msyh.ttc",
                 Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")):
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def label_position(box, label_size, frame_size, placed):
    x1, y1, x2, y2 = box
    width, height = label_size
    frame_width, frame_height = frame_size
    if width+2 > frame_width or height+2 > frame_height:
        return None
    for x, y in ((x1+2, y1+2), (x1+2, y1-height-2), (x2-width-2, y1+2),
                 (x1+2, y2-height-2)):
        x = max(1, min(x, frame_width-width-1))
        y = max(1, min(y, frame_height-height-1))
        rect = (x, y, x+width, y+height)
        if all(rect[2] < a or c < x or rect[3] < b or d < y for a, b, c, d in placed):
            return rect
    return None


def dashed(draw, box, fill, width):
    x1, y1, x2, y2 = box
    for x in range(x1, x2+1, 9):
        draw.line((x, y1, min(x+4, x2), y1), fill=fill, width=width)
        draw.line((x, y2, min(x+4, x2), y2), fill=fill, width=width)
    for y in range(y1, y2+1, 9):
        draw.line((x1, y, x1, min(y+4, y2)), fill=fill, width=width)
        draw.line((x2, y, x2, min(y+4, y2)), fill=fill, width=width)


def overlay(original, hits=(), options=OPTIONS, size=None, truth=(), *, selected=None, low_score=None):
    picture = (original.resize(size, Image.Resampling.BILINEAR)
               if size and size != original.size else original.copy())
    width, height = picture.size
    draw = ImageDraw.Draw(picture)
    compact = not {"类别", "置信度", "行号"}.intersection(options)
    face = font(max(10, min(14, round(12*width/800))) if compact else max(12, round(15*width/800)))

    def scaled(box):
        return tuple(max(0, min(length-1, round(value*length/base)))
                     for value, length, base in zip(box, (width, height)*2, (800, 600)*2))

    for box in truth:
        dashed(draw, scaled(box), "#ffffff", 2)

    labels, highlight = [], None
    for number, hit in hits:
        box = scaled(hit.box)
        color = COLORS.get(hit.category, "#eeeeee")
        if "检测框" in options:
            if number == selected:
                highlight = box, color
            elif low_score is not None and hit.score < low_score:
                dashed(draw, box, "#14131a", 3)
                dashed(draw, box, color, 1)
            else:
                draw.rectangle(box, outline="#14131a", width=3)
                draw.rectangle(box, outline=color, width=1)
        fields = {"编号": f"#{number}", "类别": title(hit.category),
                  "置信度": f"{hit.score:.2f}", "行号": f"第{hit.lane}行" if hit.lane else "行未知"}
        label = " ".join(fields[key] for key in ("编号", "类别", "置信度", "行号") if key in options)
        if label:
            labels.append((number, box, label, color))

    if highlight is not None:
        box, color = highlight
        draw.rectangle(box, outline="#14131a", width=5)
        draw.rectangle(box, outline=color, width=3)

    placed = []
    for number, box, label, color in sorted(labels, key=lambda item: item[0] != selected):
        left, top, right, bottom = draw.textbbox((0, 0), label, font=face, stroke_width=1)
        rect = label_position(box, (right-left, bottom-top), picture.size, placed)
        if rect is None:
            continue
        placed.append(rect)
        draw.text((rect[0]-left, rect[1]-top), label, font=face, fill=color if compact else "#ffffff",
                  stroke_width=1, stroke_fill="#14131a")
    return picture
