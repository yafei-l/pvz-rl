"""Generate optical zombie boxes, native state logs and independent videos."""
import argparse
from base64 import b64encode
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import random
import re
from time import perf_counter

import av
import cv2
import numpy as np
from PIL import Image

from portable.env import DEFAULT_CONFIG, PortableEnv, steam_resources
from ..sources import atomic_json, digest
from ..zombies.registry import CLASS_ID, CLASSES, visible_class
from .capture import ROOT
from .continuous import configured_preset

EXE = ROOT / "build/portable-native/pvz-portable-v17.exe"
DECK = [1, 3, 4, 16, 14, 35, 30, 2, 36, 0]


def render(env, kind="zombie", hidden=0):
    response = env._call(f"v17_capture {kind} {hidden}")
    if not response["window_hidden"]:
        raise RuntimeError("Expected the hidden capture window")
    path = env.directory / "profile/v9-frame.ppm"
    with Image.open(path) as picture:
        image = np.array(picture.convert("RGB"))[:, :, ::-1].copy()
    path.unlink()
    return image, response


def optical_mask(image, suppressed, actor):
    delta = np.max(cv2.absdiff(image, suppressed), axis=2)
    # Extent guards remove unrelated animation redraws. Within them the mask
    # uses framebuffer differences, including head and held equipment.
    x, y = actor["x"], actor["y"]
    left, right = max(0, int(x-105)), min(image.shape[1], int(x+260))
    top, bottom = max(0, int(y-360)), min(image.shape[0], int(y+190))
    if left >= right or top >= bottom:
        return None, None
    diff = np.uint8(delta[top:bottom, left:right] >= 12)
    count, components, stats, _ = cv2.connectedComponentsWithStats(diff)
    keep = np.zeros(count, np.uint8)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 12
    mask = keep[components]
    nonzero = cv2.findNonZero(mask)
    if nonzero is None or cv2.countNonZero(mask) < 48:
        return None, None
    ox, oy, w, h = cv2.boundingRect(nonzero)
    return [left+ox, top+oy, w, h], mask[oy:oy+h, ox:ox+w]


def phase_labels():
    source = ROOT / "third_party/PvZ-Portable-0.3.0/src/ConstEnums.h"
    region = source.read_text(encoding="utf8").split("enum ZombiePhase :", 1)[1].split("};", 1)[0]
    return [name.lower() for name in re.findall(r"^\s*PHASE_([A-Z_0-9]+)", region, re.M)]


def install_board(env, seed, layout):
    env.reset(seed)
    env.choose_cards(DECK)
    if layout == "eight":
        preset = configured_preset("classic-eight")
    else:
        plants = [(16, 2, 3, 0), (16, 3, 4, 0), (3, 0, 4, 0), (3, 1, 5, 0),
                  (3, 4, 4, 0), (30, 5, 4, 0), (36, 1, 6, 0)]
        if layout == "empty":
            plants = [(1, 5, 0, 0)]
        preset = (5000, len(plants), 0, *(v for item in plants for v in item), 0)
    return env._call("v8_preset " + " ".join(map(str, preset)))


def spawn(env, classes, rng, group):
    env._call("v17_clear")
    env.advance(1)
    common = rng.randrange(420, 670)
    ground = [0, 1, 4, 5]
    water = [2, 3]
    rng.shuffle(ground)
    rng.shuffle(water)
    for index, class_id in enumerate(classes):
        entry = CLASSES[class_id]
        choices = water if entry.lane == "water" else ground
        row = choices[index % len(choices)] if group % 4 != 3 else choices[0]
        x = rng.randrange(260, 800) if group % 4 != 3 else common + rng.randrange(-12, 80)
        env._call(f"v17_spawn {int(entry.kind)} {row} {x}")


def annotate(env, image, response, phase_names, labels, frame_id, image_name, counter):
    board = response["board"]
    for actor in board["zombie_details"]:
        phase = phase_names[actor["phase"]] if 0 <= actor["phase"] < len(phase_names) else None
        category = visible_class(actor)
        if category is None or not actor["has_head"] or actor.get("dying"):
            continue
        suppressed, _ = render(env, hidden=actor["id"])
        box, mask = optical_mask(image, suppressed, actor)
        visible = box is not None
        label = dict(frame_id=frame_id, image=image_name, track_id=actor["id"],
                     native_type=actor["type"], class_id=category, phase=phase, bbox=box,
                     visible=visible, visible_pixels=int(mask.sum()) if visible else 0,
                     row=actor["row"]+1, x=actor["x"], y=actor["y"],
                     in_pool=actor["in_pool"], helm=actor["helm"], shield=actor["shield"],
                     has_object=actor["has_object"], frozen=actor["frozen_ticks"] > 0,
                     chilled=actor["chilled_ticks"] > 0, altitude=actor["altitude"],
                     eating=actor.get("eating"), target_col=actor["target_col"],
                     hp=actor.get("hp"), max_hp=actor.get("max_hp"),
                     mask_bits=b64encode(np.packbits(mask)).decode("ascii") if visible else None,
                     tick=response["battle_tick"])
        labels.write(json.dumps(label, ensure_ascii=False) + "\n")
        counter[CLASSES[category].slug if visible else "fully_hidden"] += 1


def run(output, seed, groups, samples, layout, make_video, focus=(), reset_every=None, step_ticks=None):
    output.mkdir(exist_ok=False, parents=True)
    images = output / "images"
    images.mkdir()
    rng = random.Random(seed)
    phase_names = phase_labels()
    count = Counter()
    cache = ROOT / "build/v8-compiled-aee7e39d34392841.zip"
    started = perf_counter()
    frame_id = 0
    with PortableEnv(EXE, steam_resources(DEFAULT_CONFIG), scenario="pool_endless",
                     render="hidden-draw", preset=True, first_aid=True, diagnostic_events="full",
                     compiled_cache=cache) as env, (output / "labels.jsonl").open("x", encoding="utf8") as labels, (
                     output / "frames.jsonl").open("x", encoding="utf8") as frames, av.open(
                     str(output / "recording.mp4") if make_video else "NUL", "w", format="mp4") as container:
        writer = container.add_stream("libx264", rate=20)
        writer.width, writer.height, writer.pix_fmt = 800, 600, "yuv420p"
        writer.options = {"preset": "veryfast", "crf": "18"}
        install_board(env, seed, layout)
        shots = list(range(len(CLASSES)))
        for group in range(groups):
            if group % 6 == 0:
                rng.shuffle(shots)
            offset = group % 6 * 5
            ids = (shots+shots)[offset:offset+5]
            if focus:
                prioritized = focus[group % len(focus)]
                if prioritized not in ids:
                    ids[0] = prioritized
            if (group and reset_every and group % reset_every == 0) or env.observe()["phase"] != "battle":
                install_board(env, seed+1_000_000+group, layout)
            spawn(env, ids, rng, group)
            for sample in range(samples):
                step = 15
                if sample:
                    step = rng.randint(*step_ticks) if step_ticks else rng.choice((20, 30, 45, 65, 95))
                env.advance(step)
                image, response = render(env)
                path = f"images/{frame_id:06d}.jpg"
                if not cv2.imwrite(str(output / path), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                    raise OSError("Frame write failed")
                frames.write(json.dumps(dict(frame_id=frame_id, image=path, group=group,
                    video_time_us=frame_id * 50_000 if make_video else None,
                    stage=response["board"]["stage"], tick=response["battle_tick"])) + "\n")
                annotate(env, image, response, phase_names, labels, frame_id, path, count)
                if make_video:
                    video = av.VideoFrame.from_ndarray(image, format="bgr24")
                    video.pts, video.time_base = frame_id, Fraction(1, 20)
                    for packet in writer.encode(video):
                        container.mux(packet)
                frame_id += 1
            print(f"group {group+1}/{groups}, frames={frame_id}, labels={sum(count.values())}", flush=True)
        if make_video:
            for packet in writer.encode():
                container.mux(packet)
        atomic_json(output / "native-events.json", env.events)
        atomic_json(output / "manifest.json", dict(seed=seed, layout=layout, setup="scripted_mixed_spawn",
            frames=frame_id, counts=dict(count), focus=[CLASSES[i].slug for i in focus], reset_every=reset_every,
            step_ticks=step_ticks,
            sha256=digest(EXE), labels_sha256=digest(output/"labels.jsonl"),
            session=str(env.directory), seconds=perf_counter()-started, event_drops=env.event_drops))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--groups", type=int, default=24)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--layout", choices=("empty", "eight", "defense"), default="defense")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--reset-every", type=int)
    parser.add_argument("--step-ticks", type=int, nargs=2, metavar=("MIN", "MAX"))
    parser.add_argument("--focus", choices=tuple(CLASS_ID), nargs="*", default=[])
    a = parser.parse_args()
    if min(a.groups, a.samples, a.reset_every if a.reset_every is not None else 1) < 1:
        parser.error("Capture groups, samples and reset period must be positive")
    if a.step_ticks and not 1 <= a.step_ticks[0] <= a.step_ticks[1]:
        parser.error("Capture step requires a positive ordered native tick range")
    run(a.output, a.seed, a.groups, a.samples, a.layout, a.video,
        [CLASS_ID[name] for name in a.focus], a.reset_every, a.step_ticks)


if __name__ == "__main__":
    main()
