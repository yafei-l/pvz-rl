"""Hidden continuous V16.1 validation clips with chronological native labels."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import av
from portable.env import DEFAULT_CONFIG, PortableEnv, steam_resources
from portable.pool import Seed

from .capture import EXE, ROOT, UPGRADE
from .live_fixture import capture
from ..sources import atomic_json, digest, read_json

DECK = [4, 10, 35, 2, 20, 14, 15, 16, 30, 1]


def configured_preset(mode):
    rows = read_json(ROOT/"configs/v11-lineups.json")["lineups"][mode]["cells"]
    plants, ladders = [], []
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            if cell["base"]:
                plants.append((Seed[cell["base"]], r, c, 0))
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            if cell["plant"]:
                kind = Seed[cell["plant"]]
                if kind in UPGRADE:
                    plants.append((UPGRADE[kind], r, c, 0))
                if kind == 47:
                    plants.append((34, r, c+1, 0))
                plants.append((kind, r, c, int(cell["asleep"] is False)))
            if cell["pumpkin"]:
                plants.append((30, r, c, 0))
            if cell["ladder"]:
                ladders.append((r, c))
    return 5000, len(plants), 0, *(v for plant in plants for v in plant), len(ladders), *(v for cell in ladders for v in cell)


def record(output, mode, seed, frames, pressure=False):
    output.mkdir(parents=True, exist_ok=False)
    cache = ROOT/"build/v8-compiled-aee7e39d34392841.zip"
    media = output/"recording.mp4"
    events = []
    with PortableEnv(EXE, steam_resources(DEFAULT_CONFIG), render="hidden-draw", scenario="pool_endless",
                     first_aid=True, preset=True, compiled_cache=cache if cache.is_file() else None) as env:
        env.reset(seed)
        state = env.choose_cards(DECK)
        if mode != "animation":
            values = configured_preset(mode)
        else:
            plants = [(4, 0, 1, 0), (10, 0, 2, 0), (14, 1, 2, 0), (15, 5, 2, 0),
                      (23, 0, 3, 0), (39, 1, 3, 0), (44, 1, 3, 0),
                      (16, 2, 2, 0), (10, 2, 2, 0), (42, 2, 2, 0), (30, 2, 2, 0),
                      (16, 3, 2, 0), (10, 3, 2, 1), (30, 3, 2, 0)]
            plants.extend([(2, 4, 6, 0), (20, 4, 7, 0)])
            shift = seed % 3 if seed != 16140002 else 0
            plants = [(seed_type, r, (c+shift)%9, awake) for seed_type,r,c,awake in plants]
            col = (2+shift)%9
            values = (5000, len(plants), 0, *(v for plant in plants for v in plant), 2, 2, col, 3, col)
        if pressure:
            values = (*values[:2], 1, *values[3:])
        state = env._call("v8_preset " + " ".join(map(str, values)))
        commands = {5: ["plant 3 4 6"], 32: ["plant 4 1 7"]} if mode != "animation" else {
            3: ["plant 9 0 6"], 8: [f"plant 2 0 {col}"],
            60: [f"plant 2 1 {col}"], 110: [f"plant 2 5 {col}"],
            177: ["shovel 0 6"],
        }
        if mode != "animation":
            for index, fire_at in enumerate((56, 86)):
                cannons = [p for p in state["board"]["plant_details"] if p["type"] == 47]
                if len(cannons) > index:
                    commands[fire_at] = [f"aim_cob {cannons[index]['id']}", "fire_cob 3 7"]
        with av.open(str(media), "w") as container, (output/"truth.jsonl").open("x", encoding="utf8") as truth:
            stream = container.add_stream("libx264", rate=10)
            stream.width, stream.height = 800, 600
            stream.pix_fmt = "yuv420p"
            stream.options = {"preset": "veryfast", "crf": "18"}
            for i in range(frames):
                for command in commands.get(i, ()):
                    try:
                        env._call(command)
                        events.append(dict(frame=i, command=command, executed=True))
                    except ValueError as exc:
                        events.append(dict(frame=i, command=command, executed=False, error=str(exc)))
                state = env.advance(10)
                picture = av.VideoFrame.from_ndarray(capture(env), format="rgb24")
                picture.pts, picture.time_base = i, Fraction(1, 10)
                for packet in stream.encode(picture):
                    container.mux(packet)
                truth.write(json.dumps(dict(frame_id=i, video_time_us=i*100_000, battle_tick=state["battle_tick"],
                    episode=0, seed=seed, board=state["board"]))+"\n")
            for packet in stream.encode():
                container.mux(packet)
    atomic_json(output/"manifest.json", dict(seed=seed, exe_sha256=digest(EXE), input_kind="engine",
                setup="preset", scenario=mode, pressure=pressure, fps=10, frames=frames, events=events, media_sha256=digest(media),
                truth_sha256=digest(output/"truth.jsonl")))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("classic-eight", "classic-twelve", "animation"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--frames", type=int, default=100)
    p.add_argument("--pressure", action="store_true")
    a = p.parse_args()
    record(a.output, a.mode, a.seed, a.frames, a.pressure)


if __name__ == "__main__":
    main()
