"""Record an isolated, naturally updated Portable Pool segment with engine truth."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image
from portable.env import DEFAULT_CONFIG, PortableEnv, steam_resources
from portable.pool import Seed as S

from .capture import EXE, ROOT, snapshot
from ..sources import atomic_json, digest


def capture(env):
    reply = env._call("v9_capture")
    if not reply["window_hidden"]:
        raise RuntimeError("Expected hidden renderer")
    path = env.directory / "profile/v9-frame.ppm"
    try:
        with Image.open(path) as image:
            return np.array(image.convert("RGB"))
    finally:
        path.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frames", type=int, default=240)
    p.add_argument("--seed", type=int, default=16300001)
    p.add_argument("--build", action="store_true", help="Capture legal early construction from 50 sun")
    p.add_argument("--fps", type=int, choices=(5,10,20,25), default=25)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    cache = ROOT / "build/v8-compiled-aee7e39d34392841.zip"
    deck = [S.SUNFLOWER,S.LILYPAD,S.WALLNUT,S.CHERRYBOMB,S.PUMPKINSHELL,
            S.PEASHOOTER,S.SQUASH,S.DOOMSHROOM,S.INSTANT_COFFEE,S.IMITATER]
    atomic_json(a.output/"manifest.json", dict(seed=a.seed, exe_sha256=digest(EXE),
                input_kind="engine", start="normal_50_sun", simulated_player="scripted_fixture", fps=a.fps, build=a.build))
    with PortableEnv(EXE, steam_resources(DEFAULT_CONFIG), render="hidden-draw", scenario="pool_endless",
        first_aid=True, managed=True, compiled_cache=cache if cache.is_file() else None) as env:
        state = env.reset(a.seed)
        snapshot(env, a.output/"phase-choose_cards.png")
        state = env.choose_cards(deck, imitates=int(S.SUNFLOWER))
        commands = {9: "plant 0 0 2", 25: "shovel 0 2", 80: "collect_sun all", 150: "collect_sun all"}
        with av.open(str(a.output/"recording.mp4"), "w") as stream_file, (
            a.output/"truth.jsonl").open("x", encoding="utf-8") as truth:
            stream = stream_file.add_stream("libx264", rate=a.fps)
            stream.width, stream.height = 800,600
            stream.pix_fmt = "yuv420p"
            stream.options = {"preset":"veryfast","crf":"19"}
            base = Fraction(1,100)
            stream.codec_context.time_base = base
            stream.time_base = base
            for i in range(a.frames):
                if a.build and i % a.fps == 0:
                    state = env._call("collect_sun all")
                    priorities = ((0,0,1),(0,5,1),(0,1,1),(5,0,3),(5,4,3),(5,1,3),
                                  (0,4,1),(5,5,3),(0,0,2),(2,1,6),(2,4,6))
                    for slot, row, col in priorities:
                        card = state["board"]["cards"][slot]
                        if card["available"] and card["plant_rows"][row] & (1 << col):
                            try:
                                state = env._call(f"plant {slot} {row} {col}")
                            except ValueError:
                                continue
                            break
                elif not a.build and i in commands:
                    env._call(commands[i])
                step = 100//a.fps
                state = env.advance(step)
                picture = av.VideoFrame.from_ndarray(capture(env), format="rgb24")
                picture.pts, picture.time_base = i*step, base
                for packet in stream.encode(picture):
                    stream_file.mux(packet)
                truth.write(json.dumps(dict(frame_id=i,video_time_us=i*step*10_000,
                    battle_tick=state["battle_tick"],phase=state["phase"],board=state["board"]))+"\n")
            for packet in stream.encode():
                stream_file.mux(packet)


if __name__ == "__main__":
    main()
