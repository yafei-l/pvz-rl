"""Capture disjoint hidden Portable render sets with native truth.

Run with the existing simulator Python. All outputs are local.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

from PIL import Image
from portable.env import DEFAULT_CONFIG, PortableEnv, steam_resources
from portable.pool import Seed as S

ROOT = Path(__file__).resolve().parents[2]
UPGRADE = {40: 7, 41: 1, 42: 10, 43: 16, 44: 39, 45: 31, 46: 21, 47: 34}
WATER_ONLY = {16, 19, 24, 43}
EXE = ROOT / "build/portable-native/pvz-portable-v14-r1.exe"


def snapshot(env, path):
    reply = env._call("v9_capture")
    if not reply["window_hidden"]:
        raise RuntimeError("Expected hidden renderer")
    capture = env.directory / "profile/v9-frame.ppm"
    try:
        with Image.open(capture) as image:
            image.load()
            image.save(path)
    finally:
        capture.unlink(missing_ok=True)


def reset(env, seed, sun, deck, imitates):
    return env._call(" ".join(map(str, ("lab_reset", seed, 2, sun, 1, 0, imitates, *deck))))


def populate(env, rng, cells, palette, layered):
    for (row, col), kind in zip(cells, palette):
        if kind in {11, 35, 48} or (kind == 47 and col == 8):
            continue
        water = row in (2, 3)
        if not water and kind in WATER_ONLY:
            continue
        plants = []
        if water and kind not in WATER_ONLY:
            plants.append((16, row, col))
            if kind == 47:
                plants.append((16, row, col + 1))
        if kind in UPGRADE:
            plants.append((UPGRADE[kind], row, col))
            if kind == 47:
                plants.append((34, row, col + 1))
        plants.append((kind, row, col))
        if layered and kind not in {19, 35, 47} and rng.random() < .55 and kind != 30:
            if kind == 16 or not water or kind not in WATER_ONLY:
                plants.append((30, row, col))
        for plant, r, c in plants:
            try:
                env._call(f"lab_plant {plant} {r} {c}")
            except ValueError as exc:
                if str(exc) != "Illegal lab setup plant":
                    raise
                print(f"Engine rejected fixture plant {plant} at {r},{c}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--boards", type=int, default=150)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--holdout", action="store_true")
    p.add_argument("--exe", type=Path, default=EXE)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(a.seed)
    cache = ROOT / "build/v8-compiled-aee7e39d34392841.zip"
    exe_hash = hashlib.file_digest(a.exe.open("rb"), "sha256").hexdigest()
    (a.output / "manifest.json").write_text(json.dumps(dict(seed=a.seed, executable=str(a.exe),
        exe_sha256=exe_hash, intended_boards=a.boards, split="holdout" if a.holdout else "train")), encoding="utf-8")
    with (a.output / "truth.jsonl").open("x", encoding="utf-8") as out, PortableEnv(
        a.exe, steam_resources(DEFAULT_CONFIG), render="hidden-draw", mechanism=True,
        first_aid=True, managed=True, compiled_cache=cache if cache.is_file() else None,
    ) as env:
        env.reset(a.seed)
        for i in range(a.boards):
            seed = a.seed + i
            deck = rng.sample(range(49), 10)
            imitates = rng.randrange(40)
            sun = 50 if i == 0 else rng.randrange(400) * 25
            state = reset(env, seed, sun, deck, imitates)
            layered = i % 3 == 0 and i != 0
            occluded = i % 7 == 0 and i != 0
            if i:
                cells = [(r, c) for r in range(6) for c in range(i % 2, 8, 2)]
                rng.shuffle(cells)
                palette = [rng.choice(sorted(WATER_ONLY) if r in (2, 3) and rng.random() < .45
                    else list(set(range(48)) - WATER_ONLY - {11, 30, 33, 35})) for r, _ in cells]
                if layered and i % 2 == 0:
                    palette[0] = 30 if cells[0][0] not in (2, 3) else 16
                populate(env, rng, cells, palette, layered)
                if occluded:
                    for row in (0, 1, 4, 5):
                        env._call(f"lab_zombie 23 {row} {rng.randrange(200,720)} 100 0")
                state = env.advance(rng.randrange(3, 46))
            filename = f"{i:05}.jpg"
            snapshot(env, a.output / filename)
            out.write(json.dumps(dict(image=filename, seed=seed, layered=layered, occluded=occluded,
                                      board=state["board"])) + "\n")
            out.flush()
            if i % 20 == 0:
                print(f"{i + 1}/{a.boards}", flush=True)


if __name__ == "__main__":
    main()
