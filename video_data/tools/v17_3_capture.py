"""Bounded native pilot sharing RGB, detector labels, and board/input truth."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import pyarrow as pa
import pyarrow.parquet as pq

from portable.env import DEFAULT_CONFIG, PortableEnv, steam_resources
from ..sources import atomic_json, digest
from ..zombies.registry import CLASSES, CLASS_ID
from .truth import board_truth, visible_special
from .v17_1_capture import ENGINE, capture, phase_labels
from .v17_1_formal_data import CACHE
from .zombie_render import DECK


def labels_for_board(board):
    plants = {(p["row"]+1, p["col"]+1): p for p in board["plant_details"]
              if p["grounded"] and p["type"] not in (16, 30, 33, 35)}
    attachments = {(p["row"]+1, p["col"]+1) for p in board["plant_details"] if p["type"] == 35}
    pumpkins = {(p["row"]+1, p["col"]+1): p for p in board["plant_details"] if p["type"] == 30 and p["grounded"]}

    def damage(plant):
        health = plant["hp"] / plant["max_hp"]
        return "heavy" if health < 1/3 else "light" if health < 2/3 else "intact"

    cells = []
    for (r, c), layer in board_truth(board).items():
        plant = plants.get((r, c-(layer["cob_side"] == "right")))
        layer["occlusion"] = None  # Native occupancy doesn't establish visual visibility.
        layer["special"] = visible_special(plant) if plant else None
        layer["damage"] = damage(plant) if plant and plant["type"] in (3, 23) else None
        protection = pumpkins.get((r, c))
        layer["protection_damage"] = damage(protection) if protection else None
        layer["cob_entity_id"] = str(plant["id"]) if plant and plant["type"] == 47 else None
        if plant and plant["type"] == 47:
            layer["cob_ready"] = plant["state"] == 37
        layer["transient_objects"] = ["coffee_bean"] if (r, c) in attachments else []
        cells.append(dict(row=r, col=c, **layer))
    cards = [dict(slot=c["slot"]+1, plant=c["type"], imitater_target=c["imitates"],
                  cost=c["cost"], cooling=c["cooldown"] > 0,
                  affordable=board["sun"] >= c["cost"], available=c["available"],
                  cooldown_seconds=None, cooldown_ratio=None, selected=None)
             for c in board["cards"]]
    return dict(cells=cells, cards=cards, sun=board["sun"])


def record_shard(directory, engine, split, case, seed, resume=False):
    plan = dict(kind="sequence", split=split, case=case, seed=seed)
    engine_hash, source_hash = digest(engine), digest(Path(__file__))
    if directory.exists() and resume:
        previous = json.loads((directory/"manifest.json").read_text(encoding="utf8"))
        pinned = (previous["plan"], previous["engine_sha256"], previous.get("capture_sha256"), previous["labels_sha256"])
        if pinned == (plan, engine_hash, source_hash, digest(directory/"labels.jsonl")):
            return
        raise ValueError(f"Recorded shard differs from the current generator: {directory}")
    if directory.exists():
        raise FileExistsError(directory)
    pending = directory.with_name(directory.name+".pending")
    (pending/"images").mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    rows, inputs = [], []
    phases = phase_labels()
    arm = [(34, 0, 1, 0), (34, 0, 2, 0), (47, 0, 1, 0)]
    if case == "actions":
        plants = arm+[(14, 1, 2, 0), (16, 2, 3, 0), (3, 2, 3, 0), (30, 2, 3, 0)]
        sun = 2000
    elif case == "threats":
        plants = [(3, 0, 0, 0), (30, 0, 0, 0), (3, 5, 1, 0), (3, 4, 5, 0),
                  (3, 1, 3, 0), (16, 2, 4, 0), (23, 2, 4, 0), (30, 2, 4, 0), (14, 1, 2, 0)]
        sun = 2000
    elif case == "negative":
        plants = [(3, 0, 5, 0), (14, 1, 1, 0), (15, 1, 2, 0), (26, 5, 1, 0),
                  (3, 4, 4, 0), (30, 4, 4, 0)]
        sun = 2000
    else:
        plants = [(3, 0, 4, 0), (30, 0, 4, 0), (3, 1, 4, 0), (30, 1, 4, 0),
                  (31, 5, 3, 1), (3, 5, 1, 0), (3, 4, 6, 0), (15, 4, 3, 0)]
        sun = 2000
    with PortableEnv(engine, steam_resources(DEFAULT_CONFIG), scenario="pool_endless",
                     render="hidden-draw", preset=True, studio=True, diagnostic_events="full",
                     compiled_cache=CACHE) as env, (pending/"labels.jsonl").open("x", encoding="utf8") as labels:
        env.reset(seed)
        env.choose_cards(DECK)

        def take():
            frame = len(rows)
            rgb, annotation = capture(env, phases, verify=frame == 0, include_board=True)
            board = annotation.pop("board")
            image = f"images/{frame:04d}.png"
            if not cv2.imwrite(str(pending/image), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise OSError(image)
            tick = annotation["tick"]
            row = dict(frame_id=frame, scene_id=f"{seed}:{case}", split=split, seed=seed,
                       image=image, tick=tick, pts_us=tick*10_000, sha256=digest(pending/image),
                       rgb_sha256=hashlib.sha256(rgb).hexdigest())
            rows.append(row)
            labels.write(json.dumps(dict(**row, **{k:v for k,v in annotation.items() if k != "tick"},
                                         native_truth=labels_for_board(board), board=board),
                                    ensure_ascii=False, separators=(",", ":"))+"\n")
            return board

        def command(text, kind="setup", expect=True):
            tick = env.observe()["battle_tick"]
            try:
                response = env._call(text)
            except ValueError as exc:
                if expect:
                    raise
                inputs.append(dict(tick=tick, command=text, kind=kind, accepted=False, error=str(exc)))
            else:
                if not expect:
                    raise RuntimeError(f"Expected rejection: {text}")
                inputs.append(dict(tick=response["battle_tick"], command=text, kind=kind, accepted=True))
                return response["board"]

        def spawn(slug, row, x):
            return command(f"v17_spawn {int(CLASSES[CLASS_ID[slug]].kind)} {row} {x}")

        def sample(n, step):
            for _ in range(n):
                env.advance(step)
                take()

        def clicks(kind, x, y):
            command(f"click {x} {y}", kind)

        def move(x, y):
            command(f"studio_pointer move {x} {y} 0", "pointer_move")

        if case == "negative":
            take()
            command("plant 7 0 3", "insufficient_sun", expect=False)
        env._call("v8_preset "+" ".join(map(str, (sun, len(plants), 0, *(v for p in plants for v in p), 0))))
        if case == "actions":
            env.advance(3600)
            take()
            clicks("select_card", 113, 32)
            move(400, 130)
            sample(2, 5)
            clicks("plant", 400, 130)
            sample(3, 5)
            command("plant 2 2 5", "illegal_plant", expect=False)
            clicks("aim", 169, 129)
            move(580, 471)
            sample(2, 5)
            command("cancel_cursor", "cancel")
            sample(2, 5)
            clicks("aim", 169, 129)
            move(580, 471)
            sample(2, 5)
            clicks("fire_cob", 580, 471)
            sample(20, 15)
            clicks("select_shovel", 635, 31)
            move(320, 300)
            sample(2, 5)
            clicks("shovel", 320, 300)
            sample(3, 5)
            command("plant 5 1 2", "coffee")
            sample(22, 10)
            command("plant 7 5 6", "cherry")
            sample(10, 10)
            command("plant 6 4 3", "pumpkin")
            sample(3, 10)
            board = env.observe()["board"]
            if board["sun_pickups"]:
                command(f'collect_sun {board["sun_pickups"][0]["id"]}', "collect_sun")
                sample(6, 10)
        elif case == "threats":
            spawn("digger", 0, 65)
            spawn("digger", 5, 106)
            spawn("gargantuar", 1, 479)
            spawn("redeye", 4, 523)
            zamboni = spawn("zamboni", 4, 538)
            spawn("catapult", 5, 675)
            board = take()
            ice_car = next(e["id"] for e in zamboni["zombie_details"] if e["type"] == 12)
            command(f"v17_damage {ice_car} 390")
            for actor in board["zombie_details"]:
                if actor["type"] in (int(CLASSES[CLASS_ID["gargantuar"]].kind),
                                     int(CLASSES[CLASS_ID["redeye"]].kind)):
                    amount = max(0, int(actor["hp"]*.51))
                    while amount:
                        hit = min(amount, 1900)
                        command(f'v17_damage {actor["id"]} {hit}')
                        amount -= hit
            sample(40, 15)
            ice = next((p for p in env.observe()["board"]["plant_details"] if p["type"] == 14), None)
            if ice:
                command(f'v17_special {ice["id"]}')
            sample(16, 30)
        elif case == "negative":
            groups = [
                [("cone", 0, 521), ("bucket", 1, 520), ("football", 4, 550), ("screen", 5, 580)],
                [("pole", 0, 536), ("ladder", 4, 438), ("balloon", 5, 484), ("pogo", 1, 507)],
                [("dancer", 1, 544), ("jack", 0, 622), ("bungee", 4, 620), ("newspaper", 5, 522)],
            ]
            for i, actors in enumerate(groups):
                command("v17_clear")
                env.advance(1)
                for slug, r, x in actors:
                    spawn(slug, r, x)
                board = take()
                amounts = {2:430, 4:1300, 6:1200, 7:1430} if i == 0 else {16:20} if i == 1 else {5:280}
                for e in board["zombie_details"]:
                    if e["type"] in amounts and not e["dying"]:
                        command(f'v17_damage {e["id"]} {amounts[e["type"]]}')
                sample(16, 42)
        else:
            spawn("zamboni", 0, 330)
            spawn("digger", 5, 183)
            spawn("jack", 4, 510)
            spawn("bucket", 1, 379)
            board = take()
            for actor in board["zombie_details"]:
                if actor["type"] == 4 and actor["helmet_hp"]:
                    command(f'v17_damage {actor["id"]} {actor["helmet_hp"]}')
            sample(24, 25)
            doom = next((p for p in env.observe()["board"]["plant_details"] if p["type"] == 15), None)
            if doom:
                command(f'v17_special {doom["id"]}')
            sample(11, 10)
        session = str(env.directory)
        atomic_json(pending/"events.json", dict(inputs=inputs, native_events=env.events,
                                                event_drops=env.event_drops, input_path="widget_and_engine_commands",
                                                pointer_supervision="requires_visual_review"))
    pq.write_table(pa.Table.from_pylist(rows), pending/"index.parquet", compression="zstd")
    atomic_json(pending/"manifest.json", dict(plan=plan, capture_sha256=source_hash,
                engine_sha256=engine_hash, labels_sha256=digest(pending/"labels.jsonl"),
                label_version="17.3", label_status="pilot_unreviewed", frames=len(rows), session=session,
                seconds=perf_counter()-started))
    pending.rename(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine", type=Path, default=ENGINE)
    parser.add_argument("--seed", type=int, default=173001)
    parser.add_argument("--case", choices=("actions", "threats", "negative", "gear"), action="append")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    for i, (split, case) in enumerate((("train", "actions"), ("validation", "threats"), ("test", "negative"),
                                      ("train", "gear"))):
        if args.case and case not in args.case:
            continue
        parent = args.output/split
        parent.mkdir(parents=True, exist_ok=True)
        record_shard(parent/case, args.engine, split, case, args.seed+i, args.resume)


if __name__ == "__main__":
    main()
