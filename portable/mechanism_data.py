"""Generate and inspect independently seeded engine mechanism experiments."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from .env import DEFAULT_CONFIG, DEFAULT_EXE, PortableEnv, steam_resources
from .experiment_storage import RunStorage, provenance, sha256, tree_size
from .plants_v3 import CATALOG
from .storage import ROOT, atomic_json, file_lock, safe_path, settings
from .v3_env import ACTION_ID, KINDS, N_ACTIONS, Action, action_mask, encode, execute


FORMAT = 3
HORIZONS = (100, 500, 2000, 6000)
TARGETS = ("sun_produced", "sun_collected", "sun_spent", "effective_damage", "eliminated",
           "converted", "chilled_zombie_seconds", "frozen_zombie_seconds", "buttered_zombie_seconds",
           "eating_zombie_seconds", "plant_bite_damage", "absent_plants", "mowers_lost",
           "leftmost_0", "leftmost_1", "leftmost_2", "leftmost_3", "leftmost_4", "leftmost_5",
           "breach", "failed", "primary_present", "grave_removed", "asleep_plants", "pressured_hp", "fog_offset")
BINARY = ("breach", "failed", "primary_present", "grave_removed")
SPLITS = ("train", "validation", "test", "generalization")
COMBOS = ((7, 22), (0, 22), (5, 10), (36, 10), (42, 30), (8, 35), (16, 7), (34, 47),
          (1, 23), (44, 5), (1, 30), (39, 23), (47, 14), (23, 0), (21, 46))
HOLDOUT = ((6, 23), (5, 39), (29, 36), (18, 30))
LAND_ZOMBIES = (0, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 17, 18, 19, 20, 21, 22, 23, 32)
WATER_ZOMBIES = (10, 11, 14, 16)
PREREQUISITES = {40: 7, 41: 1, 42: 10, 43: 16, 44: 39, 45: 31, 46: 21, 47: 34}
SAFE_COMBINATION = (0, 1, 3, 5, 6, 7, 8, 10, 13, 18, 21, 22, 23, 26, 28, 29,
                    31, 32, 34, 36, 37, 38, 39)


def config_for(experiment, base_seed):
    seed = (base_seed + experiment * 2654435761) & 0xffffffff
    rng = np.random.default_rng(seed)
    pick = lambda values: int(rng.choice(values))
    primary = experiment % 49
    round_ = experiment // 49
    group = "single"
    combo = ()
    if round_ % 10 == 8:
        group = "heldout_pair"
        combo = HOLDOUT[primary % len(HOLDOUT)]
    elif round_ % 10 == 9:
        group = "heldout_position"
    elif round_ % 5 == 2:
        group = "curated"
        combo = COMBOS[primary % len(COMBOS)]
    elif round_ % 5 in (3, 4):
        group = "random"
        combo = (pick(SAFE_COMBINATION), primary)
        if any(set(pair) <= set(combo) for pair in HOLDOUT) or combo[0] == combo[1]:
            group, combo = "single", ()
    if combo:
        primary = combo[-1]
    if combo == (47, 14):
        primary = 47
    terrain = pick([0, 1, 2, 3, 4])
    target = -1
    if primary == 48:
        target = pick([0, 1, 5, 7, 8, 9, 10, 13, 17, 18, 22, 23, 26, 28, 29, 32, 34, 36, 38, 39])
    effective = target if target >= 0 else primary
    if effective in (11, 42, 45) or combo == (36, 10):
        terrain = 1
    if effective == 25:
        terrain = 3
    if effective == 33:
        terrain = 4
    if effective == 35:
        terrain = pick([0, 2, 4])
    if effective in (16, 19, 24, 43) or combo == (16, 7):
        terrain = 3 if effective == 24 else pick([2, 3])
    if effective in (21, 46):
        terrain = pick([0, 1, 2, 3])
    water = effective in (16, 19, 24, 43) or combo == (16, 7)
    row = pick([2, 3] if water else [0, 1, 4, 5] if terrain in (2, 3) else range(5))
    col = 7 if group == "heldout_position" else pick([0, 1, 2, 3, 4, 5, 6])
    if combo in ((7, 22), (0, 22)):
        col = max(1, col)
    other_col = col + 1 if col < 7 else col - 1
    other_row = (row + 1) % (6 if terrain in (2, 3) else 5)
    if not water and terrain in (2, 3) and other_row in (2, 3):
        other_row = 0

    setup = []
    def plant(seed_type, r, c):
        if terrain == 4 and seed_type != 33 and (33, r, c) not in setup:
            setup.append((33, r, c))
        if terrain in (2, 3) and r in (2, 3) and seed_type not in (16, 19, 24, 43) and (16, r, c) not in setup:
            setup.append((16, r, c))
        setup.append((seed_type, r, c))

    if terrain == 4 and effective != 33:
        setup.append((33, row, col))
    if water and effective not in (16, 19, 24):
        setup.append((16, row, col))
    if effective == 35:
        plant(8 if combo == (8, 35) else pick([8, 10, 14, 31]), row, col)
    elif effective in PREREQUISITES and effective != 43:
        prerequisite = PREREQUISITES[effective]
        plant(prerequisite, row, col)
        if effective == 47:
            plant(prerequisite, row, col + 1)
    if combo:
        partner = combo[1] if combo == (47, 14) else combo[0]
        if partner == 42 and effective == 30:
            plant(10, row, col)
            plant(42, row, col)
        elif combo in ((8, 35), (16, 7), (34, 47), (21, 46)):
            pass
        elif combo == (47, 14):
            plant(14, other_row, col)
        elif partner != effective or primary == 48:
            partner_row = row
            partner_col = other_col
            if combo in ((7, 22), (0, 22)):
                partner_col = col - 1
            if effective == 47:
                partner_row = other_row
            if partner == 21 and (terrain == 4 or water):
                combo = ()
                group = "single"
            elif partner == 44:
                plant(39, partner_row, partner_col)
                plant(44, partner_row, partner_col)
            else:
                plant(partner, partner_row, partner_col)

    warmup = 0
    continuation = None
    if effective == 47 and round_ % 3 != 0 and col <= 5:
        plant(47, row, col)
        warmup = 900
        action = Action("aim_cob", row=row, col=col)
        continuation = (30, row, pick([6, 7, 8]))
    elif not combo and group == "single" and round_ > 0 and round_ % 11 == 1 and effective not in (11, 19, 35, 47):
        action = Action("wait")
    elif not combo and group == "single" and round_ > 0 and round_ % 11 == 6 and setup and effective != 47:
        _, r, c = setup[-1]
        action = Action("shovel", row=r, col=c)
    else:
        action = Action("plant", slot=0, row=row, col=col)
    if round_ % 14 == 12 and warmup == 0 and effective not in (11, 16, 19, 24, 33, 35, 43, 47):
        warmup = pick([60, 110, 175])

    zombie_count = pick([1, 1, 2, 2, 3, 4, 5])
    if effective in (1, 9, 38, 41) and rng.random() < .75:
        zombie_count = 0
    if warmup >= 500:
        zombie_count = min(zombie_count, 4)
    enemies = []
    for i in range(zombie_count):
        lane = row if i == 0 or rng.random() < .65 else other_row
        aquatic = terrain in (2, 3) and lane in (2, 3)
        zombie = pick(WATER_ZOMBIES if aquatic else LAND_ZOMBIES)
        if warmup >= 500:
            zombie = 10 if aquatic else pick([0, 2, 4, 6, 7])
        if effective in (26, 27) and i == 0:
            zombie = 16
        if effective == 31 and i == 0:
            zombie = 6
        if effective == 37 and i == 0:
            zombie = pick([20, 22])
        x = min(925, max(50, col * 80 + pick([90, 120, 165, 230, 320, 480]) + 8 * i))
        if warmup >= 500:
            x = max(765, x)
        if effective == 19 and i == 0:
            zombie = pick([10, 11, 14])
        hp = pick([40, 65, 85, 100, 100, 100])
        chilled = int(rng.random() < .12)
        enemies.append((zombie, lane, x, hp, chilled))

    alternatives = [i for i in range(48) if i != primary]
    deck = [primary, *map(int, rng.choice(alternatives, size=9, replace=False))]
    split = (3 if group.startswith("heldout") else
             1 if seed % 10 == 0 else 2 if seed % 10 == 1 else 0)
    return dict(experiment=experiment, seed=seed, primary=primary, effective=effective, group=group,
                combo=combo, split=split, terrain=terrain, row=row, col=col, setup=setup, enemies=enemies,
                grave=(row, col) if effective == 11 else None, warmup=warmup,
                sun=pick([550, 600, 750, 1000, 2500]), mowers=int(rng.random() < .48),
                auto_sun=True, deck=deck, imitates=target, action=action.vector(), continuation=continuation)


def make_action(vector):
    return Action(KINDS[vector[0]], *vector[1:])


def prepare(engine, cfg):
    state = engine._call(" ".join(map(str, ("lab_reset", cfg["seed"], cfg["terrain"], cfg["sun"], cfg["mowers"],
                                          int(cfg["auto_sun"]), cfg["imitates"], *cfg["deck"]))))
    if cfg["grave"]:
        r, c = cfg["grave"]
        if not any(item == [r, c, 1] for item in state["board"]["obstacles"]):
            state = engine._call(f"lab_grave {r} {c}")
    for kind, row, col in cfg["setup"]:
        state = engine._call(f"lab_plant {kind} {row} {col}")
    for kind, row, x, hp, chilly in cfg["enemies"]:
        state = engine._call(f"lab_zombie {kind} {row} {x} {hp} {chilly}")
    if cfg["warmup"]:
        state = engine.advance(cfg["warmup"])
    return state


def labels(before, post, end, cfg, horizon):
    delta = {name: end["measurement"][name] - value for name, value in before["measurement"].items()
             if name != "leftmost"}
    before_plants = {p["id"] for p in post["board"]["plant_details"]}
    after_plants = {p["id"] for p in end["board"]["plant_details"]}
    hostile = [z for z in end["board"]["zombie_details"] if not z["dying"] and not z["hypnotized"]]
    front = [min((z["x"] for z in hostile if z["row"] == r), default=1000) for r in range(6)]
    elapsed = end["battle_tick"] - before["battle_tick"]
    failed = end["terminated"]
    remaining_mowers = lambda s: sum(m["present"] and m["state"] in (0, 1) for m in s["board"]["mowers"])
    primary = any(p["type"] in {cfg["primary"], cfg["effective"]} and [p["row"], p["col"]] == [cfg["row"], cfg["col"]]
                  for p in end["board"]["plant_details"])
    grave_removed = cfg["grave"] is not None and [*cfg["grave"], 1] not in end["board"]["obstacles"]
    quantities = [delta[k] for k in ("produced", "income", "spent", "damage", "eliminated", "converted")]
    controls = [delta[k] / 100 for k in ("chilled", "frozen", "buttered", "eating")]
    values = [*quantities, *controls, delta["bite_damage"], len(before_plants - after_plants),
              max(0, remaining_mowers(before) - remaining_mowers(end)), *front,
              failed or remaining_mowers(end) < remaining_mowers(before) or min(front) < 65, failed,
              primary, grave_removed, sum(p["asleep"] for p in end["board"]["plant_details"]),
              sum(max(0, z["hp"]) + max(0, z["helmet_hp"]) + max(0, z["shield_hp"]) + max(0, z["flying_hp"])
                  for z in hostile), end["measurement"]["fog_offset"]]
    valid = np.full(len(TARGETS), elapsed >= horizon, dtype=bool)
    if failed:
        valid[[TARGETS.index("failed"), TARGETS.index("breach")]] = True
    valid[TARGETS.index("grave_removed")] &= cfg["grave"] is not None
    valid[TARGETS.index("fog_offset")] &= cfg["terrain"] == 3
    for lane in range(6):
        valid[TARGETS.index("leftmost_0") + lane] &= end["board"]["terrain"][lane] != "inactive"
    return np.asarray(values, np.float32), valid, elapsed


def experiment_sample(engine, cfg, *, snapshots=False):
    before = prepare(engine, cfg)
    mask = action_mask(before, cfg["auto_sun"])
    action = make_action(cfg["action"])
    index = ACTION_ID[action]
    if not mask[index]:
        raise ValueError(f"Requested action {action} is illegal")
    post = execute(engine, before, action)
    state = post
    continuation = cfg["continuation"]
    executed = False
    if continuation:
        delay, row, col = continuation
        state = engine.advance(delay)
        followup = Action("fire_cob", row=row, col=col)
        if not state["terminated"]:
            if not action_mask(state)[ACTION_ID[followup]]:
                raise ValueError("Recorded Cob Cannon follow-up is not legal")
            state = execute(engine, state, followup)
            executed = True
    y, valid, frames, evidence = [], [], [], []
    for horizon in HORIZONS:
        remaining = before["battle_tick"] + horizon - state["battle_tick"]
        if remaining > 0 and not state["terminated"]:
            state = engine.advance(remaining)
        outcome, available, elapsed = labels(before, post, state, cfg, horizon)
        y.append(outcome)
        valid.append(available)
        frames.append(elapsed)
        if snapshots:
            evidence.append({"horizon": horizon, "frames": elapsed,
                             "measurement": state["measurement"], "board": state["board"],
                             "targets": {k: float(v) if ok else None for k, v, ok in zip(TARGETS, outcome, available)}})
    data = encode(before, auto_sun=cfg["auto_sun"])
    for key, value in data.items():
        if value.dtype == np.float32:
            data[key] = value.astype(np.float16)
        elif value.dtype == np.int32:
            data[key] = value.astype(np.int16)
    data.update(action=np.int16(index), action_vector=np.asarray(cfg["action"], np.int16),
                action_mask=np.packbits(mask, bitorder="little"), y=np.stack(y),
                valid=np.packbits(np.stack(valid), axis=1, bitorder="little"),
                frames=np.asarray(frames, dtype=np.uint16),
                following=np.asarray(continuation or (0, -1, -1), np.int16), following_executed=np.uint8(executed),
                split=np.uint8(cfg["split"]), primary=np.uint8(cfg["primary"]),
                seed=np.uint32(cfg["seed"]), experiment=np.uint32(cfg["experiment"]))
    return data, {"initial_board": before["board"], "horizons": evidence} if snapshots else None


def collect(output, *, count, seed, workers, batch_size, deadline, exe, config, guard):
    started = time.monotonic()
    folder = output / "dataset"
    folder.mkdir()
    resources = steam_resources(config)
    manifest = dict(version=FORMAT, engine_sha256=sha256(exe), plant_catalog_sha256=sha256(CATALOG),
                    horizons=HORIZONS, targets=TARGETS, binary=BINARY, splits=SPLITS, n_actions=N_ACTIONS,
                    shards=[], independent_experiments=0, prediction_samples=0)
    coverage = {key: Counter() for key in ("primary", "effective", "zombies", "group", "terrain", "combo", "split",
                                             "actions", "failures", "valid_by_horizon")}

    def work(engine, indices):
        successful, errors = [], []
        for i in indices:
            if time.monotonic() >= deadline:
                break
            cfg = config_for(i, seed)
            try:
                arr, _ = experiment_sample(engine, cfg)
            except ValueError as exc:
                errors.append({"experiment": i, "error": str(exc), "config": cfg})
                continue
            except (RuntimeError, TimeoutError) as exc:
                errors.append({"experiment": i, "error": str(exc), "config": cfg, "engine_failure": True})
                if sum(error.get("engine_failure", False) for error in errors) >= 3:
                    return successful, errors
                engine.close(graceful=False)
                engine.reset()
                continue
            successful.append((arr, cfg))
        return successful, errors

    def save(examples, index):
        arrays, metadata = zip(*examples)
        path = folder / f"shard-{index:04}.npz"
        details = path.with_suffix(".jsonl")
        packed = {key: np.stack([rec[key] for rec in arrays]) for key in arrays[0]}
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f, **packed)
        path.with_suffix(".tmp").replace(path)
        with details.open("x", encoding="utf-8") as f:
            for cfg in metadata:
                print(json.dumps(cfg), file=f)
        for rec, cfg in examples:
            for key in ("primary", "effective", "group", "terrain", "split"):
                coverage[key][str(cfg[key])] += 1
            coverage["zombies"].update(str(z[0]) for z in cfg["enemies"])
            coverage["combo"].update([str(tuple(cfg["combo"]))] if cfg["combo"] else [])
            coverage["actions"][make_action(cfg["action"]).kind] += 1
            coverage["failures"][str(bool(rec["y"][-1, TARGETS.index("failed")]))] += 1
            validity = np.unpackbits(rec["valid"], axis=1, count=len(TARGETS), bitorder="little")
            coverage["valid_by_horizon"].update({str(h): int(row.sum()) for h, row in zip(HORIZONS, validity)})
        manifest["shards"].append(dict(name=path.name, sha256=sha256(path), bytes=path.stat().st_size,
                                       metadata=details.name, metadata_sha256=sha256(details), experiments=len(arrays)))
        manifest["shapes"] = {k: list(v.shape[1:]) for k, v in packed.items()}
        manifest["dtypes"] = {k: str(v.dtype) for k, v in packed.items()}
        manifest["independent_experiments"] += len(arrays)
        manifest["prediction_samples"] += len(arrays) * len(HORIZONS)
        manifest["seconds"] = time.monotonic() - started
        manifest["coverage"] = coverage
        atomic_json(folder / "manifest.json", manifest)
        print(f"Collected {manifest['independent_experiments']} experiments in {manifest['seconds']:.1f}s", flush=True)

    from contextlib import ExitStack
    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        engines = [stack.enter_context(PortableEnv(exe, resources, mechanism=True, managed=True)) for _ in range(workers)]
        list(pool.map(lambda engine: engine.reset(), engines))
        for start in range(0, count, batch_size):
            if time.monotonic() >= deadline or guard.check():
                break
            end = min(start + batch_size, count)
            jobs = [pool.submit(work, engine, range(start + w, end, workers)) for w, engine in enumerate(engines)]
            examples = []
            for job in jobs:
                successful, errors = job.result()
                examples.extend(successful)
                if errors:
                    with (folder / "rejected.jsonl").open("a", encoding="utf-8") as f:
                        for error in errors:
                            print(json.dumps(error), file=f)
            if examples:
                save(sorted(examples, key=lambda x: x[1]["experiment"]), len(manifest["shards"]))
            if any(engine.process is None or engine.process.poll() is not None for engine in engines):
                raise RuntimeError("A mechanism worker exhausted its engine retries; completed shards are preserved")
    return manifest


def inspection(args):
    with PortableEnv(args.exe, steam_resources(args.config), mechanism=True, managed=True) as engine:
        engine.reset()
        cfg = config_for(args.scenario, args.seed)
        archived = None
        if args.dataset:
            manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
            if sha256(args.exe) != manifest["engine_sha256"]:
                raise ValueError("Inspection engine hash differs from the archived build")
            for shard in manifest["shards"]:
                with (args.dataset / shard["metadata"]).open(encoding="utf-8") as stream:
                    match = next(((i, record) for i, line in enumerate(stream)
                                  if (record := json.loads(line))["experiment"] == args.scenario), None)
                if match is not None:
                    i, cfg = match
                    path = args.dataset / shard["name"]
                    if sha256(path) != shard["sha256"]:
                        raise ValueError("Archived shard checksum mismatch")
                    with np.load(path, allow_pickle=False) as stored:
                        target_valid = np.unpackbits(stored["valid"][i], axis=-1, count=len(TARGETS), bitorder="little")
                        archived = [{"horizon": horizon, "frames": int(frames),
                                     "targets": {k: float(value) if use else None
                                                 for k, value, use in zip(TARGETS, values, valid)}}
                                    for horizon, frames, values, valid in zip(HORIZONS, stored["frames"][i],
                                                                              stored["y"][i], target_valid)]
                    break
            else:
                raise ValueError("Scenario is absent from the dataset")
        _, evidence = experiment_sample(engine, cfg, snapshots=True)
        print(json.dumps({"scenario": cfg, "archived_targets": archived, "replay": evidence},
                         ensure_ascii=True, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--scenario", type=int)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()
    if args.scenario is None:
        parser.error("provide --scenario to inspect a mechanism experiment")
    inspection(args)


if __name__ == "__main__":
    main()
