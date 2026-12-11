"""Collect a supplemental teacher pool without rewriting the V4 shards."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

from .env import DEFAULT_CONFIG, DEFAULT_EXE, PortableEnv, steam_resources
from .experiment_storage import experiment, sha256
from .mechanism_data import prepare
from .pool import Seed as S
from .ppo_model import cpu_threads, load_model
from .storage import ROOT, atomic_json, settings
from .v3_env import ACTIONS, ACTION_ID, Action, PoolV3, action_mask, encode
from .v4_collect import LEGACY, play
from .v4_policy import FORMATIONS
from .v4_replay import ReplayWriter
from .v5_policy import Teacher


V4 = Path("checkpoints/offline-v4-20261128-pool/replay")
V4_Q = Path("checkpoints/offline-v4-20261128-ab/mechanism-init/best.pt")
WORK = "offline-v5-20261128"
TEACHER_PROBE = Path(f"checkpoints/{WORK}-teacher-probe/games.jsonl")
SUPPLEMENT_SEED = 43100000
SPECIAL_SEED = 44000000
ONLINE_SEED = 45000000
VALIDATION_SEED = 72000000
TEST_SEED = 82000000


def record(stream, value):
    print(json.dumps(value), file=stream, flush=True)


def archive(root):
    destination = ROOT / "results" / root.name
    destination.mkdir(exist_ok=True)
    for artifact in (*root.glob("*.json"), *root.glob("*.jsonl"), *root.glob("*.png")):
        (destination / artifact.name).write_bytes(artifact.read_bytes())
    return destination


def play_teacher(name, seed, exe, legacy, seconds=240):
    teacher = Teacher(name, seed, legacy=legacy, profile="legacy" if "ppo" in name else name)
    return play(name, seed, exe=exe, behavior=teacher, keep=True, seconds=seconds)


def retry_teacher(name, seed, exe, legacy, seconds=240):
    try:
        return play_teacher(name, seed, exe, legacy, seconds)
    except (TimeoutError, BrokenPipeError) as error:
        print(f"Retrying hidden game seed={seed} after {error}", flush=True)
        return play_teacher(name, seed, exe, legacy, seconds)


def special_setup(seed):
    style = seed % 5
    land = (0, 1, 4, 5)
    r = land[(seed // 5) % 4]
    c = (seed // 20) % 4 + 2
    plant, setup, action = (
        (S.COBCANNON, [(S.KERNELPULT, r, c), (S.KERNELPULT, r, c + 1), (S.COBCANNON, r, c)],
         Action("aim_cob", row=r, col=c)),
        (S.GLOOMSHROOM, [(S.FUMESHROOM, r, c)], Action("plant", slot=0, row=r, col=c)),
        (S.INSTANT_COFFEE, [(S.FUMESHROOM, r, c)], Action("plant", slot=0, row=r, col=c)),
        (S.WINTERMELON, [(S.MELONPULT, r, c)], Action("plant", slot=0, row=r, col=c)),
        (S.REPEATER, [(S.SUNFLOWER, r, c)], Action("shovel", row=r, col=c)),
    )[style]
    deck = tuple(dict.fromkeys((plant, S.SUNFLOWER, S.LILYPAD, S.CATTAIL, S.KERNELPULT, S.SQUASH,
                                S.PUMPKINSHELL, S.INSTANT_COFFEE, S.REPEATER, S.CHERRYBOMB, S.TALLNUT,
                                S.MELONPULT, S.CABBAGEPULT)))[:10]
    donors = [lane for lane in land if lane != r]
    setup.extend((S.SUNFLOWER, lane, col) for lane in land for col in (0, 1))
    setup.extend((S.KERNELPULT, lane, 3) for lane in donors)
    setup.extend(((S.LILYPAD, 2, 2), (S.CATTAIL, 2, 2), (S.LILYPAD, 3, 2), (S.CATTAIL, 3, 2)))
    enemies = [(2 + (seed + lane) % 2, lane, (650 if style == 0 and lane == r else 465)
                + ((seed + 3 * lane) % 12) * 16, 68 + (seed % 9) * 4, 0)
               for lane in land]
    return style, action, dict(seed=seed, terrain=2, sun=650 + seed % 19 * 25, mowers=1, auto_sun=True,
                               imitates=-1, deck=list(map(int, deck)), grave=None,
                               setup=[(int(p), row, col) for p, row, col in setup], enemies=enemies,
                               warmup=0)


def special_episode(env, seed):
    style, first, config = special_setup(seed)
    env.state = prepare(env.engine, config)
    if style == 0:
        for _ in range(45):
            if action_mask(env.state)[ACTION_ID[first]]:
                break
            if env.state["terminated"]:
                break
            env.state = env.engine.advance(100)
        if not action_mask(env.state)[ACTION_ID[first]]:
            raise RuntimeError("Prepared cob was never ready")
    env.observation, env.mask, env.done = encode(env.state), action_mask(env.state), False
    config["initial_battle_tick"] = env.state["battle_tick"]
    teacher = Teacher("cattail", seed, profile="cattail")
    path, plants, actions, sources = [], Counter(), Counter(), Counter()
    for step in range(25 + seed % 15):
        if step == 0:
            index, source = ACTION_ID[first], "special-demo"
        elif style == 0 and step == 1:
            rows = sorted(env.state["board"]["zombie_details"], key=lambda z: z["x"])
            options = [ACTION_ID[Action("fire_cob", row=z["row"], col=max(0, min(8, int((z["x"] - 20) / 80))))]
                       for z in rows]
            index = next((i for i in options if env.mask[i]), 0)
            source = "special-demo" if index else "special-context"
        elif style in (1, 4) and step == 1:
            follow = Action("plant", slot=0, row=first.row, col=first.col) if style == 4 else Action(
                "plant", slot=config["deck"].index(S.INSTANT_COFFEE), row=first.row, col=first.col)
            index = ACTION_ID[follow] if env.mask[ACTION_ID[follow]] else 0
            source = "special-demo" if index else "special-context"
        else:
            index, _ = teacher.choose(env.state, env.observation, env.mask)
            source = "special-context"
        action = ACTIONS[index]
        actions[action.kind] += 1
        sources[source] += 1
        if action.kind == "plant":
            plants[str(int(env.observation["card_codes"][action.slot, 0]))] += 1
        path.append(env.step(index, policy_source=source, truncate=step == 24 + seed % 15))
        if env.done:
            break
    row = dict(seed=seed, behavior=f"special-{style}", scenario="special", initial=config,
               flags=env.state["board"]["flags"], outcome="lost" if path[-1].terminated else "scenario_limit",
               choices=[], decisions=len(path), sources=dict(sources), actions=dict(actions), plants=dict(plants))
    return path, row


def specials(root, exe, episodes, workers, guard):
    writer = ReplayWriter(root / "special", 30000, settings()["v5_replay_mib"] << 20, 4096)
    def run(lane):
        env = PoolV3(exe=exe)
        env.engine = PortableEnv(exe, steam_resources(DEFAULT_CONFIG), managed=True, mechanism=True)
        env.engine.reset(SPECIAL_SEED + lane)
        try:
            records = []
            for i in range(lane, episodes, workers):
                if guard.paused:
                    break
                seed = SPECIAL_SEED + i
                try:
                    records.append(special_episode(env, seed))
                except (RuntimeError, ValueError, TimeoutError) as error:
                    records.append((None, dict(seed=seed, scenario="special", error=str(error))))
            return records
        finally:
            env.close()
    games = []
    with ThreadPoolExecutor(workers) as pool, (root / "special.jsonl").open("x", encoding="utf-8") as stream:
        for cohort in pool.map(run, range(workers)):
            for path, row in cohort:
                record(stream, row)
                if path is None:
                    continue
                writer.add(path, row)
                games.append(row)
            if guard.check():
                raise OSError("Free space fell below the limit while collecting special experience")
    writer.flush()
    return games


def allocation(probe):
    results = defaultdict(list)
    for row in probe:
        results[row["behavior"]].append(row["flags"])
    means = {key: fmean(values) for key, values in results.items()}
    counts = {p: (3 if means[p] >= 2.5 else 2 if means[p] >= 1.5 else 1) for p in FORMATIONS}
    counts.update(ppo=10, **{"ppo-explore": 3, "deep-ppo": 6})
    schedule = [name for level in range(max(counts.values())) for name in counts if counts[name] > level]
    return schedule, means


def summarize(games):
    actions, plants, phases, sources = Counter(), Counter(), Counter(), Counter()
    by = defaultdict(list)
    for row in games:
        actions.update(row["actions"])
        plants.update(row["plants"])
        phases.update(row.get("flag_steps", {}))
        sources.update(row["sources"])
        by[row["behavior"]].append(row)
    return dict(games=len(games), rows=sum(g["decisions"] for g in games), actions=dict(actions), plants=dict(plants),
                flag_steps=dict(phases), sources=dict(sources),
                deck_sets=len({tuple(sorted(map(tuple, choice["deck"]))) for g in games for choice in g["choices"]}),
                by_behavior={key: dict(games=len(rows), mean_flags=fmean(r["flags"] for r in rows),
                                       outcomes=dict(Counter(r["outcome"] for r in rows)))
                             for key, rows in by.items()})


def collect(args, guard):
    start = perf_counter()
    probe = [json.loads(line) for line in args.probe.read_text(encoding="utf-8").splitlines()]
    schedule, means = allocation(probe)
    config = dict(engine_sha256=sha256(args.exe), legacy_sha256=sha256(LEGACY), probe_sha256=sha256(args.probe),
                  teacher_probe=means, schedule=schedule, steps=args.steps, workers=args.workers,
                  special_episodes=args.special, seed=args.seed, special_seed=SPECIAL_SEED,
                  prior_replay=args.prior_replay.as_posix() if args.prior_replay else None,
                  seconds=args.seconds, decision_frames=50, auto_sun=True)
    atomic_json(args.output / "config.json", config)
    (args.output / "teacher-probe.jsonl").write_bytes(args.probe.read_bytes())
    writer = ReplayWriter(args.output / "replay", settings()["v5_replay_rows"], settings()["v5_replay_mib"] << 20)
    games, pending = [], {}
    submitted = steps = 0
    legacy = load_model(LEGACY)
    with ThreadPoolExecutor(args.workers) as pool, (args.output / "games.jsonl").open("x", encoding="utf-8") as log:
        while True:
            while len(pending) < args.workers and steps < args.steps and perf_counter() - start < args.seconds and not guard.check():
                remaining = min(240, max(1, args.seconds - (perf_counter() - start)))
                name = schedule[submitted % len(schedule)]
                seed = args.seed + submitted
                future = pool.submit(retry_teacher, name, seed, args.exe, legacy, remaining)
                pending[future] = seed
                submitted += 1
            if not pending:
                break
            done, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
            for future in done:
                seed = pending.pop(future)
                try:
                    path, row = future.result()
                except (TimeoutError, BrokenPipeError) as error:
                    record(log, dict(seed=seed, error=str(error)))
                    print(f"Excluded incomplete engine trajectory seed={seed} {error}", flush=True)
                    continue
                writer.add(path, row)
                steps += row["decisions"]
                games.append(row)
                record(log, row)
                print(f"{row['behavior']} seed={row['seed']} flags={row['flags']} steps={steps}", flush=True)
    writer.flush()
    special = specials(args.output, args.exe, args.special, min(args.workers, 4), guard)
    result = dict(normal=summarize(games), special=summarize(special), seconds=perf_counter() - start)
    atomic_json(args.output / "summary.json", result)
    archive(args.output)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe", type=Path, default=TEACHER_PROBE)
    parser.add_argument("--steps", type=int, default=205000)
    parser.add_argument("--seconds", type=int, default=1800)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SUPPLEMENT_SEED)
    parser.add_argument("--prior-replay", type=Path, help="Previously published shards reused without recapture")
    parser.add_argument("--special-only", action="store_true")
    parser.add_argument("--special", type=int, default=360)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--scratch", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.seconds, args.workers, args.special) < 1:
        parser.error("positive collection limits are required")
    args.key_step = []
    cpu_threads()
    with experiment(args, "offline-v5-supplement") as guard:
        if args.special_only:
            started = perf_counter()
            cases = specials(args.output, args.exe, args.special, min(4, args.workers), guard)
            atomic_json(args.output / "summary.json", dict(special=summarize(cases), seconds=perf_counter() - started,
                        requested=args.special, engine_sha256=sha256(args.exe), seed=SPECIAL_SEED))
            archive(args.output)
        else:
            collect(args, guard)


if __name__ == "__main__":
    main()
