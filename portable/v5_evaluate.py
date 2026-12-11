"""Normal hidden evaluation with the V4 external chooser and new V5 seed bands."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np

from .env import DEFAULT_EXE
from .experiment_storage import experiment, sha256
from .ppo_model import cpu_threads, load_model
from .storage import atomic_json
from .v3_env import ACTIONS, action_mask, battle_command, encode
from .v4_collect import play
from .v4_evaluate import EvaluationBatcher, profile_for, summary
from .v4_model import load_q
from .v4_policy import Behavior, deck
from .v5_collect import LEGACY, TEST_SEED, V4_Q, archive, record
from .v5_model import CandidateActor


class ActorDecision:
    def __init__(self, actor, seed, batched=False, epsilon=0.):
        self.actor, self.seed, self.batched, self.epsilon = actor, seed, batched, epsilon
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed + 4 * 2**32)

    def choose(self, obs, mask):
        legal = np.flatnonzero(mask)
        if not len(legal):
            raise ValueError("An actor decision requires a legal action")
        if len(legal) == 1:
            return int(legal[0])
        if self.epsilon and self.rng.random() < self.epsilon:
            return int(self.rng.choice(legal))
        uniforms = self.rng.random(2)
        if self.batched:
            return self.actor.choose(obs, mask, uniforms)
        return int(self.actor.choose_batch({k: v[None] for k, v in obs.items()},
                                           mask[None], uniforms[None])[0])


class StudioActor(ActorDecision):
    def __call__(self, state):
        profile = profile_for(self.seed)
        if state["phase"] == "choose_cards":
            cards, imitates = deck(state, profile)
            return {"type": "choose_cards", "cards": cards, "imitates": imitates}
        if state["phase"] == "battle":
            return battle_command(state, ACTIONS[self.choose(encode(state), action_mask(state))])
        return None


def evaluate(name, seeds, *, exe, workers, output, model=None, legacy=None, guard=None):
    began = perf_counter()
    actor = isinstance(model, CandidateActor)
    batched = model is not None and workers > 1
    backend = EvaluationBatcher(model, workers) if batched else nullcontext(model)

    def run(seed):
        profile = "legacy" if legacy is not None else profile_for(seed)
        policy = ActorDecision(service, seed, batched=batched) if actor else service
        behavior = Behavior(profile, seed, legacy=legacy, q=policy, profile=profile)
        try:
            row = play(profile, seed, exe=exe, behavior=behavior, forced_wait=1)[1]
        except (TimeoutError, BrokenPipeError) as error:
            print(f"Retrying evaluation seed={seed} after {error}", flush=True)
            policy = ActorDecision(service, seed, batched=batched) if actor else service
            behavior = Behavior(profile, seed, legacy=legacy, q=policy, profile=profile)
            row = play(profile, seed, exe=exe, behavior=behavior, forced_wait=1)[1]
        row["policy"] = name
        return row

    with backend as service, ThreadPoolExecutor(workers) as pool, output.open("x", encoding="utf-8") as stream:
        rows = []
        for row in pool.map(run, seeds):
            record(stream, row)
            rows.append(row)
            if guard and guard.check():
                raise OSError("Evaluation storage limit reached")
    result = summary(rows)
    result["wall_seconds"] = perf_counter() - began
    print(f"{name} games={len(rows)} flags={result['mean_flags']:.3f} "
          f"fire_lanes={result['mean_fire_lanes']:.2f} seconds={result['wall_seconds']:.1f}", flush=True)
    return rows, result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--exe", default=DEFAULT_EXE, type=Path)
    ap.add_argument("--workers", default=8, type=int)
    args = ap.parse_args()
    args.scratch, args.key_step = False, []
    cpu_threads()
    with experiment(args, "offline-v5-holdout-baselines") as guard:
        seeds = list(range(TEST_SEED, TEST_SEED + 50))
        config = dict(engine_sha256=sha256(args.exe), legacy_sha256=sha256(LEGACY), cql_sha256=sha256(V4_Q),
                      test_seeds=seeds, auto_sun=True, decision_frames=50, max_flags=11,
                      selector="v4-dynamic", workers=args.workers)
        atomic_json(args.output / "config.json", config)
        evaluations = {}
        for label, model, legacy in (("dynamic-rule", None, None), ("v4-cql", load_q(V4_Q), None),
                                      ("legacy-ppo", None, load_model(LEGACY))):
            path = args.output / f"test-{label}.jsonl"
            _, result = evaluate(label, seeds, exe=args.exe, workers=args.workers, output=path,
                                 model=model, legacy=legacy, guard=guard)
            evaluations[label] = dict(**result, sha256=sha256(path))
        atomic_json(args.output / "summary.json", dict(**config, evaluations=evaluations))
        archive(args.output)


if __name__ == "__main__":
    main()
