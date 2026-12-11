"""Run the Pool Endless workbench, or inspect and replay a saved session."""

import argparse
import importlib
import json
from pathlib import Path

from .env import DEFAULT_CONFIG, DEFAULT_EXE, DEFAULT_RUNTIME, PortableEnv, steam_resources
from .studio_session import Session, Simulation, read_trace, test_policy


def load_policy(spec):
    if spec is None:
        return test_policy
    module, separator, name = spec.partition(":")
    if not separator or not module or not name:
        raise ValueError("策略入口应写成 module:function")
    callback = getattr(importlib.import_module(module), name)
    if not callable(callback):
        raise ValueError("策略入口必须可调用")
    return callback


def run_hidden(game, ticks, batch):
    try:
        initial = game.reset()
        if not initial["window_hidden"]:
            raise RuntimeError("Expected a hidden engine window")
        game.run(True)
        for _ in range(ticks):
            if not game.running:
                break
            game.pulse(batch)
        state = game.state
        result = {
            "phase": state["phase"], "stage": state["board"]["stage"], "flags": state["board"]["flags"],
            "battle_tick": state["battle_tick"], "rendered": state["rendered"] - initial["rendered"],
            "window_hidden": state["window_hidden"], "end_reason": state["end_reason"],
        }
        if isinstance(game, Simulation):
            result.update(checkpoints=game.checkpoints, first_difference=game.first_difference,
                          error=game.error, commands=game.index, complete=game.index == len(game.records) and not game.error)
        if getattr(game, "v6_reward", False):
            from .v6_reward import Reward, potential
            parts = potential(state)
            result.update(v6_potential=parts, phi=Reward().value(parts))
        expert = getattr(game, "v6_expert", None)
        if expert:
            result.update(v6_plan_status=expert.plan.status, v6_plan_events=expert.plan.events,
                          v6_completed_plans=expert.plans)
        expert = getattr(game, "v7_expert", None)
        if expert:
            result.update(v7=expert.dashboard, v7_goals=expert.goal_details(state), v7_deck=expert.deck_reason)
        expert = getattr(game, "v9_expert", None)
        if expert:
            result.update(v9=expert.dashboard, v9_deck=expert.deck_reason)
        if getattr(game, "preset", None):
            result["specialty"] = game.preset
        if getattr(game, "v11_expert", None):
            result["v11"] = game.v11_expert.status(state)
        if getattr(game,"v12_expert",None):
            result["v12"] = game.v12_expert.status(state)
        if getattr(game,"v13_expert",None):
            result["v13"] = game.v13_expert.status(state)
        if getattr(game, "v14_expert", None):
            result["v14"] = game.v14_expert.status(state)
        if getattr(game, "entry", None):
            result["strategy"] = game.entry.id
    finally:
        game.close()
    if isinstance(game, Session):
        result["recording"] = str(game.last_record_path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--runtime", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--render", choices=("hidden", "hidden-draw", "visible"), default="hidden")
    parser.add_argument("--mode", choices=("manual", "policy"), default="manual")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ladder-target",nargs=2,type=int,metavar=("ROW","COL"),
                        help="Choose a source-layout ladder target (one-based)")
    policies = parser.add_mutually_exclusive_group()
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--list-strategies", action="store_true")
    policies.add_argument("--strategy", help="Strategy ID from the workbench catalog")
    policies.add_argument("--model", help="Registered model ID, recommended, or rule")
    policies.add_argument("--policy", metavar="MODULE:FUNCTION", help="Load a trusted local policy in policy mode")
    policies.add_argument("--v6-expert", choices=("winter", "gloom", "cob", "mixed"))
    policies.add_argument("--v7-expert", choices=("expert4", "expert8"))
    policies.add_argument("--v8-expert", choices=("winter-plus", "winter-to-four"))
    policies.add_argument("--v8-preset", choices=("expert4", "expert8"))
    policies.add_argument("--v9-expert", choices=("v9-cattail", "v9-gloom"))
    parser.add_argument("--v8-freeze", type=Path, help="Use the selected V8 configuration from a frozen run")
    parser.add_argument("--preset-sun", type=int, choices=(2000, 5000), default=2000)
    parser.add_argument("--preset-pressure", choices=("normal", "mixed"), default="mixed")
    parser.add_argument("--v7-config", choices=("base", "A", "B", "C", "D", "E"), default="base")
    parser.add_argument("--v6-params", type=Path, help="Best parameter JSON from a V6 expert benchmark")
    parser.add_argument("--v6-assist", choices=("hard", "soft", "off"), default="off",
                        help="Tactical assistance for a V6 checkpoint")
    parser.add_argument("--v6-reward", action="store_true", help="Display V6 observable potential components")
    policies.add_argument("--ppo-checkpoint", "--checkpoint", type=Path,
                          help="Load Pool Endless BC, PPO, V4 Q or V5 actor weights in policy mode")
    decisions = parser.add_mutually_exclusive_group()
    decisions.add_argument("--ppo-sample", action="store_true", help="Sample legal actions from the checkpoint policy")
    decisions.add_argument("--ppo-greedy", action="store_true", help="Choose the highest probability legal action")
    parser.add_argument("--decision-frames", type=int, default=50)
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--record", type=Path, help="Write the first game's record to a new file")
    files.add_argument("--trace", type=Path, help="Inspect observed snapshots without an engine process")
    files.add_argument("--replay", type=Path, help="Simulate the recorded command sequence")
    parser.add_argument("--ticks", type=int, help="Number of driver pulses for a hidden run")
    parser.add_argument("--batch", type=int, default=50, help="Logic updates per pulse in a hidden run")
    parser.add_argument("--check-panel", action="store_true", help="Run one hidden visual panel check")
    args = parser.parse_args()
    if args.list_strategies:
        from dataclasses import asdict
        from .studio_registry import catalog
        print(json.dumps([asdict(row) for row in catalog().values()], ensure_ascii=True, default=str))
        return
    if args.list_models:
        from .model_registry import load_registry
        data = load_registry()
        print(json.dumps(data, ensure_ascii=True, indent=2))
        return
    if args.render == "visible" and args.ticks is not None:
        parser.error("--ticks is only for hidden runs")
    if not 1 <= args.batch <= 20000 or not 1 <= args.decision_frames <= 20000:
        parser.error("Frame counts must be in 1..20000")
    if not 0 <= args.seed <= 0xFFFFFFFF:
        parser.error("--seed must be an unsigned 32-bit integer")
    if args.trace:
        header, records = read_trace(args.trace)
        if args.render == "visible":
            from .studio_panel import launch_trace
            launch_trace(header, records)
        else:
            snapshots = [record["state"] for record in records if "state" in record]
            print(json.dumps({"seed": header["seed"], "snapshots": len(snapshots),
                              "last_state": snapshots[-1]}, ensure_ascii=True))
        return
    if args.check_panel and (args.render == "visible" or not args.strategy):
        parser.error("--check-panel requires a registered strategy and a hidden engine")
    if args.render != "visible" and not args.check_panel and (args.ticks is None or args.ticks < 1):
        parser.error("A hidden run requires --ticks N. Choose --render visible to open the workbench.")
    if args.record:
        from .storage import ROOT
        managed = [ROOT / "logs/studio" / name for name in ("pending", "rolling")]
        if args.record.exists() or any(args.record.resolve().is_relative_to(path) for path in managed):
            parser.error("--record must point to a new file outside the auto-managed replay directories")
    old_entry = any((args.policy, args.ppo_checkpoint, args.model, args.v6_expert, args.v7_expert,
                     args.v8_expert, args.v8_preset, args.v9_expert, args.replay))
    if args.strategy or not old_entry and args.mode == "manual":
        from .studio_registry import catalog, create_session
        if args.replay or args.decision_frames != 50:
            parser.error("Catalog strategies use 50 frames and live sessions")
        try:
            entry = catalog()[args.strategy or "manual"]
            target = None
            if args.ladder_target:
                if entry.entry!="v15":
                    parser.error("--ladder-target requires a V15 ladder strategy")
                from ladder_rl.task import Layout
                target = tuple(i-1 for i in args.ladder_target)
                Layout("classic-eight").goal(target)
            game = create_session(entry, args.seed, args.render, args.config, args.runtime, args.record,
                                  args.exe if args.exe != DEFAULT_EXE else None,target)
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            parser.error(str(exc))
        if args.render == "visible":
            from .studio_panel import launch_live
            launch_live(game)
        elif args.check_panel:
            from .studio_panel import check_panel
            check_panel(game)
        else:
            print(json.dumps(run_hidden(game, args.ticks, args.batch), ensure_ascii=True))
        return
    if (args.policy or args.ppo_checkpoint or args.model or args.v6_expert or args.v7_expert
            or args.v8_expert or args.v8_preset or args.v9_expert) and (
            args.mode != "policy" or args.replay):
        parser.error("--policy and --ppo-checkpoint require --mode policy for a live session")
    if args.v6_params and not args.v6_expert:
        parser.error("--v6-params requires --v6-expert")
    if args.v6_assist != "off" and not (args.model or args.ppo_checkpoint):
        parser.error("--v6-assist requires a V6 model")
    if (args.ppo_sample or args.ppo_greedy) and not (args.ppo_checkpoint or args.model not in (None, "rule")):
        parser.error("PPO decision overrides require a model checkpoint")
    if args.ppo_checkpoint and args.decision_frames != 50:
        parser.error("Pool Endless checkpoints use 50 decision frames")
    if args.v7_expert:
        from .v7_expert import EXPERT_EXE
        if args.decision_frames != 50:
            parser.error("V7-Expert uses 50 decision frames")
        if args.exe == DEFAULT_EXE:
            args.exe = EXPERT_EXE
    is_v8 = bool(args.v8_expert or args.v8_preset)
    diagnostics = bool(is_v8 or args.v9_expert)
    if diagnostics:
        from .v8_verify import EXE
        if args.decision_frames != 50:
            parser.error("V8 and V9 use 50 decision frames")
        if args.exe == DEFAULT_EXE:
            args.exe = EXE.with_name("pvz-portable-v8-eval.exe") if args.v9_expert else EXE
    if args.replay:
        header, records = read_trace(args.replay)
        if header.get("observation_only"):
            parser.error("Use --trace to inspect this prepared scenario")
    else:
        header = {}
    env = PortableEnv(args.exe, steam_resources(args.config), args.runtime, render=args.render,
                      scenario="pool_endless", studio=True, first_aid=True if diagnostics else header.get("first_aid"),
                      diagnostic_events=diagnostics or header.get("first_aid"),
                      preset=bool(args.v8_preset or header.get("specialty")))
    if args.replay:
        game = Simulation(env, header, records)
    else:
        try:
            auto_sun, reset_strategy, expert, v7, v9, preset = False, None, None, None, None, None
            if args.v6_expert:
                from .v6_expert import Expert, Params
                values = json.loads(args.v6_params.read_text(encoding="utf-8")) if args.v6_params else {}
                params = Params(**values[args.v6_expert]) if args.v6_params else Params()
                expert = Expert(args.v6_expert, params)
                callback, policy_name, auto_sun, reset_strategy = (
                    expert.studio, f"V6 expert {args.v6_expert}", True, expert.reset)
            elif args.v7_expert:
                from .v7_expert import Expert, parameters
                v7 = Expert(args.v7_expert, parameters()[args.v7_config])
                callback, policy_name, auto_sun, reset_strategy = (
                    v7.studio, f"V7-Expert {args.v7_expert}/{args.v7_config}", True, v7.reset)
            elif is_v8:
                from .v8_experiment import Job, make_expert
                if args.v8_preset:
                    v7 = make_expert(Job(args.seed, args.v8_preset, 10))
                    preset = dict(profile=args.v8_preset, initial_sun=args.preset_sun, pressure=args.preset_pressure)
                    policy_name = f"预置专项 {args.v8_preset} / {args.preset_sun} 阳光 / {args.preset_pressure}"
                else:
                    freeze = json.loads(args.v8_freeze.read_text(encoding="utf-8")) if args.v8_freeze else {}
                    if freeze:
                        from .experiment_storage import sha256
                        if sha256(args.exe) != freeze["engine_sha256"]:
                            raise ValueError("Frozen V8 configuration requires its matching engine build")
                    v7 = make_expert(Job(args.seed, args.v8_expert, 40, economy=freeze.get("economy", "E"),
                                         mode=freeze.get("mode", "rolling-protection")))
                    policy_name = f"V8 {args.v8_expert}"
                callback, auto_sun, reset_strategy = v7.studio, True, v7.reset
            elif args.v9_expert:
                from .v9_expert import Expert
                v9 = Expert(args.v9_expert)
                callback, policy_name, auto_sun, reset_strategy = v9.studio, args.v9_expert, True, v9.reset
            elif args.model == "rule":
                if args.v6_assist != "off":
                    raise ValueError("V6 assistance requires a V6 model")
                from .studio_models import rule_policy
                callback, policy_name, auto_sun, reset_strategy = rule_policy()
            elif args.ppo_checkpoint or args.model:
                from .studio_models import model_policy
                greedy = args.ppo_greedy if args.ppo_sample or args.ppo_greedy else None
                callback, policy_name, auto_sun, reset_strategy = model_policy(
                    args.seed, args.exe, name=args.model, path=args.ppo_checkpoint, greedy=greedy,
                    frames=args.decision_frames, v6_assist=args.v6_assist)
            else:
                callback = load_policy(args.policy)
                policy_name = args.policy or "test_policy"
        except (ImportError, AttributeError, KeyError, OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        game = Session(env, args.seed, mode=args.mode, strategy=callback,
                       policy_name=policy_name, decision_frames=args.decision_frames, record=args.record,
                       auto_sun=auto_sun, reset_strategy=reset_strategy, preset=preset,
                       event_callback=getattr(v9 or v7, "observe_events", None))
        game.v6_expert = expert
        game.v7_expert = v7
        game.v9_expert = v9
        from .studio_registry import create_session
        game.registry_factory = lambda entry, seed: create_session(entry, seed, args.render, args.config, args.runtime)
    game.v6_reward = args.v6_reward
    if args.render == "visible":
        from .studio_panel import launch_live
        launch_live(game)
    else:
        print(json.dumps(run_hidden(game, args.ticks, args.batch), ensure_ascii=True))


if __name__ == "__main__":
    main()
