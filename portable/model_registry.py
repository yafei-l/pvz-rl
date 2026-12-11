"""Local model index and like-for-like comparison of evaluation results."""
import hashlib
import json

from .storage import ROOT, atomic_json, atomic_text, file_lock, read_json, safe_path

REGISTRY = ROOT / "models/registry.json"
METRICS = ("mean_flags", "median_flags", "max_flags")


def load_registry():
    return read_json(REGISTRY)


def conditions(engine, environment, deck, actions, seeds, decision, cohort):
    return {"engine_sha256": engine, "environment": environment, "deck": deck, "actions": actions,
            "assistance": {"auto_sun": True, "fixed_deck": True, "legal_action_mask": True},
            "seeds": seeds, "decision": decision, "cohort": cohort, "wall_limit_seconds": 240,
            "scenario": "pool_endless", "observation_version": "pool-endless-v1"}


def metrics(summary, seeds):
    return {**{name: summary.get(name) for name in METRICS}, "games": len(seeds),
            "mean_battle_seconds": summary.get("mean_battle_seconds"),
            "valid": bool(seeds and summary.get("mean_flags") is not None
                          and not any(summary.get("outcomes", {}).get(name, 0)
                                      for name in ("error", "wall_time_limit")))}


def group_key(condition):
    return hashlib.sha256(json.dumps(condition, sort_keys=True).encode()).hexdigest()[:16]


def command(entry):
    return "python -m portable.studio --mode policy --model " + entry["id"] + " --ticks 30"


def render_index(data):
    leaders = set(data.get("leaders", {}).values())
    v5 = [item for item in data["models"] if item["id"] in leaders and item.get("model_version") == 5]
    lines = ["# PVZ-RL 模型索引", "", "机器索引位于 `models/registry.json`。",
             "", f"当前推荐模型为 `{data.get('recommended')}`。", ""]
    for item in v5:
        lines += [f"V5 同条件组 `{group_key(item['conditions'])}` 当前领先模型为 `{item['id']}`。", ""]
    lines += ["| 模型 | 方法 / 架构 | 进度 | 参数量 | 平均旗 | 中位旗 | 最高旗 | 决策 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for item in data["models"]:
        evaluation = item.get("evaluation") or {}
        values = [item["name"], f"{item['method']} / {item['architecture']}", item["progress"],
                  item["parameters"], *(evaluation.get(key) for key in METRICS), item["decision"]]
        lines.append("| " + " | ".join("—" if value is None else str(value) for value in values) + " |")
    for item in data["models"]:
        lines += ["", f"## {item['id']}", "", f"- 权重 `{item['weights']}`",
                  f"- SHA-256 `{item['sha256']}`",
                  f"- 完整续训 `{item['resume']}`" if item.get("resume") else "- 完整续训入口不可用",
                  f"- 实验结果 `{item['results']}`"]
        if item.get("evaluation_file"):
            lines.append(f"- 逐局评估 `{item['evaluation_file']}`")
        if item.get("conditions"):
            setup = item["conditions"]
            seeds = setup["seeds"]
            seed_text = (f"{seeds[0]}–{seeds[-1]}" if seeds and seeds == list(range(seeds[0], seeds[-1] + 1))
                         else ", ".join(map(str, seeds)))
            lines += [f"- 评估环境 `{setup['engine_sha256']}`，{setup['scenario']}，{setup['actions']} 个动作，"
                      f"种子 {seed_text}，{len(seeds)} 局，分组 `{group_key(setup)}`。",
                      "- 卡组、辅助设置和奖励配置见机器索引的 `conditions`。"]
        if item.get("source_note"):
            lines.append(f"- {item['source_note']}")
        lines += ["", "```powershell", command(item)]
        if item.get("resume_command"):
            lines.append(item["resume_command"])
        lines.append("```")
    lines += ["", "PPO 续训从新对局开始。历史检查点保留模型、优化器、步数、learner 和 sampler 的 Torch RNG 与种子流进度。",
              "空间 PPO 依据步数、目标步数与配置重建学习率进度。历史文件的更新计数可从原始指标核对。",
              "分组比较使用相同引擎、卡组、动作与观测约定、辅助设置、评估种子、时限、决策方式及评估阶段。", ""]
    if data.get("mechanism_pretraining"):
        lines += ["## V3 机制预训练", "", "该编码器及预测头用于机制预测和后续策略初始化。正式游戏推荐仍按同条件旗数评估更新。", ""]
    for entry in data.get("mechanism_pretraining", []):
        lines += [f"### {entry['id']}", "",
                  f"- {entry['parameters']:,} 参数，{entry['experiments']:,} 个独立场景，验证最佳更新 {entry['best_step']:,}。",
                  f"- 最佳权重 `{entry['weights']}`，SHA-256 `{entry['sha256']}`。",
                  f"- 最终权重 `{entry['final']}`，SHA-256 `{entry['final_sha256']}`。",
                  f"- 完整续训 `{entry['resume']}`，SHA-256 `{entry['resume_sha256']}`。",
                  f"- 数据 `{entry['dataset']}`，评估 [evaluation.json]({entry['evaluation_file']})。", ""]
    if data.get("groundwork_pretraining"):
        lines += ["## V6 基础操作预训练", "",
                  "按专项实机验证挑选权重。正式无尽推荐沿用已登记的同条件旗数评估。", ""]
    for entry in data.get("groundwork_pretraining", []):
        lines += [f"### {entry['id']}", "",
                  f"- 最佳 epoch {entry['best_epoch']}，{entry['parameters']:,} 参数。",
                  f"- 独立专项完整执行 {entry['test_full']}/{entry['test_cases']}，"
                  f"未见组合 {entry['generalization_full']}/{entry['generalization_cases']}。",
                  f"- 最佳 SHA-256 `{entry['sha256']}`，最终权重 `{entry['final']}`，"
                  f"最后保存的优化器及 RNG 状态 `{entry['resume']}`。",
                  f"- 评估 [summary.json]({entry['evaluation_file']})。", ""]
    return "\n".join(lines)


def write_registry(data):
    leaders = {}
    for entry in data["models"]:
        evaluation = entry.get("evaluation")
        condition = entry.get("conditions")
        if not condition or not evaluation or not evaluation["valid"]:
            continue
        key = group_key(condition)
        score = evaluation["mean_flags"]
        if key not in leaders or score > leaders[key][0]:
            leaders[key] = (score, entry["id"])
    data["leaders"] = {key: value[1] for key, value in leaders.items()}
    if key := data.get("recommended_group"):
        if key in data["leaders"]:
            data["recommended"] = data["leaders"][key]
    atomic_json(REGISTRY, data)
    path = ROOT / "MODEL_INDEX.md"
    generated = render_index(data)
    if path.exists():
        original = path.read_text(encoding="utf-8")
        before, start, rest = original.partition("<!-- registry:begin -->")
        _, end, after = rest.partition("<!-- registry:end -->")
        if start and end:
            generated = generated.replace("# PVZ-RL 模型索引", "## 权重登记明细", 1)
            generated = before + start + "\n" + generated.rstrip() + "\n" + end + after
    atomic_text(path, generated)


def add_run(output, method, model, results, environment, deck, actions, engine, seeds, evaluations):
    import torch
    from .experiment_storage import sha256

    run = read_json(output / "run.json")
    if run["scratch"]:
        return
    prefix = output.relative_to(ROOT).as_posix().removeprefix("checkpoints/").replace("/", "-")
    with file_lock(safe_path(ROOT, REGISTRY.parent / ".registry.lock"), wait=True):
        data = load_registry()
        for label in ("best", "final"):
            weight = output / f"{label}.pt"
            if not weight.is_file():
                continue
            checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
            decision = "greedy" if checkpoint.get("inference_policy", "").endswith("_greedy") else "sample"
            relative = weight.relative_to(ROOT).as_posix()
            resume = relative
            identifier = f"{prefix}-{label}"
            summary = evaluations.get(label)
            module = "portable.ppo_train" if method == "MLP PPO" else "portable.advanced_train"
            continuation = f"checkpoints/{identifier}-continuation"
            if method == "BC":
                resume_command = (f'python -m portable.advanced_bc --resume "{relative}" --output "{continuation}" '
                                  f'--expert "{checkpoint["config"]["expert"]}" --epochs {checkpoint["epoch"] + 1}')
            else:
                resume_command = (f'python -m {module} --resume "{relative}" --output "{continuation}" '
                                  f'--steps {checkpoint["step"] + 100000}')
            entry = {"id": identifier, "name": f"{prefix} {label}", "architecture": type(model).__name__,
                     "model_version": checkpoint["model_version"], "method": method,
                     "progress": checkpoint.get("step", f"{checkpoint.get('epoch')} epochs"),
                     "parameters": sum(p.numel() for p in model.parameters()), "weights": relative,
                     "sha256": sha256(weight), "resume": resume,
                     "resume_command": resume_command,
                     "results": results.relative_to(ROOT).as_posix(), "decision": decision,
                     "evaluation_file": (results / ("metrics.jsonl" if method == "BC" else "validation.jsonl")).relative_to(ROOT).as_posix()
                     if summary else None,
                     "conditions": conditions(engine, environment, deck, actions, seeds, decision, "validation"),
                     "evaluation": metrics(summary, seeds) if summary else None,
                     "git_head": run["git_head"], "source_sha256": run["source_sha256"]}
            if any(m["id"] == identifier and m["weights"] != relative for m in data["models"]):
                raise ValueError(f"Model ID collision: {identifier}")
            data["models"] = [m for m in data["models"] if m["id"] != identifier] + [entry]
        write_registry(data)


def register_holdout(checkpoint, output, name, seeds, engine, environment, summary):
    """Attach a completed holdout and update the appropriate leaderboard."""
    from .experiment_storage import sha256
    from .rl_env import DECK, N_ACTIONS

    digest = sha256(checkpoint)
    relative = safe_path(ROOT, checkpoint).relative_to(ROOT).as_posix()
    evaluation_path = safe_path(ROOT, output).relative_to(ROOT).as_posix()
    decision = "greedy" if name.endswith("_greedy") else "sample"
    setup = conditions(engine, environment, [card.name for card in DECK], N_ACTIONS,
                       seeds, decision, "heldout")
    result = metrics(summary, seeds)
    if not result["valid"]:
        raise ValueError("Incomplete holdout retained at its original path; leaderboard unchanged")
    with file_lock(safe_path(ROOT, REGISTRY.parent / ".registry.lock"), wait=True):
        data = load_registry()
        entry = next((m for m in data["models"] if m["weights"] == relative and m["sha256"] == digest), None)
        if entry is None:
            raise ValueError("This checkpoint is not a registered formal model")
        previous = entry.get("conditions") or {}
        if previous.get("cohort") == "heldout":
            identifier = entry["id"] + "-" + group_key(setup)
            if any(m["id"] == identifier for m in data["models"]):
                raise ValueError("This checkpoint already has a registered holdout for those conditions")
            if group_key(previous) == group_key(setup):
                raise ValueError("An original holdout already exists for this checkpoint and group")
            entry = {**entry, "id": identifier, "name": f"{entry['name']} · 预留评估"}
            data["models"].append(entry)
        else:
            entry["validation"] = {key: entry.get(key) for key in ("conditions", "evaluation", "evaluation_file")}
        entry.update(evaluation=result, conditions=setup, decision=decision, evaluation_file=evaluation_path)
        write_registry(data)


def register_mechanism(output, results, dataset, report, manifest):
    run = read_json(output / "run.json")
    if run["scratch"]:
        return
    entry = {"id": run["experiment_id"], "architecture": "MechanismModel", "model_version": 3,
             "parameters": report["parameters"], "experiments": manifest["independent_experiments"],
             "best_step": report["best_step"], "git_head": run["git_head"],
             "weights": (output / "best.pt").relative_to(ROOT).as_posix(), "sha256": report["weights"]["best.pt"],
             "final": (output / "final.pt").relative_to(ROOT).as_posix(), "final_sha256": report["weights"]["final.pt"],
             "resume": (output / "latest.pt").relative_to(ROOT).as_posix(), "resume_sha256": report["weights"]["latest.pt"],
             "dataset": safe_path(ROOT, dataset).relative_to(ROOT).as_posix(),
             "evaluation_file": (results / "evaluation.json").relative_to(ROOT).as_posix()}
    with file_lock(safe_path(ROOT, REGISTRY.parent / ".registry.lock"), wait=True):
        data = load_registry()
        records = data.setdefault("mechanism_pretraining", [])
        if any(r["id"] == entry["id"] for r in records):
            raise ValueError(f"Mechanism run ID is already registered: {entry['id']}")
        records.append(entry)
        write_registry(data)


def register_groundwork(output, results):
    run = read_json(output / "run.json")
    report = read_json(results / "summary.json")
    test = report["test"]["live"]
    general = report["generalization"]["live"]
    identifier = run["experiment_id"]
    weights, sha = (output / "best.pt").relative_to(ROOT).as_posix(), report["model_sha256"]
    final = (output / "final.pt").relative_to(ROOT).as_posix() if "final" in sha else weights
    latest = (output / "latest.pt").relative_to(ROOT).as_posix() if "latest" in sha else weights
    config = read_json(results / "config.json")
    dataset = safe_path(ROOT, ROOT / config["dataset"]).relative_to(ROOT).as_posix()
    entry = dict(id=identifier, name="V6 基础操作预训练", method="监督学习", decision="greedy",
                 model_version=6, architecture="GroundedActor", progress=report["best_epoch"],
                 parameters=report["parameters"], weights=weights, sha256=sha["best"],
                 results=results.relative_to(ROOT).as_posix(), conditions=None, evaluation=None,
                 evaluation_file=None, resume=None,
                 source_note="专项评估按引擎合法掩码执行，工作台可选 hard/soft/off。")
    trace = dict(id=identifier, weights=weights, sha256=sha["best"], best_epoch=report["best_epoch"],
                 parameters=report["parameters"], test_full=test["full"], test_cases=test["cases"],
                 generalization_full=general["full"], generalization_cases=general["cases"],
                 final=final, final_sha256=sha.get("final", sha["best"]),
                 resume=latest, resume_sha256=sha.get("latest", sha["best"]),
                 dataset=dataset,
                 evaluation_file=(results / "summary.json").relative_to(ROOT).as_posix())
    with file_lock(safe_path(ROOT, REGISTRY.parent / ".registry.lock"), wait=True):
        data = load_registry()
        records = data.setdefault("groundwork_pretraining", [])
        if not any(r["id"] == identifier for r in records):
            records.append(trace)
            data["models"].append(entry)
            write_registry(data)
