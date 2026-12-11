"""Resolve the unified workbench catalog against local builds and model weights."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from importlib import import_module
import json
from pathlib import Path

from .env import DEFAULT_EXE, PortableEnv, steam_resources
from .experiment_storage import sha256
from .model_registry import load_registry
from .storage import ROOT
from .studio_session import Session

CATALOG = ROOT / "configs/studio-strategies.json"
V10_EXE = DEFAULT_EXE.with_name("pvz-portable-v10.exe")


@dataclass(frozen=True)
class Entry:
    id: str
    label: str
    version: int
    kind: str
    entry: str
    exe: Path
    params: dict
    recommended: bool = False
    evaluation: str = ""
    max_cobs: int | None = None
    reason: str = ""


@lru_cache(maxsize=1)
def builds():
    return {sha256(path): path for path in sorted(DEFAULT_EXE.parent.glob("pvz-portable*.exe"), reverse=True)}


def catalog():
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    result = {}
    for row in data["strategies"]:
        key = row["id"]
        exe = DEFAULT_EXE.with_name(row.get("exe", V10_EXE.name))
        reason = "" if exe.is_file() else "缺少所需引擎构建"
        if row["entry"]=="v15" and not (ROOT/row["params"]["weights"]).is_file():
            reason = "尚无通过实战选模的 V15 权重"
        for field in ("config",):
            if row.get("params", {}).get(field) and not (ROOT / row["params"][field]).is_file():
                reason = "缺少策略参数配置"
        result[key] = Entry(key, row["label"], row["version"], row["kind"], row["entry"], exe,
                            row.get("params", {}), row.get("recommended", False),
                            row.get("evaluation", ""), row.get("max_cobs"), reason)
    models = load_registry()
    all_models = [*models["models"], *models.get("mechanism_pretraining", ())]
    for model in all_models:
        key, version = model["id"], model["model_version"]
        exe = V10_EXE
        path = ROOT / model["weights"]
        reason = ""
        if version == 3:
            reason = "V3 机制预测权重没有战斗策略入口"
        elif not path.is_file():
            reason = "缺少权重文件"
        elif sha256(path) != model["sha256"]:
            reason = "权重与模型索引的哈希不一致"
        elif version >= 4:
            required = (model.get("conditions") or {}).get("engine_sha256") or data["legacy_engines"][str(version)]
            exe = builds().get(required, DEFAULT_EXE)
            if required not in builds():
                reason = "缺少与该权重匹配的原始引擎"
        elif not exe.is_file():
            reason = "缺少工作台引擎构建"
        ev = model.get("evaluation")
        evaluation = ("平均 {mean_flags} 旗，最高 {max_flags} 旗，{games} 局".format(**ev)
                      if ev and all(key in ev for key in ("mean_flags","max_flags","games"))
                      else "模型索引保留原评估条件")
        result[key] = Entry(key, f'{model.get("name", model["architecture"])} [{key}]', version,
                            "神经网络", "model", exe, {"weights": model["weights"], "model": key},
                            key == models["recommended"], evaluation, 0 if version <= 2 else None, reason)
    return result


def create_session(entry, seed, render, config, runtime, record=None, exe_override=None, target=None):
    if entry.reason and exe_override is None:
        raise ValueError(entry.reason)
    exe = Path(exe_override or entry.exe)
    payload = exe.read_bytes()
    diagnostics = b"v8_preset\0" in payload
    key = hashlib.sha256(payload).hexdigest()[:16]
    cache = ROOT / "build" / f"v8-compiled-{key}.zip"
    preset = None
    v11_details = None
    p = entry.params
    if entry.entry=="v15":
        from ladder_rl.workbench import LadderSession
        from .v11_verify import engine_options
        engine = PortableEnv(exe,steam_resources(config),runtime,render=render,scenario="pool_endless",
                             studio=True,preset=p["source"]!="D",diagnostic_events="summary",**engine_options())
        game = LadderSession(engine,entry,seed,record,ROOT/p["weights"],target)
        game.registry_factory = lambda selected,new_seed: create_session(selected,new_seed,render,config,runtime)
        return game
    if entry.entry in {"v11", "v11-normal"}:
        from .v11_lineups import lineups
        meta = lineups()[p["lineup"]]
        normal = entry.entry == "v11-normal"
        v11_details = dict(lineup=p["lineup"], name=meta["name"], version=meta["version"],
                           initial_sun=50 if normal else p.get("sun", 3000), ladders=p.get("ladders", True),
                           precision=p.get("precision", "T1"), normal_game=normal,
                           layout_only=p.get("layout_only", False))
        if not normal:
            preset = v11_details
    if entry.entry in {"v12-four", "v12-ladder"}:
        preset = dict(lineup="traditional-four" if entry.entry == "v12-four" else "classic-eight",
                      initial_sun=3000, ladders=p.get("ladders",True), v12=entry.entry)
    if entry.entry in {"v13-track", "v14-track"}:
        preset = {f"v{entry.version}": True, "initial_sun": 3000, "ladders": True}
    engine = PortableEnv(exe, steam_resources(config), runtime, render=render, scenario="pool_endless",
                         studio=True, first_aid=True if diagnostics else None,
                         diagnostic_events="summary" if diagnostics else None,
                         preset=bool(preset), compiled_cache=cache if cache.is_file() else None)
    expert = None
    if entry.entry == "model":
        from .studio_models import model_policy
        callback, _, auto_sun, reset = model_policy(seed, exe, name=p["model"])
    elif entry.entry == "v6":
        from .v6_expert import Expert, Params
        values = json.loads((ROOT / p["config"]).read_text(encoding="utf-8"))[p["profile"]]
        expert = Expert(p["profile"], Params(**values))
    elif entry.entry == "v7":
        from .v7_expert import Expert, parameters
        expert = Expert(p["profile"], parameters()[p["variant"]])
    elif entry.entry == "v8":
        from .v8_experiment import Job, make_expert
        values = json.loads((ROOT / p["config"]).read_text(encoding="utf-8")) if p.get("config") else p
        if values.get("engine_sha256") and sha256(exe) != values["engine_sha256"]:
            raise ValueError("V8 冻结配置需要原评估引擎")
        expert = make_expert(Job(seed, p["profile"], 40, economy=values["economy"], mode=values["mode"]))
    elif entry.entry == "v9":
        from .v9_expert import Expert
        expert = Expert(p["profile"])
    elif entry.entry == "v10":
        from .v10_expert import Expert, Params
        values = p.get("values")
        if values is None:
            values = json.loads((ROOT / p["config"]).read_text(encoding="utf-8"))["strategies"][entry.id]
        expert = Expert(p["profile"], Params(**values))
    elif entry.entry in {"v11", "v11-normal"}:
        from .v11_expert import MatureExpert
        if not cache.is_file() and V10_EXE.is_file():
            fallback = ROOT / "build" / f"v8-compiled-{sha256(V10_EXE)[:16]}.zip"
            engine.compiled_cache = fallback if fallback.is_file() else None
        if preset:
            expert = MatureExpert(p["lineup"], preset["precision"], p.get("reference", "dancer"),
                                  preset["ladders"], layout_only=preset["layout_only"])
        else:
            from .v11_build import Builder
            expert = Builder(v11_details["precision"], p["reference"], p["plan"], p["lineup"])
    elif entry.entry in {"manual", "rule"}:
        from .studio_models import rule_policy
        callback, _, auto_sun, reset = rule_policy()
    elif entry.entry in {"v12-classic", "v12-four", "v12-ladder"}:
        from .v11_verify import engine_options
        if not cache.is_file():
            engine.compiled_cache = engine_options()["compiled_cache"]
        if entry.entry == "v12-classic":
            from .v12_classic import Classic
            expert = Classic(**p)
        elif entry.entry == "v12-four":
            from .v12_traditional import Traditional
            expert = Traditional(**p)
        else:
            from .v12_studio import LadderDemo
            expert = LadderDemo()
    elif entry.entry in {"v13-track", "v13-normal"}:
        from .v11_verify import engine_options
        if not cache.is_file():
            engine.compiled_cache = engine_options()["compiled_cache"]
        if entry.entry == "v13-normal":
            from .v13_ladder import ClassicEight
            expert = ClassicEight()
        elif p["profile"] == "zoysia-no-cob":
            from .v13_zoysia import Zoysia
            expert = Zoysia()
        else:
            from .v13_expert import TrackExpert
            expert = TrackExpert(p["profile"])
    elif entry.entry in {"v14-track", "v14-normal"}:
        from .v11_verify import engine_options
        from .v14_expert import expert_for
        if not cache.is_file():
            engine.compiled_cache = engine_options()["compiled_cache"]
        expert = expert_for(p["profile"])
    elif ":" in entry.entry:
        module, factory = entry.entry.split(":", 1)
        expert = getattr(import_module(module), factory)(**p)
    else:
        raise ValueError(f"未知策略入口 {entry.entry}")
    if expert:
        callback, auto_sun, reset = expert.studio, True, expert.reset
    game = Session(engine, seed, "manual" if entry.entry == "manual" else "policy", callback, entry.id,
                   record=record, auto_sun=auto_sun, reset_strategy=reset, preset=preset,
                   event_callback=getattr(expert, "observe_events", None))
    game.entry = entry
    game.v6_expert = expert if entry.entry == "v6" else None
    game.v7_expert = expert if entry.entry in {"v7", "v8"} else None
    game.v9_expert = expert if entry.entry in {"v9", "v10"} else None
    game.v10_expert = expert if entry.entry == "v10" else None
    game.v11_expert = expert if v11_details else None
    game.v11_details = v11_details
    game.v12_expert = expert if entry.entry.startswith("v12-") else None
    game.v13_expert = expert if entry.entry.startswith("v13-") else None
    game.v14_expert = expert if entry.entry.startswith("v14-") else None
    game.registry_factory = lambda selected, new_seed: create_session(selected, new_seed, render, config, runtime)
    return game
