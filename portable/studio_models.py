"""Resolve workbench policies without opening an engine or a GUI."""
from functools import lru_cache
from pathlib import Path

from .model_registry import load_registry
from .storage import ROOT


def selection(name):
    data = load_registry()
    if name == "recommended":
        name = data["recommended"]
    entry = next((model for model in data["models"] if model["id"] == name), None)
    if entry is None:
        raise ValueError(f"未知模型 {name}")
    return entry


@lru_cache(maxsize=1)
def setup_cpu():
    from .ppo_model import cpu_threads
    cpu_threads()


def model_policy(seed, engine, *, name=None, path=None, greedy=None, frames=50, v6_assist="off"):
    from .env import DEFAULT_EXE, supports_legacy_policy
    from .experiment_storage import sha256
    from .ppo_model import StudioPPO
    from .rl_env import DECK, N_ACTIONS

    setup_cpu()
    entry = selection(name) if name else None
    if entry:
        path = ROOT / entry["weights"]
    path = Path(path)
    if frames != 50:
        raise ValueError("模型需要 50 个逻辑帧的决策间隔")
    checkpoint = StudioPPO.read_checkpoint(path)
    if checkpoint.get("model_version") == 6:
        from .v3_env import ACTIONS, action_mask, battle_command, encode
        from .v6_expert import choose_deck
        from .v6_model import load_grounded
        from .v6_operations import tactical_constraints

        if greedy is False or sha256(Path(engine or DEFAULT_EXE)) != checkpoint["engine_sha256"]:
            raise ValueError("V6 requires the matching engine and greedy decisions")
        if entry and (sha256(path) != entry["sha256"] or entry["model_version"] != 6):
            raise ValueError("V6 checkpoint and registry differ")
        model = load_grounded(path, checkpoint)

        def callback(state):
            if state["phase"] == "choose_cards":
                return {"type": "choose_cards", "cards": choose_deck(state, "winter")}
            if state["phase"] != "battle":
                return None
            allowed, preference = tactical_constraints(state, action_mask(state), v6_assist)
            return battle_command(state, ACTIONS[model.decide(encode(state), allowed, preference)])

        return callback, f"{entry['id'] if entry else path.name}:V6:{v6_assist}", True, None
    if v6_assist != "off":
        raise ValueError("V6 assistance requires a V6 model")
    if checkpoint.get("model_version") == 5:
        from .v4_evaluate import profile_for
        from .v5_evaluate import StudioActor
        from .v5_model import load_actor

        if greedy is True:
            raise ValueError("V5 使用经过验证的分层概率采样")
        if sha256(Path(engine or DEFAULT_EXE)) != checkpoint["engine_sha256"]:
            raise ValueError("该构建与 V5 模型的评估引擎不一致")
        if entry and (sha256(path) != entry["sha256"] or entry["model_version"] != 5):
            raise ValueError("权重与模型索引不一致")
        callback = StudioActor(load_actor(path, checkpoint), seed)
        label = entry["id"] if entry else path.name
        return callback, f"{label}:{profile_for(seed)}:sample", True, callback.reset
    if checkpoint.get("model_version") == 4:
        from .v4_evaluate import profile_for
        from .v4_model import load_q
        from .v4_policy import StudioQ

        if greedy is False:
            raise ValueError("V4 Q 网络使用合法动作中的最大 Q 值")
        if sha256(Path(engine or DEFAULT_EXE)) != checkpoint["engine_sha256"]:
            raise ValueError("该构建与 V4 模型的评估引擎不一致")
        if entry and (sha256(path) != entry["sha256"] or entry["model_version"] != 4):
            raise ValueError("权重与模型索引不一致")
        profile = profile_for(seed)
        callback = StudioQ(load_q(path, checkpoint), profile)
        label = entry["id"] if entry else path.name
        return callback, f"{label}:{profile}:greedy", True, None
    expected_deck = [card.name for card in DECK]
    setup = (entry.get("conditions") or {}) if entry else {}
    deck = checkpoint.get("deck", setup.get("deck", expected_deck))
    actions = checkpoint.get("actions", setup.get("actions", N_ACTIONS))
    environment = checkpoint.get("environment", setup.get("environment", {}))
    if (deck != expected_deck or actions != N_ACTIONS or environment.get("decision_frames", 50) != frames
            or (setup and setup["observation_version"] != "pool-endless-v1")
            or (setup and not setup["assistance"]["auto_sun"])):
        raise ValueError("模型的卡组、辅助设置或观测及动作接口与工作台不兼容")
    engine = Path(engine or DEFAULT_EXE)
    if not supports_legacy_policy(engine, checkpoint.get("engine_sha256")):
        raise ValueError("该构建不支持历史策略使用的 Portable 接口")
    if entry and (sha256(path) != entry["sha256"] or checkpoint["model_version"] != entry["model_version"]):
        raise ValueError("权重与模型索引的哈希或架构版本不一致")
    if greedy is None:
        greedy = entry["decision"] == "greedy" if entry else checkpoint.get("inference_policy", "").endswith("_greedy")
    callback = StudioPPO(path, seed, greedy=greedy, checkpoint=checkpoint)
    label = f"{entry['id'] if entry else path.name}:{'greedy' if greedy else 'sample'}"
    return callback, label, True, callback.reset


def rule_policy():
    from .rule_policy import test_policy
    return test_policy, "rule", False, None
