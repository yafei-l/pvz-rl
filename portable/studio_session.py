"""Pool Endless playback, controls and observation recording."""

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter

from .storage import ROOT, file_lock, safe_path, settings

from .rule_policy import test_policy


FORMAT = "pvz-rl-studio/1"
BATTLE_HZ = 100
SNAPSHOT_INTERVAL = 200


def observation(state):
    return {key: state.get(key) for key in ("phase", "battle_tick", "terminated", "end_reason", "board", "chooser", "cob_aim")}


def read_trace(path):
    with Path(path).open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    if len(records) < 2 or records[0].get("format") != FORMAT or records[1].get("op") != "reset":
        raise ValueError("无法读取此版本的工作台记录")
    return records[0], records[1:]


def action_label(action):
    kind = action["type"]
    if kind == "choose_cards":
        return "提交卡组"
    return " ".join([kind, *(f"{key}={value}" for key, value in action.items() if key != "type")])


class Journal:
    def __init__(self, path, header):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("x", encoding="utf-8")
        self.origin = None
        self.last_snapshot_tick = -SNAPSHOT_INTERVAL
        self.last_phase = None
        self.write({"format": FORMAT, **header})

    def write(self, record):
        self.stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        if "format" in record or "state" in record:
            self.stream.flush()

    def record(self, op, args, state, label, native):
        if self.origin is None:
            self.origin = state["app_tick"]
        tick = state["battle_tick"]
        phase = state.get("phase")
        if op == "observe" and not native and phase == self.last_phase:
            return
        entry = {"op": op, "args": args, "native": native, "action": label,
                 "app_updates": state["app_tick"] - self.origin, "battle_tick": tick, "phase": phase}
        # Record observed state at events and at regular logical-time checkpoints.
        if (phase != self.last_phase or tick >= self.last_snapshot_tick + SNAPSHOT_INTERVAL
                or any(event[0] == "down" for event in native)
                or op in {"reset", "submit", "act", "pointer", "final"}
                or (op == "step" and args[0] is not None)):
            entry["state"] = observation(state)
            self.last_snapshot_tick = tick
            self.last_phase = phase
        self.write(entry)

    def close(self):
        self.stream.close()


def execute(env, op, args):
    if op in {"observe", "final"}:
        return env.observe()
    if op == "advance":
        return env.advance(*args)
    if op == "advance_defense":
        return env.advance_defense(*args)
    if op == "ui":
        return env.advance_ui(*args)
    if op == "step":
        return env.step(*args)
    if op == "submit":
        cards, imitates = args
        return env.submit_cards(cards, imitates=imitates)
    if op == "act":
        return env.act(*args)
    if op == "pointer":
        return env.studio_pointer(*args)
    if op == "manual":
        return env.studio_manual(*args)
    if op == "preset":
        return env._call("v8_preset " + " ".join(map(str, args)))
    if op == "supply_ladder" and env.preset:
        row, x = args
        return env._call(f"v12_supply_ladder {int(row)} {int(x)}")
    raise ValueError(f"未知的记录命令 {op}")


class Session:
    """Drive the same engine from a GUI or from a hidden test."""

    def __init__(self, env, seed, mode="manual", strategy=test_policy, policy_name="test_policy",
                 decision_frames=50, record=None, auto_sun=False, reset_strategy=None, preset=None,
                 event_callback=None):
        self.env = env
        self.seed = seed
        self.mode = mode
        self.strategy = strategy
        self.policy_name = policy_name
        self.decision_frames = decision_frames
        self.auto_sun = auto_sun
        self.reset_strategy = reset_strategy
        self.preset = preset
        self.preset_applied = False
        self.event_callback = event_callback
        self.record_path = record
        self.journal = None
        self.state = None
        self.running = False
        self.last_action = "—"
        self.next_decision = None
        self.engine_hash = None
        self.keep_record = False
        self.last_record_path = None
        self.losses = []
        self.ladder_events = []
        self.v12_events = []
        self.jump_carriers = set()
        self.jump_event_origin = (0,0)
        self.mower_used = False
        self.jump = None
        self.track_failure_paused = False
        self.pause_at_first_track_failure = False
        self.notice = ""
        self.draw_control = b"studio_draw\0" in env.exe.read_bytes()

    def reset(self):
        self.finish_record()
        if self.reset_strategy is not None:
            self.reset_strategy()
        self.running = False
        self.next_decision = None
        self.last_action = "重置"
        self.preset_applied = False
        self.losses.clear()
        self.ladder_events.clear()
        self.v12_events.clear()
        self.mower_used = False
        self.jump = None
        self.track_failure_paused = False
        self.notice = ""
        self.state = None
        self.state = self.env.reset(seed=self.seed)
        if self.engine_hash is None:
            self.engine_hash = hashlib.sha256(self.env.exe.read_bytes()).hexdigest()
        self.keep_record = self.record_path is not None
        path = self.record_path or ROOT / "logs/studio/pending" / f"{self.env.directory.name}.jsonl"
        if not self.keep_record:
            safe_path(ROOT, path)
        self.last_record_path = path
        self.journal = Journal(path, {
            "scenario": self.env.scenario, "seed": self.seed, "render": self.env.render,
            "initial_mode": self.mode, "policy": self.policy_name, "decision_frames": self.decision_frames,
            "battle_hz": BATTLE_HZ, "engine_sha256": self.engine_hash,
            "first_aid": self.env.first_aid, "specialty": self.preset,
        })
        self.record_path = None
        self.journal.record("reset", [self.seed], self.state, self.last_action, [])
        return self.state

    def change_policy(self, callback, name, auto_sun, reset_strategy):
        self.strategy, self.policy_name = callback, name
        self.auto_sun, self.reset_strategy = auto_sun, reset_strategy
        self.mode = "policy"
        return self.reset()

    def save_record(self, path):
        path = Path(path).absolute()
        if any(path.resolve().is_relative_to(ROOT / "logs/studio" / name) for name in ("pending", "rolling")):
            raise ValueError("请选择自动回放目录之外的保存路径")
        if self.journal is None:
            raise ValueError("当前没有可保存的记录")
        self.journal.stream.flush()
        with Path(path).open("xb") as target, self.journal.path.open("rb") as source:
            shutil.copyfileobj(source, target)
        self.keep_record = True

    def invoke(self, op, *args, label=None):
        self.state = execute(self.env, op, args)
        events = self.env.drain_events()
        if events and op != "preset":
            from .v7_evidence import IMPORTANT
            from .v8_evidence import EXPECTED_REMOVALS
            self.mower_used |= any(e[1] == "mower_trigger" for e in events)
            self.losses.extend(e for e in events if e[1] == "plant_loss" and e[3] in IMPORTANT
                               and e[9] not in EXPECTED_REMOVALS)
            self.ladder_events.extend(e for e in events if e[1] in {"ladder_added", "ladder_lost"})
            if any(getattr(self, name, None) is not None for name in ("v12_expert", "v13_expert", "v14_expert")):
                from .pool import Seed
                self.v12_events.extend(e for e in events if e[1] == "plant_placed" and e[3] == Seed.GARLIC)
        if self.event_callback and op != "preset":
            self.event_callback(events)
        native = self.state.get("native_input", [])
        pointer_actions = [*native, args] if op == "pointer" else native
        for kind, x, y, button in pointer_actions:
            if kind == "down":
                key = "右键" if button < 0 else "中键" if button == 3 else "左键"
                self.last_action = f"鼠标 {key} ({x}, {y})"
        if label is not None:
            self.last_action = label
        if self.journal:
            self.journal.record(op, args, self.state, self.last_action, native)
        return self.state

    def draw(self, enabled):
        if self.draw_control and self.env.render != "hidden" and self.state["draw"] != enabled:
            self.state = self.env._call(f"studio_draw {int(enabled)}")
        return self.state

    def start_jump(self, kind, target=None):
        if self.mode != "policy":
            self.notice = "请先启用策略控制，再开始快进。"
            return self.state
        if kind in {"loss", "mower"} and not self.env.diagnostic_events:
            self.notice = "该历史引擎没有原生事件接口。"
            return self.state
        track = getattr(self, "v14_expert", None) or getattr(self, "v13_expert", None)
        if kind in {"formation", "ladder_added", "ladder_all", "ladder_lost", "cob_lost"} and not (
                getattr(self, "v11_expert", None) or getattr(self,"v12_expert",None) or
                track):
            self.notice = "请选择支持该条件的规则专家。"
            return self.state
        if kind in {"carrier_next","garlic_next","ladder_next","ladder_six","ladder_failed"} and not getattr(
                track or getattr(self,"v12_expert",None),"ladder_route",None):
            self.notice = "请选择经典八炮搭梯策略。"
            return self.state
        if kind == "track_failed" and getattr(track, "receipts", None) is None:
            self.notice = "请选择支持轨道操作日志的策略。"
            return self.state
        if kind == "carrier_next" and self.preset:
            self.notice = "自然持梯者快进仅用于正常空场。"
            return self.state
        if kind == "flags" and (not isinstance(target, int) or not 1 <= target <= 10000):
            self.notice = "目标旗数应为 1–10000 的整数。"
            return self.state
        if kind == "next_flag":
            kind, target = "flags", self.state["board"]["flags"] + 1
        self.jump = (kind, target)
        self.jump_event_origin = (len(self.v12_events),len(self.ladder_events))
        self.jump_carriers = {z["id"] for z in self.state["board"].get("zombie_details",()) if z.get("ladder_carrying")}
        self.notice = ""
        if kind == "cobs" and getattr(getattr(self, "entry", None), "max_cobs", None) is not None:
            if target > self.entry.max_cobs:
                self.notice = "所选策略可能无法达到该炮数。可以取消快进。"
        if self.jump_reached() or self.state["terminated"]:
            return self.stop_jump("条件已满足" if self.jump_reached() else "已自然失守")
        self.draw(False)
        return self.run(True)

    def jump_reached(self):
        kind, target = self.jump
        board = self.state["board"]
        v12 = getattr(self,"v12_expert",None)
        v13 = getattr(self,"v14_expert",None) or getattr(self,"v13_expert",None)
        if kind == "track_failed":
            return bool(getattr(v13, "first_failure", None))
        if kind == "flags":
            return board["flags"] >= target
        if kind == "chooser":
            return self.state["phase"] == "choose_cards"
        if kind == "cobs":
            from .pool import Seed
            return sum(p["type"] == Seed.COBCANNON and p["grounded"] for p in board["plant_details"]) >= target
        if kind == "formation":
            if v13:
                if not self.preset:
                    return bool(v13.first_full)
                from .v11_lineups import layout_differences
                return self.preset_applied and not layout_differences(v13.targets,self.state,True)
            if v12:
                if self.preset and self.preset.get("v12") == "v12-four":
                    from .v12_traditional import differences
                    return self.preset_applied and not differences(self.state,self.preset["ladders"])
                return bool(getattr(v12,"first_full",None))
            from .v11_lineups import differences
            if not self.preset:
                return bool(self.v11_expert.first_full)
            return self.preset_applied and not differences(self.preset["lineup"], self.state, self.preset["ladders"])
        if kind in {"carrier_next","garlic_next","ladder_next","ladder_six","ladder_failed"}:
            from .v12_classic import TARGETS
            if kind == "carrier_next":
                return any(z["ladder_carrying"] and z["id"] not in self.jump_carriers
                           for z in board["zombie_details"] if not z["dying"])
            if kind == "garlic_next":
                return len(self.v12_events) > self.jump_event_origin[0]
            if kind == "ladder_next":
                return any(e[1] == "ladder_added" and tuple(e[4:6]) in TARGETS
                           for e in self.ladder_events[self.jump_event_origin[1]:])
            if kind == "ladder_six":
                return len({tuple(c) for c in board["ladders"]} & TARGETS.keys()) >= 6
            route = getattr(v13 or v12,"ladder_route",None)
            return bool(route and any(e["event"] == "abort" for e in route.history))
        if kind == "ladder_all":
            if v13:
                layout = v13.targets if self.preset else v13.target_cells
                targets = {(r,c) for r,c,p in layout if p["ladder"]}
                return bool(targets) and targets <= {tuple(cell) for cell in board["ladders"]}
            if v12 and v12.lineup == "traditional-four":
                from .v12_traditional import cells
                targets = {(r,c) for r,c,p in cells() if p["ladder"]}
                return targets <= {tuple(cell) for cell in board["ladders"]}
            from .v11_lineups import ladder_cells
            targets = ladder_cells(v12.lineup if v12 else self.v11_details["lineup"])
            return bool(targets) and targets <= {tuple(cell) for cell in board["ladders"]}
        if kind in {"ladder_added", "ladder_lost"}:
            return any(e[1] == kind for e in self.ladder_events)
        if kind == "cob_lost":
            from .pool import Seed
            return any(e[3] == Seed.COBCANNON for e in self.losses)
        return (bool(self.losses) if kind == "loss" else self.mower_used if kind == "mower" else
                self.state["terminated"])

    def stop_jump(self, reason="已取消快进"):
        self.jump = None
        self.run(False)
        self.draw(True)
        self.notice = reason
        return self.state

    def paced_pulse(self, frames, draw=True, seconds=.12):
        deadline = perf_counter() + seconds
        self.draw(draw and self.jump is None)
        while frames > 0 and self.running:
            count = min(frames, 50)
            self.pulse(count)
            if self.jump:
                if self.state["terminated"]:
                    return self.stop_jump("快进期间自然失守")
                if self.jump_reached():
                    return self.stop_jump("已到达目标，已暂停")
            frames -= count
            if perf_counter() >= deadline:
                break
        return self.state

    def run(self, enabled):
        if enabled and (not self.state or self.state["terminated"]):
            return self.state
        self.invoke("manual", enabled and self.mode == "manual")
        self.running = enabled
        return self.state

    def set_mode(self, mode):
        if mode not in {"manual", "policy"}:
            raise ValueError("未知的操作模式")
        if mode != self.mode and self.state:
            self.invoke("manual", self.running and mode == "manual")
            if mode == "policy" and self.state.get("legal", {}).get("cancel_cursor"):
                action = {"type": "cancel_cursor"}
                self.invoke("act", action, label=action_label(action))
        self.mode = mode
        self.next_decision = None
        return self.state

    def pulse(self, frames):
        self.state = self.invoke("observe") if self.mode == "manual" else self.state
        if not self.state or self.state["terminated"]:
            self.running = False
            return self.state
        phase = self.state.get("phase")
        if phase in {"intro", "choose_cards"}:
            self.next_decision = None
            if phase == "choose_cards" and self.mode == "policy":
                cards = self.strategy(self.state)
                if cards is not None:
                    if not isinstance(cards, Mapping) or cards.get("type") != "choose_cards":
                        raise ValueError("选卡阶段应返回 choose_cards 或 None")
                    self.invoke("submit", tuple(cards["cards"]), cards.get("imitates"), label=action_label(cards))
            self.invoke("ui", frames)
            if self.preset and not self.preset_applied and self.state["phase"] == "battle":
                if self.preset.get("v13") or self.preset.get("v14"):
                    expert = getattr(self, "v14_expert", None) or self.v13_expert
                    self.invoke("preset", *expert.preset_args(), label="成熟阵型预置")
                    expert.verify_preset(self.state)
                elif self.preset.get("v12") == "v12-four":
                    from .v12_traditional import differences, preset_arguments
                    sun,ladders = self.preset["initial_sun"],self.preset["ladders"]
                    self.invoke("preset",*preset_arguments(sun,ladders), label="传统四炮原图预置专项")
                    if differences(self.state,ladders,initial=True):
                        raise RuntimeError("传统四炮专项初始棋盘与来源配置不一致")
                elif self.preset.get("v12") == "v12-ladder":
                    from .v12_studio import ladder_setup
                    self.invoke("preset",*ladder_setup(),label="经典八炮单格预置专项")
                elif "lineup" in self.preset:
                    from .v11_lineups import preset_args, verify
                    name, sun, ladders = (self.preset[key] for key in ("lineup","initial_sun","ladders"))
                    self.invoke("preset", *preset_args(name,sun,ladders), label="预置社区成熟阵型专项")
                    verify(name, self.state, sun, ladders)
                else:
                    from .v8_experiment import preset_layout
                    from .v6_knowledge import BoardFacts
                    cells = preset_layout(self.v7_expert)
                    self.invoke("preset", self.preset["initial_sun"], len(cells), int(self.preset["pressure"] == "mixed"),
                                *(v for cell in cells for v in cell), label="预置成熟阵型专项")
                    facts = BoardFacts(self.state)
                    if not all(self.v7_expert.complete(facts, g) for g in self.v7_expert.goals):
                        raise RuntimeError("专项阵型未完整生效")
                self.preset_applied = True
        elif phase == "battle":
            if self.mode == "manual":
                self.invoke("advance", frames)
            else:
                self.advance_policy(frames)
        else:
            raise RuntimeError(f"游戏离开了泳池无尽场景（{phase or self.state['scene']}）")
        if self.state["terminated"]:
            self.run(False)
        return self.state

    def prepare_opening(self):
        """Prepare the first battle frame without advancing combat."""
        for _ in range(100):
            if self.state["phase"] == "battle" and (not self.preset or self.preset_applied):
                return self.state
            if self.state["phase"] not in {"intro", "choose_cards"}:
                break
            self.pulse(50)
        raise RuntimeError("策略初始化未进入战斗")

    def advance_policy(self, frames):
        expert = (getattr(self, "v14_expert", None) or getattr(self, "v13_expert", None) or
                  getattr(self, "v12_expert", None) or getattr(self, "v11_expert", None))
        if expert and expert.precision == "T1":
            return self.advance_exact_policy(frames,expert)
        while frames:
            tick = self.state["battle_tick"]
            action = None
            if self.next_decision is None or tick >= self.next_decision:
                action = self.strategy(self.state)
                if action is not None and not isinstance(action, Mapping):
                    raise ValueError("战斗阶段应返回动作字典或 None")
                if self.auto_sun and any(s["collectible"] for s in self.state["board"]["sun_pickups"]):
                    if action is not None:
                        self.invoke("act", dict(action), label=action_label(action))
                    action = ({"type": "collect_sun"}
                              if any(s["collectible"] for s in self.state["board"]["sun_pickups"]) else None)
                self.next_decision = tick + self.decision_frames
            count = min(frames, self.next_decision - tick)
            if action is None:
                self.invoke("advance", count)
            else:
                action = dict(action)
                self.invoke("step", action, count, label=action_label(action))
            if self.state["stop"] != "limit":
                break
            frames -= count

    def advance_exact_policy(self, frames, expert):
        end = self.state["battle_tick"] + frames
        advance = "advance_defense" if getattr(self, "v14_expert", None) else "advance"
        while self.state["battle_tick"] < end:
            tick = self.state["battle_tick"]
            regular = self.next_decision is None or tick >= self.next_decision
            if regular and self.preset and self.preset.get("v12") == "v12-ladder" and expert.supply_due(self.state):
                self.invoke("supply_ladder",0,565,label="专项提供原生持梯者")
                expert.supplied = True
            if regular or expert.next_exact is not None and tick >= expert.next_exact:
                action = self.strategy(self.state)
                if action is not None:
                    try:
                        self.invoke("act", action, label=action_label(action))
                    except ValueError as exc:
                        reject = getattr(expert, "reject_input", None)
                        if not reject or not reject(self.state, str(exc)):
                            raise
                if regular:
                    if self.auto_sun and any(s["collectible"] for s in self.state["board"]["sun_pickups"]):
                        self.invoke("act", {"type": "collect_sun"})
                    self.next_decision = tick+self.decision_frames
                if self.pause_on_track_failure(expert):
                    return self.state
                if expert.next_exact is not None and expert.next_exact <= tick:
                    continue
            next_exact = expert.next_exact if expert.next_exact is not None else end
            self.invoke(advance, min(end, self.next_decision, next_exact)-tick)
            if self.pause_on_track_failure(expert):
                return self.state
            if self.state["stop"] != "limit":
                break

    def pause_on_track_failure(self, expert):
        if not getattr(expert,"first_failure",None):
            return False
        if ((self.jump and self.jump[0] == "track_failed") or
                self.pause_at_first_track_failure and self.running and not self.track_failure_paused):
            self.track_failure_paused = True
            self.stop_jump("首次轨道操作偏差，已暂停")
            return True
        return False

    def finish_record(self):
        if self.journal:
            journal = self.journal
            completed = False
            try:
                if self.state and self.env.process and self.env.process.poll() is None:
                    self.invoke("final")
                    completed = True
            finally:
                self.journal.close()
                self.journal = None
            if completed and journal.path.parent == ROOT / "logs/studio/pending":
                flags = (self.state.get("board") or {}).get("flags", 0)
                folder = "saved" if self.keep_record or flags >= settings()["studio_keep_flags"] else "rolling"
                target = safe_path(ROOT, ROOT / "logs/studio" / folder / journal.path.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with file_lock(safe_path(ROOT, ROOT / "logs/studio/.retention.lock"), wait=True):
                    journal.path.rename(target)
                    self.last_record_path = target

    def close(self):
        try:
            self.finish_record()
        finally:
            self.env.close()


class Simulation:
    """Reexecute observed inputs and report differences from recorded checkpoints."""

    def __init__(self, env, header, records):
        self.env = env
        self.header = header
        self.records = records
        self.index = 0
        self.state = None
        self.origin = None
        self.running = False
        self.first_difference = None
        self.error = None
        self.checkpoints = 0
        self.last_action = "—"

    def reset(self):
        self.state = self.env.reset(seed=self.header["seed"])
        self.origin = self.state["app_tick"]
        self.index = 1
        self.running = False
        self.checkpoints = 0
        self.first_difference = None
        self.error = None
        if self.header["engine_sha256"] != hashlib.sha256(self.env.exe.read_bytes()).hexdigest():
            self.first_difference = "引擎构建与记录不同"
        self.compare(self.records[0])
        return self.state

    def compare(self, entry):
        checkpoint = entry.get("state")
        self.checkpoints += checkpoint is not None
        if self.first_difference is not None:
            return
        actual = (self.state["app_tick"] - self.origin, self.state["battle_tick"], self.state.get("phase"))
        expected = (entry["app_updates"], entry["battle_tick"], entry["phase"])
        field = next((name for name, a, e in zip(("app_updates", "battle_tick", "phase"), actual, expected) if a != e), None)
        if field is None and checkpoint:
            snapshot = observation(self.state)
            field = next((key for key in checkpoint if snapshot.get(key) != checkpoint[key]), None)
            if field == "board" and snapshot["board"] is not None and checkpoint["board"] is not None:
                key = next((key for key in checkpoint["board"] if snapshot["board"].get(key) != checkpoint["board"][key]), None)
                if key:
                    field = f"board.{key}"
        if field:
            self.first_difference = f"记录第 {self.index} 条、战斗帧 {entry['battle_tick']} 的 {field} 出现差异"

    def run(self, enabled):
        self.running = enabled and not self.error and self.index < len(self.records)
        return self.state

    def pulse(self, frames):
        if self.error:
            return self.state
        # A command batch is atomic, including the native events preceding it.
        start = self.state["app_tick"]
        while self.index < len(self.records):
            entry = self.records[self.index]
            self.index += 1
            try:
                for event in entry["native"]:
                    self.env.studio_pointer(*event)
                op = entry["op"]
                self.state = self.env.observe() if op == "manual" else execute(self.env, op, entry["args"])
            except (ValueError, RuntimeError) as exc:
                self.running = False
                self.error = f"模拟回放在战斗帧 {entry['battle_tick']} 停止（{exc}）"
                break
            self.last_action = entry["action"]
            self.compare(entry)
            if self.state["app_tick"] - start >= frames:
                break
        if self.index == len(self.records):
            self.running = False
        return self.state

    def close(self):
        self.env.close()
