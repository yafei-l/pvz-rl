"""Game-time display and source-bound calibration notes."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from uuid import uuid4

from ..clock import Clock, Window
from ..clock.pipeline import frame_records, journal, load_saved
from ..dataset import writer_lock
from ..sources import atomic_json, read_json


TIME_VIEWS = ("原视频", "游戏时钟")
STATUS = {"unknown": "待确认", "bounded": "有界估计", "extrapolated": "外推",
          "confirmed_anchor": "已确认锚点"}


def journal_path(root):
    return Path(root) / "annotations" / "clock.json"


def timing_line(t, context, mode):
    if mode == TIME_VIEWS[0]:
        return f"视频 {t/1e6:.3f} 秒"
    game = context.get("game_time_cs")
    local = context.get("segment_elapsed_cs")
    speed, wave, flag = (context.get(k) for k in ("game_speed_ratio", "wave_id", "flag_count"))
    within, error = (context.get(k) for k in ("wave_elapsed_cs", "time_uncertainty_cs"))
    if game is not None:
        clock = f"游戏 {game/100:.2f}s"
    elif local is not None:
        clock = f"片内 {local/100:.2f}s"
    else:
        clock = "游戏时间未知"
    return " · ".join(filter(None, (clock, f"{speed:.3g}×" if speed is not None else "倍速待确认",
                       f"{flag if flag is not None else '?'}旗/{wave if wave is not None else '?'}波",
                       f"波内 {within/100:.2f}s" if within is not None else "波内未知",
                       f"±{error/100:.2f}s" if error is not None else "",
                       STATUS[context.get("time_status", "unknown")])))


class TimeControls:
    def add_time_controls(self, row):
        self.time_mode = tk.StringVar(value=TIME_VIEWS[0])
        self.game_clock = None
        self.clock_directory = None
        picker = ttk.Combobox(row, textvariable=self.time_mode, values=TIME_VIEWS, width=10, state="readonly")
        picker.pack(side="left")
        picker.bind("<<ComboboxSelected>>", lambda _: self.redraw())
        self.button(row, "时钟核验", self.clock_dialog)

    def clock_identity(self):
        return [self.review.source["source_id"], self.review.source["sha256"]]

    def clock_context(self, now):
        frame = self.frames[self.index]
        if self.game_clock is None or frame.get("corrupt"):
            return {}
        return self.game_clock.fields(Window(now, now))

    def active_clock_directory(self):
        if self.clock_directory is not None:
            return self.clock_directory
        root = self.review.dataset.root
        return root/"interaction-clock" if (root/"interaction-clock"/"clock.json").is_file() else root/"clock"

    def read_clock(self):
        self.game_clock = None
        if not self.review or not self.frames:
            return
        root = self.review.dataset.root
        base = load_saved(root, self.active_clock_directory())
        manual = journal(root, self.clock_identity())
        if base:
            # An exported result can already contain an earlier version of the journal.
            evidence = [r for r in base.evidence.values() if r.get("provenance") != "workbench_annotation"]
            profile = base.profile
            start, end = base.segments[0].start_us, base.segments[-1].end_us
        else:
            from ..clock.visual import scene_evidence
            dataset = self.review.dataset
            evidence = scene_evidence(frame_records(dataset), dataset.rows("observations"), list(dataset.rows("episodes")))
            profile = None
            start, end = self.times[0], self.times[-1]+1
        self.game_clock = Clock(start, end, evidence + manual, profile)

    def choose_clock_result(self, popup):
        selected = filedialog.askdirectory(title="选择时钟结果目录", parent=popup)
        if not selected:
            return
        prior = self.clock_directory
        self.clock_directory = Path(selected)
        try:
            if not (self.clock_directory / "clock.json").is_file():
                raise ValueError("所选目录缺少 clock.json。")
            self.read_clock()
        except (ValueError, OSError) as exc:
            self.clock_directory = prior
            self.read_clock()
            messagebox.showerror("时钟核验", str(exc), parent=popup)
            return
        popup.destroy()
        self.time_mode.set(TIME_VIEWS[1])
        self.redraw()

    def clock_dialog(self):
        if not self.review or not self.frames:
            messagebox.showinfo("时钟核验", "请先打开识别结果。", parent=self.root)
            return
        self.pause()
        now = self.times[self.index]
        ctx = self.clock_context(now)
        win = tk.Toplevel(self.root)
        win.title("时钟核验")
        ttk.Label(win, text=f"视频 {now/1e6:.3f}s · " + timing_line(now, ctx, TIME_VIEWS[1]),
                  padding=8).pack(fill="x")
        if ctx.get("time_evidence"):
            ttk.Label(win, text="证据 " + ", ".join(ctx["time_evidence"]), wraplength=620, padding=8).pack(fill="x")
        ttk.Label(win, text="锚点以当前 PTS 为准。倍速和波次可填写媒体时间范围。", padding=8).pack(fill="x")
        ttk.Button(win, text="打开时钟结果", command=lambda: self.choose_clock_result(win)).pack(fill="x", padx=8)
        directory = self.active_clock_directory()
        if (directory / "clock.json").is_file():
            ttk.Button(win, text="查看操作与事件", command=lambda: self.clock_timeline(win, directory)).pack(fill="x", padx=8)

        def edit(kind, title, hint):
            value = simpledialog.askstring(title, hint, parent=win)
            if value is None:
                return
            try:
                pieces = value.split()
                data = {}
                if kind == "anchor":
                    tick, error = int(pieces[0]), int(pieces[1]) if len(pieces) == 2 else 0
                    if len(pieces) not in (1, 2) or not 0 <= error <= tick:
                        raise ValueError("请输入游戏厘秒和可选误差。")
                    data = dict(window_us=[now, now], game_time_cs=[tick-error, tick+error])
                elif kind in {"speed", "wave", "pause"}:
                    window = Window(*(round(float(t)*1e6) for t in pieces[:2]))
                    if window.lo < self.times[0] or window.hi > self.times[-1]:
                        raise ValueError("时间范围须在当前录像已处理的范围内。")
                    data["window_us"] = [window.lo, window.hi]
                    if kind == "speed":
                        if len(pieces) not in (3, 4):
                            raise ValueError("请输入起止时间、倍速和可选误差。")
                        data.update(ratio=float(pieces[2]), ratio_error=float(pieces[3]) if len(pieces) == 4 else 0.)
                    elif kind == "wave":
                        if len(pieces) not in (3, 4):
                            raise ValueError("请输入波次起点范围、波次和可选旗数。")
                        data.update(wave_id=int(pieces[2]), flag_count=int(pieces[3]) if len(pieces) == 4 else None)
                        if data["wave_id"] < 1 or data["flag_count"] is not None and data["flag_count"] < 0:
                            raise ValueError("波次须为正整数，旗数不能为负。")
                    elif len(pieces) != 2:
                        raise ValueError("请输入暂停起止时间。")
                else:
                    data["at_us"] = now
                    data["note"] = value.strip()
                    if not data["note"]:
                        raise ValueError("请描述断点的画面证据。")
                row = dict(data, id="manual:" + uuid4().hex, kind=kind, author=self.author.get(),
                           frame_ids=[self.frames[self.index]["frame_id"]], provenance="workbench_annotation")
                self.save_clock_row(row)
            except (ValueError, IndexError, OSError, RuntimeError) as exc:
                messagebox.showerror(title, str(exc), parent=win)
                return
            win.destroy()
            self.time_mode.set(TIME_VIEWS[1])
            self.redraw()

        for title, kind, hint in (
                ("设游戏时间锚点", "anchor", "当前帧的游戏厘秒，可空格追加误差（厘秒）"),
                ("修正倍速", "speed", "媒体起点秒 终点秒 倍速 [倍速误差]"),
                ("确认波次起点", "wave", "媒体最早秒 最晚秒 波次编号 [已完成旗数]"),
                ("确认暂停区间", "pause", "媒体暂停起点秒 终点秒"),
                ("确认剪辑", "cut", "当前帧出现了哪些剪辑证据？"),
                ("撤销画面突变候选", "dismiss_cut", "当前帧有哪些确认连续的画面证据？"),
                ("确认SL回退", "rollback", "当前帧出现了哪些回退证据？")):
            ttk.Button(win, text=title, command=lambda k=kind, t=title, h=hint: edit(k, t, h)).pack(fill="x", padx=8)

    def save_clock_row(self, row):
        root = self.review.dataset.root
        path = journal_path(root)
        identity = self.clock_identity()
        with writer_lock(path):
            manual = journal(root, identity)
            added = Window.read(row) if "window_us" in row else None
            if row["kind"] == "anchor":
                manual = [r for r in manual if r["kind"] != "anchor" or r["window_us"] != row["window_us"]]
            if row["kind"] in {"speed", "pause"}:
                # Preserve prior instructions on either side of the new override.
                updated = []
                for prior in manual:
                    if prior["kind"] != row["kind"]:
                        updated.append(prior)
                        continue
                    old = Window.read(prior)
                    if old.hi <= added.lo or added.hi <= old.lo:
                        updated.append(prior)
                        continue
                    for lo, hi in ((old.lo, added.lo), (added.hi, old.hi)):
                        if lo < hi:
                            updated.append(dict(prior, id=prior["id"] + f":{lo}", window_us=[lo, hi]))
                manual = updated
            if row["kind"] == "wave":
                manual = [r for r in manual if r["kind"] != "wave" or r["wave_id"] != row["wave_id"] or
                          r.get("flag_count") != row.get("flag_count")]
            base = [r for r in self.game_clock.evidence.values() if r.get("provenance") != "workbench_annotation"]
            Clock(self.game_clock.segments[0].start_us, self.game_clock.segments[-1].end_us,
                  base + manual + [row], self.game_clock.profile)
            atomic_json(path, dict(identity=identity, evidence=manual + [row]))
        self.read_clock()

    def clock_timeline(self, parent, directory):
        from ..clock.pipeline import time_records
        from ..dataset import Dataset
        from ..operations import ACTION_NAMES, corrected_actions

        dataset = Dataset(directory)
        source = self.review.source
        data_root = self.review.dataset.root
        raw_actions = list(dataset.rows("actions"))
        raw_events = list(dataset.rows("events"))
        win = tk.Toplevel(parent)
        win.title("操作与事件时序")
        filters = {"全部": (), "种植及升级": ("plant", "upgrade"), "铲除及损失": ("shovel", "disappeared"),
                   "炮击": ("cob",), "蘑菇与核弹": ("coffee", "ice", "shroom", "cherry"),
                   "搭梯": ("ladder",), "僵尸行为": ("zombie", "imp", "gargantuar", "equipment"),
                   "波次和换卡": ("wave", "round", "choose", "flag"), "未知与冲突": ("unknown", "conflict")}
        selected = tk.StringVar(value="全部")
        picker = ttk.Combobox(win, values=tuple(filters), textvariable=selected, state="readonly")
        picker.pack(anchor="w", padx=6)
        table = tk.Listbox(win, width=95, height=16)
        table.pack(fill="both", expand=True, padx=6, pady=6)
        names = {**ACTION_NAMES, "plant_candidate": "种植候选", "upgrade_candidate": "升级候选",
                 "plant_appeared": "植物出现候选", "plant_disappeared": "植物消失候选",
                 "potato_rising": "土豆雷开始冒出候选", "potato_armed": "土豆雷就绪候选",
                 "mushroom_awake": "蘑菇唤醒候选", "ladder_appeared": "梯子出现候选",
                 "ladder_disappeared": "梯子消失候选"}
        displayed = []

        def refresh(_event=None):
            actions, events = time_records(self.game_clock, corrected_actions(data_root, source, raw_actions), raw_events)
            rows = [(item["best_video_time_us"], (item.get(key) or {}).get("value") or "unknown", item)
                    for group, key in ((actions, "action_type"), (events, "event_type")) for item in group]
            prefixes = filters[selected.get()]
            displayed[:] = sorted((item for item in rows if not prefixes or
                                  any(prefix in item[1] for prefix in prefixes)), key=lambda item: item[0])
            table.delete(0, "end")
            for stamp, name, row in displayed:
                table.insert("end", f"{names.get(name, name)} · {stamp/1e6:.3f}s · " + timing_line(stamp, row, TIME_VIEWS[1]))
            if not displayed:
                table.insert("end", "没有匹配的操作或事件记录。")

        def jump(_event):
            if displayed and table.curselection():
                self.jump_time(displayed[table.curselection()[0]][0]/1e6)

        def edit(add=False):
            if add:
                row = self.frames[self.index]
                stamp = row["video_time_us"]/1e6
                name, action_id = "unknown_operation", "manual-action:"+uuid4().hex
                initial = f"{name} {stamp:.6f} {stamp:.6f}"
            else:
                if not displayed or not table.curselection():
                    return
                _, name, row = displayed[table.curselection()[0]]
                if not (action_id := row.get("action_id")):
                    return
                initial = f"{name} {row['earliest_video_time_us']/1e6:.6f} {row['latest_video_time_us']/1e6:.6f}"
            answer = simpledialog.askstring("人工操作标注", "操作类型 最早媒体秒 最晚媒体秒 [行 列]\n" +
                "\n".join(" · ".join(f"{key} {ACTION_NAMES[key]}" for key in kinds) for kinds in (
                    tuple(ACTION_NAMES)[:5], tuple(ACTION_NAMES)[5:10], tuple(ACTION_NAMES)[10:14],
                    tuple(ACTION_NAMES)[14:])), initialvalue=initial, parent=win)
            if not answer:
                return
            try:
                pieces = answer.split()
                if len(pieces) not in (3,5):
                    raise ValueError("请输入操作类型和时间范围，行列选填。")
                if pieces[0] not in ACTION_NAMES and pieces[0] != name:
                    raise ValueError("请使用列出的操作类型。")
                span = Window(*(round(float(v)*1e6) for v in pieces[1:3]))
                lo, hi = span.lo, span.hi
                if not self.times[0] <= lo <= hi <= self.times[-1]:
                    raise ValueError("媒体时间超出当前结果。")
                if add and not lo <= row["video_time_us"] <= hi:
                    raise ValueError("标注范围须包含当前原始帧。")
                route, col = map(int, pieces[3:]) if len(pieces) == 5 else (
                    (row.get("row") or {}).get("value"), (row.get("col") or {}).get("value"))
                if route is not None and (route not in range(1,7) or col not in range(1,10)):
                    raise ValueError("行列须在游戏棋盘内。")
                note = None
                if pieces[0] == "no_operation":
                    note = simpledialog.askstring("无操作依据", "说明连续范围内可见的输入证据。", parent=win)
                    if lo == hi or not note or not note.strip():
                        raise ValueError("无操作标注需要连续时间范围和证据。")
                path = data_root/"annotations"/"action-overrides.json"
                with writer_lock(path):
                    settings = read_json(path) if path.is_file() else dict(source_sha256=source["sha256"],
                        source_id=source["source_id"], edits=[])
                    settings["edits"] = [item for item in settings["edits"] if item["action_id"] != action_id]
                    manual = ({key: row.get(key) for key in ("source_id", "episode_id", "frame_id", "observation_id")}
                              if action_id.startswith("manual-action:") else None)
                    settings["edits"].append(dict(action_id=action_id, kind=pieces[0], lo_us=lo, hi_us=hi,
                                                  row=route, col=col, author=self.author.get(), manual_frame=manual,
                                                  note=note))
                    atomic_json(path, settings)
                refresh()
            except (ValueError, OSError, RuntimeError) as exc:
                messagebox.showerror("修正操作", str(exc), parent=win)

        picker.bind("<<ComboboxSelected>>", refresh)
        table.bind("<Double-Button-1>", jump)
        ttk.Button(win, text="修正选中操作", command=edit).pack(fill="x", padx=6, pady=4)
        ttk.Button(win, text="标注当前帧的操作", command=lambda: edit(add=True)).pack(fill="x", padx=6, pady=4)
        refresh()
