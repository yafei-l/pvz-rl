"""Chinese Tk workbench for source PTS and append-only manual verification."""
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from PIL import Image, ImageTk
import numpy as np

from ..calibration import Calibration, X, Y, crop
from ..reader import VideoReader, media_info
from ..recognition.plants import REGISTRY, display
from ..recognition.geometry import logical_rect, plant_anchor, scale_rects
from ..recognition.bundles import BUNDLES, model_args, preferred_bundle
from ..recognition.states import SPECIALS
from .details import CellDetails
from .labels import FIELDS, TERMS, choices, value_name
from .time_controls import TimeControls, timing_line
from .zombies import ZombieControls
from ..review import Review, STATUS_ZH, sample_candidates
from ..schema import CARD_TYPES, CELL_TYPES, HUD_TYPES, field
from ..sources import atomic_json, digest, read_json, remote

SPEEDS = (.25, .5, 1, 2, 5, 10)
LAYERS = ("网格", "定位锚点", "细节框", "上下文框", "主体", "植物名", "底座", "南瓜", "梯子",
          "玉米炮", "专属状态", "遮挡框", "遮挡与未知", "卡槽", "阳光")
VIEWS = {"因果融合": "causal", "原始单帧": "raw", "离线融合": "offline", "人工结果": "manual"}
QUEUES = {"低分与未知": "low", "变化": "changes", "随机": "random", "高分随机": "high",
          "时序冲突": "conflict", "反复变化": "flicker", "梯子变化": "ladder",
          "专属状态变化": "special", "遮挡解除": "reveal", "少样本": "rare", "相邻串格": "neighbor"}
STATUS_NAMES = {"clear": "清晰", "partial": "部分遮挡", "heavy": "严重遮挡"}
MOWER_NAMES = {"visible": "可见", "starting": "启动", "consumed": "已使用"}


def index_video(source, dataset, sample_at=None):
    review = Review(dataset) if dataset else None
    if not source:
        source = review.source["input"]
    if not source:
        evidence = review.dataset.root / "stream-evidence"
        indexed = [row for row in review.frames if (evidence / f"{row['frame_id']:012d}.jpg").is_file()]
        if not indexed:
            raise ValueError("此直接流结果没有留存可打开的取样帧")
        return None, review, indexed, {}
    if review and not remote(source) and review.source["sha256"] and digest(source) != review.source["sha256"]:
        raise ValueError("录像哈希与识别结果不一致")
    with VideoReader(source) as reader:
        media = media_info(reader)
        if review and review.strategy_candidate:
            indexed = review.frames
        elif review is None or review.source.get("processing_status") != "complete":
            end_us = None
            start_us = None
            attachment = review.dataset.root / "media-attachment.json" if review else None
            if attachment and attachment.is_file():
                proof = read_json(attachment)
                if proof['sha256'] != review.source['sha256']:
                    raise ValueError("原录像复核区间与媒体哈希不一致")
                start_us = min(row['time_us'] for row in proof['exact_matches'])
                end_us = max(row['time_us'] for row in proof['exact_matches'])
                reader.seek(start_us)
            elif sample_at is not None:
                start_us, end_us = sample_at, sample_at + 300_000
                reader.seek(start_us)
            indexed = []
            for frame in reader.frames():
                if frame.video_time_us is None:
                    continue
                if end_us is not None:
                    if frame.video_time_us < start_us:
                        continue
                    if frame.video_time_us > end_us:
                        break
                indexed.append(dict(frame_id=frame.frame_id, video_time_us=frame.video_time_us, pts=frame.pts))
            if review:
                verified = {(row['pts'],row['video_time_us']):row for row in review.frames}
                indexed = [verified.get((row['pts'],row['video_time_us']),row) for row in indexed]
        else:
            indexed = review.frames
    if not indexed:
        raise ValueError("未找到带有时间戳的视频帧")
    return str(source), review, indexed, media


def fetch(source, frame, review, mode="causal"):
    if not source:
        path = review.dataset.root / "stream-evidence" / f"{frame['frame_id']:012d}.jpg"
        with Image.open(path) as image:
            return np.ascontiguousarray(np.asarray(image.convert("RGB"))[..., ::-1]), review.board(frame, mode)
    with VideoReader(source) as reader:
        decoded = reader.at(frame["video_time_us"])
        if decoded.video_time_us != frame["video_time_us"] or decoded.pts != frame["pts"]:
            raise ValueError(f"未能定位精确帧（PTS {frame['pts']}）")
        view = review.board(frame, mode) if review and frame.get("episode_id") else (None, {}, {}, None)
        return decoded.image(), view


class Studio(CellDetails, TimeControls, ZombieControls):
    def __init__(self, root, *, plants=None, plant_model="V16.2"):
        self.root = root
        from .model_review import Predictions
        from .review_assets import MODELS as ZOMBIE_MODELS

        self.plants = plants
        self.zombie_modes = ZOMBIE_MODELS
        self.detection_models = Predictions()
        self.detection = None
        self.detection_index = tk.IntVar(value=0)
        self.detection_info = tk.StringVar()
        self.detection_photo = None
        self.plant_model = tk.StringVar(value=plant_model) if plants else None
        self.root.title("PVZ-RL 视频核验")
        self.root.geometry("1400x900")
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.source = self.review = self.raw_image = self.calibration = self.selected = None
        self.frames, self.times = [], []
        self.cache_view = (None, {}, {}, None)
        self.index = 0
        self.running = False
        self.revision = 0
        self.job = None
        self.play_id = None
        self.play_clock = None
        self.play_generation = 0
        self.scale_guard = False
        self.tool_points = None
        self.detail_window = self.network = self.pending = None
        self.icons, self.art = {}, {}
        atlas = Path("build/v17/plant-icons-full172050")
        sprites = {}
        self.icon_anchors = {}
        self.scaled_icons = {}
        if (atlas/"manifest.json").is_file():
            manifest = read_json(atlas/"manifest.json")
            self.icon_anchors = {int(key): record["anchor"] for key, record in manifest["anchors"].items()}
            for path in sorted(atlas.glob("*.png")):
                if path.stem.isdecimal() or path.stem == "ladder":
                    key = int(path.stem) if path.stem.isdecimal() else path.stem
                    with Image.open(path) as sprite:
                        sprites[key] = sprite.convert("RGBA")
        self.sprite_pixels = sprites
        for key, pixels in sprites.items():
            sizes = ((72, 28), (132, 61)) if key == 47 else ((36, 28), (66, 52))
            for bank, size in zip((self.icons, self.art), sizes):
                sprite = pixels.copy()
                sprite.thumbnail(size, Image.Resampling.LANCZOS)
                bank[key] = ImageTk.PhotoImage(sprite)
        self.art_mode = tk.StringVar(value="文字棋盘")
        self.status = tk.StringVar(value="请选择录像或结果目录")
        self.hud = tk.StringVar(value="尚无画面")
        self.speed = tk.StringVar(value="1")
        self.jump_text = tk.StringVar(value="0")
        self.layer_vars = {name: tk.BooleanVar(value=True) for name in LAYERS}
        self.layer_vars["定位锚点"].set(False)
        self.selection = set()
        self.view_mode = tk.StringVar(value="因果融合")
        import getpass
        self.author = tk.StringVar(value=getpass.getuser())
        self.bundle = tk.StringVar(value=preferred_bundle())
        self.active_save = None
        self.debug = tk.BooleanVar(value=False)
        self.mode = tk.StringVar(value="低分与未知")
        self.filter_attribute = tk.StringVar(value=FIELDS["subject"])
        self.filter_status = tk.StringVar(value="")
        self.filter_plant = tk.StringVar(value="")
        self.make_ui()
        root.protocol("WM_DELETE_WINDOW", self.close)

    def button(self, parent, name, command):
        button = ttk.Button(parent, text=name, command=command)
        button.pack(side="left", padx=2, pady=2)
        return button

    def make_ui(self):
        top = ttk.Frame(self.root)
        top.pack(fill="x")
        self.button(top, "打开录像", self.open_media)
        self.button(top, "人工校准", self.start_calibration)
        self.button(top, "记录僵尸错例", self.record_detection_error)
        row = ttk.Frame(self.root)
        row.pack(fill="x")
        ttk.Label(row, textvariable=self.status).pack(side="left", padx=8)
        if self.plants:
            modes = {"植物棋盘（V16.2）": "V16.2", "僵尸检测（Z-M）": "Z-M"}
            if "Z-S" in self.zombie_modes:
                modes["僵尸对照（Z-S）"] = "Z-S"
            label = tk.StringVar(value=next(name for name, mode in modes.items() if mode == self.plant_model.get()))
            model = ttk.Combobox(row, textvariable=label, values=tuple(modes), state="readonly", width=21)
            model.pack(side="right")

            def switch_mode(_event):
                self.plant_model.set(modes[label.get()])
                self.switch_plant_model()

            model.bind("<<ComboboxSelected>>", switch_mode)
            cases = ttk.Combobox(row, values=[case.title for case in self.plants.cases],
                                 state="readonly", width=31)
            cases.pack(side="right", padx=4)
            cases.bind("<<ComboboxSelected>>", lambda _: self.open_plant_case(cases.current()))
            if self.plants.cases:
                cases.current(0)
            self.view_mode.set("原始单帧")
            for name in ("网格", "细节框", "上下文框"):
                self.layer_vars[name].set(True)
        ttk.Label(self.root, textvariable=self.hud).pack(fill="x", padx=5)
        metrics = ttk.Frame(self.root)
        metrics.pack(fill="x", padx=5)
        self.metrics = {}
        for name in ("阳光", "旗数", "进度", "草坪车"):
            value = self.metrics[name] = tk.StringVar(value=name + " —")
            ttk.Label(metrics, textvariable=value, padding=(7,3)).pack(side="left", fill="x", expand=True)
        self.add_time_controls(metrics)
        self.add_zombie_controls(metrics, show=False)
        self.deck = ttk.Frame(self.root)
        self.deck.pack(fill="x", padx=5)
        self.deck_labels = [ttk.Button(self.deck, command=lambda i=i: self.editor(CARD_TYPES, slot=i))
                            for i in range(1, 11)]
        panes = ttk.Panedwindow(self.root, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=5, pady=4)
        self.video = tk.Canvas(panes, background="#11161b", highlightthickness=0)
        self.board = tk.Canvas(panes, background="#223228", highlightthickness=0)
        panes.add(self.video, weight=3)
        panes.add(self.board, weight=2)
        self.video.bind("<Button-1>", self.video_click)
        self.board.bind("<Button-1>", self.select_result)
        ttk.Label(self.root, textvariable=self.detection_info, wraplength=1220, padding=(8, 2)).pack(fill="x")
        self.board.bind("<Configure>", lambda _: self.redraw())
        self.video.bind("<Configure>", lambda _: self.redraw())

        toggles = ttk.Frame(self.root)
        toggles.pack(fill="x", padx=5)
        for name, variable in self.layer_vars.items():
            ttk.Checkbutton(toggles, text=name, variable=variable, command=self.redraw).pack(side="left")
        icons = ttk.Combobox(toggles, textvariable=self.art_mode,
                             values=("文字棋盘",) if self.plants else ("文字棋盘", "完整图标"),
                             width=8, state="readonly")
        icons.pack(side="left")
        icons.bind("<<ComboboxSelected>>", lambda _: self.redraw())
        play = ttk.Frame(self.root)
        play.pack(fill="x")
        self.button(play, "播放", self.play)
        self.button(play, "暂停", self.pause)
        self.button(play, "后退一帧", lambda: self.step(-1))
        self.button(play, "前进一帧", lambda: self.step(1))
        ttk.Combobox(play, textvariable=self.speed, values=SPEEDS, width=5, state="readonly").pack(side="left")
        ttk.Entry(play, textvariable=self.jump_text, width=10).pack(side="left", padx=4)
        self.button(play, "跳转（秒）", self.jump)
        for key, name in (("plant", "植物"), ("ladder", "梯子"), ("card", "卡槽"), ("scene", "场景")):
            self.button(play, "下个" + name, lambda k=key: self.next_change(k))
        self.button(play, "下个异常", self.next_anomaly)
        self.timeline = ttk.Scale(self.root, from_=0, to=1)
        self.timeline.pack(fill="x", padx=8)
        self.timeline.bind("<ButtonRelease-1>", lambda _: self.jump_time(float(self.timeline.get())))
        tools = ttk.Frame(self.root)
        tools.pack(fill="x")
        self.button(tools, "检查格位", self.open_details)
        self.button(tools, "高级标注", self.edit_cell)
        self.button(tools, "撤销", lambda: self.undo_redo(False))
        self.button(tools, "重做", lambda: self.undo_redo(True))
        view_picker = ttk.Combobox(tools, textvariable=self.view_mode,
                                  values=("原始单帧", "人工结果") if self.plants else tuple(VIEWS),
                                  width=9, state="readonly")
        view_picker.pack(side="left")
        view_picker.bind("<<ComboboxSelected>>", lambda _: self.request(self.index))
        ttk.Combobox(tools, textvariable=self.mode, width=12, state="readonly",
            values=tuple(QUEUES)).pack(side="left")
        ttk.Combobox(tools, textvariable=self.filter_attribute, width=12, state="readonly",
            values=tuple(FIELDS[key] for key in CELL_TYPES)).pack(side="left")
        ttk.Combobox(tools, textvariable=self.filter_status, width=11, state="readonly",
            values=("", *STATUS_ZH.values())).pack(side="left")
        ttk.Combobox(tools, textvariable=self.filter_plant, width=10, state="readonly",
            values=("", "空", *(entry["zh"] for entry in REGISTRY.values()))).pack(side="left")
        self.button(tools, "生成检查队列", self.make_queue)
        self.button(tools, "上一条", lambda: self.queue_step(-1))
        self.button(tools, "下一条", lambda: self.queue_step(1))
        self.queue = tk.Listbox(self.root, height=4)
        self.queue.pack(fill="x", padx=5, pady=3)
        self.queue.bind("<Double-Button-1>", self.open_queue_item)
        for sequence, callback in (
            ("<space>", lambda: self.pause() if self.running else self.play()),
            ("<Left>", lambda: self.step(-1)), ("<Right>", lambda: self.step(1)),
            ("<Control-z>", lambda: self.undo_redo(False)), ("<Control-y>", lambda: self.undo_redo(True)),
            ("<Key-n>", lambda: self.queue_step(1)), ("<Key-p>", lambda: self.queue_step(-1)),
            ("<Return>", lambda: self.active_save() if self.active_save else None),
        ):
            self.root.bind_all(sequence, lambda event, fn=callback: self.keyboard(event, fn))

    @staticmethod
    def keyboard(event, callback):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox, tk.Text)) and event.keysym != "Return":
            return None
        callback()
        return "break"

    def queue_step(self, offset):
        if not self.queue.size():
            return
        selected = self.queue.curselection()
        index = (selected[0] + offset if selected else (0 if offset > 0 else self.queue.size()-1))
        index = min(self.queue.size()-1, max(0, index))
        self.queue.selection_clear(0, "end")
        self.queue.selection_set(index)
        self.queue.see(index)
        self.open_queue_item()

    def close(self):
        self.pause()
        if self.network:
            self.network.cancel()
        self.revision += 1
        self.worker.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def background(self, function, on_result, message):
        if self.job and not self.job.done():
            self.status.set("后台任务进行中")
            return False
        self.status.set(message)
        revision = self.revision
        self.job = self.worker.submit(function)
        job = self.job
        def poll():
            if revision != self.revision:
                return
            if not job.done():
                self.root.after(20, poll)
                return
            self.job = None
            try:
                on_result(job.result())
            except Exception as exc:
                self.pause()
                self.status.set(str(exc))
        self.root.after(10, poll)
        return True

    def open(self, source=None, dataset=None, at=0, *, predictions=None, review_queue=None, strategy_view=None,
             plant_calibration=None, sample_index=False):
        self.pause()
        def loaded(result):
            self.close_details()
            self.source, self.review, self.frames, media = result
            self.times = [row["video_time_us"] for row in self.frames]
            self.clock_directory = None
            self.zombie_rows = []
            self.battle_indices = [i for i, frame in enumerate(self.frames) if frame.get("scene_value") == "battle"]
            if self.review and self.review.scene_segments:
                self.bundle.set("V17.2" if self.review.strategy_candidate else "V17")
            try:
                self.read_clock()
            except (ValueError, OSError) as exc:
                messagebox.showerror("时钟核验", str(exc), parent=self.root)
            self.timeline.configure(to=max(.001, self.times[-1]/1e6))
            self.raw_image = self.calibration = self.selected = None
            self.zombie_version.set('V17')
            if self.review and self.review.strategy_candidate:
                self.zombie_version.set(strategy_view or 'V17.2')
                self.zombie_options['敌情汇总'].set(True)
            self.external_zombie_queue = review_queue
            if predictions:
                try:
                    self.load_part_predictions(predictions)
                except (ValueError, OSError, KeyError) as exc:
                    messagebox.showerror('V17.1 结果', str(exc), parent=self.root)
            self.calibration_path = None
            self.selection.clear()
            self.queue.delete(0, "end")
            title = self.review.source.get("title") if self.review else None
            if self.source is None:
                title = f"直接流取样证据 · {title}" if title else "直接流取样证据"
            self.root.title("PVZ-RL · " + (title or Path(self.source).name))
            start = self.battle_indices[0] if at == 0 and self.battle_only.get() and self.battle_indices else (
                bisect_left(self.times, at))
            self.request(start)
        def index():
            result = index_video(source, dataset, sample_at=at if sample_index else None)
            if self.plants and result[0]:
                known = next((case.calibration for case in self.plants.cases
                              if case.path == Path(result[0]).resolve()), None)
                self.plants.attach(result[0], result[2], plant_calibration or known)
            return result
        self.background(index, loaded, "正在读取来源、时间轴和识别结果")

    def open_plant_case(self, index):
        case = self.plants.cases[index]
        if self.source and Path(self.source).resolve() == case.path:
            self.jump_time(case.start_us/1e6)
        else:
            self.open(case.path, at=case.start_us, plant_calibration=case.calibration)

    def switch_plant_model(self):
        self.pause()
        self.clear_pending()
        if self.job is not None:
            self.root.after(40, self.switch_plant_model)
        else:
            self.request(self.index)

    @property
    def cell_review(self):
        return self.plants or self.review

    def open_media(self):
        if source := filedialog.askopenfilename(filetypes=[("录像","*.mp4 *.mkv *.avi *.mov *.webm"),("全部","*.*")]):
            self.open(source)

    def open_network(self):
        from .network import NetworkImport
        if self.network and self.network.window.winfo_exists():
            self.network.window.lift()
        else:
            self.network = NetworkImport(self)

    def open_dataset(self):
        if data := filedialog.askdirectory(initialdir="results/v16-video", title="选择含识别结果的目录"):
            self.open(dataset=data)

    def relink(self):
        if self.review and (source := filedialog.askopenfilename(title="选择当前结果对应的原始录像")):
            self.open(source, self.review.dataset.root)

    def jump(self):
        try:
            self.jump_time(float(self.jump_text.get()))
        except ValueError:
            self.status.set("请输入秒数，例如 12.450")

    def jump_time(self, target):
        self.pause()
        if self.times:
            self.request(bisect_left(self.times, round(target*1_000_000)))

    def pause(self):
        self.running = False
        self.play_generation += 1
        self.play_clock = None
        if self.play_id is not None:
            self.root.after_cancel(self.play_id)
            self.play_id = None

    def play(self):
        if self.frames and not self.running:
            if self.index == len(self.frames)-1:
                self.running = self.request(0, playback=True)
                return
            self.running = True
            self.schedule()

    def step(self, delta):
        self.pause()
        self.request(self.index+delta)

    def clock(self):
        speed = float(self.speed.get())
        if self.play_clock is None or self.play_clock[2] != speed:
            self.play_clock = (perf_counter(), self.times[self.index], speed)
        return self.play_clock

    def schedule(self):
        if not self.running:
            return
        if self.index+1 == len(self.times):
            self.pause()
            return
        origin, media, speed = self.clock()
        target = origin + (self.times[self.index+1]-media)/(speed*1_000_000)
        self.play_id = self.root.after(max(1, round((target-perf_counter())*1000)), self.play_tick)

    def play_tick(self):
        self.play_id = None
        if self.running:
            origin, media, speed = self.clock()
            elapsed = round((perf_counter()-origin)*speed*1_000_000)
            target = max(self.index+1,bisect_right(self.times,media+elapsed)-1)
            if not self.request(target, playback=True):
                self.play_id = self.root.after(20, self.play_tick)

    def request(self, index, *, playback=False):
        if not self.frames:
            return False
        index = min(len(self.frames)-1, max(0, index))
        if playback and self.battle_only.get() and self.battle_indices:
            i = bisect_left(self.battle_indices, index)
            if i == len(self.battle_indices):
                self.pause()
                return True
            if index != self.battle_indices[i]:
                index = self.battle_indices[i]
                self.play_clock = None
        frame = self.frames[index]
        generation = self.play_generation
        plant_model = self.plant_model.get() if self.plants and self.source else None
        override = self.calibration
        def loaded(result):
            if playback and generation != self.play_generation:
                return
            if index != self.index:
                self.clear_pending()
            image, view_state, self.zombie_rows = result
            self.detection = view_state if plant_model in self.zombie_modes else None
            self.detection_index.set(0)
            if plant_model in self.zombie_modes:
                view_state = None
            if plant_model:
                view_state = self.plants.accept(view_state, frame, view)
            self.raw_image, self.cache_view = image, view_state
            self.index = index
            self.timeline.set(frame["video_time_us"]/1e6)
            self.jump_text.set(f"{frame['video_time_us']/1e6:.3f}")
            self.redraw()
            status = f"PTS {frame['pts']}" if self.source else f"直接流取样证据 · PTS {frame['pts']}"
            if self.detection is not None:
                result = self.detection
                status += f" · {plant_model} · {len(result['hits'])} 个检测 · {result['duration']*1000:.0f} ms"
            elif plant_model:
                result = self.plants.result
                if result is None:
                    status += " · 未定位泳池，请使用人工校准"
                else:
                    model = (f"{plant_model} 第 {result['epoch']} 轮" if plant_model != "V16.2"
                             else "V16.2 空间模型")
                    status += f" · {model} · {result['digest'][:12]} · {result['duration']*1000:.0f} ms"
            self.status.set(status)
            if self.running and self.play_id is None:
                self.schedule()
        view = VIEWS[self.view_mode.get()]

        def fetch_frame():
            if plant_model in self.zombie_modes:
                from .model_review import normalize
                from .review_assets import ROOT, published

                image, _ = fetch(self.source, frame, None)
                path = published(plant_model)
                external = ROOT / "models/private" / f"{plant_model.lower()}.pt"
                if path is None and external.is_file():
                    path = external
                if path is None:
                    raise FileNotFoundError(f"请将可信的 {plant_model} 最佳权重放在 {external.relative_to(ROOT)}。")
                canonical = normalize(image)
                key = self.plants.source["sha256"], frame["pts"], frame["video_time_us"]
                results, errors = self.detection_models.run(key, canonical, {plant_model: (path, True)})
                if plant_model in errors:
                    raise ValueError(errors[plant_model])
                return image, results[plant_model] | {"image": canonical}, []
            if plant_model:
                image, _ = fetch(self.source, frame, None)
                return image, self.plants.predict(image, frame, plant_model, override), []
            image, state = fetch(self.source, frame, self.review, view)
            zombies = self.review.zombie_tracks(frame, view == "manual") if self.review and frame.get('episode_id') else []
            return image, state, zombies

        return self.background(fetch_frame, loaded, "正在定位原始帧")

    def next_change(self, key):
        if self.review and self.times:
            times = self.review.changes[key]
            index = bisect_right(times, self.times[self.index])
            if index < len(times):
                self.jump_time(times[index]/1e6)
            else:
                self.status.set("已经到达该类变化的末尾")

    def next_anomaly(self):
        if not self.review or not self.times:
            return
        current = self.times[self.index]
        def search():
            for frame in self.review.frames[bisect_right(self.review.times, current):]:
                if frame["corrupt"] or frame["scene_change"]:
                    return frame["video_time_us"]
                if frame["recognition"] == "full":
                    _, board, _, _ = self.review.board(frame)
                    if any(not row["subject"]["valid"] for row in board.values()):
                        return frame["video_time_us"]
            return None
        self.background(search, lambda t: self.jump_time(t/1e6) if t is not None else
                        self.status.set("后续未找到异常"), "正在查找异常")

    def display_board(self, cells, width, height):
        xstep, ystep = width / 9, height / 6
        shown = self.layer_vars
        if self.plants:
            from .plant_review import cob_labels
            pairs = cob_labels(cells)
        for r in range(1, 7):
            for c in range(1, 10):
                x, y = (c - 1) * xstep, (r - 1) * ystep
                cell = cells.get((r, c), {})
                subject = cell.get("subject") or field()
                occluded = subject.get("occluded") or subject["status"] == "occluded"
                background = "#294958" if r in (3, 4) else "#365842"
                if not subject["valid"] and shown["遮挡与未知"].get():
                    background = "#665149" if occluded else "#4e5151"
                border = "#f5cc80" if (r, c) in self.selection else "#6f8c79" if shown["网格"].get() else background
                self.board.create_rectangle(x, y, x + xstep, y + ystep, fill=background, outline=border,
                                            tags=("cell_background",))

                def sprite(kind, layer):
                    pixels = self.sprite_pixels.get(kind)
                    if self.art_mode.get() != "完整图标" or pixels is None or not shown[layer].get():
                        return
                    scale = round(min(xstep/94, ystep/101, 1), 2)
                    if scale < .22:
                        return
                    if len(self.scaled_icons) > 350:
                        self.scaled_icons.clear()
                    key = kind, scale
                    icon = self.scaled_icons.get(key)
                    if icon is None:
                        image = pixels.resize((max(1, round(pixels.width*scale)), max(1, round(pixels.height*scale))),
                                              Image.Resampling.LANCZOS)
                        icon = self.scaled_icons[key] = ImageTk.PhotoImage(image)
                    px, py = self.icon_anchors.get(kind, (pixels.width*.34, pixels.height*.60))
                    self.board.create_image(x+xstep/2-px*scale, y+ystep*.55-py*scale, image=icon, anchor="nw")

                label = display(subject["value"]) if shown["植物名"].get() else ""
                supporting, top_status, unknown = [], [], []
                if cell:
                    sprite(cell["base"]["value"], "底座")
                    if subject["value"] != 47 or not cell["cob_entity_id"]["valid"]:
                        sprite(subject["value"], "主体")
                    elif cell["cob_side"]["value"] == "left":
                        sprite(47, "玉米炮")
                    sprite(cell["protection"]["value"], "南瓜")
                    if cell["ladder"]["value"]:
                        sprite("ladder", "梯子")
                    special = cell["special"]["value"]
                    if special in SPECIALS.get(subject["value"], ()) and shown["专属状态"].get():
                        top_status.append(value_name("special", special))
                    if self.art_mode.get() == "文字棋盘":
                        for field_name, layer in (("base", "底座"), ("protection", "南瓜")):
                            kind = cell[field_name]["value"]
                            if kind in REGISTRY and shown[layer].get():
                                supporting.append(display(kind))
                        if cell["ladder"]["value"] and shown["梯子"].get():
                            supporting.append("梯")
                        side = cell["cob_side"]["value"]
                        if shown["玉米炮"].get() and subject["value"] == 47 and side in ("left", "right"):
                            label = ("玉米炮 · 左" if side == "left" else "玉米炮 · 右") if shown["植物名"].get() else ""
                        if self.plants:
                            if (r, c) in pairs and shown["玉米炮"].get():
                                side_label = pairs[r, c]
                                if "未配对" in side_label or side is None or side == "none":
                                    top_status.append("炮未配对" if side in ("left", "right") else "炮侧别未知")
                            if cell["sleep"]["valid"] and cell["sleep"]["value"] and "睡眠" not in top_status:
                                top_status.append("睡眠")
                            if shown["遮挡与未知"].get():
                                unknown.extend(short+"?" for field_name, layer, short in (
                                    ("base", "底座", "底"), ("protection", "南瓜", "瓜"), ("ladder", "梯子", "梯"))
                                    if shown[layer].get() and cell[field_name]["status"] in ("unknown", "occluded"))
                    if occluded and shown["遮挡与未知"].get():
                        top_status.insert(0, "遮挡")
                        if not subject["valid"]:
                            label = ""
                    if subject["status"] == "inferred":
                        top_status.append("沿用")
                    if "review_layers" in cell:
                        supporting = cell["review_layers"]
                        top_status = [cell["review_state"]] if cell["review_state"] else []
                text_mode = self.art_mode.get() == "文字棋盘"
                if label and (shown["主体"].get() or subject["value"] == 47):
                    self.board.create_text(x+xstep/2, y+ystep*(.48 if text_mode else .82), text=label,
                                           fill="white", width=max(10, xstep-6), font=("Microsoft YaHei", 9))
                if supporting:
                    self.board.create_text(x+xstep/2, y+ystep*(.70 if unknown else .76), text=" · ".join(supporting),
                        fill="#d5e7c9", width=max(10, xstep-6), font=("Microsoft YaHei", 8 if self.plants else 7))
                if unknown:
                    self.board.create_text(x+xstep/2, y+ystep*.88, text=" ".join(unknown),
                                           fill="#f0cf81", font=("Microsoft YaHei", 8))
                if top_status:
                    self.board.create_text(x+xstep/2, y+ystep*.19, text=" · ".join(top_status),
                        fill="#f0cf81", width=max(10, xstep-6), font=("Microsoft YaHei", 7))
        self.board.tag_lower("cell_background")

    def select_result(self, event):
        if self.detection is None:
            return self.select_cell(event)
        x, y, width, height = self.detection_bounds
        px, py = (event.x - x) * 800 / width, (event.y - y) * 600 / height
        hits = [(n, hit) for n, hit in enumerate(self.detection["hits"], 1)
                if hit.box[0] <= px <= hit.box[2] and hit.box[1] <= py <= hit.box[3]]
        if hits:
            old = self.detection_index.get()
            numbers = [n for n, _ in hits]
            self.detection_index.set(numbers[(numbers.index(old) + 1) % len(numbers)] if old in numbers else numbers[0])
        else:
            self.detection_index.set(0)
        self.redraw()

    def record_detection_error(self):
        from datetime import datetime, timezone
        from .model_review import write_review_note

        result = self.detection
        if result is None:
            return
        message = simpledialog.askstring("僵尸错例", "填写类别、位置或漏检说明", parent=self.root)
        if not message:
            return
        n = self.detection_index.get()
        hit = result["hits"][n - 1] if n else None
        frame = self.frames[self.index]
        write_review_note(dict(created_at=datetime.now(timezone.utc).isoformat(), model=self.plant_model.get(),
                               sha256=result["digest"], source_sha256=self.plants.source["sha256"],
                               pts=frame["pts"], time_us=frame["video_time_us"], note=message,
                               category=hit.category if hit else None, box=list(hit.box) if hit else None))
        self.status.set("已保存僵尸错例")

    def draw_detection(self):
        from .review_overlay import overlay, title

        result = self.detection
        w, h = self.board.winfo_width(), self.board.winfo_height()
        scale = max(1 / 800, min(w / 800, h / 600))
        size = max(1, int(800 * scale)), max(1, int(600 * scale))
        n = self.detection_index.get()
        image = Image.fromarray(result["image"][..., ::-1])
        picture = overlay(image, enumerate(result["hits"], 1), size=size, selected=n, low_score=.5)
        self.detection_photo = ImageTk.PhotoImage(picture)
        x, y = (w - size[0]) // 2, (h - size[1]) // 2
        self.detection_bounds = x, y, *size
        self.board.create_image(x, y, image=self.detection_photo, anchor="nw")
        if n:
            hit = result["hits"][n - 1]
            lane = f"第 {hit.lane} 行" if hit.lane else "行未知"
            reliability = " · 低分" if hit.score < .5 else ""
            text = f"#{n} {title(hit.category)} · {lane} · {hit.score:.2f}{reliability} · 框 {tuple(round(v) for v in hit.box)}"
            if hit.observable is not None:
                text += f" · 类别可辨 {hit.observable:.2f}"
            if hit.visibility is not None:
                text += f" · 可见比例 {hit.visibility:.2f}"
        else:
            text = f"{len(result['hits'])} 个检测 · 点击右图检测框查看详情，虚线框表示低分"
        self.detection_info.set(text)

    def redraw(self):
        if not self.frames or self.raw_image is None:
            return
        obs, cells, cards, cal = self.cache_view
        self.video.delete("all")
        self.board.delete("all")
        image = Image.fromarray(self.raw_image[..., ::-1])
        w,h = self.video.winfo_width(), self.video.winfo_height()
        image.thumbnail((max(1,w),max(1,h)))
        self.display_offset = ((w-image.width)//2,(h-image.height)//2)
        self.display_scale = (self.raw_image.shape[1]/image.width, self.raw_image.shape[0]/image.height)
        self.photo = ImageTk.PhotoImage(image)
        self.video.create_image(*self.display_offset,image=self.photo,anchor="nw")
        if self.detection is not None:
            self.draw_detection()
            self.hud.set(f"PTS {self.frames[self.index]['pts']} · {self.times[self.index]/1e6:.3f} 秒")
            return
        self.detection_info.set("")
        if not self.plants and self.zombie_version.get() == 'V17.1' and self.zombie_options['候选植物融合'].get():
            candidate = self.part_frame() or {}
            cells = {cell:dict(fields) for cell,fields in cells.items()}
            for entry in candidate.get('plant_fusion_candidates', ()):
                location = entry['row'],entry['col']
                if location in cells:
                    cells[location][entry['layer']] = entry['field']
        self.display_board(cells,self.board.winfo_width(),self.board.winfo_height())
        self.draw_zombies()
        now = self.times[self.index]
        pieces = [timing_line(now, self.clock_context(now), self.time_mode.get()),
                  f"帧 {self.frames[self.index]['frame_id']}"]
        if self.plants:
            if obs:
                pieces.append("人工结果" if self.view_mode.get() == "人工结果" else "原始单帧")
                pieces.append(f"主体未知 {sum(not cell['subject']['valid'] for cell in cells.values())}/54")
            else:
                pieces.append("当前帧无棋盘校准")
        elif obs:
            def v(key):
                value = obs[key]
                if value["valid"]:
                    label = value_name(key, value["value"])
                    return label + ("（沿用）" if value["status"] == "inferred" else "")
                old = value.get("last_reliable_us")
                if old is not None:
                    return f"未知（{old/1e6:.3f}s 为 {value_name(key, value['last_reliable_value'])}）"
                return "未知"
            pieces.append(TERMS.get(obs["phase"]["value"], "阶段未知"))
            self.metrics["阳光"].set(f"阳光 {v('sun')}" if self.layer_vars["阳光"].get() else "")
            self.metrics["旗数"].set(f"旗数 {v('flags')}")
            self.metrics["进度"].set(f"进度 {v('progress')}")
            self.metrics["草坪车"].set("草坪车 " + "/".join(MOWER_NAMES.get(item["value"], "未知") for item in obs["mowers"]))
            pieces.append(f"炮 {len({cell['cob_entity_id']['value'] for cell in cells.values() if cell['cob_entity_id']['valid']})}")
            pieces.append(f"梯 {sum(cell['ladder']['value'] is True for cell in cells.values())}")
            pieces.append(f"未知格 {54-sum(cell['subject']['valid'] for cell in cells.values())}")
            method = "全量" if obs["kind"] == "full" else "局部精细"
            pieces.append(f"{method}观测 {obs['video_time_us']/1e6:.3f}s（差 {(now-obs['video_time_us'])/1e6:.3f}s）")
        else:
            pieces.append("当前帧所在片段无完整观测")
            for name, variable in self.metrics.items():
                variable.set(name + " —")
        self.hud.set(" | ".join(pieces))
        active = self.calibration or cal
        if active:
            if self.review and not self.plants and self.layer_vars["遮挡框"].get():
                for item in self.review.interference(self.frames[self.index], obs):
                    self.draw_box(active, item["standard_rect"], "#f36f9b")
            for r in range(1, 7):
                for c in range(1, 10):
                    if self.layer_vars["网格"].get():
                        self.draw_box(active, logical_rect(active, r, c), "#b7dd73")
                    if self.layer_vars["定位锚点"].get():
                        ax, ay = plant_anchor(active, r, c)
                        self.draw_box(active, (ax-3, ay-3, ax+3, ay+3), "#f5db5a")
            if self.selected:
                detail, context = scale_rects(active, *self.selected)
                if self.cell_review and not self.cell_review.dual_scale:
                    detail = active.cell_rect(*self.selected)
                    context = None
                for layer, rect, color in (("细节框", detail, "#66e3eb"), ("上下文框", context, "#ffa56a")):
                    if rect and self.layer_vars[layer].get():
                        self.draw_box(active, rect, color)
        self.render_deck(cards)
        self.inspect()

    def draw_box(self, cal, rect, color):
        sx, sy = self.display_scale
        dx, dy = self.display_offset
        x1, y1, x2, y2 = cal.raw_rect(rect)
        self.video.create_rectangle(dx+x1/sx, dy+y1/sy, dx+x2/sx, dy+y2/sy, outline=color)

    def render_deck(self, cards):
        for slot, button in enumerate(self.deck_labels, 1):
            card = cards.get(slot)
            if not card or not self.layer_vars["卡槽"].get():
                button.pack_forget()
                continue
            if not button.winfo_manager():
                button.pack(side="left", fill="x", expand=True)
            value = card["plant"]["value"]
            ratio = card["cooldown_ratio"]["value"]
            bar = "冷却比例未知" if ratio is None else ("█"*round(ratio*8)+"░"*(8-round(ratio*8))+f" {ratio:.0%}")
            cost = card["cost"]["value"]
            price_source = {"vanilla_rule_cost": "规则", "last_observation": "沿用"}.get(card["cost"]["method"], "画面")
            price = "未知" if cost is None else f"{cost}（{price_source}）"
            availability = "可用" if card["available"]["value"] is True else value_name(
                "unavailable_reason", card["unavailable_reason"]["value"])
            button.configure(image=self.icons.get(value, ""), compound="left", text=f"{slot}  {display(value)}\n费用 {price}  {availability}\n{bar}")

    def select_cell(self, event):
        row = min(6, 1+event.y*6//max(1,self.board.winfo_height()))
        col = min(9, 1+event.x*9//max(1,self.board.winfo_width()))
        self.selected = row,col
        if event.state & 0x0004:
            self.selection.symmetric_difference_update({self.selected})
        else:
            self.selection = {self.selected}
        self.clear_pending()
        self.open_details()
        self.redraw()

    def undo_redo(self, redo):
        if self.cell_review and self.author.get().strip():
            path = self.cell_review.toggle(self.author.get().strip(), redo)
            self.status.set("已更新人工标签" if path else "没有可撤销或重做的标注")
            if path and self.view_mode.get() == "人工结果":
                self.request(self.index)

    def edit_cell(self):
        if self.selected:
            self.editor({k: v for k, v in CELL_TYPES.items() if k != "transient_objects"}, *self.selected)
        else:
            self.status.set("请先选择一个格位")

    def edit_hud(self):
        self.editor({name:HUD_TYPES[name] for name in ("sun","flags")})

    def edit_card(self):
        if not self.review:
            return
        if (slot := simpledialog.askinteger("卡片","卡槽编号",minvalue=1,maxvalue=10,parent=self.root)) is not None:
            self.editor(CARD_TYPES, slot=slot)

    def editor(self, field_types, row=None, col=None, slot=None, preset=None, confirm_all=False):
        review = self.cell_review
        if not review or not self.frames or (self.plants and not row):
            self.status.set("当前没有可核验的预测记录")
            return
        self.pause()
        frame = self.frames[self.index]
        if not self.plants and not frame.get("episode_id"):
            return
        obs, cells, cards, cal = review.board(frame, "manual" if self.plants else "causal")
        if not obs:
            self.status.set("当前片段尚无观测")
            return
        raw_obs, raw_cells, raw_cards, _ = review.board(frame, "raw")
        positions = sorted(self.selection or {(row, col)}) if row else []
        items = {FIELDS[key]: key for key in field_types}
        win = tk.Toplevel(self.root)
        win.title("保存人工核验")
        name = tk.StringVar(value=next(iter(items)))
        value = tk.StringVar()
        status = tk.StringVar(value="直接观测")
        visible = tk.StringVar(value="未核实")
        search = tk.StringVar()
        notes = tk.StringVar()
        stamp = frame["video_time_us"]/1e6
        start, end = tk.StringVar(value=str(stamp)), tk.StringVar(value=str(stamp))
        info = tk.StringVar()
        chosen = {}
        widgets = {}
        labels = (("属性",name,tuple(items)), ("中文名／拼音／简称",search,None), ("修正值",value,()),
                  ("状态",status,("直接观测","遮挡","未知","不适用")),
                  ("训练可见性",visible,("未核实","可见","部分遮挡","完全遮挡")),
                  ("起始秒",start,None),("结束秒",end,None),("标注人",self.author,None))
        ttk.Label(win,textvariable=info).grid(row=0,columnspan=2,sticky="w",padx=5,pady=4)
        for index, (label,var,options) in enumerate(labels,1):
            ttk.Label(win,text=label).grid(row=index,column=0,sticky="w",padx=5)
            widget = ttk.Combobox(win,textvariable=var,values=options,
                                  state="normal" if label == "修正值" else "readonly") if options is not None else ttk.Entry(win,textvariable=var)
            widget.grid(row=index,column=1,sticky="ew",padx=5,pady=3)
            widgets[label] = widget

        def predictions(pos, raw=False):
            if row:
                return (raw_cells if raw else cells).get(pos, {})
            if slot:
                return (raw_cards if raw else cards).get(slot, {})
            return (raw_obs if raw else obs) or {}

        def refresh(*_, reset=False):
            key = items[name.get()]
            values = predictions((row,col))
            pred = values.get(key) or field()
            options = choices(key, (values.get("subject") or {}).get("value"), search.get())
            chosen.clear()
            chosen.update(options)
            widgets["修正值"].configure(values=tuple(chosen))
            actual, state = preset if preset and reset else (pred["value"], pred["status"])
            if reset:
                value.set(value_name(key, actual) if actual is not None else "")
                status.set(STATUS_ZH.get(state, "直接观测") if state in ("occluded", "unknown", "not_applicable") else "直接观测")
                if preset and preset[1] == "occluded":
                    visible.set("完全遮挡")
            score = "—" if pred["score"] is None else f"{pred['score']:.3f}"
            info.set(f"当前 {value_name(key, pred['value'])} · 分数 {score} · {len(positions) or 1} 项")

        name.trace_add("write", lambda *_: refresh(reset=True))
        search.trace_add("write", refresh)
        refresh(reset=True)

        def suggest():
            lo, hi = review.suggest(frame, positions, items[name.get()])
            if lo == hi:
                info.set("缺少连续观测证据，当前建议仅标注当前帧")
            start.set(f"{lo/1e6:.6f}")
            end.set(f"{hi/1e6:.6f}")

        def close():
            self.active_save = None
            win.destroy()

        def save(confirmed=False):
            try:
                key = items[name.get()]
                state = {zh: en for en, zh in STATUS_ZH.items()}[status.get()]
                edits = []
                for pos in positions or [(None,None)]:
                    values = predictions(pos)
                    original = predictions(pos, raw=True)
                    for attr in field_types if confirmed and confirm_all else (key,):
                        pred = values.get(attr) or field()
                        evidence = original.get(attr) or pred
                        if confirmed:
                            if not pred["valid"]:
                                continue
                            actual = pred["value"]
                        elif state != "observed":
                            actual = None
                        elif value.get() in chosen:
                            actual = chosen[value.get()]
                        elif preset and key == attr and value.get() == value_name(attr, preset[0]):
                            actual = preset[0]
                        elif attr in ("sun", "flags", "cost"):
                            actual = int(value.get())
                        elif attr in ("cooldown_ratio", "cooldown_seconds", "progress"):
                            actual = float(value.get().strip("%")) / (100 if value.get().endswith("%") else 1)
                            if actual < 0 or attr != "cooldown_seconds" and actual > 1:
                                raise ValueError("完成比例请输入 0–1 或百分比")
                        else:
                            raise ValueError("请选择有效的修正值")
                        edits.append((attr, evidence, actual, "observed" if confirmed else state, *pos, slot, confirmed))
                kind = {"可见":"clear", "部分遮挡":"partial", "完全遮挡":"heavy"}.get(visible.get())
                lo, hi = round(float(start.get())*1e6), round(float(end.get())*1e6)
                if lo != hi and not messagebox.askyesno("确认连续区间", f"应用至 {lo/1e6:.3f}–{hi/1e6:.3f} 秒？", parent=win):
                    return
                path = review.save_batch(obs, edits, lo, hi, self.author.get(), at=frame, cal=cal, visibility=kind,
                                              notes=notes.get().strip() or None)
                from pyarrow.parquet import ParquetFile
                if ParquetFile(path).metadata.num_rows != len(edits):
                    raise OSError("标签回读行数与保存内容不一致")
                close()
                self.status.set("人工标签已保存并回读" + (" · 可见性待确认" if kind is None else
                                " · 完全遮挡" if kind == "heavy" else " · 已登记训练可见性"))
                if self.plants:
                    self.view_mode.set("人工结果")
                if self.view_mode.get() == "人工结果":
                    self.request(self.index)
            except (ValueError, OSError) as exc:
                messagebox.showerror("保存失败",str(exc),parent=win)

        ttk.Button(win,text="建议同状态区间",command=suggest).grid(row=9,column=0,pady=5)
        ttk.Button(win,text="仅当前帧",command=lambda:(start.set(str(stamp)),end.set(str(stamp)))).grid(row=9,column=1,pady=5)
        if row or slot:
            icons = ttk.Frame(win)
            icons.grid(row=11,columnspan=2)
            # Direct candidate selection uses the same stable registry as search.
            for candidate in ((predictions((row,col)).get(items[name.get()]) or {}).get("candidates") or ()):
                try:
                    plant = int(candidate["class_id"])
                except ValueError:
                    continue
                title = value_name(items[name.get()], plant)
                ttk.Button(icons, text=title, image=self.icons.get(plant, ""), compound="top",
                           command=lambda title=title:value.set(title)).pack(side="left")
        ttk.Button(win,text="保存修改",command=save).grid(row=10,column=0,pady=5)
        ttk.Button(win,text="确认正确",command=lambda: save(True)).grid(row=10,column=1,pady=5)
        ttk.Label(win, text="备注").grid(row=12, column=0, padx=5, sticky="w")
        ttk.Entry(win, textvariable=notes).grid(row=12, column=1, padx=5, pady=3, sticky="ew")
        self.active_save = lambda: save(confirm_all)
        win.protocol("WM_DELETE_WINDOW", close)

    def make_queue(self):
        if not self.review:
            return
        mode = QUEUES[self.mode.get()]
        plant = next((i for i,e in REGISTRY.items() if e["zh"] == self.filter_plant.get()),None)
        if self.filter_plant.get() == "空":
            plant = -1
        attribute = next(k for k in CELL_TYPES if FIELDS[k] == self.filter_attribute.get())
        status = next((k for k,v in STATUS_ZH.items() if v == self.filter_status.get()), None)
        def install(items):
            self.queue_items = items
            self.queue.delete(0,"end")
            for item in items:
                self.queue.insert("end",f"{item['video_time_us']/1e6:.3f}s  {item.get('row','')},{item.get('col','')} {item['reason']}")
            self.status.set(f"排队 {len(items)} 项")
        self.background(lambda: sample_candidates(self.review,mode,60,attribute=attribute,status=status,plant=plant),
                        install,"正在创建检查队列")

    def open_queue_item(self, _event=None):
        if selected := self.queue.curselection():
            item = self.queue_items[selected[0]]
            if item.get("row"):
                self.selected = item["row"],item["col"]
                self.selection = {self.selected}
            self.jump_time(item["video_time_us"]/1e6)

    def start_calibration(self):
        if self.raw_image is not None:
            self.pause()
            self.tool_points = []
            self.status.set("在原始画面中依次点击游戏区域左上角和右下角")

    def video_click(self, event):
        if self.tool_points is None:
            self.click_zombie(event)
            return
        if self.raw_image is None:
            return
        offset = self.display_offset
        scale = self.display_scale
        self.tool_points.append(((event.x-offset[0])*scale[0],(event.y-offset[1])*scale[1]))
        if len(self.tool_points) != 2:
            return
        rect = (*self.tool_points[0], *self.tool_points[1])
        self.tool_points = None
        try:
            x = simpledialog.askstring("棋盘锚点","标准坐标列中心（9 个，用逗号分隔）",initialvalue=",".join(map(str,X)),parent=self.root)
            y = simpledialog.askstring("棋盘锚点","标准坐标行中心（6 个，用逗号分隔）",initialvalue=",".join(map(str,Y)),parent=self.root)
            if x is None or y is None:
                return
            cal = Calibration(rect,tuple(map(float,x.split(","))),tuple(map(float,y.split(","))))
            start = simpledialog.askfloat("校准范围","起始秒",initialvalue=0,minvalue=0,parent=self.root)
            end = simpledialog.askfloat("校准范围","结束秒（0 表示到片段末尾）",initialvalue=0,minvalue=0,parent=self.root)
            if start is None or end is None or end and end <= start:
                return
            path = filedialog.asksaveasfilename(defaultextension=".json",initialfile="calibration.json")
            if path:
                path = Path(path)
                items = read_json(path) if path.exists() else []
                items = [items] if isinstance(items,dict) else items
                items.append(dict(cal.data(),start_us=round(start*1e6),end_us=round(end*1e6) if end else None))
                atomic_json(path,items)
                self.calibration = cal
                self.calibration_path = path
                if self.plants:
                    self.request(self.index)
                else:
                    self.redraw()
                self.status.set(f"校准已保存 {path}")
        except (OSError,ValueError) as exc:
            self.status.set(str(exc))

    def open_catalog(self, *, evidence=False):
        entries = self.catalog(include_samples=evidence)
        if evidence:
            entries = [item for item in entries if self.sampled_dataset(item)]
        window = tk.Toplevel(self.root)
        window.title("网络取样证据" if evidence else "选择验收录像")
        for item in entries:
            def use(entry=item):
                window.destroy()
                self.open(dataset=Path(entry["dataset"]))
            ttk.Button(window, text=item["title"], command=use).pack(fill="x", padx=8, pady=3)
        if not evidence:
            catalog = Path('results/v17.1/human-review-171301/catalog.json')
            if catalog.is_file():
                def show_regions():
                    window.destroy()
                    review_window = tk.Toplevel(self.root)
                    review_window.title('V17.1 原录像核验队列')
                    for item in read_json(catalog)['sources']:
                        def open_review(entry=item):
                            review_window.destroy()
                            self.open(dataset=Path(entry['dataset']),review_queue=catalog.parent/entry['queue'])
                        title = f"{item['source_id']} · {item['frames']} 张 · {item['sequences']} 段"
                        ttk.Button(review_window,text=title,command=open_review).pack(fill='x',padx=8,pady=3)
                ttk.Button(window,text='V17.1 原录像核验队列',command=show_regions).pack(fill='x',padx=8,pady=3)
            def show_evidence():
                window.destroy()
                self.open_catalog(evidence=True)
            ttk.Button(window, text="查看网络取样证据", command=show_evidence).pack(fill="x", padx=8, pady=8)

    @staticmethod
    def sampled_dataset(item):
        return (Path(item["dataset"]) / "stream-evidence").is_dir()

    @staticmethod
    def catalog(*, include_samples=False):
        root = Path("results/v16-video")
        v17 = Path("results/v17-video/catalog.json")
        entries = read_json(v17) if v17.is_file() else []
        for catalog in sorted(root.glob("v16.*/catalog.json"), reverse=True):
            entries.extend(read_json(catalog))
        from .network import RESULTS
        for quality in sorted(RESULTS.glob("*/quality.json"), reverse=True):
            report = read_json(quality)
            if report["counters"].get("decoded"):
                entries.append(dict(title=report["source"].get("title") or quality.parent.name, dataset=str(quality.parent)))
        return entries if include_samples else [item for item in entries if not Studio.sampled_dataset(item)]

    def compare(self):
        if not self.review:
            return
        here = self.review.dataset.root.resolve()
        compared = {}
        for entry in self.catalog(include_samples=True):
            pairs = {label: Path(entry[key]).resolve() for label, key in
                     (("V16", "baseline"), ("V16.1", "previous"),
                      (entry.get("bundle", "V16.2"), "dataset"), ("V17 640", "size_640"),
                      ("V17 416 对照", "size_416")) if entry.get(key)}
            if here in pairs.values():
                if "previous" not in entry and Path(entry["dataset"]).parent.parent.name.startswith("v16.1"):
                    pairs["V16.1"] = pairs.pop("V16.2")
                for label, path in pairs.items():
                    if path != here:
                        compared.setdefault(label, path)

        def open_pair(path):
            self.open(self.source, path, self.times[self.index])

        def browse():
            directory = filedialog.askdirectory(title="选择同一录像的另一模型结果")
            if directory:
                open_pair(Path(directory))

        if not compared:
            browse()
            return
        window = tk.Toplevel(self.root)
        window.title("同一录像的模型结果")
        for label, directory in sorted(compared.items()):
            def select(path=directory):
                window.destroy()
                open_pair(path)
            ttk.Button(window, text=label, command=select).pack(fill="x", padx=8, pady=3)
        ttk.Button(window, text="选择其他目录", command=lambda: (window.destroy(), browse())).pack(fill="x", padx=8, pady=3)

    def export_labels(self):
        if not self.review:
            return
        from uuid import uuid4
        from ..review.export_samples import export_samples
        directory = filedialog.askdirectory(title="选择视觉训练数据父目录")
        if directory:
            target = Path(directory) / ("labels-"+uuid4().hex[:10])
            self.pause()
            self.background(lambda: export_samples(self.review, target),
                            lambda report: self.status.set(f"已导出 {report['target_cells']} 个有效目标格位" +
                                (" · " + report["empty_reason"] if report.get("empty_reason") else "")),
                            "正在验证可见性和导出训练样本")

    def fine_tune(self):
        parent = filedialog.askdirectory(title="选择新增人工标签导出目录")
        if not parent:
            return
        initial = filedialog.askopenfilename(title="选择空间模型 best.pt", filetypes=[("检查点", "*.pt")])
        if not initial:
            return
        validation = filedialog.askdirectory(title="选择独立验证数据目录")
        if not validation:
            return
        from uuid import uuid4
        target = Path("checkpoints")/("v16.2-finetune-"+uuid4().hex[:10])
        parameters = [sys.executable, "-X", "utf8", "-u", "-m", "video_data.tools.train_spatial",
            "--dataset", "build/v16/splits-01/train", "build/v16.1/dense-train-01",
            "--validation", validation, "--human", parent, "--fine-tune", initial, "--output", str(target)]
        hard = Path("build/v16.2/pressure-boards-16162001")
        if (hard/"truth.jsonl").is_file():
            parameters.extend(("--hard", str(hard)))
        if getattr(self, "training", None) and self.training.poll() is None:
            self.status.set("已有视觉微调任务正在执行")
            return
        log = target.with_suffix(".log")
        with log.open("x",encoding="utf8") as stream:
            self.training = subprocess.Popen(parameters, stdout=stream, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)

        def poll():
            status = self.training.poll()
            report = target/"training.json"
            if status is None:
                history = read_json(report) if report.exists() else {}
                count = len(history.get("log", []))
                self.status.set(f"视觉微调已完成 {count} 轮 · {target.name}")
                self.root.after(3000, poll)
            elif status:
                self.status.set(f"视觉微调失败，请查看 {log}")
            else:
                self.status.set(f"视觉微调已完成，候选结果位于 {target}")

        poll()

    def extract(self):
        if not self.source:
            return
        base = filedialog.askdirectory(title="选择分析结果父目录")
        if not base:
            return
        from uuid import uuid4
        target = Path(base)/("v16.2-"+uuid4().hex[:10])
        bundle = self.bundle.get()
        cal = getattr(self, "calibration_path", None)
        source = self.source
        def process():
            command = [sys.executable,"-X","utf8","-m","video_data.extract","--input",source,"--output",str(target)]
            command.extend(model_args(bundle))
            if cal:
                command.extend(("--calibration", str(cal)))
            out = subprocess.run(command, capture_output=True,text=True,encoding="utf-8",errors="replace",
                                 creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
            if out.returncode:
                raise RuntimeError(out.stderr.strip().splitlines()[-1])
            return target
        self.pause()
        self.background(process,lambda path:self.open(source,path),"正在后台解码并识别")

    def overlay(self):
        if not self.review or not self.source:
            return
        target = filedialog.asksaveasfilename(defaultextension=".mp4",initialfile="overlay.mp4")
        if not target:
            return
        start = simpledialog.askfloat("导出范围","起始秒",initialvalue=0,minvalue=0,parent=self.root)
        end = simpledialog.askfloat("导出范围","结束秒（0 表示文件末尾）",initialvalue=0,minvalue=0,parent=self.root)
        if start is None or end is None:
            return
        from ..export_overlay import export
        mode = VIEWS[self.view_mode.get()]
        self.pause()
        self.background(lambda:export(self.review.dataset.root,self.source,target,round(start*1e6),
                                      round(end*1e6) if end else None, mode),
                        lambda path:self.status.set(f"导出成功 {path}"),"正在后台导出叠加视频")
