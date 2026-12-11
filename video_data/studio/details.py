"""Cell evidence and one-field confirmation in the video workbench."""
import tkinter as tk
from tkinter import simpledialog, ttk

from PIL import Image, ImageTk

from .labels import FIELDS, choices, value_name
from ..calibration import crop
from ..recognition.geometry import dual_tiles, logical_rect
from ..recognition.states import MUSHROOMS
from ..review import STATUS_ZH
from ..schema import CELL_TYPES, field

IMPORTANT = ("subject", "base", "protection", "ladder", "sleep", "special", "occlusion", "transient_objects")
VISIBILITY = {"未核实": None, "可见": "clear", "部分遮挡": "partial", "完全遮挡": "heavy"}
SHORTCUTS = (
    ("空格位", "subject", -1, "observed"), ("遮挡", "subject", None, "occluded"),
    ("未知", "subject", None, "unknown"), ("有南瓜", "protection", 30, "observed"),
    ("无南瓜", "protection", -1, "observed"), ("有梯", "ladder", True, "observed"),
    ("无梯", "ladder", False, "observed"), ("无底座", "base", -1, "observed"),
)


class CellDetails:
    def open_details(self):
        if not self.selected or self.raw_image is None:
            self.status.set("请选择棋盘格位")
            return
        self.pause()
        if self.detail_window is None:
            panel = self.detail_window = tk.Toplevel(self.root)
            if self.root.state() == "withdrawn":
                panel.withdraw()
            panel.title("格位核验")
            panel.protocol("WM_DELETE_WINDOW", self.close_details)
            previews = ttk.Frame(panel)
            previews.pack(fill="x")
            self.preview_labels = []
            for title in ("原始局部", "主体细节", "邻格上下文"):
                item = ttk.Label(previews, text=title, compound="top")
                item.pack(side="left", padx=4)
                self.preview_labels.append(item)
            self.detail = tk.Text(panel, width=78, height=12, wrap="word", font=("Microsoft YaHei", 9))
            self.detail.pack(fill="both", expand=True)
            ttk.Checkbutton(panel, text="高级信息", variable=self.debug, command=self.inspect).pack(anchor="w")
            self.candidates = ttk.Frame(panel)
            self.candidates.pack(fill="x")
            shortcuts = ttk.Frame(panel)
            shortcuts.pack(fill="x")
            for text, key, value, status in SHORTCUTS:
                self.button(shortcuts, text, lambda k=key, v=value, s=status: self.quick(k, v, s))
            self.plant_states = ttk.Frame(panel)
            self.plant_states.pack(fill="x")
            controls = ttk.Frame(panel)
            controls.pack(fill="x")
            self.button(controls, "其他植物", self.other_plant)
            self.button(controls, "确认全部", self.confirm_cell)
            self.button(controls, "高级标注", self.edit_cell)
            if self.plants:
                self.button(controls, "记录错例", self.record_plant_error)
            self.visibility = tk.StringVar(value="未核实")
            ttk.Label(controls, text="训练可见性").pack(side="left", padx=4)
            ttk.Combobox(controls, textvariable=self.visibility, width=7, state="readonly",
                         values=tuple(VISIBILITY)).pack(side="left")
            self.confirm_button = self.button(controls, "确认", self.save_quick)
            self.confirm_button.configure(state="disabled")
        self.detail_window.lift()
        self.inspect()

    def close_details(self):
        self.clear_pending()
        if self.detail_window:
            self.detail_window.destroy()
            self.detail_window = None

    def clear_pending(self):
        self.pending = None
        if self.detail_window:
            self.confirm_button.configure(text="确认", state="disabled")
            self.visibility.set("未核实")

    def inspect(self):
        if self.detail_window is None or not self.selected or self.raw_image is None:
            return
        _, cells, _, saved = self.cache_view
        r, c = self.selected
        cell = cells.get((r, c), {})
        cal = self.calibration or saved
        patches = ()
        if cal:
            normal = cal.normalize(self.raw_image)
            paired, _ = dual_tiles(normal, cal, r, c)
            if self.cell_review and not self.cell_review.dual_scale:
                paired = (crop(normal, cal.cell_rect(r, c)), normal[0:0])
            patches = (crop(self.raw_image, cal.raw_rect(logical_rect(cal, r, c))), *paired)
        for i, widget in enumerate(self.preview_labels):
            if i < len(patches) and patches[i].size:
                image = Image.fromarray(patches[i][..., ::-1])
                image.thumbnail((130, 112))
                widget.image = ImageTk.PhotoImage(image)
                widget.configure(image=widget.image)
            else:
                widget.configure(image="")
        live = self.plants and self.plants.result is not None
        self.detail.configure(state="normal", height=24 if self.debug.get() else 17 if live else 12)
        self.detail.delete("1.0", "end")
        self.detail.insert("end", f"第 {r} 行 第 {c} 列 · 已选 {len(self.selection) or 1} 格\n")
        if live:
            self.detail.insert("end", self.plants.details(r, c, cell))
        keys = () if live else CELL_TYPES if self.debug.get() else IMPORTANT
        for key in keys:
            pred = cell.get(key) or field(status="not_processed")
            score = "—" if pred["score"] is None else f"{pred['score']:.3f}"
            state = STATUS_ZH[pred["status"]]
            if pred.get("occluded") and pred["status"] != "occluded":
                state += "／遮挡"
            if pred.get("conflict"):
                state += "／冲突"
            if pred["method"] == "manual_annotation":
                state = "人工确认"
            self.detail.insert("end", f"{FIELDS.get(key, key)}  {value_name(key, pred['value'])}  {state}  {score}\n")
            if pred.get("last_reliable_us") is not None and pred["status"] != "observed":
                stamp = pred["last_reliable_us"] / 1e6
                self.detail.insert("end", f"  最近可靠 {stamp:.3f} 秒 · {value_name(key, pred['last_reliable_value'])}\n")
            if self.debug.get():
                self.detail.insert("end", f"  {key} {pred['value']!r}  {pred['method']} {pred['evidence_id']}\n")
        self.detail.configure(state="disabled")
        for group in (self.candidates, self.plant_states):
            for item in group.winfo_children():
                item.destroy()
        subject = cell.get("subject") or {}
        for item in (subject.get("candidates") or ())[:3]:
            kind = int(item["class_id"])
            if kind == 35:
                self.button(self.candidates, f"咖啡豆（附着候选） {item['score']:.3f}",
                            lambda: self.status.set("附着对象需与宿主画面一起核验"))
                continue
            choice = self.button(self.candidates, f"{value_name('subject', kind)} {item['score']:.3f}",
                                 lambda value=kind: self.quick("subject", value))
            choice.configure(image=self.icons.get(kind, ""), compound="left")
        self.button(self.plant_states, "睡莲底座", lambda: self.quick("base", 16))
        self.button(self.plant_states, "花盆底座", lambda: self.quick("base", 33))
        if subject.get("value") in MUSHROOMS:
            self.button(self.plant_states, "睡眠", lambda: self.quick("sleep", True))
            self.button(self.plant_states, "清醒", lambda: self.quick("sleep", False))
        if options := dict(choices("special", subject.get("value"))):
            picker = ttk.Combobox(self.plant_states, values=tuple(options), state="readonly", width=14)
            picker.pack(side="left")
            picker.set("植物专属状态")
            picker.bind("<<ComboboxSelected>>", lambda _: self.quick("special", options[picker.get()]))

    def quick(self, key, value, status="observed"):
        if self.selected and self.cell_review and self.detail_window:
            self.pending = [(key, value, status)]
            label = value_name(key, value) if value is not None else STATUS_ZH[status]
            self.confirm_button.configure(text="确认修正为" + label, state="normal")

    def save_quick(self):
        review = self.cell_review
        if self.job or not self.pending or not review:
            return
        frame = self.frames[self.index]
        obs, board, _, cal = review.board(frame)
        _, originals, _, _ = review.board(frame, "raw")
        if not obs:
            self.status.set("当前帧尚无可核验结果")
            return
        r, c = self.selected
        prior = originals.get((r, c), board.get((r, c), {}))
        edits = [(key, prior.get(key) or field(status="not_processed"), value, status, r, c, None, True)
                 for key, value, status in self.pending]
        time = frame["video_time_us"]
        try:
            review.save_batch(obs, edits, time, time, self.author.get(), at=frame, cal=cal,
                              visibility=VISIBILITY[self.visibility.get()])
        except (ValueError, OSError) as exc:
            self.status.set(str(exc))
            return
        self.clear_pending()
        self.view_mode.set("人工结果")
        self.cache_view = review.board(frame, "manual")
        self.redraw()
        candidates = sum(label.get("visibility") in ("clear", "partial") and label["field"] in CELL_TYPES
                         for label in review.annotations)
        self.status.set("已保存单帧人工校正" if self.plants else
                        f"已保存人工确认 · 可见训练候选 {candidates} 条 · 导出时校验及去重")

    def record_plant_error(self):
        if not self.selected or not self.plants.result:
            return
        from .plant_review import ERRORS
        error = simpledialog.askstring("记录错例", "错例描述（如" + "、".join(ERRORS[:5]) + "）",
                                      parent=self.detail_window)
        if error and error.strip():
            try:
                path = self.plants.note(*self.selected, error.strip(), "")
                self.status.set(f"已保存人工记录 · {path}")
            except OSError as exc:
                self.status.set(str(exc))

    def confirm_cell(self):
        cell = self.cache_view[1].get(self.selected, {})
        self.pending = [(key, item["value"], "observed") for key, item in cell.items()
                        if item["valid"] and key in CELL_TYPES and key != "transient_objects"]
        self.confirm_button.configure(text="确认当前格全部有效字段", state="normal" if self.pending else "disabled")

    def other_plant(self):
        window = tk.Toplevel(self.detail_window)
        window.title("选择植物")
        search = tk.StringVar()
        entry = ttk.Entry(window, textvariable=search, width=45)
        entry.pack(fill="x", padx=6, pady=6)
        entry.focus_set()
        grid = ttk.Frame(window)
        grid.pack()

        def refresh(*_):
            for item in grid.winfo_children():
                item.destroy()
            for i, (name, kind) in enumerate(choices("subject", search=search.get())):
                def select(plant=kind):
                    self.quick("subject", plant)
                    window.destroy()
                ttk.Button(grid, text=name, image=self.icons.get(kind, ""), compound="top", command=select
                           ).grid(row=i // 8, column=i % 8, sticky="nsew", padx=2, pady=2)
        search.trace_add("write", refresh)
        refresh()
