"""Tk control panel accompanying the native Portable window."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import time
import tkinter as tk
from tkinter import filedialog, ttk

from .pool import Seed
from .studio_session import BATTLE_HZ, Simulation


PHASES = {"choose_cards": "选卡", "intro": "开场", "battle": "战斗", "lost": "失守"}
SPEEDS = ("1×", "2×", "5×", "10×", "25×", "50×", "100×", "不限速")
JUMPS = {"完成指定旗数": ("flags", None), "下一旗": ("next_flag", None), "下一次选卡": ("chooser", None),
         "第一门炮建成": ("cobs", 1), "四炮建成": ("cobs", 4), "八炮建成": ("cobs", 8),
         "成熟阵型齐全": ("formation", None), "首次自然搭梯": ("ladder_added", None),
         "所有目标有梯": ("ladder_all", None), "首次梯子损失": ("ladder_lost", None),
         "下一个自然持梯者": ("carrier_next", None), "下次放置大蒜": ("garlic_next", None),
         "下一个目标搭梯成功": ("ladder_next", None), "六个目标同时有梯": ("ladder_six", None),
         "首次搭梯失败": ("ladder_failed", None),
         "首次轨道操作失败": ("track_failed", None),
         "V15 自然任务启动": ("v15_task",None), "V15 模型主动拆除": ("v15_shovel",None),
         "V15 持梯者换行": ("v15_turn",None), "V15 成功架梯": ("v15_placed",None),
         "V15 安全接管": ("v15_takeover",None), "V15 恢复完成": ("v15_restored",None),
         "V15 保有六梯": ("v15_six",None), "V15 保有十二梯": ("v15_twelve",None),
         "首次炮身损失": ("cob_lost", None),
         "首次重要植物损失": ("loss", None), "首次草坪车消耗": ("mower", None), "自然失守": ("lost", None)}
STAGES = {"OPENING": "双香蒲开局", "NATURAL": "自然输出", "WATER_COBS": "水路建炮",
          "LAND_COBS": "陆路建炮", "MATURE": "成熟维护"}
ZOMBIES = (
    "普通", "旗帜", "路障", "撑杆", "铁桶", "读报", "铁门", "橄榄球", "舞王", "伴舞",
    "鸭子救生圈", "潜水", "冰车", "雪橇", "海豚骑士", "玩偶匣", "气球", "矿工", "跳跳",
    "雪人", "蹦极", "梯子", "投篮车", "巨人", "小鬼", "僵王", "豌豆头", "坚果头",
    "辣椒头", "机枪头", "窝瓜头", "高坚果头", "红眼巨人",
)


def seed_name(seed):
    return Seed(seed).name.title().replace("_", " ") if seed in Seed._value2member_map_ else str(seed)


def zombie_name(kind):
    return ZOMBIES[kind] if 0 <= kind < len(ZOMBIES) else str(kind)


class StateView:
    def __init__(self, parent, show_expert=False):
        self.frame = ttk.Frame(parent, padding=(16, 10))
        self.phase = ttk.Label(self.frame, font=("Segoe UI", 17, "bold"))
        self.phase.pack(anchor="w")
        self.metrics = ttk.Label(self.frame)
        self.metrics.pack(anchor="w", pady=(6, 0))
        self.last_action = ttk.Label(self.frame, wraplength=420)
        self.last_action.pack(anchor="w", pady=(4, 10))
        self.tabs = ttk.Notebook(self.frame)
        self.tabs.pack(fill="both", expand=True)
        self.tables = {}
        self.details = {}
        tables = [
            ("卡槽", ("卡片", "阳光", "冷却帧", "状态"), (145, 55, 65, 90)),
            ("植物", ("类型", "格位", "血量"), (150, 85, 100)),
            ("僵尸", ("类型", "行 / X", "本体血量"), (135, 90, 110)),
        ]
        if show_expert:
            tables += [
                ("阵型", ("格位", "目标", "现况", "剩余阳光"), (62, 115, 142, 73)),
                ("调度", ("类别", "对象", "状态"), (75, 117, 193)),
            ]
        for name, titles, widths in tables:
            page = ttk.Frame(self.tabs, padding=5)
            self.tabs.add(page, text=name)
            table = ttk.Treeview(page, columns=titles, show="headings", height=10, selectmode="browse")
            for title, width in zip(titles, widths):
                table.heading(title, text=title)
                table.column(title, width=width, minwidth=40)
            scrollbar = ttk.Scrollbar(page, orient="vertical", command=table.yview)
            table.configure(yscrollcommand=scrollbar.set)
            scrollbar.pack(side="right", fill="y")
            table.pack(fill="both", expand=True)
            table.bind("<<TreeviewSelect>>", self.show_detail)
            self.tables[name] = table
        self.detail = ttk.Label(self.frame, text="点选表格中的对象查看详情", wraplength=420, justify="left")
        self.detail.pack(anchor="w", fill="x", pady=(8, 0))
        self.tabs.bind("<<NotebookTabChanged>>", self.show_detail)

    def update_table(self, name, rows):
        table = self.tables[name]
        items = {row[0]: row[1:] for row in rows}
        existing = set(table.get_children())
        for deleted in existing - items.keys():
            table.delete(deleted)
        for key, (values, detail) in items.items():
            if key not in existing:
                table.insert("", "end", iid=key, values=values)
            elif tuple(map(str, table.item(key, "values"))) != tuple(map(str, values)):
                table.item(key, values=values)
            self.details[(name, key)] = detail

    def show_detail(self, _event=None):
        name = self.tabs.tab(self.tabs.select(), "text")
        selected = self.tables[name].selection()
        detail = self.details.get((name, selected[0])) if selected else None
        self.detail.config(text=detail or "点选表格中的对象查看详情")

    def show(self, state, last_action, speed):
        if not state or not state.get("board"):
            return
        board = state["board"]
        plants = board["plant_details"]
        zombies = board["zombie_details"]
        phase = PHASES.get(state["phase"], state["phase"])
        self.phase.config(text=f"第 {board['stage']} 段 · {phase}")
        self.metrics.config(text=f"阳光 {board['sun']}    波次 {board['wave']}/{board['waves_per_stage']}    旗数 {board['flags']}\n"
                            f"植物 {len(plants)}    僵尸 {len(zombies)}    逻辑帧 {state['battle_tick']:,}    {speed}")
        self.last_action.config(text=f"最近操作  {last_action}")
        self.details.clear()
        cards = []
        for card in board["cards"]:
            name = seed_name(card["type"])
            if card["imitates"] >= 0:
                name += f" ({seed_name(card['imitates'])})"
            availability = "可用" if card["available"] else "冷却中" if card["cooldown"] else "暂不可用"
            detail = f"卡槽 {card['slot'] + 1} · {name}\n耗费 {card['cost']} 阳光 · 剩余冷却 {card['cooldown']} 帧 · {availability}"
            cards.append((str(card["slot"]), (name, card["cost"], card["cooldown"], availability), detail))
        self.update_table("卡槽", cards)
        self.update_table("植物", [
            (str(p["id"]), (seed_name(p["type"]), f"{p['row'] + 1} / {p['col'] + 1}", f"{p['hp']}/{p['max_hp']}"),
             f"{seed_name(p['type'])} · ID {p['id']}\n第 {p['row'] + 1} 行第 {p['col'] + 1} 列 · 血量 {p['hp']}/{p['max_hp']}\n"
             f"状态 {p['state']} · {'睡眠' if p['asleep'] else '清醒'}")
            for p in plants
        ])
        self.update_table("僵尸", [
            (str(z["id"]), (zombie_name(z["type"]), f"{z['row'] + 1} / {z['x']:.0f}", f"{z['hp']}/{z['max_hp']}"),
             f"{zombie_name(z['type'])} · ID {z['id']}\n第 {z['row'] + 1} 行 · 坐标 ({z['x']:.1f}, {z['y']:.1f})\n"
             f"本体 {z['hp']}/{z['max_hp']} · 头盔 {z['helmet_hp']} · 盾牌 {z['shield_hp']} · 状态 {z['phase']}")
            for z in zombies
        ])
        self.show_detail()

    def show_expert(self, expert, state):
        if "阵型" not in self.tables:
            return
        if not expert or not expert.dashboard:
            self.update_table("阵型", [])
            self.update_table("调度", [])
            return
        d = expert.dashboard
        self.update_table("阵型", [
            (str(i), (f"{g['cell'][0]+1},{g['cell'][1]+1}", g["goal"],
                      ("受损 " if g["damaged"] else "") + (g["current"] or "空"), g["remaining"]),
             f"{g['risk']} · {g['role']} · 冷却 {g['cooldowns']}\n{g['operation_steps']}")
            for i, g in enumerate(expert.goal_details(state))
        ])
        rows = []
        for t in d["threats"]:
            rows.append((f"z{t['id']}", ("威胁", f"{t['row']+1}路 {t['type']}",
                         f"HP {t['hp']} · DPS {t['dps']:.0f}"), str(t)))
        for r, (covered, power) in enumerate(zip(d["coverage"], d["power"], strict=True)):
            rows.append((f"r{r}", ("覆盖", f"第 {r+1} 路", f"{'有效' if covered else '不足'} · 火力 {power:.0f}"), ""))
        for p in d["plans"]:
            rows.append((p["semantic_id"], ("计划", p["plant"], f"剩余 {p['remaining']} 阳光"), str(p)))
        for p in d["cannons"]:
            rows.append((f"c{p['id']}", ("玉米炮", f"{p['cell'][0]+1},{p['cell'][1]+1}",
                         "可用" if p["ready"] else f"估计恢复 {p['estimated_reload']/100:.1f}秒"), str(p)))
        for p in d["flights"]:
            rows.append((f"f{p['id']}", ("在途炮弹", f"第 {p['target_row']+1} 路",
                         f"飞行 {p['age']/100:.2f} 秒"), str(p)))
        if "roadmap" in d:
            economy = d["economy"]
            rows.append(("v8-economy", ("经济", f"{economy['equivalent']:.0f} 株等效",
                         f"产阳 {economy['produced_per_second']:.1f}/秒 · 净收入 {economy['net']}"),
                         f"应急储备 {economy['safe_reserve']:.0f} · 已预留 {economy['reserved']}\n"
                         f"可用应急操作 {economy['response_count']} · 维护 {economy['maintenance']:.2f}/秒"))
            rows.append(("v8-stage", ("阶段", d["stage"], d["recovery_reason"] or ""), str(d["decision"])))
            for i, p in enumerate(d["roadmap"]):
                rows.append((f"v8-plan-{i}", ("待建设", p["plant"], f"{p['cost']} 阳光 · {p['finish_seconds']:.1f} 秒"), str(p)))
            for i, reason in enumerate(d["delayed"]):
                rows.append((f"v8-delay-{i}", ("暂缓", "建设", reason), reason))
            for i, p in enumerate(d["defense"]):
                r, c = p["cell"]
                rows.append((f"v8-protect-{i}", ("保护", f"{r+1},{c+1} {p['plant']}",
                             f"重建 {p['replacement_cost']} · 南瓜 HP {p['shell_hp']}"), str(p)))
            for i, e in enumerate(reversed(d["events"])):
                rows.append((f"v8-event-{i}", ("事件", f"{e[0]/100:.2f} 秒 {e[1]}", e[9]), str(e)))
        self.update_table("调度", rows)
        self.show_detail()


def root_window(title):
    root = tk.Tk()
    root.title(title)
    root.geometry("540x750")
    root.minsize(440, 515)
    ttk.Style(root).theme_use("clam")
    return root


class LivePanel:
    def __init__(self, root, game):
        self.root, self.game = root, game
        self.replay = isinstance(game, Simulation)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = self.executor.submit(self.initialize, game)
        self.jobs = deque()
        self.failed = False
        self.closing = False
        self.last_refresh = self.sample_time = self.started = time.perf_counter()
        self.sample_tick = 0
        self.actual_fps = 0.
        self.speed = tk.StringVar(master=root, value="1×")
        self.status = tk.StringVar(master=root, value="正在准备游戏")
        self.mode = tk.StringVar(master=root, value="模拟回放" if self.replay else "鼠标试玩" if game.mode == "manual" else "策略演示")
        controls = ttk.Frame(root, padding=(16, 12, 16, 0))
        controls.pack(fill="x")
        self.run = ttk.Button(controls, text="开始", command=lambda: self.queue_toggle())
        self.run.grid(row=0, column=0, padx=(0, 6), sticky="ew")
        self.pause_on_failure = tk.BooleanVar(master=root, value=False)
        self.step = ttk.Button(controls, text="下一批" if self.replay else "单步",
                               command=lambda: self.enqueue(self.single_step))
        self.step.grid(row=0, column=1, padx=(0, 6), sticky="ew")
        ttk.Button(controls, text="重新开始", command=lambda: self.enqueue(self.restart)).grid(row=0, column=2, sticky="ew")
        for column in range(3):
            controls.columnconfigure(column, weight=1)
        selectors = ttk.Frame(root, padding=(16, 8, 16, 0))
        selectors.pack(fill="x")
        modes = ttk.Combobox(selectors, textvariable=self.mode, width=12, values=("鼠标试玩", "策略演示"),
                             state="disabled" if self.replay else "readonly")
        modes.pack(side="left")
        modes.bind("<<ComboboxSelected>>", self.change_mode)
        ttk.Label(selectors, text="速度").pack(side="left", padx=(16, 5))
        ttk.Combobox(selectors, textvariable=self.speed, width=7, values=SPEEDS,
                     state="readonly").pack(side="left")
        if not self.replay:
            from .studio_registry import catalog
            entries = catalog()
            self.entries = {f"{row.label} · {row.kind}": row for row in entries.values() if not row.reason}
            models = ttk.Frame(root, padding=(16, 6, 16, 0))
            models.pack(fill="x")
            self.model_name = tk.StringVar(master=root)
            self.model_info = tk.StringVar(master=root)
            current = next((label for label, row in self.entries.items() if row == getattr(game, "entry", None)), "")
            self.model_name.set(current)
            selection = ttk.Combobox(models, textvariable=self.model_name, values=list(self.entries),
                                     state="readonly", width=24)
            selection.pack(side="left", fill="x", expand=True)
            selection.bind("<<ComboboxSelected>>", self.change_model)
            ttk.Button(models, text="模型文件", command=self.pick_model).pack(side="left", padx=4)
            ttk.Button(models, text="保存记录", command=self.save_record).pack(side="left")
            ttk.Label(root, textvariable=self.model_info, padding=(16, 4, 16, 0)).pack(anchor="w")
            setup = ttk.Frame(root, padding=(16, 5, 16, 0))
            setup.pack(fill="x")
            self.seed = tk.StringVar(master=root, value=str(game.seed))
            ttk.Label(setup, text="种子").pack(side="left")
            ttk.Entry(setup, textvariable=self.seed, width=13).pack(side="left", padx=5)
            self.new_button = ttk.Button(setup, text="新对局", command=self.queue_new)
            self.new_button.pack(side="left", padx=5)
            self.show_probs = tk.BooleanVar(master=root,value=False)
            ttk.Button(setup,text="指定梯位新演示",command=self.select_ladder_cell).pack(side="left")
            ttk.Checkbutton(setup,text="策略概率",variable=self.show_probs).pack(side="left")
            ttk.Button(setup, text="不可用条目", command=lambda: self.model_info.set(" · ".join(
                f"{e.id}：{e.reason}" for e in entries.values() if e.reason) or "全部条目可用")).pack(side="left")
            jumps = ttk.Frame(root, padding=(16, 8, 16, 0))
            jumps.pack(fill="x")
            self.jump_name = tk.StringVar(master=root, value=next(iter(JUMPS)))
            self.target = tk.StringVar(master=root, value="2")
            ttk.Combobox(jumps, textvariable=self.jump_name, width=16, values=list(JUMPS),
                         state="readonly").pack(side="left")
            ttk.Entry(jumps, textvariable=self.target, width=5).pack(side="left", padx=5)
            ttk.Button(jumps, text="快进", command=self.queue_jump).pack(side="left")
            ttk.Button(jumps, text="取消快进", command=lambda: self.enqueue(self.cancel_jump)).pack(side="left", padx=5)
            ttk.Checkbutton(root, text="首次轨道偏差时暂停", variable=self.pause_on_failure,
                            command=self.queue_pause_option).pack(anchor="w", padx=16)
        self.view = StateView(root, show_expert=bool(getattr(game, "v7_expert", None)))
        self.view.frame.pack(fill="both", expand=True)
        ttk.Label(root, textvariable=self.status, wraplength=440, padding=(16, 6, 16, 12),
                  justify="left").pack(fill="x")
        self.prev_pulse = time.perf_counter()
        self.credit = 0.0
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(20, self.poll)

    def enqueue(self, func, *args):
        self.jobs.append((func, args))

    @staticmethod
    def initialize(game):
        game.reset()
        if getattr(game, "entry", None) is not None and game.mode == "policy":
            game.prepare_opening()
        return game.state

    def queue_toggle(self):
        if not self.replay:
            entry = self.entries.get(self.model_name.get())
            if entry is not None and entry != getattr(self.game, "entry", None):
                return self.queue_new(start=True)
            if self.failed and self.game.state is None:
                return self.queue_new(start=True)
        self.enqueue(self.toggle)

    def queue_pause_option(self):
        self.enqueue(self.set_pause_option, self.pause_on_failure.get())

    def set_pause_option(self, enabled):
        self.game.pause_at_first_track_failure = enabled

    def toggle(self):
        if not self.replay and self.game.jump and self.game.running:
            return self.game.stop_jump("已暂停并退出快进")
        if not self.replay and self.game.running:
            self.game.draw(True)
        return self.game.run(not self.game.running)

    def restart(self):
        self.started = time.perf_counter()
        return self.initialize(self.game)

    def queue_new(self, start=False):
        try:
            seed = int(self.seed.get())
            if not 0 <= seed <= 0xFFFFFFFF:
                raise ValueError
        except ValueError:
            self.status.set("种子应为 0–4294967295 的整数。")
            return
        self.status.set("正在准备所选策略…")
        self.enqueue(self.new_game, self.entries.get(self.model_name.get()), seed, start,
                     self.pause_on_failure.get())

    def select_ladder_cell(self):
        entry = self.entries.get(self.model_name.get())
        if not entry or entry.entry!="v15":
            self.status.set("请先选择已加载权重的 V15 搭梯策略")
            return
        from ladder_rl.task import Layout
        layout = Layout("classic-eight")
        popup = tk.Toplevel(self.root)
        popup.title("选择新演示的目标梯位")
        message = tk.StringVar(master=popup,value="点击原阵图中的目标格")
        def choose(r,c):
            if (r,c) not in layout.targets:
                message.set(f"R{r+1}C{c+1} 不属于经典八炮的十二个目标梯位")
                return
            try:
                seed = int(self.seed.get())
                if not 0<=seed<=0xffffffff:
                    raise ValueError
            except ValueError:
                message.set("种子应为 0–4294967295 的整数")
                return
            popup.destroy()
            self.enqueue(self.new_game,entry,seed,False,False,(r,c))
        for r in range(6):
            for c in range(9):
                tile = layout.grid[r,c]
                ttk.Button(popup,text=f"R{r+1}C{c+1}"+(" 梯" if tile["ladder"] else ""),
                           command=lambda r=r,c=c: choose(r,c)).grid(row=r,column=c)
        ttk.Label(popup,textvariable=message).grid(row=6,column=0,columnspan=9)

    def new_game(self, entry, seed, start=False, pause=False, target=None):
        if entry is None:
            self.game.seed = seed
            self.restart()
        else:
            game = self.game.registry_factory(entry, seed)
            if target is not None:
                game.cell = target
            try:
                self.initialize(game)
            except Exception:
                game.close()
                raise
            self.game.close()
            self.game = game
        self.game.pause_at_first_track_failure = pause
        self.started = time.perf_counter()
        if start:
            self.game.run(True)
        return self.game.state

    def queue_jump(self):
        kind, target = JUMPS[self.jump_name.get()]
        if kind.startswith("v15_") and not hasattr(self.game,"driver"):
            self.status.set("请选择 V15 搭梯策略")
            return
        if kind == "flags":
            try:
                target = int(self.target.get())
            except ValueError:
                self.status.set("请输入整数旗数。")
                return
        self.enqueue(lambda: self.game.start_jump(kind, target))

    def cancel_jump(self):
        if self.game.jump:
            return self.game.stop_jump()
        return self.game.state

    def single_step(self):
        if not self.game.running:
            return self.game.pulse(1)
        return self.game.state

    def change_model(self, _event):
        entry = self.entries[self.model_name.get()]
        self.model_info.set(f"{entry.evaluation}。点「开始」载入所选策略。")

    def pick_model(self):
        path = filedialog.askopenfilename(filetypes=[("模型权重", "*.pt")])
        if path:
            self.enqueue(self.select_policy, None, path)

    def select_policy(self, name, path):
        if self.game.preset:
            self.game.notice = "专项预置对局请通过策略列表开启新的普通对局。"
            return self.game.state
        from .studio_models import model_policy, rule_policy
        policy = rule_policy() if name == "rule" else model_policy(
            self.game.seed, self.game.env.exe, name=name, path=path, frames=self.game.decision_frames)
        self.game.v6_expert = None
        self.game.v7_expert = None
        self.game.v9_expert = None
        self.game.v10_expert = None
        self.game.entry = None
        self.game.event_callback = None
        return self.game.change_policy(*policy)

    def save_record(self):
        path = filedialog.asksaveasfilename(defaultextension=".jsonl", filetypes=[("工作台记录", "*.jsonl")])
        if path:
            self.enqueue(self.game.save_record, path)

    def change_mode(self, _event):
        mode = "manual" if self.mode.get() == "鼠标试玩" else "policy"
        if self.game.jump:
            self.enqueue(self.cancel_jump)
        self.enqueue(lambda: self.game.set_mode(mode))

    def show_status(self):
        now = time.perf_counter()
        tick = self.game.state["battle_tick"]
        if tick < self.sample_tick or not self.game.running:
            self.actual_fps = 0.
            self.sample_time, self.sample_tick = now, tick
        elif now - self.sample_time >= .5:
            self.actual_fps = (tick-self.sample_tick)/(now-self.sample_time)
            self.sample_time, self.sample_tick = now, tick
        speed = "快进" if getattr(self.game, "jump", None) else self.speed.get()
        self.view.show(self.game.state, self.game.last_action, f"目标 {speed} · 实际 {self.actual_fps/BATTLE_HZ:.1f}×"
                       f" / {self.actual_fps:.0f} 帧/秒 · {now-self.started:.0f} 秒")
        expert = getattr(self.game, "v6_expert", None)
        details = []
        v7 = getattr(self.game, "v7_expert", None)
        self.view.show_expert(v7, self.game.state)
        if v7 and v7.dashboard:
            d = v7.dashboard
            e, f = d["economy"], d["formation"]
            details.append(f"{d['stage']} · 阵型 {f['complete']}/{f['total']} · 待恢复 {f['recovery']} · 旗数 {d['flags']}")
            details.append(f"阳光 {e['balance']} · 预留 {e['reserved']} · 预计产阳 {e['production']:.1f}/秒 · "
                           f"近期净收入 {e['net_rate']:+.1f}/秒")
            details.append(f"{d['decision']['skill']} · {d['decision']['reason']}")
        v9 = getattr(self.game, "v9_expert", None)
        if v9 and v9.dashboard:
            d = v9.dashboard
            e, f, op = d["economy"], d["formation"], d["decision"]
            cell = op.get("target_cell") or op.get("cell") or []
            stage = STAGES.get(d["stage"], d["stage"])
            details.append(f"{stage} · 阵型 {f['complete']}/{f['total']} · 阳光 {e['sun']} · 等效 {e['equivalent']} 株")
            details.append(f"{op['action']} {','.join(map(str, cell))} · {op['reason']}")
            if plan := d.get("plan"):
                details.append(f"当前建设 {plan[0]} · {plan[1]},{plan[2]}")
            if d.get("next_cannon"):
                status = d.get("construction", {})
                details.append(f"下一门炮 {d['next_cannon']} · {status.get('reason', '等待建炮准备')}")
                if status.get("missing") or any(status.get("cooldown", {}).values()):
                    details.append(f"缺卡 {', '.join(status.get('missing', ())) or '无'} · 冷却 {status.get('cooldown', {})}")
            if d.get("deck_phase"):
                next_deck = "水路炮组" if d["stage"] == "WATER_COBS" else "陆路炮组" if d["stage"] == "LAND_COBS" else stage
                details.append(f"本段卡组 {d['deck_phase']} · 换卡计划 {next_deck}")
        if expert and expert.plan.intent:
            plan = expert.plan
            details.append(f"计划 {plan.intent.kind} · {plan.intent.seed.name} · {plan.status}")
            if plan.status == "running" and plan.steps:
                step = plan.steps[0]
                details.append(f"下一步 {step.kind} {step.seed.name} · {step.row + 1},{step.col + 1}")
        v11 = getattr(self.game, "v11_expert", None)
        if v11 and self.game.state.get("board"):
            from .v11_lineups import differences
            p = self.game.v11_details
            d = v11.status(self.game.state)
            variant = ("自然搭梯目标" if p["normal_game"] else "带梯") if p["ladders"] else "无梯"
            precision = "布局查验" if p["layout_only"] else p["precision"]
            mode = "正常空场" if p["normal_game"] else "预置专项"
            details.append(f"{mode} · {p['name']} · {p['version']} · {p['initial_sun']} 阳光 · {variant} · {precision}")
            if d["period_frames"] is not None:
                details.append(f"炮组周期 {d['period_frames']} 帧 · 下一组 {d['next_group']} · 计划 {d['next_shot_frame']}")
            if d["last_shot"] or d["last_impact"]:
                details.append(f"最近发射 {d['last_shot']} · 最近落地 {d['last_impact']}")
            if self.game.preset_applied or p["normal_game"]:
                diff = differences(v11.lineup, self.game.state, p["ladders"])
                details.append(f"阵型差异 {len(diff)} 格 {', '.join(str(p['cell']) for p in diff[:5])}")
            if d["missing_ladders"] and p["ladders"]:
                details.append(f"缺梯 {d['missing_ladders']}")
            if route := d.get("ladder_route"):
                details.append(f"搭梯目标 {route['active']} · {route['reason'] or '等待机会'}")
        v12 = getattr(self.game,"v12_expert",None)
        if v12 and self.game.state.get("board"):
            d = v12.status(self.game.state)
            details.append("V12 预置专项" if self.game.preset else "V12 正常空场")
            if route := d.get("ladder_route"):
                completed = [p["cell"] for p in route["targets"] if p["status"] == "已完成"]
                lost = [p["cell"] for p in route["targets"] if p["status"] == "梯子曾丢失"]
                details.append(f"梯位 {len(completed)}/12 · 已搭 {completed} · 已丢 {lost}")
                details.append(f"目标 {route['active']} · 持梯者 {route['carrier']} · 计划路线 {route['route']} · 大蒜 {route['garlic']}")
                details.append(f"架梯开始 {route['placing_since']} · 升级 {route['planned_upgrade']} · {route['reason']}")
            if "ice" in d:
                details.append(f"存冰 {d['ice']} · 可用炮 {d['ready_cobs']} · 咖啡冷却 {d['coffee']}")
                details.append(f"最近炮冰 {d['last_operations'][-1:]} · 发炮 {d['last_shot']} · 落地 {d['last_impact']}")
                details.append(f"计划 {d['next_operation']} · 控丑空窗 {d['coverage_gap']}")
        v13 = getattr(self.game, "v13_expert", None)
        if v13 and self.game.state.get("board"):
            d = v13.status(self.game.state)
            mode = "预置成熟开发" if self.game.preset else "正常空场开发"
            details.append(f"V13 {mode} · {v13.lineup} · {d['track']} · {d['observation']}")
            if route := d.get("ladder_route"):
                details.append(f"目标梯位 {route['current']}/{len(route['targets'])} · 持梯者 {route['carrier']} · {route['reason']}")
                details.append(f"波次 {d['wave']} · 波内 {d['relative']} 帧 · 下一炮 {d['next_shot_frame']}")
                details.append(f"无梯成阵 {v13.first_no_ladder_full} · 完整成阵 {v13.first_full}")
            else:
                details.append(f"波次 {d['wave']} · 波内 {d['relative']} 帧 · 原生刷新 {d['countdown']} · 计划 {d['next_move']}")
                ready = sum(p["ready"] for p in d["cannons"])
                stored = sum(p["state"] == "stored" for p in d["ice"])
                details.append(f"就绪炮 {ready}/{len(d['cannons'])} · 存冰 {stored}/{len(d['ice'])} · 梯子 {d['ladders']}/{d['ladder_target']}")
                if d["ice"]:
                    details.append(f"存冰格 {[(p['cell'], p['state']) for p in d['ice']]} · 咖啡冷却 {d['coffee_cooldown']}")
                if failure := d["first_failure"]:
                    details.append(f"首次偏差 W{failure['wave']} · {failure['operation']} · {failure['reason']}")
        v14 = getattr(self.game, "v14_expert", None)
        if v14 and self.game.state.get("board"):
            d = v14.status(self.game.state)
            mode = "预置成熟" if self.game.preset else "50 阳光正常空场"
            details.append(f"V14 {mode} · {d['track']} · W{d['wave']}")
            if route := d.get("ladder_route"):
                details.append(f"搭梯 {route['current']}/{len(route['targets'])} · {route['active']} · {route['reason']}")
                details.append(f"建设 无梯成阵 {v14.first_no_ladder_full} · 完整成阵 {v14.first_full}")
            else:
                ready = sum(p["ready"] for p in d["cannons"])
                details.append(f"炮 {ready}/{len(d['cannons'])} 就绪 · 下项轨道 {d['next_move']} · 当前 {d['current_operation']}")
                details.append(f"资源等待 {d['waiting'][:2]} · 咖啡冷却 {d['coffee_cooldown']}")
            defense = d["defense"]
            details.append(f"残余 {[(z['row'], round(z['x']), zombie_name(z['type'])) for z in defense['residuals'][:4]]}")
            details.append(f"补漏 {[(e['operation'], e['target']) for e in defense['latest']]} · 在途炮 {len(defense['incoming'])}")
        if getattr(self.game, "v6_reward", False) and self.game.state and self.game.state.get("board"):
            from .v6_reward import Reward, potential
            state = self.game.state
            labels = dict(economy="经济", attack="火力", coverage="覆盖", defense="防护", control="控制",
                          synergy="组合", pressure="威胁", mowers="小车")
            parts = potential(state)
            details.append(f"Φ {Reward().value(parts):+.3f}  " +
                           "  ".join(f"{labels[k]} {v:.2f}" for k, v in parts.items()))
            last = getattr(self, "last_reward_state", None)
            if last and state["battle_tick"] > last["battle_tick"]:
                elapsed = state["battle_tick"] - last["battle_tick"]
                original = state["board"]["flags"] - last["board"]["flags"] + elapsed * .00002 - 2 * state["terminated"]
                shaped = Reward().apply(original, last, state, elapsed, terminated=state["terminated"], truncated=False)
                details.append(f"观察间隔奖励 {shaped['original']:+.3f} · 势差 {shaped['shaping']:+.3f}")
            self.last_reward_state = state
        if hasattr(self.game,"driver"):
            details.append(self.game.dashboard())
            if self.show_probs.get():
                details.append("策略概率 "+str(self.game.top))
        if details:
            self.view.last_action.config(text="\n".join((f"最近操作  {self.game.last_action}", *details)))
        ended = self.game.index >= len(self.game.records) or bool(self.game.error) if self.replay else self.game.state["terminated"]
        self.run.config(text="暂停" if self.game.running else "继续" if self.game.state["battle_tick"] else "开始",
                        state="disabled" if ended else "normal")
        self.step.config(state="disabled" if self.game.running or ended else "normal")
        if self.replay:
            difference = self.game.error or self.game.first_difference or "已检查的记录点一致"
            self.status.set(f"模拟回放  {self.game.index}/{len(self.game.records)} · {difference}")
        else:
            self.mode.set("鼠标试玩" if self.game.mode == "manual" else "策略演示")
            path = self.game.journal.path if self.game.journal else ""
            board = self.game.state["board"]
            cobs = [p for p in board["plant_details"] if p["type"] == Seed.COBCANNON and p["grounded"]]
            details = f"{self.game.policy_name} · 种子 {self.game.seed} · 炮 {len(cobs)}（可用 {sum(p['can_aim_cob'] for p in cobs)}）"
            details += f" · 在途 {len(board['cob_projectiles'])}"
            if self.game.losses:
                loss = self.game.losses[-1]
                details += f"\n最近损失 {seed_name(loss[3])} ({loss[4]+1},{loss[5]+1}) {loss[9]}"
            if self.game.jump:
                kind, target = self.game.jump
                condition = f"完成第 {target} 旗" if kind == "flags" else next(
                    (name for name, spec in JUMPS.items() if spec == self.game.jump), "条件达成")
                details += f"\n快进至 {condition}"
            self.status.set(f"{details}\n{self.game.notice or ('运行中' if self.game.running else '已暂停')} · {path}")

    def poll(self):
        if self.pending is not None and self.pending.done():
            try:
                self.pending.result()
                self.failed = False
                now = time.perf_counter()
                if not self.closing and self.game.state and (not self.game.running or now-self.last_refresh >= .18):
                    self.show_status()
                    self.last_refresh = now
            except Exception as exc:
                self.failed = True
                self.game.running = False
                self.status.set(f"游戏已停止 · {type(exc).__name__} · {exc}\n可用「重新开始」重开。")
            self.pending = None
        if self.pending is None:
            if self.closing:
                self.executor.submit(self.game.close)
                self.executor.shutdown(wait=False)
                self.root.destroy()
                return
            now = time.perf_counter()
            elapsed = now - self.prev_pulse
            if self.jobs:
                func, args = self.jobs.popleft()
                self.pending = self.executor.submit(func, *args)
                self.prev_pulse = now
                self.credit = 0.0
            elif not self.failed and self.game.running and elapsed >= .015:
                jump = getattr(self.game, "jump", None)
                unlimited = self.speed.get() == "不限速" or jump
                speed = 100 if unlimited else int(self.speed.get()[:-1])
                self.credit += min(elapsed, .2) * BATTLE_HZ * speed
                frames = 5000 if unlimited else min(1000, int(self.credit))
                self.credit = max(0, self.credit - frames) if not unlimited else 0
                if frames:
                    if self.replay:
                        self.pending = self.executor.submit(self.game.pulse, frames)
                    else:
                        self.pending = self.executor.submit(self.drive, frames, speed, unlimited)
                self.prev_pulse = now
            elif not self.failed and not self.game.running and not self.replay and elapsed >= 0.18:
                self.pending = self.executor.submit(self.game.invoke, "observe")
                self.prev_pulse = now
        self.root.after(8, self.poll)

    def drive(self, frames, speed, unlimited):
        self.game.paced_pulse(frames, draw=speed < 25)
        now = time.perf_counter()
        if not self.game.running or speed >= 25 and not unlimited and now-getattr(self, "last_draw", 0) >= .35:
            self.game.draw(True)
            self.last_draw = now

    def close(self):
        self.closing = True
        self.root.withdraw()


def check_panel(game):
    root = root_window("PVZ-RL · 策略工作台验收")
    root.withdraw()
    panel = LivePanel(root, game)

    def wait(predicate):
        deadline = time.monotonic() + 150
        while not predicate() and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
            if panel.failed:
                raise RuntimeError(panel.status.get())
        if not predicate():
            raise TimeoutError(panel.status.get())

    try:
        wait(lambda: panel.pending is None and game.state is not None)
        assert game.state["phase"] == "battle" and game.state["window_hidden"]
        tick = game.state["battle_tick"]
        panel.speed.set("2×")
        panel.queue_toggle()
        wait(lambda: game.running and game.state["battle_tick"] > tick)
        panel.queue_toggle()
        wait(lambda: not game.running)
        print(f"{game.entry.id} · 棋盘/状态面板、2×运行与暂停 · battle tick {game.state['battle_tick']}")
    finally:
        panel.close()
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            try:
                root.update()
                if not root.winfo_exists():
                    break
            except tk.TclError:
                break
            time.sleep(.01)


def launch_live(game):
    root = root_window("PVZ-RL · " + ("模拟回放" if isinstance(game, Simulation) else "泳池无尽工作台"))
    LivePanel(root, game)
    root.mainloop()


def launch_trace(header, records):
    root = root_window("PVZ-RL · 实际状态记录")
    control = ttk.Frame(root, padding=(16, 12, 16, 0))
    control.pack(fill="x")
    ttk.Label(control, text=f"实际观测 · 种子 {header['seed']}").pack(anchor="w")
    snapshots = [record for record in records if "state" in record]
    view = StateView(root)
    cursor = tk.IntVar(master=root, value=0)
    label = ttk.Label(control)
    label.pack(anchor="w", pady=(4, 0))

    def refresh(_event=None):
        index = cursor.get()
        entry = snapshots[index]
        label.config(text=f"记录点 {index + 1}/{len(snapshots)}")
        view.show(entry["state"], entry["action"], "逐项查看")

    tk.Scale(control, from_=0, to=len(snapshots) - 1, orient="horizontal", showvalue=False,
             variable=cursor, command=refresh, highlightthickness=0).pack(fill="x")
    root.bind("<Left>", lambda _event: (cursor.set(max(0, cursor.get() - 1)), refresh()))
    root.bind("<Right>", lambda _event: (cursor.set(min(len(snapshots) - 1, cursor.get() + 1)), refresh()))
    view.frame.pack(fill="both", expand=True)
    refresh()
    root.mainloop()
