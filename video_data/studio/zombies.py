"""Zombie overlay, local evidence review and segment controls."""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from uuid import uuid4

from PIL import Image, ImageTk

from ..sources import atomic_json, read_json
from ..zombies.detect import iou
from ..zombies.registry import CLASSES
from ..zombies.state import POSES

NAMES = {item.slug: item.title for item in CLASSES}
PHASE_NAMES = {"battle": "泳池无尽战斗", "pool_battle_unverified": "泳池模式待核验",
               "choose_cards": "选卡", "zombie_preview": "僵尸预览", "round_end": "换卡前结算",
               "paused": "暂停", "game_over": "结束", "menu": "菜单", "other_scene": "非目标场景",
               "non_game": "非游戏", "commentary": "讲解", "unknown": "待核验"}
Z_FIELDS = ("框", "类别", "可见掩码", "零件框", "父实例连线", "地面锚点", "历史轨迹", "遮挡区域", "候选植物融合",
            "置信度", "轨迹编号", "路线", "行为", "推断及遮挡", "敌情汇总")
QUEUE_NAMES = dict(random_battle="随机战斗帧", dense="密集敌群", high_confidence_review="高分误判核验",
                   possible_misses="漏检核验", important_species="重点僵尸", occlusion="遮挡",
                   occlusion_candidates="遮挡待核验",
                   scene_transition="场景切换", operation_candidates="玩家操作", special_events="重点事件",
                   full_region="完整区域人工标注")


def value(row, name):
    return (row.get(name) or {}).get("value")


class ZombieControls:
    def add_zombie_controls(self, row, *, show=True):
        self.zombie_options = {name: tk.BooleanVar(value=name in ("框", "类别"))
                               for name in Z_FIELDS}
        self.zombie_version = tk.StringVar(value="V17")
        self.part_predictions = None
        self.part_mask_photo = None
        self.external_zombie_queue = None
        self.zombie_rows = []
        self.battle_only = tk.BooleanVar(value=True)
        if show:
            self.button(row, "僵尸与片段", self.zombie_menu)

    def zombie_menu(self):
        self.pause()
        win = tk.Toplevel(self.root)
        win.title("僵尸与片段核验")
        for name, variable in self.zombie_options.items():
            ttk.Checkbutton(win, text=name, variable=variable, command=self.redraw).pack(anchor="w", padx=8)
        candidate = self.review and self.review.strategy_candidate
        versions = ("V17.2","A","C-Basic") if candidate else ("V17", "V17.1")
        picker = ttk.Combobox(win, textvariable=self.zombie_version, values=versions, state="readonly")
        picker.pack(fill="x", padx=8)
        picker.bind("<<ComboboxSelected>>", lambda _: self.redraw())
        ttk.Button(win, text="载入同源 V17.1 结果", command=lambda: self.open_part_predictions(win)).pack(fill="x", padx=8)
        ttk.Checkbutton(win, text="播放只看已确认战斗", variable=self.battle_only).pack(anchor="w", padx=8)
        ttk.Button(win, text="片段列表", command=lambda: self.segment_menu(win)).pack(fill="x", padx=8)
        ttk.Button(win, text="新增漏检僵尸", command=lambda: self.zombie_edit(None, win)).pack(fill="x", padx=8)
        if self.review:
            if candidate:
                ttk.Button(win,text="策略事件与失败案例",command=lambda:self.strategy_jumps(win)).pack(fill="x",padx=8)
            ttk.Button(win, text="导出僵尸标注", command=lambda: self.export_zombie_boxes(win)).pack(fill="x", padx=8)
            if self.review_queue_path().is_file():
                ttk.Button(win, text="打开逐帧核验队列", command=lambda: self.zombie_queue(win)).pack(fill="x", padx=8)
            if self.zombie_version.get() == 'V17.1' and self.part_frame():
                ttk.Button(win, text='V17.1 高级标注', command=lambda: self.part_edit(win)).pack(fill='x', padx=8)
            status = self.frames[self.index].get("zombie_detection_status")
            ttk.Label(win, text={"detected": "当前帧已运行检测", "predicted": "当前帧仅轨迹预测"}.get(
                status, "当前帧僵尸检测未运行"), padding=8).pack()

    def review_queue_path(self):
        if self.external_zombie_queue is not None:
            return self.external_zombie_queue
        directory = self.review.dataset.root
        expanded = directory/"review-queue-expanded.json"
        return expanded if expanded.is_file() else directory/"review-queue.json"

    def zombie_queue(self, parent):
        queue = read_json(self.review_queue_path())
        if (queue["source_sha256"] != self.review.source["sha256"] or queue.get('source_id', self.review.source['source_id']) != self.review.source['source_id']):
            messagebox.showerror("核验队列", "队列与当前录像哈希不一致。", parent=parent)
            return
        win = tk.Toplevel(parent)
        win.title("逐帧核验队列")
        actions = ttk.Frame(win)
        actions.pack(side='bottom',fill='x',padx=6,pady=4)
        table = tk.Listbox(win, width=76, height=18)
        scrollbar = ttk.Scrollbar(win, orient="vertical", command=table.yview)
        table.configure(yscrollcommand=scrollbar.set)
        table.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        tasks = []
        identities = {(f['pts'],f['video_time_us']):i for i,f in enumerate(self.frames)}
        receipt_folder = self.review.dataset.root/'annotations'/'complete-region-v17.1'
        completed = {}
        receipts = sorted((read_json(p) for p in receipt_folder.glob('*.json')),key=lambda r:r['created_at'])
        for r in receipts:
            if r['source_sha256']==queue['source_sha256'] and r['source_id']==self.review.source['source_id']:
                completed[(r['kind'],r['pts'],r.get('end_pts'))]=r['status']
        for group, entries in queue["groups"].items():
            for item in entries:
                stamp = item["video_time_us"]
                tasks.append(dict(kind='frame',pts=item.get('pts'),stamp=stamp))
                status = completed.get(('frame',item.get('pts'),None),'待核验')
                hint = f" · 检出 {item['detected']}" if 'detected' in item else f" · {status}"
                table.insert("end", f"{QUEUE_NAMES.get(group, group)} · {stamp/1e6:.3f}s · 帧 {item['frame_id']}{hint}")
        for item in queue.get('sequences', []):
            tasks.append(dict(kind='sequence',pts=item['start_pts'],stamp=item['start_us'],
                              end_pts=item['end_pts'],end_us=item['end_us']))
            status=completed.get(('sequence',item['start_pts'],item['end_pts']),'待核验')
            table.insert('end', f'连续核验 · {item["start_us"]/1e6:.3f}–{item["end_us"]/1e6:.3f}s · {status}')

        def goto(_event=None,end=False):
            if not (selection := table.curselection()):
                return
            item=tasks[selection[0]]
            if item['pts'] is None:
                self.jump_time(item['stamp']/1e6)
                return
            point = ((item['end_pts'],item['end_us']) if end and item['kind']=='sequence' else (item['pts'],item['stamp']))
            if point not in identities:
                messagebox.showerror('核验队列','找不到已登记的精确原 PTS。',parent=win)
                return
            self.pause()
            self.request(identities[point])

        def save_receipt():
            if not (selection := table.curselection()):
                return
            i=selection[0]
            item=tasks[i]
            frame=self.frames[self.index]
            key=(frame['pts'],frame['video_time_us'])
            if key not in ((item['pts'],item['stamp']),(item.get('end_pts'),item.get('end_us'))) or not self.author.get().strip():
                messagebox.showerror('完整区标注','请先定位到这条任务的原 PTS，并填写标注人。',parent=win)
                return
            status=choice.get()
            wording= '请确认整段序列的可判读实体及状态均已人工复核。' if item['kind']=='sequence' else '请确认已检查整个棋盘，可判读目标及漏检均已处理。'
            if not messagebox.askyesno('确认人工核验',wording,parent=win):
                return
            receipt_folder.mkdir(parents=True,exist_ok=True)
            atomic_json(receipt_folder/(uuid4().hex+'.json'),dict(**item,status=status,
                source_sha256=queue['source_sha256'],source_id=self.review.source['source_id'],
                author=self.author.get().strip(),created_at=datetime.now(timezone.utc).isoformat()))
            old=table.get(i).rsplit(' · ',1)[0]
            table.delete(i)
            table.insert(i,old+' · '+status)
            table.selection_set(i)

        table.bind("<Double-Button-1>", goto)
        table.bind("<Return>", goto)
        ttk.Button(actions,text='跳到原 PTS',command=goto).pack(side='left',padx=3)
        if queue.get('schema')=='pvz-complete-region-queue-1':
            ttk.Button(actions,text='跳到序列末帧',command=lambda:goto(end=True)).pack(side='left',padx=3)
            choice=tk.StringVar(value='完成')
            ttk.Combobox(actions,textvariable=choice,values=('完成','画面不可判读','待返工'),
                         width=10,state='readonly').pack(side='left',padx=3)
            ttk.Button(actions,text='确认保存人工核验',command=save_receipt).pack(side='left',padx=3)

    def export_zombie_boxes(self, parent):
        path = filedialog.askdirectory(title="选择 COCO 标注导出位置", parent=parent)
        if not path:
            return
        from ..review.export_zombies import export

        review = self.review
        target = Path(path)/("zombie-labels-"+uuid4().hex[:10])
        self.background(lambda: export(review, target),
                        lambda report: self.status.set(f"已导出 {report['boxes']} 个确认可见的僵尸框"),
                        "核对原始 PTS 并导出僵尸标注")

    def draw_zombies(self):
        if self.zombie_version.get() in ('A','C-Basic'):
            self.draw_part_predictions()
            snapshot=self.part_frame()
            if snapshot is not None and self.zombie_options["敌情汇总"].get():
                counts=[sum(e.get("lane")==r for e in snapshot['entities']) for r in range(1,7)]
                self.board.create_text(7,4,text=' · '.join(f'{r}路 {n}' for r,n in enumerate(counts,1)),
                                       fill='#f5d36c',anchor='nw')
            return
        if self.zombie_version.get() == "V17.1":
            self.draw_part_predictions()
            return
        sx, sy = self.display_scale
        ox, oy = self.display_offset
        for row in self.zombie_rows:
            box = value(row, "raw_bounds")
            inferred = row["track_status"] == "predicted"
            if not box or inferred and not self.zombie_options["推断及遮挡"].get():
                continue
            x1, y1, x2, y2 = box
            points = ox+x1/sx, oy+y1/sy, ox+x2/sx, oy+y2/sy
            color = "#f7a266" if inferred else "#75e6a1" if row["track_status"] == "manual" else "#f5d36c"
            if self.zombie_options["框"].get():
                self.video.create_rectangle(*points, outline=color, dash=(4,2) if inferred else (), width=2)
            labels = []
            if self.zombie_options["类别"].get():
                labels.append(NAMES.get(row.get("class_slug"), "未知"))
            if self.zombie_options["轨迹编号"].get() and row.get("track_id"):
                labels.append("#"+row["track_id"])
            if self.zombie_options["路线"].get() and value(row, "row"):
                labels.append(f'R{value(row, "row")}')
            if self.zombie_options["置信度"].get() and row.get("detection_score") is not None:
                labels.append(f'{row["detection_score"]:.0%}')
            pose = value(row, "phase")
            if pose and self.zombie_options["行为"].get() and pose != "moving":
                labels.append(pose)
            if inferred:
                labels.append("预测")
            if labels:
                self.video.create_text(points[0]+2, points[1]+1, text=" ".join(labels),
                                       anchor="nw", fill=color, font=("Microsoft YaHei", 9, "bold"))
        if self.zombie_options["敌情汇总"].get():
            if self.zombie_version.get() == 'V17.2' and self.frames[self.index].get('zombie_detection_status')!='detected':
                self.board.create_text(7,4,text='当前 PTS 无敌情样本',fill='#f5d36c',anchor='nw')
                return
            values = []
            for route in range(1, 7):
                items = [row for row in self.zombie_rows if value(row, "row") == route]
                direct = sum(row["track_status"] in ("detected", "manual") for row in items)
                values.append(f"{route}路 {direct}+{len(items)-direct}")
            self.board.create_text(7, 4, text=" · ".join(values), fill="#f5d36c", anchor="nw")

    def strategy_jumps(self, parent):
        path=self.review.dataset.root/'strategy-navigation.json'
        items=read_json(path) if path.is_file() else []
        window=tk.Toplevel(parent)
        window.title('策略事件与失败案例')
        listing=tk.Listbox(window,width=58,height=14)
        listing.pack(fill='both',expand=True,padx=8,pady=8)
        names=dict(plant_candidate='种植候选',fire_cob_candidate='开炮候选',
                   shovel_candidate='铲除候选',digger_review='左侧矿工漏检')
        for item in items:
            listing.insert('end',f"{item['seconds']:.3f} s  {names.get(item['kind'],item['kind'])}")
        def jump(_=None):
            if listing.curselection():
                self.jump_time(items[listing.curselection()[0]]['seconds'])
        listing.bind('<Double-Button-1>',jump)
        ttk.Button(window,text='跳转',command=jump).pack(pady=(0,8))

    def open_part_predictions(self, parent):
        path = filedialog.askopenfilename(title="选择 V17.1 预测 JSON", parent=parent, filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            self.load_part_predictions(Path(path))
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("V17.1 结果", str(exc), parent=parent)

    def load_part_predictions(self, path):
        if not self.review:
            raise ValueError("请先打开 V17 结果目录。")
        data = read_json(path)
        if data['source_sha256'] != self.review.source['sha256'] or data['schema'] != 'pvz-part-predictions-1':
            raise ValueError("预测格式或原始媒体 SHA-256 不一致。")
        rows = {tuple((r['pts'], r['video_time_us'])): r for r in data['frames']}
        if len(rows) != len(data['frames']):
            raise ValueError("预测记录存在重复 PTS。")
        self.part_predictions = (data['source_sha256'], rows)
        self.zombie_version.set('V17.1')
        self.redraw()

    def part_frame(self):
        mode=self.zombie_version.get()
        if mode in ('A','C-Basic') and self.review and self.review.strategy_candidate:
            path=self.review.dataset.root/f'comparison-{mode}.json'
            if not path.is_file():
                return None
            if not hasattr(self,'strategy_comparisons'):
                self.strategy_comparisons={}
            if path not in self.strategy_comparisons:
                data=read_json(path)
                if data['source_sha256']!=self.review.source['sha256']:
                    return None
                self.strategy_comparisons[path]={(r['pts'],r['video_time_us']):r for r in data['frames']}
            frame=self.frames[self.index]
            return self.strategy_comparisons[path].get((frame['pts'],frame['video_time_us']))
        if (self.part_predictions is None or not self.review or
                self.part_predictions[0] != self.review.source['sha256']):
            return None
        frame = self.frames[self.index]
        original = self.part_predictions[1].get((frame['pts'], frame['video_time_us']))
        if original is None or self.view_mode.get() != '人工结果':
            return original
        result = deepcopy(original)
        revisions = self.review.dataset.root/'annotations'/'parts-v17.1'
        rows = [read_json(path) for path in revisions.glob('*.json')]
        for change in sorted(rows, key=lambda item: item['created_at']):
            if (change['source_sha256'], change['pts'], change['video_time_us']) != (
                    self.review.source['sha256'], frame['pts'], frame['video_time_us']):
                continue
            self.apply_part_edit(result, change)
        return result

    @staticmethod
    def apply_part_edit(result, change):
        entities = result['entities']
        parts = result['parts']
        kind, entity, target = change['kind'], change['entity'], change['target']
        if kind == 'merge':
            entities[:] = [item for item in entities if item['id'] != entity]
            for item in parts:
                if item.get('parent') == entity:
                    item['parent'] = target
        elif kind == 'part_parent':
            for item in parts:
                if item['id'] == entity:
                    item['parent'] = target or None
        elif kind == 'unknown':
            for item in entities:
                if item['id'] == entity:
                    item['class_slug'] = None
                    item['review'] = 'unknown_confirmed'
        elif kind in ('add', 'split'):
            entities.append(dict(id=change['revision_id'], box=change['box'], score=1.,
                                 class_slug=change['category'], review=kind, split_from=entity or None))
        elif kind == 'debris':
            parts.append(dict(id=change['revision_id'], box=change['box'], score=1., parent=None,
                              category=change['category'], review='negative'))

    def part_edit(self, parent, chosen=None):
        result = self.part_frame()
        if not result or self.raw_image is None:
            return
        self.pause()
        win = tk.Toplevel(parent)
        win.title('V17.1 高级标注')
        entities = {e['id'] for e in result['entities']}
        parts = {p['id'] for p in result['parts']}
        names = {'合并两个实体': 'merge', '拆出另一个实体': 'split', '修正零件归属': 'part_parent',
                 '添加漏检': 'add', '标注脱落或碎片': 'debris', '确认类型未知': 'unknown'}
        operation = tk.StringVar(value='修正零件归属' if chosen in parts else
                                 '确认类型未知' if chosen in entities else '添加漏检')
        entity = tk.StringVar(value=chosen or '')
        target = tk.StringVar()
        bounds = tk.StringVar()
        category = tk.StringVar(value='未知类型')
        ttk.Combobox(win, textvariable=operation, values=tuple(names), state='readonly').pack(fill='x', padx=8)
        for label, variable, values in (('实体或零件编号', entity, sorted(entities | parts)),
                ('目标实体编号（零件可以解除归属）', target, sorted(entities)),
                ('原画面框 x1 y1 x2 y2', bounds, ()),
                ('人工类别', category, ('未知类型', *NAMES.values(), '脱落头部', '脱落装备', '死亡碎片'))):
            ttk.Label(win, text=label).pack(anchor='w', padx=8)
            ttk.Combobox(win, textvariable=variable, values=values, width=40).pack(fill='x', padx=8)

        def confirm():
            try:
                kind, left, right = names[operation.get()], entity.get(), target.get()
                box = [float(v) for v in bounds.get().split()] if bounds.get() else None
                h, w = self.raw_image.shape[:2]
                if kind in ('add', 'split', 'debris') and (not box or len(box) != 4 or not (
                        0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)):
                    raise ValueError('请填写原画面范围内的有效框。')
                if kind in ('merge', 'split', 'unknown') and left not in entities:
                    raise ValueError('请选择有效实体编号。')
                if kind == 'merge' and (right not in entities or left == right):
                    raise ValueError('请选择另一个有效实体编号。')
                if kind == 'part_parent' and (left not in parts or right and right not in entities):
                    raise ValueError('请选择有效零件及父实体。')
                negatives = {'脱落头部': 'detached_head', '脱落装备': 'detached_equipment', '死亡碎片': 'death_debris'}
                slug = next((value for value, name in NAMES.items() if name == category.get()), None)
                if kind == 'debris':
                    slug = negatives.get(category.get())
                    if not slug:
                        raise ValueError('请选择一种脱落或碎片类别。')
                stamp = self.frames[self.index]
                revision = uuid4().hex
                folder = self.review.dataset.root/'annotations'/'parts-v17.1'
                folder.mkdir(parents=True, exist_ok=True)
                atomic_json(folder/(revision+'.json'), dict(revision_id=revision, kind=kind, entity=left,
                    target=right, box=box, category=slug, source_sha256=self.review.source['sha256'],
                    pts=stamp['pts'], video_time_us=stamp['video_time_us'], author=self.author.get(),
                    created_at=datetime.now(timezone.utc).isoformat()))
            except (ValueError, OSError) as exc:
                messagebox.showerror('V17.1 标注', str(exc), parent=win)
                return
            self.view_mode.set('人工结果')
            self.redraw()
            win.destroy()

        ttk.Button(win, text='确认保存人工修订', command=confirm).pack(fill='x', padx=8, pady=6)

    def draw_part_predictions(self):
        import numpy as np
        from pycocotools import mask as coco_mask

        result = self.part_frame()
        if result is None:
            self.video.create_text(10, 10, anchor='nw', fill='#f5d36c', text='当前 PTS 没有该配置的预测')
            return
        sx, sy = self.display_scale
        ox, oy = self.display_offset
        shown = lambda name: self.zombie_options[name].get()

        def point(x, y):
            return ox+x/sx, oy+y/sy

        def bounds(box):
            return (*point(*box[:2]), *point(*box[2:]))

        entities = {item['id']: item for item in result['entities']}
        if shown('可见掩码') or shown('遮挡区域'):
            h, w = self.raw_image.shape[:2]
            overlay = np.zeros((h, w, 4), dtype=np.uint8)
            masks = [(e.get('mask'), (81, 204, 236, 82)) for e in entities.values()] if shown('可见掩码') else []
            if shown('遮挡区域'):
                masks.append((result.get('uncertain_mask'), (241, 162, 92, 112)))
            for mask, color in masks:
                if mask and tuple(mask['size']) == (h, w):
                    overlay[coco_mask.decode(mask).astype(bool)] = color
            image = Image.fromarray(overlay).resize((round(w/sx), round(h/sy)), Image.Resampling.NEAREST)
            self.part_mask_photo = ImageTk.PhotoImage(image)
            self.video.create_image(ox, oy, image=self.part_mask_photo, anchor='nw')
        for item in entities.values():
            p = bounds(item['box'])
            color = '#72d9ed' if item.get('class_slug') else '#eeb879'
            if shown('框'):
                self.video.create_rectangle(*p, outline=color, width=2)
            label = NAMES.get(item.get('class_slug'), '未知类型') if shown('类别') else ''
            if shown('置信度'):
                label = f'{label} {item["score"]:.0%}'.strip()
            if shown('轨迹编号') and item.get('track_id') is not None:
                label = f'{label} #{item["track_id"]}'.strip()
            if label:
                badge = getattr(self, "badge", None)
                if badge is not None:
                    badge(p,label,color,tags=("prediction",))
                else:
                    self.video.create_text(p[0]+2, p[1]+1, text=label, anchor='nw', fill=color)
            if shown('地面锚点') and item.get('anchor'):
                x, y = point(*item['anchor'])
                self.video.create_oval(x-3, y-3, x+3, y+3, fill=color)
                if item.get('lane'):
                    self.video.create_text(x+6, y, anchor='w', fill=color, text=f'R{item["lane"]}')
            if shown('历史轨迹') and len(item.get('trajectory', [])) >= 2:
                self.video.create_line(*(v for coords in item['trajectory'] for v in point(*coords)), fill=color)
        if shown('零件框') or shown('父实例连线'):
            for item in result['parts']:
                p = bounds(item['box'])
                if shown('零件框'):
                    self.video.create_rectangle(*p, outline='#a9efb2')
                parent = entities.get(item.get('parent'))
                if shown('父实例连线') and parent:
                    q = bounds(parent.get('amodal') or parent['box'])
                    self.video.create_line((p[0]+p[2])/2, (p[1]+p[3])/2, (q[0]+q[2])/2, (q[1]+q[3])/2,
                                           fill='#a9efb2')

    def click_zombie(self, event):
        if self.zombie_version.get() in ('V17.1','A','C-Basic'):
            result = self.part_frame()
            if result:
                x = (event.x-self.display_offset[0])*self.display_scale[0]
                y = (event.y-self.display_offset[1])*self.display_scale[1]
                matches = [e for e in result['entities'] if e['box'][0] <= x <= e['box'][2] and e['box'][1] <= y <= e['box'][3]]
                if matches:
                    self.part_entity_details(max(matches, key=lambda item: item['score']), result)
            return
        if not self.zombie_rows or not self.zombie_options["框"].get() or self.raw_image is None:
            return
        x = (event.x-self.display_offset[0])*self.display_scale[0]
        y = (event.y-self.display_offset[1])*self.display_scale[1]
        matches = []
        for row in self.zombie_rows:
            box = value(row, "raw_bounds")
            if box and box[0] <= x <= box[2] and box[1] <= y <= box[3]:
                matches.append(((box[2]-box[0])*(box[3]-box[1]), row))
        if matches:
            self.zombie_edit(min(matches, key=lambda item: item[0])[1], self.root)

    def part_entity_details(self, entity, result):
        self.pause()
        win = tk.Toplevel(self.root)
        win.title('V17.1 僵尸详情')
        parts = [p['category'] for p in result['parts'] if p.get('parent') == entity['id']]
        text = '\n'.join((NAMES.get(entity.get('class_slug'), '未知类型'),
            '历史类型　'+NAMES.get(entity.get('historical_class'), '未知'),
            '可见零件　'+('、'.join(parts) or '未知'),
            '当前装备　'+('、'.join(entity.get('equipment', [])) or '未知'),
            '状态　'+str(entity.get('state') or '未知'),
            f'轨迹观测　{len(entity.get("trajectory", []))}'))
        ttk.Label(win, text=text, padding=10, justify='left').pack()
        ttk.Button(win, text='高级标注', command=lambda: self.part_edit(win, entity['id'])).pack(fill='x')

    def zombie_edit(self, row, parent):
        if not self.review or self.raw_image is None:
            return
        self.pause()
        frame = self.frames[self.index]
        win = tk.Toplevel(parent)
        win.title("僵尸证据")
        selected = row or {}
        current = NAMES.get(selected.get("class_slug"), "待选择")
        track = selected.get("track_id") or selected.get("entity_id") or "review-" + uuid4().hex[:10]
        box = value(selected, "raw_bounds")
        if box:
            image = Image.fromarray(self.raw_image[..., ::-1]).crop(tuple(map(int, box)))
            image.thumbnail((230, 200))
            image = ImageTk.PhotoImage(image)
            panel = ttk.Label(win, image=image)
            panel.image = image
            panel.pack()
        lane = value(selected, "row")
        phase = value(selected, "phase")
        recent = value(selected, "last_reliable_us")
        gear = "、".join(item["kind"] for item in value(selected, "equipment") or []) or "未知"
        occlusion = value(selected, "occlusion")
        message = (f"{current} · #{track} · {selected.get('track_status', '人工新增')}\n"
                   f"路线 {lane or '未知'} · 行为 {phase or '未知'} · 装备 {gear}")
        if row:
            message += "\n可见遮挡 " + ("未知" if occlusion is None else f"{occlusion:.0%}")
            for title,key in (("主体","detection_score"),("类别","class_score"),("可判读性","observable")):
                if selected.get(key) is not None:
                    message += f" · {title} {selected[key]:.0%}"
        if recent is not None:
            message += f" · 最近可靠证据 {recent/1e6:.3f}s"
        ttk.Label(win, text=message, padding=8, justify="left").pack(fill="x")
        choice = tk.StringVar(value=current)
        if box:
            fid = frame["frame_id"]
            proposals = self.review.dataset.rows("zombie_detections", frame_id=fid,
                filters=[("frame_id", "=", fid)], columns=["class_slug", "raw_box", "confidence"])
            ranked = {}
            for proposal in proposals:
                if proposal["raw_box"] and iou(box, proposal["raw_box"]) >= .35:
                    code = proposal["class_slug"]
                    ranked[code] = max(ranked.get(code, 0), proposal["confidence"])
            if ranked:
                candidates = ttk.Frame(win)
                candidates.pack(fill="x", padx=8)
                for code, score in sorted(ranked.items(), key=lambda item: -item[1])[:4]:
                    title = NAMES.get(code)
                    if title is None:
                        continue
                    ttk.Button(candidates, text=f"{title} {score:.0%}",
                               command=lambda name=title: choice.set(name)).pack(side="left")
            traces = []
            for past in range(max(0, self.index-24), self.index, 6):
                previous = self.frames[past]
                if previous["episode_id"] != frame["episode_id"]:
                    continue
                item = next((obj for obj in self.review.zombie_tracks(previous,
                    manual=self.view_mode.get() == "人工结果") if obj["track_id"] == track), None)
                if item:
                    traces.append(f"{previous['video_time_us']/1e6:.2f}s R{value(item, 'row') or '?'} " +
                                  ("预测" if item['track_status'] == 'predicted' else "有框"))
            if traces:
                ttk.Label(win, text="近期轨迹 · " + " · ".join(traces), padding=8).pack(fill="x")
        ttk.Combobox(win, values=tuple(NAMES.values()), textvariable=choice,
                     state="readonly", width=30).pack(padx=8)
        bbox = tk.StringVar(value=" ".join(str(round(pixel)) for pixel in box) if box else "")
        route = tk.StringVar(value=str(lane or ""))
        behavior = tk.StringVar(value=phase or "")
        clear = tk.BooleanVar()
        for name, variable in (("原画面框 x1 y1 x2 y2", bbox), ("路线 1–6，可空", route)):
            ttk.Label(win, text=name).pack(anchor="w", padx=8)
            ttk.Entry(win, textvariable=variable).pack(fill="x", padx=8)
        ttk.Combobox(win, textvariable=behavior, values=("", *POSES), state="readonly").pack(fill="x", padx=8)
        ttk.Checkbutton(win, variable=clear, text="可确认该实例清晰可见").pack(anchor="w", padx=8)

        def save(kind, target=None):
            try:
                coords = [float(pixel) for pixel in bbox.get().split()] if bbox.get() else None
                h, w = self.raw_image.shape[:2]
                if coords and (len(coords) != 4 or not 0 <= coords[0] < coords[2] <= w or
                               not 0 <= coords[1] < coords[3] <= h):
                    raise ValueError("检测框须完全位于原画面内。")
                slug = next((code for code, name in NAMES.items() if name == choice.get()), None)
                positive = kind in ("add", "update")
                if positive and (slug is None or coords is None):
                    raise ValueError("请选择类别并记录原画面框。")
                r = int(route.get()) if route.get() else None
                if r is not None and r not in range(1, 7):
                    raise ValueError("路线须在 1 到 6 之间。")
                self.review.save_zombie_review(frame, kind=kind, track_id=track, class_slug=slug,
                    raw_box=coords, row=r, behavior=behavior.get() or None, target_track_id=target,
                    author=self.author.get(), training_visible=clear.get() and positive)
            except (ValueError, OSError, RuntimeError) as exc:
                messagebox.showerror("标注保存", str(exc), parent=win)
                return
            self.view_mode.set("人工结果")
            self.zombie_rows = self.review.zombie_tracks(frame, manual=True)
            self.redraw()
            self.status.set("已保存并回读僵尸标注" + (" · 可见性已确认" if clear.get() else " · 训练可见性待确认"))
            win.destroy()

        ttk.Button(win, text="确认并保存", command=lambda: save("update" if row else "add")).pack(fill="x", padx=8)
        if row:
            ttk.Button(win, text="删除错误检测", command=lambda: save("delete")).pack(fill="x", padx=8)
            ttk.Button(win, text="从此帧分割轨迹", command=lambda: save(
                "split", "split-"+uuid4().hex[:10])).pack(fill="x", padx=8)

            def merge():
                options = {item["track_id"] for item in self.zombie_rows if item["track_id"] != track}
                target = simpledialog.askstring("合并轨迹", "确认同一僵尸的编号 · " + "、".join(sorted(options)), parent=win)
                if target in options:
                    save("merge", target)
            ttk.Button(win, text="合并已确认轨迹", command=merge).pack(fill="x", padx=8)

    def segment_menu(self, parent):
        if not self.review or not self.review.scene_segments:
            return
        items = self.review.scene_segments
        win = tk.Toplevel(parent)
        win.title("原视频与有效片段")
        table = tk.Listbox(win, width=106, height=14)
        table.pack(fill="both", expand=True)
        for item in items:
            mode = PHASE_NAMES.get(item["scene_type"], item["scene_type"])
            table.insert("end", f"{item['start_us']/1e6:.3f}–{item['end_us']/1e6:.3f}s · {mode} · "
                         f"旗 {item['flags_start'] or '?'}–{item['flags_end'] or '?'} · "
                         f"{item['continuity']} · {item['frames']} 帧")

        def chosen():
            return items[table.curselection()[0]] if table.curselection() else None

        def jump(_event=None):
            if row := chosen():
                self.jump_time(row["start_us"]/1e6)

        override = self.review.dataset.root/"annotations"/"scene-overrides.json"

        def correct():
            row = chosen()
            if row is None or not self.review.source.get("sha256"):
                return
            kind = simpledialog.askstring("修正片段", "场景 · " + " / ".join(PHASE_NAMES),
                                          initialvalue=row["scene_type"], parent=win)
            if kind not in PHASE_NAMES:
                return
            override.parent.mkdir(parents=True, exist_ok=True)
            records = read_json(override) if override.exists() else dict(sha256=self.review.source["sha256"],
                                                                          reviewed_scenes=[])
            records["reviewed_scenes"] = [r for r in records["reviewed_scenes"] if r["start_us"] != row["start_us"]]
            records["reviewed_scenes"].append(dict(start_us=row["start_us"], end_us=row["end_us"]+1, kind=kind,
                evidence=["reviewed_segment:"+row["segment_id"]], author=self.author.get(), target=kind == "battle"))
            atomic_json(override, records)
            self.status.set("片段分类已保存")

        def rerun():
            row = chosen()
            if row is None or not self.source:
                return
            from ..recognition.bundles import model_args
            target = self.review.dataset.root.parent/("segment-"+uuid4().hex[:10])
            source_sha256 = self.review.source["sha256"]
            scene = read_json(override) if override.is_file() else dict(sha256=source_sha256, reviewed_scenes=[])
            if not any(item["start_us"] == row["start_us"] for item in scene["reviewed_scenes"]):
                scene["reviewed_scenes"].append(dict(start_us=row["start_us"], end_us=row["end_us"]+1,
                    kind=row["scene_type"], evidence=row["mode_evidence"], target=row["target_mode"]))
            selection = target.with_suffix(".scene.json")
            atomic_json(selection, scene)
            command = [sys.executable, "-B", "-m", "video_data.extract", "--input", self.source,
                       "--output", str(target), "--start-time", str(row["start_us"]/1e6),
                       "--end-time", str((row["end_us"]+1)/1e6), *model_args("V17"), "--scene-profile", str(selection)]
            if row.get("calibration_json"):
                import json
                calibration = target.with_suffix(".calibration.json")
                atomic_json(calibration, json.loads(row["calibration_json"]))
                command.extend(("--calibration", str(calibration)))
            self.background(lambda: subprocess.run(command, check=True, capture_output=True, text=True),
                            lambda _: self.open(dataset=target), "正在重新识别选定片段")

        table.bind("<Double-Button-1>", jump)
        ttk.Button(win, text="修正分类", command=correct).pack(fill="x")
        ttk.Button(win, text="重新识别选定片段", command=rerun).pack(fill="x")
