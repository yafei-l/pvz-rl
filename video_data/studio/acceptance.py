"""Read-only cached CPU acceptance mode for the video workbench."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from .review_truth import (COLORS, LAYERS, NATIVE, OBSERVATION, OPTICAL, PREDICTION,
                           cell_box, cell_text, outline, paint_review_board, truth_labels, unknown_groups)
from .zombies import NAMES, ZombieControls

MODELS = ('A','C-Full','C-NoTiles','C-NoParts','C-NoTrack','C-Basic')
OPTIONS = ('框','类别','零件框','可见掩码','父实例连线','轨迹编号','置信度','地面锚点','历史轨迹','遮挡区域','真值','原始候选')
GROUPS = {'sparse':'普通稀疏','dense':'密集重叠','rare':'小目标及重点类别','effects':'强特效','negative':'负例'}


def load_rows(path):
    if not path.is_file():
        return
    with gzip.open(path,'rt',encoding='utf8') as stream:
        yield from (json.loads(line) for line in stream)


class Acceptance:
    draw_part_predictions = ZombieControls.draw_part_predictions

    def __init__(self,root,folder,configuration):
        self.root,self.folder=root,folder.resolve()
        options = self.folder/"acceptance-models.json"
        models = tuple(json.loads(options.read_text(encoding="utf8"))["models"]) if options.is_file() else MODELS
        self.rows=[]
        self.cases=defaultdict(list)
        for name in ('native','real','native-tracks','imp','history'):
            for row in load_rows(self.folder/f'{name}.jsonl.gz'):
                scene=GROUPS.get(row['scene'],row['scene'])
                label=f"{row['clip']}  {scene}" if row.get('clip') else (
                    f"原生  {scene}" if name in ('native','imp') else f"真实静态  {scene}")
                self.cases[label].append(len(self.rows))
                self.rows.append(row)
        if not self.rows:
            raise ValueError('验收目录没有预计算结果')
        views = [NATIVE, OPTICAL] if any(row.get('v175_optical') for row in self.rows) else []
        models = tuple(model for model in models if model not in views)
        self.models = (*views, *(models or (PREDICTION,)))
        if configuration not in self.models:
            raise ValueError(f'未知识别配置 {configuration}')
        self.labels=list(self.cases)
        self.case=tk.StringVar(value=self.labels[0])
        self.configuration=tk.StringVar(value=configuration)
        defaults = {'框', '类别'}
        self.zombie_options={name:tk.BooleanVar(value=name in defaults) for name in OPTIONS}
        self.compare_optical = tk.BooleanVar()
        self.show_unknown = tk.BooleanVar()
        self.right_title = tk.StringVar()
        self.status=tk.StringVar()
        self.clock=tk.StringVar()
        self.timer=None
        self.index=0
        self.cached_path=None
        self.raw_image=None
        root.title('PVZ-RL 视频工作台 · C 本地验收')
        root.geometry('1400x860')
        controls=ttk.Frame(root,padding=(8,8,8,3))
        controls.pack(fill='x')
        fields=(('案例',self.case,self.labels,self.change_case,32),
                ('显示模式 / 模型',self.configuration,self.models,self.draw,15))
        for title,var,values,command,width in fields:
            ttk.Label(controls,text=title).pack(side='left')
            picker=ttk.Combobox(controls,textvariable=var,values=values,width=width,state='readonly')
            picker.pack(side='left',padx=(3,8))
            picker.bind('<<ComboboxSelected>>',lambda _,callback=command:callback())
        for title, callback in (('上一案例',lambda:self.step_case(-1)),('下一案例',lambda:self.step_case(1)),
                                ('上一帧',lambda:self.step(-1)),('下一帧',lambda:self.step(1)),
                                ('播放',self.play),('暂停',self.pause)):
            ttk.Button(controls,text=title,command=callback).pack(side='left')
        ttk.Entry(controls,textvariable=self.clock,width=9).pack(side='left',padx=(8,2))
        ttk.Button(controls,text='跳到秒',command=self.seek).pack(side='left')
        advanced=ttk.Frame(root,padding=(8,0,8,3))
        advanced.pack(fill='x')
        for name in OPTIONS:
            if name not in ('类别','遮挡区域','地面锚点','历史轨迹'):
                label = '叠加原生真值' if name == '真值' else name
                ttk.Checkbutton(advanced,text=label,variable=self.zombie_options[name],command=self.draw).pack(side='left')
        ttk.Checkbutton(advanced,text='叠加光学真值',variable=self.compare_optical,command=self.draw).pack(side='left')
        ttk.Checkbutton(advanced,text='显示未知/遮挡',variable=self.show_unknown,command=self.draw).pack(side='left')
        ttk.Label(root,textvariable=self.status,padding=(8,3)).pack(anchor='w')
        body=ttk.Panedwindow(root,orient='horizontal')
        body.pack(fill='both',expand=True,padx=8,pady=5)
        self.original = self.pane(body,'原画面')
        self.video = self.pane(body,self.right_title)
        self.detail=tk.StringVar(value='点击右侧棋盘格位或实例查看详情。')
        ttk.Label(root,textvariable=self.detail,padding=8,wraplength=1250,justify='left').pack(fill='x')
        self.video.bind('<Button-1>',self.click)
        self.draw()

    def pane(self,body,title):
        frame=ttk.Frame(body)
        body.add(frame,weight=1)
        heading = {"text":title} if isinstance(title,str) else {"textvariable":title}
        ttk.Label(frame,padding=5,**heading).pack(anchor='w')
        canvas=tk.Canvas(frame,background='#131a20',width=600,height=460,highlightthickness=0)
        canvas.pack(fill='both',expand=True)
        canvas.bind('<Configure>',lambda _:self.draw())
        return canvas

    def current(self):
        return self.rows[self.cases[self.case.get()][self.index]]

    def change_case(self):
        self.pause()
        self.index=0
        self.draw()

    def step_case(self,change):
        index=self.labels.index(self.case.get())
        self.case.set(self.labels[(index+change)%len(self.labels)])
        self.change_case()

    def step(self,change):
        self.pause()
        self.index=max(0,min(len(self.cases[self.case.get()])-1,self.index+change))
        self.draw()

    def seek(self):
        try:
            target=round(float(self.clock.get())*1e6)
        except (ValueError,OverflowError):
            messagebox.showerror('时间戳','请输入有效的原始播放秒数。',parent=self.root)
            return
        indices=self.cases[self.case.get()]
        self.pause()
        self.index=min(range(len(indices)),key=lambda i:abs(self.rows[indices[i]]['pts_us']-target))
        self.draw()

    def play(self):
        row=self.current()
        if self.timer is not None or not row.get('clip'):
            return
        indices=self.cases[self.case.get()]
        if self.index==len(indices)-1:
            self.index=0
            self.draw()
        if len(indices)>1:
            self.schedule()

    def schedule(self):
        indices=self.cases[self.case.get()]
        if self.index+1<len(indices):
            gap=self.rows[indices[self.index+1]]['pts_us']-self.current()['pts_us']
            self.timer=self.root.after(max(10,round(gap/1000)),self.advance)

    def advance(self):
        self.timer=None
        self.index+=1
        self.draw()
        self.schedule()

    def pause(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer=None

    def part_frame(self):
        row=self.current()
        result=row['configs'].get(self.configuration.get())
        if result is None:
            return None
        return dict(result,entities=[e for e in result['entities'] if e['score']>=.5 or e.get('track_id') is not None])

    def draw(self):
        if not hasattr(self,'video'):
            return
        row=self.current()
        path=self.folder/row['local_image'] if row.get('local_image') else Path(row['image'])
        if path!=self.cached_path:
            image=cv2.imread(str(path))
            if image is None:
                raise OSError(path)
            self.raw_image=image
            self.cached_path=path
        self.photos=[]
        source=Image.fromarray(cv2.cvtColor(self.raw_image,cv2.COLOR_BGR2RGB))
        for canvas in (self.original,self.video):
            cw,ch=(max(canvas.winfo_width(),1),max(canvas.winfo_height(),1))
            if cw==1 or ch==1:
                cw,ch=600,460
            ratio=min(cw/source.width,ch/source.height)
            w,h=max(1,round(source.width*ratio)),max(1,round(source.height*ratio))
            scale=(source.width/w,source.height/h)
            offset=((cw-w)/2,(ch-h)/2)
            canvas.delete('all')
            photo=ImageTk.PhotoImage(source.resize((w,h),Image.Resampling.BILINEAR),master=self.root)
            self.photos.append(photo)
            canvas.create_image(*offset,image=photo,anchor='nw')
            if canvas is self.video:
                self.display_scale,self.display_offset=scale,offset
        self.clock.set(f"{row['pts_us']/1e6:.3f}")
        self.label_bounds=[]
        view = self.configuration.get()
        cached_board = "effective_plant_masks" in row and view in (NATIVE,OPTICAL)
        if cached_board:
            self.video.delete("all")
            width,height = max(600,self.video.winfo_width()),max(460,self.video.winfo_height())
            paint_review_board(self.video,row,width,height,effective=view==OPTICAL)
            self.right_title.set("实际有效监督" if view==OPTICAL else NATIVE)
            self.status.set(f"{self.index+1}/{len(self.cases[self.case.get()])} · {row['scene']} · 原 PTS {row['pts']}")
            self.detail.set("点击右侧格位可对照原生值、光学标签和实际收录掩码。")
            return
        self.right_title.set(view if view in (NATIVE,OPTICAL,PREDICTION) else f'{PREDICTION} · {view}')
        result=self.part_frame()
        self.detail.set('点击右侧格位可查看原生、光学、可判读性和有效监督掩码。')
        suffix = ''
        if view not in (NATIVE, OPTICAL):
            suffix = ' · 当前帧无模型预测' if result is None else f" · {len(result['entities'])} 个预测实例"
            if result is not None:
                self.draw_part_predictions()
        self.status.set(f"{self.index+1}/{len(self.cases[self.case.get()])}  ·  {row['key']}  ·  原 PTS {row.get('pts',row.get('tick'))}{suffix}")
        modes = {view}
        if self.zombie_options['真值'].get():
            modes.add(NATIVE)
        if self.compare_optical.get():
            modes.add(OPTICAL)
        comparing = NATIVE in modes and OPTICAL in modes or view not in (NATIVE,OPTICAL) and len(modes)>1
        for mode in (NATIVE, OPTICAL):
            if mode not in modes:
                continue
            for kind, box, label in truth_labels(row,mode,NAMES):
                if comparing:
                    label = f'{"原" if mode == NATIVE else "光"} {label}'
                self.box(box,COLORS[kind],label,tags=(mode,kind))
        if OPTICAL in modes and self.show_unknown.get():
            for group in unknown_groups((row.get('v175_optical') or {}).get('cells',())):
                for segment in outline(group):
                    self.video.create_line(*self.canvas_bounds(segment),fill=COLORS['unknown'],width=2,
                                           dash=(5,3),tags=(OPTICAL,'unknown'))
                self.badge(self.canvas_bounds(cell_box(*min(group))),f'部分层未知 · {len(group)} 格',
                           COLORS['unknown'],tags=(OPTICAL,'unknown'))
        if self.zombie_options['原始候选'].get():
            for probe in row.get('probes',[]):
                for source in probe['sources'].values():
                    for candidate in source['candidates'][:2]:
                        self.box(candidate['box'],COLORS['candidate'],f"候选 {candidate['score']:.2f}",
                                 tags=('candidate',))

    def canvas_bounds(self,box):
        sx,sy=self.display_scale
        ox,oy=self.display_offset
        x,y,r,b=box
        return ox+x/sx,oy+y/sy,ox+r/sx,oy+b/sy

    def box(self,box,color,label,tags=()):
        p=self.canvas_bounds(box)
        self.video.create_rectangle(*p,outline=color,width=2,tags=tags)
        self.badge(p,label,color,tags)

    def badge(self,box,label,color,tags=()):
        left,top,_,bottom=box
        width=max(600,self.video.winfo_width())
        height=max(460,self.video.winfo_height())
        text=self.video.create_text(0,0,text=label,anchor='nw',fill='white',
                                    font=('TkDefaultFont',11,'bold'),tags=tags)
        x1,y1,x2,y2=self.video.bbox(text)
        w,h=x2-x1+6,y2-y1+4
        for y in (top+2,top-h-1,bottom-h,bottom+2,top+2+h):
            x=max(1,min(left+2,width-w-1))
            y=max(1,min(y,height-h-1))
            bounds=(x,y,x+w,y+h)
            if any(x<r and x+w>l and y<b and y+h>t for l,t,r,b in self.label_bounds):
                continue
            self.video.coords(text,x+3,y+2)
            background=self.video.create_rectangle(*bounds,fill='#101722',stipple='gray75',
                                                    outline='#000000',tags=tags)
            self.video.tag_lower(background,text)
            self.video.tag_raise(text)
            self.label_bounds.append(bounds)
            return
        self.video.delete(text)

    def click(self,event):
        if "effective_plant_masks" in self.current() and self.configuration.get() in (NATIVE,OPTICAL):
            width,height = max(600,self.video.winfo_width()),max(460,self.video.winfo_height())
            r,c = min(6,1+int(event.y*6/height)),min(9,1+int(event.x*9/width))
            left,top,right,bottom = cell_box(r,c)
            self.cell_detail((left+right)/2,(top+bottom)/2)
            return
        sx,sy=self.display_scale
        ox,oy=self.display_offset
        x,y=(event.x-ox)*sx,(event.y-oy)*sy
        current=self.part_frame()
        matches=[e for e in current['entities'] if e['box'][0]<=x<=e['box'][2] and e['box'][1]<=y<=e['box'][3]] if current else []
        if not matches:
            self.cell_detail(x,y)
            return
        e=min(matches,key=lambda d:(d['box'][2]-d['box'][0])*(d['box'][3]-d['box'][1]))
        parts=[p['category'] for p in current['parts'] if p['parent']==e['id']]
        self.detail.set(
            f"{NAMES.get(e['category'],'未知类别')}  ·  置信度 {e['score']:.3f}  ·  实例ID {e.get('track_id','—')}"
            f"  ·  线路 {e.get('lane') or '—'}  ·  历史类型 {NAMES.get(e.get('historical_class'),'—')}"
            f"  ·  来源 {', '.join(e['sources'])}  ·  关联零件 {', '.join(parts) or '—'}")

    def cell_detail(self,x,y):
        from ..v174.data import plant_targets

        frame=self.current()
        native=(frame.get('native_truth') or {}).get('cells',())
        optical=(frame.get('v175_optical') or {}).get('cells',())
        for cell in native or optical:
            row,col=cell['row'],cell['col']
            l,t,r,b=cell_box(row,col)
            if not (l<=x<r and t<=y<b):
                continue
            grid=(row,col)
            raw=next((c for c in native if (c['row'],c['col'])==grid),{})
            observed=next((c for c in optical if (c['row'],c['col'])==grid),{})
            masks=plant_targets([observed] if observed else [])
            index=(row-1)*9+col-1
            lines=[f'第 {row} 行第 {col} 列']
            for key,name in LAYERS.items():
                read=observed.get(f'readable_{key}')
                state=OBSERVATION.get(observed.get('observation',{}).get(key),
                                      {True:'可判读',False:'不可判读',None:'未知'}.get(read))
                if f'readable_{key}' not in observed:
                    state='缺失'
                valid,read_valid=(int(masks[head][1][index]) for head in (key,f'readable_{key}'))
                lines.append(f'{name}  原生 {cell_text(raw,key)} · 光学 {cell_text(observed,key)} · {state}'
                             f' · 损失掩码 类别 {valid} / 可判读性 {read_valid}')
            names={'sleep':'睡眠','potato':'土豆雷','cob':'加农炮','special':'特殊状态','cob_side':'炮位侧'}
            if "effective_plant_masks" in frame:
                selected=frame["effective_plant_masks"]
                names={**LAYERS,**names}
                lines.append('实际收录  '+' · '.join(f'{name} {"是" if index in selected.get(key,()) else "否"}'
                                                    for key,name in names.items()))
            lines.append('状态损失掩码  '+' · '.join(f'{name} {int(masks[key][1][index])}'
                                                            for key,name in names.items()))
            self.detail.set('\n'.join(lines))
            return
        self.detail.set('此位置没有可检查的格位或实例。')

    def check_load(self):
        self.root.update()
        original_configuration=self.configuration.get()
        if original_configuration in (NATIVE,OPTICAL):
            modes=[]
            for view in (NATIVE,OPTICAL,*[model for model in self.models if model not in (NATIVE,OPTICAL)]):
                self.configuration.set(view)
                self.draw()
                title = "实际有效监督" if view==OPTICAL and "effective_plant_masks" in self.current() else view
                assert self.right_title.get().startswith(title if view in (NATIVE,OPTICAL) else PREDICTION)
                other=OPTICAL if view==NATIVE else NATIVE
                assert not self.video.find_withtag(other)
                modes.append(view)
            self.configuration.set(OPTICAL)
            self.show_unknown.set(True)
            for label in self.labels:
                self.case.set(label)
                self.change_case()
                assert self.raw_image.size and self.photos
            cells=(self.current().get("v175_optical") or {}).get("cells",())
            if cells:
                left,top,right,bottom=cell_box(cells[0]['row'],cells[0]['col'])
                self.cell_detail((left+right)/2,(top+bottom)/2)
                assert '损失掩码' in self.detail.get()
            self.configuration.set(original_configuration)
            return json.dumps(dict(frames=len(self.rows),cases=len(self.cases),modes=modes,
                                   cell_detail=bool(cells)),ensure_ascii=True)
        self.configuration.set('A' if 'A' in self.models else original_configuration)
        self.draw()
        assert self.part_frame() is not None
        self.configuration.set(original_configuration)
        self.draw()
        assert self.part_frame() is not None and self.raw_image.size and self.photos
        self.zombie_options['真值'].set(True)
        self.zombie_options['可见掩码'].set(True)
        self.zombie_options['零件框'].set(True)
        self.zombie_options['父实例连线'].set(True)
        self.zombie_options['轨迹编号'].set(True)
        self.draw()
        predictions=self.part_frame()['entities']
        if predictions:
            from types import SimpleNamespace
            box=predictions[0]['box']
            ox,oy=self.display_offset
            sx,sy=self.display_scale
            self.click(SimpleNamespace(x=ox+(box[0]+box[2])/(2*sx),y=oy+(box[1]+box[3])/(2*sy)))
            assert '置信度' in self.detail.get()
        clip=next((key for key in self.labels if key.startswith('clip-1')),None)
        checked=[]
        if clip:
            self.case.set(clip)
            self.change_case()
            for configuration in MODELS:
                self.configuration.set(configuration)
                self.draw()
                assert self.part_frame() is not None,configuration
                checked.append(configuration)
            self.clock.set('35.200')
            self.seek()
            assert self.current()['pts_us']==35_200_000 and self.current()['pts'] is not None
            self.play()
            assert self.timer is not None
            self.pause()
            self.step(1)
            assert self.current()['pts_us']>35_200_000
        historical=next((key for key in self.labels if key.startswith('history-normal')),None)
        if historical:
            self.case.set(historical)
            self.change_case()
            self.clock.set('35.200')
            self.seek()
            assert self.current()['pts']==450560
        return json.dumps(dict(frames=len(self.rows),cases=len(self.cases),configuration=original_configuration,
                               clip_configs=checked,clip_tested=bool(clip),history_tested=bool(historical),
                               overlay_controls=True),ensure_ascii=True)
