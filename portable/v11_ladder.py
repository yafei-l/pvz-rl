"""Route a visible, natural ladder carrier toward a specified pumpkin."""

from .pool import Seed as S
from .v6_knowledge import Zombie as Z
from .v11_expert import plant_action
from .v11_lineups import cells


class LadderRoute:
    BLOCKING = {Z.JACK,Z.ZAMBONI,Z.REDEYE}

    def __init__(self, lineup):
        self.targets = sorted(((r,c,S[p["plant"]]) for r,c,p in cells(lineup) if p["ladder"]),
                              key=lambda p:(p[1],p[0]))
        self.target = None
        self.carrier = None
        self.guide = None
        self.reason = None
        self.completed = set()
        self.lost = set()
        self.history = []

    def observe_events(self, events):
        valid = {(r,c) for r,c,_ in self.targets}
        for e in events:
            key = e[4], e[5]
            if key not in valid:
                continue
            if e[1]=="ladder_added" and e[9]=="ladder_zombie":
                self.completed.add(key)
                self.history.append(dict(frame=e[0],event="完成",cell=[key[0]+1,key[1]+1],carrier=e[10]))
                if key==self.target:
                    self.carrier, self.target, self.guide = None,None,None
                    self.reason = "已确认原生梯子"
            elif e[1]=="ladder_lost":
                self.lost.add(key)
                self.history.append(dict(frame=e[0],event="丢失",cell=[key[0]+1,key[1]+1],cause=e[9]))

    def status(self, board):
        ground = {(p["row"],p["col"],p["type"]):p for p in board["plant_details"] if p["grounded"]}
        current = {tuple(cell) for cell in board["ladders"]}
        result = []
        for r,c,seed in self.targets:
            label = ("已完成" if (r,c) in current else "主体未就绪" if (r,c,seed) not in ground
                     else "缺南瓜" if (r,c,S.PUMPKINSHELL) not in ground else "梯子曾丢失" if (r,c) in self.lost
                     else "等待持梯僵尸")
            result.append(dict(cell=[r+1,c+1],status=label))
        return dict(targets=result, active=None if self.target is None else [x+1 for x in self.target],
                    carrier=self.carrier, reason=self.reason, naturally_completed=len(self.completed),
                    history=self.history)

    def decision(self, state, preview=(), immediate_threats=None):
        board = state["board"]
        tick = state["battle_tick"]
        ground = {(p["row"],p["col"],p["type"]):p for p in board["plant_details"] if p["grounded"]}
        full = {tuple(cell) for cell in board["ladders"]}
        active = [z for z in board["zombie_details"] if not z["dying"] and not z["hypnotized"]]
        severe = self.BLOCKING.intersection(preview) or any(z["type"] in self.BLOCKING for z in active)
        danger = (any(z["id"]!=self.carrier and z["x"] < 360 and not z["climbing_ladder"] for z in active)
                  if immediate_threats is None else any(ident!=self.carrier for ident in immediate_threats))
        if severe or danger:
            if self.carrier is not None:
                self.history.append(dict(frame=tick,event="中止",carrier=self.carrier,reason="敌情需要正常防守"))
            self.carrier, self.target, self.guide = None,None,None
            self.reason = "敌情需要正常防守"
            return None
        if self.carrier is not None:
            holder = next((z for z in active if z["id"]==self.carrier),None)
            if holder and (holder["ladder_carrying"] or holder["ladder_placing"]):
                row,col = self.target
                route_rows = {row,self.guide[0]} if self.guide else {row}
                if holder["row"] in route_rows and holder["x"] >= 80*col-30:
                    self.reason = "正在架梯" if holder["ladder_placing"] else "等待已跟踪持梯者接近目标"
                    return None
                self.reason = "持梯者偏离目标通道"
            else:
                self.reason = "原持梯者死亡、丢梯或离开"
            self.history.append(dict(frame=tick,event="中止",carrier=self.carrier,reason=self.reason))
            self.carrier, self.target, self.guide = None,None,None
        candidates = [z for z in active if z["ladder_carrying"]]
        for r,c,seed in self.targets:
            if (r,c) in full or (r,c,seed) not in ground or (r,c,S.PUMPKINSHELL) not in ground:
                continue
            if any(p["row"]==r and p["col"]>c and p["type"] in {S.PUMPKINSHELL,S.WALLNUT,S.TALLNUT}
                   and (r,p["col"]) not in full for p in ground.values()):
                continue
            direct = next((z for z in candidates if z["row"]==r and z["x"]>80*(c+1)),None)
            if direct:
                self.target, self.carrier = (r,c), direct["id"]
                self.reason = "直接等待该路持梯者"
                self.history.append(dict(frame=tick,event="选定目标",carrier=self.carrier,cell=[r+1,c+1]))
                return None
            source = {1:0,4:5}.get(r)
            if source is None:
                continue
            for col in range(8,c,-1):
                if any(p["row"]==source and p["col"]==col for p in ground.values()):
                    continue
                holder = next((z for z in candidates if z["row"]==source and
                               80*(col+1)+26 <= z["x"] <= 80*(col+1)+155),None)
                if holder and (action := plant_action(board,S.GARLIC,source,col)):
                    self.target, self.carrier, self.guide = (r,c),holder["id"],(source,col)
                    self.reason = "用大蒜引导边路持梯者"
                    self.history.append(dict(frame=tick,event="用大蒜引导",carrier=self.carrier,
                                             cell=[r+1,c+1],garlic=[source+1,col+1]))
                    return action
        if self.reason is None:
            self.reason = "等待合适持梯者和安全通道"
        return None
