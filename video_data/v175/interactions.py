"""Native, frame-paced mouse inputs for V17.6 ACT and E capture."""

from dataclasses import dataclass
from math import hypot

from ..recognition.geometry import card_rect

SCHEMA = "v176-native-interaction-v1"
DECK = (1, 8, 16, 30, 34, 47, 35, 44, 39, 48)
CURSOR = {"plant":"carried_plant","shovel":"shovel_cursor","cob":"cob_aim","sun":None}
EVENT = {"plant":"plant_placed","shovel":"plant_loss","cob":"cob_fire"}
CANONICAL_CENTER = (400,300)


def deck():
    return list(DECK),8


def cell_point(cell):
    row,col = cell
    return 80+80*col,125+85*row


def setup(c, job, rng):
    if job["interaction_v176"]["case"]=="rebuild":
        from .rebuild_scenes import setup as setup_rebuild

        return setup_rebuild(c,job,rng)
    case=job["interaction_v176"]["case"]
    # Every object here is a scenario precondition, established before capture.
    mushroom = 14 if case=="mature_ice" else 10
    plants=[(1,5,1,0),(3,1,4,0),(16,2,4,0),(1,2,4,0),(30,2,4,0),
            (16,3,3,0),(mushroom,4,4,0),(39,1,6,0),(1,0,5,0),(23,5,6,0)]
    for row in (0,1,4):
        plants += [(34,row,0,0),(34,row,1,0),(47,row,0,0)]
    if case in ("plant_water","plant_lily"):
        plants += [(16,3,5,0)] if case=="plant_water" else []
    if case in ("upgrade","mixed"):
        plants += [(39,5,3,0)]
    if case in ("mature","mature_ice","no_action"):
        plants += [(3,0,6,0),(30,0,6,0),(39,4,6,0),(3,5,5,0)]
    c.preset(3000,plants)
    prep=3920+rng.randrange(0,50)
    c.env.advance(prep)
    if case in ("mature","mature_ice","mixed","no_action"):
        for kind,row,x in (("football",0,605),("bucket",5,568),("duck_cone",2,703),("screen",4,712)):
            c.spawn(kind,row,x)
    if case=="no_action":
        for offset in range(6):
            c.spawn("bucket",5,520+offset*3)
        # A game-driven pressure lead-in can establish naturally damaged plants.
        c.env.advance(480)
        prep+=480
    return prep


@dataclass(frozen=True)
class Request:
    frame:int
    method:str
    outcome:str="success"
    seed:int|None=None
    cell:tuple|None=None
    aim:tuple|None=None
    speed:str="regular"
    key:bool=False


def scenario(case):
    plant=lambda at,seed,cell,**kw:Request(at,"plant",seed=seed,cell=cell,**kw)
    tool=lambda at,cell,**kw:Request(at,"shovel",cell=cell,**kw)
    cannon=lambda at,row,aim,**kw:Request(at,"cob",cell=(row,0),aim=aim,**kw)
    sun=lambda at,**kw:Request(at,"sun",**kw)
    return {
        "plant_land":[plant(26,1,(0,4))],
        "plant_lily":[plant(24,16,(3,5),speed="slow")],
        "plant_water":[plant(32,1,(3,5))],
        "pumpkin":[plant(22,30,(1,4))],
        "upgrade":[plant(24,44,(5,3),speed="slow")],
        "imitate":[plant(26,48,(4,5))],
        "shovel":[tool(26,(1,4))],
        "shovel_stack":[tool(22,(2,4),speed="slow")],
        "shovel_cancel":[tool(32,(1,4),outcome="cancelled",key=True)],
        "shovel_fail":[tool(28,(0,3),outcome="rejected")],
        "fire":[cannon(23,0,(566,444))],
        "fire_slow":[cannon(25,1,(630,462),speed="slow")],
        "double":[cannon(24,0,(570,442),speed="fast"),cannon(32,1,(637,456),speed="fast")],
        "triple":[cannon(19,0,(596,441),speed="fast"),cannon(27,1,(663,456),speed="fast"),
                  cannon(35,4,(605,365),speed="fast")],
        "aim_cancel":[cannon(31,0,(633,450),outcome="cancelled",key=True)],
        "fire_guard":[cannon(32,0,(148,145),outcome="rejected",speed="fast")],
        "sun":[sun(30)],
        "sun_double":[sun(24,speed="fast"),sun(41,speed="fast")],
        "coffee":[plant(25,35,(4,4),speed="slow")],
        "cancel":[plant(26,1,(0,4),outcome="cancelled",key=True)],
        "fail":[plant(25,1,(2,6),outcome="rejected")],
        "replant":[tool(15,(1,4)),plant(37,8,(1,4),speed="fast")],
        "mixed":[plant(9,1,(0,4)),cannon(28,0,(593,444),speed="fast"),
                 tool(47,(1,4)),plant(68,8,(1,4)),plant(92,35,(4,4)),sun(128)],
        "mature":[cannon(25,4,(633,304),speed="slow"),plant(57,30,(5,6)),tool(83,(0,6))],
        "mature_ice":[cannon(16,0,(619,429),speed="fast"),plant(25,35,(4,4)),
                      cannon(87,4,(634,370),speed="slow")],
        "no_action":[],
    }[case]


def compact_state(observed):
    board=observed["board"]
    return {"sun":board["sun"],"sun_pending":board.get("sun_pending"),"cursor":observed["legal"]["cancel_cursor"],
            "cob_aim":observed.get("cob_aim"),"cards":[{k:c[k] for k in ("slot","type","cost","cooldown","available")}
            for c in board["cards"]],"plants":sorted(p["id"] for p in board["plant_details"]),
            "suns":[s["id"] for s in board["sun_pickups"]]}


class Executor:
    def __init__(self,c,job,rng):
        self.c=c
        self.random=rng
        if "p_r2" in job:
            from .p_r2_scenes import requests

            operations=requests(job)
        elif job["interaction_v176"]["case"]=="rebuild":
            from .rebuild_scenes import requests

            operations=requests(job)
        else:
            operations=scenario(job["interaction_v176"]["case"])
        self.requests={r.frame:r for r in operations}
        self.pending=None
        self.point=CANONICAL_CENTER
        self.completed=[]
        self.step=job["sample_ticks"]
        if self.step!=5 or (job["frames"]!=160 and ("p_r2" not in job or job["frames"]<55)):
            raise ValueError("Native process review uses 160 frames at 20 Hz")
        if operations:
            self.c.move(*self.point)

    def begin(self,request,index):
        observed=self.c.env.observe()
        where=request.cell
        before=compact_state(observed)
        if before["cursor"]:
            raise ValueError("A new action would inherit the previous cursor")
        data={"method":request.method,"target":[v+1 for v in where] if where else None,
              "requested_result":request.outcome,"speed":request.speed,"selection":None,
              "intent_frame":index,"trace":[],"before_selection":before}
        if request.method=="plant":
            packet=next(p for p in observed["board"]["cards"] if p["type"]==request.seed)
            if not packet["available"]:
                raise ValueError(f"Native plant packet {request.seed} is unavailable")
            l,t,r,b=card_rect(packet["slot"]+1,len(observed["board"]["cards"]))
            origin=((l+r)//2,(t+b)//2)
            target=cell_point(where)
            data.update(plant=request.seed,slot=packet["slot"]+1)
        elif request.method=="shovel":
            origin=(635,30)
            target=cell_point(where)
        elif request.method=="cob":
            plant=next(p for p in observed["board"]["plant_details"] if p["type"]==47 and (p["row"],p["col"])==where)
            if not plant["can_aim_cob"]:
                raise ValueError(f"Cob cannon {where} is unavailable")
            origin=cell_point(where)
            target=request.aim
            data.update(cob_source=[v+1 for v in where],cob_id=plant["id"])
        else:
            coins=[a for a in observed["board"]["sun_pickups"] if 90 <= a["y"] <= 565]
            coin=min(coins,key=lambda a:hypot(a["x"]-self.point[0],a["y"]-self.point[1]),default=None)
            if coin is None:
                raise ValueError("No naturally present sun target at the planned approach")
            origin=self.point
            target=round(coin["x"]),round(coin["y"])
            data["entity_id"]=coin["id"]
        if request.method!="sun":
            self.c.command(f"click {origin[0]} {origin[1]}",kind="ui_select",selector=CURSOR[request.method])
            self.point=origin
            state=self.c.env.observe()
            if not state["legal"]["cancel_cursor"] or (request.method=="cob" and
                (state.get("cob_aim") or {}).get("id")!=data["cob_id"]):
                raise ValueError(f"Native click at {origin} did not select {request.method} {where}")
            self.c.active_kind=CURSOR[request.method]
            data["selection"]=state["battle_tick"]
            self.log(data,"select")
        speeds={"fast":(2,3),"regular":(4,10),"slow":(11,17)}
        minimum,maximum=speeds[request.speed]
        limit = {"plant":16,"shovel":16,"cob":18,"sun":12}[request.method]
        if request.outcome=="cancelled":
            limit=min(limit,14)
        if request.outcome=="rejected" and request.method=="cob":
            minimum,maximum=2,3
        frames=self.random.randint(minimum,min(maximum,limit))
        self.pending=(request,index,origin,target,frames,data)

    def log(self,data,stage):
        observed=self.c.env.observe()
        data["trace"].append({"stage":stage,"tick":observed["battle_tick"],"xy":list(self.point),
                              "cursor":observed["legal"]["cancel_cursor"],"cob_aim":observed.get("cob_aim")})

    def commit(self,request,data,target):
        state=self.c.env.observe()
        before=compact_state(state)
        tick=state["battle_tick"]
        if request.outcome=="cancelled" and request.key:
            target=self.point
        data["input_tick"]=tick
        data["input_point"]=list(target)
        data["before_commit"]=before
        fields={k:data[k] for k in ("plant","slot","target","cob_source","entity_id") if k in data and data[k] is not None}
        if request.method in ("sun","cob"):
            fields["aim"]=[target[0]/800,target[1]/600]
        if request.outcome=="cancelled":
            if request.key:
                self.c.command("key escape",kind="ui_commit")
            else:
                self.c.command(f"studio_pointer down {target[0]} {target[1]} -1",kind="ui_commit")
        else:
            self.c.command(f"click {target[0]} {target[1]}",kind="ui_commit")
        packet=self.c.inputs[-1]
        observed=self.c.env.observe()
        after=compact_state(observed)
        native=[e for e in self.c.env.events if e[0]==tick and e[1]==EVENT.get(request.method)
                and (request.method!="shovel" or e[9]=="shovel")]
        if request.method=="cob":
            native=[e for e in native if e[2]==data["cob_id"]]
        collected=request.method=="sun" and data["entity_id"] in before["suns"] and data["entity_id"] not in after["suns"]
        self.point=target
        if request.outcome=="cancelled":
            if not before["cursor"] or after["cursor"] or native or before["plants"]!=after["plants"]:
                raise ValueError("Native cancel did not clear the cursor without committing")
            kind="cancel"
        elif request.outcome=="rejected":
            cool=lambda state:[c["cooldown"] for c in state["cards"]]
            if (not before["cursor"] or native or before["plants"]!=after["plants"] or
                    before["sun"]!=after["sun"] or before["suns"]!=after["suns"] or cool(before)!=cool(after)):
                raise ValueError("Rejected click unexpectedly changed the native result")
            kind="failed"
            packet["native_rejected"]=True
        else:
            if request.method=="sun" and not collected or request.method!="sun" and len(native)!=1:
                raise ValueError(f"No exact native confirmation for {request.method} at {target}")
            if request.method in ("plant","shovel") and [native[0][4]+1,native[0][5]+1]!=data["target"]:
                raise ValueError(f"Click confirmed a different cell for {request.method}")
            kind="fire_cob" if request.method=="cob" else "collect_sun" if request.method=="sun" else request.method
        if request.outcome=="cancelled" and not request.key:
            self.c.command(f"studio_pointer up {target[0]} {target[1]} -1")
        packet.update(fields,kind=kind,started=data["selection"] if data["selection"] is not None else data["trace"][0]["tick"],
                      selector=CURSOR[request.method],collect_confirmed=collected,interaction_index=len(self.completed),
                      cursor_after=after["cursor"])
        data.update(after_commit=after,result_tick=native[0][0] if native else tick if collected or kind=="cancel" else None,
                    observed_result=request.outcome,cursor_after=after["cursor"])
        self.log(data,"commit")
        if not after["cursor"]:
            self.c.active_kind=None
        self.completed.append(data)
        self.pending=None

    def frame(self,index):
        if index in self.requests:
            if self.pending is not None:
                raise ValueError("Overlapping native inputs in scene recipe")
            self.begin(self.requests[index],index)
        if self.pending is None:
            if self.completed:
                failed=self.completed[-1]
                if failed["observed_result"]=="rejected" and failed["cursor_after"] and "reset_tick" not in failed:
                    now=self.c.env.observe()["battle_tick"]
                    if now-failed["input_tick"]>=self.step*3:
                        self.c.command("key escape",kind="cancel",started=failed["selection"],
                                       selector=CURSOR[failed["method"]])
                        clear=not self.c.env.observe()["legal"]["cancel_cursor"]
                        if not clear:
                            raise ValueError("Native Escape did not clear the rejected cursor")
                        self.c.active_kind=None
                        failed["reset_tick"]=now
            return
        request,first,origin,target,frames,data=self.pending
        offset=index-first
        if request.method=="sun":
            pickups=self.c.env.observe()["board"]["sun_pickups"]
            coin=next((a for a in pickups if a["id"]==data["entity_id"]),None)
            if coin is None:
                candidates=[a for a in pickups if a["collectible"] and 90<=a["y"]<=565]
                deadline=min((i for i in self.requests if i>index),default=159)
                if not candidates or index+1>=deadline or data.get("sun_retarget"):
                    raise ValueError("Sun pickup disappeared before the click")
                coin=min(candidates,key=lambda a:hypot(a["x"]-self.point[0],a["y"]-self.point[1]))
                data["sun_retarget"]={"frame":index,"expired_entity":data["entity_id"],"entity":coin["id"]}
                data["entity_id"]=coin["id"]
                frames=max(1,frames-offset)
                first,origin,offset=index,self.point,0
                self.pending=(request,first,origin,(round(coin["x"]),round(coin["y"])),frames,data)
            target=round(coin["x"]),round(coin["y"])
        if offset==frames:
            self.commit(request,data,target)
        elif offset or request.method=="sun":
            t=offset/frames
            smooth=t*t*(3-2*t)
            self.point=tuple(round(a+(b-a)*smooth) for a,b in zip(origin,target))
            self.c.move(*self.point)
            self.log(data,"move")
