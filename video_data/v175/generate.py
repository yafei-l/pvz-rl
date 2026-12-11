"""Bounded, resumable Windows/native and future Linux V17.5 generation."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import random
import shutil
from time import perf_counter

import cv2
import numpy as np

from .augment import optical_exclusion
from .optical import E_SOURCES, digits_and_cards, evidence_rows, geometry, plant_rows, zombie_rows
from .schedule import schedule, validate_jobs
from .storage import VideoSink, rgb_sha, verify_video
from ..recognition.geometry import card_rect
from ..sources import atomic_json, digest, read_json
from ..tools.v17_1_capture import capture, phase_labels, read_layers
from ..tools.v17_3_capture import labels_for_board
from ..v174.data import VERSION, NATIVE_SUPERVISION_VERSION
from ..v174.linux import resources as resource_manifest
from ..zombies.part_data import read_labels
from ..zombies.registry import CLASSES, CLASS_ID
from portable.env import DEFAULT_CONFIG, DEFAULT_RUNTIME, PortableEnv, steam_resources
from portable.storage import file_lock

ROOT = Path(__file__).resolve().parents[2]
PLANNER = ROOT/"configs/v17.5/scenes.json"
CACHE = ROOT/"build/v8-compiled-aee7e39d34392841.zip"
ENGINE = ROOT/"build/v17.5/native"/("pvz-portable.exe" if os.name == "nt" else "pvz-portable")
SPLITS = ("train","validation","test")
KINDS = ("natural","normal_wave","digger_open","digger_blocked","giants","vehicle","equipment","species",
         "magnet","bobsled","layers","water","dense","ladder","effects","negatives","actions","multi")


class MeasuredEnv(PortableEnv):
    """Collect bridge timing and reuse replies inside an exclusively controlled session."""
    def __init__(self, *args, timing, cache_state=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.timing = timing
        self.cache_state = cache_state
        self.latest = None

    def _call(self, command, timeout=10):
        started = perf_counter()
        name = command.split(maxsplit=1)[0]
        self.latest = None
        try:
            state = super()._call(command, timeout=timeout)
            self.latest = state
            self.timing["logic_ticks"] += state["advanced"]
            self.timing["logic_animation"] += state["engine_ns"]/1e9
            self.timing["native_draw_count"] = state.get("rendered",0)
            return state
        finally:
            self.timing["bridge_"+name] += perf_counter()-started
            self.timing["calls_"+name] += 1

    def observe(self):
        if self.cache_state and self.latest is not None:
            self.timing["cached_observes"] += 1
            return self.latest
        return super().observe()


def plan(config, formal):
    pointer = config["seed"]
    quotas = read_json(config["formal"])
    for split_index, split in enumerate(SPLITS):
        if formal:
            divisions = quotas["splits"][split]
            remaining = divisions["static"]
            categories = quotas["static_train"]
            recipes = config["formal_static_recipes"]
            tasks = []
            for number, (group, amount) in enumerate(categories.items()):
                total = remaining if number+1 == len(categories) else amount*divisions["static"]//quotas["splits"]["train"]["static"]
                remaining -= total
                for i, offset in enumerate(range(0,total,64)):
                    tasks.append((recipes[group][i%len(recipes[group])],"static",min(64,total-offset),group))
            for role, count in (("evidence",config["additional_evidence_sequences"][split]),("act",divisions["sequence"])):
                tasks.extend(("actions" if i%3 else "multi",role,160,role) for i in range(count))
        else:
            tasks = [(kind,role,count,kind) for kind,role,count in config["pilot"]]
        for number, (kind, role, amount, group) in enumerate(tasks):
            seed = pointer+split_index*100_000+number
            yield dict(seed=seed, split=split, scene=kind, role=role, frames=amount, group=group,
                       kind="static" if role=="static" else "sequence", sample_ticks=(
                           {"digger_open":11,"digger_blocked":11,"vehicle":10,"giants":10,"water":36}.get(kind,12)
                           if role=="static" else 5), id=f"{role}-{kind}-{seed}")


def setup(session, spec, config, rng):
    name = spec["scene"]
    deck = list(config["deck"])
    if name not in ("actions","multi"):
        # Across lots, cycle the original seed registry. Deck layouts also vary.
        if name not in ("digger_open","digger_blocked","giants","vehicle","equipment"):
            start = (spec["seed"]*7) % 48
            deck = [(start+i)%48 for i in range(10)]
    imitates = None
    if spec["role"] == "static" and spec["seed"] % 3 == 0:
        imitates = deck[0] if deck[0] < 40 else 0
        deck[-1] = 48
    if "interaction_v176" in spec:
        from .interactions import deck as interaction_deck

        deck, imitates = interaction_deck()
        if spec["interaction_v176"]["case"]=="rebuild":
            deck[5]=2
    elif "p_r2" in spec:
        from .interactions import deck as interaction_deck

        deck, imitates = interaction_deck()
    elif "supplement_v176" in spec:
        from .supplement_scenes import deck_for

        deck, imitates = deck_for(spec)
    session.reset(spec["seed"])
    session.choose_cards(deck, imitates=imitates)
    return deck, imitates


class Capture:
    def __init__(self, env, *, fast=False, supervision="full_visual", atlas="rgba", check_projection=False, timing=None):
        self.env = env
        self.inputs = []
        self.active_kind = None
        self.previous = {}
        self.tags = defaultdict(list)
        self.event_index = 0
        self.phases = phase_labels()
        self.fast = fast
        self.supervision = supervision
        self.atlas = atlas
        self.check_projection = check_projection
        self.plant_optical = supervision == "full_visual"
        self.timing = timing

    def command(self, command, *, kind=None, started=None, **attributes):
        observed = self.env.observe()
        tick = observed["battle_tick"]
        packet = dict(tick=tick, command=command, kind=kind, started=started, **attributes)
        packet["cursor_before"] = observed.get("legal",{}).get("cancel_cursor")
        try:
            after = self.env._call(command)
        except ValueError as exc:
            if kind != "failed":
                raise
            packet.update(accepted=False, reason=str(exc))
            self.inputs.append(packet)
            return observed["board"]
        if kind == "failed":
            raise ValueError("Expected rejection: "+command)
        packet["accepted"] = True
        packet["cursor_after"] = after.get("legal",{}).get("cancel_cursor")
        if kind=="collect_sun":
            packet["collect_confirmed"] = (attributes["entity_id"] in {o["id"] for o in observed["board"]["sun_pickups"]}
                                            and attributes["entity_id"] not in {o["id"] for o in after["board"]["sun_pickups"]})
        self.inputs.append(packet)
        return after["board"]

    def spawn(self, slug,r,x):
        return self.command(f"v17_spawn {int(CLASSES[CLASS_ID[slug]].kind)} {r} {max(60,x)}")

    def preset(self, sun, plants):
        numbers = [sun,len(plants),0,*(part for row in plants for part in row),0]
        self.command("v8_preset "+" ".join(map(str,numbers)))

    def select(self, x,y, kind,target):
        self.command(f"click {x} {y}", kind="select", selector=kind)
        self.active_kind = kind
        self.move(*target)

    def move(self,x,y):
        self.command(f"studio_pointer move {x} {y} 0")

    def read(self, verify=False, *, labels=True):
        full = self.supervision == "full_visual"
        rgb, annotation = capture(self.env,self.phases,verify=verify,include_board=True,
                                  include_layers=self.fast or not full,compose_zombies=full,
                                  atlas=self.atlas,timing=self.timing)
        started = perf_counter()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if self.fast or not full else np.ascontiguousarray(rgb[...,::-1])
        board = annotation.pop("board")
        snapshot = {"rgb_state_verified":annotation["rgb_state_verified"],
                    "redraw_comparison":annotation["redraw_comparison"]}
        if not labels:
            return bgr,{}, {},snapshot
        native = labels_for_board(board) | {"board":board}
        if hasattr(self, "p_r2_waking"):
            from .p_r2_scenes import preserve_waking_subject

            preserve_waking_subject(native, board, self.p_r2_waking)
        tick = annotation["tick"]
        new = self.env.events[self.event_index:]
        self.event_index = len(self.env.events)
        crush = set()
        for event in new:
            if event[1]=="plant_loss":
                cell = (event[4]+1,event[5]+1)
                self.tags[cell] = ["layer_shoveled" if event[9]=="shovel" else "layer_destroyed"]
                if full and event[11]==12:
                    crush.add(event[10])
        confusers = getattr(self,"closeout_confusers",False)
        raw = annotation.pop("layers") if self.fast or not full else list(read_layers(self.env.directory/"profile"/"v17.1-layers.bin"))
        sources = None if full else set(E_SOURCES) | ({5,104} if self.plant_optical else set())
        layers, blocked = geometry(raw,bgr,confusers=confusers,sources=sources,need_blocked=self.plant_optical)
        if self.check_projection and sources is not None:
            reference, full_blocked = geometry(raw,bgr,confusers=confusers)
            expected = {k:v for k,v in reference.items() if k[0] in sources or confusers and k[0] in (4,9)}
            if (layers != expected or self.plant_optical and not np.array_equal(blocked,full_blocked)):
                raise ValueError(f"Selective geometry disagrees with full geometry on native tick {tick}")
        evidence = evidence_rows(layers,board,tick,self.active_kind)
        if confusers:
            from .closeout_scenes import optical_confusers

            evidence["closeout_confusers"] = optical_confusers(layers,board,bgr,evidence)
        optical = {"evidence": evidence}
        if self.plant_optical:
            optical["cells"] = plant_rows(native,board,layers,blocked,self.tags)
        if full:
            digits,cards = digits_and_cards(layers,board,bgr,evidence,blocked)
            optical.update(zombies=zombie_rows(annotation,board,self.previous,crush),digits=digits,cards=cards)
        if self.timing is not None:
            self.timing["optical_and_native_labels"] += perf_counter()-started
        return bgr,native,optical,snapshot


ARM = [(34,0,1,0),(34,0,2,0),(47,0,1,0),(34,4,1,0),(34,4,2,0),(47,4,1,0)]
STACK = [(16,2,3,0),(3,2,3,0),(30,2,3,0),(16,3,3,0),(30,3,3,0),(30,1,3,0)]
FILL = [(1,5,4,0),(4,5,3,0),(14,1,2,0),(0,0,4,0),(1,4,5,0)]
VARIANTS = [0,25,50,75,100,111,225,500,1000,2000,2222,5000,9000]


def start_game(c, spec, rng):
    if "p_r2" in spec:
        from .p_r2_scenes import setup as setup_p_r2

        return setup_p_r2(c, spec, rng)
    if "interaction_v176" in spec:
        from .interactions import setup as interaction_setup

        return interaction_setup(c, spec, rng)
    if "supplement_v176" in spec:
        from .supplement_scenes import start

        return start(c, spec, rng)
    if "targeted" in spec:
        from .targeted import start

        return start(c, spec, rng)
    name = spec["scene"]
    jitter = rng.randrange(-12,13)
    sun = VARIANTS[spec["seed"] % len(VARIANTS)]
    prep = 0
    if name in ("actions","multi"):
        c.preset(3000+rng.choice((0,25,50,125)),ARM+STACK+[(14,1,2,0),(1,5,3,0),(1,5,5,0)])
        prep = 3500 + rng.randrange(0,32)
    elif name=="digger_open":
        c.preset(sun,[(16,3,4,0),(1,3,4,0),(16,2,6,0),(30,2,6,0)])
        for r,x in ((0,65),(4,90),(5,104)):
            c.spawn("digger",r,x+jitter)
    elif name=="digger_blocked":
        c.preset(sun,[(3,r,0,0) for r in (0,4,5)] + [(30,r,0,0) for r in (0,4,5)]+STACK)
        for r,x in ((0,70),(4,93),(5,105)):
            c.spawn("digger",r,x+jitter)
    elif name=="giants":
        c.preset(sun,FILL+STACK)
        for slug,r,x in (("gargantuar",1,490),("redeye",4,535),("imp",5,550)):
            c.spawn(slug,r,x+jitter)
        for actor in c.env.observe()["board"]["zombie_details"]:
            if actor["type"] not in (23,25,32):
                continue
            remaining = int(actor["max_hp"]*.52)
            while remaining:
                hit = min(remaining,1900)
                c.command(f'v17_damage {actor["id"]} {hit}')
                remaining -= hit
    elif name=="vehicle":
        c.preset(sun,[(3,4,5,0),(30,4,5,0),(3,5,5,0),(30,1,5,0),(23,0,8,0)]+STACK)
        for slug,r,x in (("zamboni",4,510),("zamboni",5,560),("catapult",0,674)):
            c.spawn(slug,r,x+jitter)
    elif name=="magnet":
        c.preset(sun,[(31,0,2,1),(31,5,5,1),(3,0,0,0)])
        c.spawn("digger",0,214+jitter)
        c.spawn("pogo",5,530+jitter)
    elif name=="bobsled":
        c.preset(sun,[(3,5,0,0)])
        for row in (0,1,4):
            c.spawn("zamboni",row,370)
        c.env.advance(1830)
        for row in (0,1,4):
            c.spawn("bobsled",row,710+jitter)
        for a in c.env.observe()["board"]["zombie_details"]:
            if a["type"]==13 and a["row"]==4 and a["helmet_hp"]:
                c.command(f'v17_damage {a["id"]} {a["helmet_hp"]}')
    elif name=="layers":
        c.preset(sun,[(16,2,2,0),(23,2,2,0),(30,2,2,0),
                      (16,3,4,0),(23,3,4,0),(30,3,4,0),
                      (16,2,5,0),(23,2,5,0),(30,2,5,0)])
        c.command("shovel 2 5",kind="shovel")
    elif name=="water":
        c.preset(sun,[(16,2,7,0),(23,2,7,0),(16,3,6,0),(3,3,6,0),(16,3,5,0),(3,3,5,0)])
        water_actor = ("normal","duck_bucket","duck_cone")[spec["seed"]%3]
        c.spawn(water_actor,2,680+jitter)
        # A second lane leaves the target free to reach and bite the tall-nut.
        if water_actor != "duck_bucket":
            c.spawn("duck_bucket",3,742+jitter)
        c.spawn("dolphin",3,720+jitter)

        c.spawn("snorkel",3,711+jitter)
        for a in c.env.observe()["board"]["zombie_details"]:
            if a["helmet_hp"] and spec["seed"]%2==0:
                c.command(f'v17_damage {a["id"]} {a["helmet_hp"]}')
    elif name=="ladder":
        c.preset(sun,[(39,1,3,0),(30,1,3,0)])
        c.command(f"v12_supply_ladder 1 {422+jitter}")
    elif name in ("equipment","species","dense","effects"):
        plants = STACK+FILL+[(23,1,6,0),(30,4,4,0),(3,4,4,0)]
        if name=="effects":
            plants += [(2,0,6,0),(15,5,7,1)]
        c.preset(sun,plants)
        pool = {"equipment":("newspaper","balloon","pole","pogo","ladder","bungee","jack","cone","bucket","football","screen"),
                "dense":("normal","cone","bucket","ladder","balloon","digger","catapult","zamboni","jack","pogo"),
                "effects":("jack","digger","normal","cone","gargantuar"),
                "species":tuple(s.slug for s in CLASSES)}[name]
        if name=="species":
            pos = spec["seed"] % len(pool)
            pool = tuple(pool[(pos+i)%len(pool)] for i in range(7))
        for i,slug in enumerate(pool):
            water = CLASSES[CLASS_ID[slug]].lane == "water"
            row = (2+i%2) if water else (0,1,4,5)[i%4]
            x = (590+22*i%105) if water else (395+42*i%259)
            c.spawn(slug,row,x+jitter)
        if name in ("equipment","effects"):
            for a in c.env.observe()["board"]["zombie_details"]:
                damage = max(a["helmet_hp"],a["shield_hp"],a["flying_hp"])
                if a["type"]==5:
                    damage = 280
                if damage:
                    c.command(f'v17_damage {a["id"]} {min(1900,damage)}')
        if name=="effects":
            for plant in c.env.observe()["board"]["plant_details"]:
                if plant["type"] in (2,15):
                    c.command(f'v17_special {plant["id"]}')
    elif name=="normal_wave":
        # The standard Pool start uses the game's own waves.
        prep = 550+rng.randrange(500)
    elif name=="negatives":
        c.preset(sun,FILL+STACK)
        if spec["seed"]%2:
            c.spawn("normal",1,580+jitter)
            zid = c.env.observe()["board"]["zombie_details"][0]["id"]
            c.command(f"v17_damage {zid} 230")
    else:
        c.preset(sun,FILL+STACK)
        for r,slug in ((0,"normal"),(1,"cone"),(2,"duck"),(3,"duck_cone"),(4,"bucket"),(5,"flag")):
            c.spawn(slug,r,510+jitter+17*r)
    if prep:
        c.env.advance(prep)
    return prep


def evidence_script(c, index):
    if index == 2:
        c.select(113,32,"carried_plant",(403,136))
    elif index == 28:
        c.command("cancel_cursor",kind="cancel",started=c.env.observe()["battle_tick"]-130,
                  selector="carried_plant",slot=1,plant=3)
        c.active_kind = None
    elif index == 32:
        c.select(635,30,"shovel_cursor",(320,300))
    elif index == 57:
        c.command("cancel_cursor",kind="cancel",started=c.env.observe()["battle_tick"]-125,
                  selector="shovel_cursor")
        c.active_kind = None
    elif index == 60:
        c.select(172,130,"cob_aim",(565,437))
    elif index == 85:
        c.command("click 565 437",kind="fire_cob",started=c.env.observe()["battle_tick"]-125,
                  cob_source=[1,2],aim=[565/800,437/600])
        c.active_kind = None
    elif index == 86:
        cannon = next(p for p in c.env.observe()["board"]["plant_details"] if p["type"]==47 and p["row"]==4)
        c.command(f"aim_cob {cannon['id']}",kind="select",selector="cob_aim")
        c.active_kind = "cob_aim"
        c.move(635,315)
    elif index == 88:
        c.command("click 635 315",kind="fire_cob",started=c.env.observe()["battle_tick"]-10,
                  cob_source=[5,2],aim=[635/800,315/600])
        c.active_kind = None


def script(c,index,start,name):
    board = c.env.observe()["board"]
    tick = start+index*5
    aim = (565,437) if name=="multi" else (612,475)
    if index==2:
        c.select(113,32,"carried_plant",(403,136))
    elif index==7:
        c.command("click 403 136",kind="plant",started=start+10,slot=1,plant=1,target=[1,5])
        c.active_kind = None
    elif index==11:
        c.select(172,130,"cob_aim",aim)
    elif index==16:
        c.command(f"click {aim[0]} {aim[1]}",kind="fire_cob",started=start+55,cob_source=[1,2],
                  aim=[aim[0]/800,aim[1]/600])
        c.active_kind = None
    elif index==17 and name=="multi":
        cannon = next(p for p in board["plant_details"] if p["type"]==47 and p["row"]==4)
        c.command(f"aim_cob {cannon['id']}",kind="select",selector="cob_aim")
        c.active_kind = "cob_aim"
        c.move(635,315)
    elif index==19 and name=="multi":
        c.command("click 635 315",kind="fire_cob",started=start+85,cob_source=[5,2],aim=[635/800,315/600])
        c.active_kind = None
    elif index==33:
        c.select(635,30,"shovel_cursor",(320,300))
    elif index==38:
        c.command("click 320 300",kind="shovel",started=start+165,target=[3,4])
        c.active_kind = None
    elif index==44:
        c.select(164,32,"carried_plant",(430,220))
    elif index==49:
        c.command("cancel_cursor",kind="cancel",started=start+220,slot=2,plant=3,selector="carried_plant")
        c.active_kind = None
    elif index==53:
        c.command("plant 2 2 5",kind="failed",started=tick,slot=3,plant=4,target=[3,6])
    elif index==65:
        c.command("plant 5 1 2",kind="plant",started=tick,slot=6,plant=35,target=[2,3])
    elif index==74:
        c.command("plant 7 5 6",kind="plant",started=tick,slot=8,plant=2,target=[6,7])
    elif index==84:
        c.command("plant 4 0 7",kind="plant",started=tick,slot=5,plant=14,target=[1,8])
    elif index==92:
        c.command("plant 8 5 7",kind="plant",started=tick,slot=9,plant=15,target=[6,8])
    elif index==110 and board["sun_pickups"]:
        coin = board["sun_pickups"][0]
        x,y = round(coin["x"]),round(coin["y"])
        c.command(f"collect_sun {coin['id']}",kind="collect_sun",started=tick,
                  aim=[float(np.clip(x/800,0,1)),float(np.clip(y/600,0,1))],entity_id=coin["id"])
    elif index==123:
        c.command("plant 6 4 3",kind="plant",started=tick,slot=7,plant=30,target=[5,4])
    elif index==136:
        c.select(635,30,"shovel_cursor",(320,300))
    elif index==141:
        c.command("cancel_cursor",kind="cancel",started=start+680,selector="shovel_cursor")
        c.active_kind = None
    elif index==145:
        c.command("plant 7 5 5",kind="failed",started=tick,slot=8,plant=2,target=[6,6])
    elif index==151 and name=="actions":
        cannon = next(p for p in board["plant_details"] if p["type"]==47 and p["row"]==4)
        c.command(f"aim_cob {cannon['id']}",kind="select",selector="cob_aim")
        c.active_kind = "cob_aim"
        c.move(635,315)
    elif index==155 and name=="actions":
        c.command("cancel_cursor",kind="cancel",started=start+755,selector="cob_aim")
        c.active_kind = None


def actions(c, labels, spec, start):
    by_tick = defaultdict(list)
    for event in c.env.events:
        by_tick[event[0]].append(event)
    timestamps = [row["time_us"] for row in labels]
    results = []
    missed = []
    for item in c.inputs:
        kind = item["kind"]
        if kind not in ("plant","shovel","fire_cob","cancel","failed","collect_sun"):
            continue
        tick = item["tick"]
        key = {"plant":"plant_placed","shovel":"plant_loss","fire_cob":"cob_fire"}.get(kind)
        candidates = [e for e in by_tick[tick] if e[1]==key and (kind!="shovel" or e[9]=="shovel")]
        if len(candidates)==1:
            native = candidates[0]
            status = "success"
        elif (kind=="failed" and (not item["accepted"] or item.get("native_rejected")) or
              kind=="cancel" and item["cursor_before"] is True and item["cursor_after"] is False or
              kind=="collect_sun" and item["collect_confirmed"]):
            native = None
            status = {"cancel":"cancelled","failed":"rejected","collect_sun":"success"}[kind]
        else:
            missed.append(item)
            continue
        first = item.get("started") or tick
        before = bisect_left(timestamps,(first-start)*10_000)-1
        after = bisect_right(timestamps,(tick-start)*10_000)
        kind_map = {"plant":"carried_plant","shovel":"shovel_cursor","fire_cob":"cob_aim","collect_sun":"sun"}
        evidence = [row["frame_id"] for row in labels if (first <= row["tick"] <= tick or kind == "collect_sun" and row["tick"] == tick-spec["sample_ticks"]) and
                    any(s["kind"]==(item.get("selector") if kind in ("cancel","failed") else kind_map.get(kind))
                        and (kind != "collect_sun" or s["entity_id"] == item["entity_id"]) for s in row["optical"]["evidence"]["objects"])]
        row = {k:item[k] for k in ("slot","plant","target","cob_source","aim") if k in item}
        if "interaction_index" in item:
            row["interaction_index"] = item["interaction_index"]
        if native and kind in ("plant","shovel"):
            row["target"] = [native[4]+1,native[5]+1]
        results.append(dict(id=f'{spec["id"]}:action:{len(results)}',actor="player",kind=kind,result=status,
                            start_us=(first-start)*10_000,input_us=(tick-start)*10_000,
                            confirm_us=(tick-start)*10_000,tick=tick,
                            visual_us=labels[evidence[0]]["time_us"] if evidence else None,
                            before_frame_id=before if before>=0 else None,
                            after_frame_id=after if after<len(labels) else None,evidence_ids=evidence,
                            observable=True if evidence else None, native_event=native, **row))
    for event in c.env.events:
        if event[0] < start:
            continue
        natural_loss = event[1]=="plant_loss" and event[9] not in ("shovel","upgrade")
        if natural_loss or event[1] in ("ladder_added","cob_impact"):
            results.append(dict(id=f'{spec["id"]}:event:{len(results)}',actor="natural",kind=event[1],
                                confirm_us=(event[0]-start)*10_000,native_event=event,confuser=natural_loss))
    return dict(segments=[dict(id=spec["id"],start_us=0,grid_positions=len(labels),events=results,
                              exhaustive=not missed and not c.env.event_drops,
                              projectile_overlap_verified=any(sum(o["kind"]=="cob_projectile" for o in
                                                           row["optical"]["evidence"]["objects"])>1 for row in labels))],
                unconfirmed_inputs=missed)


def check_shard(path, existing, expected):
    if existing["fingerprint"] != expected:
        raise ValueError(f"Generation inputs changed for {path}")
    for filename, sha in existing["files"].items():
        if digest(path/filename) != sha:
            raise ValueError(f"Broken shard: {path}/{filename}")


def run_job(job, args, config, identity, *, resume=None):
    resume = args.resume if resume is None else resume
    start_time = perf_counter()
    timing = defaultdict(float)
    fast = getattr(args,"sample_draw_only",False)
    measured = getattr(args,"profile_stages",False) or fast
    root = args.output/("act" if job["role"]=="act" else "visual")/job["split"]
    root.mkdir(parents=True,exist_ok=True)
    done = root/job["id"]
    pending = root/(job["id"]+".pending")
    fingerprint = identity | {"plan":job}
    if done.exists() and resume:
        existing = read_json(done/"manifest.json")
        check_shard(done,existing,fingerprint)
        return existing
    if done.exists():
        raise FileExistsError(done)
    if pending.exists() and resume:
        retry = 1
        while pending.with_name(pending.name+f".interrupted-{retry}").exists():
            retry += 1
        pending.rename(pending.with_name(pending.name+f".interrupted-{retry}"))
    pending.mkdir(exist_ok=False)
    rng = random.Random(job["seed"])
    initial_rng = rng.getstate()
    sequence = job["role"]!="static"
    use_video = sequence and args.storage=="ffv1"
    role = job["role"]
    if not use_video:
        (pending/"images").mkdir()
    data = []
    with ExitStack() as stack:
        backend = MeasuredEnv if measured else PortableEnv
        options = dict(timing=timing,cache_state=fast) if measured else {}
        env = stack.enter_context(backend(args.engine,args.resources, runtime=DEFAULT_RUNTIME if os.name=="nt" else None,
                                               render="hidden-draw",scenario="pool_endless",preset=True,studio=True,
                                               diagnostic_events="full",compiled_cache=args.compiled_cache,**options))
        deck, imitates = setup(env,job,config,rng)
        timing["startup_and_choose"] = perf_counter()-start_time
        if fast:
            env._call("studio_draw 0")
        begun = perf_counter()
        supervision = getattr(args,"supervision","full_visual")
        c = Capture(env,fast=fast or getattr(args,"reuse_capture",False),supervision=supervision,
                    atlas=getattr(args,"layer_atlas","rgba"),check_projection=getattr(args,"check_projection",False),
                    timing=timing if measured else None)
        if job.get("p_r2", {}).get("kind") == "wake":
            c.p_r2_waking = set()
        prep = start_game(c,job,rng)
        env._call("v17_rng")
        rng_file = env.directory/"profile"/"v17.5-rng.txt"
        shutil.copyfile(rng_file,pending/"engine-rng.txt")
        initial = env.observe()
        start = initial["battle_tick"]
        atomic_json(pending/"initial.json",dict(seed=job["seed"],rng=initial_rng,deck=deck,imitates=imitates,pre_roll_ticks=prep,
                                                state=initial["board"],first_battle_tick=start))
        timing["scenario_prepare"] = perf_counter()-begun
        video = stack.enter_context(VideoSink(pending/"rgb.mkv",threads=getattr(args,"encoder_threads",2),
                                               timing=timing if measured else None)) if use_video else None
        executor = None
        if "interaction_v176" in job or job.get("p_r2", {}).get("kind") == "wake":
            from .interactions import Executor

            executor = Executor(c,job,rng)
            if supervision == "act_e":
                c.plant_optical = any(request.method in ("plant","shovel") for request in executor.requests.values())
        begun = perf_counter()
        for i in range(job["frames"]):
            if executor is not None:
                executor.frame(i)
            elif "supplement_v176" in job:
                from .supplement_scenes import before_frame

                before_frame(c, job, i, start)
            elif "targeted" in job:
                from .targeted import before_frame

                before_frame(c, job, i)
            elif role=="evidence" and args.formal and "p_r2" not in job:
                evidence_script(c,i)
            elif sequence and job["scene"] in ("actions","multi"):
                script(c,i,start,job["scene"])
            bgr,native,optical,snapshot = c.read(verify=i==0)
            tick = start + i*job["sample_ticks"]
            if i==0 and not snapshot["rgb_state_verified"]:
                raise ValueError("Diagnostic draw could not verify same tick")
            actual = env.observe()["battle_tick"]
            if actual != tick:
                raise ValueError(f"Sampling stopped at {actual}, expected {tick} in {job['id']}")
            degraded = args.formal and role=="static" and job["group"]!="negatives" and i%20 == job["seed"]%20
            if degraded:
                occluded = np.zeros((600,800),dtype=bool)
                occluded[:82] = True
                bgr[occluded] = (24,24,24)
                optical = optical_exclusion(optical,occluded)
                for digit in optical["digits"]:
                    digit["hud_obscured"] = True
            elif job.get("supplement_v176", {}).get("category") == "H-Digit":
                from .supplement_scenes import degrade_hud

                bgr, optical = degrade_hud(bgr, optical, i)
            hashing = perf_counter()
            rgb_digest = rgb_sha(bgr)
            timing["frame_hash"] += perf_counter()-hashing
            row = dict(frame_id=i,source_id=job["id"],scene_id=job["id"],segment_id=job["id"],
                       split=job["split"],seed=job["seed"],tick=tick,pts=tick-start,time_base=[1,100],
                       time_us=(tick-start)*10000,sample_kind=job["kind"],scenario_group=job["group"],
                       rgb_sha256=rgb_digest,native_truth=native,optical=optical,
                       calibration={"rect":[0,0,800,600]},render_validation=snapshot)
            if executor is not None:
                observed = env.observe()
                row["interaction_state"] = {"pointer":list(executor.point),
                                            "cursor":observed["legal"]["cancel_cursor"],
                                            "cob_aim":observed.get("cob_aim")}
            if degraded:
                row["degradation"] = {"hud_overlay":True,"seed":job["seed"]}
            elif job.get("supplement_v176", {}).get("category") == "H-Digit" and i % 8 in (2, 3, 4):
                row["degradation"] = {"hud_perturbation":True,"seed":job["seed"]}
            if video:
                video.write(bgr,(tick-start)*10)
                row.update(video="rgb.mkv",video_index=i,video_pts_ms=(tick-start)*10,sha256=row["rgb_sha256"])
            else:
                path = pending/"images"/f"{i:04}.png"
                if not cv2.imwrite(str(path),bgr,[cv2.IMWRITE_PNG_COMPRESSION,3]):
                    raise OSError(path)
                row.update(image=f"images/{i:04}.png",sha256=digest(path))
            data.append(row)
            if i+1 < job["frames"]:
                env.advance(job["sample_ticks"])
        timing["capture_loop"] = perf_counter()-begun
        if measured:
            env._call("v17_rng")
            shutil.copyfile(rng_file,pending/"engine-rng-final.txt")
            if c.atlas!="rgba":
                env._call("v17_layer_stats")
                stats = rng_file.with_name("v17.1-layer-stats.txt")
                names = ("native_draw_with_replay", "native_layer_replay", "native_atlas_readback",
                         "native_layer_write", "native_rgb_read_and_write", "native_atlas_read_bytes")
                timing.update(zip(names,map(float,stats.read_text().split()),strict=True))
        begun = perf_counter()
        if sequence:
            action_data = actions(c,data,job,start)
            if executor is not None:
                from .interaction_audit import audit

                action_data["interaction_process"] = audit(action_data,executor.completed,data,env.events,start)
            atomic_json(pending/"actions.json",action_data)
        atomic_json(pending/"events.json",dict(inputs=c.inputs,events=env.events,drops=env.event_drops,
                                               mechanical_script=job,python_rng_final=rng.getstate()))
        session = str(env.directory)
    for filename in ("v17.1-layers.bin","v17.1-reference.bin","v17.1-layer-stats.txt","v9-frame.ppm"):
        (Path(session)/"profile"/filename).unlink(missing_ok=True)
    if use_video:
        before_verify = perf_counter()
        verify_video(pending/"rgb.mkv",data)
        timing["decode_rgb_pts_audit"] = perf_counter()-before_verify
    timing["sidecars_and_shutdown"] = perf_counter()-begun-timing["decode_rgb_pts_audit"]
    begun = perf_counter()
    labels_path = pending/"labels.jsonl.gz"
    with labels_path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as archive:
            with io.TextIOWrapper(archive,encoding="utf-8",newline="\n") as out:
                for row in data:
                    out.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
    hashes = {p.relative_to(pending).as_posix():digest(p) for p in sorted(pending.rglob("*")) if p.is_file()}
    digest_sequences = {key: hashlib.sha256(json.dumps([r[key] for r in data]).encode()).hexdigest()
                         for key in ("rgb_sha256","time_us")}
    manifest = dict(version=VERSION, supervision_version=NATIVE_SUPERVISION_VERSION,
                    label_status="development" if not args.formal else "pending_review",
                    frames=len(data), plan=job, files=hashes, fingerprint=fingerprint, engine_sha256=identity["engine"],
                    labels_file=labels_path.name, labels_sha256=hashes[labels_path.name],
                    actions_sha256=hashes.get("actions.json"),storage="ffv1" if use_video else "png",
                    series_hashes=digest_sequences, seconds=perf_counter()-start_time, native_session=session)
    manifest["supervision_profile"] = supervision
    manifest["optical_fields"] = sorted(data[0]["optical"])
    manifest["generator_version"] = "v176-selective-1" if supervision == "act_e" else "v176-full"
    if measured:
        timing["labels_and_file_digests"] = perf_counter()-begun
        manifest["performance"] = dict(timing)
    atomic_json(pending/"manifest.json",manifest)
    pending.rename(done)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--config",type=Path,default=PLANNER)
    parser.add_argument("--engine",type=Path,default=ENGINE)
    parser.add_argument("--resources",type=Path)
    parser.add_argument("--compiled-cache",type=Path,default=CACHE if CACHE.is_file() else None)
    parser.add_argument("--storage",choices=("png","ffv1"),default="ffv1")
    parser.add_argument("--formal",action="store_true")
    parser.add_argument("--execute-formal",action="store_true")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--select",action="append")
    parser.add_argument("--limit",type=int)
    parser.add_argument("--max-gib",type=float)
    parser.add_argument("--supplement",type=Path)
    parser.add_argument("--stage",choices=("visual","act"),help="Filter planned jobs without changing their seeds or splits")
    parser.add_argument("--stop-file",type=Path,help="Stop submitting jobs when this file exists")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--retries",type=int,default=1)
    parser.add_argument("--profile-stages",action="store_true")
    parser.add_argument("--encoder-threads",type=int,choices=(1,2),default=2)
    parser.add_argument("--supervision",choices=("full_visual","act_e"),default="full_visual")

    parser.set_defaults(sample_draw_only=False, reuse_capture=False, layer_atlas="rgba", check_projection=False)
    args = parser.parse_args()
    config = read_json(args.config)
    tasks = list(plan(config,args.formal))
    if args.supplement:
        tasks = read_json(args.supplement)["jobs"]
        if len(tasks)>config["limits"]["supplement_max_scenes"] or (args.formal and not args.execute_formal and not args.dry_run):
            parser.error("Supplement exceeds the approved run bounds")
    if args.stage:
        tasks = [task for task in tasks if (task["role"] == "act") == (args.stage == "act")]
    if args.select:
        by_id = {task["id"]:task for task in tasks}
        tasks = [by_id[item] for item in args.select]
    if args.limit:
        tasks = tasks[:args.limit]
    if not tasks:
        parser.error("No selected tasks")
    if args.supervision == "act_e" and any(
        j["role"]!="act" or "interaction_v176" not in j or "supplement_v176" in j for j in tasks
    ):
        parser.error("act_e requires native interaction ACT jobs")
    if args.workers < 1 or args.retries < 0 or (args.max_gib is not None and args.max_gib <= 0):
        parser.error("Use positive workers and output cap, and a nonnegative retry limit")
    validate_jobs(tasks)
    if args.dry_run:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        if args.output.exists():
            raise FileExistsError(args.output)
        atomic_json(args.output,{"requested_formal":args.formal,"jobs":tasks,"frames":sum(j["frames"] for j in tasks),
                                 "partition_counts":dict(Counter(f'{j["split"]}:{j["role"]}' for j in tasks))})
        return
    if args.formal and not args.execute_formal:
        parser.error("Use --dry-run for planning or --execute-formal when authorized")
    if not args.formal and (len(tasks)>48 or sum(j["frames"] for j in tasks)>8000):
        parser.error("Development generation exceeds bound")
    if args.formal and args.max_gib is None:
        parser.error("Formal generation requires a validated --max-gib disk budget")
    args.resources = args.resources or steam_resources(DEFAULT_CONFIG)
    cv2.setNumThreads(1)
    metadata = resource_manifest(args.resources)
    identity = dict(supervision_version=NATIVE_SUPERVISION_VERSION,
                    engine=digest(args.engine),resource_sha256=metadata["main_pak_sha256"],
                    resource_properties=metadata["properties"],environment=platform.platform(),
                    python=platform.python_version(),opencv=cv2.__version__,numpy=np.__version__,
                    files={p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name("optical.py"),
                                                     Path(__file__).with_name("storage.py"),Path(__file__).with_name("schedule.py"),Path(__file__).with_name("augment.py"),args.config)},
                    compiled_cache=digest(args.compiled_cache) if args.compiled_cache else None,storage=args.storage)
    if any("targeted" in task for task in tasks):
        source = Path(__file__).with_name("targeted.py")
        identity["files"][source.name] = digest(source)
    if any("interaction_v176" in task for task in tasks):
        for name in ("interactions.py","interaction_audit.py"):
            source = Path(__file__).with_name(name)
            identity["files"][name] = digest(source)
    if any("p_r2" in task for task in tasks):
        for name in ("p_r2_scenes.py", "interactions.py", "interaction_audit.py"):
            identity["files"][name] = digest(Path(__file__).with_name(name))
    if any(j.get("interaction_v176",{}).get("case")=="rebuild" for j in tasks):
        source = Path(__file__).with_name("rebuild_scenes.py")
        identity["files"][source.name] = digest(source)
    if args.sample_draw_only or args.reuse_capture or args.profile_stages or args.encoder_threads!=2:
        identity["performance_mode"] = dict(sample_draw_only=args.sample_draw_only,encoder_threads=args.encoder_threads,
                                             reuse_capture=args.reuse_capture,profile_stages=args.profile_stages,
                                             lp_threads=os.environ.get("LP_NUM_THREADS"))
        identity["files"]["v17_1_capture.py"] = digest(Path(__file__).parents[1]/"tools/v17_1_capture.py")
    if args.supervision!="full_visual" or args.layer_atlas!="rgba" or args.check_projection:
        identity["supervision_profile"] = args.supervision
        identity["layer_atlas"] = args.layer_atlas
        identity["check_projection"] = args.check_projection
        identity["files"]["v17_1_capture.py"] = digest(Path(__file__).parents[1]/"tools/v17_1_capture.py")
    if any("supplement_v176" in task for task in tasks):
        source = Path(__file__).with_name("supplement_scenes.py")
        identity["files"][source.name] = digest(source)
        if any(task.get("supplement_v176", {}).get("closeout") for task in tasks):
            source = source.with_name("closeout_scenes.py")
            identity["files"][source.name] = digest(source)
    args.output.mkdir(parents=True,exist_ok=True)
    bounds = args.max_gib or config["limits"]["pilot_max_gib"]
    with file_lock(args.output/".generation.lock"):
        if not schedule(tasks,args.output,identity,lambda job,resume: run_job(job,args,config,identity,resume=resume),
                        workers=args.workers,retries=args.retries,resume=args.resume,max_bytes=bounds*1024**3,
                        free_fraction=config["limits"]["minimum_free_fraction"],stop_file=args.stop_file):
            raise SystemExit(1)


if __name__=="__main__":
    main()
