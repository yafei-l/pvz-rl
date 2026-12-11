"""Review evidence from actual input, native outcomes and rendered frames."""
from collections import Counter
from math import hypot

from ..v174.data import action_targets
from .interactions import CURSOR, SCHEMA

STEP=50_000


def visible(rows,kind,first,last,entity=None):
    if kind is None:
        return []
    out=[]
    for row in rows:
        if not first<=row["tick"]<=last:
            continue
        matches=[o for o in row["optical"]["evidence"]["objects"] if o["kind"]==kind
                 and o.get("visible") is True and (entity is None or o.get("entity_id")==entity)]
        if matches:
            o=matches[0]
            out.append({"frame":row["frame_id"],"time_us":row["time_us"],"box":o["box"],"center":o["center"]})
    return out


def intervals(evidence):
    groups=[]
    for el in evidence:
        if not groups or el["frame"]!=groups[-1]["last_frame"]+1:
            groups.append({"start_us":el["time_us"],"last_us":el["time_us"],"first_frame":el["frame"],
                           "last_frame":el["frame"],"frames":1,"sampled_duration_us":STEP})
        else:
            item=groups[-1]
            item.update(last_us=el["time_us"],last_frame=el["frame"],frames=item["frames"]+1,
                        sampled_duration_us=item["sampled_duration_us"]+STEP)
    return groups


def native_attachment(rows, target, start_us):
    return intervals([{"frame":row["frame_id"],"time_us":row["time_us"]}
                      for row in rows if row["time_us"]>=start_us and any(
                          [c["row"],c["col"]]==target and "coffee_bean" in c.get("transient_objects",())
                          for c in row["native_truth"]["cells"])])


def feedback(details,rows,events,start):
    tick=details["input_tick"]
    kind=details["method"]
    data={"result_us":None if details["result_tick"] is None else (details["result_tick"]-start)*10000}
    if kind=="plant" and details.get("plant")==35 and details["observed_result"]=="success":
        r,c=details["target"]
        started=next((e[0] for e in events if e[1]=="coffee_started" and e[0]>=tick and
                      [e[4]+1,e[5]+1]==[r,c]),None)
        data["coffee_started_us"]=None if started is None else (started-start)*10000
        observed=[]
        attached=[]
        for row in rows:
            if row["tick"]<tick:
                continue
            raw=next(cel for cel in row["native_truth"]["cells"] if (cel["row"],cel["col"])==(r,c))
            optical=next(cel for cel in row["optical"]["cells"] if (cel["row"],cel["col"])==(r,c))
            if optical.get("visible_coffee_attachment"):
                attached.append({"frame":row["frame_id"],"time_us":row["time_us"]})
            if started is not None and row["tick"]>=started and raw["subject"] not in (-1,None) and raw["sleep"] is False:
                observed.append(row["time_us"])
        data["attachment_visible"]=intervals(attached)
        data["native_attachment"]=native_attachment(rows,[r,c],(tick-start)*10000)
        data["first_awake_observation_us"]=observed[0] if observed else None
    if kind=="sun" and details["observed_result"]=="success":
        bank=details["before_commit"]["sun"]
        data["first_bank_increase_us"]=next((r["time_us"] for r in rows if r["tick"]>tick and
                                             r["native_truth"]["board"]["sun"]>bank),None)
    return data


def audit(action_data,details,rows,events,start):
    segment=action_data["segments"][0]
    if action_data["unconfirmed_inputs"] or not segment["exhaustive"]:
        raise ValueError(f"Unconfirmed native actions: {action_data['unconfirmed_inputs']}")
    for i,row in enumerate(rows):
        if (i,row["time_us"],row["tick"],row.get("video_pts_ms"))!=(row["frame_id"],i*STEP,start+5*i,i*50):
            raise ValueError("ACT frame, tick and FFV1 PTS diverged")
    actions=[a for a in segment["events"] if a["actor"]=="player"]
    indexed={a["interaction_index"]:a for a in actions if "interaction_index" in a}
    if set(indexed)!=set(range(len(details))) or len({a["input_us"] for a in actions})!=len(actions):
        raise ValueError("Action scheduling lost a confirmation or put actions on one tick")
    clips=[]
    for i,action in enumerate(details):
        label=indexed[i]
        kind=action["method"]
        commit=action["input_tick"]
        select=action["selection"]
        steps=action["trace"]
        if any(b["tick"]<=a["tick"] for a,b in zip(steps,steps[1:])):
            raise ValueError("Multiple interaction stages on one native tick")
        if label["input_us"]!=(commit-start)*10000:
            raise ValueError("ACT input does not align with the native click")
        if select is None:
            evidence=visible(rows,"sun",steps[0]["tick"],commit-1,action["entity_id"])
        else:
            evidence=visible(rows,CURSOR[kind],select,commit-1)
        stages=intervals(evidence)
        moved=max((hypot(a["center"][0]-b["center"][0],a["center"][1]-b["center"][1]) for a in evidence for b in evidence),default=0)
        resolution=action.get("reset_tick",commit)
        aftermath=next((r for r in rows if r["tick"]>=resolution+5),None)
        cursor_cleared=kind=="sun" or aftermath is not None and not aftermath["interaction_state"]["cursor"]
        visual_cleared=(kind=="sun" or aftermath is not None and not any(
            o["kind"]==CURSOR[kind] and o["visible"] is True
            for o in aftermath["optical"]["evidence"]["objects"]))
        if not cursor_cleared or not visual_cleared:
            raise ValueError("Native cursor or its visible overlay persisted after resolution")
        if kind=="sun":
            quality="native_collection" if evidence else "partial_visibility"
        elif action["speed"]=="fast":
            quality="native_fast" if evidence else "partial_visibility"
        else:
            quality="continuous" if max((x["frames"] for x in stages),default=0)>=3 and moved>=8 else "partial_visibility"
        label["observable"]=True if evidence else None
        label["visual_us"]=evidence[0]["time_us"] if evidence else None
        label["evidence_ids"]=[i["frame"] for i in evidence]
        label["selection_us"]=None if select is None else (select-start)*10_000
        label["input_result_us"]=action["result_tick"]*10000-start*10000 if action["result_tick"] is not None else None
        label["visual_intervals"]=stages
        phase=[{"stage":s["stage"],"time_us":(s["tick"]-start)*10000,"xy":s["xy"]} for s in steps]
        checked={"index":i,"kind":label["kind"],"method":kind,"speed":action["speed"],"result":label["result"],
                 "quality":quality,"visible_frames":len(evidence),"visible_intervals":stages,
                 "visible_displacement_px":round(moved,1),"boxes":evidence,"phases":phase,
                 "feedback":feedback(action,rows,events,start),"native":action}
        checked["visible_frames_with_frozen_zombies"]=sum(
            any(z.get("frozen_ticks",0)>0 for z in rows[item["frame"]]["native_truth"]["board"]["zombie_details"])
            for item in evidence)
        clips.append(checked)
    values=action_targets(segment["events"],segment["start_us"],len(rows),segment["exhaustive"])
    optical=Counter(o["kind"] for r in rows for o in r["optical"]["evidence"]["objects"] if o["visible"] is True)
    if not actions and (not any(r["native_truth"]["board"]["zombie_details"] for r in rows) or
                        len({r["rgb_sha256"] for r in rows})<80):
        raise ValueError("No-action review needs real ongoing battle activity")
    return {"schema":SCHEMA,"source":segment["id"],"frames":len(rows),"interval_us":STEP,
            "actions":clips,"optical_instances_by_frame":dict(optical),
            "action_target_support":{key:int(pair[1].sum()) for key,pair in values.items() if isinstance(pair,tuple)},
            "clip_feedback":{"natural_plant_loss":sum(e["kind"]=="plant_loss" for e in segment["events"] if e["actor"]=="natural"),
                             "native_cob_impacts":[(e[0]-start)*10000 for e in events if e[1]=="cob_impact" and e[0]>=start],
                             "frames_with_native_sun":sum(bool(r["native_truth"]["board"]["sun_pickups"]) for r in rows),
                             "native_cob_projectiles":sorted({a["id"] for r in rows for a in r["native_truth"]["board"]["cob_projectiles"]})}}
