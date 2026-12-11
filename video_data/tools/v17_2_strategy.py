"""Derive timestamp-aligned V17.2 strategy data and sampling comparisons."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from time import perf_counter

import cv2
import pyarrow as pa
import pyarrow.parquet as pq

from ..calibration import Calibration
from ..clock.pipeline import export as export_clock, load as load_clock
from ..dataset import Dataset
from ..reader import VideoReader
from ..review import Review
from ..sources import atomic_json, read_json
from ..zombies.detect import Detector, Detection, iou
from ..zombies.part_metrics import PRIORITY
from ..zombies.registry import CLASS_ID, CLASSES
from ..zombies.track import Tracker, anchor, lane
from .interaction_cues import collect

SCORE = .50
FIELD_KEYS = ('value','status','confidence','score','evidence_id','prior_evidence_id','observed_at',
              'age_us','uncertainty','method')
CELL_FIELDS = ('subject','base','protection','ladder','crater','sleep','special','damage',
               'cob_ready','cob_entity_id','cob_side','occlusion','transient_objects')
CARD_FIELDS = ('plant','imitater','cooling','available','cooldown_ratio','cooldown_seconds',
               'selected','cost','affordable','unavailable_reason')


def value(row, key):
    return (row.get(key) or {}).get('value')


def compact(row):
    if not row:
        return dict(value=None,status='unknown')
    return {k: row[k] for k in FIELD_KEYS if row.get(k) is not None or k in ('value','status')}


def group(rows, key='frame_id'):
    data=defaultdict(list)
    for row in rows:
        data[row[key]].append(row)
    return data


def lane_features(items):
    result=[]
    for r in range(1,7):
        found = [d for d in items if d['row']==r]
        types = Counter(d['class_slug'] for d in found)
        zones = Counter('left' if d['anchor_x']<800/3 else 'right' if d['anchor_x']>=1600/3 else 'center'
                        for d in found)
        result.append(dict(row=r, visible_count=len(found), unknown_count=types['unknown'], by_class=types,
                           nearest_x=min((p['anchor_x'] for p in found),default=None), regions=zones,
                           priority=sorted(set(types)&PRIORITY)))
    return result


def pack_detection(item, calibration, identifier):
    x, _ = anchor(item)
    kind=item.class_id
    return dict(id=str(identifier), box=calibration.raw_rect(item.box), score=item.score,
                class_slug=CLASSES[kind].slug if kind is not None else 'unknown',
                anchor_x=float(x), row=lane(item,calibration.y))


def overlay(items):
    return dict(parts=[], entities=[
        dict(id=d['id'], box=d['box'], score=d['score'], class_slug=d['class_slug'], lane=d['row'],
             track_id=d.get('track_id')) for d in items])


def packed_candidate(rows):
    return [dict(id=d['detection_id'], box=d['raw_box'], score=d['confidence'],
                 class_slug=d['class_slug'], row=d['row'],anchor_x=d['anchor_x'],
                 class_score=d['class_score'],observable=d['observable']) for d in rows if d['confidence']>=SCORE]


def comparisons(dataset, origin, frames, raw, candidate):
    segments = {}
    for segment in dataset.rows('segments'):
        if segment['calibration_json'] and segment['full_recognition']:
            doc=json.loads(segment['calibration_json'])
            segments[segment['segment_id']]=Calibration(tuple(doc['rect']),tuple(doc['x']),tuple(doc['y']))
    settings=read_json(Path('configs/video-v17.json'))
    a=Detector(Path(settings['detector']),settings['size'],workers=2)
    a_track,c_track=Tracker(),Tracker()
    rows=[]
    elapsed=Counter()
    with VideoReader(origin['media']) as reader:
        reader.seek(frames[0]['video_time_us'])
        scheduled={r['pts']:r for r in frames}
        scene=None
        missed=0
        for decoded in reader.frames():
            if decoded.video_time_us > frames[-1]['video_time_us']:
                break
            frame=scheduled.pop(decoded.pts,None)
            if frame is None:
                continue
            stamp=frame['video_time_us']
            seg=frame['segment_id']
            fid=frame['frame_id']
            cal=segments[seg]
            if seg!=scene:
                a_track.reset()
                c_track.reset()
                missed=0
                scene=seg
            image=cal.normalize(decoded.image())
            start=perf_counter()
            items=a.detect(image,supplement=True,lost=missed)
            links=a_track.next(stamp,items,cal.y)
            missed=sum(t.seen_us!=stamp for t in links)
            elapsed['A']+=perf_counter()-start
            a_vis=[dict(pack_detection(t.detection,cal,t.id),track_id=t.id,row=t.lane)
                   for t in links if t.seen_us==stamp]
            c_items=[Detection(d['box'],CLASS_ID.get(d['class_slug']),d['confidence'],d['method'],
                               d['clipped'],d['class_score'],d['observable'],d['row'],(d['anchor_x'],d['anchor_y']))
                     for d in raw[fid]]
            start=perf_counter()
            c_links=c_track.next(stamp,c_items,cal.y)
            elapsed['C-Basic-Track']+=perf_counter()-start
            c_vis=[dict(pack_detection(t.detection,cal,t.id),track_id=t.id,row=t.lane)
                   for t in c_links if t.seen_us==stamp]
            c=candidate[fid]
            rows.append(dict(pts=frame['pts'], video_time_us=stamp, frame_id=fid, segment_id=seg,
                             excluded_frozen=frame['pts'] in origin['excluded_frozen_pts'],
                             raw=dict(A=a_vis, **{'C-Basic':c,'C-Basic-Track':c_vis}),
                             tracked_predictions={'A':missed,'C-Basic-Track':sum(t.seen_us!=stamp for t in c_links)}))
        if scheduled:
            raise ValueError(f'Cached PTS missing in source {origin["name"]}: {list(scheduled)[:5]}')
    return rows, dict(elapsed)


def sampling(rows):
    results={}
    traces={}
    for hz, name in ((1,'S1'),(2,'S2'),(5,'S5')):
        errors, ages, delay = [], [], []
        baseline_runs = 0
        captures = 0
        by_type = Counter()
        missed_by_type = Counter()
        sampled=0
        latest=None
        traces[name]={}
        for seg in group(rows,'segment_id').values():
            if not seg:
                continue
            chosen = {i*5//hz for i in range((len(seg)*hz+4)//5)}
            chosen.add(0)
            spans={}
            stopped=[]
            for i,row in enumerate(seg):
                truth=lane_features(row['raw']['C-Basic'])
                sampled_here=i in chosen
                if sampled_here:
                    latest=row
                    sampled+=1
                current=lane_features(latest['raw']['C-Basic'])
                stamp=row['video_time_us']
                traces[name][row['frame_id']]=dict(sampled=sampled_here, basis_pts=latest['pts'],
                    basis_us=latest['video_time_us'], lanes=current, basis_excluded=latest['excluded_frozen'])
                if row['excluded_frozen'] or latest['excluded_frozen']:
                    continue
                ages.append(stamp-latest['video_time_us'])
                errors.extend(abs(a['visible_count']-b['visible_count']) for a,b in zip(current,truth))
                reference={(r['row'],k) for r in truth for k in r['priority']}
                prediction={(r['row'],k) for r in current for k in r['priority']}
                ended=spans.keys()-reference
                stopped.extend((k,spans.pop(k)) for k in ended)
                for k in reference:
                    if k not in spans:
                        spans[k]=[stamp,None]
                    if sampled_here and k in prediction and spans[k][1] is None:
                        spans[k][1]=stamp
            stopped.extend(spans.items())
            baseline_runs+=len(stopped)
            captures+=sum(end is not None for _,(_,end) in stopped)
            delay.extend(end-start for _,(start,end) in stopped if end is not None)
            by_type.update(kind for (_,kind),_ in stopped)
            missed_by_type.update(kind for (_,kind),(_,end) in stopped if end is None)
        results[name]=dict(sampled_frames=sampled, lane_mae_vs_S5=sum(errors)/len(errors) if errors else None,
                           average_age_ms=sum(ages)/max(len(ages),1)/1000,max_age_ms=max(ages,default=0)/1000,
                           brief_priority_presence_runs=baseline_runs, presence_runs_captured=captures,
                           missed_runs=baseline_runs-captures, presence_runs_by_type=dict(by_type),
                           missed_by_type=dict(missed_by_type),
                           first_seen_delay_ms=sum(delay)/max(len(delay),1)/1000)
    return results,traces


def state_at(review, frame, cache, schedule):
    hud, cells, cards, _ = review.board(frame,"causal")
    stamp=frame["video_time_us"]
    si=bisect_right(cache["times"],stamp)-1
    z=cache["rows"][si] if si>=0 else None
    if z and (z["segment_id"]!=frame.get("segment_id") or stamp-z["video_time_us"] > 400_000):
        z=None
    if z and z["excluded_frozen"]:
        z=None
    threats = {}
    if z:
        for hz, traces in schedule.items():
            sample = traces[z["frame_id"]]
            age=stamp-sample["basis_us"]
            usable=not sample['basis_excluded']
            threats[hz]=dict(basis_pts=sample["basis_pts"] if usable else None,
                             basis_us=sample["basis_us"] if usable else None,
                             age_us=age if usable else None,
                             status=("observed" if not age else "prior_observation") if usable else "unknown",
                             lanes=sample["lanes"] if usable else None)
    else:
        threats={k:dict(basis_pts=None,basis_us=None,age_us=None,status="unknown",lanes=None) for k in schedule}
    board=[dict(row=r,col=c,**{k:compact(cells.get((r,c),{}).get(k)) for k in CELL_FIELDS})
           for r in range(1,7) for c in range(1,10)]
    deck=[dict(slot=s,**{k:compact(fields.get(k)) for k in CARD_FIELDS}) for s,fields in sorted(cards.items())]
    cannon=[dict(row=c["row"],col=c["col"],entity=c["cob_entity_id"],ready=c["cob_ready"],
                 occupied_cols=[c["col"], c["col"]+1])
            for c in board if c["cob_side"]["value"]=='left' and c["subject"]["value"]==47
            and c["cob_entity_id"]["value"] is not None]
    missing=[k for k,flag in (("plant_grid_complete", any(c["subject"]["value"] is None for c in board)),
               ("sun",value(hud or {},"sun") is None),
               ("card_availability",not deck or any(c["available"]["value"] is None for c in deck)),
               ("card_cooldown_seconds",not deck or any(c["cooldown_seconds"]["value"] is None for c in deck)),
               ("zombie_threats",z is None),("game_time",value(hud or {},"game_time_cs") is None)) if flag]
    return dict(state_id=f"{frame['source_id']}:{frame['pts']}", frame_id=frame['frame_id'],
                source_id=frame['source_id'],source_pts=frame['pts'],video_time_us=stamp,
                time_base=[frame['time_base_num'],frame['time_base_den']], segment_id=frame.get('segment_id'),
                scene=frame["scene_value"], hud={k:compact((hud or {}).get(k)) for k in
                                               ("sun","flags","wave","progress","phase","game_time_cs")},
                board=board,cards=deck,cob=cannon,threats=threats,
                visible_zombies=z["raw"]["C-Basic"] if z else None, missing=missing)


def pair_frames(frames, actions, excluded):
    """Find strictly bracketing observations within the action's own segment."""
    by_id = {f["frame_id"]: f for f in frames}
    by_segment = defaultdict(list)
    for f in frames:
        if f["video_time_us"] is not None and f["pts"] is not None and not f.get("corrupt") and f["pts"] not in excluded:
            by_segment[f["episode_id"], f.get("segment_id")].append(f)
    indices = {}
    for key, rows in by_segment.items():
        rows.sort(key=lambda f: f["video_time_us"])
        indices[key] = ([f["video_time_us"] for f in rows], rows)
    emitted = set()
    for action in actions:
        start, end = action["earliest_video_time_us"], action["latest_video_time_us"]
        if start is None or end is None or start > end or action["action_id"] in emitted:
            continue
        emitted.add(action["action_id"])
        source = by_id.get(action["frame_id"])
        first = second = None
        if source and source["episode_id"] == action["episode_id"]:
            times, rows = indices.get((source["episode_id"], source.get("segment_id")), ([], []))
            i, j = bisect_left(times, start)-1, bisect_right(times, end)
            if i >= 0 and j < len(rows):
                first, second = rows[i], rows[j]
        yield action, first, second


def export_strategy(root, folder, origin, *, clock_dir="clock"):
    dataset=Dataset(folder)
    stage=perf_counter()
    cues_path=folder/'pointer-cues.json'
    if not cues_path.exists():
        atomic_json(cues_path,collect(folder,seek_exact=True))
    cues=read_json(cues_path)
    clock_path=folder/clock_dir
    clock_summary=(read_json(clock_path/'clock.json') if (clock_path/'clock.json').exists()
                   else export_clock(load_clock(folder,cues_path),clock_path))
    actions=list(Dataset(clock_path).rows('actions'))
    events=list(Dataset(clock_path).rows('events'))
    frame_rows=list(dataset.rows('frames'))
    c_frames=[f for f in frame_rows if f['zombie_detection_status']=='detected']
    if not c_frames:
        raise ValueError('Extracted clip has no calibrated battle observations')
    raw=group(dataset.rows('zombie_detections'))
    candidate={f['frame_id']:packed_candidate(raw[f['frame_id']]) for f in c_frames}
    comparisons_rows,cost = comparisons(dataset,origin,c_frames,raw,candidate)
    summary,trace=sampling(comparisons_rows)
    cache=dict(rows=comparisons_rows,times=[r['video_time_us'] for r in comparisons_rows])
    review=Review(folder)
    excluded=set(origin['excluded_frozen_pts'])
    wanted={f['frame_id']:f for f in c_frames if f['pts'] not in excluded}
    transition=[]
    for action, first, second in pair_frames(frame_rows, actions, excluded):
        usable=first is not None and second is not None
        if usable:
            wanted[first['frame_id']]=first
            wanted[second['frame_id']]=second
        transition.append(dict(action_t={k:action.get(k) for k in (
            "action_id","action_type","plant","slot","row","col","target_x","target_y","visual_time_evidence",
            "earliest_video_time_us","latest_video_time_us","related_event_ids","entity_layer","success")},
            pre_frame=first['frame_id'] if usable else None, post_frame=second['frame_id'] if usable else None,
            delta_t_us=second['video_time_us']-first['video_time_us'] if usable else None))
    states={}
    for fid,f in sorted(wanted.items()):
        states[fid]=state_at(review,f,cache,trace)
    pairs=Counter()
    pre_threat_ages=defaultdict(list)
    for row in transition:
        before,after=states.get(row.pop('pre_frame')),states.get(row.pop('post_frame'))
        row['state_t']=before['state_id'] if before else None
        row['state_next']=after['state_id'] if after else None
        row['missing']=sorted(set((before or {}).get('missing',[])+(after or {}).get('missing',[])))
        row['status']='needs_manual_review' if before and after else 'temporarily_unusable'
        if before and after:
            assert before['video_time_us']<row['action_t']['earliest_video_time_us']<=row['action_t']['latest_video_time_us']<after['video_time_us']
            for name,p in before["threats"].items():
                if p["basis_us"] is not None:
                    pre_threat_ages[name].append(row['action_t']['earliest_video_time_us']-p["basis_us"])
        pairs[row['status']]+=1
    target=root/'strategy'/origin['name']
    target.mkdir(parents=True,exist_ok=True)
    for name, values in [('states',states.values()),('transitions',transition),('sampling',comparisons_rows)]:
        with gzip.open(target/f'{name}.jsonl.gz','wt',encoding='utf8') as file:
            for row in values:
                file.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    # Keep timestamps and join keys queryable without relying on variable nested Arrow inference.
    state_table = pa.table({
        "state_id": pa.array([r["state_id"] for r in states.values()], type=pa.string()),
        "source_pts": pa.array([r["source_pts"] for r in states.values()], type=pa.int64()),
        "video_time_us": pa.array([r["video_time_us"] for r in states.values()], type=pa.int64()),
        "state_json": pa.array([json.dumps(r, ensure_ascii=False) for r in states.values()], type=pa.large_string()),
    })
    transition_table = pa.table({
        "action_id": pa.array([r["action_t"]["action_id"] for r in transition], type=pa.string()),
        "state_t": pa.array([r["state_t"] for r in transition], type=pa.string()),
        "state_next": pa.array([r["state_next"] for r in transition], type=pa.string()),
        "earliest_us": pa.array([r["action_t"]["earliest_video_time_us"] for r in transition], type=pa.int64()),
        "latest_us": pa.array([r["action_t"]["latest_video_time_us"] for r in transition], type=pa.int64()),
        "status": pa.array([r["status"] for r in transition], type=pa.string()),
        "transition_json": pa.array([json.dumps(r, ensure_ascii=False) for r in transition], type=pa.large_string()),
    })
    pq.write_table(state_table, target/"states.parquet", compression="zstd")
    pq.write_table(transition_table, target/"transitions.parquet", compression="zstd")
    for mode,key in [('A','A'),('C-Basic','C-Basic')]:
        predictions=[dict(pts=r['pts'],video_time_us=r['video_time_us'],**overlay(r['raw'][key]))
                     for r in comparisons_rows]
        atomic_json(folder/f'comparison-{mode}.json',dict(schema='pvz-part-predictions-1',
                    source_sha256=origin['sha256'],frames=predictions))
    jumps=[dict(pts=226000,seconds=226.,kind='digger_review')] if origin['name']=='pressure' else []
    for action in actions:
        if action["earliest_video_time_us"] is not None:
            jumps.append(dict(seconds=action["earliest_video_time_us"]/1e6,kind=value(action,"action_type")))
    atomic_json(folder/'strategy-navigation.json',jumps)

    quality=read_json(folder/'quality.json')
    candidate_seconds=quality["timing_seconds"].get("zombie_detection",0.)
    real_comparison=Counter()
    for row in comparisons_rows:
        if row['excluded_frozen']:
            continue
        for name, entities in row['raw'].items():
            real_comparison[f'{name}:visible']+=len(entities)
            real_comparison[f'{name}:unknown_class']+=sum(d['class_slug']=='unknown' for d in entities)
            real_comparison[f'{name}:duplicates_iou_50']+=sum(
                any(d['class_slug']==old['class_slug'] and iou(d['box'],old['box'])>=.50 for old in entities[:i])
                for i,d in enumerate(entities))
        real_comparison.update({f'{k}:prediction_only':v for k,v in row['tracked_predictions'].items()})
    for report in summary.values():
        report["estimated_inference_seconds"]=candidate_seconds*report["sampled_frames"]/len(c_frames)
    meta=dict(clip=origin,quality=quality,clock=clock_summary,cues=cues['counts'],
              pointer_seconds=cues['seconds'],wall_seconds=perf_counter()-stage,analysis_seconds=cost,
              states=len(states),actions=dict(Counter(value(a,'action_type') for a in actions)),
              events=dict(Counter(value(e,'event_type') for e in events)),pairs=dict(pairs),
              missing=dict(Counter(m for s in states.values() for m in s['missing'])),
              real_comparison=real_comparison, sampling=summary,
              action_pre_threat_age={name:dict(n=len(ages),average_ms=sum(ages)/len(ages)/1000,
                                               max_ms=max(ages)/1000) for name,ages in pre_threat_ages.items()},
              sampling_pts=len(comparisons_rows),prediction_seconds=candidate_seconds,
              samples=dict(states=[{k:v for k,v in s.items() if k not in ('board','cards','visible_zombies')}
                                   for s in list(states.values())[:1]],transitions=transition[:3]))
    atomic_json(target/'summary.json',meta)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--clip',required=True)
    a=p.parse_args()
    origin=next(c for c in read_json(a.run/'clips.json') if c['name']==a.clip)
    cv2.setNumThreads(2)
    export_strategy(a.run,a.run/'streams'/a.clip/'candidate',origin)


if __name__=='__main__':
    main()
