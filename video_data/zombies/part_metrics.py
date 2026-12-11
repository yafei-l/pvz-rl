"""Recompute detector, association and full-region metrics from stored observations."""
from collections import Counter, defaultdict
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from pycocotools import mask

from ..sources import atomic_json, digest
from .detect import iou
from .part_mot import TrackingMetrics
from .parts import PARTS
from .registry import CLASSES


CLASSES_BY_NAME = [c.slug for c in CLASSES]
PRIORITY = {c.slug for c in CLASSES if c.priority}
THRESHOLDS = np.linspace(.5,.95,10)


def xyxy(box):
    x,y,w,h=box
    return x,y,x+w,y+h


def rate(n,d):
    return n/d if d else None


def prf(tp,fp,fn):
    return dict(tp=tp,fp=fp,fn=fn,predictions=tp+fp,support=tp+fn,precision=rate(tp,tp+fp),
                recall=rate(tp,tp+fn),f1=rate(2*tp,2*tp+fp+fn))


def matching(predictions, truth, typed=False, threshold=.5):
    candidates=list(range(len(truth)))
    found={}
    for i in sorted(range(len(predictions)),key=lambda n:-predictions[n]['score']):
        p=predictions[i]
        score,j=max(((iou(p['box'],xyxy(truth[j]['visible_box'])),j) for j in candidates
                     if not typed or p.get('category')==truth[j].get('visible_class')),default=(0,None))
        if score>=threshold:
            found[i]=j
            candidates.remove(j)
    return found


class RankedAP:
    def __init__(self, labels):
        self.labels=labels
        self.samples=defaultdict(list)
        self.support=Counter()

    def add(self,predictions,truth):
        indexed=defaultdict(list)
        proposed=defaultdict(list)
        for row in truth:
            indexed[row.get('visible_class')].append(row)
        for p in predictions:
            if p.get('category') in self.labels:
                proposed[p['category']].append(p)
        for label,rows in indexed.items():
            if label is not None:
                self.support[label]+=len(rows)
        for label,pool in proposed.items():
            pool.sort(key=lambda row:-row['score'])
            known=indexed[label]
            overlaps=np.asarray([[iou(p['box'],xyxy(r['visible_box'])) for r in known] for p in pool],
                                dtype=float).reshape(len(pool),len(known))
            ignored=np.asarray([max((iou(p['box'],xyxy(r['visible_box'])) for r in indexed[None]),default=0)
                                for p in pool])
            statuses=np.zeros((len(pool),len(THRESHOLDS)),dtype=np.int8)
            for j,t in enumerate(THRESHOLDS):
                taken=np.zeros(len(known),bool)
                for i,row in enumerate(overlaps):
                    remaining=np.flatnonzero((row>=t)&~taken)
                    if len(remaining):
                        taken[remaining[row[remaining].argmax()]]=True
                        statuses[i,j]=1
                    elif ignored[i]>=t:
                        statuses[i,j]=-1
            self.samples[label].extend((p['score'],s.tolist()) for p,s in zip(pool,statuses))

    def report(self):
        result={}
        for label in self.labels:
            rows=sorted(self.samples[label],key=lambda row:-row[0])
            support=self.support[label]
            statuses=np.asarray([r[1] for r in rows],dtype=np.int8).reshape(len(rows),len(THRESHOLDS))
            values=[]
            curves=[]
            grid=np.linspace(0,1,101)
            for column in statuses.T:
                considered=column[column!=-1]
                tp=(considered==1).cumsum()
                rec=tp/max(1,support)
                prec=tp/np.arange(1,len(tp)+1)
                envelope=np.maximum.accumulate(prec[::-1])[::-1]
                index=np.searchsorted(rec,grid)
                curve=np.r_[envelope,0.][index]
                values.append(float(curve.mean()) if support else None)
                curves.append(curve.tolist() if support else None)
            result[label]=dict(support=support,candidates=len(rows),ap50=values[0],
                               ap50_95=float(np.mean(values)) if support else None,pr50=curves[0])
        present=[r for r in result.values() if r['support']]
        return dict(map50=float(np.mean([r['ap50'] for r in present])) if present else None,
                    map50_95=float(np.mean([r['ap50_95'] for r in present])) if present else None,
                    supported_classes=len(present),recall_grid=np.linspace(0,1,101).tolist(),classes=result)


def example(frame,p,r,kind):
    return dict(kind=kind,image=frame.get('image'),scene_id=frame.get('scene_id'),pts_us=frame.get('pts_us'),
                prediction=p,truth=r)


class ScoreBook:
    def __init__(self,score=.5,parts=True,ranked=True):
        self.score,self.with_parts=score,parts
        self.ap=RankedAP(CLASSES_BY_NAME) if ranked else None
        self.part_ap=RankedAP(PARTS) if ranked and parts else None
        self.counts=Counter()
        self.classes=defaultdict(Counter)
        self.parts=defaultdict(Counter)
        self.confusion=defaultdict(Counter)
        self.slices=defaultdict(Counter)
        self.errors=Counter()
        self.samples=defaultdict(list)
        self.recovery=defaultdict(Counter)
        self.track_memory={}
        self.route_sum=Counter()
        self.priority_route_sum=Counter()
        self.mask_sum=Counter()
        self.runtime_seconds=0.
        self.runtime_count=0
        self.peak_rss=0

    def add(self,frame,predictions,parts=()):
        counts=self.counts
        gt=[r for r in frame['entities'] if r.get('alive',True) and r['visible_box']]
        fragments=[r for r in frame['entities'] if not r.get('alive',True) and r['visible_box']]
        counts.update(frames=1,hidden=sum(not r['visible_box'] for r in frame['entities']),
            visible=len(gt),unknown=sum(r.get('visible_class') is None for r in gt),fragments=len(fragments),
            tracking_frames=int(frame.get('tracking_available',False)))
        if frame.get('inference_seconds') is not None:
            self.runtime_count+=1
            self.runtime_seconds+=frame['inference_seconds']
            self.peak_rss=max(self.peak_rss,frame.get('rss_bytes',0))
        selected=[p for p in predictions if p['score']>=self.score and p.get('box')]
        if self.ap:
            self.ap.add(predictions,gt)
        matches=matching(selected,gt)
        typed=matching(selected,gt,typed=True)
        counts.update(tp=len(matches),fp=len(selected)-len(matches),fn=len(gt)-len(matches))
        associated={selected[i]['id']:gt[j]['id'] for i,j in matches.items()}
        typed_ids={j for i,j in typed.items() if gt[j].get('visible_class') is not None}
        matched_truth={j:i for i,j in matches.items()}
        unknown_p={i for i,j in matches.items() if gt[j].get('visible_class') is None}
        cls_evaluable=frame.get('classification_available',True)
        for i,p in enumerate(selected):
            target=gt[matches[i]] if i in matches else None
            name=p.get('category') or 'unknown'
            if name in CLASSES_BY_NAME and i not in unknown_p and cls_evaluable:
                self.classes[name]['tp' if i in typed and typed[i] in typed_ids else 'fp']+=1
            if target:
                truth=target.get('visible_class')
                if truth is not None:
                    self.confusion[truth][name]+=1
                if truth is not None and truth!=p.get('category'):
                    self._error(frame,p,target,'classification')
                elif truth is not None:
                    self._sample(frame,p,target,'correct')
                if target.get('modal') and p.get('mask'):
                    self._mask('entity',p,target)
            else:
                rank=sorted(((iou(p['box'],xyxy(r['visible_box'])),j) for j,r in enumerate(gt)),reverse=True)
                closest,j=rank[0] if rank else (0,None)
                if any(iou(p['box'],xyxy(r['visible_box']))>=.5 for r in fragments) and closest<.5:
                    self._error(frame,p,None,'death_fragment')
                elif closest>=.5:
                    self._error(frame,p,gt[j],'duplicate')
                elif closest>=.1:
                    self._error(frame,p,gt[j],'localization')
                else:
                    self._error(frame,p,None,'background')
            unassigned=[r for j,r in enumerate(gt) if j not in matched_truth and
                        intersection_fraction(p['box'],xyxy(r['visible_box']))>=.65]
            if target and unassigned:
                counts['merge_candidates']+=1
                self._sample(frame,p,unassigned[0],'possible_merge')
            if p.get('merged_candidates'):
                counts['provenance_merges']+=1
                distinct=set()
                for _,box in p['merged_candidates']:
                    rank=sorted(((iou(box,xyxy(r['visible_box'])),j) for j,r in enumerate(gt)),reverse=True)
                    if rank and rank[0][0]>=.5 and (len(rank)==1 or rank[0][0]-rank[1][0]>=.1):
                        distinct.add(rank[0][1])
                if len(distinct)>1:
                    self._error(frame,p,gt[min(distinct)],'entity_merge')
        for j,r in enumerate(gt):
            label=r.get('visible_class')
            if label in CLASSES_BY_NAME and j not in typed_ids:
                self.classes[label]['fn']+=1
            if j not in matched_truth:
                self._error(frame,None,r,'miss')
                if label:
                    self.confusion[label]['miss']+=1
            detected=j in matched_truth
            if r.get('modal'):
                counts['mask_entity_support']+=1
            if detected:
                p=selected[matched_truth[j]]
                if r.get('row') is not None and p.get('lane') is not None:
                    counts['route_paired']+=1
                    counts['route_correct']+=p['lane']==r['row']+1
                if r.get('anchor') is not None and p.get('anchor') is not None:
                    counts['anchor_paired']+=1
                    self.mask_sum['anchor_error']+=float(np.linalg.norm(np.subtract(r['anchor'],p['anchor'])))
            counts['route_truth']+=r.get('row') is not None
            counts['anchor_truth']+=r.get('anchor') is not None
            for slice_name in strata(frame,r,len(gt)):
                self.slices[slice_name].update(support=1,localized=int(detected),known=int(label is not None),typed=int(j in typed_ids))
        if frame.get('lane_annotations',True) and all(r.get('row') is not None for r in gt):
            counts['route_frames']+=1
            per_truth=Counter(r['row']+1 for r in gt)
            per_pred=Counter(p.get('lane') for p in selected)
            priority_truth=Counter(r['row']+1 for r in gt if r.get('visible_class') in PRIORITY)
            priority_pred=Counter(p.get('lane') for p in selected if p.get('category') in PRIORITY)
            for lane in range(1,7):
                self.route_sum[lane]+=abs(per_truth[lane]-per_pred[lane])
                self.priority_route_sum[lane]+=abs(priority_truth[lane]-priority_pred[lane])
            counts['predictions_without_lane']+=per_pred[None]
        if self.with_parts:
            self._parts(frame,parts,associated)
        if frame.get('tracking_available'):
            self._tracking(frame,selected)
        return dict(localization=[[selected[i]['id'],gt[j]['id']] for i,j in matches.items()],
                    typed=[[selected[i]['id'],gt[j]['id']] for i,j in typed.items() if j in typed_ids])

    def _parts(self,frame,predictions,associated):
        truth=[dict(r,id=r.get('part_id',i),visible_class=r['category']) for i,r in enumerate(frame.get('parts',[])) if r['visible_box']]
        selected=[p for p in predictions if p['score']>=self.score]
        if self.part_ap:
            self.part_ap.add(predictions,truth)
        matches=matching(selected,truth,typed=True)
        self.counts['parent_truth']+=sum(r.get('parent') is not None for r in truth)
        self.counts['mask_part_support']+=sum(bool(r.get('modal')) for r in truth)
        missed=set(range(len(truth)))-set(matches.values())
        for i,r in enumerate(truth):
            self.parts[r['category']]['fn' if i in missed else 'tp']+=1
        for i,p in enumerate(selected):
            if i not in matches:
                self.parts[p['category']]['fp']+=1
                continue
            r=truth[matches[i]]
            if r.get('parent') is not None:
                self.counts['parent_paired']+=1
                self.counts['parent_correct']+=associated.get(p.get('parent'))==r['parent']
            if p.get('mask') and r.get('modal'):
                self._mask('part',p,r)

    def _mask(self,kind,p,r):
        self.counts[f'mask_{kind}_paired']+=1
        self.mask_sum[kind]+=float(mask.iou([p['mask']],[r['modal']],[0])[0,0])

    def _tracking(self,frame,selected):
        scene=frame['scene_id']
        stamp=frame['pts_us']
        linked=dict(frame.get('track_matches',[]))
        for row in frame['entities']:
            identity=(scene,row['id'])
            prior=self.track_memory.setdefault(identity,{})
            if not row.get('alive',True):
                if prior.get('track') is not None and not prior.get('dead'):
                    self.counts['death_events_evaluable']+=1
                    self.counts['death_recognized']+=prior['track'] in frame.get('dead_track_ids',[])
                    prior['dead']=True
                if prior.get('track') is not None and row['visible_box']:
                    self.counts['dead_visible_track_frames']+=1
                    self.counts['false_alive_track_frames']+=any(p.get('track_id')==prior['track'] and
                        iou(p['box'],xyxy(row['visible_box']))>=.5 for p in selected)
                continue
            if not row['visible_box']:
                if prior.get('track') is not None:
                    prior.setdefault('hidden_since',stamp)
                continue
            track=linked.get(row['id'])
            if 'hidden_since' in prior:
                seconds=(stamp-prior.pop('hidden_since'))/1e6
                band='le2' if seconds<=2 else '2to5' if seconds<=5 else 'gt5'
                self.recovery[band].update(support=1,recovered=int(track is not None and track==prior.get('track')),
                                           reacquired=int(track is not None))
            if track is not None:
                prior['track']=track

    def _sample(self,frame,p,r,name):
        if len(self.samples[name])<8:
            self.samples[name].append(example(frame,p,r,name))

    def _error(self,frame,p,r,name):
        self.errors[name]+=1
        self._sample(frame,p,r,name)

    def report(self):
        c=self.counts
        classifier={k:prf(**{x:self.classes[k][x] for x in ('tp','fp','fn')}) for k in CLASSES_BY_NAME}
        parts={k:prf(**{x:self.parts[k][x] for x in ('tp','fp','fn')}) for k in PARTS} if self.with_parts else None
        mask_report={kind:dict(iou=rate(self.mask_sum[kind],c[f'mask_{kind}_paired']),
            coverage=rate(c[f'mask_{kind}_paired'],c[f'mask_{kind}_support']),
            paired=c[f'mask_{kind}_paired'],support=c[f'mask_{kind}_support']) for kind in ('entity','part')}
        return dict(localization=prf(c['tp'],c['fp'],c['fn']),
            classification=prf(*(sum(r[k] for r in classifier.values()) for k in ('tp','fp','fn'))),
            classes=classifier,parts=parts,ap=self.ap.report() if self.ap else None,
            part_ap=self.part_ap.report() if self.part_ap else None,counts=dict(c),confusion=self.confusion,
            masks=mask_report,slices={k:dict(**r,loc_recall=rate(r['localized'],r['support']),
                typed_recall=rate(r['typed'],r['known'])) for k,r in self.slices.items()},errors=dict(self.errors),
            parent=dict(correct=c['parent_correct'],matched=c['parent_paired'],support=c['parent_truth'],
                accuracy=rate(c['parent_correct'],c['parent_paired']),end_to_end_recall=rate(c['parent_correct'],c['parent_truth'])),
            route=dict(frames=c['route_frames'],accuracy=rate(c['route_correct'],c['route_paired']),
                correct=c['route_correct'],paired=c['route_paired'],support=c['route_truth'],
                mae={k:rate(self.route_sum[k],c['route_frames']) for k in range(1,7)},
                priority_mae={k:rate(self.priority_route_sum[k],c['route_frames']) for k in range(1,7)}),
            anchor=dict(mae_px=rate(self.mask_sum['anchor_error'],c['anchor_paired']),paired=c['anchor_paired'],support=c['anchor_truth']),
            runtime=dict(seconds=self.runtime_seconds,frames=self.runtime_count,
                         fps=rate(self.runtime_count,self.runtime_seconds),peak_rss_bytes=self.peak_rss or None),
            recovery={k:dict(**r,rate=rate(r['recovered'],r['support'])) for k,r in self.recovery.items()},
            death=dict(fragment_false_positives=self.errors['death_fragment'],fragment_support=c['fragments'],
                       false_alive_track_frames=c['false_alive_track_frames'],track_frame_support=c['dead_visible_track_frames'],
                       explicit_death_accuracy=None,observed_death_transitions=c['death_events_evaluable']),
            unsupported={'plant_fusion':'requires independent paired human plant truth',
                         'explicit_death_prediction':'detectors do not emit an explicit death decision',
                         'unattributed_merges':'only explicit cross-tile candidate ancestry can prove a merge'},examples=self.samples)


def intersection_fraction(box,truth):
    a,b,c,d=truth
    overlap=max(0,min(box[2],c)-max(box[0],a))*max(0,min(box[3],d)-max(box[1],b))
    return rate(overlap,(c-a)*(d-b)) or 0


def strata(frame,row,density):
    _,_,w,h=row['visible_box']
    area=w*h
    yield 'size:'+('le16' if area<=256 else '16to32' if area<=1024 else '32to64' if area<=4096 else 'gt64')
    yield 'density:'+('dense' if density>=8 else 'normal')
    visible=row.get('visibility')
    yield 'visibility:'+('unknown' if visible is None else 'severe' if visible<.25 else 'partial' if visible<.8 else 'clear')
    yield 'effect:'+(frame.get('effect') or 'none_or_unknown')
    yield 'compression:'+(frame.get('compression') or 'unknown')


def replay(path,score=None):
    with gzip.open(Path(path),'rt',encoding='utf8') as stream:
        header=json.loads(next(stream))
        if header.get('schema')!='pvz-part-frame-evidence-1':
            raise ValueError('Unknown persisted detector evidence')
        result=ScoreBook(header['operating_score'] if score is None else score,header['parts'])
        mot=TrackingMetrics()
        last=None
        tracking_frames=0
        for line in stream:
            row=json.loads(line)
            frame=row['truth']
            result.add(frame,row['predictions'],row['parts'])
            if frame.get('tracking_available') or header.get('sequences') and header.get('no_tracking'):
                if frame['scene_id']!=last:
                    mot.close_scene()
                    last=frame['scene_id']
                truth=[r for r in frame['entities'] if r['visible_box'] and r.get('alive',True)]
                predictions=[p for p in row['predictions'] if p.get('track_id') is not None] if frame.get('tracking_available') else [p for p in row['predictions'] if p['score']>=result.score]
                scores=np.asarray([[iou(xyxy(a['visible_box']),p['box']) for p in predictions] for a in truth],dtype=float)
                ids=[p['track_id'] for p in predictions] if frame.get('tracking_available') else [(tracking_frames,p['id']) for p in predictions]
                mot.add([r['id'] for r in truth],ids,scores.reshape(len(truth),len(predictions)))
                tracking_frames+=1
    return dict(metrics=result.report(),tracking=mot.report() if tracking_frames else None,
                score=result.score,evidence_sha256=digest(path))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--score',type=float)
    p.add_argument('--diagnostic',action='store_true')
    a=p.parse_args()
    if a.score is not None and (not a.diagnostic or not 0<=a.score<=1):
        p.error('Changing the operating score is for diagnostic analysis only')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(a.output,replay(a.evidence,a.score))


if __name__=='__main__':
    main()
