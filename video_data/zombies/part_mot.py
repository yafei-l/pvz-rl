"""TrackEval HOTA equations and global IDF1 for isolated native/video scenes."""
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment


THRESHOLDS = np.arange(5,100,5)/100


class TrackingMetrics:
    def __init__(self):
        self.frames = []
        self.tp = np.zeros(len(THRESHOLDS),dtype=int)
        self.det = np.zeros_like(self.tp,dtype=float)
        self.association = np.zeros_like(self.det)
        self.loc = np.zeros_like(self.det)
        self.matches = 0
        self.counts = Counter()

    def add(self, truth_ids, track_ids, similarities):
        if similarities.shape != (len(truth_ids),len(track_ids)):
            raise ValueError('Tracking matrix and ID dimensions differ')
        if len(set(truth_ids)) != len(truth_ids) or len(set(track_ids)) != len(track_ids):
            raise ValueError('Tracking identities must be unique within a frame')
        self.frames.append((truth_ids,track_ids,similarities))

    def close_scene(self):
        truth = Counter(k for gt,_,_ in self.frames for k in gt)
        predictions = Counter(k for _,pd,_ in self.frames for k in pd)
        gt_index = {k:i for i,k in enumerate(truth)}
        pd_index = {k:i for i,k in enumerate(predictions)}
        gt_count = np.array(list(truth.values()))[:,None]
        pd_count = np.array(list(predictions.values()))[None,:]
        potential = np.zeros((len(truth),len(predictions)),float)
        id_pairs = np.zeros_like(potential,dtype=int)
        data = [(np.array([gt_index[k] for k in gt],int), np.array([pd_index[k] for k in pd],int), sim)
                for gt,pd,sim in self.frames]
        for gt,pd,sim in data:
            g,p = np.ix_(gt,pd)
            norm = sim.sum(0)[None,:]+sim.sum(1)[:,None]-sim
            potential[g,p] += np.divide(sim,norm,out=np.zeros_like(sim),where=norm>0)
            id_pairs[g,p] += sim>=.5
        alignment = potential/np.maximum(gt_count+pd_count-potential,1e-12)
        identity = linear_sum_assignment(id_pairs,maximize=True)
        self.matches += int(id_pairs[identity].sum())
        total_gt,total_pred = sum(truth.values()),sum(predictions.values())
        self.counts.update(gt=total_gt,pred=total_pred,frames=len(data))
        assoc = np.zeros((len(THRESHOLDS),*potential.shape),int)
        for gt,pd,sim in data:
            if not len(gt) or not len(pd):
                continue
            ix,jx = linear_sum_assignment(sim*alignment[np.ix_(gt,pd)],maximize=True)
            for i,alpha in enumerate(THRESHOLDS):
                chosen = sim[ix,jx]>=alpha-1e-12
                assoc[i,gt[ix[chosen]],pd[jx[chosen]]] += 1
                self.loc[i] += float(sim[ix[chosen],jx[chosen]].sum())
        for i, a in enumerate(assoc):
            n = int(a.sum())
            self.tp[i] += n
            self.det[i] += total_gt+total_pred-n
            self.association[i] += float((a*a/np.maximum(gt_count+pd_count-a,1)).sum())
        self.frames.clear()

    def report(self):
        self.close_scene()
        det = self.tp/np.maximum(self.det,1)
        ass = self.association/np.maximum(self.tp,1)
        return dict(hota=float(np.sqrt(det*ass).mean()),det_a=float(det.mean()),ass_a=float(ass.mean()),
                    loc_a=float((self.loc/np.maximum(self.tp,1)).mean()),
                    idf1=2*self.matches/max(1,self.counts['gt']+self.counts['pred']),
                    counts=dict(self.counts),hotas=np.sqrt(det*ass).tolist(),alphas=THRESHOLDS.tolist())
