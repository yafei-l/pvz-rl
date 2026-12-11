"""Seeded sequence-consistent perturbation and optical exclusion."""
from copy import deepcopy
import random

import cv2
import numpy as np
from pycocotools import mask

from .optical import ground_region
from ..tools.v17_1_capture import encode


class SequenceDegradation:
    def __init__(self, seed, *, force_overlay=False, clean_probability=.30):
        rng = random.Random(seed)
        retained = rng.random()<clean_probability and not force_overlay
        self.scale = 1. if retained else rng.uniform(.60,1.)
        self.quality = 100 if retained else rng.randint(35,95)
        self.blur = 0. if retained else rng.uniform(.2,1.1)
        self.brightness = 1. if retained else rng.uniform(.85,1.15)
        self.contrast = 1. if retained else rng.uniform(.85,1.15)
        self.every = 0 if retained else rng.choice((0,0,7,11))
        self.drop_phase = rng.randrange(self.every) if self.every else -1
        self.overlay = []
        if force_overlay or (not retained and rng.random()<.24):
            top = rng.choice((45,62,353,466))
            self.overlay.append((8,top,792,top+32,"PVZ review"))
        if force_overlay or (not retained and rng.random()<.15):
            x,y = rng.randrange(60,620),rng.randrange(75,465)
            self.overlay.append((x,y,x+120,y+75,""))

    def render(self, pixels):
        image = pixels.copy()
        if self.quality < 100:
            target = (round(800*self.scale),round(600*self.scale))
            image = cv2.resize(image,target,interpolation=cv2.INTER_AREA)
            value = ((image.astype(np.float32)-127.5)*self.contrast+127.5)*self.brightness
            image = np.uint8(np.clip(value,0,255))
            image = cv2.GaussianBlur(image,(3,3),self.blur)
            success, binary = cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,self.quality])
            if not success:
                raise RuntimeError("Sequence JPEG encoder failed")
            image = cv2.resize(cv2.imdecode(binary,cv2.IMREAD_COLOR),(800,600),interpolation=cv2.INTER_LINEAR)
        exclusion = np.zeros((600,800),dtype=bool)
        for l,t,r,b,text in self.overlay:
            image[t:b,l:r] = (24,24,24)
            if text:
                cv2.putText(image,text,(l+12,b-8),cv2.FONT_HERSHEY_SIMPLEX,.7,(253,253,253),2)
            exclusion[t:b,l:r] = True
        return image,exclusion

    def stream(self, frames):
        for index,(reference,pixels) in enumerate(frames):
            if self.every and index%self.every==self.drop_phase:
                continue
            yield reference,self.render(pixels)[0]


def coverage(excluded, box):
    if not box:
        return 0.
    l,t,r,b = map(int,box)
    region = excluded[max(0,t):min(600,b),max(0,l):min(800,r)]
    return float(region.mean()) if region.size else 0.


def optical_exclusion(optical, excluded):
    """Review targets under the added opaque region. Keep raw source truth separate."""
    result = deepcopy(optical)
    for row in result.get("zombies",{}).get("entities",()):
        if not row.get("modal"):
            continue
        modal = mask.decode(row["modal"]).astype(bool)
        contributed = np.count_nonzero(modal & excluded)
        if not contributed:
            continue
        modal &= ~excluded
        retained = int(modal.sum())
        row["modal"] = encode(modal)
        row["visible_pixels"] = retained
        row["visible_box"] = list(cv2.boundingRect(modal.astype(np.uint8))) if retained else None
        row["visibility"] = retained/max(1,row["full_pixels"])
        # Occluding any substantial part of the visible identity masks class supervision.
        if contributed >= max(1,.10*(retained+contributed)):
            row["visible_class"] = None
    for cell in result.get("cells",()):
        for layer in ("subject","base","protection","ladder"):
            evidence = cell.get("render_contributions",{}).get(layer,{})
            if evidence.get("visible_support"):
                l,t,r,b = evidence["box"]
                support = mask.decode(evidence["visible_support"]).astype(bool)
                cover = float(excluded[t:b,l:r][support].mean())
            else:
                cover = coverage(excluded,evidence.get("box") or ground_region(cell["row"],cell["col"],layer))
            if cover > .15:
                for field in {
                    "subject":("subject","sleep","potato","cob","special","cob_side","cob_entity_id"),
                    "base":("base",),"protection":("protection",),"ladder":("ladder",),
                }[layer]:
                    cell[field] = None
                cell["readable_"+layer] = False if cover>=.90 else None
                if "observation" in cell:
                    cell["observation"][layer] = "obscured" if cover>=.90 else "uncertain_coverage"
    for digit in result.get("digits",()):
        cover = coverage(excluded,digit["box"])
        if cover > .02:
            digit.update(text=None,value=None,readable=False if cover>=.80 else None)
            digit.pop("render_text",None)
    for card in result.get("cards",()):
        cover = coverage(excluded,card["box"])
        if cover > .15:
            card.update(identity=None,ready=None,progress=None,selected=None,readable=False if cover>=.85 else None)
    evidence = result.get("evidence",{})
    for obj in evidence.get("objects",()):
        cover = coverage(excluded,obj["box"])
        if cover > 0:
            obj["visible"] = False if cover>=.95 else None
            if obj["kind"] in evidence.get("verified_classes",()):
                evidence["verified_classes"].remove(obj["kind"])
    return result
