"""Formal ACT recipes composed from the accepted native interaction requests."""
from dataclasses import replace
import random

from .interactions import Request


def plant(seed,cell):
    return Request(0,"plant",seed=seed,cell=cell)


def shovel(cell,outcome="success"):
    return Request(0,"shovel",cell=cell,outcome=outcome)


def cannon(row):
    return Request(0,"cob",cell=(row,0),aim=(594,125+85*row))


def recipe(name,count,variant):
    row=(0,1,4,5)[variant%4]
    cell=(row,4)
    ground=plant(1,(row,3))
    repairing=(shovel(cell),plant(8,cell),plant(30,cell))
    water=(plant(16,(2,5)),plant(1,(2,5)),plant(30,(2,5)))
    barrage=tuple(cannon(r) for r in (1,4,0,5,2,3))
    sun=Request(0,"sun")
    coffee=plant(35,(4,6))
    single={
        "plant":(ground,plant(30,cell),plant(48,(row,3)),plant(16,(2,5)),coffee,plant(44,(5,6))),
        "shovel":(shovel(cell),shovel((3,4))),
        "fire_cob":tuple(cannon(r) for r in (0,1,4,5)),
        "collect_sun":(sun,),
        "cancel":(replace(ground,outcome="cancelled",key=True),
                   replace(shovel(cell),outcome="cancelled",key=True),
                   replace(cannon(1),outcome="cancelled",key=True)),
        "failed":(replace(plant(1,(2,6)),outcome="rejected"),shovel((row,8),"rejected")),
    }
    if name in single:
        choices=single[name]
        return (choices[variant%len(choices)],)
    if name=="zero":
        return ()
    if name=="water":
        return water[:count]
    if name=="repair":
        return repairing[:count]
    if name=="economy":
        return (sun,ground,plant(30,(row,3)))[:count]
    if name=="ice":
        return (coffee,*barrage[:count-1])
    if name=="emergency":
        return (plant(2,(0,5)),*barrage[:count-1])
    if name!="barrage":
        raise ValueError(f"Unknown ACT recipe {name}")
    return barrage[:count]


def requests(job):
    spec=job["interaction_v176"]
    sequence=recipe(spec["recipe"],spec["actions"],spec["variant"])
    rng=random.Random(job["seed"])
    if len(sequence)!=len(spec["speeds"]):
        raise ValueError("ACT recipe differs from frozen speed plan")
    count=len(sequence)
    if count==0:
        return []
    if count==1:
        starts=[rng.randrange(7,134)]
    elif count<=3:
        spacing=rng.randrange(25,43)
        start=rng.randrange(8,143-(count-1)*spacing)
        starts=[start+i*spacing+rng.randrange(0,4) for i in range(count)]
    else:
        start=rng.randrange(8,14)
        starts=[start+21*i+rng.randrange(0,3) for i in range(count)]
    output=[]
    for request,frame,speed in zip(sequence,starts,spec["speeds"],strict=True):
        aim=request.aim
        if aim:
            aim=(aim[0]+rng.randrange(-45,80),aim[1]+rng.randrange(-15,16))
        output.append(replace(request,frame=frame,speed=speed or "regular",aim=aim))
    return output


def setup(c,job,rng):
    spec=job["interaction_v176"]
    sequence=requests(job)
    stage=spec["stage"]
    row=(0,1,4,5)[spec["variant"]%4]
    cannon_rows={q.cell[0] for q in sequence if q.method=="cob"}
    plants=[(1,5,2 if 5 in cannon_rows else 1,0),(1,0,2,0)]
    if stage!="opening" or any(q.cell==(row,4) for q in sequence):
        plants.append((3,row,4,0))
    if stage!="opening" or any(q.cell==(3,4) for q in sequence):
        plants.extend(((16,3,4,0),(1,3,4,0),(30,3,4,0)))
    if any(q.seed==35 for q in sequence):
        plants.append((14 if spec["recipe"]=="ice" else 10,4,6,0))
        if job["id"]=="v176-r2-18700686":
            # The original seed's first walker reaches the mushroom before recording.
            plants.append((23,4,7,0))
    if any(q.seed==44 for q in sequence):
        plants.append((39,5,6,0))
    if stage in ("mature","maintenance","pressure"):
        plants += [(1,1,2,0),(1,4,2,0),(23,0,6,0),(39,1,6,0)]
    for r in sorted(cannon_rows):
        if r in (2,3):
            plants.extend(((16,r,0,0),(16,r,1,0)))
        plants.extend(((34,r,0,0),(34,r,1,0),(47,r,0,0)))
    bank=(225+25*(spec["variant"]%8)) if stage=="opening" else 2500+100*(spec["variant"]%8)
    c.preset(bank,plants)
    prep=(1800 if stage=="opening" else 3860)+rng.randrange(130)
    c.env.advance(prep)
    if stage in ("formation","mature","maintenance","pressure"):
        c.spawn("duck_cone",3,685+rng.randrange(45))
        c.spawn("bucket",5,648+rng.randrange(56))
    if stage in ("maintenance","pressure") and row!=5:
        c.spawn("ladder",row,666+rng.randrange(50))
    if stage=="pressure":
        for kind,lane in (("jack",1),("football",0),("screen",4),("duck_bucket",2)):
            c.spawn(kind,lane,682+rng.randrange(42))
    if not sequence:
        if stage=="opening":
            c.spawn("normal",0,650)
        if spec["variant"]%4==0 and stage!="opening":
            c.spawn("bungee",1,640)
        c.env.advance(170)
        prep+=170
    c.closeout_confusers=True
    return prep
