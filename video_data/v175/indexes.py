"""Build quota-bounded ROI and P cell indexes without copying RGB."""
import argparse
from collections import defaultdict
from pathlib import Path
import random

from ..sources import atomic_json, read_json
from ..zombies.part_data import read_labels
from .audit_receipts import Progress

SPLITS=("train","validation","test")


def digit_subset(rows, number, rng):
    clear=[row for row in rows if row[2]]
    altered=[row for row in rows if not row[2]]
    rng.shuffle(clear)
    rng.shuffle(altered)
    guaranteed=min(len(clear),(3*number+9)//10)
    selected=clear[:guaranteed]
    rest=clear[guaranteed:]+altered
    rng.shuffle(rest)
    return (selected+rest)[:number]


def recipe(args):
    source_hashes={}
    views={}
    count={}
    rng=random.Random(args.seed)
    shards = {split:[(path,read_json(path)) for path in sorted((args.data/split).glob("*/manifest.json"))
                     if ".pending" not in path.parent.name] for split in SPLITS}
    progress = Progress("visual:index",sum(map(len,shards.values())),
                        sum(m["frames"] for data in shards.values() for _,m in data),getattr(args,"progress",None))
    progress.report("开始",force=True)
    for split in SPLITS:
        cells=defaultdict(list)
        digits=defaultdict(list)
        hashes={}
        for path,manifest in shards[split]:
            hashes[path.parent.name]=manifest["labels_sha256"]
            for row in read_labels(path.parent):
                key=f'{path.parent.name}/{row["frame_id"]}'
                optical=row["optical"]
                for i,digit in enumerate(optical.get("digits",())):
                    label=digit["kind"] if digit.get("text") is not None else "negative" if digit.get("readable") is False else None
                    if label:
                        digits[label].append((key,i,digit.get("compression",0)==0))
                for cell in optical.get("cells",()):
                    subject=cell.get("subject")
                    layer=tuple(cell.get(x) for x in ("subject","base","protection","ladder"))
                    if all(value is None for value in layer) and not any(
                            cell.get(x) is False for x in ("readable_subject","readable_base","readable_protection","readable_ladder")):
                        continue
                    rare=bool(cell.get("transition_tags")) or cell.get("special") is not None or cell.get("ladder") is True or (
                         cell.get("protection") not in (-1,None) and subject not in (-1,None))
                    empty=layer==(-1,-1,-1,False)
                    cell_class="rare" if rare else "empty" if empty else "interesting"
                    cells[cell_class].append((key,(cell["row"]-1)*9+cell["col"]-1))
            progress.done += 1
            progress.processed += manifest["frames"]
            progress.report(path.parent.name)
        source_hashes[split]=hashes
        ordered={}
        if split=="train":
            selection=defaultdict(list)
            for kind,num in (("sun",args.sun),("price",args.price),("negative",args.negative)):
                for key,i,clear in digit_subset(digits[kind],num,rng):
                    selection[key].append(i)
            ordered["H-Digit"]=dict(selection)
            selection=defaultdict(list)
            rng.shuffle(cells["rare"])
            rng.shuffle(cells["interesting"])
            rng.shuffle(cells["empty"])
            purpose=cells["rare"]+cells["interesting"]
            chosen=purpose[:args.cells]
            remaining=args.cells-len(chosen)
            chosen+=cells["empty"][:min(remaining,len(chosen))]
            for key,i in chosen:
                selection[key].append(i)
            ordered["P"]=dict(selection)
        else:
            selection=defaultdict(list)
            pool=digits["sun"]+digits["price"]
            for key,i,clear in digit_subset(pool,args.heldout,rng)+digit_subset(digits["negative"],max(1,args.heldout//10),rng):
                selection[key].append(i)
            ordered["H-Digit"]=dict(selection)
        views[split]=ordered
        count[split]={"digit_candidates":{k:len(v) for k,v in digits.items()},
                      "plant_candidates":{k:len(v) for k,v in cells.items()},
                      "active":{k:sum(map(len,v.values())) for k,v in ordered.items()}}
    progress.report("完成",force=True)
    return dict(seed=args.seed,source_hashes=source_hashes,views=views,counts=count)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--progress",type=Path)
    p.add_argument("--preserve",type=Path,help="Preserve existing views and extend only the training P grid")
    p.add_argument("--restore",type=Path,help="Prior P view whose displaced occupied cells receive priority")
    for key,value in (("sun",36000),("price",15000),("negative",9000),("cells",400000),("heldout",8000),("seed",175001)):
        p.add_argument("--"+key,type=int,default=value)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.preserve:
        from .targeted_views import extend

        result = extend(args.data, args.preserve, args.progress, args.restore)
    else:
        result = recipe(args)
    atomic_json(args.output,result)


if __name__=="__main__":
    main()
