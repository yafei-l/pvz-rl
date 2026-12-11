"""Audit actual V17.4 target encoders across physically disjoint V17.5 datasets."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import math
from pathlib import Path
from time import perf_counter

import torch

from .cache import load_cache, validate_complete
from .audit_receipts import Progress, file_stamp, integrity, key as cache_key
from ..sources import atomic_json, digest, read_json
from ..zombies.part_data import Transform, entity_targets, read_labels
from ..zombies.registry import CLASSES
from ..v174.audit import cell_stacks, event_counts, mask_counts, requirements
from ..v174.data import NATIVE_SUPERVISION_VERSION, action_targets, card_targets, digit_label, evidence_targets, plant_targets, visual_zombies
from ..v174.models import E_CLASSES, MODELS, Z_NAMES, Z_SIZE

CONFIG = Path("configs/v17.5/coverage.json")
SPLIT = ("train","validation","test")
OLD_AUDIT = Path("results/v17.3/dev-173003/historical-train.json")
VISUAL = tuple(name for name in MODELS if name != "ACT")


def count_z(row, key, counts, scenes, instances):
    entities = row["optical"]["zombies"]
    transform = Transform((0,0,800,600),Z_SIZE[key])
    if "valid" in entities or entities.get("layout") == "optical_boxes":
        target = visual_zombies(row,transform)["entity"]
        categories = target["category"].tolist()
        computed = {actor["id"]:categories[idx] for idx,(actor,*_) in enumerate(entity_targets(entities,transform))}
        for field in ("amodal","anchor","lane","visibility","observable"):
            counts[f"{key}:{field}"] += int(target[field].isfinite().all(-1).sum())
        counts[f"{key}:mask"] += len(target["mask"])
    else:
        computed = {}
        for actor,_,visibility,_,category in entity_targets(entities,transform):
            computed[actor["id"]] = category
            for field in ("observable","mask"):
                counts[f"{key}:{field}"] += 1
            x,y,w,h = actor["amodal_box"]
            amodal = (*transform.point((x,y)),*transform.point((x+w,y+h)))
            counts[f"{key}:amodal"] += int(all(map(math.isfinite,amodal)))
            counts[f"{key}:lane"] += int(math.isfinite(actor["row"]))
            counts[f"{key}:anchor"] += int(all(map(math.isfinite,transform.point(actor["anchor"]))))
            counts[f"{key}:visibility"] += int(math.isfinite(visibility))
    for actor in entities["entities"]:
        present = actor["id"] in computed
        clazz = computed.get(actor["id"],-1)
        true_slug = actor["native_slug"]
        for tag in ("all",*set(actor["state_tags"])-{"all"}):
            mark = f"{key}:state:{true_slug}:{tag}"
            counts[mark+":raw"] += 1
            scene = row.get("parent_scene_id",row["scene_id"])
            instances[mark].add((scene,actor["id"]))
            if present:
                counts[mark+":loc"] += 1
                counts[mark+":unknown"] += int(clazz<0)
                if clazz>=0 and CLASSES[clazz].slug==true_slug:
                    counts[mark+":class"] += 1
                    scenes[mark].add(scene)
        if present:
            counts[f"{key}:loc"] += 1
            if clazz>=0:
                counts[f"{key}:class:{CLASSES[clazz].slug}"] += 1
                counts[f"{key}:category"] += 1


def support_shard(path, manifest, rows, counts, scenes, instances, selection=None):
    published = manifest["plan"]
    counts["frames"] += len(rows)
    counts["scenes"] += 1
    counts[f'{published["role"]}:frames'] += len(rows)
    counts[f'{published["role"]}:scenes'] += 1
    counts["capture_ms"] += int(manifest["seconds"]*1000)
    counts["bytes"] += sum((path/f).stat().st_size for f in manifest["files"])
    if published["role"]=="act":
        return rows
    if published["role"]=="static":
        counts["static"]+=len(rows)
        counts["static:"+published["group"]]+=len(rows)
    for row in rows:
        optical = row["optical"]
        key=f'{path.name}/{row["frame_id"]}'
        for z in Z_NAMES:
            if "zombies" in optical:
                count_z(row,z,counts,scenes,instances)
        if "cells" in optical:
            cells = optical["cells"]
            if selection is not None and "P" in selection:
                chosen=set(selection["P"].get(key,()))
                cells=[cell for cell in cells if (cell["row"]-1)*9+cell["col"]-1 in chosen]
            target = plant_targets(cells)
            mask_counts(counts,"P",target)
            cell_stacks(cells,target,counts)
            for cell in cells:
                i = (cell["row"]-1)*9+cell["col"]-1
                if all(target[layer][1][i] for layer in ("subject","base","protection","ladder")):
                    continue
                subject, protection = cell.get("subject"),cell.get("protection")
                valid_core = target["subject"][1][i] and target["protection"][1][i]
                known_hidden_base = (cell.get("readable_base") is False and
                                     "base" in cell.get("render_contributions", {}))
                if valid_core and known_hidden_base:
                    counts["plant_stack:lily_subject_pumpkin"] += int(
                        protection==30 and subject not in (-1,None))
                    counts["plant_stack:layer_shoveled"] += int(
                        "layer_shoveled" in cell.get("transition_tags", ()) and subject==-1)

            counts["P:valid_grid_forwards"] += int(any(target[key][1].any() for key in target))
        digits=optical.get("digits",())
        if selection is not None and "H-Digit" in selection:
            digits=[digits[i] for i in selection["H-Digit"].get(key,())]
        for digit in digits:
            target = digit_label(digit)
            mask_counts(counts,"H-Digit",target)
            if target["text_valid"]:
                counts["digits"] += 1
                counts["digits:"+digit["kind"]] += 1
                counts["digits:clear"] += int(digit.get("compression",0)==0)
                counts.update("digits:char:"+d for d in digit["text"])
                counts.update("digits:repeat:"+a+b for a,b in zip(digit["text"],digit["text"][1:]) if a==b)
            counts["digits:unreadable"] += int(digit.get("readable") is False)
        for card in optical.get("cards",()):
            target = card_targets(card)
            mask_counts(counts,"H-Card",target)
            if target["identity"][1]:
                counts[f'H-Card:identity:{int(target["identity"][0])}'] += 1
        if "evidence" not in optical:
            continue
        truth = evidence_targets(optical["evidence"])
        mask_counts(counts,"E",truth)
        counts["E:collisions"] += int(truth["collisions"])
        for i, name in enumerate(E_CLASSES):
            if truth["presence"][1][i]:
                counts[f"E:{name}:presence:{int(truth['presence'][0][i])}"] += 1
            n = int(truth["offset"][1][i].sum())
            counts[f"E:{name}:offset"] += n
            counts[f"E:{name}:heatmap"] += int(truth["heatmap"][1][i].sum())
            if n:
                scenes[f"E:{name}"].add(row.get("parent_scene_id",row["scene_id"]))
            if name=="cob_projectile" and n>1:
                counts["E:multi_projectiles"]+=1
    return rows


def snapshot(args):
    all_shards = {}
    for root in args.data:
        for path in sorted(root.glob("*/*/*/manifest.json")):
            name = path.parent.name
            if ".pending" in name:
                continue
            if name in all_shards and not args.prefer_last:
                raise ValueError(f"Duplicate published shard: {name}")
            all_shards[name] = path
    scoped, seeds, listed_series = [],{},{}
    duplicate_series = set()
    for name,path in sorted(all_shards.items()):
        stamp = file_stamp(path)
        manifest = read_json(path)
        job = manifest["plan"]
        role = "act" if job["role"] == "act" else "visual"
        partition = (role,job["split"])
        if (job["id"] != name or job["split"] not in SPLIT
                or partition != (path.parent.parent.parent.name,path.parent.parent.name)):
            raise ValueError(f"Shard is in the wrong partition: {path}")
        previous = seeds.setdefault(job["seed"],partition)
        if previous != partition:
            raise ValueError(f"Seed overlap across partitions: {job['seed']}")
        series = manifest.get("series_hashes",{}).get("rgb_sha256")
        if series:
            previous = listed_series.setdefault(series,partition)
            if previous != partition:
                duplicate_series.add(series)
        if args.scope in ("all",role):
            if file_stamp(path) != stamp:
                raise ValueError(f"Manifest changed during snapshot: {path}")
            scoped.append((path,manifest,stamp))
    if not scoped:
        raise ValueError(f"No published {args.scope} shards")
    return scoped, sorted(duplicate_series),len(all_shards)


def tally(args):
    start=perf_counter()
    config=read_json(CONFIG)
    original=read_json(Path(config["base"]))
    counts = defaultdict(Counter)
    scenes = defaultdict(lambda:defaultdict(set))
    instances = defaultdict(lambda:defaultdict(set))
    sources, fingerprints, rendered = {},defaultdict(lambda:defaultdict(list)),{}
    raw_shards = {}
    index=read_json(args.view_index) if args.view_index else None
    shard_views = {}
    if index:
        for split,views in index["views"].items():
            for model,table in views.items():
                for frame,entries in table.items():
                    shard = frame.split("/",1)[0]
                    shard_views.setdefault((split,shard),{}).setdefault(model,{})[frame] = entries
    source_hashes=defaultdict(dict)
    selected,duplicate_series,metadata_shards = snapshot(args)
    progress = Progress(f"{args.scope}:{'verify' if args.verify else 'coverage'}",len(selected),
                        sum(m["frames"] for _,m,_ in selected),args.progress)
    progress.anomalies = len(duplicate_series)
    progress.report("开始",force=True)
    cache_dir = args.cache_dir
    if cache_dir:
        (cache_dir/"integrity").mkdir(parents=True,exist_ok=True)
        (cache_dir/"statistics").mkdir(exist_ok=True)
    stat_rule = {name:digest(Path("video_data")/name) for name in
                 ("v175/audit.py","v174/data.py","v174/audit.py","zombies/part_data.py","zombies/registry.py",
                  "v174/models.py","v174/timeline.py")}
    duplicates=set()
    reviewed = {'visual':True, 'act':True}
    frozen = None
    uncached_act = Counter()
    for manifest_path,manifest,manifest_stamp in selected:
        path=manifest_path.parent
        job=manifest["plan"]
        progress.report(job["id"],force=progress.done==0)
        if job["id"] in sources:
            raise ValueError(f"Duplicate source {job['id']}")
        sources[job["id"]]=str(path)
        split=job["split"]
        partition=(path.parent.parent.name,split)
        expected = "act" if job["role"] == "act" else "visual"
        if partition != (expected, path.parent.name):
            raise ValueError(f"Shard is in the wrong partition: {path}")
        reviewed[expected] &= (manifest["label_status"] == "reviewed"
                               and manifest.get("supervision_version") == NATIVE_SUPERVISION_VERSION)
        is_visual = expected == "visual"
        if is_visual:
            source_hashes[split][path.name]=manifest["labels_sha256"]
        loaded = None
        def rows():
            nonlocal loaded
            if loaded is None:
                declared = manifest["labels_file"]
                if declared not in ("labels.jsonl","labels.jsonl.gz") or (declared.endswith(".gz") and (path/"labels.jsonl").exists()):
                    raise ValueError(f"Ambiguous label file: {path}")
                label_path = path/declared
                stamp = file_stamp(label_path)
                if digest(label_path) != manifest["labels_sha256"]:
                    raise ValueError(f"Label hash mismatch: {path}")
                loaded = read_labels(path)
                if (file_stamp(label_path) != stamp or len(loaded) != manifest["frames"]
                        or any(row["source_id"] != job["id"] or row["split"] != split for row in loaded)):
                    raise ValueError(f"Invalid source rows: {path}")
            return loaded

        receipt = cache_dir/"integrity"/(cache_key(str(path.resolve()))+".json") if cache_dir else None
        try:
            if args.verify:
                reused = integrity(path,manifest,rows,receipt)
                progress.reused += int(reused)
                progress.checked += int(not reused)
            selection = None
            if is_visual and index:
                selection = {model:shard_views.get((split,job["id"]),{}).get(model,{})
                             for model in index["views"].get(split,{})}
            statistic = None
            if is_visual and cache_dir:
                signature = cache_key([stat_rule,job,manifest["files"],manifest["seconds"],
                                        file_stamp(path/manifest["labels_file"]),selection])
                statistic = cache_dir/"statistics"/(signature+".json")
            if statistic and statistic.is_file():
                entry = read_json(statistic)
            else:
                local_counts,local_scenes,local_instances = Counter(),defaultdict(set),defaultdict(set)
                support_shard(path,manifest,rows(),local_counts,local_scenes,local_instances,selection)
                entry = dict(counts=local_counts,scenes={k:sorted(v) for k,v in local_scenes.items()},
                             instances={k:sorted(v) for k,v in local_instances.items()},
                             rgb=[row["rgb_sha256"] for row in rows()])
                if statistic:
                    atomic_json(statistic,entry)
            counts[split].update(entry["counts"])
            for name,values in entry["scenes"].items():
                scenes[split][name].update(values)
            for name,values in entry["instances"].items():
                instances[split][name].update(map(tuple,values))
            for rgb in entry["rgb"]:
                parent = rendered.setdefault(rgb,partition)
                if parent!=partition:
                    duplicates.add(rgb)
            if file_stamp(manifest_path) != manifest_stamp:
                raise ValueError(f"Manifest changed during audit: {path}")
        except Exception:
            progress.anomalies += 1
            progress.report(job["id"],force=True)
            raise
        cache_sha=None
        if job["role"]=="act":
            action=read_json(path/"actions.json")
            cached=None
            if args.feature_root:
                cached,cache_sha=load_cache(args.feature_root/split/path.name,path,manifest)
            formal = cached is not None and cached["source"] == "prediction"
            if formal:
                validate_complete(cached, split, rows())
                signature = {key:{k:v for k,v in info.items() if k != "training_scenes"}
                             for key,info in cached["models"].items()}, cached["pipeline"]
                if frozen is not None and signature != frozen:
                    raise ValueError("ACT dataset mixes different frozen pipelines")
                frozen = signature
            else:
                uncached_act[split] += 1
            for window in action["segments"]:
                event_counts(counts[split],window["events"])
                counts[split]["actions:multi_cob_sequences"] += int(window.get("projectile_overlap_verified") is True)
                counts[split]["ACT:unknown_confirmations"]+=len(action["unconfirmed_inputs"])
                target=action_targets(window["events"],window["start_us"],window["grid_positions"],window["exhaustive"])
                mask_counts(counts[split],"ACT",target)
                counts[split]["ACT:collisions"]+=int(target["collisions"])
                for row in window["events"]:
                    counts[split]["action:"+row["actor"]+":"+row["kind"]]+=1
                    if row["actor"]=="player" and not row["evidence_ids"]:
                        counts[split]["ACT:actions_without_sampled_evidence"] += 1
                if cached:
                    if cached["source"]=="prediction":
                        counts[split]["ACT:sequences_with_predictions"] += 1
                    else:
                        counts[split]["ACT:development_cached_sequences"] += 1
        raw_shards[job["id"]]=manifest["series_hashes"]
        fingerprints[partition[0]][split].append(dict(manifest=digest(manifest_path),labels=manifest["labels_sha256"],
                                                       actions=manifest.get("actions_sha256"),
                                                       predictions=cache_sha))
        progress.done += 1
        progress.processed += manifest["frames"]
        progress.anomalies = len(duplicates)+len(duplicate_series)
        progress.report(job["id"])
    for split in counts:
        counts[split].update({f"{key}:sequences":len(values) for key,values in scenes[split].items()})
        counts[split].update({f"{key}:instances":len(values) for key,values in instances[split].items()})
    if index:
        for split in SPLIT:
            if source_hashes[split]!=index["source_hashes"][split]:
                raise ValueError(f"View index does not match selected visual shards: {split}")
            fingerprints["visual"][split].append({"view_index":digest(args.view_index)})
    missing={}
    real_review={split:{} for split in SPLIT}
    models = VISUAL if args.scope=="visual" else ("ACT",) if args.scope=="act" else MODELS
    for model in models:
        missing[model]={}
        for split in SPLIT:
            required=requirements(original,split,model)
            for key in ("real_review_static","real_review_action"):
                if key in required:
                    real_review[split][key] = required.pop(key)
            if model.startswith("Z-") and split=="train":
                for state in config["visually_ambiguous_phases"]:
                    key = f"{model}:state:{state}:class"
                    if key in required:
                        required[f"{model}:state:{state}:loc"] = required.pop(key)
                for old_state, objective in config["phase_equivalents"].items():
                    key = f"{model}:state:{old_state}:loc"
                    if key in required:
                        required[f"{model}:state:{objective}:loc"] = required.pop(key)
                for state in config["nonvisual_phases"]:
                    for kind in ("class","loc"):
                        required.pop(f"{model}:state:{state}:{kind}",None)
            if model=="ACT":
                required["act:scenes"] = original["splits"][split]["sequence"]
            if model=="E":
                e=config["evidence"][split]
                for i,key in enumerate(E_CLASSES):
                    required[f"E:{key}:offset"]=e["location"][i]
                    required[f"E:{key}:presence:0"]=e["negative"]
                    required[f"E:{key}:sequences"]=e["scenes"]
                if split=="train":
                    required["E:multi_projectiles"]=e["multi_projectiles"]
            if model=="H-Card" and split=="train":
                c=config["cards"]
                required.update({f"H-Card:identity:{i}":c["identity_per_class"] for i in range(49)})
                required.update({"H-Card:"+k.replace("_",":"):v for k,v in c.items() if k!="identity_per_class"})
            if model=="H-Digit" and split=="train":
                d=config["digit"]["train"]
                required.update({f"digits:{k}":d[k] for k in ("price","sun","unreadable")})
                required["digits:clear"]=int(.30*(d["sun"]+d["price"]))
                # The later allocation includes 9,000 readable-head-only samples.
                required["digits"]=d["sun"]+d["price"]
            if model=="P":
                for layer in ("subject","base","protection","ladder"):
                    required[f"P:readable_{layer}:positive"]=required[f"P:readable_{layer}:negative"]=1
            missing[model][split]={key:dict(valid=counts[split][key],min=minimum)
                                   for key,minimum in required.items() if counts[split][key]<minimum}
    old = read_json(OLD_AUDIT) if OLD_AUDIT.exists() else {}
    zero={}
    history={(r["split"],r["category"],r["state"]):r for r in old.get("group_rows",())}
    for item in old.get("missing",()):
        split,kind,phase = item.split(":",2)
        data=counts["train"]
        zero[item]={metric:data[f"Z-M:state:{kind}:{phase}:{metric}"] for metric in ("raw","loc","class","unknown","sequences")}
        historical=history.get((split,kind,phase))
        zero[item]["legacy_counts"]=historical
        zero[item]["legacy_cause"]=("historical contact/impact annotation is incomplete" if phase in ("near_plant","crush_event")
            else "equipment-absent original class is not always visually identifiable" if phase=="equipment_absent"
            else "raw phase present but historical effective class absent" if historical and historical["counts"].get("raw")
            else "no recorded effective example; prior capture cannot distinguish missing state from missing label")
    cross_partition_ok = not duplicates and not duplicate_series
    raw_ready = ("ACT" in models and args.verify and cross_partition_ok and reviewed["act"] and
                 not any(set(missing["ACT"][s])-{"ACT:sequences_with_predictions"} for s in SPLIT))
    ready = [name for name in models if args.verify and cross_partition_ok
             and reviewed["act" if name=="ACT" else "visual"] and not any(missing[name].values())
             and (name!="ACT" or not uncached_act.total())]
    progress.report("完成",force=True)
    return dict(version=config["version"],scope=args.scope,counts=counts,missing=missing,
                historical_zero_items=zero,shards=sources,series_hashes=raw_shards,data=fingerprints,
                coverage_sha256=digest(CONFIG),dependency_coverage_sha256=digest(Path(config["base"])),
                verify=args.verify,seconds=perf_counter()-start,ready_models=ready,
                reviewed_shards=all(reviewed.values()),reviewed_by_role=reviewed,
                real_video_validation_targets=real_review,act_raw_ready=raw_ready,
                act_sources_without_formal_predictions=dict(uncached_act),
                exact_rgb_cross_partition_duplicates=len(duplicates),
                metadata_shards=metadata_shards,metadata_cross_partition_series_duplicates=len(duplicate_series),
                cross_role_frame_hash_check="complete" if args.scope=="all" else "deferred",
                integrity={"reused":progress.reused,"checked":progress.checked},
                act_raw_uncovered={s:{"required":original["splits"][s]["sequence"],"generated":counts[s]["act:scenes"],
                                      "unknown_confirmations":counts[s]["ACT:unknown_confirmations"],
                                      "quota_gaps":{k:v for k,v in missing["ACT"][s].items() if k!="ACT:sequences_with_predictions"}}
                                   for s in SPLIT} if "ACT" in models else {})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,action="append",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--feature-root",type=Path)
    parser.add_argument("--view-index",type=Path)
    parser.add_argument("--scope",choices=("visual","act","all"),default="all")
    parser.add_argument("--cache-dir",type=Path)
    parser.add_argument("--progress",type=Path)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--prefer-last",action="store_true",help="Select later inputs for repeated source IDs")
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.scope == "act" and args.view_index:
        parser.error("The ACT-only audit does not take a visual view index")
    torch.set_num_threads(1)
    if args.cache_dir:
        from portable.storage import file_lock
        args.cache_dir.mkdir(parents=True,exist_ok=True)
    with file_lock(args.cache_dir/".audit.lock") if args.cache_dir else nullcontext():
        result=tally(args)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(args.output,result)


if __name__=="__main__":
    main()
