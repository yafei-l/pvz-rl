"""Persist prediction features independently from native labels."""
import gzip
import tempfile
import json
from pathlib import Path

from ..sources import atomic_json, digest, read_json
from ..v174.data import VERSION, validate_features
from ..v174.timeline import FEATURES, RATES

FREQUENCIES = {group: RATES[group] for group in ('Z','P','H-Digit','H-Card','E')}


def binding(path, manifest):
    return {"labels":manifest["labels_sha256"],"actions":manifest.get("actions_sha256"),
            "series":manifest.get("series_hashes"),"manifest":digest(path/"manifest.json")}


def save_cache(output, source, manifest, models, observations, *, diagnostic, labels=None, pipeline=None):
    output = Path(output)
    identity = binding(source,manifest)
    split = manifest["plan"]["split"]
    payload = dict(version=VERSION,split=split,source="development_prediction" if diagnostic else "prediction",
                   fields=FEATURES,models=models,observations=[{key:value for key,value in row.items() if key!="data"}
                                                              for row in observations])
    validate_features(payload,split,{manifest["plan"]["id"]},development=diagnostic)
    if not diagnostic:
        if not pipeline or labels is None:
            raise ValueError("Formal cache needs the complete source grid and frozen pipeline")
        payload["pipeline"] = pipeline
        validate_complete(payload, split, labels)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix=output.name+".", dir=output.parent) as temporary:
        staging = Path(temporary)/"ready"
        staging.mkdir()
        with gzip.open(staging/"predictions.json.gz","wt",encoding="utf8",compresslevel=5) as stream:
            json.dump(payload,stream,ensure_ascii=False,separators=(",",":"))
        atomic_json(staging/"manifest.json", {"source":identity,"models":models,"diagnostic":diagnostic,
                                              "sha256":digest(staging/"predictions.json.gz"),
                                              "observations":len(observations)})
        staging.rename(output)


def validate_complete(payload, split, labels):
    validate_features(payload, split, {labels[0]["segment_id"], labels[0]["source_id"]})
    if payload.get("pipeline", {}).get("frequencies") != FREQUENCIES:
        raise ValueError("Missing formal multirate pipeline settings")
    first = labels[0]["time_us"]
    expected = set()
    for group, rate in FREQUENCIES.items():
        seen = set()
        for row in labels:
            bucket = (row["time_us"]-first)*rate//1_000_000
            if bucket not in seen:
                expected.add((group,row["segment_id"],row["frame_id"],row["time_us"]))
                seen.add(bucket)
    observed = [(r["group"],r["segment"],r["frame_id"],r["time_us"]) for r in payload["observations"]]
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError("Cache does not cover the complete multirate source grid")


def load_cache(directory, source, manifest):
    if not (directory/"manifest.json").is_file():
        return None,None
    record = read_json(directory/"manifest.json")
    filename = directory/"predictions.json.gz"
    if record["source"]!=binding(source,manifest) or digest(filename)!=record["sha256"]:
        raise ValueError(f"Feature cache no longer matches {source}")
    with gzip.open(filename,"rt",encoding="utf8") as stream:
        payload = json.load(stream)
    if payload["models"]!=record["models"]:
        raise ValueError("Feature cache lineage mismatch")
    return payload,record["sha256"]
