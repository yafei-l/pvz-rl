"""Join bounded clock estimates to the raw PTS timeline and operation records."""
from bisect import bisect_right
from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path

from . import Clock, Window
from .references import PORTABLE, STEAM
from .visual import card_cycles, observed, plant_evidence, scene_evidence
from ..dataset import Dataset, put, writer_lock
from ..schema import CLOCK_FIELDS, field
from ..sources import atomic_json, digest, read_json


@dataclass
class ClockInput:
    source: dict
    frames: list
    evidence: list
    actions: list
    events: list
    profile: str | None
    cursor: dict

    def build(self, manual=None):
        start, end = self.bounds
        return Clock(start, end, [*self.evidence, *(manual or [])], self.profile)

    @property
    def bounds(self):
        stamped = [row for row in self.frames if row["video_time_us"] is not None]
        last = max(stamped, key=lambda row: row["video_time_us"])
        return (min(row["video_time_us"] for row in stamped),
                last["video_time_us"] + max(1, last.get("frame_duration_us") or 1))


def frame_records(dataset):
    return list(dataset.rows("frames"))


def journal(root, identity):
    path = Path(root) / "annotations" / "clock.json"
    if not path.exists():
        return []
    rows = read_json(path)
    if rows["identity"] != identity:
        raise ValueError("Clock annotations do not match this video")
    return rows["evidence"]


def load(root, evidence_path=None, profile=None):
    dataset = Dataset(root)
    cursor = dataset.state
    source = next(dataset.rows("sources"))
    frames = frame_records(dataset)
    if not any(row["video_time_us"] is not None for row in frames):
        raise ValueError("The dataset has no usable media PTS")
    observations = list(dataset.rows("observations", columns=["frame_id", "episode_id", "video_time_us",
                                                              "observation_id", "phase", "flags", "wave"]))
    evidence = scene_evidence(frames, observations, list(dataset.rows("episodes")))
    evidence.extend(journal(root, [source["source_id"], source["sha256"]]))
    supplemental_events = []
    if evidence_path:
        supplied = read_json(evidence_path)
        if supplied.get("source_sha256") != source.get("sha256") or not (
                supplied.get("source_sha256") or supplied.get("source_id") == source["source_id"]):
            raise ValueError("Clock evidence does not match the source")
        evidence.extend(supplied["evidence"])
        supplemental_events = supplied.get("visual_events", [])
        profile = profile or supplied.get("profile")
    if profile not in (None, PORTABLE, STEAM):
        raise ValueError("Unrecognized mechanism profile")
    dismissed = {item["at_us"] for item in evidence if item["kind"] == "dismiss_cut"}
    active = sorted({item["at_us"] for item in evidence if item["kind"] in ("cut", "rollback", "speed_change")
                     and not (item["kind"] == "cut" and item.get("provenance") in
                              ("visual_cut", "visual_cut_candidate") and item["at_us"] in dismissed)} |
                    {t for item in evidence if item["kind"] in ("gap", "pause") for t in item["window_us"]})

    def barriers(lo, hi):
        index = bisect_right(active, lo)
        return index < len(active) and active[index] <= hi

    cycles, uses = card_cycles(dataset.rows("cards"), barriers)
    structured = any(row.get("segment_id") for row in frames)
    events, actions, durations = plant_evidence(dataset.rows("cells"), uses, barriers, structured=structured)
    upstream_events = list(dataset.rows("events")) + supplemental_events
    if structured:
        from ..operations import visual_actions
        lanes = {(row["frame_id"], row["entity_id"]): row for row in upstream_events
                 if (row.get("event_type") or {}).get("value") == "zombie_lane_change_candidate"}
        if lanes:
            for track in dataset.rows("zombies", columns=["frame_id", "track_id", "type", "track_status"]):
                event = lanes.get((track["frame_id"], track["track_id"]))
                if event and track["track_status"] == "detected" and (track.get("type") or {}).get("valid"):
                    event["entity_type"] = field(track["type"]["value"], "estimated", method="visible_tracked_zombie")
        actions.extend(visual_actions(upstream_events + events, uses))
    for row in upstream_events:
        if observed(row, "event_type") == "wave_spawn" and observed(row, "entity_type") is not None:
            window = record_window(row)
            evidence.append(dict(id="wave:" + row["event_id"], kind="wave", wave_id=row["entity_type"]["value"],
                                 window_us=[window.lo, window.hi], provenance="observed_wave_spawn",
                                 evidence_ids=[row["event_id"]]))
    if cursor != dataset.state:
        raise RuntimeError("Source advanced during clock analysis; retry after extraction")
    from ..operations import corrected_actions
    records = corrected_actions(root, source, list(dataset.rows("actions")) + actions)
    return ClockInput(source, frames, evidence + cycles + durations, records, upstream_events + events, profile, cursor)


def record_window(row):
    lo = row.get("earliest_video_time_us")
    hi = row.get("latest_video_time_us")
    return Window(row["video_time_us"] if lo is None else lo,
                  (row.get("end_us") if row.get("end_us") is not None else row["video_time_us"]) if hi is None else hi)


def interval_fields(delta, name):
    value, lo, hi, _ = delta
    return {name + "_cs": round(value), name + "_min_cs": floor(lo), name + "_max_cs": ceil(hi)}


RELATED_EVENTS = {"cob_fire", "cob_fire_candidate", "cob_projectile_visible", "cob_impact", "cob_impact_candidate",
                  "ice_effect", "ice_flash_candidate", "ice_trap", "zombie_first_visible", "wave_spawn",
                  "zombie_attack", "ladder_appeared", "plant_appeared", "plant_upgrade_candidate"}


def time_records(clock, action_rows, event_rows):
    events = []
    related = {}
    actions = []
    for row in event_rows:
        if row["video_time_us"] is None:
            continue
        window = record_window(row)
        events.append(timed(row, window, clock))
        kind = (row.get("event_type") or {}).get("value")
        if kind in RELATED_EVENTS:
            related[row["event_id"]] = (window, kind)
    previous = None
    preceding_end = None
    ordered = sorted(((record_window(row), row) for row in action_rows if row["video_time_us"] is not None),
                     key=lambda pair: (pair[0].lo, pair[0].hi, pair[1]["action_id"]))
    for index, (window, row) in enumerate(ordered):
        item = timed(row, window, clock)
        following = ordered[index+1][0] if index+1 < len(ordered) else None
        separate = (preceding_end is None or preceding_end < window.lo) and (
            following is None or window.hi < following.lo)
        if (previous and previous[0].hi < window.lo and
                separate and previous[2]):
            delta = clock.delta(previous[0], window)
            if delta is not None and previous[1] == row["episode_id"]:
                item.update(interval_fields(delta, "previous_action_interval"))
                item["time_evidence"] = sorted(set(item["time_evidence"]) | delta[3])
        previous = (window, row["episode_id"], separate)
        preceding_end = window.hi if preceding_end is None else max(preceding_end, window.hi)
        # Only producer-linked events get intervals. Temporal proximity alone is insufficient.
        items = []
        for identifier in row.get("related_event_ids") or ():
            if identifier in related:
                event_window, kind = related[identifier]
                delta = clock.delta(window, event_window)
                if delta is not None:
                    items.append(dict(event_id=identifier, event_type=kind, **interval_fields(delta, "interval")))
                    item["time_evidence"] = sorted(set(item["time_evidence"]) | delta[3])
        item["related_intervals"] = items
        actions.append(item)
    return actions, events


def timed(row, window, clock):
    result = clock.fields(window)
    previous = row.get("visual_time_evidence")
    visual = sorted(set(previous if previous is not None else row.get("time_evidence") or ()))
    result["time_evidence"] = sorted(set(result["time_evidence"]) | set(visual))
    stale = {name for name, _ in CLOCK_FIELDS}
    return dict({key: value for key, value in row.items() if key not in stale}, **result,
                visual_time_evidence=visual, earliest_video_time_us=window.lo, latest_video_time_us=window.hi,
                best_video_time_us=round(window.mid))


def build_rows(data, clock):
    rows = []
    for row in data.frames:
        stamp = row["video_time_us"]
        if stamp is None or row.get("corrupt"):
            fields = dict(time_status="unknown", time_source="missing_pts" if stamp is None else "corrupt_frame")
        else:
            fields = clock.fields(Window(stamp, stamp))
        rows.append(dict(source_id=data.source["source_id"], frame_id=row["frame_id"], episode_id=row["episode_id"],
                         video_time_us=stamp, pts=row.get("pts"), time_base_num=row.get("time_base_num"),
                         time_base_den=row.get("time_base_den"), **fields))
    return rows


def export(data, output, manual=None):
    from time import perf_counter

    started = perf_counter()
    output = Path(output)
    with writer_lock(output):
        output.mkdir(exist_ok=False, parents=True)
        clock = data.build(manual)
        rows = build_rows(data, clock)
        actions, events = time_records(clock, data.actions, data.events)
        from ..operations import derive_skills
        skills = derive_skills(actions, events)
        segments = [dict(source_id=data.source["source_id"], clock_segment_id=s.id, clock_component_id=s.component,
                         start_us=s.start_us, end_us=s.end_us, kind=s.kind, time_source=s.source,
                         time_evidence=s.evidence, rejected_evidence=s.rejected,
                         support_start_us=s.support.lo if s.support else None,
                         support_end_us=s.support.hi if s.support else None,
                         game_speed_ratio=s.ratio, game_speed_ratio_min=s.ratio_lo,
                         game_speed_ratio_max=s.ratio_hi) for s in clock.segments]
        for name, records in (("clock_frames", rows), ("clock_segments", segments), ("actions", actions),
                              ("events", events), ("skills", skills)):
            put(output / (name + ".parquet"), name, records)
        report = dict(source_id=data.source["source_id"], source_sha256=data.source["sha256"],
                      profile=data.profile, source_cursor=data.cursor, frames=len(rows), actions=len(actions),
                      events=len(events), skills=len(skills), segments=len(segments),
                      source_processing_status=data.source["processing_status"],
                      bounded_frames=sum(row.get("time_status") == "bounded" for row in rows),
                      absolute_game_time_frames=sum(row.get("game_time_cs") is not None for row in rows),
                      derivation_seconds=perf_counter()-started,
                      code_sha256={item.name: digest(item) for item in sorted(Path(__file__).parent.glob("*.py"))},
                      evidence=list(clock.evidence.values()))
        atomic_json(output / "clock.json", report)
    return {key: value for key, value in report.items() if key != "evidence"}


def load_saved(root, directory=None):
    dataset = Dataset(root)
    path = (Path(directory) if directory else dataset.root / "clock") / "clock.json"
    if not path.exists():
        return None
    state = read_json(path)
    frames = [row for row in frame_records(dataset) if row["video_time_us"] is not None]
    source = next(dataset.rows("sources"))
    if (state["source_cursor"] != dataset.state or state["source_sha256"] != source["sha256"] or
            state["source_id"] != source["source_id"] or not frames):
        raise ValueError("Clock result does not match the current source and extraction cursor")
    end = max(frames, key=lambda row: row["video_time_us"])
    return Clock(min(row["video_time_us"] for row in frames),
                 end["video_time_us"] + max(1, end.get("frame_duration_us") or 1),
                 state["evidence"], state["profile"])
