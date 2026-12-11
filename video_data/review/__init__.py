"""Review indices and append-only human annotations."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from uuid import uuid4

from ..calibration import Calibration
from ..recognition.geometry import scale_rects
from ..dataset import Dataset, put
from ..schema import CARD_TYPES, CELL_TYPES, STATUSES, field
from ..temporal.state import FusedState, RawObservation, OVERLAY_HOLD_US, PERSISTENT, hold_duration

STATUS_ZH = dict(observed="直接观测", inferred="推断", estimated="估计", occluded="遮挡",
                 unknown="未知", not_applicable="不适用", not_processed="未处理")


class Review:
    def __init__(self, root):
        self.dataset = Dataset(root)
        self.source = next(self.dataset.rows("sources"))
        self.frames = [f for f in self.dataset.rows("frames") if f["video_time_us"] is not None]
        self.frames.sort(key=lambda row: (row["video_time_us"], row["frame_id"]))
        self.times = [row["video_time_us"] for row in self.frames]
        self.observations = defaultdict(list)
        self.by_episode_times = {}
        for obs in self.dataset.rows("observations", columns=["episode_id", "frame_id", "video_time_us",
                                                                "observation_id", "kind"]):
            if obs["video_time_us"] is not None:
                self.observations[obs["episode_id"]].append(obs)
        for key, observations in self.observations.items():
            observations.sort(key=lambda row: (row["video_time_us"], row["frame_id"]))
            self.by_episode_times[key] = [o["video_time_us"] for o in observations]
        self.changes = defaultdict(list)
        for row in self.dataset.rows("changes"):
            if row["video_time_us"] is not None:
                self.changes[row["kind"]].append(row["video_time_us"])
        self.changes["scene"] = [f["video_time_us"] for f in self.frames if f["scene_change"]]
        for changes in self.changes.values():
            changes.sort()
        self.journal = sorted(self.dataset.rows("annotations"), key=lambda item: (
            item["created_at"], item["annotation_id"]))
        manifest = next(self.dataset.rows("manifests"), {})
        self.strategy_candidate = manifest.get("program_version") in ("17.2", "17.3")
        self.model = manifest.get("model_sha256")
        self.dual_scale = bool(json.loads(manifest.get("settings_json") or "{}").get("encoder_sha256"))
        self.snapshots = defaultdict(dict)
        self.snapshot_interval = 30
        self.chunks = self.dataset.state["chunks"]
        self.chunk_cache = {}
        self.raw_cache = {}
        self.scene_segments = list(self.dataset.rows("segments"))
        self.zombie_revisions = []
        self.refresh_zombie_revisions()
        self.persisted = defaultdict(dict)
        for row in self.dataset.rows("state_snapshots", columns=["episode_id", "frame_id", "video_time_us"]):
            self.persisted[row["episode_id"]][row["frame_id"]] = row["video_time_us"]

    def refresh_zombie_revisions(self):
        from pyarrow.parquet import ParquetFile

        paths = (self.dataset.root / "annotations" / "zombies").glob("*.parquet")
        self.zombie_revisions = sorted((row for path in paths for row in ParquetFile(path).read().to_pylist()
            if row["media_sha256"] == self.source["sha256"] and row["source_id"] == self.source["source_id"]),
            key=lambda row: (row["created_at"], row["revision_id"]))

    def zombie_tracks(self, frame, manual=False):
        from ..zombies.registry import CLASS_ID, CLASSES

        fid = frame["frame_id"]
        raw = [row for row in self.dataset.rows("zombies", frame_id=fid) if row["frame_id"] == fid]
        if not manual:
            return raw
        result = {row["track_id"] or row["entity_id"]: row for row in raw}
        for item in self.zombie_revisions:
            action, track = item["kind"], item["track_id"]
            if item["episode_id"] != frame.get("episode_id") or fid < item["frame_id"]:
                continue
            if action in ("split", "merge"):
                old = result.pop(track, None)
                if old is None:
                    continue
                target = item["target_track_id"]
                current = result.get(target)
                rank = {"predicted": 0, "detected": 1, "manual": 2}
                if current is None or rank[old["track_status"]] > rank[current["track_status"]]:
                    old["track_id"] = target
                    result[target] = old
                continue
            if item["frame_id"] != fid:
                continue
            if action == "delete":
                result.pop(track, None)
                continue
            row = result.setdefault(track, dict(frame_id=fid, video_time_us=frame["video_time_us"],
                track_id=track, track_status="manual", type=field(), raw_bounds=field(), row=field(), phase=field()))
            if item["class_slug"]:
                kind = CLASSES[CLASS_ID[item["class_slug"]]]
                row.update(class_slug=kind.slug, type=field(int(kind.kind), "observed", method="manual_zombie_review"))
            if item["raw_box"]:
                row["raw_bounds"] = field(item["raw_box"], "observed", method="manual_zombie_review")
            if item["row"]:
                row["row"] = field(item["row"], "observed", method="manual_zombie_review")
            if item["behavior"]:
                row["phase"] = field(item["behavior"], "observed", method="manual_zombie_review")
            row["track_status"] = "manual"
        return list(result.values())

    def save_zombie_review(self, frame, **change):
        identity = uuid4().hex
        path = self.dataset.root / "annotations" / "zombies" / (identity + ".parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        row = dict(source_id=self.source["source_id"], episode_id=frame.get("episode_id"),
                   video_time_us=frame["video_time_us"], frame_id=frame["frame_id"],
                   revision_id=identity, media_sha256=self.source["sha256"],
                   created_at=datetime.now(timezone.utc).isoformat(), **change)
        put(path, "zombie_reviews", [row])
        self.refresh_zombie_revisions()
        if not any(record["revision_id"] == identity for record in self.zombie_revisions):
            raise RuntimeError("Zombie annotation did not persist")
        return row

    def frame(self, time_us):
        if not self.frames:
            return None
        return self.frames[min(len(self.frames)-1, bisect_left(self.times, time_us))]

    def board(self, frame, mode="causal"):
        episode = frame["episode_id"]
        observations = self.observations[episode]
        now = frame["video_time_us"]
        index = bisect_right(self.by_episode_times.get(episode, ()), now) - 1
        while index >= 0 and observations[index]["frame_id"] > frame["frame_id"]:
            index -= 1
        if index < 0:
            return None, {}, {}, None
        if mode == "raw":
            raw = self.raw(episode, index)
            return ((raw.hud, raw.cells, raw.cards, raw.calibration)
                    if raw.hud["frame_id"] == frame["frame_id"] else (None, {}, {}, raw.calibration))
        snapshots = self.snapshots[episode]
        previous = max((key for key in snapshots if key <= index), default=-1)
        disk = self.persisted[episode]
        for j in range(index, previous, -1):
            fid = observations[j]["frame_id"]
            if fid not in disk:
                continue
            row = next(self.dataset.rows("state_snapshots", [("frame_id", "=", fid)], frame_id=fid))
            snapshots[j] = FusedState.decode(episode, row["state_json"])
            previous = j
            break
        state = snapshots[previous].copy() if previous >= 0 else FusedState(episode)
        if len(snapshots) > 32:
            snapshots.pop(next(iter(snapshots)))
        for i in range(previous + 1, index + 1):
            state.apply(self.raw(episode, i).update())
            if i % self.snapshot_interval == 0:
                snapshots[i] = state.copy()
                if len(snapshots) > 32:
                    snapshots.pop(next(iter(snapshots)))
        view = state.view(now)
        if mode == "offline":
            cells = view[1]
            pending = {addr: raw for addr, (_, raw) in state.latest.items()
                       if addr[0] == "cells" and addr[-1] in PERSISTENT and raw["status"] == "occluded"
                       and raw.get("uncertainty") != "plant_destruction_evidence" and addr in state.reliable}
            for j in range(index + 1, len(observations)):
                if not pending or observations[j]["video_time_us"] - now > OVERLAY_HOLD_US:
                    break
                update = self.raw(episode, j).update()
                for addr in pending.keys() & update.fields.keys():
                    raw = update.fields[addr]
                    if raw["status"] == "occluded":
                        if raw.get("uncertainty") == "plant_destruction_evidence":
                            pending.pop(addr)
                        continue
                    cause = pending.pop(addr)
                    prior, known = state.reliable[addr]
                    if raw["valid"] and raw["value"] == known["value"] and update.time_us - prior <= hold_duration(cause):
                        cells[addr[1:3]][addr[-1]].update(
                            value=known["value"], valid=True, status="inferred", score=known["score"],
                            method="bracketed_occlusion", basis_start_us=prior, basis_end_us=update.time_us,
                            uncertainty="unobserved_change_possible")
        if mode == "manual":
            self.apply_annotations(frame, view)
        return view

    def chunk(self, frame_id):
        index = bisect_left(self.chunks, f"{frame_id:012d}")
        if index not in self.chunk_cache:
            tables = {}
            for name in ("observations", "evidence", "cells", "cards", "visual_interference"):
                groups = defaultdict(list)
                for row in self.dataset.rows(name, frame_id=frame_id):
                    groups[row["observation_id"]].append(row)
                tables[name] = groups
            if len(self.chunk_cache) >= 2:
                self.chunk_cache.pop(next(iter(self.chunk_cache)))
            self.chunk_cache[index] = tables
        return self.chunk_cache[index]

    def interference(self, frame, observation):
        if not observation or observation["frame_id"] != frame["frame_id"]:
            return []
        return self.chunk(frame["frame_id"])["visual_interference"].get(observation["observation_id"], [])

    def raw(self, episode, index):
        obs = self.observations[episode][index]
        oid = obs["observation_id"]
        if oid in self.raw_cache:
            return self.raw_cache[oid]
        chunk = self.chunk(obs["frame_id"])
        obs = chunk["observations"][oid][0]
        ev = {row["evidence_id"]: row for row in chunk["evidence"][oid]}
        cells = {(r["row"], r["col"]): r for r in chunk["cells"][oid]}
        cards = {r["slot"]: r for r in chunk["cards"][oid]}
        hud = ev.get(oid + ":hud")
        cal = None
        if obs.get("hud_processed") is None and oid + ":hud:sun" in ev:
            obs["hud_processed"] = True
        if hud and hud.get("calibration_json"):
            data = json.loads(hud["calibration_json"])
            cal = Calibration(tuple(data["rect"]), tuple(data["x"]), tuple(data["y"]), data["method"], data["score"])
        elif hud and hud["raw_rect"]:
            xs = []
            ys = []
            for row in cells.values():
                item = ev.get(oid + f":r{row['row']}c{row['col']}")
                if item and item["standard_rect"]:
                    x1, y1, x2, _ = item["standard_rect"]
                    if row["row"] == 1:
                        xs.append(((x1+x2)/2, row["col"]))
                    if row["col"] == 1:
                        ys.append((y1+66, row["row"]))
            if len(xs) == 9 and len(ys) == 6:
                cal = Calibration(tuple(hud["raw_rect"]),
                    tuple(v for v, _ in sorted(xs, key=lambda pair: pair[1])),
                    tuple(v for v, _ in sorted(ys, key=lambda pair: pair[1])))
            else:
                cal = Calibration(tuple(hud["raw_rect"]))
        if len(self.raw_cache) >= 64:
            self.raw_cache.pop(next(iter(self.raw_cache)))
        result = RawObservation(obs, cells, cards, cal)
        self.raw_cache[oid] = result
        return result

    @property
    def annotations(self):
        enabled = {}
        for item in self.journal:
            if item.get("operation"):
                enabled[item["batch_id"]] = item["operation"] == "redo"
        return [item for item in self.journal if not item.get("operation")
                and enabled.get(item.get("batch_id") or item["annotation_id"], True)]

    def apply_annotations(self, frame, view):
        hud, cells, cards, _ = view
        if hud is None:
            return
        for entry in self.annotations:
            if entry["episode_id"] != frame["episode_id"] or not entry["start_us"] <= frame["video_time_us"] <= entry["end_us"]:
                continue
            if entry["row"] is not None:
                pos = (entry["row"], entry["col"])
                target = cells.setdefault(pos, {key: field(status="not_processed") for key in CELL_TYPES})
            elif entry["slot"] is not None:
                target = cards.setdefault(entry["slot"], {key: field(status="not_processed") for key in CARD_TYPES})
            else:
                target = hud
            correction = json.loads(entry["correction_json"])
            target[entry["field"]] = field(**correction, method="manual_annotation",
                                            evidence_id=entry["evidence_id"],
                                            basis_start_us=entry["start_us"], basis_end_us=entry["end_us"])

    def persist(self, records):
        directory = self.dataset.root / "annotations"
        directory.mkdir(exist_ok=True)
        path = directory / f"{uuid4().hex}.parquet"
        put(path, "annotations", records)
        self.journal.extend(records)
        return path

    def save_batch(self, snapshot, edits, start, end, author, *, at=None, cal=None, visibility=None, notes=None):
        if not author.strip() or not 0 <= start <= end:
            raise ValueError("标注人或时间范围无效")
        at = at or snapshot
        time = at["video_time_us"]
        episodes = [item for item in self.frames if item["episode_id"] == at["episode_id"]]
        if not episodes or not episodes[0]["video_time_us"] <= start <= time <= end <= episodes[-1]["video_time_us"]:
            raise ValueError("标注范围须包含当前帧，且位于同一对局片段内")
        batch = uuid4().hex
        created = datetime.now(timezone.utc).isoformat()
        records = []
        for key, predicted, correction, status, row, col, slot, confirmed in edits:
            field(correction, status)
            detail, context = scale_rects(cal, row, col) if row and col and cal else (None, None)
            record = {name: snapshot.get(name) for name in ("source_id", "observation_id")}
            record.update(episode_id=at["episode_id"], frame_id=at["frame_id"], video_time_us=time,
                source_pts=at.get("pts"), annotation_id=uuid4().hex, batch_id=batch, row=row, col=col, slot=slot, field=key,
                prediction_json=json.dumps(predicted, ensure_ascii=False),
                correction_json=json.dumps({"value": correction, "status": status}, ensure_ascii=False),
                start_us=start, end_us=end, author=author.strip(), created_at=created,
                visibility=visibility, media_sha256=self.source["sha256"], model_sha256=self.model,
                notes=notes,
                review_status="confirmed" if confirmed else "corrected",
                raw_rect=cal.raw_rect(detail) if detail else None, detail_rect=detail, context_rect=context,
                evidence_id=predicted.get("evidence_id") if isinstance(predicted, dict) else None)
            records.append(record)
        if not records:
            raise ValueError("没有可保存的字段")
        return self.persist(records)

    def save(self, snapshot, field_name, predicted, correction, status, start, end, author,
             row=None, col=None, slot=None, confirmed=False, at=None):
        frame = self.frame(at if at is not None else snapshot["video_time_us"])
        return self.save_batch(snapshot, [(field_name, predicted, correction, status, row, col, slot, confirmed)],
                               start, end, author, at=frame)

    def toggle(self, author, redo=False):
        originals = {}
        active = {}
        reverted = {}
        for i, item in enumerate(self.journal):
            key = item.get("batch_id") or item["annotation_id"]
            if item["author"] != author:
                continue
            if item.get("operation") == "undo":
                reverted[key] = i
                active.pop(key, None)
            elif item.get("operation") == "redo":
                active[key] = i
                reverted.pop(key, None)
            else:
                originals[key] = item
                active[key] = i
                reverted.clear()
        candidates = reverted if redo else active
        if not candidates:
            return None
        key = max(candidates, key=candidates.get)
        item = originals[key]
        return self.persist([dict(item, batch_id=key, annotation_id=uuid4().hex,
             created_at=datetime.now(timezone.utc).isoformat(), operation="redo" if redo else "undo")])

    def suggest(self, frame, positions, key):
        time = frame["video_time_us"]
        low, high = time, time
        episode = frame["episode_id"]
        # A suggestion is evidence bounded. Stop at a change, episode boundary
        # or a raw observation that cannot confirm the selected property.
        rows = self.observations[episode]
        _, board, _, _ = self.board(frame)
        targets = {loc: board.get(loc, {}).get(key, {}).get("value") for loc in positions}
        if any(value is None for value in targets.values()):
            return low, high
        at = bisect_right(self.by_episode_times[episode], time)
        for direction, indices in ((-1, range(at-1, -1, -1)), (1, range(at, len(rows)))):
            for i in indices:
                distance = rows[i]["video_time_us"]-time
                if abs(distance) > 20_000_000:
                    break
                raw = self.raw(episode, i)
                values = [raw.cells[loc][key] for loc in positions if loc in raw.cells and raw.cells[loc].get(key)]
                if any(not val["valid"] or val["value"] != targets[loc] for loc in positions
                       if loc in raw.cells and (val := raw.cells[loc].get(key))):
                    break
                if values:
                    if direction < 0:
                        low = rows[i]["video_time_us"]
                    else:
                        high = rows[i]["video_time_us"]
        return low, high


def sample_candidates(review, mode, limit=20, seed=16018, attribute="subject", status=None, plant=None):
    rng = random.Random(seed)
    if mode == "changes":
        times = sorted(set(review.changes["plant"] + review.changes["ladder"] + review.changes["card"]))
        return [dict(video_time_us=t, reason="change") for t in rng.sample(times, min(limit,len(times)))]
    if mode in ("ladder", "special"):
        changes = [row for row in review.dataset.rows("changes") if row["kind"] == mode and row["video_time_us"] is not None]
        return [dict(row, reason=mode) for row in changes[:limit]]
    if mode in ("conflict", "reveal"):
        chosen, recent = [], {}
        for frame in review.frames:
            if not frame["recognition"]:
                continue
            _, cells, _, _ = review.board(frame)
            for loc, cell in cells.items():
                val = cell[attribute]
                conflict = val.get("conflict", False)
                token = (frame["episode_id"], loc, mode)
                prior = recent.get(token, {})
                if (val.get("last_observed_us") == frame["video_time_us"] and conflict and
                        (mode == "conflict" or prior.get("occluded")) and
                        frame["video_time_us"] - prior.get("queued", -10_000_000) >= 2_000_000):
                    chosen.append(dict(video_time_us=frame["video_time_us"], row=loc[0], col=loc[1], reason=mode))
                    prior["queued"] = frame["video_time_us"]
                prior["occluded"] = val.get("occluded")
                recent[token] = prior
            if len(chosen) >= limit:
                return chosen[:limit]
        return chosen
    if mode in ("flicker", "neighbor"):
        from collections import deque
        recent = defaultdict(deque)
        output, duplicate = [], set()
        for event in review.dataset.rows("changes"):
            if event["kind"] != "plant" or event["field"] != "subject":
                continue
            t, r, c = event["video_time_us"], event["row"], event["col"]
            if t is None:
                continue
            token = (event["episode_id"], r, c)
            history = recent[token]
            while history and t-history[0]["video_time_us"] > 1_000_000:
                history.popleft()
            match = len(history) >= 2 if mode == "flicker" else any(
                old["previous_json"] == event["current_json"] and old["current_json"] == event["previous_json"]
                and abs(t-old["video_time_us"]) <= 400_000
                for rr, cc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1))
                for old in recent[event["episode_id"],rr,cc])
            key = (token, t//3_000_000)
            if match and key not in duplicate:
                duplicate.add(key)
                output.append(dict(event, reason=mode))
                if len(output) >= limit:
                    break
            history.append(event)
        return output
    frequency = {}
    if mode == "rare":
        from collections import Counter
        frequency = Counter(cell["subject"]["value"] for cell in review.dataset.rows("cells")
                            if cell["subject"] and cell["subject"]["valid"])
    selected = []
    seen = 0
    repeated = {}
    fields = review.dataset.rows("cells") if mode in ("low", "high", "rare") or status or plant is not None else None
    if fields is None:
        return [dict(video_time_us=f["video_time_us"], frame_id=f["frame_id"], reason="random")
                for f in rng.sample(review.frames, min(limit, len(review.frames)))]
    for cell in fields:
        value = cell.get(attribute)
        if not value or cell["video_time_us"] is None:
            continue
        if status and value["status"] != status or plant is not None and cell["subject"]["value"] != plant:
            continue
        if mode == "rare" and (not cell["subject"]["valid"] or cell["subject"]["value"] == -1 or
                frequency[cell["subject"]["value"]] > max(3, sum(frequency.values())*.01)):
            continue
        score = value["score"]
        if mode == "high" and (score is None or score < .90 or not value["valid"]):
            continue
        if mode == "low" and value["valid"] and (score is None or score >= .75):
            continue
        row = {k: cell[k] for k in ("source_id","observation_id","frame_id","video_time_us","row","col")}
        key = (cell["episode_id"], cell["row"], cell["col"], attribute)
        previous = repeated.get(key)
        signature = (value["value"], value["status"], (value["candidates"] or [{}])[0].get("class_id"))
        if mode in ("low", "rare") and previous and previous[0] == signature and cell["video_time_us"]-previous[1] < 3_000_000:
            continue
        repeated[key] = (signature, cell["video_time_us"])
        row.update(reason=mode, field=attribute, prediction=value)
        seen += 1
        if len(selected) < limit:
            selected.append(row)
        elif (index := rng.randrange(seen)) < limit:
            selected[index] = row
    return sorted(selected, key=lambda row: row["video_time_us"])
