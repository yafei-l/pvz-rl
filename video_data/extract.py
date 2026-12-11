"""Decode, scan and extract one video into a resumable Parquet dataset."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from fractions import Fraction
import json
from pathlib import Path
import shutil
from time import perf_counter
from typing import Callable

import cv2

from . import SCHEMA_VERSION, VERSION
from .calibration import Locator, load_calibrations
from .dataset import Writer, writer_lock
from .probe import ffprobe
from .reader import open_reader, media_info
from .recognition import Recognizer
from .recognition.geometry import card_rect
from .recognition.hud import FLAGS, MOWER_BOXES, SUN
from .recognition.anchors import Anchors
from .recognition.transients import Attachments
from .schema import CELL_TYPES, FUTURE, HUD_TYPES, field
from .sources import atomic_json, digest, read_json, remote, source_record
from .temporal import Pending, Scanner, Windows
from .temporal.state import FusedState, RawObservation

ALL_CELLS = [(row, col) for row in range(1, 7) for col in range(1, 10)]
DEFAULT_MODEL = Path("checkpoints/v16-vision-fixed-01/model.onnx")
DEFAULT_ASSETS = Path("build/v16/assets-final-02")


def configure(parser):
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--sequence-model", type=Path)
    parser.add_argument("--pair-model", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--cut-at", type=float, action="append", default=[], help="Explicit episode boundary in media seconds")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--start-time", type=float, default=0)
    parser.add_argument("--end-time", type=float)
    parser.add_argument("--paddleocr", action="store_true")
    parser.add_argument("--checkpoint-frames", type=int, default=240)
    parser.add_argument("--stop-after-frames", type=int, help="Commit this many new frames and stop for later resume")
    parser.add_argument("--v17", action="store_true", help="Screen and process confirmed day Pool Endless segments")
    parser.add_argument("--scene-profile", type=Path)
    parser.add_argument("--scene-assets", type=Path, default=Path("build/v17/scenes"))
    parser.add_argument("--scene-model", type=Path, help="Optional MobileNetV3 scene fallback")
    parser.add_argument("--zombie-model", type=Path)
    parser.add_argument("--zombie-state-model", type=Path)
    parser.add_argument("--zombie-size", type=int, choices=(416, 640), default=640)
    parser.add_argument("--no-zombie-tiles", action="store_true")
    parser.add_argument("--zombie-candidate", type=Path, help="Opt-in V17.2 C-Basic configuration")
    parser.add_argument("--candidate-plant-masks", action="store_true", help="Evaluate C masks on current-frame plant observations")
    return parser


def path_hash(paths):
    hashes = "".join(digest(path) for path in sorted(paths) if path.is_file())
    return hashlib.sha256(hashes.encode()).hexdigest()


def seconds(value):
    return None if value is None else round(value * 1_000_000)


class Extractor:
    def __init__(self, args, metadata, control=None):
        self.args = args
        candidate = getattr(args, "zombie_candidate", None)
        if candidate and not args.v17:
            raise ValueError("--zombie-candidate requires --v17")
        self.input = str(args.input) if remote(args.input) else str(Path(args.input).resolve(strict=True))
        self.remote = remote(self.input)
        self.control = control or ExtractionControl()
        self.source = source_record(self.input, metadata, metadata.get("sha256"))
        if self.remote:
            self.source.update(input=None, input_kind="network_stream")
        self.seed = metadata.get("seed")
        self.sid = self.source["source_id"]
        self.root = args.output or Path("results/v17-video" if args.v17 else "results/v16-video") / self.sid
        self.assets = (args.assets or DEFAULT_ASSETS).resolve()
        self.model = (args.model or DEFAULT_MODEL).resolve()
        if args.resume and self.remote and not self.source["sha256"]:
            raise ValueError("Resume for remote media requires a verified content fingerprint or a local copy")
        self.calibrations = load_calibrations(args.calibration)
        self.cuts = iter(sorted(seconds(t) for t in args.cut_at))
        self.start_us = seconds(args.start_time)
        self.end_us = seconds(args.end_time)
        if (not 1 <= args.workers <= 32 or self.start_us < 0 or
                self.end_us is not None and self.end_us <= self.start_us or args.checkpoint_frames < 1 or
                args.stop_after_frames is not None and args.stop_after_frames < 1):
            raise ValueError("Invalid thread count or time range")
        if args.model and not self.model.is_file():
            raise FileNotFoundError(self.model)
        if args.assets and not self.assets.is_dir():
            raise FileNotFoundError(self.assets)
        self.model_hash = digest(self.model) if self.model.is_file() else None
        self.code_hash = path_hash(Path(__file__).parent.rglob("*.py"))
        self.assets_hash = path_hash(self.assets.glob("*")) if self.assets.is_dir() else None
        self.version = "17" if args.v17 else VERSION
        self.config = dict(schema=SCHEMA_VERSION, version=self.version, source=self.source,
                           start_us=self.start_us, end_us=self.end_us, assets=str(self.assets),
                           model=str(self.model), model_sha256=self.model_hash,
                           model_metadata_sha256=digest(self.model.with_suffix(".json")) if self.model_hash else None,
                           code_sha256=self.code_hash, assets_sha256=self.assets_hash,
                           calibration_sha256=digest(args.calibration) if args.calibration else None,
                           calibration=str(args.calibration.resolve()) if args.calibration else None,
                           paddleocr=args.paddleocr, seed=self.seed, explicit_cuts=args.cut_at,
                           sequence_sha256=digest(args.sequence_model) if args.sequence_model else None,
                           sequence_metadata_sha256=digest(args.sequence_model.with_suffix(".json")) if args.sequence_model else None,
                           pair_sha256=digest(args.pair_model) if args.pair_model else None)
        self.locator = Locator(self.assets)
        self.recognizer = Recognizer(self.assets, self.model if self.model_hash else None, args.workers, args.paddleocr, args.sequence_model, args.pair_model)
        self.attachments = Attachments()
        if self.attachments.templates:
            self.config["attachment_templates_sha256"] = hashlib.sha256(
                b"".join(pixels.tobytes() + mask.tobytes() for _, pixels, mask in self.attachments.templates)
            ).hexdigest()
        self.anchors = Anchors()
        if self.recognizer.spatial:
            self.config["encoder_sha256"] = self.recognizer.spatial.meta["encoder_sha256"]
            self.config["card_model_sha256"] = digest(self.recognizer.spatial.meta["card_model"])
        self.scanner = Scanner()
        self.windows = Windows()
        self.history = {}
        self.cobs = {}
        self.next_cob_id = 0
        self.statistics = Counter()
        self.timings = Counter()
        if candidate:
            self.recognizer.timings = self.timings
        self.v17 = None
        if args.v17:
            from .v17_runtime import V17Runtime
            self.v17 = V17Runtime(args, self.source, self.timings, self.statistics)
            self.config.update(v17=True, scene_profile=digest(args.scene_profile) if args.scene_profile else None,
                scene_assets_sha256=path_hash(args.scene_assets.glob("*")) if args.scene_assets.is_dir() else None,
                scene_model_sha256=digest(args.scene_model) if args.scene_model else None,
                zombie_model_sha256=digest(args.zombie_model) if args.zombie_model else None,
                zombie_state_sha256=digest(args.zombie_state_model) if args.zombie_state_model else None,
                zombie_size=args.zombie_size, zombie_tiles=not args.no_zombie_tiles)
            if candidate:
                self.version = "17.3"
                self.config.update(version=self.version, zombie_size=None, zombie_tiles=False,
                                   zombie_candidate_sha256=digest(candidate), zombie_candidate=self.v17.candidate,
                                   zombie_model_sha256=self.v17.candidate["sha256"],
                                   candidate_plant_masks=self.v17.plant_masks)
        self.coverage = defaultdict(Counter)
        self.species = Counter()
        self.score_histogram = defaultdict(Counter)
        self.previous_episode = None
        self.episode_rows = []
        self.eof = False
        self.evidence_bytes = 0
        self.last_evidence_us = None

    def entries(self, reader):
        cal = None
        phase = None
        last_shape = None
        last_locator = last_full = None
        epi_id = None
        last_normalized = False
        previous_scene = None
        last_hud_change = None
        cut_time = next(self.cuts, None)
        for frame in reader.frames():
            t = frame.video_time_us
            if t is not None and t < self.start_us:
                continue
            if self.end_us is not None and t is not None and t >= self.end_us:
                return
            before = perf_counter()
            raw = frame.image()
            shape = raw.shape[:2]
            manual = next((item for start, end, item in reversed(self.calibrations)
                           if t is not None and t >= start and (end is None or t < end)), None)
            boundary = ("start" if last_shape is None else "resolution_change" if shape != last_shape else None)
            while t is not None and cut_time is not None and t >= cut_time:
                boundary = "explicit_cut"
                cut_time = next(self.cuts, None)
            old_cal = cal
            if manual:
                cal = manual
            elif (cal is not None and cal.method == "manual") or boundary or last_locator is None or (
                    t is not None and t - last_locator >= 1_000_000):
                if cal is None or cal.method == "manual" or boundary or self.locator.score(raw, cal) < .57:
                    found = self.locator.locate(raw)
                    cal = found or (None if boundary or cal is None or cal.method == "manual" else cal)
                last_locator = t
            normalized = cal.normalize(raw) if cal else None
            if bool(normalized is not None) != last_normalized:
                self.scanner.previous = None
            scan = self.scanner.scan(raw, normalized, cal)
            detected_cut = (self.v17.verified_cut(raw, normalized, scan, boundary == "explicit_cut")
                            if self.v17 else scan.cut)
            if detected_cut and not boundary:
                boundary = "visual_cut"
            if detected_cut or scan.cut and not self.v17:
                boundary = boundary or "visual_cut"
                if manual is None:
                    cal = self.locator.locate(raw)
                    normalized = cal.normalize(raw) if cal else None
                self.scanner.previous = None
            last_normalized = normalized is not None
            if scan.hud or boundary or phase is None or (last_full is not None and t is not None and t - last_full >= 200_000):
                slots = (self.recognizer.isolate("phase_slots", self.recognizer.hud.slots, None, normalized)
                         if normalized is not None else None)
                detected = self.recognizer.phase(raw, normalized, slots)
                if not boundary and phase and phase["value"] == "battle" and not detected["valid"] and cal:
                    detected = field("battle", "inferred", method="prior_calibrated_phase",
                                     uncertainty="current_hud_unreadable")
                named = phase and phase["valid"] and detected["valid"]
                if (named and not boundary and phase["value"] != detected["value"]
                        and detected["value"] in {"menu", "game_over"}):
                    boundary = "confirmed_exit"
                phase = detected
            if boundary:
                epi_id = f"{self.sid}:{frame.frame_id}"
                last_full = None
            scene = None
            if self.v17:
                if boundary:
                    self.v17.scene.reset()
                scene = self.v17.scene.read(raw, normalized, phase, t, bool(boundary or scan.hud))
                if previous_scene and scene.kind != previous_scene.kind:
                    last_full = None
                    if previous_scene.kind in ("choose_cards", "zombie_preview", "unknown") and scene.battle:
                        epi_id = f"{self.sid}:{frame.frame_id}"
                        boundary = boundary or "battle_after_scene"
                previous_scene = scene
            full_period = 500_000 if self.v17 else 200_000
            full = last_full is None or old_cal != cal or (t is not None and t - last_full >= full_period)
            if full:
                last_full = t
            last_shape = shape
            entry = Pending(frame, normalized, scan, cal, epi_id, boundary, full, set(), False)
            entry.phase = dict(phase)
            if self.v17:
                entry.scene = scene
                if scene.kind in ("battle", "choose_cards", "zombie_preview", "paused", "menu", "game_over"):
                    entry.phase = field(scene.kind, "observed", method="v17_scene")
            self.timings["scan"] += perf_counter() - before
            if self.remote:
                self.store_stream_evidence(frame, raw)
            # Keep only a normalized 800×600 image in the temporal ring.
            frame.native = None
            entry.shape = shape
            for pending in self.windows.add(entry):
                if self.v17:
                    if t is not None and (scan.cards or scan.sun):
                        last_hud_change = t
                    pending.fine_hud = bool(t is not None and last_hud_change is not None and
                                            t-last_hud_change <= 100_000)
                    pending.fine_cells = (
                        pending.scan.cells - pending.scan.peripheral_motion
                        if pending.scene.battle and not scan.occlusion and len(scan.cells) <= 14 else set())
                    pending.fine_window = bool(pending.fine_cells or pending.fine_hud)
                yield pending
        self.eof = True

    def store_stream_evidence(self, frame, raw):
        t = frame.video_time_us
        if (t is None or frame.corrupt or self.evidence_bytes >= 64 * 2**20 or
                self.last_evidence_us is not None and t - self.last_evidence_us < 1_000_000):
            return
        ok, jpeg = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok or self.evidence_bytes + jpeg.nbytes > 64 * 2**20:
            return
        directory = self.root / "stream-evidence"
        directory.mkdir(exist_ok=True)
        (directory / f"{frame.frame_id:012d}.jpg").write_bytes(jpeg.tobytes())
        self.evidence_bytes += jpeg.nbytes
        self.last_evidence_us = t

    def evidence(self, ref, identifier, cal, rect=None, row=None, col=None, slot=None):
        ev = {**ref, "evidence_id": identifier, "row": row, "col": col, "slot": slot,
              "raw_rect": cal.raw_rect(rect) if rect and cal else None,
              "standard_rect": rect, "affine": sum(cal.affine, []) if cal else None,
              "model_sha256": self.model_hash, "media_sha256": self.source["sha256"],
              "kind": "source_frame", "calibration_json": json.dumps(cal.data()) if cal and identifier.endswith(":hud") else None}
        return ev

    def check_space(self):
        from portable.storage import settings
        path = self.root if self.root.exists() else self.root.parent
        while not path.exists():
            path = path.parent
        stop = settings(Path(__file__).resolve().parents[1])["stop_free_gib"]
        if shutil.disk_usage(path).free < stop * 1024**3:
            raise OSError(f"Output disk has less than {stop} GiB available")

    def stamp(self, ref, values, event_ref, namespace):
        for key, value in values.items():
            value["evidence_id"] = event_ref
            if value["valid"]:
                value["observed_at"] = ref["video_time_us"]
            counter = self.coverage[namespace, key]
            counter["total"] += 1
            counter[value["status"]] += 1
            counter["valid"] += value["valid"]
            counter["empty"] += bool(key in {"subject", "base", "protection", "ladder", "crater"}
                                      and value["valid"] and value["value"] in (-1, False))
            if value["score"] is not None:
                self.score_histogram[f"{namespace}.{key}"][str(min(9, max(0, int(value['score']*10))))] += 1

    def cob_entities(self, board):
        confirmed = set()
        for (r, c), left in board.items():
            right = board.get((r, c+1))
            if (left["cob_side"]["value"] == "left" and left["subject"]["value"] == 47 and
                    (not self.recognizer.pairs or not self.recognizer.pairs.meta["enabled"] or
                     left["cob_pair"]["value"] is True) and
                    right and right["cob_side"]["value"] == "right" and right["subject"]["value"] == 47):
                if (r, c) not in self.cobs:
                    self.next_cob_id += 1
                    self.cobs[r, c] = f"{self.sid}:cob:{self.next_cob_id}"
                entity = self.cobs[r, c]
                for cell in (left, right):
                    cell["cob_entity_id"] = field(entity, "inferred", method="adjacent_cob_agreement")
                confirmed.add((r, c))
        for coord in tuple(self.cobs):
            current = board.get(coord, {}).get("subject", {})
            if coord not in confirmed and current.get("valid") and current["value"] != 47:
                self.cobs.pop(coord)

    def add(self, name, row):
        if self.writing:
            self.writer.add(name, row)

    def handle(self, entry):
        frame, scan = entry.frame, entry.scan
        self.writing = frame.frame_id > self.last_committed
        ref = dict(source_id=self.sid, episode_id=entry.episode, frame_id=frame.frame_id,
                   video_time_us=frame.video_time_us)
        self.statistics["decoded"] += 1
        self.statistics["scanned"] += 1
        self.statistics["duplicate"] += scan.duplicate
        if entry.episode != self.previous_episode:
            self.history.clear()
            self.recognizer.reset()
            self.attachments.reset()
            self.anchors.reset()
            self.fusion = FusedState(entry.episode)
            self.snapshot_time = None
            self.full_board_ready = False
            self.cobs.clear()
            self.previous_episode = entry.episode
            self.episode_rows.append(dict(source_id=self.sid, episode_id=entry.episode, boundary=entry.boundary,
                first_frame_id=frame.frame_id, start_us=frame.video_time_us, phase=entry.phase["value"],
                calibration_method=entry.calibration.method if entry.calibration else None))
            self.statistics["episodes"] += 1
            self.statistics["calibrated_episodes"] += entry.calibration is not None
        episode = self.episode_rows[-1]
        episode.update(last_frame_id=frame.frame_id, end_us=frame.video_time_us)
        oref = dict(ref, observation_id=f"{self.sid}:{frame.frame_id}:obs")
        zombie_status = "not_processed"
        wave_warning = None
        battle_enabled = not self.v17 or entry.scene.battle
        if self.v17:
            segment = self.v17.describe(entry)
            oref.update(segment_id=segment["segment_id"], round_id=segment["round_id"])
            self.v17.scene_events(oref, self.add)
            wave_warning = self.v17.visual_hud(entry, oref, self.add, self.evidence)
            self.v17.projectile_events(entry, oref, self.add, self.evidence)
            zombie_status = self.v17.zombies(entry, oref, self.add, self.evidence)
        recovery = (battle_enabled and not self.full_board_ready and entry.calibration is not None
                    and not entry.full and not frame.corrupt)
        full = (entry.full or recovery) and not frame.corrupt
        if recovery:
            self.statistics["full_retry_missing_board"] += 1
        fine = entry.fine_window and not scan.duplicate and not full and not frame.corrupt and battle_enabled
        before = perf_counter()
        recognized = None
        hud, mowers, board, cards, slots = {}, [], {}, {}, None
        if self.v17:
            self.recognizer.visual_objects = []
        if full or fine:
            coords = (ALL_CELLS if full else sorted(entry.fine_cells)) if battle_enabled else []
            if battle_enabled:
                hud, mowers, board, cards, slots = self.recognizer.read(
                    entry.image, entry.calibration, coords, full or entry.fine_hud, entry.phase,
                    frame.video_time_us, scan.cells if full else None)
            else:
                hud = {key: field(status="not_processed") for key in HUD_TYPES}
                hud["phase"] = dict(entry.phase)
            self.statistics.update("module_failure_" + name for name, _ in self.recognizer.module_errors)
            self.recognizer.module_errors.clear()
            recognized = ("full" if full else "fine") if battle_enabled else "scene_only"
        if battle_enabled and entry.image is not None and not frame.corrupt and entry.phase["value"] in ("battle", None):
            subjects = {address[1:3]: pred["value"] for address, (time, pred) in self.fusion.reliable.items()
                        if address[0] == "cells" and address[-1] == "subject" and
                        frame.video_time_us is not None and frame.video_time_us - time <= 2_000_000 and
                        ((self.fusion.reliable.get(("cells", *address[1:3], "sleep")) or (None, {}))[1]
                         .get("value") is True or (*address[1:3], "coffee_bean") in self.attachments.tracks)}
            subjects.update({loc: row["subject"]["value"] for loc, row in board.items()
                             if row["subject"]["valid"] and row["sleep"]["value"] is True})
            attachments = self.attachments.read(entry.image, entry.calibration, frame.video_time_us, subjects)
            for loc, attachment in attachments.items():
                row = board.setdefault(loc, {key: field(status="not_processed") for key in CELL_TYPES})
                row["transient_objects"] = attachment
                if row["subject"]["method"] == "attachment_candidate":
                    row["subject"] = field(status="not_processed", method="attachment_is_not_subject")
                row["special"] = field("waking", "inferred", score=attachment["score"],
                                       method="coffee_attachment_template")
            if attachments and not recognized:
                recognized = "transient"
                hud = {key: field(status="not_processed") for key in HUD_TYPES}
                hud["phase"] = dict(entry.phase)
        if not recognized and zombie_status != "not_processed":
            recognized = "zombie_only"
            hud = {key: field(status="not_processed") for key in HUD_TYPES}
            hud["phase"] = dict(entry.phase)
        if recognized:
            self.anchors.apply(entry.image, entry.calibration, board, frame.video_time_us, scan.peripheral_motion)
            if self.v17:
                self.v17.protect_plants(entry, board)
                if wave_warning:
                    hud["wave_warning"] = wave_warning
                if battle_enabled and (full or entry.fine_hud):
                    self.v17.hud_events(entry, oref, hud, mowers, self.add)
                flags = hud.get("flags") or {}
                if flags.get("status") == "observed" and flags.get("value") is not None:
                    segment.setdefault("flags_start", flags["value"])
                    segment["flags_end"] = flags["value"]
            self.cob_entities(board)
            if self.v17:
                self.v17.plant_events(oref, board, self.add)
            ev = oref["observation_id"] + ":hud"
            self.add("evidence", self.evidence(oref, ev, entry.calibration, (0, 0, 800, 600)))
            self.stamp(oref, hud, ev, "hud")
            if entry.calibration and (full or entry.fine_hud):
                for key, rect in (("sun", SUN), ("flags", FLAGS)):
                    specific = ev + ":" + key
                    hud[key]["evidence_id"] = specific
                    self.add("evidence", self.evidence(oref, specific, entry.calibration, rect))
            for i, mower in enumerate(mowers, 1):
                specific = ev + ":mower" + str(i)
                self.stamp(oref, {"route_" + str(i): mower}, specific, "mowers")
                self.add("evidence", self.evidence(oref, specific, entry.calibration, MOWER_BOXES[i-1], row=i))
            self.statistics[recognized] += 1
            if board:
                self.statistics[recognized + "_board"] += 1
            self.full_board_ready |= full and len(board) == len(ALL_CELLS)
            observation = dict(oref, **hud, mowers=mowers, kind=recognized, hud_processed=full or entry.fine_hud,
                cells_ref=oref["observation_id"] if board else None,
                cards_ref=oref["observation_id"] if cards else None,
                zombies_ref=oref["observation_id"] if zombie_status != "not_processed" else None,
                calibration_method=entry.calibration.method if entry.calibration else None,
                board_status="processed" if board else "unknown", card_status="processed" if cards else "unknown",
                zombie_status=zombie_status,
                event_status="partial_candidates" if self.v17 and battle_enabled else "not_processed",
                action_status="not_processed", skill_status="not_processed")
            self.add("observations", observation)
            for (r, c), row in board.items():
                eid = f"{oref['observation_id']}:r{r}c{c}"
                self.add("evidence", self.evidence(oref, eid, entry.calibration,
                                                entry.calibration.cell_rect(r, c), r, c))
                if self.recognizer.spatial:
                    from .recognition.geometry import scale_rects
                    for kind, rect in zip(("detail", "context"), scale_rects(entry.calibration, r, c)):
                        item = self.evidence(oref, eid + ":" + kind, entry.calibration, rect, r, c)
                        self.add("evidence", dict(item, kind=kind))
                self.stamp(oref, row, eid, "cells")
                self.changes(oref, row, eid, "cells", (r, c), ("subject", "base", "protection", "ladder", "special"))
                if full and row["subject"]["valid"]:
                    self.species[row["subject"]["value"]] += 1
                self.add("cells", dict(oref, row=r, col=c, **row))
            for slot, row in cards.items():
                eid = f"{oref['observation_id']}:card{slot}"
                count = self.recognizer.deck_count or (slots[0] if slots else None)
                self.add("evidence", self.evidence(oref, eid, entry.calibration,
                                                 card_rect(slot, count) if count else None, slot=slot))
                self.stamp(oref, row, eid, "cards")
                self.changes(oref, row, eid, "cards", (slot,), ("plant", "cooling", "available"))
                self.add("cards", dict(oref, slot=slot, **row))
        self.timings["inference"] += perf_counter() - before
        if recognized and frame.video_time_us is not None:
            started = perf_counter()
            self.fusion.apply(RawObservation(observation, board, cards, entry.calibration).update())
            t = frame.video_time_us
            if self.snapshot_time is None or t-self.snapshot_time >= 2_000_000 or self.writing and self.last_committed == frame.frame_id-1:
                self.add("state_snapshots", dict(oref, state_json=self.fusion.encode()))
                self.snapshot_time = t
            self.timings["fusion"] += perf_counter()-started
            for obj in self.recognizer.visual_objects:
                self.add("visual_interference", dict(oref, kind=obj["kind"], standard_rect=obj["rect"],
                                                    raw_rect=entry.calibration.raw_rect(obj["rect"])))
        base = frame.time_base
        self.add("frames", dict(ref, pts=frame.pts, time_base_num=base.numerator if base else None,
            time_base_den=base.denominator if base else None, frame_duration_us=frame.frame_duration_us,
            duplicate=scan.duplicate, corrupt=frame.corrupt, scanned=True, recognition=recognized,
            scene_change=bool(entry.boundary and self.statistics["episodes"] > 1), hud_changed=scan.hud,
            sun_changed=scan.sun, cards_changed=scan.cards, board_changed=bool(scan.cells),
            suspected_occlusion=scan.occlusion, fine_window=entry.fine_window,
            width=entry.shape[1], height=entry.shape[0], phase_value=entry.phase["value"],
            phase_status=entry.phase["status"], phase_method=entry.phase["method"],
            **(dict(segment_id=segment["segment_id"], scene_value=entry.scene.kind,
                    zombie_detection_status=zombie_status, cut_candidate=scan.cut) if self.v17 else {})))
        self.last = frame
        if self.writing and len(self.writer.rows["frames"]) >= self.args.checkpoint_frames:
            self.flush()

    def changes(self, ref, values, eid, namespace, position, fields):
        for key in fields:
            value = values[key]
            addr = (namespace, *position, key)
            prev = self.history.get(addr)
            if prev and not value["valid"]:
                value["prior_evidence_id"] = prev["evidence_id"]
                value["basis_start_us"] = prev["observed_at"]
            if not value["valid"] or value.get("method") == "cached_spatial_feature":
                continue
            if prev and prev["value"] != value["value"]:
                kind = "card" if namespace == "cards" else key if key in ("ladder", "special") else "plant"
                r, c, slot = (None, None, position[0]) if namespace == "cards" else (*position, None)
                self.add("changes", dict(ref, kind=kind, row=r, col=c, slot=slot, field=key,
                    previous_json=json.dumps(prev["value"]), current_json=json.dumps(value["value"]), evidence_id=eid))
                self.statistics[kind + "_visual_changes"] += 1
            self.history[addr] = value.copy()

    def flush(self):
        if self.last is not None:
            before = perf_counter()
            self.check_space()
            self.writer.flush(self.last.frame_id, self.last.video_time_us)
            self.timings["write"] += perf_counter() - before

    def run(self):
        with writer_lock(self.root):
            return self.run_locked()

    def run_locked(self):
        started = perf_counter()
        cv2.setNumThreads(self.args.workers)
        self.check_space()
        self.writer = Writer(self.root, self.config, self.args.resume)
        self.last_committed = self.writer.cursor["last_frame_id"]
        self.last = None
        error = None
        try:
            probe = ffprobe(self.input) if not self.remote else {"backend": "pyav"}
        except (OSError, RuntimeError, TimeoutError) as exc:
            probe = {"backend": "pyav", "ffprobe_error": str(exc)}
        with open_reader(self.input, self.args.workers, self.control.reader_options, self.control.dash) as reader:
            info = media_info(reader)
            try:
                stopped = False
                written = 0
                for entry in self.entries(reader):
                    if self.control.progress:
                        self.control.progress(entry.frame, info["duration_us"])
                    self.handle(entry)
                    written += self.writing
                    if self.args.stop_after_frames and written >= self.args.stop_after_frames:
                        stopped = True
                        break
                if not stopped:
                    for entry in self.windows.drain():
                        self.handle(entry)
                        written += self.writing
                        if self.args.stop_after_frames and written >= self.args.stop_after_frames:
                            stopped = True
                            break
                if stopped:
                    self.eof = False
            except (Exception, KeyboardInterrupt) as exc:
                error = exc
            self.flush()
            failures = reader.failures
            self.timings["decode"] = reader.decode_seconds
        if self.remote:
            for failure in failures:
                if failure["stage"] in ("demux", "decode"):
                    failure["error"] = "remote_decode_failure"
            if error and not self.control.is_interrupted(error):
                from .reader.import_url import public_error
                error = RuntimeError(public_error(error))
        entire_media = self.eof and self.last is not None and self.start_us == 0 and self.end_us is None
        length = info["duration_us"] or self.control.expected_duration_us
        if self.remote and entire_media and length is not None and self.last.video_time_us is not None:
            processed = self.last.video_time_us + (self.last.frame_duration_us or 0)
            if length - processed > max(500_000, length // 100):
                failures.append(dict(time_us=self.last.video_time_us, stage="coverage",
                                     error="Stream ended before the declared duration"))
        if entire_media and info["declared_frame_count"] and self.statistics["decoded"] != info["declared_frame_count"]:
            failures.append(dict(time_us=self.last.video_time_us if self.last else None, stage="coverage",
                                 error="Decoded count differs from the container's declared frame count"))
        complete = error is None and entire_media and not failures
        status = "complete" if complete else "partial"
        support = "pool_view_detected" if self.statistics["full_board"] else "pool_view_unverified"
        source = dict(self.source, **info, processing_status=status, support_status=support,
                      access_error=str(error) if error else None)
        self.writer.metadata("sources", [source])
        self.writer.metadata("episodes", self.episode_rows)
        if self.v17:
            self.writer.metadata("segments", [dict(source_id=self.sid, **row) for row in self.v17.segments])
        manifest = dict(source_id=self.sid, schema_version=SCHEMA_VERSION, program_version=self.version,
                        code_sha256=self.code_hash, model_sha256=self.model_hash, assets_sha256=self.assets_hash,
                        seed=self.seed, created_at=datetime.now(timezone.utc).isoformat(), settings_json=json.dumps(self.config))
        self.writer.metadata("manifests", [manifest])
        coverage = [dict(source_id=self.sid, module=module, field=key, status="processed",
                        valid_count=c["valid"], total_count=c["total"], unknown_count=c["unknown"],
                        occluded_count=c["occluded"], confirmed_empty_count=c["empty"],
                        accuracy_status="unverified") for (module, key), c in sorted(self.coverage.items())]
        coverage.extend(dict(source_id=self.sid, module=module,
            status=("partial_candidates" if module == "events" else "processed")
            if self.v17 and (module == "events" or module == "zombies" and self.v17.detector)
            else "not_processed") for module in FUTURE)
        self.writer.metadata("coverage", coverage)
        for empty in (*FUTURE, "annotations"):
            self.writer.metadata(empty, [])
        stats = self.recognizer.spatial
        if stats:
            self.timings["spatial_cnn"] = stats.inference_seconds
            self.statistics["cached_cell_features"] = stats.cache_hits
            self.statistics["computed_cell_features"] = stats.computed
        self.timings["gru"] = self.recognizer.animation.seconds if self.recognizer.animation else 0.
        elapsed = perf_counter() - started
        report = dict(source=source, status=status, failures=failures, counters=dict(self.statistics),
                      media=info, probe=probe, coverage=coverage, subject_counts=dict(self.species),
                      scores_by_decile=dict(self.score_histogram),
                      accuracy_status="unverified", seconds=elapsed, timing_seconds=dict(self.timings),
                      processed_frames_per_second=self.statistics["decoded"] / elapsed,
                      relative_to_realtime=(self.statistics["decoded"] / elapsed) * 1 / float(Fraction(info["average_rate"])) if info["average_rate"] and Fraction(info["average_rate"]) > 0 else None,
                      processed_start_us=self.episode_rows[0]["start_us"] if self.episode_rows else None,
                      processed_end_us=self.last.video_time_us if self.last else None, manifest=manifest,
                      expected_duration_us=length,
                      retained_stream_evidence_bytes=self.evidence_bytes,
                      studio_command=f'python -m video_data.studio --dataset "{self.root}"',
                      overlay=str(self.root/"overlay.mp4") if (self.root/"overlay.mp4").exists() else None)
        atomic_json(self.root / "quality.json", report)
        if error:
            raise error
        return report


@dataclass(frozen=True)
class ExtractionControl:
    progress: Callable | None = None
    reader_options: dict | None = None
    dash: bool = False
    expected_duration_us: int | None = None

    @staticmethod
    def is_interrupted(error):
        from .reader.import_url import Interrupted
        return isinstance(error, Interrupted)


def main():
    p = configure(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--input", required=True)
    p.add_argument("--source-id")
    p.add_argument("--source-metadata", type=Path)
    a = p.parse_args()
    if a.v17:
        from .recognition.bundles import model_args

        # Command line overrides follow bundle defaults, including resolution.
        defaults = model_args("V17")
        defaults.remove("--v17")
        import sys

        a = p.parse_args(defaults + sys.argv[1:])
    metadata = read_json(a.source_metadata) if a.source_metadata else {}
    if a.source_id:
        metadata["source_id"] = a.source_id
    print(json.dumps(Extractor(a, metadata).run()["counters"], ensure_ascii=False))


if __name__ == "__main__":
    main()
