"""Shared scheduling, tracking and evidence for the V17 extraction path."""
from collections import Counter
import json
from time import perf_counter

import cv2
import numpy as np

from .scenes import HUD_PHASE_TEXT, SceneScanner
from .schema import field
from .zombies.detect import Detector, Detection
from .zombies.registry import CLASSES, equipment
from .zombies.state import States, occlusion_fractions
from .zombies.track import Track, Tracker, anchor, bounds, lane
from .recognition.occlusion import apply_entity_occlusion
from .recognition.projectiles import CobProjectiles


POSE_EVENTS = {
    "eating": "zombie_attack", "gargantuar_smashing": "gargantuar_smash_motion",
    "gargantuar_throwing": "imp_throw_motion", "imp_landing": "imp_landing_motion",
    "ladder_placing": "ladder_place_motion", "catapult_launching": "catapult_launch_motion",
    "jack_opening": "jack_open_motion", "digger_emerging": "digger_emerge_motion",
    "dolphin_jump": "dolphin_jump_motion", "bungee_grab": "bungee_grab_motion",
    "pole_vault": "pole_vault_motion", "dying": "zombie_death_animation",
}


class V17Runtime:
    def __init__(self, args, source, clocks, stats):
        self.scene = SceneScanner(args.scene_assets, source, args.scene_profile, args.scene_model, args.workers)
        candidate_path = getattr(args, "zombie_candidate", None)
        self.candidate = None
        if candidate_path:
            from .zombies.basic import BasicDetector
            self.detector = BasicDetector(candidate_path, args.workers, clocks)
            self.candidate = self.detector.config
        else:
            self.detector = Detector(args.zombie_model, args.zombie_size, args.workers) if args.zombie_model else None
        self.tracker = Tracker() if self.detector and (not self.candidate or self.candidate["track"]) else None
        self.states = States(args.zombie_state_model, args.workers) if args.zombie_state_model and not self.candidate else None
        self.tiles = not self.candidate and not args.no_zombie_tiles
        self.plant_masks = bool(self.candidate and (self.candidate["plant_masks"] or
                                getattr(args, "candidate_plant_masks", False)))
        self.period = round(1e6/self.candidate["hz"]) if self.candidate else 200_000
        self.next_detection = None
        self.timings = clocks
        self.stats = stats
        self.segments = []
        self.current_segment = None
        self.last_detection = self.last_state = None
        self.state_result = {}
        self.entity_prior = {}
        self.previous_border = None
        self.previous_thumbnail = None
        self.previous_hud = {}
        self.pending_flag = None
        self.last_frame_us = None
        self.last_warning = False
        self.prior_cells = {}
        self.round_id = None
        self.after_choice = False
        self.projectiles = CobProjectiles()
        self.ice_flash_candidate = False
        self.max_association_loss = 0

    def verified_cut(self, raw, normalized, scan, explicit=False):
        image = normalized if normalized is not None else raw
        self.ice_flash_candidate = False
        thumbnail = cv2.resize(image, (160, 120), interpolation=cv2.INTER_AREA)
        previous_color, self.previous_thumbnail = self.previous_thumbnail, thumbnail
        small = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2GRAY)
        edge = np.concatenate((small[:7, 132:].ravel(), small[17:115, :3].ravel()))
        previous, self.previous_border = self.previous_border, edge
        if explicit or previous is None:
            return explicit
        if not scan.cut:
            return False
        difference = np.abs(edge.astype(np.int16)-previous)
        if previous_color is not None:
            board = (slice(15, 111), slice(8, 146))
            delta = thumbnail[board].astype(np.int16)-previous_color[board]
            cyan_flash = np.mean((delta[..., 0] > 16) & (delta[..., 1] > 12) &
                                 (delta[..., 0]-delta[..., 2] > 20)) > .65
            if cyan_flash:
                old_gray = cv2.cvtColor(previous_color[board], cv2.COLOR_BGR2GRAY)
                similarity = cv2.matchTemplate(small[board], old_gray, cv2.TM_CCOEFF_NORMED)[0, 0]
                if similarity >= .82:
                    self.stats["visual_cyan_flash_continuity"] += 1
                    self.ice_flash_candidate = True
                    return False
        if self.scene.current.kind in {"choose_cards", "round_end", "zombie_preview"}:
            self.stats["nonbattle_transition_not_cut"] += 1
            return False
        return bool(np.mean(difference > 34) > .30 and np.mean(small[14:115] > 224) < .40)

    def describe(self, entry):
        t = entry.frame.video_time_us
        scene, old = entry.scene, self.current_segment
        changed = old is None or old["scene_type"] != scene.kind or old["target_mode"] != scene.target or entry.boundary
        if changed:
            continuity = "discontinuous" if entry.boundary in ("explicit_cut", "visual_cut", "confirmed_exit") else "unknown"
            if old and (old["scene_type"], scene.kind) in {("battle", "paused"), ("paused", "battle")}:
                continuity = "confirmed"
            elif old and old["scene_type"] in {"choose_cards", "zombie_preview"} and scene.battle:
                continuity = "probable"
            if scene.kind == "choose_cards":
                self.after_choice = True
            if continuity == "discontinuous":
                self.round_id = None
            if scene.battle and self.after_choice:
                self.round_id = f"{entry.episode}:round:{entry.frame.frame_id}"
                self.after_choice = False
            if self.tracker:
                self.tracker.reset()
                if self.states:
                    self.states.reset()
            self.entity_prior.clear()
            self.state_result.clear()
            self.previous_hud.clear()
            self.pending_flag = None
            self.prior_cells.clear()
            self.last_frame_us = None
            self.last_warning = False
            self.projectiles.reset()
            self.last_detection = self.last_state = None
            self.next_detection = None
            self.max_association_loss = 0
            segment_id = f"{entry.episode}:segment:{entry.frame.frame_id}"
            self.current_segment = dict(episode_id=entry.episode, segment_id=segment_id,
                round_id=self.round_id, scene_type=scene.kind, target_mode=scene.target, full_recognition=scene.battle,
                continuity=continuity, previous_segment_id=old["segment_id"] if old else None,
                mode_evidence=list(scene.evidence), first_frame_id=entry.frame.frame_id, start_us=t,
                calibration_json=json.dumps(entry.calibration.data()) if entry.calibration else None,
                frames=0, skip_reason=None if scene.battle else scene.kind)
            self.segments.append(self.current_segment)
        self.current_segment.update(last_frame_id=entry.frame.frame_id, end_us=t)
        self.current_segment["frames"] += 1
        self.stats["scene_" + scene.kind] += 1
        return self.current_segment

    def scene_events(self, ref, add):
        if len(self.segments) < 2 or self.current_segment["first_frame_id"] != ref["frame_id"]:
            return
        previous, current = self.segments[-2:]
        before, after = previous["scene_type"], current["scene_type"]
        if before != after:
            kind = {"choose_cards": "choose_cards_visible", "paused": "pause_observed",
                    "round_end": "round_end_visible"}.get(after)
            if after == "battle":
                kind = "resume_observed" if before == "paused" else "battle_round_start_visible"
            if kind:
                self.frame_event(ref, add, kind, None, "scene", None, None, previous["end_us"], current["start_us"])

    def projectile_events(self, entry, ref, add, make_evidence):
        if not entry.scene.battle or entry.frame.corrupt or entry.scan.duplicate:
            return
        for kind, item, lo, hi in self.projectiles.read(entry.image, ref["video_time_us"]):
            eid = ref["observation_id"]+f":projectile:{item['id']}"
            add("evidence", make_evidence(ref, eid, entry.calibration, item["box"]))
            self.frame_event(ref, add, kind, eid, item["id"], None, None, lo, hi)

    def visual_hud(self, entry, ref, add, make_evidence):
        if not entry.scene.battle or entry.frame.corrupt or entry.image is None:
            return None
        t = ref["video_time_us"]
        if self.ice_flash_candidate and self.last_frame_us is not None:
            eid = ref["observation_id"] + ":ice_flash"
            add("evidence", make_evidence(ref, eid, entry.calibration, (0, 85, 800, 568)))
            self.frame_event(ref, add, "ice_flash_candidate", eid, "board", None, None, self.last_frame_us, t)
        present = self.scene.banners(entry.image)
        if present and not self.last_warning and self.last_frame_us is not None:
            eid = ref["observation_id"] + ":large_wave"
            add("evidence", make_evidence(ref, eid, entry.calibration, HUD_PHASE_TEXT))
            self.frame_event(ref, add, "visible_large_wave_warning", eid, "hud", None, None, self.last_frame_us, t)
        if present is not None:
            self.last_warning = present
        self.last_frame_us = t
        return field(present, "observed", method="verified_large_wave_template") if present is not None else None

    def hud_events(self, entry, ref, hud, mowers, add):
        t = ref["video_time_us"]
        flags = self.scene.flags(entry.image)
        if flags:
            score, count = flags
            hud["flags"] = field(count, "observed", score=score, method="reviewed_hud_number_template")
        candidate = hud.get("flags") or {}
        if candidate.get("status") == "observed" and t is not None:
            count = candidate["value"]
            stable = self.previous_hud.get("flags")
            pending = self.pending_flag
            if stable and stable[0] == count:
                self.previous_hud["flags"] = count, t
                self.pending_flag = None
            elif (pending and pending[0] == count and 0 < t-pending[2] <= 550_000 and
                  t-pending[1] >= 70_000):
                self.previous_hud["flags"] = count, t
                self.pending_flag = None
                if stable and count != stable[0]:
                    label = "flag_count_increment" if count > stable[0] else "flag_count_regression_candidate"
                    self.frame_event(ref, add, label, ref["observation_id"]+":hud:flags",
                                     count, None, None, stable[1], pending[1])
            else:
                start = pending[1] if pending and pending[0] == count and t-pending[2] <= 550_000 else t
                self.pending_flag = count, start, t
                hud["flags"] = field(None, "unknown", method="flag_change_pending_visual_corroboration",
                                     candidates=[dict(class_id=str(count), score=candidate.get("score"))])
        for i, current in enumerate(mowers, 1):
            key = f"mower:{i}"
            if not current or current["status"] != "observed" or t is None:
                continue
            old = self.previous_hud.get(key)
            value = current["value"]
            self.previous_hud[key] = (value, t)
            if old is None or old[0] == value:
                continue
            if value in ("starting", "consumed"):
                self.frame_event(ref, add, f"mower_{value}", ref["observation_id"]+f":hud:mower{i}",
                                 i, i, None, old[1], t)

    def plant_events(self, ref, board, add):
        t = ref["video_time_us"]
        if t is None:
            return
        for (row, col), data in board.items():
            subject = data.get("subject", {})
            attachments = data.get("transient_objects", {})
            special = data.get("special", {})
            cobs = data.get("cob_side", {}).get("value") == "left"
            eid = f"{ref['observation_id']}:r{row}c{col}"
            if attachments.get("status") == "observed" and attachments.get("value"):
                beans = [item for item in attachments["value"] if item["kind"] == "coffee_bean"]
                for item in beans:
                    key = (row, col, "coffee")
                    prior = self.prior_cells.get(key)
                    if prior is None or t-prior > 400_000:
                        self.frame_event(ref, add, "coffee_attachment_visible", eid, f"r{row}c{col}",
                                         row, col, item["first_seen_us"], t)
                    self.prior_cells[key] = t
            if subject.get("value") == 47 and cobs and special.get("status") == "observed":
                value = special.get("value")
                key = (row, col, "cob_pose")
                prior = self.prior_cells.get(key)
                if value == "firing" and prior and prior[0] == "ready" and t-prior[1] <= 500_000:
                    self.frame_event(ref, add, "cob_fire_candidate", eid, f"r{row}c{col}", row, col, prior[1], t)
                    self.prior_cells.pop(key, None)
                elif value is not None:
                    self.prior_cells[key] = value, t

    def zombies(self, entry, ref, add, make_evidence):
        now = entry.frame.video_time_us
        if (not self.detector or not entry.scene.battle or entry.image is None or now is None
                or entry.frame.corrupt):
            return "not_processed"
        scheduled = ((self.next_detection is None or now >= self.next_detection) if self.candidate
                     else self.last_detection is None or now-self.last_detection >= self.period)
        detections = None
        if scheduled and (self.candidate or not (entry.scan.duplicate and self.last_detection is not None)):
            began = perf_counter()
            detections = self.detector.detect(entry.image, lost=self.max_association_loss, supplement=self.tiles)
            self.timings["zombie_detection"] += perf_counter()-began
            self.stats["zombie_detector_frames"] += 1
            self.stats["zombie_low_score_candidates"] += sum(item.score < .5 for item in detections)
            self.stats["zombie_tile_detections"] += sum(item.source == "overlap_tile" for item in detections)
            for i, item in enumerate(detections):
                box = list(map(float, item.box))
                add("zombie_detections", dict(ref, detection_id=f"{ref['observation_id']}:box:{i}",
                    class_slug=CLASSES[item.class_id].slug if item.class_id is not None else "unknown",
                    confidence=item.score, box=box, raw_box=entry.calibration.raw_rect(box), clipped=item.clipped,
                    method=item.source, class_score=item.class_score, observable=item.observable,
                    row=lane(item, entry.calibration.y), anchor_x=float(anchor(item)[0]), anchor_y=float(anchor(item)[1])))
            self.last_detection = now
            if self.candidate:
                origin = self.next_detection if self.next_detection is not None else now
                self.next_detection = origin+((now-origin)//self.period+1)*self.period
        if not self.tracker and detections is None:
            return "not_processed"
        began = perf_counter()
        tracks = self.tracker.next(now, detections, entry.calibration.y) if self.tracker else [
            Track(f"{ref['frame_id']}:{i}", item, None, None, now, now, lane(item, entry.calibration.y), None, now)
            for i, item in enumerate(detections) if item.score >= self.candidate["score"]]
        mode = "zombie_tracking" if self.tracker else "zombie_direct"
        self.timings[mode] += perf_counter()-began
        self.stats[mode+"_frames"] += 1
        live = {track.id for track in tracks}
        for identifier in tuple(self.entity_prior):
            if identifier not in live:
                prior = self.entity_prior.pop(identifier)
                self.frame_event(ref, add, "zombie_track_lost", prior["evidence_id"], identifier,
                                 prior["row"], None, prior["seen"], now)
        if detections is not None:
            self.max_association_loss = sum(track.seen_us != now for track in tracks)
        self.refresh_states(entry, tracks, now)
        lanes = {}
        for track in tracks:
            row = self.entity_row(track, entry, ref, add, make_evidence)
            if track.lane is not None:
                lanes.setdefault(track.lane, []).append(row)
        for row in range(1, 7):
            entities = lanes.get(row, [])
            visible = [item for item in entities if item["track_status"] == "detected"]
            counts = Counter(item["class_slug"] for item in visible)
            add("enemy_lanes", dict(ref, row=row, visible_count=len(visible), predicted_count=len(entities)-len(visible),
                nearest_x=min((item["anchor_x"] for item in visible), default=None),
                visible_classes=[dict(kind=k, count=v) for k, v in sorted(counts.items())],
                priority_track_ids=[item["entity_id"] for item in visible if item["class_id"] is not None
                                    and CLASSES[item["class_id"]].priority],
                attack_cols=sorted({item["target_col"]["value"] for item in visible if item["target_col"]["valid"]}),
                dense=True if len(visible) >= 5 else None, unknown_tracks=(counts["unknown"] if self.candidate
                                                                         else len(entities)-len(visible))))
        return "detected" if detections is not None else "predicted"

    def refresh_states(self, entry, tracks, now):
        if not self.states or self.last_state is not None and now-self.last_state < 100_000:
            return
        requests = [(track.id, track.detection.box if track.seen_us == now else bounds(track.mean), track.detection.class_id)
                    for track in tracks if now-track.seen_us <= 220_000 and track.detection.score >= .5 and
                    (CLASSES[track.detection.class_id].priority or track.seen_us == now)]
        began = perf_counter()
        self.state_result = self.states.advance(entry.image, requests)
        self.timings["zombie_state"] += perf_counter()-began
        self.stats["zombie_state_crops"] += len(requests)
        self.last_state = now

    def frame_event(self, ref, add, kind, evidence_id, identifier, row, col, lo, hi):
        if lo is None or hi is None:
            return
        add("events", dict(ref, event_id=f"{ref['observation_id']}:{kind}:{identifier}",
            video_time_us=lo, end_us=hi, entity_id=str(identifier),
            event_type=field(kind, "inferred", method="v17_visual_transition", evidence_id=evidence_id),
            row=field(row, "estimated") if row else field(), col=field(col, "estimated") if col else field(),
            visual_time_evidence=[evidence_id] if evidence_id else []))
        self.stats["event_" + kind] += 1

    def entity_row(self, track, entry, ref, add, make_evidence):
        now = ref["video_time_us"]
        detection = track.detection
        observed = track.seen_us == now
        status = "observed" if observed else "inferred"
        kind = CLASSES[detection.class_id] if detection.class_id is not None else None
        box = detection.box if observed else bounds(track.mean)
        box = [float(np.clip(v, 0, limit)) for v, limit in zip(box, (800, 600, 800, 600))]
        previous = self.entity_prior.get(track.id)
        evidence_id = (f"{ref['observation_id']}:z{track.id}" if observed else
                       previous["evidence_id"] if previous else None)
        if observed:
            add("evidence", make_evidence(ref, evidence_id, entry.calibration, box))
        px, py = anchor(detection if observed else Detection(box, detection.class_id, detection.score))
        method = detection.source if observed else "pts_kalman"
        x = float(px)
        pose = self.state_result.get(track.id, {}) if now == self.last_state else {}
        behavior, phase_score = pose.get("pose", (None, None))
        condition, condition_score = pose.get("condition", (None, None))
        held_item, held_score = pose.get("object", (None, None))
        foot_dx = entry.calibration.x[1]-entry.calibration.x[0]
        velocity = float(track.mean[4]/.2) if self.tracker else 0.
        direction = "left" if velocity <= -5 else "right" if velocity >= 5 else "stationary"
        target_col = int(round((x-entry.calibration.x[0])/foot_dx)) if behavior == "eating" else None
        if target_col is not None and target_col not in range(1, 10):
            target_col = None
        tags = [{"kind": value, "state": "present"} for value in equipment(detection.class_id)] if kind else []
        if held_item == "held" and kind and kind.slug in ("ladder", "jack", "catapult", "pole"):
            tags.append({"kind": kind.slug, "state": "held"})
        history = CLASSES[track.history_class].kind if track.history_class is not None else None
        row = dict(ref, entity_id=str(track.id), track_id=str(track.id) if self.tracker else None, class_id=detection.class_id,
            class_slug=kind.slug if kind else "unknown", anchor_x=x, anchor_y=float(py),
            track_status="detected" if observed else "predicted", detection_score=detection.score,
            class_score=detection.class_score, observable=detection.observable, detection_source=method, evidence_id=evidence_id,
            type=field(int(kind.kind), status, score=detection.class_score if self.candidate else detection.score,
                       method=method, evidence_id=evidence_id) if kind else field(evidence_id=evidence_id),
            historical_type=field(int(history), "inferred", method="track_history") if history is not None else field(),
            x=field(x, status), y=field(float(py), status), bounds=field(box, status, evidence_id=evidence_id),
            raw_bounds=field(entry.calibration.raw_rect(box), status, evidence_id=evidence_id),
            row=field(track.lane, "estimated" if observed else "inferred") if track.lane is not None else field(),
            direction=field(direction, "inferred") if track.sightings >= 2 else field(),
            speed=field(velocity, "inferred", method="pixels_per_media_second") if track.sightings >= 2 else field(),
            last_reliable_us=field(track.seen_us, "observed" if observed else "inferred"),
            equipment=field(tags, status) if tags else field(),
            phase=field(behavior, "estimated", score=phase_score, method="local_cnn_gru") if behavior else field(),
            held_item=field(held_item, "estimated", score=held_score) if held_item else field(),
            frozen=field(condition == "frozen", "estimated", score=condition_score) if condition else field(),
            slowed=field(condition in ("frozen", "chilled"), "estimated", score=condition_score) if condition else field(),
            carrying_ladder=field(behavior == "ladder_carried", "estimated") if kind and kind.slug == "ladder" and behavior else field(),
            placing_ladder=field(behavior == "ladder_placing", "estimated") if kind and kind.slug == "ladder" and behavior else field(),
            target_col=field(target_col, "estimated", method="possible_target_from_ground_contact")
                       if target_col is not None else field(),
            occlusion=field(1., "estimated", method="temporarily_unseen") if not observed else field(),
            life_status=field("dying_animation", "estimated") if behavior == "dying" else field())
        add("zombies", row)
        if observed and self.tracker:
            begin = previous["seen"] if previous else now
            if previous is None:
                self.frame_event(ref, add, "zombie_first_visible", evidence_id, track.id, track.lane, None, now, now)
            elif previous["row"] is not None and track.lane is not None and track.lane != previous["row"]:
                self.frame_event(ref, add, "zombie_lane_change_candidate", evidence_id, track.id, track.lane, None, begin, now)
            if previous and previous["gear"] and {tag["kind"] for tag in tags} < previous["gear"]:
                self.frame_event(ref, add, "equipment_loss_candidate", evidence_id, track.id, track.lane, None, begin, now)
            if behavior in POSE_EVENTS and (previous is None or behavior != previous["behavior"]):
                self.frame_event(ref, add, POSE_EVENTS[behavior], evidence_id, track.id, track.lane, target_col, begin, now)
            self.entity_prior[track.id] = dict(row=track.lane, seen=now, evidence_id=evidence_id,
                gear={tag["kind"] for tag in tags},
                behavior=behavior or (previous["behavior"] if previous else None))
        return row

    def protect_plants(self, entry, board):
        if self.candidate:
            if not self.plant_masks or not board or entry.frame.video_time_us != self.last_detection:
                return
            masks = self.detector.masks
        else:
            if not board or entry.frame.video_time_us != self.last_state:
                return
            masks = [row["mask"] for row in self.state_result.values() if "mask" in row]
        began = perf_counter()
        fractions = occlusion_fractions(entry.image, entry.calibration, board, masks)
        apply_entity_occlusion(board, fractions)
        self.timings["zombie_plant_occlusion"] += perf_counter()-began
        self.stats["zombie_occluded_attributes"] += len(fractions)
