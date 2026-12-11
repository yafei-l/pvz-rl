"""Arrow tables shared by V16–V18. Time fields carry their units in the name."""
import pyarrow as pa

from .. import SCHEMA_VERSION

I, N, F, B, S = pa.int32(), pa.int64(), pa.float32(), pa.bool_(), pa.string()
RECT = pa.list_(F, 4)
CANDIDATE = pa.struct([("class_id", S), ("score", F)])
STATUSES = {"observed", "inferred", "estimated", "occluded", "unknown", "not_applicable", "not_processed"}
VALID = {"observed", "inferred", "estimated"}
PHASES = ("battle", "choose_cards", "zombie_preview", "paused", "menu", "game_over",
          "commentary", "non_game", "unknown")
TRANSIENT = pa.list_(pa.struct([("kind", S), ("state", S), ("first_seen_us", N),
                               ("last_seen_us", N), ("score", F), ("target", I)]))
CELL_TYPES = {"subject": I, "base": I, "protection": I, "ladder": B, "crater": B, "sleep": B,
              "imitating": B, "damage": S, "cob_entity_id": S, "cob_side": S, "cob_ready": B, "occlusion": S,
              "special": S, "protection_damage": S, "imitater_target": I, "temporal_special": S, "cob_pair": B,
              "transient_objects": TRANSIENT}
CARD_TYPES = {"plant": I, "imitater": B, "cost": I, "cooling": B, "available": B, "selected": B,
              "cooldown_ratio": F, "cooldown_seconds": F, "unavailable_reason": S, "affordable": B}
HUD_TYPES = {"phase": S, "sun": I, "flags": I, "wave": I, "progress": F, "paused": B,
             "game_time_cs": N, "wave_warning": B}
FUTURE = ("zombies", "actions", "events", "skills")


def field_type(value_type):
    return pa.struct([("value", value_type), ("status", S), ("score", F), ("confidence", F),
                      ("method", S), ("evidence_id", S), ("observed_at", N), ("uncertainty", S),
                      ("valid", B), ("candidates", pa.list_(CANDIDATE)),
                      ("prior_evidence_id", S), ("basis_start_us", N), ("basis_end_us", N)])


def field(value=None, status="unknown", *, score=None, confidence=None, method=None, evidence_id=None,
          observed_at=None, uncertainty=None, candidates=None, prior_evidence_id=None,
          basis_start_us=None, basis_end_us=None):
    if status not in STATUSES or (value is not None) != (status in VALID):
        raise ValueError(f"Invalid value {value!r} for recognition status {status}")
    return dict(value=value, status=status, score=score, confidence=confidence, method=method,
                evidence_id=evidence_id, observed_at=observed_at, uncertainty=uncertainty,
                valid=status in VALID, candidates=candidates, prior_evidence_id=prior_evidence_id,
                basis_start_us=basis_start_us, basis_end_us=basis_end_us)


def fields(keys):
    return [(key, field_type(kind)) for key, kind in keys.items()]


SID = [("source_id", S)]
EID = SID + [("episode_id", S)]
FID = EID + [("frame_id", N), ("video_time_us", N)]
OID = FID + [("observation_id", S)]
REF = [("x", F), ("y", F), ("row", I), ("col", I), ("track_id", S)]
CLOCK_RANGES = ("game_time", "episode_elapsed", "segment_elapsed", "wave_start",
                "wave_elapsed", "round_elapsed", "previous_action_interval")
CLOCK_FIELDS = [
    ("clock_segment_id", I), ("clock_component_id", I), ("round_id", S),
    ("game_speed_ratio", pa.float64()), ("game_speed_ratio_min", pa.float64()), ("game_speed_ratio_max", pa.float64()),
    ("wave_id", I), ("flag_count", I), ("wave_start_min_us", N), ("wave_start_max_us", N),
    ("time_uncertainty_cs", N), ("time_source", S), ("time_status", S), ("time_evidence", pa.list_(S)),
] + [(name + suffix, N) for name in CLOCK_RANGES for suffix in ("_cs", "_min_cs", "_max_cs")]
TIMED_RECORD = [("best_video_time_us", N), ("earliest_video_time_us", N), ("latest_video_time_us", N),
                ("related_event_ids", pa.list_(S)), ("visual_time_evidence", pa.list_(S)),
                ("related_intervals", pa.list_(pa.struct([("event_id", S), ("event_type", S),
                    ("interval_cs", N), ("interval_min_cs", N), ("interval_max_cs", N)])))]
RAW_SCHEMAS = {
    "sources": SID + [(key, S) for key in ("input", "original_url", "platform", "title", "author",
        "lineup", "game_version", "game_mode", "spawn", "setup", "control", "permission", "input_kind",
        "sha256", "codec", "average_rate", "time_base", "processing_status", "support_status", "access_error")] +
        [(key, B) for key in ("modifier", "save_load", "edited", "speed_changed")] +
        [("categories", pa.list_(S)), ("duration_us", N), ("declared_frame_count", N), ("width", I), ("height", I)],
    "episodes": EID + [("first_frame_id", N), ("last_frame_id", N), ("start_us", N), ("end_us", N),
                       ("boundary", S), ("phase", S), ("calibration_method", S)],
    "frames": FID + [("pts", N), ("time_base_num", N), ("time_base_den", N), ("frame_duration_us", N),
                     ("duplicate", B), ("corrupt", B), ("scanned", B), ("recognition", S),
                     ("scene_change", B), ("hud_changed", B), ("sun_changed", B), ("cards_changed", B),
                     ("board_changed", B), ("suspected_occlusion", B), ("fine_window", B), ("width", I), ("height", I),
                     ("phase_value", S), ("phase_status", S), ("phase_method", S), ("segment_id", S),
                     ("scene_value", S), ("zombie_detection_status", S), ("cut_candidate", B)],
    "observations": OID + fields(HUD_TYPES) + [("kind", S), ("hud_processed", B), ("cells_ref", S), ("cards_ref", S), ("zombies_ref", S),
        ("mowers", pa.list_(field_type(S))), ("calibration_method", S), ("board_status", S),
        ("card_status", S), ("zombie_status", S), ("action_status", S), ("event_status", S), ("skill_status", S),
        ("segment_id", S), ("round_id", S)],
    "cells": OID + [("row", I), ("col", I), ("segment_id", S)] + fields(CELL_TYPES),
    "cards": OID + [("slot", I)] + fields(CARD_TYPES),
    "zombies": OID + [("entity_id", S), ("track_id", S), ("segment_id", S), ("game_time_cs", N),
        ("class_slug", S), ("detection_score", F), ("detection_source", S), ("track_status", S),
        ("anchor_x", F), ("anchor_y", F), ("evidence_id", S), ("class_score", F), ("observable", F)] + fields(dict(
        type=I, x=F, y=F, row=I, bounds=RECT, raw_bounds=RECT, direction=S, speed=F, phase=S,
        equipment=pa.list_(pa.struct([("kind", S), ("state", S)])), damage=S, frozen=B, slowed=B,
        carrying_ladder=B, placing_ladder=B, target_row=I, target_col=I, occlusion=F,
        last_reliable_us=N, life_status=S, historical_type=I, held_item=S)),
    "actions": OID + [("action_id", S), ("end_us", N), ("before_observation_id", S),
                       ("after_observation_id", S), ("entity_layer", S)] +
                       fields(dict(action_type=S, row=I, col=I, plant=I, slot=I, target_x=F, target_y=F, success=B)) +
                       CLOCK_FIELDS + TIMED_RECORD,
    "events": OID + [("event_id", S), ("end_us", N), ("entity_id", S), ("entity_layer", S), ("layer_corroborated", B),
                      ("visual_x", F), ("visual_y", F)] +
                      fields(dict(event_type=S, row=I, col=I, entity_type=I)) + CLOCK_FIELDS + TIMED_RECORD,
    "clock_frames": FID + [("pts", N), ("time_base_num", N), ("time_base_den", N)] + CLOCK_FIELDS,
    "clock_segments": SID + [("clock_segment_id", I), ("clock_component_id", I), ("start_us", N), ("end_us", N),
        ("kind", S), ("time_source", S), ("time_evidence", pa.list_(S)), ("rejected_evidence", pa.list_(S)),
        ("support_start_us", N), ("support_end_us", N), ("game_speed_ratio", pa.float64()),
        ("game_speed_ratio_min", pa.float64()), ("game_speed_ratio_max", pa.float64())],
    "segments": EID + [("segment_id", S), ("round_id", S), ("scene_type", S), ("start_us", N), ("end_us", N),
        ("first_frame_id", N), ("last_frame_id", N), ("target_mode", B), ("full_recognition", B),
        ("skip_reason", S), ("continuity", S), ("previous_segment_id", S), ("mode_evidence", pa.list_(S)),
        ("calibration_json", S), ("flags_start", I), ("flags_end", I), ("frames", N)],
    "enemy_lanes": OID + [("segment_id", S), ("row", I), ("visible_count", I), ("predicted_count", I),
        ("nearest_x", F), ("visible_classes", pa.list_(pa.struct([("kind", S), ("count", I)]))),
        ("priority_track_ids", pa.list_(S)), ("attack_cols", pa.list_(I)), ("dense", B), ("unknown_tracks", I)],
    "zombie_detections": OID + [("segment_id", S), ("detection_id", S), ("class_slug", S),
        ("confidence", F), ("raw_box", RECT), ("box", RECT), ("clipped", B), ("method", S),
        ("class_score", F), ("observable", F), ("row", I), ("anchor_x", F), ("anchor_y", F)],
    "zombie_reviews": OID + [("revision_id", S), ("track_id", S), ("kind", S), ("class_slug", S),
        ("raw_box", RECT), ("row", I), ("behavior", S), ("target_track_id", S), ("media_sha256", S),
        ("author", S), ("created_at", S), ("training_visible", B)],
    "skills": OID + [("skill_id", S), ("end_us", N), ("initial_observation_id", S),
                      ("final_observation_id", S), ("action_ids", pa.list_(S)),
                      ("event_ids", pa.list_(S))] + fields(dict(skill_type=S, outcome=S)),
    "evidence": OID + [("evidence_id", S), ("row", I), ("col", I), ("slot", I),
                       ("raw_rect", RECT), ("standard_rect", RECT), ("affine", pa.list_(F, 6)),
                       ("model_sha256", S), ("media_sha256", S), ("kind", S), ("calibration_json", S)],
    "annotations": OID + [("annotation_id", S), ("row", I), ("col", I), ("slot", I), ("field", S),
        ("prediction_json", S), ("correction_json", S), ("start_us", N), ("end_us", N),
        ("author", S), ("created_at", S), ("review_status", S), ("evidence_id", S),
        ("batch_id", S), ("operation", S), ("visibility", S), ("media_sha256", S), ("model_sha256", S), ("notes", S),
        ("raw_rect", RECT), ("detail_rect", RECT), ("context_rect", RECT), ("source_pts", N)],
    "coverage": SID + [("module", S), ("field", S), ("status", S), ("valid_count", N), ("total_count", N),
        ("unknown_count", N), ("occluded_count", N), ("confirmed_empty_count", N), ("accuracy_status", S)],
    "manifests": SID + [("schema_version", S), ("program_version", S), ("code_sha256", S), ("model_sha256", S),
                        ("assets_sha256", S), ("seed", N), ("created_at", S), ("settings_json", S)],
    "state_snapshots": OID + [("state_json", S)],
    "visual_interference": OID + [("kind", S), ("standard_rect", RECT), ("raw_rect", RECT)],
    "changes": OID + [("kind", S), ("row", I), ("col", I), ("slot", I), ("field", S),
                      ("previous_json", S), ("current_json", S), ("evidence_id", S)]
}
SCHEMAS = {key: pa.schema(value, metadata={b"pvz_schema": SCHEMA_VERSION.encode()})
           for key, value in RAW_SCHEMAS.items()}
