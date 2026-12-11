"""Link actual visual cues into candidate actions and partial skill sequences."""
from collections import defaultdict
from pathlib import Path

from portable.zombie_types import Zombie
from .schema import field
from .sources import read_json

ACTION_NAMES = dict(card_select="选择卡片", card_cancel="取消选卡", plant="种植主体", plant_base="种植底座",
    plant_protection="种植保护层", coffee="放置咖啡豆", upgrade="紫卡升级", plant_imitater="模仿者种植",
    shovel="主动铲除", fire_cob="发炮", cob_aim="炮击瞄准", collect_sun="收集阳光",
    choose_cards="选卡或换卡", pause="暂停", resume="恢复", no_operation="经核验无操作",
    unknown_operation="未知操作", conflicting_operation="识别冲突")


def value(row, key):
    return (row.get(key) or {}).get("value")


def overlaps(left, right, tolerance=0):
    return max(left["video_time_us"], right["video_time_us"]) <= min(
        left.get("end_us") or left["video_time_us"], right.get("end_us") or right["video_time_us"]) + tolerance


def new_action(event, kind, basis, *, use=None, plant=None):
    reference = {key: event.get(key) for key in ("source_id", "episode_id", "frame_id", "observation_id",
                                                "video_time_us", "end_us", "row", "col")}
    ev = (event.get("event_type") or {}).get("evidence_id")
    entry = dict(reference, action_id="action:"+event["event_id"],
                 action_type=field(kind, "inferred", method=basis, evidence_id=ev),
                 related_event_ids=[event["event_id"]], visual_time_evidence=[ev] if ev else [])
    if plant is not None:
        entry["plant"] = field(plant, "observed", method="visible_entity")
    if use is not None:
        entry["slot"] = field(use["slot"], "observed", method="visible_card_state")
        entry["visual_time_evidence"].extend(use["evidence_ids"])
        entry["video_time_us"], entry["end_us"] = use["window_us"]
    return entry


def visual_actions(events, card_uses):
    by_episode = defaultdict(list)
    for use in card_uses:
        by_episode[use["episode_id"], use["plant"]].append(use)
    records = []
    losses = defaultdict(list)
    pointer_changes = {}
    for item in events:
        if value(item, "event_type") == "plant_disappeared":
            losses[item["episode_id"], value(item, "row"), value(item, "col")].append(item)
        elif value(item, "event_type") == "shovel_local_change_candidate":
            pointer_changes[item["frame_id"], value(item, "row"), value(item, "col")] = item
    for item in events:
        kind = value(item, "event_type")
        if kind == "coffee_attachment_visible":
            candidates = [use for use in by_episode[item["episode_id"], 35]
                          if use["window_us"][0] <= item["end_us"] and
                          0 <= item["video_time_us"]-use["window_us"][1] <= 250_000]
            if len(candidates) == 1:
                records.append(new_action(item, "coffee_candidate", "packet_and_attachment", use=candidates[0], plant=35))
        elif kind == "cob_fire_candidate":
            records.append(new_action(item, "fire_cob_candidate", "cannon_pose_transition", plant=47))
        elif kind == "cob_aim_pointer_visible":
            aimed = new_action(item, "cob_aim_candidate", "visible_target_reticle")
            for axis in ("x", "y"):
                if item.get("visual_"+axis) is not None:
                    aimed["target_"+axis] = field(item["visual_"+axis], "estimated", method="reticle_center")
            records.append(aimed)
        elif kind == "shovel_pointer_released_candidate":
            row, col = value(item, "row"), value(item, "col")
            related = [loss for loss in losses[item["episode_id"], row, col]
                       if row and col and overlaps(item, loss, 160_000)]
            corroborated = related[0] if len(related) == 1 else pointer_changes.get((item["frame_id"], row, col))
            if corroborated:
                removal = new_action(item, "shovel_candidate", "released_tool_and_corroborated_local_change")
                removal["related_event_ids"].append(corroborated["event_id"])
                removal["visual_time_evidence"].extend(corroborated.get("visual_time_evidence") or
                                                       corroborated.get("time_evidence") or [])
                # Pixel change corroborates a candidate. The layer still depends on the visual classifiers.
                if corroborated.get("layer_corroborated"):
                    removal["entity_layer"] = corroborated.get("entity_layer")
                records.append(removal)
        elif kind in ("pause_observed", "resume_observed", "choose_cards_visible"):
            records.append(new_action(item, kind, "visible_game_interface_transition"))
    return records


def corrected_actions(root, source, rows):
    path = Path(root)/"annotations"/"action-overrides.json"
    if not path.is_file():
        return rows
    edits = read_json(path)
    if edits["source_sha256"] != source["sha256"] or edits["source_id"] != source["source_id"]:
        raise ValueError("Action edits belong to a different source")
    corrections = {row["action_id"]: row for row in edits["edits"]}
    result = []
    for row in rows:
        change = corrections.get(row["action_id"])
        if change is not None:
            evidence = (row.get("action_type") or {}).get("evidence_id")
            row = dict(row, action_type=field(change["kind"], "observed", method="manual_action_review",
                evidence_id=evidence), earliest_video_time_us=change["lo_us"], latest_video_time_us=change["hi_us"],
                row=field(change["row"], "observed", method="manual_action_review") if change["row"] else field(),
                col=field(change["col"], "observed", method="manual_action_review") if change["col"] else field())
        result.append(row)
    present = {row["action_id"] for row in result}
    for change in edits["edits"]:
        if change["action_id"] in present or not change.get("manual_frame"):
            continue
        result.append(dict(change["manual_frame"], action_id=change["action_id"],
            video_time_us=change["lo_us"], end_us=change["hi_us"],
            earliest_video_time_us=change["lo_us"], latest_video_time_us=change["hi_us"],
            action_type=field(change["kind"], "observed", method="manual_action_review"),
            visual_time_evidence=[change["action_id"]],
            row=field(change["row"], "observed", method="manual_action_review") if change["row"] else field(),
            col=field(change["col"], "observed", method="manual_action_review") if change["col"] else field()))
    return result


def derive_skills(actions, events):
    groups = defaultdict(list)
    result = []
    for action in actions:
        groups[action["source_id"], action["episode_id"]].append(action)
    for event in events:
        groups[event["source_id"], event["episode_id"]]
    episode_events = defaultdict(list)
    for event in events:
        episode_events[event["source_id"], event["episode_id"]].append(event)

    def emit(name, action_rows, event_rows):
        timeline = sorted(action_rows+event_rows, key=lambda row: row["video_time_us"])
        if not timeline:
            return
        first = timeline[0]
        ref = {key: first.get(key) for key in ("source_id", "episode_id", "frame_id", "observation_id", "video_time_us")}
        result.append(dict(ref, skill_id=f"{name}:{first['frame_id']}:{len(result)}",
            end_us=max(row.get("end_us") or row["video_time_us"] for row in timeline),
            initial_observation_id=next((row["observation_id"] for row in timeline if row.get("observation_id")), None),
            final_observation_id=next((row["observation_id"] for row in reversed(timeline) if row.get("observation_id")), None),
            action_ids=[row["action_id"] for row in action_rows], event_ids=[row["event_id"] for row in event_rows],
            skill_type=field(name, "inferred", method="linked_visual_evidence"),
            outcome=field("partial", "observed", method="only_recorded_steps")))

    for key, rows in groups.items():
        rows.sort(key=lambda row: row["video_time_us"])
        visual = episode_events[key]
        plants = [row for row in rows if value(row, "action_type") in ("plant_candidate", "upgrade_candidate",
                  "plant_base_candidate", "plant_protection_candidate", "plant", "upgrade", "plant_base", "plant_protection")]
        if len(plants) >= 2:
            emit("formation_construction_candidate", plants, [])
        volley = [row for row in rows if value(row, "action_type") in ("fire_cob_candidate", "fire_cob")]
        shots = [row for row in visual if value(row, "event_type") == "cob_projectile_visible"]
        if len(volley) >= 2 or len(shots) >= 2:
            cues = [row for row in visual if value(row, "event_type") in ("visible_large_wave_warning",
                    "flag_count_increment", "ice_effect", "ice_flash_candidate", "cob_impact", "cob_impact_candidate")]
            emit("formation_operation_candidate", volley, shots+cues)
        for event in visual:
            kind = value(event, "event_type")
            if kind == "ladder_appeared":
                related = [row for row in visual if (value(row, "event_type") == "ladder_place_motion" or
                    value(row, "event_type") == "zombie_lane_change_candidate" and value(row, "entity_type") == int(Zombie.LADDER))
                    and value(row, "row") == value(event, "row")
                    and overlaps(row, event, 1_600_000)]
                nearby = [row for row in plants if value(row, "row") == value(event, "row") and
                          value(row, "col") == value(event, "col") and overlaps(row, event, 4_000_000)]
                if related or nearby:
                    emit("ladder_setup_candidate", nearby, [*related, event])
            if kind in ("ice_effect", "mushroom_awake", "ice_flash_candidate"):
                nearby = [row for row in rows if value(row, "action_type") == "coffee_candidate" and
                    value(row, "row") == value(event, "row") and value(row, "col") == value(event, "col")
                    and overlaps(row, event, 3_000_000)]
                if nearby:
                    emit("coffee_ice_timing_candidate", nearby, [event])
                elif kind in ("ice_effect", "ice_flash_candidate"):
                    emit("ice_effect_only_candidate", [], [event])
            if kind == "plant_disappeared":
                replacements = [row for row in plants if value(row, "row") == value(event, "row") and
                      value(row, "col") == value(event, "col") and
                      0 <= row["video_time_us"]-event["video_time_us"] <= 4_000_000]
                if replacements:
                    emit("plant_recovery_candidate", replacements[:1], [event])
    return result
