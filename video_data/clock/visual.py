"""Conservative clock evidence from existing raw V16 observations."""
from collections import defaultdict, deque

from .references import card_reference

# Portable Plant::IsUpgradableTo. Cattail replaces the base, and cob uses two kernels.
PURPLE_PREREQUISITES = {40: 7, 41: 1, 42: 10, 43: 16, 44: 39, 45: 31, 46: 21, 47: 34}
CONSUMABLE_EFFECTS = {(2, "exploding"): "cherry_explosion_candidate",
    (14, "frozen_effect"): "ice_effect", (15, "exploding"): "doom_explosion_candidate",
    (20, "triggered"): "jalapeno_trigger_candidate"}


def observed(row, key):
    value = row.get(key) or {}
    return value.get("value") if value.get("status") == "observed" else None


def evidence_id(row, key):
    return (row.get(key) or {}).get("evidence_id") or row["observation_id"]


def card_cycles(rows, barriers):
    """Accept a full visible cycle with packet-mask corroboration and a stable slot."""
    history = {}
    result, uses = [], []
    for row in rows:
        now = row["video_time_us"]
        if now is None:
            continue
        slot = row["slot"]
        plant = (row.get("plant") or {}).get("value")
        kind = card_reference(plant) if observed(row, "imitater") is not True else None
        identity = (row["episode_id"], plant, observed(row, "imitater"))
        ready = observed(row, "available") is True and observed(row, "cooling") is False
        cooling = observed(row, "cooling") is True
        mask = row.get("cooldown_ratio") or {}
        last, started, sizes, witnesses, use_written = history.get(slot, (None, None, [], [], False))
        if (last is not None and (last[0] != identity or now <= last[1] or
                                  barriers(last[1], now))) or not kind:
            last, started, sizes, witnesses, use_written = None, None, [], [], False
        if not ready and not cooling:
            history[slot] = last, started, sizes, witnesses, use_written
            continue
        entry = (identity, now, ready, evidence_id(row, "cooling"))
        if last and last[2] and cooling and now - last[1] <= 500_000:
            started, sizes, witnesses, use_written = (last, entry), [], [], False
        # Two cooling observations can support a planting candidate. A complete
        # reference cycle still requires stronger mask and readiness evidence.
        if started and cooling and not use_written and 0 < now-started[1][1] <= 500_000:
            first, second = started
            uses.append(dict(plant=plant, slot=slot, episode_id=row["episode_id"],
                             window_us=[first[1], second[1]], evidence_ids=[first[3], second[3], entry[3]]))
            use_written = True
        if started and cooling and mask.get("method") == "packet_mask_boundary":
            sizes.append(mask["value"])
            witnesses.append(entry[3])
        if started and ready:
            first, second = started
            if (last and now - last[1] <= 500_000 and len(sizes) >= 3 and
                    sizes[-1] - sizes[0] >= .25 and any(.2 <= value <= .8 for value in sizes) and
                    all(b >= a-.08 for a, b in zip(sizes, sizes[1:]))):
                result.append(dict(id=f"card-cycle:{row['observation_id']}:{slot}", kind="duration",
                    reference=kind, start_us=[first[1], second[1]], end_us=[last[1], now],
                    evidence_ids=[first[3], second[3], witnesses[0], witnesses[-1], last[3], entry[3]],
                    provenance="visible_packet_cycle", slot=slot, plant=plant))
            started, sizes, witnesses, use_written = None, [], [], False
        history[slot] = entry, started, sizes, witnesses, use_written
    return result, uses


def transitions(rows, barriers, max_width_us=600_000):
    """Two direct observations establish each new state; bracket its first observation."""
    history = {}
    for row in rows:
        t = row["video_time_us"]
        if t is None:
            continue
        pos = row["episode_id"], row["row"], row["col"]
        plant = observed(row, "subject")
        for key in ("subject", "base", "protection", "ladder", "sleep", "special", "protection_damage"):
            value = observed(row, key)
            if value is None:
                continue
            address = (*pos, key)
            stable, pending = history.get(address, (None, None))
            sample = (value, row, plant)
            if stable and barriers(stable[1]["video_time_us"], t):
                stable, pending = None, None
            if stable and (stable[0], stable[2] if key in ("sleep", "special") else None) == (
                    value, plant if key in ("sleep", "special") else None):
                history[address] = sample, None
                continue
            if (row.get(key) or {}).get("method") == "cached_spatial_feature":
                continue
            if pending and pending[0] == value and pending[1]["video_time_us"] < t and (
                    key not in ("sleep", "special") or pending[2] == plant):
                before = stable[1] if stable else None
                after = pending[1]
                if (before and 0 < after["video_time_us"] - before["video_time_us"] <= max_width_us and
                        t - after["video_time_us"] <= max_width_us):
                    yield key, stable[0], value, plant, before, after, row
                history[address] = sample, None
            else:
                history[address] = stable, sample


def plant_evidence(rows, uses, barriers, structured=False):
    from ..schema import field

    events, actions, durations = [], [], []
    use_index = defaultdict(list)
    for use in uses:
        use_index[use["episode_id"], use["plant"]].append(use)
    matches = defaultdict(list)
    for key, old, new, plant, before, after, confirmation in transitions(rows, barriers):
        window = [before["video_time_us"], after["video_time_us"]]
        pos = after["episode_id"], after["row"], after["col"]
        identifier = f"{after['observation_id']}:{pos[1]}:{pos[2]}:{key}"
        basis = [evidence_id(item, key) for item in (before, after, confirmation)]
        ref = {k: after[k] for k in ("source_id", "episode_id", "frame_id", "observation_id")}
        ref.update(video_time_us=window[0], end_us=window[1])
        coords = {axis: field(after[axis], "observed", method="plant_location", evidence_id=basis[1])
                  for axis in ("row", "col")}
        if key == "special" and plant == 4 and old == "unarmed" and new in ("rising", "armed"):
            kind, entity = "potato_" + new, 4
        elif key == "sleep" and old is True and new is False:
            kind, entity = "mushroom_awake", plant
        elif key == "ladder":
            kind, entity = ("ladder_appeared" if new else "ladder_disappeared"), None
        elif structured and key == "protection_damage" and observed(after, "protection") == 30:
            kind, entity = "pumpkin_damage_candidate", 30
        elif structured and key == "special" and (plant, new) in CONSUMABLE_EFFECTS:
            kind, entity = CONSUMABLE_EFFECTS[plant, new], plant
        elif key in ("subject", "base", "protection"):
            kind, entity = ("plant_appeared", new) if new != -1 else ("plant_disappeared", old)
            if structured and key == "subject" and new in PURPLE_PREREQUISITES:
                precursor = observed(before, "base") if new == 43 else old
                if precursor == PURPLE_PREREQUISITES[new]:
                    kind = "plant_upgrade_candidate"
        else:
            continue
        untouched = set(("subject", "base", "protection"))-{key}
        layer_corroborated = key in ("subject", "base", "protection") and all(
            (prior := observed(before, name)) is not None
            and prior == observed(after, name) == observed(confirmation, name)
            for name in untouched)
        event = dict(ref, **coords, event_id=identifier, event_type=field(kind, "inferred",
                     method="sustained_visual_change", evidence_id=basis[1]),
                     entity_type=field(entity, "observed", evidence_id=basis[1]) if entity is not None else field(),
                     entity_layer=key if structured else None, layer_corroborated=layer_corroborated,
                     time_evidence=basis)
        events.append(event)
        if kind in ("plant_appeared", "plant_upgrade_candidate") and new != 35:
            if new == 48 or structured and new in PURPLE_PREREQUISITES and kind != "plant_upgrade_candidate":
                continue
            candidates = [use for use in use_index[pos[0], new] if use["window_us"][0] <= window[1] and
                          window[0] <= use["window_us"][1]]
            if len(candidates) == 1:
                use = candidates[0]
                matches[tuple(use["evidence_ids"])].append((use, ref, coords, old, new, pos, event, before, after, key))
    for candidates in matches.values():
        if len(candidates) != 1:
            continue
        use, ref, coords, old, plant, pos, event, before, after, layer = candidates[0]
        a, b = use["window_us"]
        lo, hi = max(a, ref["video_time_us"]), min(b, ref["end_us"])
        kind = "upgrade_candidate" if plant in range(40, 48) else "plant_candidate"
        if structured and layer in ("base", "protection"):
            kind = f"plant_{layer}_candidate"
        actions.append(dict(ref, **coords, video_time_us=lo, end_us=hi,
            entity_layer=layer,
            action_id="action:" + event["event_id"], before_observation_id=before["observation_id"],
            after_observation_id=after["observation_id"], action_type=field(kind, "inferred",
                method="packet_consumption_and_plant_appearance", evidence_id=use["evidence_ids"][1]),
            plant=field(plant, "observed"), slot=field(use["slot"], "observed"),
            time_evidence=event["time_evidence"] + use["evidence_ids"], related_event_ids=[event["event_id"]]))
        if plant == 4 and old == -1:
            for transition in events:
                if ((transition["episode_id"], observed(transition, "row"), observed(transition, "col")) != pos or
                        transition["video_time_us"] <= hi):
                    continue
                event_kind = transition["event_type"]["value"]
                if event_kind in ("plant_disappeared", "plant_appeared", "plant_upgrade_candidate"):
                    break
                if event_kind in ("potato_rising", "potato_armed") and not barriers(lo, transition["end_us"]):
                    durations.append(dict(id="duration:" + transition["event_id"], kind="duration",
                        reference="potato_rise" if event_kind == "potato_rising" else "potato_armed",
                        start_us=[lo, hi], end_us=[transition["video_time_us"], transition["end_us"]],
                        evidence_ids=actions[-1]["time_evidence"] + transition["time_evidence"],
                        provenance="visible_placement_and_potato_transition"))
                    break
    return events, actions, durations


def scene_evidence(frames, observations, episodes):
    """Keep uncertain transitions as gaps. Equal pixels alone have no clock meaning."""
    entries = {row["first_frame_id"]: row for row in episodes}
    hud = {row["frame_id"]: row for row in observations}
    result = []
    previous = None
    previous_phase = None
    pause_start = None
    gap_start = None
    missing = False
    phase_evidence = deque(maxlen=2)
    for frame in frames:
        stamp = frame["video_time_us"]
        if stamp is None:
            missing = True
            continue
        fid = frame["frame_id"]
        row = hud.get(fid, {})
        episode = entries.get(fid)
        scene = frame.get("scene_value")
        transition_from_chooser = scene == "battle" and previous_phase in ("choose_cards", "zombie_preview")
        boundary = episode.get("boundary") if episode else None
        cut = ((frame.get("scene_change") or boundary not in ("start", None)) and
               not (scene and boundary == "battle_after_scene"))
        order_fault = previous is not None and stamp <= previous
        if cut or order_fault or missing:
            result.append(dict(id=f"video-boundary:{fid}", kind="cut", at_us=stamp,
                               provenance=boundary or ("non_monotonic_pts" if order_fault else
                                                        "missing_pts" if missing else "visual_cut_candidate"),
                               frame_ids=[fid]))
            missing = False
        phase = scene or (frame.get("phase_value") if frame.get("phase_status") == "observed" else observed(row, "phase"))
        if frame.get("corrupt"):
            phase = None
        if phase is not None:
            if transition_from_chooser and previous is not None and previous < stamp and frame.get("round_id"):
                result.append(dict(id=f"round:{fid}", kind="round_start", round_id=frame["round_id"],
                                   window_us=[previous, stamp], frame_ids=[fid], provenance="visible_battle_after_chooser"))
            nonbattle = phase not in ("battle", "paused")
            if nonbattle and gap_start is None:
                gap_start = (stamp, fid)
            elif not nonbattle and gap_start is not None:
                start, first_id = gap_start
                if start < stamp:
                    result.append(dict(id=f"nonbattle:{first_id}", kind="gap", window_us=[start, stamp],
                                       frame_ids=[first_id, fid], provenance="visible_nonbattle_phase"))
                gap_start = None
            if cut or phase != previous_phase:
                if pause_start is not None and pause_start < stamp:
                    # The first resumed frame bounds an uncertain edge rather than
                    # assigning its full interval to the pause.
                    if previous is not None and pause_start < previous:
                        result.append(dict(id=f"pause:{phase_evidence[0]}", kind="pause",
                            window_us=[pause_start, previous], frame_ids=list(phase_evidence),
                            provenance="visible_pause"))
                    if previous is not None and previous < stamp:
                        result.append(dict(id=f"pause-edge:{fid}", kind="gap", window_us=[previous, stamp],
                                           frame_ids=[fid], provenance="pause_exit_between_frames"))
                pause_start = stamp if phase == "paused" else None
                phase_evidence.clear()
            if phase == "paused" and not phase_evidence:
                phase_evidence.append(fid)
            elif phase == "paused":
                if len(phase_evidence) == 2:
                    phase_evidence.pop()
                phase_evidence.append(fid)
            if previous is not None and previous < stamp and phase == "paused" and previous_phase != "paused":
                result.append(dict(id=f"pause-entry:{fid}", kind="gap", window_us=[previous, stamp],
                                   frame_ids=[fid], provenance="pause_entry_between_frames"))
            previous_phase = phase
        if frame.get("corrupt") and previous is not None and previous < stamp:
            result.append(dict(id=f"corrupt:{fid}", kind="cut", at_us=stamp,
                               frame_ids=[fid], provenance="corrupt_video_frame"))
        previous = stamp
    if pause_start is not None and pause_start < previous:
        result.append(dict(id=f"pause:{phase_evidence[0]}", kind="pause", window_us=[pause_start, previous],
                           frame_ids=list(phase_evidence), provenance="visible_pause"))
    if gap_start is not None:
        start, first_id = gap_start
        end = previous + max(1, frame.get("frame_duration_us") or 1)
        if start < end:
            result.append(dict(id=f"nonbattle:{first_id}", kind="gap", window_us=[start, end],
                               frame_ids=[first_id], provenance="visible_nonbattle_phase"))
    last_flags = {}
    for row in observations:
        count = observed(row, "flags")
        episode = row["episode_id"]
        stamp = row["video_time_us"]
        if count is not None and stamp is not None and last_flags.get(episode) != count:
            result.append(dict(id=f"flags:{row['frame_id']}", kind="flags", window_us=[stamp, stamp],
                               flag_count=count, evidence_ids=[evidence_id(row, "flags")], provenance="visible_flag_count"))
            last_flags[episode] = count
    return result
