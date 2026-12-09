"""Descriptive behavior and trajectory analysis for the two YGE v8 sessions."""

import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "0180": "YGE-session0180-T20-34-57-044Z-rxpx.json",
    "0189": "YGE-session0189T20-46-10-931Z-69se.json",
}
CONDITIONS = {
    "1-1-1": ["forced"],
    "1-2-1": ["agree", "conflict"],
    "1-2-2-1": ["agree_agree", "conflict_agree", "agree_conflict", "conflict_conflict"],
}
POOLED_COLOR = "#216c79"
HORIZON_PAIRS = [(1, 2), (1, 3), (2, 3)]
MOTION_EPS_PX = 0.05
PLANNING_DEMAND_LABELS = {
    "forced": "Forced",
    "one_step": "One step sufficient",
    "two_steps": "Two steps needed",
    "three_steps": "Three steps needed",
    "tie_dependent": "Tie-dependent",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def movement_runs(times, positions):
    """Group same-direction displacement across pauses, counting moving time only."""
    displacement = np.diff(positions)
    elapsed = np.diff(times)
    direction = np.sign(displacement)
    direction[np.abs(displacement) < 1e-6] = 0
    moving = np.flatnonzero(direction)
    for sign, indices in groupby(moving, key=lambda i: direction[i]):
        indices = np.fromiter(indices, dtype=int)
        first, last = indices[0], indices[-1]
        yield int(sign), first, last, float(elapsed[indices].sum())


def detect_switch(times, positions, centers, chosen, min_segments=0.25, min_ms=50):
    """Find a sustained approach followed by a sustained approach to the chosen alternative."""
    if len(centers) != 2 or chosen not in centers:
        return {"classification": "ineligible"}
    left, right = sorted(centers)
    runs = list(movement_runs(times, positions))
    initial = None
    for sign, first, last, active_ms in runs:
        hole = left if sign < 0 else right
        target = centers[hole]
        # Count progress only up to the target center, even if the run overshoots.
        progress = min(sign * (target - positions[first]), abs(positions[last + 1] - positions[first]))
        if progress < min_segments or active_ms < min_ms:
            continue
        if initial is None:
            initial = (hole, first)
        elif hole != initial[0] and hole == chosen:
            initial_hole, approach_start = initial
            extent = positions[approach_start:first + 1]
            reached_span = bool(
                extent.min() <= centers[initial_hole] + 0.5
                and extent.max() >= centers[initial_hole] - 0.5
            )
            return {
                "classification": "switch", "initial_hole": initial_hole,
                "switch_ms": float(times[first]), "entered_initial_span": reached_span,
            }
    if initial is None:
        classification = "unclassified"
    elif initial[0] != chosen:
        classification = "unconfirmed_alternative"
    elif len(runs) > 1:
        classification = "correction"
    else:
        classification = "direct"
    return {
        "classification": classification,
        "initial_hole": initial[0] if initial else None,
    }


def trace_for_level(times, positions, prev_event, event, origin, segment_width):
    """Insert event positions at the boundaries of the trajectory window."""
    start, end = prev_event["time"], event["time"]
    inside = (times > start) & (times < end)
    trace_times = np.r_[start, times[inside], end] - start
    trace_x = (np.r_[prev_event["ballX"], positions[inside], event["ballX"]] - origin)
    return trace_times, trace_x / segment_width


def motion_durations(times, x, y, start, end, route_direction):
    """Sum the portions of logged frame intervals inside the timing window."""
    check(times[0] <= start <= end <= times[-1] and route_direction in (-1, 0, 1),
          "Invalid motion window or route direction")
    durations = np.maximum(0, np.minimum(times[1:], end) - np.maximum(times[:-1], start))
    dx, dy = np.diff(x), np.diff(y)
    still_x = np.abs(dx) <= MOTION_EPS_PX
    return {
        "stationary_ms": durations[still_x & (np.abs(dy) <= MOTION_EPS_PX)].sum(),
        "no_horizontal_ms": durations[still_x].sum(),
        "opposite_ms": durations[dx * route_direction < -MOTION_EPS_PX].sum(),
    }


def whole_trial_motion(times, x, y, start, events, spawn_segment):
    """Sum motion across legs, using the completed route's direction for each leg."""
    if start < times[0]:
        times, x, y = np.r_[start, times], np.r_[x[0], x], np.r_[y[0], y]
    final = events[-1]
    if times[-1] < final["time"]:
        times = np.r_[times, final["time"]]
        x, y = np.r_[x, final["ballX"]], np.r_[y, final["ballY"]]
    totals = Counter()
    parent = spawn_segment
    for event in events:
        chosen = event["holeUsed"]
        totals.update(motion_durations(times, x, y, start, event["time"], np.sign(chosen - parent)))
        start, parent = event["time"], chosen
    return dict(totals)


def switch_scores(result, costs, parent, chosen):
    if result["classification"] != "switch":
        return {}
    initial = result["initial_hole"]
    saved = costs[initial] - costs[chosen]
    return {
        "segments_saved": saved,
        "immediate_segments_saved": abs(parent - initial) - abs(parent - chosen),
        "switch_outcome": "improved" if saved > 0 else "worsened" if saved < 0 else "tied",
    }


def planning_demand(design):
    """Classify a maze using predicted route sets before observing any choices."""
    if design["n_paths"] == 1:
        return "forced"
    optimal = {tuple(path) for path in design["optimal_paths"]}
    one_step = {tuple(path) for path in design["horizon_predictions"]["1"]}
    two_steps = {tuple(path) for path in design["horizon_predictions"]["2"]}
    if one_step <= optimal:
        return "one_step"
    if one_step & optimal:
        return "tie_dependent"
    if two_steps <= optimal:
        return "two_steps"
    if two_steps & optimal:
        return "tie_dependent"
    return "three_steps"


def nearest_clearance_x(x, hole_left, segment_width, ball_radius):
    """Nearest point in the hole's ball-center clearance interval."""
    return min(max(x, hole_left + ball_radius), hole_left + segment_width - ball_radius)


def clearance_distance_px(x, hole_left, segment_width, ball_radius):
    return abs(x - nearest_clearance_x(x, hole_left, segment_width, ball_radius))


def minimum_route_distance_px(spawn_x, route, origin, segment_width, ball_radius):
    """Minimize horizontal distance through the chosen holes in level order."""
    distance = 0.0
    x = spawn_x
    for hole in route:
        # Moving farther into an opening can save at most that same distance
        # on the continuation, so its nearest clear point suffices.
        next_x = nearest_clearance_x(x, origin + hole * segment_width, segment_width, ball_radius)
        distance += abs(next_x - x)
        x = next_x
    return distance


def analyze_block(session, block, geometry, *, ball_radius, max_speed_px_ms):
    config = block["block_config"]
    design = config["design"]
    trial_id = design["trial_id"]
    context = f"{session} test {trial_id}"
    trial_events = [trial["events"] for trial in block["trials"]]
    check(len(trial_events) == len(config["levels"]) == block["last_trial_completed"]
          and all(len(events) == 1 for events in trial_events), f"{context}: incomplete route")
    events = [events[0] for events in trial_events]
    route = tuple(event["holeUsed"] for event in events)
    start = block["start_time"]
    onset = block["first_movement"]["time"]
    passes = [event["time"] for event in events]
    pauses = block["pause_times"]
    check(pauses["ends"] == [start] and not pauses["starts"], f"{context}: unexpected pause")
    check(start <= onset < passes[0] and all(a < b for a, b in zip(passes, passes[1:])),
          f"{context}: pass or movement timing")
    frames = block["game_states"]
    times, positions = np.asarray(frames["time"]), np.asarray(frames["ball_x"])
    vertical_positions = np.asarray(frames["ball_y"])
    check(len(times) == len(positions) == len(vertical_positions) and np.all(np.diff(times) >= 0)
          and times[0] >= start and times[-1] >= passes[-1] - 20
          and np.all(np.isfinite(positions)) and np.all(np.isfinite(vertical_positions)),
          f"{context}: invalid frame coverage")
    inputs = block["user_inputs"]
    first_input = next(t for t, direction in zip(inputs["time"], inputs["input"], strict=True)
                       if direction in (-1, 1) and start <= t < passes[0])
    changed_frame = np.flatnonzero(np.abs(np.diff(positions)) > 1e-6)[0] + 1
    direction = "right" if positions[changed_frame] > positions[changed_frame - 1] else "left"
    check(first_input <= onset <= times[changed_frame]
          and block["first_movement"]["direction"] == direction, f"{context}: onset mismatch")

    annotated_costs = {tuple(path["holes"]): path["cost"] for path in design["paths"]}
    route_cost = sum(abs(a - b) for a, b in zip(route, route[1:]))
    legal_route = route in annotated_costs
    if legal_route:
        check(route_cost == annotated_costs[route], f"{context}: observed cost mismatch")
    origin, segment_width = geometry
    min_route_distance = minimum_route_distance_px(
        positions[0], route, origin, segment_width, ball_radius,
    ) if legal_route else None
    optimal = route in map(tuple, design["optimal_paths"])
    regret = route_cost - design["optimal_cost"] if legal_route else None
    block_row = {
        "session": session, "trial_id": trial_id, "packet": design["packet_index"],
        "packet_group": design["packet_index"] // 10 + 1,
        "structure": design["structure"], "condition": design["condition"],
        "planning_demand": planning_demand(design),
        "n_paths": design["n_paths"], "spawn_offset": design["spawn_offset_segments"],
        "entry_direction": design["intended_entry_direction"], "first_direction": direction,
        "rt_ms": onset - start, "first_input_ms": first_input - start,
        "active_ms": passes[-1] - start, "post_onset_ms": passes[-1] - onset,
        "route": "-".join(map(str, route)), "route_cost": route_cost, "optimal": optimal,
        "route_regret": regret, "legal_route": legal_route,
        "min_route_distance_px": min_route_distance,
        "min_route_travel_ms": min_route_distance / max_speed_px_ms if legal_route else None,
    }
    if legal_route:
        block_row.update(whole_trial_motion(times, positions, vertical_positions, start, events,
                                            route[0] + design["spawn_offset_segments"]))
    for horizon in (1, 2, 3):
        block_row[f"route_matches_h{horizon}"] = list(route) in design["horizon_predictions"][str(horizon)]

    states = {(state["level_index"], state["parent"]): state["horizons"]
              for state in design["horizon_states"]}
    decisions, segments, example_traces = [], [], []
    for level, event in enumerate(events):
        prev_time = passes[level - 1] if level else start
        touch = event.get("timeBallFirstTouched")
        if event["ballTouched"]:
            # A new platform can be touched just before the previous pass is logged.
            check(touch is not None and start <= touch <= passes[level],
                  f"{context}: platform contact outside block/pass")
        segment = {
            **{key: block_row[key] for key in ("session", "trial_id", "structure",
                                               "condition", "n_paths", "packet_group")},
            "level": level + 1, "pass_interval_ms": passes[level] - prev_time,
            "contact_to_pass_ms": passes[level] - touch if event["ballTouched"] else None,
        }
        segments.append(segment)
        if len(config["levels"][level]) != 2:
            continue
        parent, chosen = route[level - 1], route[level]
        horizons = states[level, parent]
        costs = {int(hole): cost for hole, cost in horizons["3"]["action_excess_cost"].items()}
        reachable = sorted(costs)
        check(len(reachable) in (1, 2), f"{context}: unexpected number of options")
        remaining_costs = {hole: min(
            sum(abs(a - b) for a, b in zip(path[level - 1:], path[level:]))
            for path in annotated_costs if path[level - 1:level + 1] == (parent, hole)
        ) for hole in reachable}
        check({hole: value - min(remaining_costs.values())
               for hole, value in remaining_costs.items()} == costs,
              f"{context}: state cost differs from route enumeration")
        needed = {key: segment[key] for key in segment if key != "level"}
        row = {
            **needed, "decision": level, "parent": parent, "chosen": chosen,
            "reachable": len(reachable), "options": "|".join(map(str, reachable)),
            "option_excess_costs": json.dumps(costs),
            "state_regret": costs.get(chosen), "state_optimal": costs.get(chosen) == 0,
            "switch_eligible": legal_route and len(reachable) == 2 and reachable[0] < parent < reachable[1],
        }
        if legal_route and len(reachable) == 2 and level == 2:
            route_direction = np.sign(chosen - parent)
            for window, window_start in (("pass", prev_time),
                                         ("contact", touch if event["ballTouched"] else None)):
                if window_start is not None:
                    durations = motion_durations(times, positions, vertical_positions, window_start,
                                                 passes[level], route_direction)
                    row.update({f"{window}_{name}": value for name, value in durations.items()})
            hole_left = origin + chosen * segment_width
            distance = clearance_distance_px(
                events[level - 1]["ballX"], hole_left, segment_width, ball_radius,
            )
            row["pass_min_travel_ms"] = distance / max_speed_px_ms
            row["pass_beyond_travel_ms"] = row["pass_interval_ms"] - row["pass_min_travel_ms"]
            row.update(contact_min_travel_ms=None, contact_beyond_travel_ms=None)
            if event["ballTouched"]:
                # Frames log position before the physics update. The next frame
                # captures the position after the update that registered contact.
                frame = times.searchsorted(touch, side="right")
                if frame < len(times) and times[frame] <= passes[level]:
                    distance = clearance_distance_px(
                        positions[frame], hole_left, segment_width, ball_radius,
                    )
                    row["contact_min_travel_ms"] = distance / max_speed_px_ms
                    row["contact_beyond_travel_ms"] = (
                        row["contact_to_pass_ms"] - row["contact_min_travel_ms"]
                    )
        if design["structure"] == "1-2-2-1" and level == 1:
            row["d2_options_initial_branch_left"] = len(states[2, reachable[0]]["3"]["action_excess_cost"])
            row["d2_options_initial_branch_right"] = len(states[2, reachable[-1]]["3"]["action_excess_cost"])
        for h in (1, 2, 3):
            preferred = horizons[str(h)]["preferred_holes"]
            row[f"h{h}_preferred"] = "|".join(map(str, sorted(preferred)))
            row[f"h{h}_match"] = chosen in preferred
        for shorter, longer in HORIZON_PAIRS:
            a = set(horizons[str(shorter)]["preferred_holes"])
            b = set(horizons[str(longer)]["preferred_holes"])
            outcome = "excluded"
            if legal_route:
                if len(reachable) == 1:
                    outcome = "forced"
                elif len(a) != 1 or len(b) != 1:
                    outcome = "tie"
                elif a == b:
                    outcome = "same"
                else:
                    outcome = "longer" if chosen in b else "shorter"
            row[f"h{shorter}_vs_h{longer}"] = outcome

        if row["switch_eligible"]:
            trace_t, trace_x = trace_for_level(times, positions, events[level-1], event,
                                                origin, segment_width)
            centers = {h: h + 0.5 for h in reachable}
            result = detect_switch(trace_t, trace_x, centers, chosen)
            strict = detect_switch(trace_t, trace_x, centers, chosen, 0.5, 100)
            row.update(result)
            row.update(switch_scores(result, costs, parent, chosen))
            row.update({f"strict_{key}": value for key, value in
                        (strict | switch_scores(strict, costs, parent, chosen)).items()})
            if level == 1 and design["structure"] == "1-2-2-1":
                for prefix, detected in [("", result), ("strict_", strict)]:
                    if detected["classification"] == "switch":
                        initial_n = len(states[2, detected["initial_hole"]]["3"]["action_excess_cost"])
                        chosen_n = len(states[2, chosen]["3"]["action_excess_cost"])
                        row[f"{prefix}d2_options_change"] = chosen_n - initial_n
            example_traces.append((row, trace_t, trace_x, centers))
        else:
            row.update(classification="ineligible", strict_classification="ineligible")
        decisions.append(row)

    if legal_route:
        check(sum(row["state_regret"] for row in decisions) == regret,
              f"{context}: state regrets do not sum to route regret")
    if len(decisions) == 2:
        d1, d2 = decisions
        block_row.update(d1_regret=d1["state_regret"], d2_regret=d2["state_regret"],
                         d2_parent=d2["parent"], d2_reachable=d2["reachable"],
                         d2_optimal=d2["state_optimal"])
        d1["subsequent_d2_optimal"] = d2["state_optimal"]
        d2["d1_regret"] = d1["state_regret"]
        d2["d1_branch"] = "left" if d1["chosen"] < d1["parent"] else "right"
        block_row["d1_branch"] = d2["d1_branch"]
        if d1["classification"] == "switch":
            block_row["d1_switch_outcome"] = d1["switch_outcome"]
    return block_row, decisions, segments, example_traces


def load_sessions():
    blocks, decisions, segments, traces, configs = [], [], [], [], {}
    for session, filename in SOURCES.items():
        data = json.loads((ROOT / "data/emu" / filename).read_bytes())
        test = [block for block in data["blocks"] if block["block_config"].get("phase") == "test"]
        ordered_ids = [block["block_config"]["design"]["trial_id"] for block in test]
        check(ordered_ids == list(range(600)), f"{session}: missing, repeated or out-of-order test IDs")
        configs[session] = [block["block_config"] for block in test]
        design = [config["design"] for config in configs[session]]
        check(Counter(d["packet_index"] for d in design) == {i: 12 for i in range(50)},
              f"{session}: invalid packet counts")
        for packet in range(50):
            check(Counter(d["n_paths"] for d in design if d["packet_index"] == packet)
                  == {1: 4, 2: 4, 3: 2, 4: 2}, f"{session}: packet {packet} path counts")
        check(Counter(d["structure"] for d in design) == {name: 200 for name in CONDITIONS},
              f"{session}: invalid structures")
        info = data["gameInfo"]
        params = data["params"]
        max_speed_px_ms = info["ballAccel"] * params["maxBallAccelScale"] * params["FPS"] / 1000
        check(np.isfinite(max_speed_px_ms) and max_speed_px_ms > 0,
              f"{session}: invalid horizontal speed")
        for block in test:
            d = block["block_config"]["design"]
            check(d["design_version"] == "interleaved_v8", f"{session}: unexpected design version")
            geometry = (info["levelStartX"], info["levelWidth"] / d["n_segments"])
            check(0 < 2 * info["ballRadius"] < geometry[1], f"{session}: invalid hole clearance")
            b, ds, ss, ts = analyze_block(session, block, geometry, ball_radius=info["ballRadius"],
                                          max_speed_px_ms=max_speed_px_ms)
            blocks.append(b)
            decisions.extend(ds)
            segments.extend(ss)
            traces.extend(ts)
    check(configs["0180"] == configs["0189"], "YGE session design or order differs")
    return pd.DataFrame(blocks), pd.DataFrame(decisions), pd.DataFrame(segments), traces


def grouped(df, keys, summarize):
    return pd.DataFrame([
        dict(zip(keys, values, strict=True)) | summarize(rows)
        for values, rows in df.groupby(keys, sort=True, dropna=False)
    ])


def timing(values, name):
    q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
    return {f"{name}_n": values.count(), f"{name}_q1": q1, f"{name}_median": median,
            f"{name}_q3": q3}


def summarize_blocks(rows):
    valid = rows[rows.legal_route]
    return {
        "n": len(rows), "legal_n": len(valid), "optimal_n": valid.optimal.sum(),
        "mean_regret": valid.route_regret.mean(),
        **{f"matches_h{h}_n": valid[f"route_matches_h{h}"].sum() for h in (1, 2, 3)},
        **timing(rows.rt_ms, "rt_ms"), **timing(rows.active_ms, "active_ms"),
        **timing(rows.post_onset_ms, "post_onset_ms"),
    }


def reaction_contrasts(blocks):
    contrasts = []
    for session, session_rows in blocks.groupby("session"):
        one_step = session_rows[session_rows.spawn_offset.abs() == 1]
        samples = {"all": session_rows, "one_segment_left": one_step[one_step.entry_direction == "left"],
                   "one_segment_right": one_step[one_step.entry_direction == "right"]}
        for sample, rows in samples.items():
            for structure, conditions in CONDITIONS.items():
                if structure == "1-1-1":
                    continue
                subset = rows[rows.structure == structure]
                comparisons = [(c, conditions[0], subset.condition) for c in conditions[1:]]
                if structure == "1-2-2-1":
                    comparisons.append((4, 3, subset.n_paths))
                for condition, reference, labels in comparisons:
                    a = subset.loc[labels == condition, "rt_ms"]
                    b = subset.loc[labels == reference, "rt_ms"]
                    contrasts.append({"session": session, "sample": sample, "structure": structure,
                                      "group": condition, "reference": reference, "n": len(a),
                                      "reference_n": len(b), "median_ms": a.median(),
                                      "reference_median_ms": b.median(),
                                      "median_difference_ms": a.median() - b.median()})
    return pd.DataFrame(contrasts)


def planning_rt_summary(blocks):
    one_segment = blocks[blocks.spawn_offset.abs().eq(1)]
    samples = {
        "all": blocks,
        "one_segment_left": one_segment[one_segment.entry_direction.eq("left")],
        "one_segment_right": one_segment[one_segment.entry_direction.eq("right")],
    }
    return pd.concat([
        grouped(
            pd.concat([rows.assign(n_paths="all"), rows.assign(n_paths=rows.n_paths.astype(str))]),
            ["session", "structure", "planning_demand", "n_paths"],
            lambda group: timing(group.rt_ms, "rt_ms"),
        ).assign(sample=sample)
        for sample, rows in samples.items()
    ], ignore_index=True)


def summarize_decisions(rows):
    return {
        "n": len(rows), "forced_n": (rows.reachable == 1).sum(),
        "state_optimal_n": rows.state_optimal.sum(),
        "state_cost_eligible_n": rows.state_regret.count(),
        "mean_state_regret": rows.state_regret.mean(),
        **timing(rows.pass_interval_ms, "pass_interval_ms"),
        **timing(rows.contact_to_pass_ms, "contact_to_pass_ms"),
    }


def summarize_switches(rows):
    eligible = rows[rows.switch_eligible]
    primary = eligible[eligible.classification == "switch"]
    strict = eligible[eligible.strict_classification == "switch"]
    outside = primary[primary.entered_initial_span.eq(False)]
    summary = {
        "states_n": len(rows), "eligible_n": len(eligible),
        "direct_n": (eligible.classification == "direct").sum(),
        "correction_n": (eligible.classification == "correction").sum(),
        "unclassified_n": (eligible.classification == "unclassified").sum(),
        "unconfirmed_alternative_n": (eligible.classification == "unconfirmed_alternative").sum(),
    }
    for prefix, sample, column_prefix in [("", primary, ""), ("strict_", strict, "strict_"),
                                           ("outside_initial_span_", outside, "")]:
        outcome = sample[f"{column_prefix}switch_outcome"]
        improved = outcome == "improved"
        changed = sample[f"{column_prefix}d2_options_change"]
        summary.update({
            f"{prefix}switch_n": len(sample),
            **{f"{prefix}{value}_n": (outcome == value).sum()
               for value in ("improved", "worsened", "tied")},
            f"{prefix}median_segments_saved_if_improved":
                sample.loc[improved, f"{column_prefix}segments_saved"].median(),
            f"{prefix}immediate_shorter_n": (sample[f"{column_prefix}immediate_segments_saved"] > 0).sum(),
            f"{prefix}d2_opened_n": (changed > 0).sum(),
            f"{prefix}d2_closed_n": (changed < 0).sum(),
        })
    return summary


def paired_tables(blocks, decisions):
    a, b = [blocks[blocks.session == s].set_index("trial_id") for s in SOURCES]
    pairs = a.join(b, lsuffix="_0180", rsuffix="_0189", validate="one_to_one")
    table = pairs[["structure_0180", "condition_0180", "n_paths_0180"]].copy()
    table.columns = ["structure", "condition", "n_paths"]
    table["rt_change_ms"] = pairs.rt_ms_0189 - pairs.rt_ms_0180
    table["route_same"] = pairs.route_0180 == pairs.route_0189
    table["optimal_0180"] = pairs.optimal_0180
    table["optimal_0189"] = pairs.optimal_0189
    a, b = [decisions[decisions.session == s].set_index(["trial_id", "decision"]) for s in SOURCES]
    decision_pairs = a.join(b, lsuffix="_0180", rsuffix="_0189", validate="one_to_one")
    for level in (1, 2):
        d = decision_pairs.xs(level, level="decision")
        both_choice = (d.reachable_0180 == 2) & (d.reachable_0189 == 2)
        same_parent = d.parent_0180 == d.parent_0189
        table[f"d{level}_choice_same"] = (d.chosen_0180 == d.chosen_0189).where(both_choice & same_parent)
        if level == 2:
            table["d2_parent_differs"] = ~same_parent
    return table.reset_index()


def write_tables(out, blocks, decisions, segments):
    block_keys = ["session", "structure", "condition"]
    state_keys = block_keys + ["decision"]
    blocks.to_csv(out / "blocks.csv", index=False)
    decisions.to_csv(out / "decisions.csv", index=False)
    segments.to_csv(out / "level_timing.csv", index=False)
    grouped(blocks, block_keys, summarize_blocks).to_csv(out / "conditions.csv", index=False)
    grouped(blocks, ["session", "structure", "n_paths"], summarize_blocks).to_csv(
        out / "route_counts.csv", index=False)
    reaction_contrasts(blocks).to_csv(out / "reaction_time_contrasts.csv", index=False)
    planning_rt_summary(blocks).to_csv(out / "planning_reaction_time.csv", index=False)
    grouped(blocks, ["session", "structure", "packet_group"], summarize_blocks).to_csv(
        out / "packet_groups.csv", index=False)
    grouped(segments, block_keys + ["level"], lambda rows: {
        **timing(rows.pass_interval_ms, "pass_interval_ms"),
        **timing(rows.contact_to_pass_ms, "contact_to_pass_ms"),
    }).to_csv(out / "timing_by_level.csv", index=False)
    grouped(decisions, state_keys + ["reachable"], summarize_decisions).to_csv(
        out / "timing_by_decision.csv", index=False)
    multi = decisions[decisions.structure == "1-2-2-1"]
    grouped(multi[multi.decision == 2], ["session", "n_paths", "condition", "d1_branch",
                                       "reachable"], summarize_decisions).to_csv(
        out / "d2_by_branch.csv", index=False)
    grouped(multi[multi.decision == 2].assign(d1_costly=lambda df: df.d1_regret.gt(0)),
            ["session", "n_paths", "d1_costly", "reachable"], summarize_decisions).to_csv(
        out / "d2_after_d1.csv", index=False)

    horizon_cols = [f"h{i}_vs_h{j}" for i, j in HORIZON_PAIRS]
    statuses = decisions.melt(id_vars=state_keys + ["n_paths"], value_vars=horizon_cols,
                             var_name="comparison", value_name="outcome")
    horizon = statuses.groupby(state_keys + ["n_paths", "comparison", "outcome"]).size().unstack(
        fill_value=0).reindex(columns=["shorter", "longer", "tie", "same", "forced", "excluded"],
                              fill_value=0)
    horizon["eligible"] = horizon.shorter + horizon.longer
    horizon["longer_rate"] = horizon.longer / horizon.eligible.where(horizon.eligible > 0)
    horizon.to_csv(out / "horizon_choices.csv")
    grouped(decisions, state_keys + ["n_paths"], summarize_switches).to_csv(
        out / "switches_by_condition.csv", index=False)
    grouped(decisions, ["session", "structure", "decision"], summarize_switches).to_csv(
        out / "switches_by_decision.csv", index=False)

    pairs = paired_tables(blocks, decisions)
    pairs.to_csv(out / "paired_blocks.csv", index=False)
    grouped(pairs, ["structure", "condition", "n_paths"], lambda rows: {
        "n": len(rows), "same_route_n": rows.route_same.sum(),
        "optimal_0180_n": rows.optimal_0180.sum(), "optimal_0189_n": rows.optimal_0189.sum(),
        "d1_comparable_n": rows.d1_choice_same.count(), "d1_same_n": rows.d1_choice_same.sum(),
        "d2_comparable_n": rows.d2_choice_same.count(), "d2_same_n": rows.d2_choice_same.sum(),
        "d2_parent_differs_n": rows.d2_parent_differs.sum(), **timing(rows.rt_change_ms, "rt_change_ms"),
    }).to_csv(out / "repeatability.csv", index=False)


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_planning_reaction_time(out, blocks):
    fig, axes = plt.subplots(
        1, 2, sharey=True, figsize=(11, 4.4), width_ratios=(1, 1.85), layout="constrained",
    )
    for ax, structure in zip(axes, ("1-2-1", "1-2-2-1"), strict=True):
        rows = blocks[blocks.structure.eq(structure)]
        stats = grouped(rows, ["planning_demand"], lambda g: timing(g.rt_ms, "rt_ms"))
        categories = [name for name in PLANNING_DEMAND_LABELS if name in set(stats.planning_demand)]
        stats = stats.set_index("planning_demand").loc[categories]
        positions = np.arange(len(categories))
        labels = [f"{PLANNING_DEMAND_LABELS[name]}\nn = {stats.loc[name, 'rt_ms_n']}"
                  for name in categories]
        errors = [stats.rt_ms_median - stats.rt_ms_q1, stats.rt_ms_q3 - stats.rt_ms_median]
        ax.errorbar(positions, stats.rt_ms_median, yerr=errors, fmt="o",
                    color=POOLED_COLOR, capsize=4, markersize=6)
        ax.set(title=structure, xticks=positions, xticklabels=labels, xlim=(-0.5, len(categories) - 0.5))
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Time from unpause to first movement (ms)")
    fig.suptitle("Block-start reaction time by planning required for the shortest route", fontsize=14)
    save(fig, out, "reaction_time")


def plot_results(out, blocks, decisions, traces):
    conditions = [label for group in CONDITIONS.values() for label in group]
    titles = [c.replace("_", "/") for c in conditions]
    x_cond = np.arange(len(conditions))
    plot_planning_reaction_time(out, blocks)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    rows = blocks[blocks.legal_route]
    rates = rows.groupby("condition").optimal.mean()
    axes[0].bar(x_cond[1:], 100 * rates.reindex(conditions[1:]), color=POOLED_COLOR)
    states = decisions[decisions.structure.eq("1-2-2-1")]
    comparisons = [(1, "h1_vs_h2"), (1, "h1_vs_h3"), (1, "h2_vs_h3"), (2, "h1_vs_h2")]
    for i, (level, col) in enumerate(comparisons):
        outcomes = states.loc[states.decision.eq(level), col]
        n = outcomes.isin(["shorter", "longer"]).sum()
        rate = 100 * outcomes.eq("longer").sum() / n
        axes[1].bar(i, rate, color=POOLED_COLOR)
        axes[1].text(i, rate + 2, f"n = {n}", ha="center", color=POOLED_COLOR, fontsize=8)
    axes[0].set(title="Minimum-distance routes", ylabel="Routes (%)", ylim=(0, 105),
                xticks=x_cond[1:], xticklabels=titles[1:])
    axes[0].tick_params(axis="x", rotation=28)
    axes[1].set(title="1-2-2-1 choices when horizons disagree", ylabel="Longer-horizon choice (%)",
                ylim=(0, 110), xticks=range(4),
                xticklabels=["D1\n1 vs 2", "D1\n1 vs 3", "D1\n2 vs 3", "D2\n1 vs 2"])
    axes[1].axhline(50, color="0.7", linewidth=0.8, zorder=0)
    save(fig, out, "planning_choices")

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), layout="constrained", sharex=True)
    for ax in axes[0, 1:]:
        ax.sharey(axes[0, 0])
        ax.tick_params(labelleft=False)
    for col, (structure, name) in enumerate(zip(CONDITIONS, ["Forced", "One decision", "Two decisions"])):
        sample = blocks[blocks.structure.eq(structure)]
        stats = sample.groupby("packet_group")
        if structure == "1-1-1":
            axes[0, col].plot(stats.rt_ms.median(), marker="o", color=POOLED_COLOR)
            axes[1, col].plot(stats.active_ms.median(), marker="o", color=POOLED_COLOR)
        else:
            one_step = sample[sample.planning_demand.eq("one_step")]
            longer = sample[sample.planning_demand.isin(["two_steps", "three_steps"])]
            axes[0, col].plot(one_step.groupby("packet_group").rt_ms.median(),
                             marker="o", color=POOLED_COLOR, label="One step")
            axes[0, col].plot(longer.groupby("packet_group").rt_ms.median(),
                             marker="s", linestyle="--", color="#b95028", label="Two or more steps")
            rate = sample[sample.legal_route].groupby("packet_group").optimal.mean()
            axes[1, col].plot(rate * 100, marker="o", color=POOLED_COLOR)
        axes[0, col].set(title=name)
        axes[1, col].set(xlabel="Consecutive groups of 10 packets", xticks=range(1, 6))
    axes[0, 0].set_ylabel("Median reaction time (ms)")
    axes[1, 0].set_ylabel("Median active duration (ms)")
    for ax in axes[1, 1:]:
        ax.set(ylabel="Optimal routes (%)", ylim=(0, 105))
    fig.legend(*axes[0, 1].get_legend_handles_labels(), loc="outside lower center",
               ncols=2, frameon=False)
    save(fig, out, "packet_trends")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    stats = grouped(decisions, ["structure", "decision"], summarize_switches)
    stats["label"] = [f"{k}\nD{d}" for k, d in zip(stats.structure, stats.decision, strict=True)]
    x = np.arange(len(stats))
    rate = 100 * stats.switch_n / stats.eligible_n
    axes[0].bar(x, rate, color=POOLED_COLOR)
    for i, (value, n, total) in enumerate(zip(rate, stats.switch_n, stats.eligible_n, strict=True)):
        axes[0].text(i, value + 0.1, f"{n}/{total}", ha="center", fontsize=8)
    axes[0].set(title="Sustained switches", ylabel="Eligible decisions (%)")
    bottom = np.zeros(len(stats))
    for label, color in [("improved", "#216c79"), ("tied", "#a2a8ad"), ("worsened", "#b95028")]:
        count = stats[f"{label}_n"].to_numpy()
        axes[1].bar(x, count, bottom=bottom, label=label.title(), color=color)
        bottom += count
    axes[1].set(title="Remaining travel cost after switching", ylabel="Switches")
    axes[1].legend()
    for ax in axes:
        ax.set(xticks=x, xticklabels=stats.label)
    save(fig, out, "switch_outcomes")

    plot_matched_trajectories(out, traces)


def plot_matched_trajectories(out, traces):
    categories = ("direct", "improved", "worsened", "correction")
    matches = {}
    for row, times, position, centers in traces:
        category = row.get("switch_outcome", row["classification"])
        if row["structure"] == "1-2-2-1" and category in categories:
            key = (category, row["trial_id"], row["decision"], row["parent"], row["chosen"])
            matches.setdefault(key, {})[row["session"]] = (row, times, position, centers)

    examples = {}
    for key, runs in matches.items():
        if runs.keys() == SOURCES.keys():
            examples.setdefault(key[0], runs)
    if not examples:
        return
    colors = {"0180": "#216c79", "0189": "#b95028"}
    categories = [category for category in categories if category in examples]
    fig, axes = plt.subplots(1, len(categories), figsize=(3.7 * len(categories), 4.1),
                             layout="constrained", squeeze=False)
    for ax, category in zip(axes[0], categories, strict=True):
        row, _, _, centers = examples[category]["0180"]
        for hole, center in centers.items():
            ax.axhspan(center - 0.5, center + 0.5, alpha=0.14,
                       color=POOLED_COLOR if hole == row["chosen"] else "#787f87")
        for session, color in colors.items():
            state, times, position, _ = examples[category][session]
            ax.plot(times, position, color=color, label=f"Run {session}", alpha=0.9)
            if category in {"improved", "worsened"}:
                ax.axvline(state["switch_ms"], linestyle="--", color=color, linewidth=1)
        ax.set(title=f"{category.title()} · maze {row['trial_id']} · D{row['decision']}",
               xlabel="Time since previous pass (ms)")
    axes[0, 0].set_ylabel("Horizontal position (segments)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
               ncols=2, frameon=False)
    save(fig, out, "example_trajectories")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "analysis/emu_behavior_outputs")
    args = parser.parse_args()
    blocks, decisions, segments, traces = load_sessions()
    args.output.mkdir(parents=True, exist_ok=True)
    write_tables(args.output, blocks, decisions, segments)
    plot_results(args.output, blocks, decisions, traces)
    print(f"Analyzed {len(blocks)} blocks, {len(decisions)} choice states, and {len(segments)} levels.")
    print(args.output)


if __name__ == "__main__":
    main()
