"""Summarize YGE timing by completed route and by local horizon agreement."""

import numpy as np
import pandas as pd

from emu_behavior import POOLED_COLOR, check, save, timing
import matplotlib.pyplot as plt


KEYS = ["session", "trial_id"]
LAYOUTS = {1: "1-1-1", 2: "1-2-1", 3: "1-2-2-1", 4: "1-2-2-1"}
COMPARISONS = {(1, 3): "nearest_vs_full", (2, 3): "two_step_vs_full"}
RELATIONS = ["agreement", "disagreement", "tie"]
ROUTE_QUALITIES = ["shortest", "longer"]
MOVEMENT_TIMES = ["pass_interval_ms", "contact_to_pass_ms"]
ADJUSTED_TIMES = ["pass_beyond_travel_ms", "contact_beyond_travel_ms"]
STRICT_CHOICES = ["nearest", "shortest_remaining"]
D2_LABELS = ["Agree", "Disagree", "Tie", "Greedy", "Planning"]
MOTION_STATES = ["stationary_ms", "no_horizontal_ms", "opposite_ms"]
MOTION_TIMES = [f"{window}_{measure}" for window in ("pass", "contact") for measure in MOTION_STATES]
MOTION_BAR_METRICS = ["pass_interval_ms", "pass_min_travel_ms", *(f"pass_{k}" for k in MOTION_STATES)]
D2_TIMES = MOVEMENT_TIMES + ADJUSTED_TIMES + MOTION_TIMES + ["pass_min_travel_ms"]


def compare_horizons(choices, designs):
    """Check local predictions against route costs and label observed decisions."""
    rows = []
    for choice in choices.itertuples(index=False):
        key = choice.session, choice.trial_id
        decision = choice.decision
        design = designs[key]
        observed = tuple(map(int, choice.route.split("-")))
        prefix = observed[:decision]
        context = f"{key} D{decision}"
        check(prefix[-1] == choice.parent and observed[decision] == choice.chosen,
              f"{context}: decision differs from the observed route")
        continuations = [path["holes"] for path in design["paths"]
                         if tuple(path["holes"][:decision]) == prefix]
        options = {int(hole) for hole in choice.options.split("|")}
        check(len(options) == choice.reachable == 2
              and options == {path[decision] for path in continuations}
              and choice.chosen in options, f"{context}: invalid choice options")
        state = next(s for s in design["horizon_states"]
                     if (s["level_index"], s["parent"]) == (decision, choice.parent))
        preferred = {}
        for horizon in (1, 2, 3):
            costs = {hole: min(
                sum(abs(a - b) for a, b in zip(path[decision - 1:decision + horizon - 1],
                                                path[decision:decision + horizon]))
                for path in continuations if path[decision] == hole
            ) for hole in options}
            best = min(costs.values())
            preferred[horizon] = {hole for hole, cost in costs.items() if cost == best}
            stored = set(state["horizons"][str(horizon)]["preferred_holes"])
            logged = {int(hole) for hole in getattr(choice, f"h{horizon}_preferred").split("|")}
            check(preferred[horizon] == stored == logged,
                  f"{context}: horizon {horizon} recommendation mismatch")
            if decision == 1:
                predicted = {path[decision] for path in design["horizon_predictions"][str(horizon)]}
                check(stored == predicted, f"{context}: first-choice route prediction mismatch")

        for (shorter, longer), comparison in COMPARISONS.items():
            if shorter == 2 and (decision != 1 or choice.structure != "1-2-2-1"):
                continue
            a, b = preferred[shorter], preferred[longer]
            picked = None
            if len(a) > 1 or len(b) > 1:
                relation, label = "tie", "tie"
            elif a == b:
                relation, label = "agreement", "same"
            else:
                relation = "disagreement"
                label = "longer" if choice.chosen in b else "shorter"
                if decision == 2:
                    picked = "shortest_remaining" if label == "longer" else "nearest"
            check(label == getattr(choice, f"h{shorter}_vs_h{longer}"),
                  f"{context}: {comparison} classification mismatch")
            rows.append({
                "session": choice.session, "trial_id": choice.trial_id,
                "decision": decision, "comparison": comparison,
                "recommendation_relation": relation, "chosen_recommendation": picked,
                **{metric: getattr(choice, metric) for metric in D2_TIMES},
            })
    return pd.DataFrame(rows)


def sample_rows(rows):
    one_segment = rows[rows.spawn_offset.abs().eq(1)]
    return pd.concat([
        rows.assign(sample="all"),
        one_segment.assign(sample="one_segment_" + one_segment.entry_direction),
    ], ignore_index=True)


def group_timing(rows, analysis, keys, metrics, include_excess=False):
    result = []
    for values, group in rows.groupby(keys, sort=True, dropna=False):
        for metric in metrics:
            stats = timing(group[metric], "timed")
            row = dict(zip(keys, values, strict=True)) | {
                "analysis": analysis, "metric": metric, "n": len(group),
                "timed_n": stats["timed_n"], "q1_ms": stats["timed_q1"],
                "median_ms": stats["timed_median"], "q3_ms": stats["timed_q3"],
            }
            if include_excess:
                row.update(excess_segments_min=group.route_regret.min(),
                           excess_segments_mean=group.route_regret.mean(),
                           excess_segments_max=group.route_regret.max())
            if metric in MOTION_TIMES or metric in MOTION_BAR_METRICS:
                row["total_ms"] = group[metric].sum(min_count=1)
            if metric in MOTION_TIMES:
                row["positive_n"] = group[metric].gt(0).sum()
            result.append(row)
    return pd.DataFrame(result)


def grouped_results(blocks, choices, ranks, designs, *, pool_runs=False):
    block_columns = KEYS + ["structure", "n_paths", "spawn_offset", "entry_direction", "rt_ms",
                            "route", "optimal"]
    ranked = ranks.merge(blocks[block_columns], on=KEYS + ["structure", "n_paths", "route"],
                         validate="one_to_one")
    check(len(ranked) == len(ranks) == blocks.legal_route.sum()
          and ranked.route_rank.eq(1).equals(ranked.optimal)
          and ranked.route_rank.eq(1).equals(ranked.route_regret.eq(0))
          and ranked.rt_ms.notna().all(), "Route ranks, optimality, or reaction times differ")
    ranked["route_quality"] = np.where(ranked.route_rank.eq(1), "shortest", "longer")
    local = compare_horizons(choices.merge(blocks[KEYS + ["route"]], on=KEYS,
                                          validate="many_to_one"), designs)
    local = sample_rows(local.merge(ranked.drop(columns="route"), on=KEYS, validate="many_to_one"))
    ranked = sample_rows(ranked)
    if pool_runs:
        local["session"] = "pooled"
        ranked["session"] = "pooled"
    first = local[local.decision.eq(1)]
    second = local[local.decision.eq(2)]
    keys = ["session", "sample", "structure", "n_paths"]
    choice_keys = ["decision", "comparison", "recommendation_relation"]
    result = pd.concat([
        group_timing(ranked, "route_rank", keys + ["route_rank", "route_quality"],
                     ["rt_ms"], include_excess=True),
        group_timing(ranked, "route_quality", keys + ["route_quality"],
                     ["rt_ms"], include_excess=True),
        group_timing(first, "first_choice", keys + choice_keys + ["route_quality"], ["rt_ms"]),
        group_timing(second, "second_choice", keys + choice_keys, D2_TIMES),
        group_timing(second[second.chosen_recommendation.notna()], "second_choice_conflict",
                     keys + choice_keys + ["chosen_recommendation"], D2_TIMES),
    ], ignore_index=True)
    result = result.astype({"route_rank": "Int64", "decision": "Int64", "positive_n": "Int64"})
    return result[["analysis", *keys, "route_rank", "route_quality", *choice_keys,
                   "chosen_recommendation", "metric", "n", "timed_n",
                   "median_ms", "q1_ms", "q3_ms",
                   "excess_segments_min", "excess_segments_mean", "excess_segments_max",
                   "total_ms", "positive_n"]]


def timing_points(ax, rows, categories, labels):
    stats = rows.set_index("category", verify_integrity=True).reindex(categories)
    for x, row in enumerate(stats.itertuples()):
        count = int(row.timed_n) if pd.notna(row.timed_n) else 0
        if count:
            ax.errorbar(x, row.median_ms,
                        yerr=[[row.median_ms - row.q1_ms], [row.q3_ms - row.median_ms]],
                        color=POOLED_COLOR, fmt="o", capsize=3, markersize=5)
        ax.annotate(f"n = {count}", (x, 0), xycoords=ax.get_xaxis_transform(),
                    xytext=(0, -6), textcoords="offset points",
                    ha="center", va="top", color=POOLED_COLOR, fontsize=8)
    ax.set(xticks=range(len(categories)), xticklabels=labels, xlim=(-0.5, len(categories) - 0.5))
    ax.tick_params(axis="x", pad=15)
    ax.grid(axis="y", alpha=0.25)


def plot_comparisons(out, summary):
    all_spawns = summary[summary["sample"].eq("all")]
    route = all_spawns[all_spawns.analysis.eq("route_quality")].assign(category=lambda r: r.route_quality)
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(10, 3.9), layout="constrained")
    for ax, n_paths in zip(axes, (2, 3, 4), strict=True):
        timing_points(ax, route[route.n_paths.eq(n_paths)], ROUTE_QUALITIES, ["Shortest", "Longer"])
        ax.set_title(f"{LAYOUTS[n_paths]} · {n_paths} routes")
    axes[0].set_ylabel("Unpause to first movement (ms)")
    axes[0].set_ylim(bottom=0.9 * route.q1_ms.min())
    save(fig, out, "reaction_time_by_route")

    first = all_spawns[all_spawns.analysis.eq("first_choice")].assign(
        category=lambda r: r.recommendation_relation + "_" + r.route_quality,
    )
    fig, axes = plt.subplots(2, 3, sharey=True, figsize=(14, 7), layout="constrained")
    categories = [f"{relation}_{quality}" for relation in RELATIONS for quality in ROUTE_QUALITIES]
    labels = [f"{relation.title()}\n{quality}" for relation in ("agree", "disagree", "tie")
              for quality in ROUTE_QUALITIES]
    for row, (comparison, title) in enumerate(zip(
        COMPARISONS.values(), ("Nearest vs. full route", "Two-step vs. full route"), strict=True,
    )):
        for col, n_paths in enumerate((2, 3, 4)):
            ax = axes[row, col]
            if row == 1 and n_paths == 2:
                ax.set_visible(False)
                continue
            subset = first[first.comparison.eq(comparison) & first.n_paths.eq(n_paths)]
            timing_points(ax, subset, categories, labels)
            ax.set_title(f"{LAYOUTS[n_paths]} · {n_paths} routes\n{title}")
    axes[0, 0].set_ylim(bottom=0)
    axes[1, 1].tick_params(labelleft=True)
    fig.supylabel("Unpause to first movement (ms)")
    save(fig, out, "reaction_time_by_first_choice")

    second = all_spawns[all_spawns.analysis.eq("second_choice")].assign(
        category=lambda r: r.recommendation_relation,
    )
    strict = all_spawns[all_spawns.analysis.eq("second_choice_conflict")].assign(
        category=lambda r: r.chosen_recommendation,
    )
    second = pd.concat([second, strict])
    window_labels = ("Previous pass to D2 pass (ms)", "Platform contact to D2 pass (ms)")
    plot_second_choice(out, second, dict(zip(MOVEMENT_TIMES, window_labels, strict=True)),
                       "movement_time_by_second_choice", "Second-choice movement timing")
    plot_second_choice(out, second, dict(zip(ADJUSTED_TIMES, window_labels, strict=True)),
                       "travel_adjusted_time_by_second_choice",
                       "Second-choice time beyond minimum horizontal travel", include_negative=True)
    plot_d2_motion_bars(out, second)


def plot_d2_motion_bars(out, second):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, 4.9), layout="constrained")
    categories = RELATIONS + STRICT_CHOICES
    for ax, n_paths in zip(axes, (3, 4), strict=True):
        rows = second[second.n_paths.eq(n_paths) & second.metric.isin(MOTION_BAR_METRICS)]
        totals = rows.pivot(index="category", columns="metric", values="total_ms").loc[categories]
        counts = rows.pivot(index="category", columns="metric", values="timed_n").loc[categories]
        n = counts["pass_interval_ms"]
        check(counts.eq(n, axis=0).all().all() and n.gt(0).all(),
              "D2 motion bars require the same timed decisions for every component")
        means = totals.div(n, axis=0).rename(columns={
            "pass_interval_ms": "elapsed_ms", "pass_min_travel_ms": "min_travel_ms",
            **{f"pass_{metric}": metric for metric in MOTION_STATES},
        })
        draw_motion_stack(ax, means, D2_LABELS, n)
        ax.set_title(f"{n_paths} reachable routes")
    axes[0].set_ylabel("Mean D1 pass to D2 pass time (ms)")
    fig.suptitle("D1-to-D2 movement time in 1-2-2-1 mazes")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncols=3, frameon=False)
    save(fig, out, "motion_durations_by_second_choice")


def draw_motion_stack(ax, means, labels, counts, *, extra_label="Additional motion in route direction"):
    stationary = means.stationary_ms
    vertical_only = means.no_horizontal_ms - stationary
    opposite = means.opposite_ms
    necessary = means.min_travel_ms
    additional = means.elapsed_ms - means.no_horizontal_ms - opposite - necessary
    components = [
        ("Stationary", stationary, "#536272"),
        ("Vertical only", vertical_only, "#bdcbd4"),
        ("Opposite direction", opposite, "#b95028"),
        (extra_label, additional, "#91c4c7"),
        ("Necessary horizontal travel", necessary, POOLED_COLOR),
    ]
    positions = np.arange(len(means))
    bottom = np.zeros(len(means))
    for label, values, color in components:
        check(values.ge(-1e-8).all(), f"Negative motion component: {label}")
        ax.bar(positions, values, bottom=bottom, color=color, label=label)
        bottom += values
    ax.set(xticks=positions,
           xticklabels=[f"{label}\nn = {count}" for label, count in zip(labels, counts, strict=True)])
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)


def plot_second_choice(out, second, metrics, name, title, *, include_negative=False):
    fig, axes = plt.subplots(len(metrics), 2, sharey="row", figsize=(10.5, 3.35 * len(metrics)),
                             layout="constrained")
    fig.suptitle(f"{title} in 1-2-2-1 mazes")
    for row, (metric, label) in enumerate(metrics.items()):
        metric_rows = second[second.metric.eq(metric)]
        for col, n_paths in enumerate((3, 4)):
            ax = axes[row, col]
            timing_points(ax, metric_rows[metric_rows.n_paths.eq(n_paths)], RELATIONS + STRICT_CHOICES,
                          D2_LABELS)
            if row == 0:
                ax.set_title(f"{n_paths} reachable routes")
        axes[row, 0].set_ylabel(label)
        bottom = min(0, axes[row, 0].get_ylim()[0]) if include_negative else 0
        axes[row, 0].set_ylim(bottom=bottom)
    save(fig, out, name)
