"""Describe trial times relative to minimum horizontal travel through the chosen route."""

import numpy as np
import pandas as pd

from emu_behavior import check, grouped, save, timing
from emu_reaction_comparisons import (
    D2_LABELS, KEYS, LAYOUTS, MOTION_STATES, RELATIONS, ROUTE_QUALITIES, STRICT_CHOICES,
    draw_motion_stack, timing_points,
)
import matplotlib.pyplot as plt


INTERVALS = {
    "active_ms": "Unpause to final pass",
    "post_onset_ms": "First movement to final pass",
}
STRATA = ["session", "structure", "n_paths"]
CHOICE_FIELDS = {
    "d1_nearest_full": (1, "h1_vs_h3"),
    "d1_two_step_full": (1, "h2_vs_h3"),
    "d2_nearest_full": (2, "h1_vs_h3"),
}
MOTION_VALUES = [*MOTION_STATES, "min_route_travel_ms", "active_ms"]


def route_travel_times(blocks, ranks, choices):
    columns = [*KEYS, "condition", "planning_demand", "entry_direction", "rt_ms",
               "min_route_distance_px", "min_route_travel_ms", *INTERVALS, *MOTION_STATES]
    trials = ranks.merge(blocks[columns], on=KEYS, validate="one_to_one")
    check(len(trials) == len(ranks) == blocks.legal_route.sum()
          and np.isfinite(trials[["min_route_distance_px", *MOTION_VALUES, "post_onset_ms"]]).all().all(),
          "Missing minimum travel or observed timing for legal routes")
    for name, (decision, field) in CHOICE_FIELDS.items():
        rows = choices[choices.decision.eq(decision)]
        if name == "d1_two_step_full":
            rows = rows[rows.structure.eq("1-2-2-1")]
        trials = trials.merge(rows[KEYS + [field]].rename(columns={field: name}),
                              on=KEYS, how="left", validate="one_to_one")
    trials["route_quality"] = np.where(trials.route_rank.eq(1), "shortest", "longer")
    for metric in INTERVALS:
        trials[f"beyond_min_{metric}"] = trials[metric] - trials.min_route_travel_ms
    return trials


def travel_timing_summary(trials):
    def summarize(rows):
        return {
            "n": len(rows),
            "distance_px_min": rows.min_route_distance_px.min(),
            "distance_px_max": rows.min_route_distance_px.max(),
            **timing(rows.min_route_travel_ms, "min_route_travel_ms"),
            **{f"{field}_mean": rows[field].mean() for field in MOTION_VALUES},
            **{f"{field}_total": rows[field].sum() for field in MOTION_STATES},
            **{name: value for field in MOTION_STATES for name, value in timing(rows[field], field).items()},
            "opposite_positive_n": rows.opposite_ms.gt(0).sum(),
            **timing(rows.active_ms, "active_ms"),
            **timing(rows.post_onset_ms, "post_onset_ms"),
            **timing(rows.rt_ms, "rt_ms"),
            **{name: value for metric in INTERVALS
               for name, value in timing(rows[f"beyond_min_{metric}"], f"beyond_min_{metric}").items()},
        }

    comparisons = []
    relation = {"same": "agreement", "shorter": "disagreement", "longer": "disagreement",
                "tie": "tie"}
    choice = {"shorter": "nearest", "longer": "shortest_remaining"}
    for field in CHOICE_FIELDS:
        sample = trials[trials[field].notna()]
        strict = sample[sample[field].isin(choice)]
        categories = pd.concat([
            sample.assign(choice_group=sample[field].map(relation)),
            strict.assign(choice_group=strict[field].map(choice)),
        ])
        comparisons.append(grouped(categories, STRATA + ["choice_group"], summarize).assign(
            grouping=field,
        ))
    return pd.concat([
        grouped(trials, STRATA + ["route_quality"], summarize).assign(grouping="route_quality"),
        grouped(trials, STRATA + ["route_rank"], summarize).assign(grouping="route_rank"),
        grouped(trials, STRATA + ["planning_demand", "route_quality"], summarize).assign(
            grouping="planning_demand"),
        grouped(trials, STRATA + ["condition"], summarize).assign(grouping="condition"),
        *comparisons,
    ], ignore_index=True).astype({"route_rank": "Int64"})


def plot_route_travel_timing(out, summary):
    fig, axes = plt.subplots(2, 3, sharey="row", figsize=(10.5, 6.6), layout="constrained")
    groups = summary[summary.grouping.eq("route_quality")]
    for row, (metric, label) in enumerate(INTERVALS.items()):
        values = groups.rename(columns={
            f"beyond_min_{metric}_n": "timed_n", f"beyond_min_{metric}_q1": "q1_ms",
            f"beyond_min_{metric}_median": "median_ms", f"beyond_min_{metric}_q3": "q3_ms",
            "route_quality": "category",
        })
        for ax, n_paths in zip(axes[row], (2, 3, 4), strict=True):
            timing_points(ax, values[values.n_paths.eq(n_paths)], ROUTE_QUALITIES, ["Shortest", "Longer"])
            ax.axhline(0, linewidth=0.85, linestyle="--", color="0.5")
            if row == 0:
                ax.set_title(f"{LAYOUTS[n_paths]} · {n_paths} routes")
        axes[row, 0].set_ylabel(f"{label}\nTime beyond minimum (ms)")
    fig.suptitle("Time beyond minimum horizontal travel for the completed route")
    save(fig, out, "route_travel_timing")


def plot_whole_trial_motion(out, summary):
    for grouping, panels, category, categories, labels, title, name in (
        ("route_quality", (1, 2, 3, 4), "route_quality", ROUTE_QUALITIES,
         ["Shortest", "Longer"], "Whole-trial motion by completed route",
         "whole_trial_motion_by_route"),
        ("d1_nearest_full", (2, 3, 4), "choice_group", RELATIONS + STRICT_CHOICES,
         D2_LABELS, "Whole-trial motion by first-choice recommendations",
         "whole_trial_motion_by_first_choice"),
        ("d2_nearest_full", (3, 4), "choice_group", RELATIONS + STRICT_CHOICES,
         D2_LABELS, "Whole-trial motion by second-choice recommendations",
         "whole_trial_motion_by_second_choice"),
    ):
        fig, axes = plt.subplots(1, len(panels), sharey=True, figsize=(10.5 if len(panels) == 2 else 12.6, 4.8),
                                 layout="constrained")
        group = summary[summary.grouping.eq(grouping)]
        for ax, n_paths in zip(axes, panels, strict=True):
            rows = group[group.n_paths.eq(n_paths)].set_index(category)
            present = [key for key in categories if key in rows.index]
            rows = rows.loc[present]
            means = rows[[f"{field}_mean" for field in MOTION_VALUES]].rename(columns={
                **{f"{field}_mean": field for field in MOTION_STATES},
                "min_route_travel_ms_mean": "min_travel_ms", "active_ms_mean": "elapsed_ms",
            })
            draw_motion_stack(ax, means, [labels[categories.index(key)] for key in present], rows.n,
                              extra_label="Other horizontal motion")
            ax.set_title(f"{LAYOUTS[n_paths]} · {n_paths} {'route' if n_paths == 1 else 'routes'}")
        axes[0].set_ylabel("Mean unpause to final pass time (ms)")
        fig.suptitle(title)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
                   ncols=3, frameon=False)
        save(fig, out, name)
