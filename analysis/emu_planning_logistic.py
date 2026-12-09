"""Report strict greedy/planning disagreements and logistic fits for the YGE runs."""

import json
import shutil

import numpy as np
import pandas as pd
import statsmodels.api as sm

from emu_behavior import MOTION_EPS_PX, PLANNING_DEMAND_LABELS, POOLED_COLOR, ROOT, SOURCES, check, save
from emu_distance_timing import (
    plot_route_travel_timing, plot_whole_trial_motion, route_travel_times, travel_timing_summary,
)
from emu_reaction_comparisons import (
    D2_LABELS, MOTION_BAR_METRICS, MOTION_STATES, MOTION_TIMES, MOVEMENT_TIMES, RELATIONS, STRICT_CHOICES,
    grouped_results, plot_comparisons,
)
import matplotlib.pyplot as plt

OUT = ROOT / "analysis/emu_behavior_outputs"
REPORT = ROOT / "docs/emu_yge_behavior.md"
REPORT_FIGURE_DIR = REPORT.parent / "figures/yge_behavior"
REPORT_FIGURES = (
    "route_optimality_ranks.png",
    "strict_conflict_choices.png",
    "planning_logistic_coefficients.png",
    "reaction_time.png",
    "reaction_time_by_route.png",
    "reaction_time_by_first_choice.png",
    "movement_time_by_second_choice.png",
    "travel_adjusted_time_by_second_choice.png",
    "motion_durations_by_second_choice.png",
    "route_travel_timing.png",
    "whole_trial_motion_by_route.png",
    "whole_trial_motion_by_first_choice.png",
    "whole_trial_motion_by_second_choice.png",
    "packet_trends.png",
    "switch_outcomes.png",
    "example_trajectories.png",
    "planning_choices.png",
)
PREDICTORS = ["L1-R1", "L1+L2-R1-R2"]
CHOICE_TERMS = PREDICTORS + ["Incoming direction"]
CHOICE_MODEL = "All 1-2-1 choices"


def load_designs():
    designs = {}
    for session, filename in SOURCES.items():
        source = json.loads((ROOT / "data/emu" / filename).read_bytes())
        for block in source["blocks"]:
            config = block["block_config"]
            if config.get("phase") == "test":
                design = config["design"]
                designs[session, design["trial_id"]] = design
    return designs


def load_choices(designs):
    blocks = pd.read_csv(OUT / "blocks.csv", dtype={"session": str})
    states = pd.read_csv(OUT / "decisions.csv", dtype={"session": str})
    choice = states[states.reachable.eq(2)].merge(
        blocks[["session", "trial_id", "legal_route"]],
        on=["session", "trial_id"], validate="many_to_one",
    )
    choice = choice[choice.legal_route].copy()
    left_right = choice.options.str.split("|", expand=True).astype(int)
    left, right = left_right[0], left_right[1]
    choice["chosen_right"] = choice.chosen.eq(right).astype(int)
    choice["L1-R1"] = (left - choice.parent).abs() - (right - choice.parent).abs()
    two_step_difference = []
    for row, l, r in zip(choice.itertuples(index=False), left, right, strict=True):
        design = designs[row.session, row.trial_id]
        state = next(s for s in design["horizon_states"]
                     if (s["level_index"], s["parent"]) == (row.decision, row.parent))
        # Subtracting two excess costs cancels their common minimum cost.
        costs = state["horizons"]["2"]["action_excess_cost"]
        two_step_difference.append(costs[str(l)] - costs[str(r)])
    choice["L1+L2-R1-R2"] = two_step_difference
    choice["two_step_conflict"] = choice[PREDICTORS[0]].mul(choice[PREDICTORS[1]]).lt(0)
    if not choice.two_step_conflict.equals(choice.h1_vs_h2.isin(["shorter", "longer"])):
        raise ValueError("Two-step cost differences disagree with the stored horizons")
    full = [values[str(l)] - values[str(r)] for values, l, r in
            zip(choice.option_excess_costs.map(json.loads), left, right, strict=True)]
    choice["conflict"] = choice[PREDICTORS[0]].mul(np.asarray(full)).lt(0)
    existing = choice.h1_vs_h3.isin(["shorter", "longer"])
    if not choice.conflict.equals(existing):
        raise ValueError("Cost-derived conflicts disagree with the stored horizons")
    conflict = choice[choice.conflict].copy()
    conflict["chose_plan"] = conflict.h1_vs_h3.eq("longer").astype(int)
    if not conflict.chose_plan.eq(conflict.h3_match.astype(int)).all():
        raise ValueError("Inconsistent planning outcomes")
    return blocks, choice, conflict


def route_conflicts(blocks, designs):
    rows = []
    planned = blocks.set_index(["session", "trial_id"])
    if not planned.index.is_unique:
        raise ValueError("Duplicate test block in behavioral results")
    for (session, trial_id), d in designs.items():
        greedy = {tuple(route) for route in d["horizon_predictions"]["1"]}
        optimal = {tuple(route) for route in d["optimal_paths"]}
        if greedy & optimal:
            continue
        b = planned.loc[session, trial_id]
        if not b.legal_route:
            continue
        observed = tuple(map(int, b.route.split("-")))
        outcome = "planning" if observed in optimal else "greedy" if observed in greedy else "neither"
        rows.append((session, d["structure"], outcome))
    result = pd.DataFrame(rows, columns=["session", "structure", "outcome"])
    all_structures = result.assign(structure="All eligible mazes")
    return pd.concat([all_structures, result]).groupby(
        ["session", "structure", "outcome"], sort=False,
    ).size().unstack(fill_value=0)


def rank_routes(blocks, designs):
    """Rank the observed route and the best route available after its first choice."""
    ranks = []
    for block in blocks[blocks.legal_route].itertuples(index=False):
        design = designs[block.session, block.trial_id]
        costs = {tuple(path["holes"]): path["cost"] for path in design["paths"]}
        observed = tuple(map(int, block.route.split("-")))
        if len(costs) != block.n_paths or costs[observed] != block.route_cost:
            raise ValueError(f"Unexpected route costs in {block.session} / {block.trial_id}")
        chosen_cost = costs[observed]
        rank = 1 + sum(cost < chosen_cost for cost in costs.values())
        best_after_d1 = None
        if block.structure == "1-2-2-1":
            best_branch_cost = min(cost for path, cost in costs.items() if path[:2] == observed[:2])
            best_after_d1 = 1 + sum(cost < best_branch_cost for cost in costs.values())
        ranks.append({
            "session": block.session, "trial_id": block.trial_id, "structure": block.structure,
            "n_paths": block.n_paths, "route": block.route, "route_cost": chosen_cost,
            "route_regret": block.route_regret, "route_rank": rank,
            "routes_tied_at_chosen_rank": sum(cost == chosen_cost for cost in costs.values()),
            "layout_has_cost_tie": len(set(costs.values())) < len(costs),
            "best_rank_after_d1": best_after_d1,
        })
    return pd.DataFrame(ranks).astype({"best_rank_after_d1": "Int64"})


def fit_model(rows):
    features = rows[PREDICTORS].assign(
        **{"Incoming direction": rows.entry_direction.map({"left": -1, "right": 1})},
    )
    check(features.notna().all().all(), "Missing choice-model predictor")
    x = (features - features.mean()) / features.std()
    x["Run 0189"] = rows.session.eq("0189").astype(int)
    x = sm.add_constant(x, has_constant="add")
    check(np.isfinite(x).all().all() and np.linalg.matrix_rank(x) == x.shape[1],
          "Rank-deficient choice regression")
    fit = sm.GLM(rows.chosen_right, x, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": rows.trial_id},
    )
    if not fit.converged or not np.isfinite(fit.params).all():
        raise ValueError("Choice regression did not converge")
    ci = fit.conf_int()
    output = [(name, fit.params[name], fit.bse[name], ci.loc[name, 0], ci.loc[name, 1])
              for name in x.columns]
    contrast = fit.t_test([[0, -1, 1, 0, 0]])
    low, high = contrast.conf_int()[0]
    output.append(("Two-step minus one-step", contrast.effect.item(), contrast.sd.item(), low, high))
    return output, fit.llf


def markdown_table(headers, rows):
    head = "| " + " | ".join(headers) + " |"
    rule = "| " + " | ".join("---" for _ in headers) + " |"
    return "\n".join([head, rule, *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def count_and_rate(numerator, denominator):
    return f"{numerator}/{denominator} ({numerator / denominator:.1%})"


def plot_route_ranks(ranks):
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(10, 3.8), layout="constrained")
    for ax, n_paths in zip(axes, (2, 3, 4), strict=True):
        positions = np.arange(1, n_paths + 1)
        rows = ranks[ranks.n_paths.eq(n_paths)]
        counts = rows.route_rank.value_counts().reindex(positions, fill_value=0)
        ax.bar(positions, 100 * counts / len(rows), width=0.6, color=POOLED_COLOR)
        shape = "1-2-1" if n_paths == 2 else "1-2-2-1"
        ax.set(title=f"{shape} · {n_paths} routes\nn = {len(rows)}", xticks=positions, ylim=(0, 105),
               xlabel="Rank of completed route")
    axes[0].set_ylabel("Test blocks (%)")
    save(fig, OUT, "route_optimality_ranks")


def route_rank_sections(ranks):
    counts = []
    for (session, n_paths), rows in ranks.groupby(["session", "n_paths"]):
        counts.append((session, n_paths, len(rows), *[
            count_and_rate(rows.route_rank.eq(rank).sum(), len(rows)) if rank <= n_paths else "—"
            for rank in range(1, 5)
        ], rows.layout_has_cost_tie.sum()))
    branch_counts = []
    for (session, n_paths), rows in ranks[ranks.structure.eq("1-2-2-1")].groupby(["session", "n_paths"]):
        kept_optimal = rows.best_rank_after_d1.eq(1)
        finished_at_branch_best = rows.route_rank.eq(rows.best_rank_after_d1)
        branch_counts.append((
            session, n_paths,
            count_and_rate(kept_optimal.sum(), len(rows)),
            count_and_rate(rows.route_rank.eq(1).sum(), kept_optimal.sum()),
            count_and_rate(finished_at_branch_best.sum(), len(rows)),
        ))
    return [
        "## Completed-route rank by total distance",
        "Each test maze contributes one completed route. Rank is one plus the number of legal "
        "routes with strictly lower total horizontal distance from entry to goal. Rank 1 is "
        "minimum distance. Equal-cost routes share a rank, so a four-route maze with costs "
        "of 8, 8, 10, and 12 segments has ranks 1, 1, 3, and 4. Layouts with ties can skip ranks. "
        "The forced mazes are shown in the table as a reference.",
        "![Pooled completed-route ranks for mazes with two, three, or four reachable routes]"
        "(figures/yge_behavior/route_optimality_ranks.png)\n\n"
        "*Each panel uses all test mazes with that many reachable routes. Rank 1 is the shortest "
        "route. Equal-cost routes share a rank.*",
        markdown_table(["Run", "Reachable routes", "Mazes", "Rank 1", "Rank 2", "Rank 3", "Rank 4",
                        "Mazes with cost ties"], counts),
        "In a 1-2-2-1 maze, D1 leaves a set of possible continuations. The best rank still "
        "available after D1 is the rank of the cheapest route through that first hole, using "
        "the original maze-wide ranking. The completed rank then records what happened at D2. "
        "Some D1 branches leave a single continuation.",
        markdown_table(["Run", "Reachable routes", "D1 kept rank 1 available",
                        "Finished rank 1 when D1 kept it available",
                        "Finished at best rank available after D1"], branch_counts),
        "[Per-maze route ranks](../analysis/emu_behavior_outputs/route_ranks.csv)",
    ]


def plot_conflict_choices(conflict):
    decisions = [("1-2-1", 1), ("1-2-2-1", 1), ("1-2-2-1", 2)]
    labels = ["1-2-1", "1-2-2-1 · first choice", "1-2-2-1 · second choice", "All eligible decisions"]
    fig, ax = plt.subplots(figsize=(8.3, 4), layout="constrained")
    groups = [conflict[conflict.structure.eq(s) & conflict.decision.eq(d)]
              for s, d in decisions] + [conflict]
    rates = [100 * group.chose_plan.mean() for group in groups]
    y = np.arange(len(groups))
    ax.scatter(rates, y, color=POOLED_COLOR, zorder=3)
    for rate, position, group in zip(rates, y, groups, strict=True):
        ax.annotate(f"{group.chose_plan.sum()}/{len(group)}", (rate, position),
                    xytext=(7, 0), textcoords="offset points", va="center", color=POOLED_COLOR)
    ax.axvline(50, color="0.55", linewidth=1, linestyle="--", zorder=0)
    ax.axhline(2.5, color="0.88", linewidth=0.8)
    ax.set(xlim=(0, 100), xticks=np.arange(0, 101, 25), yticks=range(len(labels)),
           yticklabels=labels, xlabel="Chose the full-planning hole (%)",
           title="Choice when greedy and full planning disagree")
    ax.invert_yaxis()
    save(fig, OUT, "strict_conflict_choices")


def plot_coefficients(coefficients):
    fig, ax = plt.subplots(figsize=(7.8, 3.3), layout="constrained")
    rows = coefficients.set_index("term").loc[CHOICE_TERMS]
    errors = [rows.coefficient - rows.ci_low, rows.ci_high - rows.coefficient]
    ax.errorbar(rows.coefficient, range(len(rows)), xerr=errors, fmt="o", color="#216c79", capsize=4)
    ax.axvline(0, color="0.55", linewidth=1, linestyle="--", zorder=0)
    ax.set(title="Right-hole choice in all 400 1-2-1 trials",
           xlabel="Change in log odds per predictor standard deviation",
           yticks=range(len(rows)), yticklabels=CHOICE_TERMS, ylim=(len(rows) - 0.5, -0.5))
    save(fig, OUT, "planning_logistic_coefficients")


def build_report(blocks, choices, conflict, routes, ranks):
    sections = [
        "# YGE behavioral results for sessions 0180 and 0189",
        "Each session contains 600 test mazes, with matching test IDs, layouts, and presentation "
        "order. Practice and the duplicate 0180 export are excluded. Both sessions are from the "
        "same participant. All 1,200 observed routes were legal under the task's recorded path model. "
        "Summary figures pool the two runs. Tables provide run-specific breakdowns, and the "
        "trajectory examples overlay matched decisions from both runs.",
        *route_rank_sections(ranks),
        "## Decision-level comparison of greedy and full planning",
        "A strict conflict requires two reachable holes and a unique recommendation from each "
        "policy, with different recommended holes. Greedy minimizes the next horizontal move. "
        "Full planning minimizes total remaining horizontal travel to the goal. For the second "
        "decision in a 1-2-2-1 maze, both policies are recomputed from the hole actually taken at "
        "the first decision. Ties, agreements, and forced states are outside the denominator. "
        "The pooled decision row counts each eligible choice once, so a four-level maze can "
        "contribute two decisions.",
        "At D1 in a 1-2-2-1 maze, greedy compares the distance from the entry hole to each D1 "
        "hole. Full planning compares the cheapest complete route through each D1 hole, including "
        "the moves from D1 to D2 and from D2 to the goal. A strict D1 disagreement means the "
        "nearer first hole leads to a longer route even if the participant takes its best D2 "
        "continuation.",
        "In test maze 83, the ball enters through hole 8. Greedy recommends hole 10 because "
        "it is 2 segments away, while hole 2 is 6 segments away. The cheapest route through "
        "hole 10 costs 12 segments in total. The route through hole 2 via D2 hole 1 costs "
        "8 segments, so full planning recommends hole 2. The D1 score records whether "
        "the first hole taken matched that recommendation. The eventual D2 choice can still "
        "change the completed route’s rank.",
    ]
    counts = []
    for session, rows in conflict.groupby("session"):
        counts.append((session, "All eligible decisions", count_and_rate(rows.chose_plan.sum(), len(rows))))
        for (structure, decision), sub in rows.groupby(["structure", "decision"]):
            counts.append((session, f"{structure} D{decision}",
                           count_and_rate(sub.chose_plan.sum(), len(sub))))
    sections.extend([
        "![Pooled planning choice rates by decision, with numerators and denominators]"
        "(figures/yge_behavior/strict_conflict_choices.png)\n\n"
        "*The dashed line marks equal use of the greedy and full-planning options. "
        "Labels give planning choices over eligible decisions.*",
        markdown_table(["Run", "Decision", "Chose planning"], counts),
    ])
    sections.append(
        "At the whole-maze level, a strict disagreement means there is no route shared by the "
        "tie-inclusive greedy route set and the full-planning route set. On some 1-2-2-1 layouts a "
        "participant can take a route consistent with neither policy."
    )
    sections.append(markdown_table(["Run", "Structure", "Planning route", "Greedy route", "Neither"], [
        (session, structure, count_and_rate(row.planning, int(row.sum())), row.greedy, row.neither)
        for (session, structure), row in routes.reindex(columns=["planning", "greedy", "neither"],
                                                        fill_value=0).iterrows()
    ]))
    single_choice = choices[choices.structure.eq("1-2-1")].merge(
        blocks[["session", "trial_id", "entry_direction"]], on=["session", "trial_id"],
        validate="one_to_one",
    )
    check(single_choice.decision.eq(1).all() and single_choice.groupby("session").size().eq(200).all()
          and len(single_choice) == 400 and single_choice.trial_id.nunique() == 200,
          "Expected all 400 1-2-1 choices on 200 shared layouts")
    fits, llf = fit_model(single_choice)
    coefficients = pd.DataFrame(
        fits, columns=["term", "coefficient", "cluster_se", "ci_low", "ci_high"],
    ).assign(model=CHOICE_MODEL, session="pooled")
    sections.extend([
        "## Descriptive logistic regression for all 1-2-1 mazes",
        "One model pools all 400 choices across the two runs, using shared slopes and a separate "
        "baseline right-choice bias for each run. The outcome is whether the participant chose the "
        "right hole. The predictors are the left-minus-right immediate cost (`L1-R1`), the "
        "left-minus-right full-route cost (`L1+L2-R1-R2`), and the intended direction from spawn "
        "to the entry hole, coded left as −1 and right as +1 before standardization.",
        "All three predictors are centered and scaled by their standard deviation across the 400 "
        "choices. The coefficients describe conditional changes in right-choice log odds on a "
        "common scale. Positive distance coefficients favor the cheaper side. A positive direction "
        "coefficient favors the side the ball was intended to travel toward on entry. The confidence "
        "intervals cluster the two observations of each of the 200 matched layouts.",
        "![Standardized one-step, full-route, and incoming-direction coefficients]"
        "(figures/yge_behavior/planning_logistic_coefficients.png)\n\n"
        "*Points show the log-odds change per predictor standard deviation. Whiskers show "
        "95% layout-clustered confidence intervals.*",
        markdown_table(["Term", "Coefficient", "Clustered SE", "95% CI"], [
            (term, f"{beta:.3f}", f"{se:.3f}", f"[{low:.3f}, {high:.3f}]")
            for term, beta, se, low, high in fits
        ]),
        "The full-route coefficient was larger than the immediate-distance coefficient. "
        "Incoming direction also predicted choice after accounting for both distance terms. "
        "These slopes describe this participant’s choices across the two runs.",
        f"The pooled model log likelihood was {llf:.3f}. "
        "[Regression coefficients](../analysis/emu_behavior_outputs/planning_logistic_coefficients.csv)",
    ])
    return sections, coefficients[["model", "session", "term", "coefficient", "cluster_se",
                                   "ci_low", "ci_high"]]


def d2_motion_sections(pooled):
    metrics = [f"pass_{key}" for key in MOTION_STATES]
    motion = pooled[pooled["sample"].eq("all") & pooled.metric.isin(metrics)].assign(
        category=lambda r: r.chosen_recommendation.fillna(r.recommendation_relation),
    ).set_index(["n_paths", "category", "metric"]).sort_index()
    counts = []
    for n_paths in (3, 4):
        for category, label in zip(RELATIONS + STRICT_CHOICES, D2_LABELS, strict=True):
            rows = motion.loc[(n_paths, category)].reindex(metrics)
            opposite = rows.loc["pass_opposite_ms"]
            counts.append((n_paths, label, int(opposite.timed_n),
                           *(f"{total / 1000:.2f}" for total in rows.total_ms),
                           count_and_rate(opposite.positive_n, opposite.timed_n)))
    return [
        "#### Stationary and opposite-direction time at D2",
        "For each D2 decision, time is summed over recorded frame intervals. An axis is treated "
        f"as still when the ball moves at most {MOTION_EPS_PX:g} pixels between frames. "
        "Stationary time requires both axes to be still. Time without horizontal motion "
        "also includes vertical falling. Opposite-direction time counts horizontal movement "
        "against the direction from the D1 hole to the D2 hole the participant ultimately used.",
        "![Stacked mean D1-to-D2 movement times with necessary horizontal travel at the top]"
        "(figures/yge_behavior/motion_durations_by_second_choice.png)\n\n"
        "*Each bar adds up to the mean D1-to-D2 time per decision. The top segment is necessary "
        "horizontal travel, estimated as the minimum distance from the D1 pass position to clear "
        "the chosen D2 hole divided by maximum horizontal speed. The difference between measured "
        "time moving in the route direction and that minimum is shown as additional motion. "
        "The table sums motion times across decisions. Greedy and Planning subdivide Disagree.*",
        markdown_table(["Reachable routes", "Group", "N", "Stationary total (s)",
                        "No horizontal motion total (s)", "Opposite-direction total (s)",
                        "Any opposite motion"], counts),
        "In four-route mazes, the Planning group had medians of 83 ms stationary and "
        "100 ms moving opposite the completed route, compared with 0 ms for both measures "
        "in the Greedy group. Opposite motion occurred in 13 of 15 Planning choices and "
        "4 of 33 Greedy choices. In three-route mazes, both groups had median opposite-direction "
        "times of zero.",
        "The grouped CSV includes both D1-pass-to-D2-pass and platform-contact-to-D2-pass "
        "windows, with pooled and per-run results. Its `total_ms` column sums time across a "
        "group, and `positive_n` counts decisions with any time in that motion state. "
        "[Grouped motion and reaction timing](../analysis/emu_behavior_outputs/reaction_time_comparisons.csv)",
    ]


def reaction_comparison_sections(summary, pooled):
    main = summary[summary["sample"].eq("all")]
    ranks = main[main.analysis.eq("route_rank")]
    exact = []
    for (session, structure, n_paths), group in ranks.groupby(["session", "structure", "n_paths"]):
        for rank, row in group.set_index("route_rank").reindex(range(1, n_paths + 1)).iterrows():
            if pd.isna(row.n):
                exact.append((session, structure, n_paths, rank, 0, "—", "—"))
            else:
                excess = (f"{row.excess_segments_mean:.2f} "
                          f"[{row.excess_segments_min:g}, {row.excess_segments_max:g}]")
                reaction = f"{row.median_ms:.1f} [{row.q1_ms:.1f}, {row.q3_ms:.1f}]"
                exact.append((session, structure, n_paths, rank, int(row.n), excess, reaction))
    strict = main[main.analysis.eq("second_choice_conflict")]
    d2_counts = []
    for (session, n_paths), group in strict[strict.metric.eq(MOVEMENT_TIMES[0])].groupby(
        ["session", "n_paths"],
    ):
        counts = group.set_index("chosen_recommendation").n
        total = counts.sum()
        d2_counts.append((session, n_paths, total, count_and_rate(counts.get("nearest", 0), total),
                          count_and_rate(counts.get("shortest_remaining", 0), total)))
    return [
        "### Reaction time by completed route",
        "The figure compares blocks that ended on a shortest route with blocks that ended on any "
        "longer route. Rank uses total horizontal travel from entry to goal, and equal-cost routes "
        "share a rank. Excess travel is the completed route's cost minus the shortest route's cost. "
        "The exact-rank table includes forced mazes as a reference.",
        "![Pooled reaction time for shortest and longer routes by reachable route count]"
        "(figures/yge_behavior/reaction_time_by_route.png)\n\n"
        "*Points are medians, whiskers span the interquartile range, and labels give pooled sample "
        "sizes. Figures in this section include all spawn offsets.*",
        markdown_table(["Run", "Structure", "Reachable routes", "Rank", "N",
                        "Excess segments, mean [min, max]", "Reaction median [IQR] (ms)"], exact),
        "Shorter median reaction time accompanied shortest routes in three of the six run-by-layout "
        "comparisons. In three-route mazes, the direction reversed between runs. These are "
        "associations with eventual route quality. The participant could see the maze before unpause.",
        "### Reaction time by first-choice recommendations",
        "D1 compares the nearest hole with the hole that starts a shortest route to the goal. "
        "In 1-2-2-1 mazes, a second comparison uses the lowest-cost two-step continuation and the "
        "full route. Agreement and disagreement require both recommendations to be unique. A tie "
        "in either recommendation goes in the tie group. Each group is split by the completed route's "
        "quality, and forced states are excluded.",
        "![First-choice reaction time by agreement, disagreement or tie, split by completed route quality]"
        "(figures/yge_behavior/reaction_time_by_first_choice.png)\n\n"
        "*Points are medians, whiskers span the interquartile range, and labels give the "
        "sample size. Zero indicates an empty group.*",
        "For 1-2-1 mazes that ended on a shortest route, median reaction time was lower under "
        "nearest-versus-full disagreement in both runs. In 1-2-2-1 mazes the differences varied "
        "with route count and horizon comparison. Some groups were small, including one shortest "
        "finish under two-step-versus-full disagreement in the three-route layouts in run 0180.",
        "### Movement timing at the second choice in 1-2-2-1 mazes",
        "D2 compares the nearest hole with the hole on a shortest remaining route from the branch "
        "actually taken at D1. The figure uses the interval from the D1 hole pass to the D2 hole "
        "pass and, when contact was logged, the interval from first contact with the D2 platform to "
        "the D2 hole pass. These descriptive movement intervals use only branches with two "
        "reachable D2 holes. Block-start reaction time is grouped by the first-choice layout.",
        "Both D2 figures use the same five labels. The recommendations depend on the branch "
        "actually taken at D1. The nearest recommendation minimizes the next horizontal move, "
        "and the shortest-remaining recommendation minimizes the combined travel to the D2 "
        "hole and then to the goal.",
        "- **Agree** means both policies uniquely recommend the same D2 hole. This group "
        "includes either hole the participant actually chose.\n"
        "- **Disagree** means each policy uniquely recommends a different D2 hole. This is the "
        "full set of strict D2 conflicts.\n"
        "- **Tie** means at least one policy gives the two reachable D2 holes equal cost.\n"
        "- **Greedy** is the subset of strict conflicts where the participant passed through "
        "the nearer hole.\n"
        "- **Planning** is the subset of strict conflicts where the participant passed through "
        "the D2 hole on the shortest remaining route.",
        "![Second-choice movement times by recommendation agreement and by option chosen in conflicts]"
        "(figures/yge_behavior/movement_time_by_second_choice.png)\n\n"
        "*Points are medians, whiskers span the interquartile range, and labels give the "
        "number of decisions with each timing measure. The last two groups subdivide strict "
        "disagreement by the hole chosen.*",
        markdown_table(["Run", "Reachable routes", "Strict conflicts", "Chose nearest",
                        "Chose shortest remaining"], d2_counts),
        "Within strict D2 conflicts, both median movement intervals were longer when the participant "
        "chose the shortest remaining route in each run and layout. The nearest recommendation "
        "minimizes the immediate horizontal move, so these intervals also reflect travel distance.",
        "For each interval, the travel baseline is the minimum horizontal distance in pixels "
        "needed to clear the chosen hole, divided by the configured speed of 737.28 pixels per "
        "second. The clearance calculation leaves one ball radius on either side of the ball "
        "center, and the distance is zero if the ball is already aligned. Pass-to-pass timing "
        "uses the logged D1 pass position. Contact-to-pass timing uses the first recorded "
        "position after D2 platform contact when a frame is available by the D2 pass.",
        "The adjusted figure subtracts the travel baseline from the observed interval on each "
        "decision. The remaining time can include falling, movement corrections, and pauses.",
        "![Second-choice time beyond minimum horizontal travel by recommendation and choice]"
        "(figures/yge_behavior/travel_adjusted_time_by_second_choice.png)\n\n"
        "*Points are medians, whiskers span the interquartile range, and labels show "
        "the number of decisions with each adjusted timing measure.*",
        "After the adjustment, the strict-conflict medians for the two chosen options were within "
        "41 ms for both measures in three-route mazes. In four-route mazes, choosing the shortest "
        "remaining route was still associated with longer median adjusted intervals. The "
        "pass-to-pass differences were 203 ms in run 0180 and 659 ms in run 0189. The "
        "contact-to-pass differences were 132 ms and 558 ms, respectively.",
        "The grouped CSV repeats the comparisons for one-segment spawns by intended entry direction. "
        "For three-route mazes, the shortest-route group had a higher median reaction time "
        "on left entries in both runs. On right entries, the direction of the difference varied "
        "by run. In 1-2-1 mazes that ended on a shortest route, median reaction time under "
        "nearest-versus-full disagreement was lower on right entries in both runs and differed "
        "by less than 1 ms on left entries in run 0180.",
        "In the CSV, `n` counts blocks or decisions in a group and `timed_n` "
        "counts those with the specified timing measure. Empty groups have no CSV row. "
        "[Grouped reaction and movement timing](../analysis/emu_behavior_outputs/reaction_time_comparisons.csv)",
        *d2_motion_sections(pooled),
    ]


def route_travel_sections(summary, pooled):
    groups = summary[summary.grouping.eq("route_quality") & summary.n_paths.gt(1)]
    medians = groups.pivot(
        index=["session", "structure", "n_paths"], columns="route_quality",
        values=["beyond_min_active_ms_median", "beyond_min_post_onset_ms_median"],
    )
    gaps = medians.xs("longer", axis=1, level=1) - medians.xs("shortest", axis=1, level=1)
    first = pooled[pooled.grouping.eq("d1_nearest_full")].set_index(["n_paths", "choice_group"])
    first_rows = [
        (n_paths, label, f"{row.n:d}", f"{row.active_ms_median:.0f}",
         f"{row.beyond_min_active_ms_median:.0f}", f"{row.rt_ms_median:.0f}")
        for n_paths in (2, 3, 4)
        for key, label in zip(RELATIONS + STRICT_CHOICES, D2_LABELS, strict=True)
        if (n_paths, key) in first.index
        for row in [first.loc[(n_paths, key)]]
    ]
    return [
        "## Whole-route timing beyond minimum horizontal travel",
        "For each completed route, the baseline starts at the recorded spawn position and finds "
        "the shortest horizontal distance through the chosen holes in level order, including "
        "the entry and goal holes. The ball center must clear each opening by its radius. "
        "Dividing that distance by the configured maximum horizontal speed of 737.28 pixels "
        "per second gives the minimum horizontal travel time.",
        "The same baseline is subtracted from unpause-to-final-pass time and from "
        "first-movement-to-final-pass time. Their difference is the block-start reaction "
        "time. The baseline accounts for horizontal travel at top speed. Time beyond it "
        "can include falling, corrections, and pauses.",
        "![Time beyond minimum horizontal travel by completed route quality]"
        "(figures/yge_behavior/route_travel_timing.png)\n\n"
        "*Points show medians, whiskers span the interquartile range, and labels give "
        "the number of trials. Shortest and longer routes use the original entry-to-goal ranks. "
        "Both CSVs also include forced mazes.*",
        "The table subtracts the shortest-route group’s median time beyond the minimum from the "
        "longer-route group’s median.",
        markdown_table(["Run", "Structure", "Reachable routes", "Unpause-to-pass gap (ms)",
                        "Movement-to-pass gap (ms)"], [
            (*keys, *(f"{gap:+.1f}" for gap in row)) for keys, row in gaps.iterrows()
        ]),
        "From first movement to final pass, longer routes had higher median time beyond the "
        "minimum in all six run-by-layout comparisons. The median gaps ranged from 35 to "
        "359 ms. Including the time before first movement reversed the gap for three-route "
        "mazes in run 0189.",
        "### Whole-trial motion from unpause to the final pass",
        f"The motion analysis uses the same {MOTION_EPS_PX:g} px frame-to-frame threshold as D2. "
        "Each leg starts at spawn or the previous hole pass. Opposite-direction time is measured "
        "against the direction of the next hole actually taken, so a turn required by the route "
        "counts as motion along it. When two successive holes share a column, lateral motion "
        "counts as other horizontal motion. Stationary time includes any still time before "
        "first movement. Vertical-only time includes falling without horizontal motion.",
        "![Whole-trial stacked motion times by completed route quality]"
        "(figures/yge_behavior/whole_trial_motion_by_route.png)\n\n"
        "*Each bar is a pooled mean from unpause to the final pass. Necessary horizontal travel "
        "is the chosen-route minimum at the top of the stack. Other horizontal motion is the "
        "remaining horizontal time after subtracting the minimum and opposite-direction time.*",
        "In four-route mazes, longer routes took 752 ms more on average. Their minimum "
        "horizontal travel was 688 ms greater, while mean opposite-direction time was about "
        "30 ms higher and mean stationary time was about 32 ms lower.",
        "### Whole-trial timing by first-choice recommendations",
        "The groups compare nearest and full-route recommendations at D1. Greedy and Planning "
        "subdivide strict disagreement by the D1 hole taken. In 1-2-2-1 mazes, a Planning "
        "choice at D1 keeps a shortest route available. The eventual D2 choice still determines "
        "the completed route.",
        "![Whole-trial stacked motion times by first-choice recommendations]"
        "(figures/yge_behavior/whole_trial_motion_by_first_choice.png)\n\n"
        "*The outcome covers the entire trial. Groups and counts are determined at D1, "
        "with both runs pooled.*",
        markdown_table(["Reachable routes", "D1 group", "N", "Median total (ms)",
                        "Median beyond minimum (ms)", "Median block-start RT (ms)"], first_rows),
        "Within strict D1 conflicts, the Planning group finished sooner in all three layouts "
        "by median total time. After subtracting the chosen-route minimum, the three-route "
        "medians were nearly equal at 1,084 ms for Planning and 1,085 ms for Greedy. "
        "The gaps remained about 250 ms in 1-2-1 and 174 ms in four-route mazes.",
        "### Whole-trial timing by second-choice recommendations",
        "![Whole-trial stacked motion times by second-choice recommendations]"
        "(figures/yge_behavior/whole_trial_motion_by_second_choice.png)\n\n"
        "*The outcome covers the entire trial. Groups and counts use the recommendations "
        "available at D2 from the branch actually taken at D1.*",
        "In four-route mazes with a strict D2 conflict, the Planning group had a lower "
        "median total trial time than the Greedy group (2,734 versus 3,083 ms). Its median "
        "time beyond minimum travel was higher (1,206 versus 1,071 ms). These groups were "
        "formed after the first choice, and the whole-trial times also include that earlier movement.",
        "The grouped CSV also includes logged conditions, planning demand, and two-step "
        "versus full-route recommendations at D1 in 1-2-2-1 mazes.",
        "[Per-trial minimum travel and timing](../analysis/emu_behavior_outputs/route_travel_timing_trials.csv) · "
        "[Grouped whole-trial timing and motion]"
        "(../analysis/emu_behavior_outputs/route_travel_timing_summary.csv)",
    ]


def append_first_pass(sections, blocks, reaction_comparisons, pooled_reaction, travel_summary,
                      pooled_travel):
    conditions = pd.read_csv(OUT / "conditions.csv", dtype={"session": str})
    planning_rt = pd.read_csv(OUT / "planning_reaction_time.csv", dtype={"session": str})
    main_rt = planning_rt[
        planning_rt["sample"].eq("all") & planning_rt.n_paths.eq("all")
        & planning_rt.structure.ne("1-1-1")
    ].assign(demand_order=lambda rows: pd.Categorical(
        rows.planning_demand, categories=list(PLANNING_DEMAND_LABELS), ordered=True,
    )).sort_values(["session", "structure", "demand_order"])
    switches = pd.read_csv(OUT / "switches_by_decision.csv", dtype={"session": str})
    multi_switches = switches[switches.structure.eq("1-2-2-1")]
    multi_pairs = pd.read_csv(OUT / "paired_blocks.csv").query("structure == '1-2-2-1'")
    sections.extend([
        "## Reaction time and route efficiency",
        "Reaction time is the interval from first unpause to the logged onset of horizontal "
        "motion. The maze was visible before unpause, so some planning can take place before the clock starts.",
        "Planning demand is assigned from the maze before looking at the participant's choices. "
        "Each lookahead policy selects a hole and replans at the next platform. "
        "One step is sufficient if all greedy routes are shortest. Two steps are needed if no greedy "
        "route is shortest and all routes predicted by two-step lookahead are shortest. Three steps "
        "are needed if neither shorter horizon can produce a shortest route. A maze is tie-dependent "
        "if the shortest horizon that can reach the optimum also predicts a longer route.",
        "![Block-start reaction time by planning demand in one-choice and two-choice mazes]"
        "(figures/yge_behavior/reaction_time.png)\n\n"
        "*Markers show medians and whiskers show the 25th to 75th percentiles. Each panel "
        "compares planning demand within the same maze structure. Tie-dependent layouts "
        "have their own group.*",
        markdown_table(["Run", "Structure", "Planning demand", "N", "Median [IQR] (ms)"], [
            (row.session, row.structure, PLANNING_DEMAND_LABELS[row.planning_demand], row.rt_ms_n,
             f"{row.rt_ms_median:.1f} [{row.rt_ms_q1:.1f}, {row.rt_ms_q3:.1f}]")
            for row in main_rt.itertuples(index=False)
        ]),
        "The block-start reaction times show no consistent increase with required lookahead. "
        "In both runs, 1-2-1 mazes requiring two steps had shorter median reaction times "
        "than those where one step sufficed. In 1-2-2-1 mazes the one-step and three-step "
        "groups had the same median to the nearest millisecond in both runs. "
        "[Planning-demand summaries by route count and spawn direction]"
        "(../analysis/emu_behavior_outputs/planning_reaction_time.csv)",
        "### Timing and route efficiency by logged condition",
        "Active duration runs from first unpause to the final hole pass. "
        "A minimum-distance route is any route in the optimal set.",
        markdown_table(["Run", "Structure", "Condition", "N", "Reaction median [IQR] (ms)",
                        "Active median (ms)", "Optimal routes", "Mean excess segments"], [
            (r.session, r.structure, r.condition, r.n,
             f"{r.rt_ms_median:.1f} [{r.rt_ms_q1:.1f}, {r.rt_ms_q3:.1f}]", f"{r.active_ms_median:.1f}",
             count_and_rate(r.optimal_n, r.n), f"{r.mean_regret:.2f}")
            for r in conditions.itertuples(index=False)
        ]),
        "Within 1-2-2-1 mazes, four-route layouts had median reaction times about 33 ms shorter "
        "than three-route layouts in both sessions. The difference also appeared in both "
        "directions on one-segment spawns. Agreement-versus-conflict reaction-time differences "
        "varied across sessions and entry directions. "
        "[Spawn-matched comparison table](../analysis/emu_behavior_outputs/reaction_time_contrasts.csv)",
        *reaction_comparison_sections(reaction_comparisons, pooled_reaction),
        *route_travel_sections(travel_summary, pooled_travel),
        "## Two-decision mazes",
        markdown_table(["Run", "Two-option D2", "Mean D1 excess segments", "Mean D2 excess segments",
                        "Best D2 after costly D1, when D2 had two options"], [
            (session, count_and_rate(rows.d2_reachable.eq(2).sum(), len(rows)),
             f"{rows.d1_regret.mean():.2f}", f"{rows.d2_regret.mean():.2f}",
             count_and_rate(recovery.d2_optimal.sum(), len(recovery)))
            for session, rows in blocks[blocks.structure.eq("1-2-2-1")].groupby("session")
            for recovery in [rows[rows.d1_regret.gt(0) & rows.d2_reachable.eq(2)]]
        ]),
        f"The full route repeated on {count_and_rate(multi_pairs.route_same.sum(), len(multi_pairs))} "
        f"matched 1-2-2-1 layouts. D1 repeated on "
        f"{count_and_rate(multi_pairs.d1_choice_same.sum(), multi_pairs.d1_choice_same.count())}. "
        f"D2 repeated on "
        f"{count_and_rate(multi_pairs.d2_choice_same.sum(), multi_pairs.d2_choice_same.count())} "
        "layouts with the same D1 branch and two reachable D2 options in "
        "both sessions. [Repeatability table](../analysis/emu_behavior_outputs/repeatability.csv) · "
        "[Decision timing](../analysis/emu_behavior_outputs/timing_by_decision.csv) · [D2 by D1 branch](../analysis/emu_behavior_outputs/d2_by_branch.csv)",
        "![Reaction time, active duration, and optimal-route rates across packets]"
        "(figures/yge_behavior/packet_trends.png)\n\n"
        "*Each point pools the same ten-packet window from both runs. The upper row compares reaction times "
        "by planning demand in choice mazes, pooling two and three steps and leaving out "
        "tie-dependent mazes. The bottom row shows active duration for forced mazes and "
        "the proportion of minimum-distance routes for all choice mazes.*",
        "## Sustained changes of direction",
        "The detector required an approach toward one reachable hole and then the other, each "
        "covering at least a quarter of a segment over at least 50 ms of moving time, followed by "
        "passage through the second hole. Improvement is scored by the decrease in the minimum "
        "remaining travel cost through the chosen hole. These are observable trajectory changes.",
        "![Switch frequency and counts of improved, tied, and worsened decisions]"
        "(figures/yge_behavior/switch_outcomes.png)\n\n"
        "*Switch frequency uses decisions with a reachable hole on either side. The outcome "
        "counts score how the switch changed the minimum remaining route distance.*",
        markdown_table(["Run", "Structure", "Decision", "Switches / eligible", "Improved / switches",
                        "Tied", "Worsened"], [
            (r.session, r.structure, f"D{r.decision}", count_and_rate(r.switch_n, r.eligible_n),
             count_and_rate(r.improved_n, r.switch_n), r.tied_n, r.worsened_n)
            for r in switches.itertuples(index=False)
        ]),
        f"Across both runs, {count_and_rate(switches.improved_n.sum(), switches.switch_n.sum())} "
        "switches reduced remaining route cost. In 1-2-2-1 mazes, "
        f"{count_and_rate(multi_switches.improved_n.sum(), multi_switches.switch_n.sum())} improved. "
        "The stricter half-segment and 100 ms rule gave "
        f"{count_and_rate(multi_switches.strict_improved_n.sum(), multi_switches.strict_switch_n.sum())} "
        "improvements "
        "in those mazes. Excluding approaches that entered the initial hole's horizontal span "
        "gave 59/84 improvements. [Switch sensitivity table](../analysis/emu_behavior_outputs/switches_by_decision.csv)",
        "![Matched ball trajectories from both runs showing a direct choice, improved and worsened switches, and a correction]"
        "(figures/yge_behavior/example_trajectories.png)\n\n"
        "*Each panel overlays the two runs for a matched maze and choice, with the same incoming and "
        "chosen holes. The teal band marks the chosen hole. Dashed lines mark each run’s "
        "qualifying switch onset.*",
        "## Reproduction and data",
        "From the repository root, run both commands in order.\n\n"
        "```bash\n.venv-analysis/bin/python analysis/emu_behavior.py\n"
        ".venv-analysis/bin/python analysis/emu_planning_logistic.py\n```",
        "[Block data](../analysis/emu_behavior_outputs/blocks.csv) · [Decision data](../analysis/emu_behavior_outputs/decisions.csv) · [Level timing](../analysis/emu_behavior_outputs/level_timing.csv) · "
        "[Horizon counts](../analysis/emu_behavior_outputs/horizon_choices.csv) · [Planning-choice figure](figures/yge_behavior/planning_choices.png) · "
        "[Regression coefficients](../analysis/emu_behavior_outputs/planning_logistic_coefficients.csv)",
    ])


def main():
    designs = load_designs()
    blocks, choices, conflict = load_choices(designs)
    ranks = rank_routes(blocks, designs)
    reaction_comparisons = grouped_results(blocks, choices, ranks, designs)
    pooled_reaction = grouped_results(blocks, choices, ranks, designs, pool_runs=True)
    travel_trials = route_travel_times(blocks, ranks, choices)
    travel_summary = travel_timing_summary(travel_trials)
    pooled_travel = travel_timing_summary(travel_trials.assign(session="pooled"))
    sections, coefficients = build_report(blocks, choices, conflict, route_conflicts(blocks, designs), ranks)
    append_first_pass(sections, blocks, reaction_comparisons, pooled_reaction, travel_summary,
                      pooled_travel)
    plot_route_ranks(ranks)
    plot_conflict_choices(conflict)
    plot_coefficients(coefficients)
    plot_comparisons(OUT, pooled_reaction)
    plot_route_travel_timing(OUT, pooled_travel)
    plot_whole_trial_motion(OUT, pooled_travel)
    REPORT_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for filename in REPORT_FIGURES:
        shutil.copyfile(OUT / filename, REPORT_FIGURE_DIR / filename)
    REPORT.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    coefficients.to_csv(OUT / "planning_logistic_coefficients.csv", index=False)
    ranks.to_csv(OUT / "route_ranks.csv", index=False)
    pooled_motion = pooled_reaction[pooled_reaction.metric.isin(MOTION_TIMES + MOTION_BAR_METRICS)]
    pd.concat([reaction_comparisons, pooled_motion], ignore_index=True).to_csv(
        OUT / "reaction_time_comparisons.csv", index=False,
    )
    travel_trials.to_csv(OUT / "route_travel_timing_trials.csv", index=False)
    pd.concat([travel_summary, pooled_travel], ignore_index=True).to_csv(
        OUT / "route_travel_timing_summary.csv", index=False,
    )
    print(REPORT)


if __name__ == "__main__":
    main()
