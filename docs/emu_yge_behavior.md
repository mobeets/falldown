# YGE behavioral results for sessions 0180 and 0189

Each session contains 600 test mazes, with matching test IDs, layouts, and presentation order. Practice and the duplicate 0180 export are excluded. Both sessions are from the same participant. All 1,200 observed routes were legal under the task's recorded path model. Summary figures pool the two runs. Tables provide run-specific breakdowns, and the trajectory examples overlay matched decisions from both runs.

## Completed-route rank by total distance

Each test maze contributes one completed route. Rank is one plus the number of legal routes with strictly lower total horizontal distance from entry to goal. Rank 1 is minimum distance. Equal-cost routes share a rank, so a four-route maze with costs of 8, 8, 10, and 12 segments has ranks 1, 1, 3, and 4. Layouts with ties can skip ranks. The forced mazes are shown in the table as a reference.

![Pooled completed-route ranks for mazes with two, three, or four reachable routes](figures/yge_behavior/route_optimality_ranks.png)

*Each panel uses all test mazes with that many reachable routes. Rank 1 is the shortest route. Equal-cost routes share a rank.*

| Run | Reachable routes | Mazes | Rank 1 | Rank 2 | Rank 3 | Rank 4 | Mazes with cost ties |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0180 | 1 | 200 | 200/200 (100.0%) | — | — | — | 0 |
| 0180 | 2 | 200 | 145/200 (72.5%) | 55/200 (27.5%) | — | — | 0 |
| 0180 | 3 | 100 | 72/100 (72.0%) | 22/100 (22.0%) | 6/100 (6.0%) | — | 47 |
| 0180 | 4 | 100 | 53/100 (53.0%) | 24/100 (24.0%) | 17/100 (17.0%) | 6/100 (6.0%) | 41 |
| 0189 | 1 | 200 | 200/200 (100.0%) | — | — | — | 0 |
| 0189 | 2 | 200 | 142/200 (71.0%) | 58/200 (29.0%) | — | — | 0 |
| 0189 | 3 | 100 | 75/100 (75.0%) | 23/100 (23.0%) | 2/100 (2.0%) | — | 47 |
| 0189 | 4 | 100 | 54/100 (54.0%) | 22/100 (22.0%) | 24/100 (24.0%) | 0/100 (0.0%) | 41 |

In a 1-2-2-1 maze, D1 leaves a set of possible continuations. The best rank still available after D1 is the rank of the cheapest route through that first hole, using the original maze-wide ranking. The completed rank then records what happened at D2. Some D1 branches leave a single continuation.

| Run | Reachable routes | D1 kept rank 1 available | Finished rank 1 when D1 kept it available | Finished at best rank available after D1 |
| --- | --- | --- | --- | --- |
| 0180 | 3 | 80/100 (80.0%) | 72/80 (90.0%) | 90/100 (90.0%) |
| 0180 | 4 | 62/100 (62.0%) | 53/62 (85.5%) | 77/100 (77.0%) |
| 0189 | 3 | 82/100 (82.0%) | 75/82 (91.5%) | 93/100 (93.0%) |
| 0189 | 4 | 57/100 (57.0%) | 54/57 (94.7%) | 76/100 (76.0%) |

[Per-maze route ranks](../analysis/emu_behavior_outputs/route_ranks.csv)

## Decision-level comparison of greedy and full planning

A strict conflict requires two reachable holes and a unique recommendation from each policy, with different recommended holes. Greedy minimizes the next horizontal move. Full planning minimizes total remaining horizontal travel to the goal. For the second decision in a 1-2-2-1 maze, both policies are recomputed from the hole actually taken at the first decision. Ties, agreements, and forced states are outside the denominator. The pooled decision row counts each eligible choice once, so a four-level maze can contribute two decisions.

At D1 in a 1-2-2-1 maze, greedy compares the distance from the entry hole to each D1 hole. Full planning compares the cheapest complete route through each D1 hole, including the moves from D1 to D2 and from D2 to the goal. A strict D1 disagreement means the nearer first hole leads to a longer route even if the participant takes its best D2 continuation.

In test maze 83, the ball enters through hole 8. Greedy recommends hole 10 because it is 2 segments away, while hole 2 is 6 segments away. The cheapest route through hole 10 costs 12 segments in total. The route through hole 2 via D2 hole 1 costs 8 segments, so full planning recommends hole 2. The D1 score records whether the first hole taken matched that recommendation. The eventual D2 choice can still change the completed route’s rank.

![Pooled planning choice rates by decision, with numerators and denominators](figures/yge_behavior/strict_conflict_choices.png)

*The dashed line marks equal use of the greedy and full-planning options. Labels give planning choices over eligible decisions.*

| Run | Decision | Chose planning |
| --- | --- | --- |
| 0180 | All eligible decisions | 92/182 (50.5%) |
| 0180 | 1-2-1 D1 | 56/100 (56.0%) |
| 0180 | 1-2-2-1 D1 | 15/44 (34.1%) |
| 0180 | 1-2-2-1 D2 | 21/38 (55.3%) |
| 0189 | All eligible decisions | 87/184 (47.3%) |
| 0189 | 1-2-1 D1 | 56/100 (56.0%) |
| 0189 | 1-2-2-1 D1 | 15/44 (34.1%) |
| 0189 | 1-2-2-1 D2 | 16/40 (40.0%) |

At the whole-maze level, a strict disagreement means there is no route shared by the tie-inclusive greedy route set and the full-planning route set. On some 1-2-2-1 layouts a participant can take a route consistent with neither policy.

| Run | Structure | Planning route | Greedy route | Neither |
| --- | --- | --- | --- | --- |
| 0180 | All eligible mazes | 77/159 (48.4%) | 70 | 12 |
| 0180 | 1-2-1 | 56/100 (56.0%) | 44 | 0 |
| 0180 | 1-2-2-1 | 21/59 (35.6%) | 26 | 12 |
| 0189 | All eligible mazes | 77/159 (48.4%) | 75 | 7 |
| 0189 | 1-2-1 | 56/100 (56.0%) | 44 | 0 |
| 0189 | 1-2-2-1 | 21/59 (35.6%) | 31 | 7 |

## Descriptive logistic regression for all 1-2-1 mazes

One model pools all 400 choices across the two runs, using shared slopes and a separate baseline right-choice bias for each run. The outcome is whether the participant chose the right hole. The predictors are the left-minus-right immediate cost (`L1-R1`), the left-minus-right full-route cost (`L1+L2-R1-R2`), and the intended direction from spawn to the entry hole, coded left as −1 and right as +1 before standardization.

All three predictors are centered and scaled by their standard deviation across the 400 choices. The coefficients describe conditional changes in right-choice log odds on a common scale. Positive distance coefficients favor the cheaper side. A positive direction coefficient favors the side the ball was intended to travel toward on entry. The confidence intervals cluster the two observations of each of the 200 matched layouts.

![Standardized one-step, full-route, and incoming-direction coefficients](figures/yge_behavior/planning_logistic_coefficients.png)

*Points show the log-odds change per predictor standard deviation. Whiskers show 95% layout-clustered confidence intervals.*

| Term | Coefficient | Clustered SE | 95% CI |
| --- | --- | --- | --- |
| const | -0.282 | 0.182 | [-0.638, 0.075] |
| L1-R1 | 0.671 | 0.150 | [0.378, 0.965] |
| L1+L2-R1-R2 | 1.596 | 0.198 | [1.208, 1.984] |
| Incoming direction | 0.856 | 0.147 | [0.567, 1.145] |
| Run 0189 | 0.170 | 0.234 | [-0.289, 0.630] |
| Two-step minus one-step | 0.924 | 0.227 | [0.480, 1.368] |

The full-route coefficient was larger than the immediate-distance coefficient. Incoming direction also predicted choice after accounting for both distance terms. These slopes describe this participant’s choices across the two runs.

The pooled model log likelihood was -179.951. [Regression coefficients](../analysis/emu_behavior_outputs/planning_logistic_coefficients.csv)

## Reaction time and route efficiency

Reaction time is the interval from first unpause to the logged onset of horizontal motion. The maze was visible before unpause, so some planning can take place before the clock starts.

Planning demand is assigned from the maze before looking at the participant's choices. Each lookahead policy selects a hole and replans at the next platform. One step is sufficient if all greedy routes are shortest. Two steps are needed if no greedy route is shortest and all routes predicted by two-step lookahead are shortest. Three steps are needed if neither shorter horizon can produce a shortest route. A maze is tie-dependent if the shortest horizon that can reach the optimum also predicts a longer route.

![Block-start reaction time by planning demand in one-choice and two-choice mazes](figures/yge_behavior/reaction_time.png)

*Markers show medians and whiskers show the 25th to 75th percentiles. Each panel compares planning demand within the same maze structure. Tie-dependent layouts have their own group.*

| Run | Structure | Planning demand | N | Median [IQR] (ms) |
| --- | --- | --- | --- | --- |
| 0180 | 1-2-1 | One step sufficient | 100 | 583.2 [495.9, 666.7] |
| 0180 | 1-2-1 | Two steps needed | 100 | 550.0 [499.9, 621.0] |
| 0180 | 1-2-2-1 | One step sufficient | 111 | 566.6 [491.7, 658.2] |
| 0180 | 1-2-2-1 | Two steps needed | 25 | 533.4 [483.1, 616.7] |
| 0180 | 1-2-2-1 | Three steps needed | 27 | 566.6 [474.9, 616.5] |
| 0180 | 1-2-2-1 | Tie-dependent | 37 | 583.1 [533.2, 633.4] |
| 0189 | 1-2-1 | One step sufficient | 100 | 549.7 [483.3, 583.2] |
| 0189 | 1-2-1 | Two steps needed | 100 | 533.2 [499.8, 583.1] |
| 0189 | 1-2-2-1 | One step sufficient | 111 | 533.2 [474.9, 566.9] |
| 0189 | 1-2-2-1 | Two steps needed | 25 | 549.8 [416.6, 583.1] |
| 0189 | 1-2-2-1 | Three steps needed | 27 | 533.2 [491.5, 591.7] |
| 0189 | 1-2-2-1 | Tie-dependent | 37 | 533.2 [499.7, 566.5] |

The block-start reaction times show no consistent increase with required lookahead. In both runs, 1-2-1 mazes requiring two steps had shorter median reaction times than those where one step sufficed. In 1-2-2-1 mazes the one-step and three-step groups had the same median to the nearest millisecond in both runs. [Planning-demand summaries by route count and spawn direction](../analysis/emu_behavior_outputs/planning_reaction_time.csv)

### Timing and route efficiency by logged condition

Active duration runs from first unpause to the final hole pass. A minimum-distance route is any route in the optimal set.

| Run | Structure | Condition | N | Reaction median [IQR] (ms) | Active median (ms) | Optimal routes | Mean excess segments |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0180 | 1-1-1 | forced | 200 | 566.6 [500.1, 654.2] | 2608.4 | 200/200 (100.0%) | 0.00 |
| 0180 | 1-2-1 | agree | 100 | 583.2 [495.9, 666.7] | 2200.0 | 89/100 (89.0%) | 0.52 |
| 0180 | 1-2-1 | conflict | 100 | 550.0 [499.9, 621.0] | 2508.4 | 56/100 (56.0%) | 1.04 |
| 0180 | 1-2-2-1 | agree_agree | 86 | 583.1 [500.0, 666.4] | 2558.3 | 66/86 (76.7%) | 1.44 |
| 0180 | 1-2-2-1 | agree_conflict | 15 | 583.0 [508.2, 591.7] | 2816.9 | 11/15 (73.3%) | 0.93 |
| 0180 | 1-2-2-1 | conflict_agree | 80 | 550.0 [495.7, 616.5] | 2891.6 | 39/80 (48.8%) | 1.82 |
| 0180 | 1-2-2-1 | conflict_conflict | 19 | 549.9 [491.5, 641.7] | 2966.8 | 9/19 (47.4%) | 1.26 |
| 0189 | 1-1-1 | forced | 200 | 533.2 [483.2, 583.3] | 2499.8 | 200/200 (100.0%) | 0.00 |
| 0189 | 1-2-1 | agree | 100 | 549.7 [483.3, 583.2] | 1941.7 | 86/100 (86.0%) | 0.64 |
| 0189 | 1-2-1 | conflict | 100 | 533.2 [499.8, 583.1] | 2274.9 | 56/100 (56.0%) | 1.12 |
| 0189 | 1-2-2-1 | agree_agree | 86 | 533.0 [466.6, 566.8] | 2391.7 | 67/86 (77.9%) | 1.21 |
| 0189 | 1-2-2-1 | agree_conflict | 15 | 533.2 [508.2, 550.0] | 2533.3 | 9/15 (60.0%) | 0.93 |
| 0189 | 1-2-2-1 | conflict_agree | 80 | 533.3 [499.7, 570.8] | 2825.2 | 40/80 (50.0%) | 1.95 |
| 0189 | 1-2-2-1 | conflict_conflict | 19 | 533.2 [458.1, 575.0] | 2499.9 | 13/19 (68.4%) | 0.74 |

Within 1-2-2-1 mazes, four-route layouts had median reaction times about 33 ms shorter than three-route layouts in both sessions. The difference also appeared in both directions on one-segment spawns. Agreement-versus-conflict reaction-time differences varied across sessions and entry directions. [Spawn-matched comparison table](../analysis/emu_behavior_outputs/reaction_time_contrasts.csv)

### Reaction time by completed route

The figure compares blocks that ended on a shortest route with blocks that ended on any longer route. Rank uses total horizontal travel from entry to goal, and equal-cost routes share a rank. Excess travel is the completed route's cost minus the shortest route's cost. The exact-rank table includes forced mazes as a reference.

![Pooled reaction time for shortest and longer routes by reachable route count](figures/yge_behavior/reaction_time_by_route.png)

*Points are medians, whiskers span the interquartile range, and labels give pooled sample sizes. Figures in this section include all spawn offsets.*

| Run | Structure | Reachable routes | Rank | N | Excess segments, mean [min, max] | Reaction median [IQR] (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 0180 | 1-1-1 | 1 | 1 | 200 | 0.00 [0, 0] | 566.6 [500.1, 654.2] |
| 0180 | 1-2-1 | 2 | 1 | 145 | 0.00 [0, 0] | 566.7 [516.4, 650.1] |
| 0180 | 1-2-1 | 2 | 2 | 55 | 2.84 [2, 10] | 549.9 [466.7, 616.8] |
| 0180 | 1-2-2-1 | 3 | 1 | 72 | 0.00 [0, 0] | 583.0 [499.9, 666.5] |
| 0180 | 1-2-2-1 | 3 | 2 | 22 | 2.91 [2, 6] | 599.9 [554.0, 633.2] |
| 0180 | 1-2-2-1 | 3 | 3 | 6 | 5.00 [2, 8] | 583.3 [520.9, 608.4] |
| 0180 | 1-2-2-1 | 4 | 1 | 53 | 0.00 [0, 0] | 550.1 [483.2, 633.3] |
| 0180 | 1-2-2-1 | 4 | 2 | 24 | 3.42 [2, 12] | 533.4 [449.8, 599.9] |
| 0180 | 1-2-2-1 | 4 | 3 | 17 | 5.06 [2, 10] | 549.7 [450.0, 616.6] |
| 0180 | 1-2-2-1 | 4 | 4 | 6 | 7.67 [4, 10] | 549.5 [525.1, 550.0] |
| 0189 | 1-1-1 | 1 | 1 | 200 | 0.00 [0, 0] | 533.2 [483.2, 583.3] |
| 0189 | 1-2-1 | 2 | 1 | 142 | 0.00 [0, 0] | 533.1 [483.1, 579.0] |
| 0189 | 1-2-1 | 2 | 2 | 58 | 3.03 [2, 10] | 558.2 [504.1, 600.0] |
| 0189 | 1-2-2-1 | 3 | 1 | 75 | 0.00 [0, 0] | 550.1 [516.4, 599.9] |
| 0189 | 1-2-2-1 | 3 | 2 | 23 | 2.96 [2, 6] | 533.3 [200.1, 575.1] |
| 0189 | 1-2-2-1 | 3 | 3 | 2 | 5.00 [4, 6] | 474.9 [445.8, 504.0] |
| 0189 | 1-2-2-1 | 4 | 1 | 54 | 0.00 [0, 0] | 500.0 [450.1, 533.4] |
| 0189 | 1-2-2-1 | 4 | 2 | 22 | 3.45 [2, 12] | 533.1 [487.3, 533.5] |
| 0189 | 1-2-2-1 | 4 | 3 | 24 | 5.58 [2, 10] | 541.5 [499.7, 616.6] |
| 0189 | 1-2-2-1 | 4 | 4 | 0 | — | — |

Shorter median reaction time accompanied shortest routes in three of the six run-by-layout comparisons. In three-route mazes, the direction reversed between runs. These are associations with eventual route quality. The participant could see the maze before unpause.

### Reaction time by first-choice recommendations

D1 compares the nearest hole with the hole that starts a shortest route to the goal. In 1-2-2-1 mazes, a second comparison uses the lowest-cost two-step continuation and the full route. Agreement and disagreement require both recommendations to be unique. A tie in either recommendation goes in the tie group. Each group is split by the completed route's quality, and forced states are excluded.

![First-choice reaction time by agreement, disagreement or tie, split by completed route quality](figures/yge_behavior/reaction_time_by_first_choice.png)

*Points are medians, whiskers span the interquartile range, and labels give the sample size. Zero indicates an empty group.*

For 1-2-1 mazes that ended on a shortest route, median reaction time was lower under nearest-versus-full disagreement in both runs. In 1-2-2-1 mazes the differences varied with route count and horizon comparison. Some groups were small, including one shortest finish under two-step-versus-full disagreement in the three-route layouts in run 0180.

### Movement timing at the second choice in 1-2-2-1 mazes

D2 compares the nearest hole with the hole on a shortest remaining route from the branch actually taken at D1. The figure uses the interval from the D1 hole pass to the D2 hole pass and, when contact was logged, the interval from first contact with the D2 platform to the D2 hole pass. These descriptive movement intervals use only branches with two reachable D2 holes. Block-start reaction time is grouped by the first-choice layout.

Both D2 figures use the same five labels. The recommendations depend on the branch actually taken at D1. The nearest recommendation minimizes the next horizontal move, and the shortest-remaining recommendation minimizes the combined travel to the D2 hole and then to the goal.

- **Agree** means both policies uniquely recommend the same D2 hole. This group includes either hole the participant actually chose.
- **Disagree** means each policy uniquely recommends a different D2 hole. This is the full set of strict D2 conflicts.
- **Tie** means at least one policy gives the two reachable D2 holes equal cost.
- **Greedy** is the subset of strict conflicts where the participant passed through the nearer hole.
- **Planning** is the subset of strict conflicts where the participant passed through the D2 hole on the shortest remaining route.

![Second-choice movement times by recommendation agreement and by option chosen in conflicts](figures/yge_behavior/movement_time_by_second_choice.png)

*Points are medians, whiskers span the interquartile range, and labels give the number of decisions with each timing measure. The last two groups subdivide strict disagreement by the hole chosen.*

| Run | Reachable routes | Strict conflicts | Chose nearest | Chose shortest remaining |
| --- | --- | --- | --- | --- |
| 0180 | 3 | 14 | 4/14 (28.6%) | 10/14 (71.4%) |
| 0180 | 4 | 24 | 13/24 (54.2%) | 11/24 (45.8%) |
| 0189 | 3 | 16 | 4/16 (25.0%) | 12/16 (75.0%) |
| 0189 | 4 | 24 | 20/24 (83.3%) | 4/24 (16.7%) |

Within strict D2 conflicts, both median movement intervals were longer when the participant chose the shortest remaining route in each run and layout. The nearest recommendation minimizes the immediate horizontal move, so these intervals also reflect travel distance.

For each interval, the travel baseline is the minimum horizontal distance in pixels needed to clear the chosen hole, divided by the configured speed of 737.28 pixels per second. The clearance calculation leaves one ball radius on either side of the ball center, and the distance is zero if the ball is already aligned. Pass-to-pass timing uses the logged D1 pass position. Contact-to-pass timing uses the first recorded position after D2 platform contact when a frame is available by the D2 pass.

The adjusted figure subtracts the travel baseline from the observed interval on each decision. The remaining time can include falling, movement corrections, and pauses.

![Second-choice time beyond minimum horizontal travel by recommendation and choice](figures/yge_behavior/travel_adjusted_time_by_second_choice.png)

*Points are medians, whiskers span the interquartile range, and labels show the number of decisions with each adjusted timing measure.*

After the adjustment, the strict-conflict medians for the two chosen options were within 41 ms for both measures in three-route mazes. In four-route mazes, choosing the shortest remaining route was still associated with longer median adjusted intervals. The pass-to-pass differences were 203 ms in run 0180 and 659 ms in run 0189. The contact-to-pass differences were 132 ms and 558 ms, respectively.

The grouped CSV repeats the comparisons for one-segment spawns by intended entry direction. For three-route mazes, the shortest-route group had a higher median reaction time on left entries in both runs. On right entries, the direction of the difference varied by run. In 1-2-1 mazes that ended on a shortest route, median reaction time under nearest-versus-full disagreement was lower on right entries in both runs and differed by less than 1 ms on left entries in run 0180.

In the CSV, `n` counts blocks or decisions in a group and `timed_n` counts those with the specified timing measure. Empty groups have no CSV row. [Grouped reaction and movement timing](../analysis/emu_behavior_outputs/reaction_time_comparisons.csv)

#### Stationary and opposite-direction time at D2

For each D2 decision, time is summed over recorded frame intervals. An axis is treated as still when the ball moves at most 0.05 pixels between frames. Stationary time requires both axes to be still. Time without horizontal motion also includes vertical falling. Opposite-direction time counts horizontal movement against the direction from the D1 hole to the D2 hole the participant ultimately used.

![Stacked mean D1-to-D2 movement times with necessary horizontal travel at the top](figures/yge_behavior/motion_durations_by_second_choice.png)

*Each bar adds up to the mean D1-to-D2 time per decision. The top segment is necessary horizontal travel, estimated as the minimum distance from the D1 pass position to clear the chosen D2 hole divided by maximum horizontal speed. The difference between measured time moving in the route direction and that minimum is shown as additional motion. The table sums motion times across decisions. Greedy and Planning subdivide Disagree.*

| Reachable routes | Group | N | Stationary total (s) | No horizontal motion total (s) | Opposite-direction total (s) | Any opposite motion |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | Agree | 63 | 2.15 | 3.23 | 2.65 | 24/63 (38.1%) |
| 3 | Disagree | 30 | 0.95 | 2.18 | 0.82 | 9/30 (30.0%) |
| 3 | Tie | 31 | 1.58 | 2.22 | 1.20 | 14/31 (45.2%) |
| 3 | Greedy | 8 | 0.18 | 0.55 | 0.05 | 2/8 (25.0%) |
| 3 | Planning | 22 | 0.77 | 1.63 | 0.77 | 7/22 (31.8%) |
| 4 | Agree | 126 | 15.05 | 17.22 | 7.52 | 26/126 (20.6%) |
| 4 | Disagree | 48 | 2.35 | 3.77 | 2.65 | 17/48 (35.4%) |
| 4 | Tie | 26 | 1.05 | 1.57 | 0.65 | 7/26 (26.9%) |
| 4 | Greedy | 33 | 0.83 | 1.82 | 0.68 | 4/33 (12.1%) |
| 4 | Planning | 15 | 1.52 | 1.95 | 1.97 | 13/15 (86.7%) |

In four-route mazes, the Planning group had medians of 83 ms stationary and 100 ms moving opposite the completed route, compared with 0 ms for both measures in the Greedy group. Opposite motion occurred in 13 of 15 Planning choices and 4 of 33 Greedy choices. In three-route mazes, both groups had median opposite-direction times of zero.

The grouped CSV includes both D1-pass-to-D2-pass and platform-contact-to-D2-pass windows, with pooled and per-run results. Its `total_ms` column sums time across a group, and `positive_n` counts decisions with any time in that motion state. [Grouped motion and reaction timing](../analysis/emu_behavior_outputs/reaction_time_comparisons.csv)

## Whole-route timing beyond minimum horizontal travel

For each completed route, the baseline starts at the recorded spawn position and finds the shortest horizontal distance through the chosen holes in level order, including the entry and goal holes. The ball center must clear each opening by its radius. Dividing that distance by the configured maximum horizontal speed of 737.28 pixels per second gives the minimum horizontal travel time.

The same baseline is subtracted from unpause-to-final-pass time and from first-movement-to-final-pass time. Their difference is the block-start reaction time. The baseline accounts for horizontal travel at top speed. Time beyond it can include falling, corrections, and pauses.

![Time beyond minimum horizontal travel by completed route quality](figures/yge_behavior/route_travel_timing.png)

*Points show medians, whiskers span the interquartile range, and labels give the number of trials. Shortest and longer routes use the original entry-to-goal ranks. Both CSVs also include forced mazes.*

The table subtracts the shortest-route group’s median time beyond the minimum from the longer-route group’s median.

| Run | Structure | Reachable routes | Unpause-to-pass gap (ms) | Movement-to-pass gap (ms) |
| --- | --- | --- | --- | --- |
| 0180 | 1-2-1 | 2 | +79.2 | +34.9 |
| 0180 | 1-2-2-1 | 3 | +186.7 | +70.0 |
| 0180 | 1-2-2-1 | 4 | +171.3 | +358.6 |
| 0189 | 1-2-1 | 2 | +196.4 | +43.2 |
| 0189 | 1-2-2-1 | 3 | -123.3 | +155.7 |
| 0189 | 1-2-2-1 | 4 | +156.5 | +66.0 |

From first movement to final pass, longer routes had higher median time beyond the minimum in all six run-by-layout comparisons. The median gaps ranged from 35 to 359 ms. Including the time before first movement reversed the gap for three-route mazes in run 0189.

### Whole-trial motion from unpause to the final pass

The motion analysis uses the same 0.05 px frame-to-frame threshold as D2. Each leg starts at spawn or the previous hole pass. Opposite-direction time is measured against the direction of the next hole actually taken, so a turn required by the route counts as motion along it. When two successive holes share a column, lateral motion counts as other horizontal motion. Stationary time includes any still time before first movement. Vertical-only time includes falling without horizontal motion.

![Whole-trial stacked motion times by completed route quality](figures/yge_behavior/whole_trial_motion_by_route.png)

*Each bar is a pooled mean from unpause to the final pass. Necessary horizontal travel is the chosen-route minimum at the top of the stack. Other horizontal motion is the remaining horizontal time after subtracting the minimum and opposite-direction time.*

In four-route mazes, longer routes took 752 ms more on average. Their minimum horizontal travel was 688 ms greater, while mean opposite-direction time was about 30 ms higher and mean stationary time was about 32 ms lower.

### Whole-trial timing by first-choice recommendations

The groups compare nearest and full-route recommendations at D1. Greedy and Planning subdivide strict disagreement by the D1 hole taken. In 1-2-2-1 mazes, a Planning choice at D1 keeps a shortest route available. The eventual D2 choice still determines the completed route.

![Whole-trial stacked motion times by first-choice recommendations](figures/yge_behavior/whole_trial_motion_by_first_choice.png)

*The outcome covers the entire trial. Groups and counts are determined at D1, with both runs pooled.*

| Reachable routes | D1 group | N | Median total (ms) | Median beyond minimum (ms) | Median block-start RT (ms) |
| --- | --- | --- | --- | --- | --- |
| 2 | Agree | 200 | 2100 | 1145 | 550 |
| 2 | Disagree | 200 | 2400 | 977 | 533 |
| 2 | Greedy | 88 | 2767 | 1109 | 558 |
| 2 | Planning | 112 | 2067 | 859 | 533 |
| 3 | Agree | 100 | 2533 | 1316 | 567 |
| 3 | Disagree | 32 | 2875 | 1085 | 583 |
| 3 | Tie | 68 | 2650 | 1309 | 550 |
| 3 | Greedy | 16 | 3017 | 1085 | 600 |
| 3 | Planning | 16 | 2550 | 1084 | 566 |
| 4 | Agree | 88 | 2392 | 1023 | 517 |
| 4 | Disagree | 56 | 2942 | 1151 | 533 |
| 4 | Tie | 56 | 2734 | 1162 | 533 |
| 4 | Greedy | 42 | 3000 | 1189 | 525 |
| 4 | Planning | 14 | 2333 | 1015 | 550 |

Within strict D1 conflicts, the Planning group finished sooner in all three layouts by median total time. After subtracting the chosen-route minimum, the three-route medians were nearly equal at 1,084 ms for Planning and 1,085 ms for Greedy. The gaps remained about 250 ms in 1-2-1 and 174 ms in four-route mazes.

### Whole-trial timing by second-choice recommendations

![Whole-trial stacked motion times by second-choice recommendations](figures/yge_behavior/whole_trial_motion_by_second_choice.png)

*The outcome covers the entire trial. Groups and counts use the recommendations available at D2 from the branch actually taken at D1.*

In four-route mazes with a strict D2 conflict, the Planning group had a lower median total trial time than the Greedy group (2,734 versus 3,083 ms). Its median time beyond minimum travel was higher (1,206 versus 1,071 ms). These groups were formed after the first choice, and the whole-trial times also include that earlier movement.

The grouped CSV also includes logged conditions, planning demand, and two-step versus full-route recommendations at D1 in 1-2-2-1 mazes.

[Per-trial minimum travel and timing](../analysis/emu_behavior_outputs/route_travel_timing_trials.csv) · [Grouped whole-trial timing and motion](../analysis/emu_behavior_outputs/route_travel_timing_summary.csv)

## Two-decision mazes

| Run | Two-option D2 | Mean D1 excess segments | Mean D2 excess segments | Best D2 after costly D1, when D2 had two options |
| --- | --- | --- | --- | --- |
| 0180 | 158/200 (79.0%) | 0.92 | 0.62 | 30/46 (65.2%) |
| 0189 | 166/200 (83.0%) | 0.99 | 0.45 | 30/51 (58.8%) |

The full route repeated on 123/200 (61.5%) matched 1-2-2-1 layouts. D1 repeated on 151/200 (75.5%). D2 repeated on 98/126 (77.8%) layouts with the same D1 branch and two reachable D2 options in both sessions. [Repeatability table](../analysis/emu_behavior_outputs/repeatability.csv) · [Decision timing](../analysis/emu_behavior_outputs/timing_by_decision.csv) · [D2 by D1 branch](../analysis/emu_behavior_outputs/d2_by_branch.csv)

![Reaction time, active duration, and optimal-route rates across packets](figures/yge_behavior/packet_trends.png)

*Each point pools the same ten-packet window from both runs. The upper row compares reaction times by planning demand in choice mazes, pooling two and three steps and leaving out tie-dependent mazes. The bottom row shows active duration for forced mazes and the proportion of minimum-distance routes for all choice mazes.*

## Sustained changes of direction

The detector required an approach toward one reachable hole and then the other, each covering at least a quarter of a segment over at least 50 ms of moving time, followed by passage through the second hole. Improvement is scored by the decrease in the minimum remaining travel cost through the chosen hole. These are observable trajectory changes.

![Switch frequency and counts of improved, tied, and worsened decisions](figures/yge_behavior/switch_outcomes.png)

*Switch frequency uses decisions with a reachable hole on either side. The outcome counts score how the switch changed the minimum remaining route distance.*

| Run | Structure | Decision | Switches / eligible | Improved / switches | Tied | Worsened |
| --- | --- | --- | --- | --- | --- | --- |
| 0180 | 1-2-1 | D1 | 37/200 (18.5%) | 30/37 (81.1%) | 0 | 7 |
| 0180 | 1-2-2-1 | D1 | 23/200 (11.5%) | 15/23 (65.2%) | 4 | 4 |
| 0180 | 1-2-2-1 | D2 | 26/158 (16.5%) | 16/26 (61.5%) | 2 | 8 |
| 0189 | 1-2-1 | D1 | 24/200 (12.0%) | 20/24 (83.3%) | 0 | 4 |
| 0189 | 1-2-2-1 | D1 | 19/200 (9.5%) | 14/19 (73.7%) | 4 | 1 |
| 0189 | 1-2-2-1 | D2 | 17/166 (10.2%) | 14/17 (82.4%) | 1 | 2 |

Across both runs, 109/146 (74.7%) switches reduced remaining route cost. In 1-2-2-1 mazes, 59/85 (69.4%) improved. The stricter half-segment and 100 ms rule gave 33/49 (67.3%) improvements in those mazes. Excluding approaches that entered the initial hole's horizontal span gave 59/84 improvements. [Switch sensitivity table](../analysis/emu_behavior_outputs/switches_by_decision.csv)

![Matched ball trajectories from both runs showing a direct choice, improved and worsened switches, and a correction](figures/yge_behavior/example_trajectories.png)

*Each panel overlays the two runs for a matched maze and choice, with the same incoming and chosen holes. The teal band marks the chosen hole. Dashed lines mark each run’s qualifying switch onset.*

## Reproduction and data

From the repository root, run both commands in order.

```bash
.venv-analysis/bin/python analysis/emu_behavior.py
.venv-analysis/bin/python analysis/emu_planning_logistic.py
```

[Block data](../analysis/emu_behavior_outputs/blocks.csv) · [Decision data](../analysis/emu_behavior_outputs/decisions.csv) · [Level timing](../analysis/emu_behavior_outputs/level_timing.csv) · [Horizon counts](../analysis/emu_behavior_outputs/horizon_choices.csv) · [Planning-choice figure](figures/yge_behavior/planning_choices.png) · [Regression coefficients](../analysis/emu_behavior_outputs/planning_logistic_coefficients.csv)
