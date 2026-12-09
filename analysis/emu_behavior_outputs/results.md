# YGE behavioral results for sessions 0180 and 0189

Each session contains 600 test mazes, with matching test IDs, layouts, and presentation order. Practice and the duplicate 0180 export are excluded. Both sessions are from the same participant. All 1,200 observed routes were legal under the task's recorded path model.

## Planning choices when greedy and full planning disagree

A strict conflict requires two reachable holes and a unique recommendation from each policy, with different recommended holes. Greedy minimizes the next horizontal move. Full planning minimizes total remaining horizontal travel to the goal. For the second decision in a 1-2-2-1 maze, both policies are recomputed from the hole actually taken at the first decision. Ties, agreements, and forced states are outside the denominator. The pooled decision row counts each eligible choice once, so a four-level maze can contribute two decisions.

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

## Logistic regression with the original signed distance features

The model reproduces the two-predictor specification from [the earlier exploratory analysis](../exploratory_data_analysis.py#L656). It predicts the log odds of choosing right from an intercept, `L1-R1`, and `L1+L2-R1-R2`. Costs are in raw segments. A positive coefficient means larger left cost relative to right cost predicts a higher probability of choosing right.

`L1` and `R1` are immediate horizontal distances. `L2` and `R2` are the shortest legal next transition after the left or right choice, respectively. At D1 of a 1-2-2-1 maze, the two-step feature ends at the next choice platform. At D2 and in 1-2-1 mazes, two steps reach the goal. Thus the two-step feature can differ from the full-planning cost used to identify strict conflicts in the tables above.

Each run is fitted separately by unpenalized binomial logistic regression. The main fit uses all two-option decisions. Two additional fits restrict the sample to strict greedy-versus-full-plan conflicts and strict greedy-versus-two-step conflicts, respectively. All fits use the same right-choice outcome and predictors. The 95% Wald intervals use sandwich standard errors clustered by maze.

### All two-option decisions

| Run | Term | Coefficient | Clustered SE | 95% CI |
| --- | --- | --- | --- | --- |
| 0180 | const | 0.097 | 0.095 | [-0.090, 0.284] |
| 0180 | L1-R1 | 0.151 | 0.042 | [0.069, 0.234] |
| 0180 | L1+L2-R1-R2 | 0.256 | 0.032 | [0.194, 0.318] |
| 0189 | const | 0.019 | 0.106 | [-0.189, 0.228] |
| 0189 | L1-R1 | 0.195 | 0.039 | [0.119, 0.271] |
| 0189 | L1+L2-R1-R2 | 0.259 | 0.031 | [0.198, 0.320] |

### Strict greedy versus full planning conflicts

| Run | Term | Coefficient | Clustered SE | 95% CI |
| --- | --- | --- | --- | --- |
| 0180 | const | 0.126 | 0.163 | [-0.193, 0.445] |
| 0180 | L1-R1 | 0.223 | 0.079 | [0.069, 0.377] |
| 0180 | L1+L2-R1-R2 | 0.337 | 0.076 | [0.188, 0.486] |
| 0189 | const | -0.112 | 0.163 | [-0.431, 0.208] |
| 0189 | L1-R1 | 0.184 | 0.064 | [0.058, 0.309] |
| 0189 | L1+L2-R1-R2 | 0.228 | 0.061 | [0.108, 0.347] |

### Strict greedy versus two-step conflicts

| Run | Term | Coefficient | Clustered SE | 95% CI |
| --- | --- | --- | --- | --- |
| 0180 | const | 0.132 | 0.170 | [-0.201, 0.464] |
| 0180 | L1-R1 | 0.226 | 0.089 | [0.052, 0.401] |
| 0180 | L1+L2-R1-R2 | 0.345 | 0.084 | [0.180, 0.511] |
| 0189 | const | -0.037 | 0.161 | [-0.353, 0.278] |
| 0189 | L1-R1 | 0.123 | 0.074 | [-0.022, 0.269] |
| 0189 | L1+L2-R1-R2 | 0.167 | 0.071 | [0.028, 0.306] |

| Model | Run | Decisions | Test blocks | Log likelihood |
| --- | --- | --- | --- | --- |
| All two-option decisions | 0180 | 558 | 400 | -291.128 |
| All two-option decisions | 0189 | 566 | 400 | -289.657 |
| Strict greedy versus full planning conflicts | 0180 | 182 | 165 | -112.907 |
| Strict greedy versus full planning conflicts | 0189 | 184 | 166 | -119.709 |
| Strict greedy versus two-step conflicts | 0180 | 159 | 151 | -101.209 |
| Strict greedy versus two-step conflicts | 0189 | 161 | 153 | -108.914 |

## Reaction time and route efficiency

Reaction time is the interval from first unpause to the logged onset of horizontal motion. The maze was visible before unpause. Active duration runs from first unpause to the final hole pass. A minimum-distance route is any route in the optimal set.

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

Within 1-2-2-1 mazes, four-route layouts had median reaction times about 33 ms shorter than three-route layouts in both sessions. The difference also appeared in both directions on one-segment spawns. Agreement-versus-conflict reaction-time differences varied across sessions and entry directions. [Reaction-time figure](reaction_time.png) · [Spawn-matched comparison table](reaction_time_contrasts.csv)

## Two-decision mazes

| Run | Two-option D2 | Mean D1 excess segments | Mean D2 excess segments | Best D2 after costly D1, when D2 had two options |
| --- | --- | --- | --- | --- |
| 0180 | 158/200 (79.0%) | 0.92 | 0.62 | 30/46 (65.2%) |
| 0189 | 166/200 (83.0%) | 0.99 | 0.45 | 30/51 (58.8%) |

The full route repeated on 123/200 (61.5%) matched 1-2-2-1 layouts. D1 repeated on 151/200 (75.5%). D2 repeated on 98/126 (77.8%) layouts with the same D1 branch and two reachable D2 options in both sessions. [Repeatability table](repeatability.csv) · [Packet trends](packet_trends.png) · [Decision timing](timing_by_decision.csv) · [D2 by D1 branch](d2_by_branch.csv)

## Sustained changes of direction

The detector required an approach toward one reachable hole and then the other, each covering at least a quarter of a segment over at least 50 ms of moving time, followed by passage through the second hole. Improvement is scored by the decrease in the minimum remaining travel cost through the chosen hole. These are observable trajectory changes.

| Run | Structure | Decision | Switches / eligible | Improved / switches | Tied | Worsened |
| --- | --- | --- | --- | --- | --- | --- |
| 0180 | 1-2-1 | D1 | 37/200 (18.5%) | 30/37 (81.1%) | 0 | 7 |
| 0180 | 1-2-2-1 | D1 | 23/200 (11.5%) | 15/23 (65.2%) | 4 | 4 |
| 0180 | 1-2-2-1 | D2 | 26/158 (16.5%) | 16/26 (61.5%) | 2 | 8 |
| 0189 | 1-2-1 | D1 | 24/200 (12.0%) | 20/24 (83.3%) | 0 | 4 |
| 0189 | 1-2-2-1 | D1 | 19/200 (9.5%) | 14/19 (73.7%) | 4 | 1 |
| 0189 | 1-2-2-1 | D2 | 17/166 (10.2%) | 14/17 (82.4%) | 1 | 2 |

Across both runs, 109/146 (74.7%) switches reduced remaining route cost. In 1-2-2-1 mazes, 59/85 (69.4%) improved. The stricter half-segment and 100 ms rule gave 33/49 (67.3%) improvements in those mazes. Excluding approaches that entered the initial hole's horizontal span gave 59/84 improvements. [Switch sensitivity table](switches_by_decision.csv) · [Example trajectories](example_trajectories.png)

## Reproduction and data

From the repository root, run both commands in order.

```bash
.venv-analysis/bin/python analysis/emu_behavior.py
.venv-analysis/bin/python analysis/emu_planning_logistic.py
```

[Block data](blocks.csv) · [Decision data](decisions.csv) · [Level timing](level_timing.csv) · [Horizon counts](horizon_choices.csv) · [Planning-choice figure](planning_choices.png) · [Switch-outcome figure](switch_outcomes.png) · [Regression coefficients](planning_logistic_coefficients.csv)
