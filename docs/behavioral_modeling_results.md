# Behavioral and modeling results

Canonical results for the cloud study, the EMU behavioral data, and the
computational models. Neural results are in
[`neural_movement_gain.md`](neural_movement_gain.md); methods in
[`neural_methods.md`](neural_methods.md); task/design in
[`task_design.md`](task_design.md). Detailed derivations are archived in
`docs/archive/behavioral_2026-10/`.

---

## Summary

Planning in this task is a **graded, minority, environment-sensitive choice over
two-step path geometry**, not a slow deliberative state. People plan on roughly
a third of conflict trials, more when the block’s conflict rate is high, with no
latent strategy states, and with no decision-time cost once path geometry is
controlled. The planning/greedy RT difference is entirely horizontal transport;
the airborne fall is constant. The cloud model transfers to the EMU sessions,
and the EMU behavior sits inside the cloud distribution. Inverse temperature is
a real per-participant quantity; a height-dependent inverse temperature is not.

---

## 1. Datasets

| dataset | participants | sequences | design |
|---|---|---|---|
| Cloud | 18 retained | ~17,721 | 3 configs: `exp1_nodrift` (5), `exp3_altdrift` (9), `exp3_alldrift` (4) |
| EMU | 2 patients, 4 sessions | 3,640 (910 × 4) | all-drift; 77–124 MTL units |

The all-drift cloud cohort is the closest match to EMU. Cloud has no neural
data; EMU is all-drift only. The combination is a **task-level generalization**
plus within-EMU neural linkage, not a joint neural model.

---

## 2. How often do people plan?

| statistic | cloud | EMU |
|---|---|---|
| P(plan \| conflict) | **0.336** (0.130–0.464) | **0.262** (0.246–0.290) |
| P(optimal \| agree) | 0.67–0.93 | 0.86–0.90 |
| planning-weight reliability (split-half Spearman–Brown) | 0.93 | — |
| choice ICC by participant | **0.02** | — |

- Planning is a **minority, graded** policy; EMU prevalence sits inside the cloud
  range and matches the all-drift cohort almost exactly.
- **No latent strategy states:** GLM-HMM BIC selects K* = 1 for 18/18 cloud
  participants and 4/4 EMU runs. Forced K = 2 produces near-absorbing states.
- **Not strictly memoryless:** a one-sided “excess stay” test missed a small
  negative within-block lag-1 dependence (alternation), LPM β = −0.09,
  permutation p < 0.001.
- **Mostly within-person:** P(plan) is a reliable participant summary, but the
  choice ICC is only 0.02, so most choice variance is trial-level.
- **Block conflict rate:** the within-participant effect is **+0.30** (p = .03),
  not the +0.57 unweighted mean; the pooled GEE is n.s.
- **Threat:** cloud univariate effect −0.051 (p = .0008), but with block-level
  camera height it is −0.036 (p = .09). Threat and camera height are coupled;
  EMU is inconclusive.
- **Environment sensitivity:** positive within-subject in the cloud; **null in
  EMU** (all-drift only).

Archived detail: `archive/behavioral_2026-10/full_results_synthesis.md`,
`planning_synthesis.md`, `cross_dataset_findings.md`, `ancillary_results.md`.

---

## 3. What reaction times mean: transport, not deliberation

Trajectory decomposition (decision and execution intervals):

| cohort | choice | decision fall | decision roll | execution fall | execution roll |
|---|---|---|---|---|---|
| online | greedy | 213 ms | 294 px | 219 ms | 924 px |
| online | planning | 212 ms | 639 px | 210 ms | 202 px |
| EMU | greedy | 202 ms | 266 px | 205 ms | 1118 px |
| EMU | planning | 202 ms | 695 px | 202 ms | 192 px |

1. **Fall time is constant** (202–219 ms) across choices, cohorts and intervals.
2. **The RT trade-off is horizontal transport**: planning decisions are longer
   because the ball rolls farther; planning executions are shorter for the same
   reason.
3. **No dwell/deliberation pause**: hold time is 31–109 ms; planning−greedy
   differences are not significant.
4. **The decision/execution correlation is a Simpson’s paradox**: within a
   choice, `rt_decision` and `rt_exec` are weakly correlated; pooled across
   choices they are strongly negative because the choice sets are
   geometrically disjoint.
5. **The post-path residual is specification-dependent**, not momentum; under a
   spline it is n.s. (online +29 ms, p = .16; EMU sign flips).
6. **Geometry is almost perfectly separated**: 0/48 exact shared
   `(1-step, 2-step)` cells online, 0/35 in EMU.

Consequence: raw RT must not be read as deliberation time, and post-choice
neural decoding is confounded by the committed trajectory.

Archived detail: `archive/behavioral_2026-10/timing_decomposition.md`.

---

## 4. Computational models

### 4.1 DeepONet family

The modeling work builds a family of operator models for choice and RT:

- **CognitiveDeepONet** — the base project adaptation;
- **StrategyDeepONet** — a gated mixture of strategies;
- **StrategyDeepONetMultiTask** — choice + RT;
- **TimeBinnedStrategyDeepONet** — time-binned strategy gating;
- **HMM-StrategyDeepONet** — Markov-gated strategies.

The strategy scaling study was run with the full `fit_frac` grid. Transfer is
positive but modest: held-out accuracy 0.754 → 0.773; a matched logistic model
reaches 0.780. A multi-task RT-loss bug that collapsed choice to chance was
fixed.

Archived detail: `archive/behavioral_2026-10/deepOnet_writeup.md`,
`scaling_analysis_explanations.md`, `scaling_neural_analysis_multi_run.md`.

### 4.2 Inverse temperature

- Baseline inverse temperature is **real and stable**: greedy β ≈ **1.81**,
  planning β ≈ **1.11**; positive in 13/13 participants (p < 0.001).
- A **height-dependent** β is **not real**: the interaction is n.s. (greedy
  p = .28; planning p = .45), permutation p = .31/.45, and 5-fold CV is
  *worse* than a constant β (mean ΔLL −0.94 greedy, −1.18 planning).
- Earlier per-bin “significant” slopes were driven by the subset of participants
  covering all height bins and by overfitting.

Archived detail: `archive/behavioral_2026-10/inverse_temperature_y.md`.

### 4.3 Data artifacts

`repeated_trials_analysis.md` documents repeated/cloned trial records produced
by the save mechanism (e.g. the EA4EE5 case: 8 files, 21,690 repeats). These are
a logging artifact, not experimental repeats; analyses deduplicate by trial id.
Archived detail: `archive/behavioral_2026-10/repeated_trials_analysis.md`.

---

## 5. Cross-dataset linkage

| finding | status |
|---|---|
| prevalence inside cloud range | pass |
| model-based planning weight inside cloud range | pass |
| planning/greedy RT trade-off | pass |
| neural score adds choice information | pass (4/4) |
| pre-decision neural signal adds nothing | pass (4/4) |
| cloud model transfers to EMU | pass (accuracy 0.738) |
| neural matches model conflict | partial (strong YFZ, weak YGA) |
| behavioral threat effect | cloud pass; EMU inconclusive |
| environment sensitivity | cloud positive; **EMU null** |

The neural linkage is a case study (n = 2 patients), not a joint neural model.
EMU is all-drift, so there is no neural drift-vs-follow contrast.

Archived detail: `archive/behavioral_2026-10/cross_dataset_findings.md`.

---

## 6. Claim ledger (condensed)

| claim | status |
|---|---|
| Planning is graded, minority, environment-sensitive | **solid** (cloud) |
| No latent strategy states (K* = 1) | **solid** (18/18, 4/4) |
| Planning is an individual trait | **relabeled**: mostly within-person (ICC 0.02) |
| Environment adaptation | cloud solid; EMU absent |
| Threat reduces planning | cloud moderate; EMU inconclusive |
| Planning/greedy RT trade-off | **kinematic transport**, not deliberation |
| Post-path RT residual | **rejected** (specification-dependent) |
| Post-choice policy decode | real but consequence-dominated |
| Pre-decision planning signal | **absent** (4/4) |
| `conflict_mag` (choice-independent geometry) is encoded | **robust** |
| Neural adds choice info over geometry | solid (+0.06) |
| Cloud model transfers to EMU | solid |
| Distributed across MTL regions | solid |
| Continuous threat neural code | negative (timing confound) |
| Death code | exploratory (1/2 sessions) |

Archived detail: `archive/behavioral_2026-10/full_results_synthesis.md`,
`planning_synthesis.md`.

---

## 7. What follows for the task

Because plan and kinematics are collinear, no post-choice comparison can separate
them. The only clean routes are:

1. a **cue_goal** or **symmetric1step** shared-geometry design;
2. a **fixed-kinematics value choice** (D1) that makes the motor trajectory
   identical across options;
3. changing the task dimensions: planning depth, independent deliberation time,
   value/reward, uncertainty, and PFC/ACC coverage.

Full portfolio: `archive/design_2026-10/task_redesign_plan.md`; canonical design
reference: [`task_design.md`](task_design.md).

---

## 8. Caveats

- n = 2 EMU patients; individual-difference and transfer claims are a case
  study.
- EMU is all-drift; no neural drift-vs-follow contrast.
- Cloud `game_states` coverage is ~65% (logging artifact); early-block trials are
  under-sampled.
- Mixture-model parameters are unstable in both datasets; model-free summaries
  are preferred.
- Neural out-of-fold scores are per run and not unit-matched across runs.
