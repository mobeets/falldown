# Task and experiment design

Canonical design reference for the Falldown project. Behavioral and modeling
results are in [`behavioral_modeling_results.md`](behavioral_modeling_results.md);
the data format is in [`data_schema.md`](data_schema.md). Detailed design
history is archived in `docs/archive/design_2026-10/`.

---

## 1. The task

Each trial is a **1-2-1 sequence** of three levels:

```
[1 hole] entry  ->  [2 holes] choice  ->  [1 hole] goal
```

The ball falls continuously. The participant moves it left/right with button
presses (constant horizontal speed) and chooses one of the two holes at the
middle level.

Two path rules are computed for every candidate hole $h$:

$$
\text{greedy\_cost}(h)=|\text{entry}-h|
\qquad
\text{planning\_cost}(h)=|\text{entry}-h|+|h-\text{goal}|
$$

- **Greedy** chooses the hole that minimises the 1-step distance.
- **Planning** chooses the hole that minimises the 2-step distance.
- **Conflict trials** are those where the two rules prescribe different holes.
  `chose_planning` marks the 2-step-optimal choice.
- **Agree trials** are those where the rules prescribe the same hole; people are
  near-optimal there.

The task is continuous and all trials in the EMU sessions use drift camera mode.

---

## 2. Datasets

| dataset | participants | sequences | design |
|---|---|---|---|
| Cloud study | 18 retained | ~17,721 | 3 configs: `exp1_nodrift` (5), `exp3_altdrift` (9), `exp3_alldrift` (4) |
| EMU intracranial | 2 patients, 4 sessions | 3,640 (910 × 4) | all-drift; 77–124 MTL units per session |

Cloud configs differ in threat (follow vs drift) and environment statistics.
The all-drift cloud cohort is the closest behavioural match to the EMU sessions.
EMU recordings are mesial-temporal only (CA, amygdala, anterior hippocampus,
hippocampal body); no PFC/ACC.

Data format, fields, and analysis patterns: [`data_schema.md`](data_schema.md).

---

## 3. Experiment variants

### 3.1 One-trial-per-block EMU configs

Two configs put every test trial in its own block:

| config | test trials | training | camera | seed | estimated duration |
|---|---|---|---|---|---|
| `emu_experiment_300_blocks.json` | 300 | first 4 blocks of `emu_experiment_7-29.json` | drift | 20261020 | ~12 min |
| `emu_experiment_500_blocks.json` | 500 | same | drift | 20261020 | ~20 min |

Trials are sampled without replacement from the 910 existing 1-2-1 trial sets,
ordered by original index. Only the first test block carries instructions.
Archived detail: `archive/design_2026-10/emu_300_block_experiment.md`,
`emu_500_block_experiment.md`.

### 3.2 Shared-geometry variants (Tier 1.1)

The current pool has **0 shared `(1-step, 2-step)` geometry cells** between the
greedy and planning choices: the two policies never produce the same path
lengths. Choice is therefore collinear with post-choice kinematics, and the
confound cannot be removed by level *selection*.

| variant | conflict trials | shared cells | fraction matched | note |
|---|---|---|---|---|
| current pool | 5000 | 0 | 0.00 | confounded by construction |
| `symmetric1step` | 196 | 13 | 0.37 | 1-step matched; greedy becomes a tie-break |
| `three_hop` | 400 | 5 | 0.15 | weakest matching |
| `cue_goal` | 222 | 11 | 0.53 | geometries identical; target signalled by cue |
| `matched_pairs` | 0 | — | — | **impossible** under the 1-step greedy rule |

**Recommendation.** For a definitive separation of policy from kinematics, use
`cue_goal`: the two options are geometrically identical, so any remaining
difference is not path geometry. Cost: the decision variable becomes a cue, not
a geometric plan. If the geometric planning rule must be kept, use
`symmetric1step` with a pre-registered tie-break, accepting partial matching.
A true matched-pair design requires a rule change (e.g., reward at the second
step) so that greedy is no longer defined by the shorter 1-step.

Generator: `tools/level_generation/generating_levels_sharedgeom.py`.
Validation: `analysis/shared_geometry_validation.py`.
Archived detail: `archive/design_2026-10/shared_geometry_design.md`.

### 3.3 Redesign portfolio

The redesign plan collects designs that change the **dimensions** of the task
rather than only the level geometry:

- depth of planning (deeper horizons, multi-step lookahead);
- an independent deliberation-time measure (remove the continuous-fall
  confound);
- value/reward rather than speed only;
- uncertainty and stochastic transitions;
- where and when the plan is read out (pre-commitment epoch, PFC/ACC coverage).

One concrete design is D1, a **fixed-kinematics value choice** ("two gates"),
which removes the plan≡kinematics confound by making the motor trajectory
identical across options. The full portfolio is archived in
`archive/design_2026-10/task_redesign_plan.md`.

The **multi-step** extension — a 1-2-2-2-1 chain whose full path set (2x2x2 =
8) makes downstream consequences measurable, with the conditional-choice and
successor-representation analysis plan — is specified in
[`multistep/multistep_design.md`](multistep/multistep_design.md).

---

## 4. Design facts that constrain interpretation

1. **Plan ≡ kinematics** in the current task: 0/48 exact shared geometry cells
   online, 0/35 in EMU. Any planning-vs-greedy comparison after the choice is
   confounded by the trajectory.
2. **RT is transport, not deliberation**: the airborne component is fixed
   (202–219 ms) and the entire RT trade-off is horizontal roll distance; dwell
   is negligible. See `behavioral_modeling_results.md` §2.
3. **No pre-decision planning signal** survives at fine resolution; the clean
   neural target is the choice-independent geometry variable (`conflict_mag`).
4. **Threat is coupled to camera height** in the current design; a clean threat
   manipulation would require a separate design.
5. **MTL only**: no PFC/ACC, so a null pre-decision result may be a coverage
   limit as well as a computation limit.

---

## 5. Related documents

- Results: [`behavioral_modeling_results.md`](behavioral_modeling_results.md),
  [`neural_movement_gain.md`](neural_movement_gain.md)
- Methods: [`neural_methods.md`](neural_methods.md)
- Data format: [`data_schema.md`](data_schema.md)
- Archive: `docs/archive/design_2026-10/`
