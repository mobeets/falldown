> **Superseded.** Archived 2026-10-27. Results consolidated into [`docs/neural_movement_gain.md`](../../neural_movement_gain.md) and [`docs/neural_methods.md`](../../neural_methods.md). Numbers here may be stale; use the canonical doc and the results ledger.

# The decision-time signal is a movement gain, not a clock

**Status: revised twice.** The first version described this signal as a
trial-level state that predicts decision time. Two later checks changed that:

1. The apparent “present from the start” result came from a window scaled to
   each trial’s own duration. With **fixed absolute windows** the gain does not
   predict duration early, and among trials longer than the window it predicts
   nothing at all.
2. The gain does not reset at trial boundaries and is not constant over the
   session. It is a fast, continuous, movement-linked modulation around a stable
   per-unit baseline.

What survives: there is a **global, all-unit sqrt-rate shift** that tracks the
ball’s motion. What does not: a clock, a prospective duration code, a
trial-locked state, or a condition representation.

Script: `analysis/neural_duration_gain.py`
Outputs: `analysis/neural_outputs/<run>/duration_gain.csv`,
`aggregate/duration_gain.csv`, `aggregate/duration_gain_aggregate.csv`,
`figures/fig_duration_gain_profile_aggregate.png`,
`figures/fig_duration_gain_control_aggregate.png`,
`figures/fig_duration_gain_regions_aggregate.png`.

---

## Definition

For trial *t* and unit *u*, over entry+50 ms → choice:

```
A[t, u] = z_u( sqrt( rate[t, u] ) )     # standardized per unit across trials
gain[t] = mean_u A[t, u]                # one scalar per trial/window
```

The gain is one scalar per trial or window. Because every unit is z-scored, the
session-wide constant component is absorbed into the baseline; only the
fluctuation is measurable.

## What the gain is

A **common shift in variance-stabilised (sqrt-rate) space**, shared by every
unit:

| property | value (4 sessions) |
|---|---|
| units with positive unit-level ρ(rate, duration) | **100%** |
| PC1 variance explained | 11.8 ± 2.2% |
| PC1 loading-sign agreement | **100%** |
| \|ρ(PC1, duration)\| | 0.747 ± 0.020 |

Because the shift is in sqrt-rate space, the change in Hz is larger for
low-rate, high-variance units. Population mean rates:

| run | baseline | +1 gain SD | typical +0.3 SD |
|---|---|---|---|
| yfz_1 | 4.42 Hz | 10.86 Hz (2.46×) | 6.01 Hz (1.36×) |
| yfz_2 | 4.80 Hz | 10.62 Hz (2.21×) | 6.26 Hz (1.30×) |
| yga_1 | 1.95 Hz | 5.97 Hz (3.06×) | 2.90 Hz (1.49×) |
| yga_2 | 1.99 Hz | 6.63 Hz (3.33×) | 3.07 Hz (1.54×) |

At the single-unit level the relative change is much wider (median-rate units:
4–10× at +1 SD). A typical ±0.3 SD excursion is a 30–50% change in the
population mean — large, but not a 3× switch.

## What it depends on: ball kinematics

| dependence | evidence |
|---|---|
| trial-level ball path | ρ = 0.73 / 0.80 / 0.76 / 0.74 |
| block-level ball path | ρ = 0.49 / 0.57 / 0.54 / 0.54 |
| ball displacement | ρ ≈ 0.71 |
| mean ball speed | ρ ≈ −0.69 |
| residual gain vs duration after removing path/speed/displacement | **ρ ≈ 0.07** |

Within a trial the gain has a movement-shaped profile: highest during the
inter-level transit before entry (+0.06 z), **dips at the entry pass** (−0.09 z),
and sits slightly below average through the trial. That dip is consistent with
the ball slowing at the hole, and it rules out a simple monotonic ramp.

There is no monotonic time-on-task drift (ρ with trial index: −0.09 to +0.10)
and no condition dependence beyond movement.

The single-unit counterpart is in `docs/neural_kinematic_tuning.md`: in the same
epoch, units are tuned to vertical velocity (82%), speed (79%), path (56%) and
displacement (59%), but **not** to signed horizontal velocity (0%) or
left-vs-right ball motion (0% in every session). Movement magnitude, not
direction or position.

## Is it constant? No

| run | gain SD (z) | ACF lag 1 | block ICC | ρ(gain, trial index) |
|---|---|---|---|---|
| yfz_1 | 0.358 | +0.14 | **0.458** | −0.09 |
| yfz_2 | 0.251 | −0.00 | 0.007 | +0.10 |
| yga_1 | 0.299 | +0.12 | 0.039 | −0.00 |
| yga_2 | 0.356 | +0.08 | 0.064 | +0.08 |

- The gain fluctuates trial to trial (SD ≈ 0.25–0.36 z) with almost no memory
  (ACF ≈ 0.1 at lags 1–25).
- Block identity explains 0.7–6.4% of variance in three sessions and 46% in
  `yfz_1` only (block means −1.17 to +0.14). That is one session’s slow drift,
  not a general property.
- What is stable is the **per-unit baseline rate**: split-half ρ = 0.87–0.98.
  The gain is modulation around that baseline.

## Does it reset at the exit? No

Adjacent, non-overlapping windows around the trial boundary (the next trial
starts exactly at the previous exit):

| run | gain pre-exit | gain post-exit | paired diff | ρ(pre, post) |
|---|---|---|---|---|
| yfz_1 | −0.092 | −0.100 | −0.008 | +0.12 |
| yfz_2 | −0.070 | −0.067 | +0.003 | +0.17 |
| yga_1 | −0.104 | −0.111 | −0.005 | +0.18 |
| yga_2 | −0.116 | −0.107 | +0.007 | +0.18 |

No drop, no reset. The boundary is a pass-through, the ball keeps moving, and
the gain continues. Fluctuations decay over a few trials, not at an event.

## Can it predict how long a trial will take? Only a censoring cue

Fixed absolute windows after entry (ρ; 3-class / 2-class decode, chance 0.333 /
0.50):

| window | ρ(gain, duration) | 3-class | 2-class |
|---|---|---|---|
| 50–150 ms | **+0.12** | 0.370 | 0.528 |
| 50–250 ms | +0.35 | 0.438 | 0.606 |
| 50–350 ms | +0.49 | 0.496 | 0.672 |
| 50–550 ms | +0.65 | 0.581 | 0.758 |
| full epoch | +0.78 | 0.666 | 0.812 |

This progression is **window coverage**, not accumulation. The 50–550 ms gain
correlates with how much of the window was covered at ρ = 0.64–0.74, i.e. as
strongly as with duration. It can tell whether a trial lasted past 550 ms
(0.58–0.74), but among trials that did:

| subset | yfz_1 | yfz_2 | yga_1 | yga_2 |
|---|---|---|---|---|
| >0.55 s: ρ(gain, duration) | −0.03 | −0.00 | +0.01 | +0.00 |
| >0.55 s: median-split decode | 0.494 | 0.448 | 0.519 | 0.493 |
| >0.80 s: ρ / decode | −0.21 / 0.504 | −0.18 / 0.563 | +0.07 / 0.436 | −0.01 / 0.480 |

**No prospective duration code.** The gain reads movement inside the window; it
carries no information about time beyond the window.

## Consequence for the condition analyses

Removing the gain from the same epoch features (`analysis/neural_condition_geometry.py`):

| contrast | raw | after removing gain |
|---|---|---|
| conflict | 0.534 | **0.499** (chance) |
| strategy | 0.572 | **0.492** (chance) |

The earlier conflict and strategy “representations” were this movement gain.
Combined with the equal-duration (`fixed300`) results already being at chance,
the condition findings are fully accounted for.

## Regional distribution

| region | units (mean) | ρ(regional gain, duration) | duration decode |
|---|---|---|---|
| CA | 23 | 0.559 | 0.545 |
| amygdala | 27 | 0.578 | 0.558 |
| anterior hippocampus | 18 | 0.566 | 0.535 |
| hippocampal body | 25 | **0.650** | **0.570** |

Broad, not one structure’s signal; numerically strongest in hippocampal body.

### Boundary robustness

`docs/neural_boundary_robustness.md` re-cuts the continuous data halfway between
exits. The gain’s magnitude is invariant (SD changes ≤2%) and it remains
continuous across the exit. The full-trial correlation with movement features is
boundary-dependent (mean ρ(gain, path) 0.28 → 0.20; speed/vy correlations roughly
halve), which is why the inferential analyses use event-locked windows rather
than arbitrary trial means.

### Phase-specific gain

`docs/neural_phase_gain.md` compares falling vs horizontal bins within the same
trial (full-trial 100 ms bins). Horizontal bins have higher gain than falling
bins: paired difference −0.036 ± 0.007 z (d = −0.31), consistent in all four
sessions and preserved when elapsed time is controlled. The effect is small
(~10–15% of the gain’s SD) and coexists with the null for instantaneous
single-unit prediction.

## What it is not

- **Not a clock.** No ramp, no within-trial accumulation in absolute time, no
  time-specific units.
- **Not a prospective duration code.** Among trials that outlast the window,
  gain and duration are uncorrelated.
- **Not trial-locked.** No reset at exit; continuous across the boundary.
- **Not constant.** Fast fluctuations (ACF ≈ 0.1) around a stable per-unit
  baseline.
- **Not a condition representation.** Removed by gain residualisation and by
  equal-duration windows.

## Limitations

1. **Path length and decision time are collinear** (ρ = 0.96). The conclusion is
   that the *measured* signal is movement, not that the brain has no clock.
2. Residualisation is linear; a nonlinear kinematics relation could leave
   structure.
3. The task is continuous and all-drift, so there is no movement-free epoch to
   use as a clean reset control.
4. The one slow block component (`yfz_1`, ICC 0.46) is session-specific and
   unexplained; electrode stability or unit sampling are plausible.

## Reproduce

```bash
.venv-analysis/bin/python analysis/neural_duration_gain.py --run all
```
