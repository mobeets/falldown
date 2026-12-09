> **Superseded.** Archived 2026-10-27. Results consolidated into [`docs/neural_movement_gain.md`](../../neural_movement_gain.md) and [`docs/neural_methods.md`](../../neural_methods.md). Numbers here may be stale; use the canonical doc and the results ledger.

# Kinematic tuning: movement magnitude, not direction

Tests what spatial and kinematic features single units are tuned to during the
fixed decision epoch. Adds the **left-vs-right ball motion** test explicitly.

Script: `analysis/neural_kinematic_tuning.py`
Outputs: `analysis/neural_outputs/<run>/kinematic_{units,summary,regions,trials,feature_correlation}.csv`,
`aggregate/kinematic_{summary,units,regions,aggregate}.csv`,
`figures/fig_kinematic_tuning_aggregate.png`,
`figures/fig_kinematic_regions_aggregate.png`,
`figures/fig_kinematic_feature_correlation.png`.

Run: `.venv-analysis/bin/python analysis/neural_kinematic_tuning.py --run all`

---

## Features and epoch

Epoch: entry + 50 → 350 ms, clipped at choice (the paper-matched decision
window). Per trial:

| feature | definition |
|---|---|
| `vx` | mean signed horizontal velocity (**left vs right motion**) |
| `vx_abs` | mean absolute horizontal velocity |
| `vy` | mean signed vertical velocity |
| `speed` | mean 2-D speed |
| `path` | travelled distance |
| `disp` | net displacement |
| `straight` | displacement / path |
| `x` | mean ball_x |
| `rel_y` | mean ball_y − camera_y |
| `cam_y` | mean camera_y |
| `flips` | number of horizontal direction changes |

Plus a categorical `vx_sign` (−1 left, +1 right; 2 trials excluded as still).

Three per-unit tests, sqrt-transformed rates, Type III SS, BH-FDR across units:

1. **univariate** `rate ~ z(feature)`
2. **multivariable** `rate ~ all z(features) + baseline rate` (unique effect)
3. **categorical** `rate ~ C(vx_sign) + baseline rate` (left vs right)

## Results (mean across 4 sessions, 101 units/session)

| feature | univariate % FDR<.05 | multivariate unique % | median η² |
|---|---|---|---|
| **vy** | **82.4%** | 1.0% | 0.0141 |
| **speed** | **79.0%** | 1.0% | 0.0130 |
| **disp** | **58.9%** | 0% | 0.0070 |
| **path** | **56.3%** | 0% | 0.0066 |
| straight | 10.9% | 0.3% | 0.0024 |
| vx_abs | 1.8% | **1.8%** | 0.0009 |
| cam_y | 1.9% | 1.6% | 0.0010 |
| rel_y | 0.4% | 0% | 0.0009 |
| flips | 0.3% | 0% | 0.0013 |
| **vx (signed)** | **0%** | **0%** | 0.0005 |
| x | 0% | 0% | 0.0005 |
| **categorical left vs right** | **0%** | — | 0.0005 |

Per-session univariate tuning to speed / vy:

| run | speed | vy |
|---|---|---|
| yfz_1 | 79.5% | 84.4% |
| yfz_2 | 92.7% | 92.7% |
| yga_1 | 81.5% | 87.7% |
| yga_2 | 62.3% | 64.9% |

The left/right categorical test found **0 / 122, 0 / 124, 0 / 81, 0 / 77** units
in the four sessions. Signed horizontal velocity (`vx`) was also 0% in every
session; only its absolute magnitude (`vx_abs`) had any unique effect (1.8%).

## Direction is not encoded here

- **Left vs right ball motion: no tuned units in any session.** The label was
  available (e.g. yga_1: 534 left, 370 right), so this is not a missing-label
  artefact.
- **Signed `vx`: 0%.** `vx_abs`: 1.8% univariate and 1.8% unique. The population
  encodes how fast the ball moves horizontally, not which way.
- **Horizontal position `x`: 0%; ball height `rel_y`: 0.4%.** Position tuning
  seen earlier (`spatial_tuning_results.csv`, 20/21/8/54 units) came from
  whole-session occupancy-normalised rate maps, not from the 300 ms entry
  window, where position barely varies.
- This is consistent with the earlier side result: the 17/14/1/1 side-selective
  units in Part 6 were **post-choice motor** activity, not direction coding in
  the decision epoch.

## Feature collinearity explains the small unique effects

Spearman correlations (yfz_1):

| | speed | vy | path | disp | vx |
|---|---|---|---|---|---|
| speed | 1.00 | 0.91 | −0.78 | −0.72 | −0.04 |
| vy | 0.91 | 1.00 | −0.91 | −0.87 | −0.03 |
| path | −0.78 | −0.91 | 1.00 | 0.96 | 0.01 |

Speed, vertical velocity, path and displacement are one common movement
dimension (the gain). Once all are in the multivariable model, unique effects
drop to 1–2%, i.e. the single-unit tuning is a shared movement-magnitude signal,
not several independent feature codes.

## Regional distribution

Tuned-unit counts for speed / vy, summed across sessions:

| region | speed | vy |
|---|---|---|
| CA | 72 | 76 |
| amygdala | 94 | 94 |
| anterior hippocampus | 44 | 47 |
| hippocampal body | 84 | 88 |

Broad across mesial-temporal structures, with amygdala and hippocampal body
numerically strongest.

## Interpretation

In the decision epoch, single units track **how much the ball is moving** —
vertical velocity, speed, path and displacement — not **where it is** or
**which way it is going**. The absence of left/right tuning and of signed-velocity
tuning is a genuine null, not a power problem: the same units show 60–90%
tuning to movement magnitude, and the pipeline detects baseline rate in ~50% of
units.

This is the single-unit counterpart of the global movement gain
(`docs/neural_duration_gain.md`): the population carries a one-dimensional
movement-magnitude modulation, and the apparent “duration” and “condition”
signals in longer epochs were that modulation.

### Trial-level, not instantaneous

`docs/neural_kinematic_disambiguation.md` follows this up with 100–300 ms
within-trial bins (chosen by cross-validation). Every bin size has **negative
cross-validated R²**, so instantaneous kinematics do not explain within-trial
rate fluctuations. The tuning above is a between-trial effect. After removing a
leave-one-out global gain, 88–93% of units retain a small (1–3% of variance)
feature-specific component for speed/vy/path, while signed vx remains 0%. PCA
of the feature space finds dominant axes (36–46% variance) that carry no rate
signal — the rate axis is not the feature-variance axis.

## Caveats

1. **Short window.** Position and direction may be encoded at other times; this
   result is specific to entry + 50–350 ms.
2. **Collinearity.** Speed/vy/path/disp cannot be separated cleanly; “unique”
   effects are small by construction.
3. **Digital input.** Per-trial mean horizontal velocity can be small relative
   to its variance, so the left/right null is strongest for the categorical
   test; the signed-velocity univariate test agrees (0%).
4. **Four sessions**, 77–124 units; effects below ~2% of units are not
   detectable after FDR.
5. These are univariate/multivariable rate models, not causal manipulations.

## Reproduce

```bash
.venv-analysis/bin/python analysis/neural_kinematic_tuning.py --run all
```
