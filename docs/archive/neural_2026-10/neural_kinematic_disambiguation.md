> **Superseded.** Archived 2026-10-27. Results consolidated into [`docs/neural_movement_gain.md`](../../neural_movement_gain.md) and [`docs/neural_methods.md`](../../neural_methods.md). Numbers here may be stale; use the canonical doc and the results ledger.

# Disentangling kinematic tuning: trial-level, not instantaneous

The epoch-mean analysis showed broad but weak tuning to movement magnitude,
with speed/vy/path/disp inseparable (ρ = 0.87–0.96). This analysis asks three
follow-ups:

1. **Within-trial:** does rate track *instantaneous* kinematics, or only the
   trial-average movement? Bin sizes 100–300 ms, chosen by cross-validation.
2. **PCA:** do the dominant kinematic covariance axes (PC1/PC2/PC3) carry the
   rate signal?
3. **Gain-residual:** after removing the global movement gain (leave-one-out),
   does any feature still explain single-unit rates?

Script: `analysis/neural_kinematic_disambiguation.py`
Outputs: `analysis/neural_outputs/<run>/kinematic_disambiguation_{summary,units,bin_cv}.csv`,
`aggregate/kinematic_disambiguation_{summary,units,bin_cv,aggregate,pca_variance}.csv`,
`figures/fig_disambiguation_*.png`.

Run: `.venv-analysis/bin/python analysis/neural_kinematic_disambiguation.py --run all`

---

## 1. Within-trial model: no out-of-sample signal

Bins aligned to entry + 50 ms across the full entry → choice epoch; rate per bin
on instantaneous speed, vy, vx and accumulated path; trial means removed so the
trial-level gain is gone. Bin size chosen by 5-fold CV over trials.

| bin size | median CV R² (yfz_1 / yfz_2 / yga_1 / yga_2) | bins/trial |
|---|---|---|
| **100 ms** | **−0.0023 / −0.0024 / −0.0017 / −0.0017** | 4.6–6.0 |
| 150 ms | −0.0040 / −0.0047 / −0.0031 / −0.0029 | 2.9–3.8 |
| 200 ms | −0.0063 / −0.0086 / −0.0059 / −0.0044 | 2.0–2.8 |
| 250 ms | −0.0082 / −0.0133 / −0.0093 / −0.0065 | 2.0–2.5 |
| 300 ms | −0.0121 / −0.0201 / −0.0112 / −0.0096 | 1.6–2.1 |

100 ms is best, but **every** CV R² is negative: the within-trial model predicts
held-out within-trial deviations worse than the trial mean. At the chosen
100 ms, the per-unit within-trial model finds almost no tuning:

| term | % units FDR<.05 | median η² |
|---|---|---|
| speed | 1.2% | 0.00017 |
| vy | 0.6% | 0.00018 |
| vx | 1.1% | 0.00018 |
| cum_path | 0% | 0.00016 |
| elapsed | 0.2% | 0.00016 |

So the kinematic signal is **not** moment-to-moment tracking of the ball. It is
a trial-level average.

## 2. PCA: the dominant feature axes are not the rate axes

| component | variance explained (range across sessions) | % units tuned |
|---|---|---|
| PC1 | 36.5–46.0% | **0.8%** (1 unit) |
| PC2 | 24.4–25.4% | 0% |
| PC3 | 14.1–19.2% | 0% |

PC1 is a speed/vy versus path/disp contrast. It explains a third to half of the
kinematic feature variance, but it does not carry the rate signal. PCA maximizes
feature variance, not rate covariance, so this is a negative for PCA as a
disambiguation tool — not evidence that the movement signal is absent.

## 3. Gain-residual: a small unit-specific component survives

Regressing each unit's epoch rate on the **leave-one-out** global gain, then
testing the residual against each feature (ΔR² is the increase over the
gain-only model, on total variance):

| feature | % units FDR<.05 | median ΔR² |
|---|---|---|
| vy | 93.4% | 0.027 |
| speed | 92.2% | 0.021 |
| cum_path | 91.2% | 0.016 |
| disp | 87.9% | 0.010 |
| vx (signed) | 0% | 0.0001 |

So the movement gain is not the whole story: a small (1–3% of variance),
unit-specific kinematic component remains in most units. It is detectable but
small, and still feature-nonspecific because of collinearity.

## Interpretation

- **Trial-level, not instantaneous.** Within-trial instantaneous kinematics have
  no out-of-sample predictive power at 100–300 ms. The earlier 60–90% “tuning”
  to speed/vy/path is a between-trial effect: trials with more movement have
  higher rates, not moments with more movement.
- **Mostly shared, partly unit-specific.** The global gain accounts for most of
  it; after leave-one-out gain removal, ~1–3% of variance remains, which is the
  same order as the univariate effect sizes (median η² ≈ 0.014).
- **Feature identity remains unresolved.** Speed, vy, path and displacement are
  still collinear; PCA does not separate them along the rate-relevant
  direction. The defensible claim remains “a shared movement-magnitude signal”,
  now localized to the trial level.
- **Direction is still absent.** Signed vx is 0% both raw and gain-residual.

## What would actually disentangle the features

The within-trial design was the strongest available test and it failed, because
the task does not decorrelate the features:

1. **Experimental:** same path at different speeds, or different path lengths at
   the same speed; camera-only motion vs ball motion; perturbations of one
   feature.
2. **Longer, richer epochs:** our decision epoch is ~0.37 s, giving 4–6 bins at
   100 ms. A task with longer trials and more within-trial movement range would
   give the within-trial model a fair chance.
3. **Rate-informed decomposition:** PLS/CCA between population rates and
   kinematic features, rather than PCA on features alone. PCA found the dominant
   feature axes; PLS would find the rate-relevant kinematic direction.
4. **Matched subsets:** trials with similar speed but different path (or vice
   versa) if enough exist.

## Caveats

- **Negative CV R²** means the within-trial model has no predictive power; it
  does not prove the absence of a tiny instantaneous effect, but it rules out a
  meaningful one at this sampling.
- **100 ms bins** give 4.6–6.0 bins per trial; within-trial variance is limited.
- **Gain residualization** is linear and leave-one-out; ΔR² values are on total
  variance and are small.
- **PCA is not rate-informed**, so its null is expected under a weak,
  non-dominant rate axis.
- Four sessions, 77–124 units.

## Reproduce

```bash
.venv-analysis/bin/python analysis/neural_kinematic_disambiguation.py --run all
```
