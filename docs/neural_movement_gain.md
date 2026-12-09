# Movement gain in the falldown EMU sessions

**Canonical results document.** Supersedes the seven analysis-specific docs in
`docs/archive/neural_2026-10/`. Every headline number here matches
`docs/neural_results_ledger.md` and its source CSV.

---

## Summary

These four sessions do not contain a robust representation of conflict, strategy,
ball height or side. What they do contain is a **trial-level movement gain**: a
shared, all-unit modulation of firing rate that is high on long, slow,
horizontal trials and low on short, fast, falling trials. The gain is
continuous across trial boundaries, fluctuates on a fast timescale, and sits on
a stable per-unit baseline. It explains the earlier apparent effects of
“duration” and “condition”; after controlling for it, condition decoding and
condition ANOVA effects are at chance.

A small, replicated **phase component** sits on top of the trial-level gain:
within the same trial, horizontal bins have slightly higher gain than falling
bins (paired difference −0.036 z, d = −0.31). This is movement-related
modulation, not evidence for a selective, instantaneous motion code.

---

## Data and design

- Four sessions, two participants: `yfz_1`, `yfz_2`, `yga_1`, `yga_2`.
- 77–124 units per session, ~908 trials, 25 ms bins.
- Task: continuous 1-2-1 sequences (entry → choice → exit); button presses set a
  constant horizontal speed (~15.4 a.u.); gravity drives vertical fall.
- Primary epoch: entry + 50 → 350 ms, clipped at choice. Coverage: 59.3% of
  trials fully covered, 78.2% of spikes before choice.
- Baseline epoch: entry − 300 → 0 ms (80.6% covered).
- Sensitivity: entry + 50 → 550 ms (40.7% covered, 66.5% pre-choice).
- No zero padding. Rates are counts / covered duration; every projection uses
  only covered bins.
- LDA/CCGP use per-unit mean rates (one feature per unit), never binned time
  courses.

Condition space: 2 × 2 × 2 conflict × ball height × side; cells 57–164 trials
(median 114). Strategy (planning vs greedy) is analysed separately because it
is imbalanced (106–125 vs 306–325) and strongly coupled to decision time.

---

## Definitions

For unit $u$ on trial or bin $t$:

$$
z_{ut}=\frac{\sqrt{r_{ut}}-\mu_u}{\sigma_u},
\qquad
g_t=\frac{1}{U}\sum_u z_{ut}.
$$

- **Gain** $g_t$: the average standardized sqrt-rate. Positive means most units
  are above their own baseline; negative means most are below; near zero means
  no common mode or cancellation. It is not the raw summed firing rate.
- **Phase preference (PI)**: $\overline{z}_{u,\text{horizontal}}-\overline{z}_{u,\text{falling}}$.
  Positive = horizontal-preferring.
- **Gain loading**: Spearman correlation between a unit’s trial rate and the
  **leave-one-out** gain (the gain computed without that unit).
- **Phase bins**: 100 ms bins across the full trial; horizontal if mean
  $|v_x|\ge$ mean $|v_y|$; falling if mean $v_y>0$ and mean $|v_y|>$ mean $|v_x|$.

---

## 1. The gain

| property | value |
|---|---|
| ρ(gain, decision time) | **0.778** |
| ρ(gain, path length) | **0.758** |
| ρ(gain, mean speed) | **−0.688** |
| ρ(gain residual, duration) after removing path/speed/displacement | **0.067** |
| duration decode from gain residual | **0.320** (chance 1/3) |
| gain SD | 0.316 z |
| autocorrelation, lag 1 | 0.083 |
| block ICC | 0.142 (0.458 in `yfz_1` only) |

- **Direction:** positive gain = shared increase above baseline; negative =
  shared decrease. Across sessions, the population mean gain is zero by
  construction (each unit is z-scored), so “positive” is relative to the
  session baseline, not an absolute rate.
- **Magnitude:** a +1 SD gain is roughly a 2.2–3.3× increase in population mean
  rate; a typical ±0.3 SD excursion is ~1.3–1.5×.
- **Stability:** the gain is not constant. It fluctuates trial to trial
  (ACF ≈ 0.08), with no monotonic time-on-task trend. A stable per-unit baseline
  underlies it (split-half baseline ρ = 0.87–0.98).
- **Continuity:** pre-exit and post-exit gain are equal (paired difference
  ≤ 0.01; ρ = 0.12–0.18). There is no reset at the trial boundary.
- **Not a clock:** fixed early windows do not predict duration (ρ = 0.12 at
  entry+100 ms); the 50–550 ms gain only predicts whether a trial lasted past
  550 ms; among trials longer than that, ρ ≈ 0 and decoding is at chance.

---

## 2. Kinematics and phase

### Speed, path and the two regimes

| tercile | duration | total speed | \|vx\| | \|vy\| |
|---|---|---|---|---|
| short | 0.07 s | 27.7 | 15.4 | 23.0 |
| mid | 0.37 s | 16.9 | 15.4 | 4.4 |
| long | 0.79 s | 15.2 | 14.3 | 2.0 |

Button presses set a constant horizontal speed; short trials sample free fall,
long trials sample slow horizontal movement. This is why speed and path are
anti-correlated proxies of the same regime, and why the gain correlates
positively with path/duration and negatively with speed.

### Population distribution

| statistic | value |
|---|---|
| units horizontal-preferring | **91.1%** |
| median phase preference | **+0.038 z** |
| median gain loading | **+0.292** |
| units with positive loading | **99.8%** |

The population is not a balanced mix of opposite units: most units are slightly
horizontal-preferring; falling-preferring units are a minority. The two
example units in the phase figure bracket the extremes, they are not typical.

### Regional distribution

| region | median phase preference |
|---|---|
| CA | +0.037 |
| amygdala | +0.045 |
| anterior hippocampus | +0.029 |
| hippocampal body | +0.039 |

Uniform across regions. The phase preference is a broad population property,
not a regional specialization.

### Phase-specific gain

- Paired within trial: falling − horizontal = **−0.0364 z**, Cohen’s
  d = **−0.313**; per session −0.047, −0.051, −0.026, −0.022; all p < 10⁻⁶.
- The effect survives trial means and elapsed-time control (−0.045 mean).
- It is small (~10–15% of the gain SD) and coexists with the null for
  instantaneous single-unit prediction.

### Condition distribution of the gain

| condition | mean gain (z) | mean speed |
|---|---|---|
| conflict low / high | −0.041 / +0.060 | 19.0 / 16.1 |
| strategy greedy / planning | +0.063 / +0.190 | 15.0 / 14.5 |

Height and side are near zero. Condition differences in gain track movement
speed/duration, not an independent condition code.

---

## 3. Condition tests

### Geometry (fixed, equal-duration window)

| factor | Δ rate (Hz) | distance CV (Hz²) | variance ratio | PS | CCGP |
|---|---|---|---|---|---|
| conflict | −0.089 | +8.3 | 0.75 | −0.000 | 0.485 |
| height | +0.086 | +13.4 | 1.17 | +0.046 | 0.525 |
| side | −0.058 | −1.0 | 1.17 | −0.005 | 0.508 |
| strategy | +0.087 | −7.3 | 1.16 | +0.024 | 0.509 |

- **Rate:** null (all |Δ| < 0.15 Hz; duration-matched null).
- **Distance:** no replicated effect; only height in `yga_2` nominal.
- **Variance:** no replicated effect; isolated single-session cells.
- **PS:** not estimable (|PS| ≤ 0.05, reliability ≈ 0).
- **CCGP:** chance except height in `yga_2` and strategy in `yfz_2`.

### Single-unit ANOVA (paper-matched)

| term | % units FDR<.05 |
|---|---|
| conflict | 2.1% |
| height | 0.51% |
| side | 0% |
| strategy | 0% |
| conflict × height | 0% |
| strategy × side | 0.20% |
| baseline rate (control) | **50.6%** |
| ball speed (control) | **27.3%** |

- No interaction-tuned units at FDR.
- At uncorrected p < .05, conflict reaches ~17/101 units (~20%), but the median
  η² is ≈ 0.001. Both numbers are reported; the FDR result is the defensible one.
- Classification: main-effect tuned 7 / 3 / 2 / 0; interaction tuned 0.
- Side tuning is absent in the decision epoch; the earlier 17/14/1/1 side units
  were post-choice motor activity.

### The gain is the condition result

Removing the gain axis from the same epoch features:

| contrast | raw | after removing gain |
|---|---|---|
| conflict | 0.534 | **0.499** |
| strategy | 0.572 | **0.492** |

The earlier epoch condition decoding was the movement gain.

---

## 4. Disambiguation

### Within-trial: no instantaneous prediction

| bin size | median CV R² |
|---|---|
| 100 ms | **−0.0020** |
| 150 ms | −0.004 |
| 200 ms | −0.006 |
| 250 ms | −0.009 |
| 300 ms | −0.013 |

Within-trial tuning at 100 ms: speed 1.2%, vy 0.65%, path 0%, elapsed 0.2%.
The kinematic signal is a trial-level average, not moment-to-moment tracking.

### Gain residual

After removing a leave-one-out gain, most units retain a small feature
component: speed 92.2%, vy 93.4%, path 91.2%, displacement 87.9%, signed vx 0%;
ΔR² = 1–3% of total variance. The movement gain is not the whole story, but the
remaining component is small.

### PCA

PC1/PC2/PC3 explain 40.3% / 25.0% / 16.9% of kinematic feature variance, but
tune 0.8% / 0% / 0% of units. Feature-variance axes are not the rate axes.

---

## 5. Boundary robustness

Re-cutting the continuous data at midpoints between exits:

| division | gain SD | ρ(gain, path) |
|---|---|---|
| original (exit-to-exit) | 0.389 | 0.284 |
| shifted (midpoints) | 0.389 | 0.200 |

The gain’s magnitude is invariant, so it is not created by the trial division.
The full-trial movement correlation is boundary-dependent; event-anchored
windows are unaffected. Condition labels cannot be re-tested under a shifted
division because pseudo-trials mix two task trials.

---

## Related analyses

- **Switch-direction tuning is absent.** An event-anchored ANOVA around
  movement reversals (reversal vs same-direction continuation onset, ±500 ms,
  cluster-robust by trial) finds no unit with a reversal-specific change in any
  session; the population paired difference is |d| ≤ 0.05 and the 100 ms time
  course is flat. Details: [`neural_switch_tuning.md`](neural_switch_tuning.md).

## What was withdrawn

- “Conflict/strategy CCGP in the entry→choice epoch” — movement-gain artefact.
- “The gain predicts trial duration” — the window-coverage/censoring cue only.
- “Gain is present from the first fraction / flat / a trial-level state” —
  proportional-window artefact; fixed windows show no early prediction.
- “Movement magnitude” — replaced by **movement regime / trial timing**; the
  gain is high in slow-horizontal and low in fast-falling trials.
- “The population encodes the ball’s motion” — replaced by **phase-dependent
  modulation**; no selective, instantaneous motion tuning.

---

## What remains unresolved

- **Feature identity:** speed, vy, path and displacement are collinear
  (ρ = 0.87–0.96); PCA axes do not carry the rate signal.
- **Time vs movement:** path–duration ρ = 0.96; a genuine clock perfectly
  confounded with movement cannot be excluded.
- **Sparse conflict effect:** 2% of units, YFZ only, η² ≈ 0.001.
- **Parallelism (PS):** underpowered at 60–110 trials per cell.
- **Causality:** no manipulation of movement independent of behaviour.

---

## Can say / cannot say

| can say | cannot say |
|---|---|
| rates track a trial-level movement regime | which kinematic feature (speed vs vy vs path) |
| the modulation is broad and mostly horizontal | that units have a selective motion tuning curve |
| the gain is continuous and not a clock | that the gain is an arousal state independent of movement |
| condition effects vanish after gain control | that there is no condition code below ~2% of units |
| phase modulation is small and replicated | that it predicts instantaneous rates |
| the effect is uniform across regions | that a region specializes in movement coding |

---

## Figures

Summary figures (also copied to `~/Downloads`):

- `analysis/neural_outputs/figures/fig_gain_population_summary.png` —
  population gain, phase preference, regions, conditions, loadings.
- `analysis/neural_outputs/figures/fig_gain_anova_summary.png` —
  univariate vs unique tuning, effect-size ladder, within-trial CV, condition
  ANOVA vs controls.
- `analysis/neural_outputs/figures/fig_gain_phase_visualization.png` —
  single-trial phase time series plus population phase statistics.

Detailed figures:

- `fig_condition_geometry_aggregate.png`, `fig_condition_duration_control_aggregate.png`
- `fig_condition_anova_tuning_aggregate.png`, `fig_condition_anova_regions_aggregate.png`
- `fig_kinematic_tuning_aggregate.png`, `fig_kinematic_regions_aggregate.png`, `fig_kinematic_feature_correlation.png`
- `fig_disambiguation_bin_cv_aggregate.png`, `fig_disambiguation_within_trial_aggregate.png`
- `fig_phase_gain.png`, `fig_boundary_robustness.png`

Per-run figures are in `analysis/neural_outputs/<run>/figures/`.

---

## Outputs and scripts

| script | outputs |
|---|---|
| `analysis/neural_condition_geometry.py` | condition geometry, duration control |
| `analysis/neural_duration_gain.py` | gain, kinematics, stability, censoring |
| `analysis/neural_condition_anova.py` | paper-matched ANOVA, classification |
| `analysis/neural_kinematic_tuning.py` | univariate/unique kinematic tuning |
| `analysis/neural_kinematic_disambiguation.py` | within-trial CV, gain residual, PCA |
| `analysis/neural_phase_gain.py` | falling vs horizontal phase gain |
| `analysis/neural_boundary_robustness.py` | trial-division robustness |
| `analysis/plot_gain_phases.py` | single-trial phase visualization |
| `analysis/plot_gain_population.py` | population summary figures |
| `analysis/build_results_ledger.py` | results ledger |

Aggregate CSVs are in `analysis/neural_outputs/aggregate/`; per-run CSVs in
`analysis/neural_outputs/<run>/`.

---

## Reproduce

```bash
.venv-analysis/bin/python analysis/neural_condition_geometry.py --run all --iters 50
.venv-analysis/bin/python analysis/neural_duration_gain.py --run all
.venv-analysis/bin/python analysis/neural_condition_anova.py --run all
.venv-analysis/bin/python analysis/neural_kinematic_tuning.py --run all
.venv-analysis/bin/python analysis/neural_kinematic_disambiguation.py --run all
.venv-analysis/bin/python analysis/neural_phase_gain.py --run all
.venv-analysis/bin/python analysis/neural_boundary_robustness.py --run all
.venv-analysis/bin/python analysis/build_results_ledger.py
.venv-analysis/bin/python analysis/plot_gain_population.py
```

---

## Caveats

1. **Four sessions**, 77–124 units; sparse effects below ~2% of units are not
   detectable after FDR.
2. **Chosen factors:** side and strategy are chosen, not manipulated.
3. **Collinearity:** speed, vy, path and displacement cannot be separated in
   this task; the reported “feature” is a proxy for the movement regime.
4. **Window:** results apply to the decision epoch (entry 50–350 ms) unless
   stated otherwise. The phase analysis uses full-trial 100 ms bins because the
   decision epoch has too few falling bins.
5. **PS is underpowered**, not absent.
6. **No causality:** movement was not manipulated independently of behaviour.
