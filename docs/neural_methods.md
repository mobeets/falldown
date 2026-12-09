# Neural methods appendix

Methods shared by the movement-gain analyses. Results are in
`docs/neural_movement_gain.md`; numbers are in `docs/neural_results_ledger.md`.

---

## 1. Sessions and units

| run | participant | units | trials |
|---|---|---|---|
| yfz_1 | YFZ | 122 | 910 |
| yfz_2 | YFZ | 124 | 910 |
| yga_1 | YGA | 81 | 910 |
| yga_2 | YGA | 77 | 910 |

Units are mesial-temporal (CA, amygdala, anterior hippocampus, hippocampal
body), mapped from the channel→lead table. Units are not matched across
sessions; each session is analysed independently and effects are aggregated
across sessions.

Data: 25 ms binned spike counts, choice-centred windows clipped to each trial;
behavioural JSON with frame-level ball kinematics (`ball_x`, `ball_y`,
`ball_vx`, `ball_vy`, `camera_y`); trial table with start/entry/choice/exit
times.

---

## 2. Trial definition and segmentation

A trial is one 1-2-1 sequence:

- `trial_start` = previous sequence’s exit pass;
- `entry` = pass through the single-hole level;
- `choice` = pass through the two-hole level (t = 0 for spikes);
- `exit` = pass through the final single-hole level.

Trials are contiguous within a block: `trial_start(i) = exit(i−1)`; there are no
gaps and no overlaps. Spikes at the boundary are assigned once (half-open
interval).

The ±2 s choice-centred arrays are **truncated**: bins outside the trial span
are `NaN`. Downstream analyses use a mask and divide by covered duration; they
never fill `NaN` with zero.

---

## 3. Epochs and coverage

| epoch | definition | fully covered | spikes before choice |
|---|---|---|---|
| primary | entry + 50 → 350 ms, clipped at choice | 59.3% | 78.2% |
| baseline | entry − 300 → 0 ms | 80.6% | 100% |
| sensitivity | entry + 50 → 550 ms, clipped at choice | 40.7% | 66.5% |
| phase bins | 100 ms bins across the full trial | — | — |

The primary window is the analogue of the paper’s fixed stimulus window: it
matches the ~75% pre-response fraction while remaining mostly covered. A 1 s
entry-locked window is not usable here (3–8% fully covered, 29–38% pre-choice
spikes).

No zero padding: rate = spike count / (covered bins × 0.025 s).

---

## 4. Rate features

For most analyses each trial is reduced to one number per unit: the mean firing
rate over the epoch, sqrt-transformed (variance stabilisation) and z-scored per
unit across trials. LDA, CCGP and the ANOVA use these per-unit mean rates — one
feature per unit, never binned time courses.

Exceptions:

- time-resolved plots (phase figure) use 25 ms bins, smoothed for display;
- the disambiguation analysis uses 100–300 ms bins, explicitly;
- Fano factor uses fixed 500 ms counts.

---

## 5. Population gain, phase preference, loading

With $z_{ut}=(\sqrt{r_{ut}}-\mu_u)/\sigma_u$:

- **gain** $g_t=\frac{1}{U}\sum_u z_{ut}$ per trial or bin;
- **phase preference** $PI_u=\overline{z}_{u,H}-\overline{z}_{u,F}$ across
  full-trial 100 ms bins;
- **gain loading** = Spearman correlation between a unit’s trial rate and the
  **leave-one-out** gain (gain computed without that unit), avoiding circularity.

The gain is a statistical common mode, not the raw summed rate. Positive means
most units above their own baseline; negative means most below.

---

## 6. Condition geometry

For each factor (conflict, ball height, side, strategy):

- **rate**: population mean Δ (Hz), permutation p, duration-matched Δ
  (equal n per class within decision-time terciles);
- **distance**: cross-validated (crossnobis) centroid distance in Hz²:
  split each class in half, dot-product the independent difference vectors;
  raw Euclidean distance is descriptive only;
- **variance**: variance of held-out projections on the centroid-difference
  direction, ratio level1/level0, averaged over 20 splits, label-shuffle null;
- **Fano**: per unit per condition, var/mean of fixed 500 ms counts;
- **PS**: cross-validated cosine between context coding vectors (disjoint trial
  halves, disjoint context cells), geometric null;
- **CCGP**: leave-one-context-out LDA on mean rates, balanced accuracy,
  within-context label shuffle.

Two representations are compared:

- `fixed300` (primary): choice − 300 → 0 ms, equal duration for every trial;
- `epoch`: entry + 50 → choice, duration-normalised but composition-dependent;
- `epoch_resid`: epoch rates with a linear decision-time term removed per unit.

The primary condition result is the equal-duration window; the epoch is reported
as the duration-confounded comparison.

---

## 7. Single-unit factorial ANOVA

Fixed epoch entry + 50 → 350 ms, clipped at choice. Per unit, Type III ANOVA
with sum-to-zero contrasts, sqrt-transformed rates:

- **M1** `rate ~ conflict * height * side`;
- **M2** `rate ~ strategy * side` (planning/greedy only);
- **M1c** M1 + ball path + ball speed + baseline rate.

Per term F-test, BH-FDR across units within each (model, term). A unit is
**main-effect tuned** if ≥1 main effect passes FDR, **interaction tuned** if ≥1
interaction passes FDR. Uncorrected p < .05 counts are reported for comparison
with the paper’s convention.

---

## 8. Kinematic tuning

Epoch entry + 50 → 350 ms. Features: signed/absolute horizontal velocity,
vertical velocity, 2-D speed, path, displacement, straightness, ball x, ball
height, camera y, direction changes. Per unit:

- univariate `rate ~ z(feature)`;
- multivariable `rate ~ all z(features) + baseline`;
- categorical left/right from sign of mean horizontal velocity.

Type III SS, BH-FDR across units. Feature collinearity is high (speed–vy 0.91,
path–disp 0.96), so unique effects are small.

---

## 9. Disambiguation

- **Within-trial**: bins of 100–300 ms across entry → choice; rate per bin on
  instantaneous speed, vy, vx and cumulative path; trial means removed; 5-fold
  CV by trial to choose bin size (100 ms chosen). CV R² is negative at every
  size.
- **Gain residual**: regress each unit on the leave-one-out gain, test each
  feature on the residual; ΔR² = incremental variance over the gain model.
- **PCA**: SVD of the z-scored epoch-mean kinematic features; test tuning to
  PC1–PC3.

---

## 10. Phase analysis

100 ms bins across the full trial (the decision epoch has too few falling bins).
Phase from mean kinematics:

- horizontal: mean |vx| ≥ mean |vy|;
- falling: mean vy > 0 and mean |vy| > mean |vx|;
- rising: otherwise.

Gain per bin = mean over units of session-wide z-scored sqrt rate. Comparisons:

- overall falling vs horizontal;
- paired within trial (all trials contain both phases at 100 ms);
- within-trial regression controlling elapsed time;
- trial-level fraction of falling bins vs trial gain.

---

## 11. Boundary robustness

Continuous 25 ms timeline reconstructed from the per-trial arrays. Two divisions
of the same data:

- original: `[exit(i−1), exit(i)]`;
- shifted: `[midpoint(i−1), midpoint(i)]`.

Gain and its correlations with path/speed/vy compared. Gain SD is invariant;
full-trial correlations are boundary-dependent. Condition labels cannot survive
a shifted division (pseudo-trials mix two task trials).

---

## 12. Statistics

- Permutation p for geometry nulls (500 label shuffles; 50 geometric-null
  iterations for PS; 50 CCGP permutations).
- BH-FDR across units within each (model, term) or (representation, metric)
  family.
- Cross-session replication: sign flip over four sessions; minimum attainable
  p = 0.125.
- Effect sizes reported alongside p: Δ Hz, distance Hz², variance ratio,
  Cohen’s d, η²/ΔR², balanced accuracy.
- QQ: no correction across the entire suite; each family is reported
  separately, and the canonical doc distinguishes primary from sensitivity
  analyses.

---

## 13. Software and commands

Python 3.11 (`.venv-analysis`), NumPy, pandas, SciPy, statsmodels,
scikit-learn, matplotlib. Scripts and reproduce commands are listed in
`docs/neural_movement_gain.md`.

Key scripts:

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
