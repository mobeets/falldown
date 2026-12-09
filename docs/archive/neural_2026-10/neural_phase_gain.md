> **Superseded.** Archived 2026-10-27. Results consolidated into [`docs/neural_movement_gain.md`](../../neural_movement_gain.md) and [`docs/neural_methods.md`](../../neural_methods.md). Numbers here may be stale; use the canonical doc and the results ledger.

# Phase-specific gain: falling vs horizontal movement

The trial-level gain is higher on long, slow, horizontal trials and lower on
short, fast, falling trials. This asks whether that is a **within-trial phase**
effect: is the gain higher in bins where the ball is moving horizontally than in
bins where it is falling?

Script: `analysis/neural_phase_gain.py`
Outputs: `analysis/neural_outputs/aggregate/phase_gain_{summary,trials,aggregate}.csv`,
`figures/fig_phase_gain.png`.

Run: `.venv-analysis/bin/python analysis/neural_phase_gain.py --run all`

---

## Method

Continuous **100 ms bins** across the full trial `[trial_start, exit]`. The
decision epoch alone has too few falling bins (~3% of bins); the full trial has
~12%. Each bin is classified from its mean kinematics:

- **horizontal**: mean |vx| ≥ mean |vy|
- **falling**: mean vy > 0 and mean |vy| > mean |vx|
- **rising**: mean vy < 0 and mean |vy| > mean |vx|

Population gain per bin = mean over units of z-scored sqrt rate (z across bins).
Four comparisons:

1. **Overall**: falling vs horizontal bins.
2. **Paired within trial**: trials containing both phases (all 907 trials at
   100 ms full-trial bins).
3. **Within-trial regression**: falling indicator plus elapsed time, trial
   means removed.
4. **Trial level**: fraction of falling bins vs trial mean gain.

---

## Results

### Paired within trial (falling − horizontal)

| run | mean diff (z) | Cohen's d | p |
|---|---|---|---|
| yfz_1 | −0.047 | −0.386 | 3 × 10⁻²⁹ |
| yfz_2 | −0.051 | −0.481 | 6 × 10⁻⁴³ |
| yga_1 | −0.026 | −0.209 | 5 × 10⁻¹⁰ |
| yga_2 | −0.022 | −0.176 | 2 × 10⁻⁷ |
| **mean** | **−0.036 ± 0.007** | **−0.313** | — |

### Overall (unpaired)

| run | falling gain | horizontal gain | diff | d |
|---|---|---|---|---|
| yfz_1 | −0.046 | +0.007 | −0.053 | −0.232 |
| yfz_2 | −0.049 | +0.009 | −0.058 | −0.349 |
| yga_1 | −0.025 | +0.003 | −0.028 | −0.151 |
| yga_2 | −0.022 | +0.003 | −0.025 | −0.091 |

### Within-trial regression controlling elapsed time

Falling coefficient: −0.058 (yfz_1), −0.063 (yfz_2), −0.033 (yga_1),
−0.028 (yga_2); all p < 10⁻¹². The phase effect is not explained by time since
trial start.

### Trial level

ρ(fraction of falling bins, trial mean gain): −0.120, −0.162, −0.035, −0.020.
Only the YFZ sessions reach significance. The trial-level composition effect is
weak and inconsistent; the phase effect is primarily local.

---

## Interpretation

1. **Horizontal bins have higher gain than falling bins, within the same trial.**
   The effect is small — ~0.02–0.05 z, roughly 10–15% of the gain's SD — but
   highly consistent: paired d = −0.18 to −0.48, all sessions, all p < 10⁻⁶.
2. **It is not just elapsed time.** The within-trial regression, which removes
   trial means and controls elapsed time, preserves a −0.03 to −0.06 effect.
3. **It is not mainly trial composition.** The fraction-of-falling-bins
   correlation is weak and only significant in YFZ. The gain difference is
   local to the phase, not a cumulative trial-level average.
4. **This coexists with the within-trial prediction null.** Individual unit
   rates are not predictable from instantaneous kinematics (negative CV R²),
   but the *shared* population mean shifts slightly by phase. A small common
   shift can be significant while single-unit prediction remains poor.

So the gain is not purely a trial-level state: it has a small, replicated
phase component — lower while the ball is falling, higher while it moves
horizontally. The effect is consistent with the movement-regime account but is
too small to support a claim that neurons track instantaneous velocity.

## Caveats

- Phase classification is coarse (100 ms bins; horizontal dominates by
  construction, ~88% of bins).
- Falling bins are sparse (~12% of bins); the paired design handles the
  trial-level confound but not fine-grained timing.
- The full trial includes the pre-entry transit and post-choice execution;
  the decision epoch alone has too few falling bins to test.
- Gain per bin is noisy; the paired effect is small in absolute z units.
- The trial-level fraction effect is inconsistent across participants.

## Reproduce

```bash
.venv-analysis/bin/python analysis/neural_phase_gain.py --run all
```
