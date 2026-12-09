# Switch-direction tuning: null result

Event-anchored ANOVA around **movement direction reversals**. Result: no unit in
any session is tuned to the switch, and the population is flat around the event.

Script: `analysis/neural_switch_tuning.py`. Numbers:
`analysis/neural_outputs/aggregate/switch_summary.csv`,
`switch_effects.csv`. This is a negative result, kept because the analysis is a
natural follow-up to the movement-gain work in
[`neural_movement_gain.md`](neural_movement_gain.md).

---

## Question

The ball moves at a constant ±15.36 a.u. while a button is held and 0 otherwise,
so a direction reversal is a discrete motor event: release → stop → opposite
press. Does any unit change its firing around that event, beyond what a change
of movement direction already explains?

---

## Events

A reversal is a moving run whose sign differs from the previous run's sign. Only
**reversal** and **continuation onset** events are used:

- **reversal** — new run opposite to the previous run (the event of interest);
- **continuation onset** — new run in the *same* direction (control: same stop,
  same re-onset, no direction change).

Excluded by design: **stop events (offsets)** and **direct flips** (sign change
with no intervening stop). Runs containing both signs are dropped because they
have no single direction.

| run | events | reversal | continuation | reversal stop (median) |
|---|---:|---:|---:|---:|
| yfz_1 | 1108 | 994 | 114 | 66.7 ms |
| yfz_2 | 943 | 887 | 56 | 66.6 ms |
| yga_1 | 1227 | 1036 | 191 | 66.7 ms |
| yga_2 | 1266 | 1053 | 213 | 83.2 ms |

Coverage is strict: all 40 bins of the ±500 ms window must be finite, so
event windows never cross a trial boundary or the edge of the segmented array.
Events split 27% decision / 68% execution / 5% pre-entry. Inter-event interval
is ~1.1 s, so a 1 s window fits between most events.

---

## Model

Per unit, per session, on sqrt-transformed rates z-scored across the stacked
pre/post observations:

```
rate ~ phase * pre_sign * type
```

| term | meaning |
|---|---|
| `phase` | pre vs post, averaged over direction (symmetric transient) |
| `pre_sign` | overall direction tuning |
| `phase:pret` | direction inversion across the flip |
| **`phase:type`** | **reversal-specific transient — the switch term** |
| `phase:pret:type` | reversal-specific inversion |

OLS with cluster-robust SE by trial (~73% of trials contain more than one
event), t-based F, BH-FDR across units within each (session, term).

Effect-size readout: `S = (pre+post)/2 − baseline` (symmetric) and
`A = post_sign · (post − pre)` (antisymmetric).

---

## Results

**Per-unit ANOVA, % of units FDR < .05:**

| term | yfz_1 | yfz_2 | yga_1 | yga_2 |
|---|---:|---:|---:|---:|
| `phase` | 0 | 0 | 0 | 0 |
| `phase:pret` | 0 | 0 | 0 | 0 |
| **`phase:type`** | **0** | **0** | **0** | **0** |
| `phase:pret:type` | 0 | 0 | 0 | 0 |
| `pret` | 0 | 0.8 | 0 | 0 |
| `type` | 0.8 | 1.6 | 0 | 0 |

The switch term never survives FDR: the strongest unit in any session has
F = 10.4 and FDR p = .17 (yfz_2); median partial η² is 0.0001–0.0004 and the
95th percentile never exceeds 0.003. `type` reaches 0.8–1.6% in YFZ, but that is
a difference in *overall* rate between reversal and continuation events, not a
pre/post change.

**Effect sizes (z units, median unit) and population test:**

| run | S reversal | S continuation | S diff | A reversal | pop d | pop p |
|---|---:|---:|---:|---:|---:|---:|
| yfz_1 | +0.002 | −0.019 | +0.022 | −0.006 | +0.006 | .86 |
| yfz_2 | +0.003 | −0.045 | +0.048 | −0.003 | +0.051 | .13 |
| yga_1 | +0.004 | −0.022 | +0.026 | −0.001 | −0.020 | .51 |
| yga_2 | −0.002 | +0.011 | −0.013 | +0.002 | −0.010 | .75 |

All components are within ±0.05 z, and the sign of `S diff` is inconsistent
across sessions.

**Time course (100 ms bins, −500…+500 ms):** the population gain stays within
±0.05 z at every bin. Largest |t| across all 40 session-bins is 1.6, and 0 of 40
bin-tests reach p < .05. There is no transient for the 500 ms window to dilute.

---

## Exploratory follow-up: stop, onset and reversal

The ANOVA above asks only about reversals. To see whether *any* movement event
shows a rate change, the same windows were applied to three event classes that
together cover one movement cycle:

| class | transition | events (yfz_1 / yfz_2 / yga_1 / yga_2) |
|---|---|---|
| **reversal** | still → movement, opposite direction | 994 / 887 / 1036 / 1053 |
| **continuation** | still → movement, same direction | 114 / 56 / 191 / 213 |
| **stop** | movement → still | 1098 / 942 / 1222 / 1231 |

This is **exploratory**: 25 ms bins from −500 to +500 ms, population gain
(mean over units of the per-unit z-scored sqrt rate), and per-unit post − pre
change. FDR is reported as a description, not as a confirmatory test.

**Population gain by window (z):**

| class | window | yfz_1 | yfz_2 | yga_1 | yga_2 |
|---|---|---:|---:|---:|---:|
| reversal | pre | +0.001 | −0.001 | +0.001 | 0.000 |
| | during | 0.000 | 0.000 | +0.001 | −0.004 |
| | post | 0.000 | +0.002 | +0.001 | −0.002 |
| continuation | pre | −0.005 | −0.008 | −0.006 | +0.005 |
| | during | −0.011 | −0.014 | −0.011 | +0.002 |
| | post | −0.005 | −0.007 | −0.005 | +0.001 |
| stop | pre | 0.000 | −0.001 | 0.000 | +0.002 |
| | during | +0.001 | 0.000 | +0.001 | −0.001 |
| | post | 0.000 | +0.001 | 0.000 | 0.000 |

**Per-unit change:** median post − pre is between −0.006 and +0.004 z in every
class and session, and **0% of units pass FDR in every class and session**.

**Time course:** the largest population excursion anywhere is 0.048 z
(continuation in yfz_2, where n = 56). Reversal and stop traces have no bin with
p < .05 in three of four sessions; yfz_2 reversal has 4/40 bins at p < .05 with
max |t| = 2.6, about what 40 correlated bins produce by chance.

**Reading:** the population rate does not change at movement onset, at movement
offset, or at a direction reversal. This is consistent with the earlier result
that rate tracks the slow trial-level movement regime rather than instantaneous
kinematics — and it means the switch is not merely hidden by the reversal
control; no movement event of any kind is visible in the firing rate at this
timescale.

Figures: `fig_switch_explore_trace.png` (population ±SEM by session),
`fig_switch_explore_units.png` (per-unit change by class).

## Interpretation

- **No switch-direction tuning** in this MTL population at this timescale.
- **No direction tuning either** — `pret` and `phase:pret` are also null, which
  is consistent with the earlier finding that signed horizontal velocity tunes
  0% of units (`neural_movement_gain.md`, disambiguation).
- The null is not a power failure: with ~1000 events the population paired test
  resolves d ≈ 0.09 and the per-unit test resolves d ≈ 0.1; observed effects are
  ≤ 0.05.
- A reversal is not a special neural event here. Whatever the population tracks,
  it is not the act of changing direction.

## Caveats

1. **Control imbalance.** Continuation onsets are few in YFZ (56–114) and their
   pre-window contains a longer stop (median 217 ms vs 67 ms for reversals), so
   the difference-in-differences is noisier than the reversal-only estimate.
   The reversal-only effects are equally null, so this does not change the
   conclusion.
2. **Mostly post-commitment.** 68% of events are execution-interval reversals, so
   this tests motor switching, not a decision-level switch.
3. **Timescale.** The primary window is ±500 ms; the 100 ms time course rules out
   a transient wider than ~100 ms, but a sub-50 ms spike would be attenuated.
4. **A reversal is also a correction.** Many reversals follow an overshoot, so
   the event may carry an error signal in addition to the motor switch.

---

## Outputs

| file | contents |
|---|---|
| `analysis/neural_outputs/<run>/switch_events.csv` | event table with type, signs, stop, epoch, coverage |
| `analysis/neural_outputs/<run>/switch_units.csv` | per-unit F, partial η², p, FDR p, per term |
| `analysis/neural_outputs/<run>/switch_bins.csv` | 100 ms population time course by event type |
| `analysis/neural_outputs/aggregate/switch_summary.csv` | % FDR and η² per run × term |
| `analysis/neural_outputs/aggregate/switch_effects.csv` | S/A components and population test |
| `analysis/neural_outputs/<run>/switch_explore_events.csv` | reversal / continuation / stop event table |
| `analysis/neural_outputs/<run>/switch_explore_trace.csv` | 25 ms population time course by event class |
| `analysis/neural_outputs/<run>/switch_explore_units.csv` | per-unit post − pre change by event class |
| `analysis/neural_outputs/aggregate/switch_explore_windows.csv` | pre / during / post population gain |
| `analysis/neural_outputs/aggregate/switch_explore_summary.csv` | per-unit effect sizes by event class |

## Reproduce

```bash
.venv-analysis/bin/python analysis/neural_switch_tuning.py --run all
.venv-analysis/bin/python analysis/neural_switch_explore.py --run all
```
