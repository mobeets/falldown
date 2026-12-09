> **Superseded.** Archived 2026-10-27. Results consolidated into [`docs/neural_movement_gain.md`](../../neural_movement_gain.md) and [`docs/neural_methods.md`](../../neural_methods.md). Numbers here may be stale; use the canonical doc and the results ledger.

# Condition geometry — rate, distance, variance, parallelism

**Status: revised.** An earlier version of this document reported conflict
(CCGP 0.54) and strategy (CCGP 0.60) representations measured on the
entry→choice epoch. Those results were a **decision-time artefact**: the epoch
length is the decision time, and decision time is decodable from the same
features at 0.79–0.80 balanced accuracy. In an equal-duration window the same
conditions fall to chance. This document supersedes the earlier numbers.

Script: `analysis/neural_condition_geometry.py`
Outputs: `analysis/neural_outputs/<run>/condition_geometry.csv`,
`condition_design_audit.csv`, `condition_trials.csv`,
`aggregate/condition_geometry.csv`, `aggregate/condition_geometry_aggregate.csv`,
`figures/fig_condition_geometry_aggregate.png`,
`figures/fig_condition_duration_control_aggregate.png`.

Run: `.venv-analysis/bin/python analysis/neural_condition_geometry.py --run all --iters 50`

---

## Design

Eight-condition space: **conflict × ball height × side** (2 × 2 × 2), all cells
57–164 trials (median 114). Strategy (planning vs greedy) is analysed
separately, balanced by subsampling.

| factor | level 0 | level 1 | ρ(factor, decision time) |
|---|---|---|---|
| conflict | below-median `|Δplan−Δgreedy|` | above median | +0.22 to +0.26 |
| height | far from death | near death | −0.09 to −0.15 |
| side | left | right | −0.15 to +0.03 |
| strategy | greedy | planning | **+0.50 to +0.59** |

## Representations

Each trial is an N-vector of per-unit mean firing rates (N = 122 / 124 / 81 / 77);
one feature per unit, never binned time courses. Three representations are run
side by side:

| representation | definition | duration cue |
|---|---|---|
| **`fixed300`** (primary) | choice − [300, 0] ms | equal length for every trial |
| `epoch` | entry + 50 ms → choice, counts/duration | **composed differently per trial** |
| `epoch_resid` | `epoch` rates with a linear decision-time term removed per unit | reduced, not eliminated |

A **duration control** is computed for every representation and condition:
the same CCGP procedure, same features, same contexts, but the label is a
median split of decision time. If duration decodes as well as the condition, the
condition result is not interpretable.

Other windows: entry + [0, 300] ms, execution (choice + 50 ms → exit), and a
fixed 500 ms Fano window (choice − [500, 0]). No zero padding anywhere; trials
with decision time > 2 s are excluded (1–3 per run).

## Metrics

- **M1 rate** — population mean Δ (Hz), permutation p, duration-matched Δ.
- **M2 distance** — cross-validated (crossnobis) centroid distance in Hz²,
  split-half dot product; raw Euclidean distance in Hz kept as descriptive only.
- **M3 variance** — variance along the centroid-difference direction, averaged
  over 20 splits, ratio level1/level0 vs label-shuffle null.
- **M4 Fano** — fixed 500 ms counts.
- **M5 PS** — cross-validated cosine between context coding vectors.
- **M6 consistency** — sign agreement across contexts (0–4).
- **M7 CCGP** — leave-one-context-out LDA on mean rates, balanced accuracy.

Multiplicity: BH-FDR across factors within each (representation, metric) family.
Cross-session replication: sign flip over 4 sessions (minimum p = 0.125).

---

## Results

### The duration control explains the previous result

Condition CCGP vs duration CCGP, mean across sessions:

| factor | epoch: condition | epoch: duration | epoch_resid: condition | epoch_resid: duration | **fixed300: condition** | **fixed300: duration** |
|---|---|---|---|---|---|---|
| conflict | 0.540 | **0.804** | 0.515 | 0.707 | **0.485** | 0.489 |
| height | 0.528 | **0.799** | 0.531 | 0.692 | **0.525** | 0.497 |
| side | 0.509 | **0.790** | 0.498 | 0.700 | **0.508** | 0.491 |
| strategy | 0.603 | **0.726** | 0.530 | 0.550 | **0.509** | 0.490 |

Per-session condition CCGP in the primary window (`fixed300`):

| factor | yfz_1 | yfz_2 | yga_1 | yga_2 |
|---|---|---|---|---|
| conflict | 0.498 | 0.470 | 0.468 | 0.504 |
| height | 0.511 | 0.516 | 0.513 | **0.559** (p=.00) |
| side | 0.486 | 0.522 | 0.506 | 0.517 |
| strategy | 0.485 | **0.567** (p=.00) | 0.502 | 0.480 |

Duration remains decodable in `epoch` in every session (0.71–0.83) and is at
chance in `fixed300` (0.47–0.52). The epoch representation is therefore a
decision-time representation; the earlier conflict and strategy CCGP results are
withdrawn.

### The duration signal is ball kinematics, not a clock

A dedicated analysis (`analysis/neural_duration_gain.py`,
`docs/neural_duration_gain.md`) shows what the epoch signal actually is:

- a **single global sqrt-rate gain**: every unit's rate rises with decision
  time (100% of units positive; median unit ρ +0.28), PC1 explains ~12% of
  variance with 100% loading-sign agreement, and one scalar gain decodes
  duration as well as the full population (0.666 vs 0.649);
- **ball kinematics**: path length correlates 0.96 with decision time,
  gain–path is 0.76, and residualising the gain on path/speed/displacement drops
  gain–duration from 0.78 to **0.07** and duration decoding from the gain to
  **chance**;
- **not a prospective code**: with fixed absolute windows the gain predicts
  duration at ρ = 0.12 from entry+100 ms, and among trials longer than 550 ms
  the 50–550 ms gain is uncorrelated with their length (ρ ≈ 0, decoding at
  chance). The apparent build-up with longer windows is window coverage
  (ρ(gain, coverage) = 0.64–0.74), not accumulation;
- **not trial-locked or constant**: the gain is continuous across the exit
  (pre-exit ≈ post-exit) and fluctuates trial-to-trial (ACF ≈ 0.1) around a
  stable per-unit baseline;
- **and it is the condition result**: removing the gain axis from the epoch
  features drops conflict decoding from 0.534 to **0.499** and strategy from
  0.572 to **0.492**.

In other words, the entry→choice epoch mean is a movement/trajectory readout.
Longer decisions involve longer ball paths, and the population gain follows the
ball. The condition effects measured in that epoch were this movement signal.

### Primary-window results (equal duration)

| factor | Δ rate (Hz) | distance CV (Hz²) | variance ratio | PS | CCGP |
|---|---|---|---|---|---|
| conflict | −0.09 | +8.3 | 0.75 | −0.00 | 0.485 |
| height | +0.09 | +13.4 | 1.17 | +0.05 | 0.525 |
| side | −0.06 | −1.0 | 1.17 | −0.01 | 0.508 |
| strategy | +0.09 | −7.3 | 1.16 | +0.02 | 0.509 |

- **Rate: null** for every factor (all |Δ| < 0.15 Hz, p ≥ .3).
- **Distance: no effect.** The only nominal hit is ball height in `yga_2`
  (p = .015, q = .105); everything else p > .18. Across sessions the height
  distance is not consistent in magnitude (+4.8, −1.2, +3.6, +46.3 Hz²).
- **Variance: no replicated effect.** Ratios are ~1 for conflict/height/side.
  Two isolated cells: conflict in `yga_2` (0.32, p = .04, q = .28) and strategy
  in `yfz_2` (0.80, p = .02, q = .047). Neither replicates.
- **PS: null** everywhere (|PS| ≤ .05), reliability near zero. Not estimable at
  these trial counts.
- **CCGP: chance** except height in `yga_2` (0.559) and strategy in `yfz_2`
  (0.567) — one session each, opposite to the sessions where the other effect
  appears.

The epoch variance ratios (conflict 0.54, strategy 0.65) move to 0.75 and 1.16
in `fixed300`; the earlier "sharpening" results are therefore mostly, though not
entirely, duration composition. The residue (conflict in YGA only) is a
single-participant observation.

## Interpretation

After removing the epoch-length cue there is **no robust condition-specific
geometry** in these data. Mean rate, centroid distance, coding-direction
variance, parallelism and cross-context decodability are all at or near chance
for conflict, height, side and strategy. What looked like a conflict/strategy
representation in the entry→choice epoch was a decision-time code — and that
code is itself a global movement gain driven by ball kinematics
(`docs/neural_duration_gain.md`): it is continuous across trial boundaries,
fluctuates fast, and collapses to ρ = 0.07 with duration once path length and
ball speed are regressed out. It is also not a prospective code: among trials
longer than the analysis window it carries no information about their length.
Removing it from the epoch features returns condition decoding to chance.

Two isolated single-session effects remain (height CCGP in `yga_2`, strategy
CCGP in `yfz_2`); with four sessions and no replication they are hypotheses, not
results.

## Limitations

1. **The primary window is narrow** (300 ms before choice). It removes the
   duration cue but may also remove genuine decision-related activity that is
   time-locked to entry. **Time-normalisation** (resample each entry→choice span
   to a fixed number of bins) is the better next step: it keeps the full epoch
   while making duration uninformative.
2. **Strategy is intrinsically duration-confounded** (planning decisions are
   ~2× longer). Any epoch-length representation will favour it; only equal-length
   or time-normalised features can address it.
3. **PS is underpowered**, not absent: 60–110 trials per cell cannot resolve a
   shared axis. Absence of evidence here is not evidence against the paper's
   mechanism.
4. **Side is chosen**, so it remains a motor control rather than a
   representational claim.
5. **Block balance is fine** (factor × block ρ ≈ 0.02–0.07), and the epoch
   boundaries are clean (50 ms guard after entry, half-open at choice, no bleed).

## Reproduce

```bash
.venv-analysis/bin/python analysis/neural_condition_geometry.py --run all --iters 50
```

The primary figure (`fig_condition_geometry_aggregate.png`) uses `fixed300`.
The diagnostic figure (`fig_condition_duration_control_aggregate.png`) shows
condition CCGP against duration CCGP for each representation — the panel that
exposes the artefact.
