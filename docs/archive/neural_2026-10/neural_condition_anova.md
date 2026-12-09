> **Superseded.** Archived 2026-10-27. Results consolidated into [`docs/neural_movement_gain.md`](../../neural_movement_gain.md) and [`docs/neural_methods.md`](../../neural_methods.md). Numbers here may be stale; use the canonical doc and the results ledger.

# Single-unit factorial tuning (paper-matched ANOVA)

Implements the single-neuron analysis described in Courellis et al. 2024:
fixed-epoch spike counts per neuron per trial, then an N-way ANOVA on each unit
with all interaction terms, classifying units as **main-effect tuned**
(≥1 significant main effect) or **interaction tuned** (≥1 significant
interaction).

Script: `analysis/neural_condition_anova.py`
Outputs: `analysis/neural_outputs/<run>/condition_anova_{units,summary,classification}.csv`,
`aggregate/condition_anova_{summary,units,classification,aggregate,coverage}.csv`,
`figures/fig_condition_anova_tuning_aggregate.png`,
`figures/fig_condition_anova_regions_aggregate.png`.

Run: `.venv-analysis/bin/python analysis/neural_condition_anova.py --run all`

---

## Epochs and censoring

Fixed absolute windows (not duration-normalised). Primary epoch: entry + 50 →
350 ms, clipped at the choice. Baseline: entry − 300 → entry.

| epoch | trials fully covered | spikes before choice |
|---|---|---|
| **primary** (entry 50–350 ms) | **59.3%** | **78.2%** |
| sensitivity (entry 50–550 ms) | 40.7% | 66.5% |
| baseline (entry −300 → 0) | 80.6% | 100% |

This is the analogue of the paper’s 75.15% pre-response statistic: a 1 s
entry-locked window is not usable here (median decision time 0.42 s; only 3–8%
of trials fully covered, 29–38% pre-choice spikes). The primary window matches
the paper’s pre-response fraction while remaining mostly covered.

## Models

- **M1** `rate ~ conflict * height * side` — the imposed 8-condition space.
- **M2** `rate ~ strategy * side` — planning vs greedy only.
- **M1c** M1 + ball path + ball speed + baseline rate — movement/baseline control.

Statistics: sqrt-transformed rates, Type III sums of squares (sum-to-zero
contrasts), per-unit F-test per term, BH-FDR across units within each
(model, term) family. Uncorrected p < 0.05 counts are reported alongside because
the paper uses uncorrected P < 0.05.

---

## Results (mean across 4 sessions, 101 units/session)

| model | term | % units FDR<.05 | mean n FDR | mean n uncorrected | median η² |
|---|---|---|---|---|---|
| M1 | conflict | 2.1% | 2.5 | 17.3 | 0.0012 |
| M1 | height | 0.5% | 0.5 | 9.5 | 0.0006 |
| M1 | side | 0% | 0.0 | 4.5 | 0.0006 |
| M1 | conflict×height | 0% | 0.0 | 5.5 | 0.0006 |
| M1 | conflict×side | 0% | 0.0 | 6.5 | 0.0005 |
| M1 | height×side | 0% | 0.0 | 4.3 | 0.0005 |
| M1 | conflict×height×side | 0% | 0.0 | 4.5 | 0.0005 |
| M2 | strategy | 0% | 0.0 | 4.8 | 0.0014 |
| M2 | side | 0.6% | 0.5 | 5.3 | 0.0013 |
| M2 | strategy×side | 0.2% | 0.25 | 6.3 | 0.0010 |

Per-session FDR counts for the only terms with any hits:

| term | yfz_1 | yfz_2 | yga_1 | yga_2 |
|---|---|---|---|---|
| conflict | 6 | 3 | 1 | 0 |
| height | 1 | 0 | 1 | 0 |
| side (M1) | 0 | 0 | 0 | 0 |
| strategy | 0 | 0 | 0 | 0 |
| strategy×side | 1 | 0 | 0 | 0 |

**Classification (M1):**

| run | main-effect tuned | interaction tuned | both | neither |
|---|---|---|---|---|
| yfz_1 | 7 | 0 | 0 | 115 |
| yfz_2 | 3 | 0 | 0 | 121 |
| yga_1 | 2 | 0 | 0 | 79 |
| yga_2 | 0 | 0 | 0 | 77 |

No unit is interaction-tuned at FDR in any session. Uncorrected interaction
counts (2–11 per term) are at the level expected by chance (~5 per term across
101 units).

## Controls behave correctly, and the factors do not

With baseline rate and ball kinematics included (M1c):

| term | % units FDR<.05 |
|---|---|
| **baseline rate** | **50.6%** |
| **ball speed** | **27.3%** |
| ball path | 1.5% |
| conflict | 0.2% |
| height | 0% |
| side | 0% |
| all interactions | 0% |

The pipeline has power: it detects baseline excitability in half the units and
ball speed in a quarter. Once those are in the model, the experimental factors
are gone. This is the single-unit counterpart of the movement-gain result in
`docs/neural_duration_gain.md`.

## Interpretation

- **No robust factorial tuning** to conflict, height, side, or strategy in the
  decision epoch. Conflict shows a small, non-replicated signal (6 units in
  yfz_1, 0 in yga_2) with a negligible effect size (median η² ≈ 0.001).
- **No interaction-tuned units.** The paper’s “nonlinearly tuned” class is empty
  here at FDR; uncorrected counts are chance-level.
- **Side lacks entry-window tuning** (0 units in M1). This is not a contradiction
  with the earlier side selectivity (17/14/1/1): that was measured in the
  post-choice execution window, i.e. motor activity. The decision-epoch side
  dichotomy is not tuned.
- **Baseline and speed dominate.** Wherever the ANOVA finds structure, it is
  excitability or movement, not task factors.

## Caveats

1. **FDR vs the paper’s uncorrected threshold.** At uncorrected p < 0.05,
   conflict reaches 17/101 units on average (20–32 in YFZ), which would look
   like ~20% linearly tuned. With FDR it falls to 2.1%, and the effect size is
   ~0.1% of variance. Both numbers are reported; the FDR one is the defensible
   one.
2. **Chosen factors.** Side and strategy are chosen, not manipulated; their
   ANOVA terms are descriptive.
3. **Imbalance.** Strategy cells are 32–79 (planning) vs 346–453 (greedy);
   Type III handles the imbalance but power differs. Conflict/height/side cells
   are 57–164.
4. **Window.** Results apply to the decision epoch (entry 50–350 ms). Motor
   effects (side) live in the post-choice epoch and are expected to be absent
   here.
5. **Four sessions**, 77–124 units each; sparse effects below ~2% of units are
   not detectable after FDR.

## Reproduce

```bash
.venv-analysis/bin/python analysis/neural_condition_anova.py --run all
```
