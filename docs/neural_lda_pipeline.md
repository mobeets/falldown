# Falldown neural LDA pipeline

The classifier starts with sorted spike timestamps and one behavioral label per completed 1-2-1 sequence. In the firing-rate representation, a row of the classifier input is a trial and a column is a sorted unit from that recording. In the temporal representation, each row is still a trial, but the columns are 30 principal-component scores derived from that trial’s unit-by-time spike counts. LDA estimates its own class means and covariance matrices during fitting. The confusion and temporal-generalization matrices are separate summaries of predictions.

This report covers the four EMU runs used in the neural decoding analysis. Each run has its own units, feature matrices, and decoder. Cross-run summaries combine scores from the four fits, with two runs from each of two participants. The later YGE behavioral analysis uses separate data and trial definitions. [Run registry](../analysis/neural_common.py) · [Multi-run findings](neural_multi_run_findings.md)

Two checks affect the timing interpretation. Sampled spike bins in the saved choice-locked tensors reproduce the NS5-labeled timestamps. The variable approach-rate code also includes spikes outside the approach in its numerator, and that calculation reproduces the saved scores. The audit quantifies both findings.

```mermaid
flowchart LR
    A["Sorted unit spike times"] --> C["Trial-aligned spike counts<br/>units × trials × time bins"]
    B["Behavioral entry, choice, and exit events"] --> C
    C --> R["Covered-bin rates<br/>trials × units"]
    C --> P["Flattened spike counts and PCA<br/>trials × 30 scores"]
    R --> L["LDA fit within each training fold"]
    P --> L
    B --> Y["Choice and geometry labels"] --> L
    L --> S["Held-out class predictions"]
```

## 1. From sorted units to a trial-aligned spike tensor

### Unit inputs and quality control

The pipeline begins with already sorted units from mesial temporal depth electrodes. The sparse unit-level `spikes.mat` contains one row per cluster and uses occupied column indices as millisecond spike times. The row number is the run-local `unit_id`. `neuron_data.json` supplies each cluster’s recording-level firing rate, joined by source filename and cluster ID. Empty spike rows and units with a known rate below **0.5 Hz** are dropped. Units with spikes and a missing QC rate are retained. That recording-level rate is a screening variable. The firing rates used for decoding are recomputed separately for every unit and trial window. Region-specific analyses map channel to electrode lead and then to CA, amygdala, anterior hippocampus, or hippocampal body. [Unit loader](../analysis/segment_trials.py#L120) · [Electrode mapping](../analysis/neural_common.py#L219) · [Source data inventory](../analysis/neural_outputs/DATA_STRUCTURE.md)

### Clock alignment

The repository has a photodiode alignment pipeline. It detects light flashes in the 30 kHz neural recording, matches the sequence of inter-flash intervals to the sequence of behavioral inter-event intervals by dynamic time warping, and fits a quadratic offset to the matched anchors. The fit is repeated after screening large residuals with a median-absolute-deviation rule. Converting a spike uses `behavioral_ms = NS5_ms + offset(NS5_ms)`. The per-channel conversion writes the two time bases, and the unit-level export `spikes_units.csv` writes both columns alongside the unit ID. [Photodiode alignment](../analysis/spike_data_alignment.py#L100) · [Unit-level time conversion](../analysis/spike_unit_conversion.py)

The segmented LDA input has a separate code path. Both `segment_trials.py` and the entry-locked builder obtain timestamps directly from the sparse column indices returned by `load_units()`. Neither reads the converted CSV nor applies the alignment coefficients. This matters because the tensor uses those timestamps against behavioral pass times. The clock comparison in Section 6 checks which time base reproduces the stored tensor. [Choice segmentation](../analysis/segment_trials.py#L250) · [Entry-locked input loader](../analysis/neural_entry_locked.py#L148)

### Trial rows and binning

A trial in the original behavioral JSON is a level event. The neural pipeline first keeps the last occurrence of each `(block_index, level_index)` key, excludes blocks 0–3, and reconstructs successive single-hole entry, two-hole choice, and single-hole exit passes. The trial interval starts at the previous sequence’s exit, with the first trial in the run starting at its entry pass. The code applies this rule across block boundaries. The primary tensor places time zero at the **choice pass**. The entry-locked tensor uses the **entry pass** as zero. Each grid spans −2,000 to +2,000 ms in **160 bins of 25 ms**. Spike selection is clipped to the trial interval and uses a half-open interval. Zero represents a marked bin with no spikes. `NaN` marks missing coverage. The rate helper counts each marked bin as a nominal 25 ms, including at the clipped boundaries. [Trial table and spike binning](../analysis/segment_trials.py#L55) · [Entry-locked binning](../analysis/neural_entry_locked.py#L82)

| Run | Trials | Units | Spike tensor, unit × trial × bin | Full rate matrix, trial × unit | Pre/post PCA input, trial × unit-bin | PCA output |
| --- | ---: | ---: | --- | --- | --- | --- |
| `yfz_1` | 910 | 122 | 122 × 910 × 160 | 910 × 122 | 910 × 4,880 | 910 × 30 |
| `yfz_2` | 910 | 124 | 124 × 910 × 160 | 910 × 124 | 910 × 4,960 | 910 × 30 |
| `yga_1` | 910 | 81 | 81 × 910 × 160 | 910 × 81 | 910 × 3,240 | 910 × 30 |
| `yga_2` | 910 | 77 | 77 × 910 × 160 | 910 × 77 | 910 × 3,080 | 910 × 30 |

The stored arrays have the same trial and unit order at both anchors. Their `trial_ids` agree with the order in `trial_table.csv` and `trial_labels.csv`, and their `unit_ids` agree with `unit_metadata.csv` in all four saved runs. The main decoder assumes this positional alignment. A reconstruction should check IDs before slicing.

## 2. Constructing the feature matrix X and label vector y

### Mean firing rate

For the choice-locked analysis, `pre` uses bin centers between −1,000 and 0 ms, `post` uses 0 to +1,000 ms, and `whole` uses the covered part of the stored ±2 s grid. Pre and post each select 40 nominal bins. For unit $u$ and trial $t$, count spikes only in finite bins in the selected window. With $m_{ut}$ finite bins, the input feature is

$$
X_{tu}=\sqrt{\frac{\sum_{b\ \mathrm{covered}} C_{utb}}{0.025\,m_{ut}}}.
$$

For example, unit 0 on trial 0 in `yfz_1` had 2 spikes across 20 covered bins in the post-choice window. Its rate was 4 Hz and its matrix entry before fold scaling was 2. The helper assigns 0 to a trial-unit window with zero covered bins. All four saved runs have coverage for the standard choice-locked windows. In the 1 s post window, the minimum observed count was five covered bins per trial. `whole` is limited to the stored grid, so a trial extending beyond an edge contributes only its covered part. In cross-validation, a `StandardScaler` is fit per column using training rows, then applied to both training and held-out rows. [Rate calculation and window selection](../analysis/neural_lda_decoding.py#L173) · [Fold scaling](../analysis/neural_lda_decoding.py#L262)

### Temporal PCA

For each window, the PCA route takes the same spike-count slice, fills missing bins with zero, and flattens it in unit-major order. A trial row contains all selected bins for the first unit, then all selected bins for the next unit, and so on. It uses spike counts, with no square-root transformation or division by covered duration. An all-trial `StandardScaler` centers and scales each unit-bin coordinate, then PCA fits 30 components to those standardized rows. The resulting trial × 30 score matrix goes directly into LDA with the identity transform in CV. The PCA basis and its scaler are estimated once per run and window before label-specific subsetting and CV. The full ±2 s PCA input has $160U$ columns for $U$ units. [PCA feature construction](../analysis/neural_lda_decoding.py#L203) · [Representation selection](../analysis/neural_lda_decoding.py#L272)

### Labels and matched rows

The labels come from the task geometry and the hole actually taken. For entry $e$, candidate choice hole $h$, and exit $g$, greedy minimizes $|e-h|$. Full planning minimizes $|e-h|+|h-g|$. The four stored condition classes code Planning (0), Greedy (1), Agree optimal (2), and Lapse (3). The latter two are the better and worse observed choices on agreement trials. The stored labels have zero ties in either cost comparison across the four runs. These labels describe observed alignment with a policy. They cannot determine which computation the participant performed. [Behavioral label construction](../analysis/classify_trials.py#L54) · [Decoder label vectors](../analysis/neural_lda_decoding.py#L221)

| Decoder target | Rows and coding |
| --- | --- |
| `condition`, `agree`, `planning_optimal` | All 910 trials per run. Four conditions, agreement versus disagreement, or choice of the full-route optimum, respectively. |
| `side` | All trials. Absolute screen half of the chosen hole, using hole index 6 as the cutoff. |
| `move_dir` | Left or right from entry hole to choice hole. Same-column choices are excluded. |
| `move_dir_vx` | Time-weighted dominant sign of horizontal velocity in the last 1,000 ms before choice. The code requires 250 ms of moving time. |
| `planning_vs_greedy` | Disagreement trials only. Planning = 0 and Greedy = 1. There are 431 rows in each saved run. |
| `agree_optimal_vs_lapse` | Agreement trials only. Agree optimal = 0 and Lapse = 1. |

The same row selector is applied to $X$ and $y$. For example, post-choice `planning_vs_greedy` in `yfz_1` uses a **431 × 122** rate matrix and a **431-element** target vector with 125 Planning and 306 Greedy trials. Its temporal counterpart uses **431 × 30** scores from the run-wide PCA. A 10-fold split uses 387–388 training rows and 43–44 test rows.

## 3. Matrices estimated inside LDA

For each training fold, `LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")` estimates class means, class priors from empirical training counts, and a shared within-class covariance. If $p$ is the feature count and $K$ the class count, the class-mean matrix is $K\times p$ and the covariance matrices are $p\times p$. The auto-shrinkage routine standardizes within each class, applies Ledoit–Wolf shrinkage toward an identity-scaled target in those coordinates, and rescales the resulting covariance. LDA pools class covariances using the training priors, giving $S_W=\sum_k\pi_k\widehat\Sigma_k$. Scikit-learn separately estimates total scatter $S_T$, sets $S_B=S_T-S_W$, and solves $S_Bv=\lambda S_Wv$ for discriminant directions. There are up to $K-1$ projected discriminant dimensions. The binary projection has one discriminant dimension even though the covariance contains one row and column per input feature. For the `yfz_1` rate example, the pooled covariance is **122 × 122**. For PCA scores it is **30 × 30**. [Estimator call](../analysis/neural_lda_decoding.py#L277)

The main estimate uses five repetitions of shuffled, stratified 10-fold CV and reports mean and standard deviation over 50 fold scores. Balanced accuracy is mean recall across classes, so the chance baseline is 0.50 for binary labels or 0.25 for four classes. It applies equal class weighting when scoring. Training priors still follow the observed class frequencies. The permutation routine shuffles the labels 500 times, uses one stratified five-fold run per shuffle, and reports the fraction of null scores at least as large as the observed score. This is an upper-tail fraction despite the function’s “two-sided” docstring. The observed and null fold schedules differ, and a saved p of zero means no sampled permutation reached the observed result. [Cross-validation and permutation functions](../analysis/neural_lda_decoding.py#L277)

| Matrix or output | Construction and interpretation |
| --- | --- |
| **Feature matrix** | $n\times p$ table passed into LDA, with one row per eligible trial and one column per unit or PC score. |
| **LDA loading table** | A separate full-data fit on standardized rate columns saves `coef_` by unit and class or binary contrast. Binary fits save one coefficient row. Four-class fits save four class-score coefficient rows. The CSV column called `discriminant` indexes those coefficient rows. |
| **Confusion matrix** | True class × predicted class. The plotting helper row-normalizes held-out fold counts and averages them over one 10-fold split. Its implementation always constructs rate features, even if the caller passes `rep="pca"` in the title. |
| **Temporal generalization matrix** | Train window × test window of balanced accuracies. Fits and scales on training trials from window A and applies those parameters to held-out trials from window B using the same unit columns. |
| **Cross-target decoding** | Fit a binary LDA for label A, project the same trials, and choose a threshold for label B using training-fold quantiles. Score B on the held-out trials. The post-choice loader also computes cosines between the full-data rate-model coefficient vectors. |

[Loadings and cross-target decoding](../analysis/neural_lda_decoding.py#L306) · [Confusion matrix](../analysis/neural_lda_decoding.py#L539) · [Temporal generalization](../analysis/neural_temporal_decoding.py#L187)

## 4. Entry-aligned and regional variants

| Variant | How it changes X or the split |
| --- | --- |
| **Fixed entry window** | Rebins on the entry pass and selects 0–250, 0–500, or 0–750 ms. Requires entry-to-choice time at least as long as the window. Fits rate and temporal PCA variants. The −500 to 0 ms pre-entry control requires at least 500 ms between trial start and entry. |
| **Variable approach window** | Selects covered bin centers from entry to each trial’s choice for its denominator. The current implementation’s count numerator uses all covered bins. See the audit below. |
| **Choice-locked sliding and entry sweep** | Rebuilds the rate matrix at each short window. The choice-locked temporal analysis uses shrinkage LDA. The dedicated 250 ms sweep uses `solver="svd"`, and trial eligibility changes with window coverage. |
| **Region-specific LDA** | Subsets rate columns by electrode region and fits each region in isolation, requiring at least eight units. Regional readouts are compared using held-out decision scores for the same trials, which allows comparison across different unit sets. |
| **Matched and block-held-out controls** | Matched analyses subsample trial rows to balance classes within nuisance strata. The block-held-out audit leaves whole blocks out of training as a check on temporally adjacent trials. Its PCA features still use the run-wide projection. |
| **Condition geometry / CCGP** | Uses trials × units rate matrices, including a fixed 300 ms pre-choice representation and decision-epoch variants. The generalization score trains on other condition contexts and tests the held-out context using `solver="lsqr", shrinkage="auto"`. This is a separate analysis from the primary trial-stratified decoder. |

[Entry decoder](../analysis/neural_entry_decoding.py#L183) · [250 ms sweep](../analysis/neural_entry_250ms_sweep.py#L84) · [Regional decoding](../analysis/neural_region_decoding.py#L79) · [Matched decode](../analysis/neural_decoding_confounds.py#L253) · [Block audit](../analysis/neural_confound_audit.py#L155) · [CCGP](../analysis/neural_condition_geometry.py#L603)

## 5. What the stored scores show

The table reproduces the saved binary `planning_vs_greedy` rows from the choice-locked outputs. These are balanced accuracies on held-out classifier rows. The temporal PCA uses preprocessing shared across all rows, and post-choice windows include activity and missing-bin patterns associated with execution.

| Run | Pre rate | Post rate | Pre PCA | Post PCA |
| --- | ---: | ---: | ---: | ---: |
| `yfz_1` | 0.447 | 0.697 | 0.482 | 0.964 |
| `yfz_2` | 0.556 | 0.776 | 0.508 | 0.980 |
| `yga_1` | 0.492 | 0.665 | 0.497 | 0.896 |
| `yga_2` | 0.480 | 0.625 | 0.506 | 0.918 |

The stored results show stronger separation after choice than before choice. Padding matters for that interpretation. A short trial contributes zeros after its exit in the temporal PCA input, while a longer trial can continue contributing spike counts. The repository’s coverage-control analysis shows that downstream distance and execution-duration readouts lose much of their apparent performance under full-coverage restrictions. Rate features remove the explicit missing-bin pattern from the input, but the time available for observing spikes and the movement phases represented can still vary. The generated data are in each run’s `neural_lda_decoding_results.csv` and in `analysis/neural_outputs/aggregate/coverage_control.csv`. [Coverage analysis](neural_decoding_confounds.md#8b-headline-caveat--window-coverage--censoring) · [Coverage-control script](../analysis/neural_coverage_control.py)

## 6. Implementation and provenance audit

### Clock used in the saved spike counts

I reconstructed the saved choice-locked bin counts from both timestamp columns in `spikes_units.csv`. For each run, I used three units spread across the stored unit axis and every 17th trial, giving 162 unit-by-trial windows. I applied the saved choice time, trial boundary and 25 ms bins, then compared the entire covered count vector in each window.

| Run | Exact matches from `spike_time_ns5_ms` | Exact matches from `spike_time_behavioral_ms` |
| --- | ---: | ---: |
| `yfz_1` | 162 / 162 | 16 / 162 |
| `yfz_2` | 162 / 162 | 6 / 162 |
| `yga_1` | 162 / 162 | 7 / 162 |
| `yga_2` | 162 / 162 | 8 / 162 |

The saved arrays reproduce the NS5-labeled column in every sampled window, consistent with the direct sparse-column data path. The absolute registration of sorted spikes to behavioral time remains to be verified against the recording inputs. Until then, the placement of a signal before or after a behavioral pass should be treated as provisional. [Choice tensor builder](../analysis/segment_trials.py#L250) · [Timestamp export](../analysis/spike_unit_conversion.py)

### Effect of restricting the approach-rate numerator

I reran the observed `planning_vs_greedy` CV on the saved entry-locked tensors with the existing numerator, then restricted the numerator to the same bin mask as the denominator. I used the original five repeats of 10-fold CV for both calculations. The original calculation reproduces the saved scores, so the numerator issue affects the output in use. The masked calculation isolates the numerator change on the same saved tensors and retains their clock provenance and 25 ms binning.

| Run | Stored and reproduced approach accuracy | Approach-only numerator | Trials with at least one changed feature |
| --- | ---: | ---: | ---: |
| `yfz_1` | 0.645 | 0.546 | 870 / 910 |
| `yfz_2` | 0.809 | 0.627 | 910 / 910 |
| `yga_1` | 0.701 | 0.554 | 896 / 910 |
| `yga_2` | 0.672 | 0.527 | 910 / 910 |

The last column counts changed feature rows across all trials. The accuracy remains restricted to the 431 disagreement trials in each run. This was a read-only sensitivity check, with the original tensors and result tables preserved. [Approach-rate implementation](../analysis/neural_entry_locked.py#L289) · [Entry decoder](../analysis/neural_entry_decoding.py#L172)

Several execution details affect the interpretation of the stored analyses:

- **Variable approach numerator.** `approach_rate_features()` counts only the eligible entry-to-choice bins in the denominator but sums all covered counts in the numerator. The reported approach feature therefore mixes spikes from outside the intended interval. Fixed entry-window rates use the window mask in both calculations. [Approach-rate helper](../analysis/neural_entry_locked.py#L289)
- **Temporal preprocessing across folds.** The all-trial scaler and PCA see the held-out feature distribution. The LDA fit is held out, while a fully held-out end-to-end estimate would require building PCA inside each training fold. The matched and leave-block-out PCA variants reuse the global preprocessing. [Feature transforms](../analysis/neural_lda_decoding.py#L203) · [Block-held-out implementation](../analysis/neural_confound_audit.py#L202)
- **Matched block-half and cross-target overlap.** The matching code thresholds `sequence_index` at 17.5. In the saved nuisance tables this index runs from 0 to 909 across the session, so the split is 18 versus 892 trials per run. The main cross-target loop also uses `np.intersect1d` when both selectors are supplied. A Boolean selector is treated as values 0 and 1 in that operation. This can skip intended cross-target comparisons, so the exported cross-target table only contains the comparisons that passed the implemented selection. [Matching strata](../analysis/neural_decoding_confounds.py#L275) · [Cross-target selector](../analysis/neural_lda_decoding.py#L400)

## 7. Recover or inspect the matrices

The per-run NPZ files are the durable inputs. `trial_table.csv`, `trial_labels.csv`, and `unit_metadata.csv` supply row identities, geometry and labels, and unit identities. The scripts write score, loading, similarity, and validation tables. The main decoder does not persist $X$ or the fold covariance matrices as separate files. The short example rebuilds the input from the saved count tensor and exposes the first fold’s covariance.

```python
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

# Run with PYTHONPATH=analysis from the repository root.
from neural_common import out_dir
from neural_lda_decoding import rate_features

run = out_dir("yfz_1")
labels = pd.read_csv(run / "trial_labels.csv")
with np.load(run / "segmented_spikes_binned.npz") as z:
    assert np.array_equal(z["trial_ids"], labels["trial_id"].to_numpy())
    X = rate_features(z["binned"], z["bin_centers"], 0, 1000)
    unit_ids = z["unit_ids"]

keep = labels["condition"].isin(["planning", "greedy"]).to_numpy()
X = X[keep]
y = labels.loc[keep, "condition"].eq("greedy").astype(int).to_numpy()
split = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
train, test = next(split.split(X, y))
scaler = StandardScaler().fit(X[train])
lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")
lda.fit(scaler.transform(X[train]), y[train])
predictions = lda.predict(scaler.transform(X[test]))
print(X.shape, lda.means_.shape, lda.covariance_.shape, lda.coef_.shape)
# (431, 122) (2, 122) (122, 122) (1, 122)
```

For the full command sequence, start with segmentation and label construction when the run’s raw inputs are available. Run the main decoder and confound analysis on those tensors and labels. Build the entry-locked tensor before entry decoding. The entry decoder also reads the nuisance table generated by the confound analysis. These commands write into the registered run’s output directory.

```bash
.venv-analysis/bin/python analysis/segment_trials.py --run yfz_1
.venv-analysis/bin/python analysis/classify_trials.py --run yfz_1
.venv-analysis/bin/python analysis/neural_lda_decoding.py --run yfz_1
.venv-analysis/bin/python analysis/neural_decoding_confounds.py --run yfz_1
.venv-analysis/bin/python analysis/neural_entry_locked.py --run yfz_1
.venv-analysis/bin/python analysis/neural_entry_decoding.py --run yfz_1
```

The stored artifacts support matrix inspection for every run in this checkout. Rebuilding from raw sorted spikes and validating the photodiode anchors depend on recordings configured in the run registry. The code and clock audit above describe the provenance of the analyses as stored. [Run selection](../analysis/neural_common.py#L170) · [Per-run output schema](../analysis/neural_outputs/DATA_STRUCTURE.md)
