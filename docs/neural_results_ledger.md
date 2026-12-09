# Results ledger

One row per headline result. Every number in the canonical doc
should match a row here; each row points to its source CSV and script.

## condition geometry

| metric | comparison | value | unit | n | source |
|---|---|---:|---|---:|---|
| delta rate | conflict | -0.0888 | Hz | 4 | `condition_geometry_aggregate.csv` |
| cross-validated distance | conflict | 8.32 | Hz^2 | 4 | `condition_geometry_aggregate.csv` |
| variance ratio | conflict | 0.747 | ratio | 4 | `condition_geometry_aggregate.csv` |
| parallelism score | conflict | -0.000445 | cosine | 4 | `condition_geometry_aggregate.csv` |
| cross-context generalization | conflict | 0.485 | balanced accuracy | 4 | `condition_geometry_aggregate.csv` |
| delta rate | height | 0.0862 | Hz | 4 | `condition_geometry_aggregate.csv` |
| cross-validated distance | height | 13.4 | Hz^2 | 4 | `condition_geometry_aggregate.csv` |
| variance ratio | height | 1.17 | ratio | 4 | `condition_geometry_aggregate.csv` |
| parallelism score | height | 0.0463 | cosine | 4 | `condition_geometry_aggregate.csv` |
| cross-context generalization | height | 0.525 | balanced accuracy | 4 | `condition_geometry_aggregate.csv` |
| delta rate | side | -0.0576 | Hz | 4 | `condition_geometry_aggregate.csv` |
| cross-validated distance | side | -0.963 | Hz^2 | 4 | `condition_geometry_aggregate.csv` |
| variance ratio | side | 1.17 | ratio | 4 | `condition_geometry_aggregate.csv` |
| parallelism score | side | -0.00537 | cosine | 4 | `condition_geometry_aggregate.csv` |
| cross-context generalization | side | 0.508 | balanced accuracy | 4 | `condition_geometry_aggregate.csv` |
| delta rate | strategy | 0.0871 | Hz | 4 | `condition_geometry_aggregate.csv` |
| cross-validated distance | strategy | -7.35 | Hz^2 | 4 | `condition_geometry_aggregate.csv` |
| variance ratio | strategy | 1.16 | ratio | 4 | `condition_geometry_aggregate.csv` |
| parallelism score | strategy | 0.0239 | cosine | 4 | `condition_geometry_aggregate.csv` |
| cross-context generalization | strategy | 0.509 | balanced accuracy | 4 | `condition_geometry_aggregate.csv` |

## movement gain

| metric | comparison | value | unit | n | source |
|---|---|---:|---|---:|---|
| rho(gain, duration) | all sessions | 0.778 | rho | 4 | `duration_gain_aggregate.csv` |
| rho(gain, path) | all sessions | 0.758 | rho | 4 | `duration_gain_aggregate.csv` |
| rho(gain, speed) | all sessions | -0.688 | rho | 4 | `duration_gain_aggregate.csv` |
| rho(gain residual, duration) | all sessions | 0.0673 | rho | 4 | `duration_gain_aggregate.csv` |
| duration decode from gain residual | all sessions | 0.32 | balanced accuracy | 4 | `duration_gain_aggregate.csv` |
| gain SD | all sessions | 0.316 | z | 4 | `duration_gain_aggregate.csv` |
| gain autocorrelation lag 1 | all sessions | 0.0828 | rho | 4 | `duration_gain_aggregate.csv` |
| gain block ICC | all sessions | 0.142 | ICC | 4 | `duration_gain_aggregate.csv` |

## single-unit ANOVA

| metric | comparison | value | unit | n | source |
|---|---|---:|---|---:|---|
| % units FDR<.05 | conflict | 2.14 | percent | 4 | `condition_anova_aggregate.csv` |
| % units FDR<.05 | height | 0.514 | percent | 4 | `condition_anova_aggregate.csv` |
| % units FDR<.05 | side | 0 | percent | 4 | `condition_anova_aggregate.csv` |
| % units FDR<.05 | strategy | 0 | percent | 4 | `condition_anova_aggregate.csv` |
| % units FDR<.05 | conflict x height | 0 | percent | 4 | `condition_anova_aggregate.csv` |
| % units FDR<.05 | strategy x side | 0.205 | percent | 4 | `condition_anova_aggregate.csv` |
| % units FDR<.05 | baseline rate (control) | 50.6 | percent | 4 | `condition_anova_aggregate.csv` |
| % units FDR<.05 | ball speed (control) | 27.3 | percent | 4 | `condition_anova_aggregate.csv` |

## kinematic tuning

| metric | comparison | value | unit | n | source |
|---|---|---:|---|---:|---|
| % units tuned (univariate) | speed | 79 | percent | 4 | `kinematic_aggregate.csv` |
| % units tuned (univariate) | vy | 82.4 | percent | 4 | `kinematic_aggregate.csv` |
| % units tuned (univariate) | path | 56.3 | percent | 4 | `kinematic_aggregate.csv` |
| % units tuned (univariate) | disp | 58.9 | percent | 4 | `kinematic_aggregate.csv` |
| % units tuned (unique) | speed | 1.02 | percent | 4 | `kinematic_aggregate.csv` |
| % units tuned (unique) | vy | 1.02 | percent | 4 | `kinematic_aggregate.csv` |
| % units tuned (unique) | path | 0 | percent | 4 | `kinematic_aggregate.csv` |
| % units tuned (unique) | disp | 0 | percent | 4 | `kinematic_aggregate.csv` |
| % units tuned (left vs right) | vx_sign | 0 | percent | 4 | `kinematic_aggregate.csv` |

## disambiguation

| metric | comparison | value | unit | n | source |
|---|---|---:|---|---:|---|
| within-trial speed | speed | 1.18 | percent | 4 | `kinematic_disambiguation_aggregate.csv` |
| within-trial vy | vy | 0.649 | percent | 4 | `kinematic_disambiguation_aggregate.csv` |
| gain-residual speed | speed | 92.2 | percent | 4 | `kinematic_disambiguation_aggregate.csv` |
| gain-residual vy | vy | 93.4 | percent | 4 | `kinematic_disambiguation_aggregate.csv` |
| within-trial CV R2 (100 ms) | median over units | -0.00205 | R2 | 4 | `kinematic_disambiguation_bin_cv.csv` |
| PC1 feature variance | PCA | 0.403 | fraction | 4 | `kinematic_disambiguation_pca_variance.csv` |
| PC2 feature variance | PCA | 0.25 | fraction | 4 | `kinematic_disambiguation_pca_variance.csv` |
| PC3 feature variance | PCA | 0.169 | fraction | 4 | `kinematic_disambiguation_pca_variance.csv` |

## phase gain

| metric | comparison | value | unit | n | source |
|---|---|---:|---|---:|---|
| falling - horizontal gain | paired within trial | -0.0364 | z | 4 | `phase_gain_summary.csv` |
| falling - horizontal effect size | paired within trial | -0.313 | Cohen d | 4 | `phase_gain_summary.csv` |

## boundary robustness

| metric | comparison | value | unit | n | source |
|---|---|---:|---|---:|---|
| gain SD | original | 0.389 | z | 4 | `boundary_robustness.csv` |
| rho(gain, path) | original | 0.284 | rho | 4 | `boundary_robustness.csv` |
| gain SD | shifted | 0.389 | z | 4 | `boundary_robustness.csv` |
| rho(gain, path) | shifted | 0.2 | rho | 4 | `boundary_robustness.csv` |

## population

| metric | comparison | value | unit | n | source |
|---|---|---:|---|---:|---|
| % units horizontal-preferring | PI > 0 | 91.1 | percent | 4 | `unit_phase_preference.csv` |
| median phase preference | z(H) - z(F) | 0.0375 | z | 4 | `unit_phase_preference.csv` |
| median gain loading | rho(unit, LOO gain) | 0.292 | rho | 4 | `unit_phase_preference.csv` |
| % units positive gain loading | loading > 0 | 99.8 | percent | 4 | `unit_phase_preference.csv` |
| median phase preference | CA | 0.037 | z | 4 | `unit_phase_preference.csv` |
| median phase preference | amygdala | 0.0448 | z | 4 | `unit_phase_preference.csv` |
| median phase preference | anterior_hippocampus | 0.0285 | z | 4 | `unit_phase_preference.csv` |
| median phase preference | hippocampal_body | 0.0386 | z | 4 | `unit_phase_preference.csv` |

## condition gain

| metric | comparison | value | unit | n | source |
|---|---|---:|---|---:|---|
| mean trial gain | conflict=low | -0.0415 | z | 4 | `condition_gain.csv` |
| mean speed | conflict=low | 19 | a.u. | 4 | `condition_gain.csv` |
| mean trial gain | conflict=high | 0.0604 | z | 4 | `condition_gain.csv` |
| mean speed | conflict=high | 16.1 | a.u. | 4 | `condition_gain.csv` |
| mean trial gain | strategy=greedy | 0.0631 | z | 4 | `condition_gain.csv` |
| mean speed | strategy=greedy | 15 | a.u. | 4 | `condition_gain.csv` |
| mean trial gain | strategy=planning | 0.19 | z | 4 | `condition_gain.csv` |
| mean speed | strategy=planning | 14.5 | a.u. | 4 | `condition_gain.csv` |

## switch tuning

| metric | comparison | value | unit | n | source |
|---|---|---:|---|---:|---|
| % units FDR<.05 | switch term (yfz_1) | 0 | percent | 122 | `switch_summary.csv` |
| % units FDR<.05 | switch term (yfz_2) | 0 | percent | 124 | `switch_summary.csv` |
| % units FDR<.05 | switch term (yga_1) | 0 | percent | 81 | `switch_summary.csv` |
| % units FDR<.05 | switch term (yga_2) | 0 | percent | 77 | `switch_summary.csv` |
| reversal - continuation transient | yfz_1 | 0.0216 | z | 994 | `switch_effects.csv` |
| population pre-post d | yfz_1 | 0.00557 | Cohen d | 994 | `switch_effects.csv` |
| reversal - continuation transient | yfz_2 | 0.0478 | z | 887 | `switch_effects.csv` |
| population pre-post d | yfz_2 | 0.0505 | Cohen d | 887 | `switch_effects.csv` |
| reversal - continuation transient | yga_1 | 0.0259 | z | 1036 | `switch_effects.csv` |
| population pre-post d | yga_1 | -0.0205 | Cohen d | 1036 | `switch_effects.csv` |
| reversal - continuation transient | yga_2 | -0.0134 | z | 1053 | `switch_effects.csv` |
| population pre-post d | yga_2 | -0.00992 | Cohen d | 1053 | `switch_effects.csv` |
