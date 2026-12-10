# Falldown project docs

Canonical entry point. Start here; use the archive only for historical detail.

---

## Canonical documents

| document | scope |
|---|---|
| [`task_design.md`](task_design.md) | Task, datasets, experiment variants, shared-geometry designs, redesign portfolio |
| [`multistep/multistep_design.md`](multistep/multistep_design.md) | Multi-step design, generator, matched families, path model, SR, sample sizes, neural plan |
| [`behavioral_modeling_results.md`](behavioral_modeling_results.md) | Cloud + EMU behavior, RT/timing decomposition, DeepONet/scaling, inverse temperature, cross-dataset linkage |
| [`neural_movement_gain.md`](neural_movement_gain.md) | Canonical neural results: movement gain, phase, condition nulls, ANOVA, disambiguation, boundary |
| [`neural_methods.md`](neural_methods.md) | Shared neural methods: epochs, no-padding, gain/PI/loading, geometry, ANOVA, phase, statistics |
| [`neural_results_ledger.md`](neural_results_ledger.md) | One row per headline number, with source CSV and script |

## Reference documents

| document | scope |
|---|---|
| [`data_schema.md`](data_schema.md) | Behavioral JSON schema, fields, timestamp conventions, analysis patterns |
| [`neural_multi_run_findings.md`](neural_multi_run_findings.md) | Detailed neural findings Parts 1–10 (replication, death/threat, regions, decoder geometry); Part 11 points to the canonical doc |
| [`neural_lda_pipeline.md`](neural_lda_pipeline.md) | Spike inputs, firing-rate and PCA matrices, LDA fitting, validation, and provenance audit |
| [`neural_decoding_confounds.md`](neural_decoding_confounds.md) | Detailed LDA confound analysis and validation |
| [`neural_switch_tuning.md`](neural_switch_tuning.md) | Switch-direction ANOVA: null result, reversals vs continuation onsets |
| [`../tools/pdf/README.md`](../tools/pdf/README.md) | Paper queue: file naming convention and PDF→Markdown pipeline |

## Archive

| directory | contents |
|---|---|
| `archive/neural_2026-10/` | Seven earlier neural analysis docs (superseded by `neural_movement_gain.md` + `neural_methods.md`) |
| `archive/behavioral_2026-10/` | Detailed behavioral/modeling docs (superseded by `behavioral_modeling_results.md`) |
| `archive/design_2026-10/` | Detailed experiment/design docs (superseded by `task_design.md`) |
| `archive/prompts_2026-10/` | Prompt collections |

Old paths contain short redirect stubs, so existing links still resolve. Archive
content is frozen; numbers there may be stale. Use the ledger for current
numbers.

---

## How to read the results

1. **Behavior:** planning is graded and minority (~34% of conflict trials),
   environment-sensitive, with no latent states; the RT trade-off is transport,
   not deliberation.
2. **Neural:** the dominant reproducible signal is a trial-level movement gain —
   high on slow, horizontal trials and low on fast, falling trials. After
   controlling it, condition geometry and single-unit tuning are at or near
   chance. A small phase component remains (horizontal > falling, d = −0.31).
3. **Design:** plan and kinematics are collinear in the current task; the clean
   routes forward are a shared-geometry design (`cue_goal`, `symmetric1step`) or
   a fixed-kinematics value choice.

---

## Reproduce

```bash
# neural
.venv-analysis/bin/python analysis/neural_condition_geometry.py --run all --iters 50
.venv-analysis/bin/python analysis/neural_duration_gain.py --run all
.venv-analysis/bin/python analysis/neural_condition_anova.py --run all
.venv-analysis/bin/python analysis/neural_kinematic_tuning.py --run all
.venv-analysis/bin/python analysis/neural_kinematic_disambiguation.py --run all
.venv-analysis/bin/python analysis/neural_phase_gain.py --run all
.venv-analysis/bin/python analysis/neural_boundary_robustness.py --run all

# ledger and figures
.venv-analysis/bin/python analysis/build_results_ledger.py
.venv-analysis/bin/python analysis/plot_gain_population.py
.venv-analysis/bin/python analysis/plot_gain_phases.py
```

---

## Status

Consolidated 2026-10-27. Canonical docs are current; archive is frozen. The
neural results ledger is the single source for headline numbers.
