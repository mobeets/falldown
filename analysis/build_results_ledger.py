# %% [markdown]
# # Build the results ledger
#
# One row per headline result, with its source CSV and script, so the canonical
# doc never carries a hand-copied number. Writes:
#   analysis/neural_outputs/aggregate/results_ledger.csv
#   analysis/neural_outputs/aggregate/condition_gain.csv
#   docs/neural_results_ledger.md
#
# Run:
#   .venv-analysis/bin/python analysis/build_results_ledger.py

# %%
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neural_common import get_run, out_dir
from neural_condition_geometry import build_features
from neural_kinematic_tuning import load_frames

AGG = Path("analysis/neural_outputs/aggregate")
ROWS = []


def add(section, metric, comparison, value, unit, n_sessions, source, script, doc):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return
    ROWS.append({"section": section, "metric": metric, "comparison": comparison,
                 "value": float(value), "unit": unit, "n_sessions": n_sessions,
                 "source_csv": source, "source_script": script, "doc_section": doc})


def pick(df, **kw):
    d = df
    for k, v in kw.items():
        d = d[d[k] == v]
    return d


def main():
    # ---- condition geometry ------------------------------------------------
    cg = pd.read_csv(AGG / "condition_geometry_aggregate.csv")
    names = {"conflict": "conflict", "height": "height", "side": "side",
             "strategy_side": "strategy"}
    for fac in names:
        for metric, label, unit in [
            ("delta_hz", "delta rate", "Hz"),
            ("distance_cv_hz2", "cross-validated distance", "Hz^2"),
            ("variance_ratio", "variance ratio", "ratio"),
            ("ps", "parallelism score", "cosine"),
            ("ccgp", "cross-context generalization", "balanced accuracy"),
        ]:
            d = pick(cg, representation="fixed300", factor=fac, metric=metric)
            if len(d):
                add("condition geometry", label, names[fac], d["mean"].mean(),
                    unit, int(d["n_sessions"].mean()),
                    "condition_geometry_aggregate.csv",
                    "neural_condition_geometry.py", "condition tests")

    # ---- duration / gain ---------------------------------------------------
    dg = pd.read_csv(AGG / "duration_gain_aggregate.csv")
    for key, metric, unit in [
        ("rho_duration", "rho(gain, duration)", "rho"),
        ("rho_gain_path", "rho(gain, path)", "rho"),
        ("rho_gain_speed", "rho(gain, speed)", "rho"),
        ("rho_gain_resid_duration", "rho(gain residual, duration)", "rho"),
        ("decode_duration_gain_resid", "duration decode from gain residual", "balanced accuracy"),
        ("gain_sd", "gain SD", "z"),
        ("acf_lag1", "gain autocorrelation lag 1", "rho"),
        ("block_icc", "gain block ICC", "ICC"),
    ]:
        d = pick(dg, key=key)
        if len(d):
            add("movement gain", metric, "all sessions", d["mean"].mean(), unit,
                int(d["n_sessions"].mean()), "duration_gain_aggregate.csv",
                "neural_duration_gain.py", "movement gain")

    # ---- ANOVA -------------------------------------------------------------
    an = pd.read_csv(AGG / "condition_anova_aggregate.csv")
    for model, term, label in [
        ("M1", "conflict", "conflict"),
        ("M1", "height", "height"),
        ("M1", "side", "side"),
        ("M2", "strategy", "strategy"),
        ("M1", "conflict:height", "conflict x height"),
        ("M2", "strategy:side", "strategy x side"),
        ("M1c", "baseline_z", "baseline rate (control)"),
        ("M1c", "speed_z", "ball speed (control)"),
    ]:
        d = pick(an, model=model, term=term)
        if len(d):
            add("single-unit ANOVA", "% units FDR<.05", label,
                d["mean_pct_sig_fdr"].mean(), "percent", int(d["n_sessions"].mean()),
                "condition_anova_aggregate.csv", "neural_condition_anova.py", "ANOVA")

    # ---- kinematic tuning --------------------------------------------------
    kin = pd.read_csv(AGG / "kinematic_aggregate.csv")
    for model, label in [("univariate", "univariate"), ("multivariate", "unique")]:
        for term in ["speed", "vy", "path", "disp"]:
            d = pick(kin, model=model, term=term)
            if len(d):
                add("kinematic tuning", f"% units tuned ({label})", term,
                    d["mean_pct_sig_fdr"].mean(), "percent",
                    int(d["n_sessions"].mean()), "kinematic_aggregate.csv",
                    "neural_kinematic_tuning.py", "kinematics")
    d = pick(kin, model="categorical", term="vx_sign")
    if len(d):
        add("kinematic tuning", "% units tuned (left vs right)", "vx_sign",
            d["mean_pct_sig_fdr"].mean(), "percent", int(d["n_sessions"].mean()),
            "kinematic_aggregate.csv", "neural_kinematic_tuning.py", "kinematics")

    # ---- disambiguation ----------------------------------------------------
    dis = pd.read_csv(AGG / "kinematic_disambiguation_aggregate.csv")
    for model, term, label, unit in [
        ("within_100ms", "speed", "within-trial speed", "percent"),
        ("within_100ms", "vy", "within-trial vy", "percent"),
        ("gain_resid", "speed", "gain-residual speed", "percent"),
        ("gain_resid", "vy", "gain-residual vy", "percent"),
    ]:
        d = pick(dis, model=model, term=term)
        if len(d):
            add("disambiguation", label, term, d["mean_pct_sig_fdr"].mean(), unit,
                int(d["n_sessions"].mean()),
                "kinematic_disambiguation_aggregate.csv",
                "neural_kinematic_disambiguation.py", "disambiguation")
    cv = pd.read_csv(AGG / "kinematic_disambiguation_bin_cv.csv")
    d = cv[cv.bin_ms == 100]
    add("disambiguation", "within-trial CV R2 (100 ms)", "median over units",
        d["median_cv_r2"].mean(), "R2", 4, "kinematic_disambiguation_bin_cv.csv",
        "neural_kinematic_disambiguation.py", "disambiguation")
    pv = pd.read_csv(AGG / "kinematic_disambiguation_pca_variance.csv")
    for pc in ["PC1", "PC2", "PC3"]:
        v = pv[pv.term == pc].iloc[0, 1:].astype(float).mean()
        add("disambiguation", f"{pc} feature variance", "PCA", v, "fraction", 4,
            "kinematic_disambiguation_pca_variance.csv",
            "neural_kinematic_disambiguation.py", "disambiguation")

    # ---- phase gain --------------------------------------------------------
    pg = pd.read_csv(AGG / "phase_gain_summary.csv")
    d = pg[(pg.analysis == "paired") & (pg.phase == "falling")]
    add("phase gain", "falling - horizontal gain", "paired within trial",
        d["diff"].mean(), "z", 4, "phase_gain_summary.csv",
        "neural_phase_gain.py", "phase")
    add("phase gain", "falling - horizontal effect size", "paired within trial",
        d["cohens_d"].mean(), "Cohen d", 4, "phase_gain_summary.csv",
        "neural_phase_gain.py", "phase")

    # ---- boundary ----------------------------------------------------------
    br = pd.read_csv(AGG / "boundary_robustness.csv")
    for div in ["original", "shifted"]:
        d = br[(br.analysis == "division") & (br.division == div)]
        add("boundary robustness", "gain SD", div, d["gain_sd"].mean(), "z", 4,
            "boundary_robustness.csv", "neural_boundary_robustness.py", "boundary")
        add("boundary robustness", "rho(gain, path)", div, d["rho_gain_path"].mean(),
            "rho", 4, "boundary_robustness.csv", "neural_boundary_robustness.py",
            "boundary")

    # ---- population distribution ------------------------------------------
    up = pd.read_csv(AGG / "unit_phase_preference.csv")
    add("population", "% units horizontal-preferring", "PI > 0",
        np.mean(up.PI > 0) * 100, "percent", 4, "unit_phase_preference.csv",
        "plot_gain_population.py", "population")
    add("population", "median phase preference", "z(H) - z(F)",
        up.PI.median(), "z", 4, "unit_phase_preference.csv",
        "plot_gain_population.py", "population")
    add("population", "median gain loading", "rho(unit, LOO gain)",
        up.loading.median(), "rho", 4, "unit_phase_preference.csv",
        "plot_gain_population.py", "population")
    add("population", "% units positive gain loading", "loading > 0",
        np.mean(up.loading > 0) * 100, "percent", 4,
        "unit_phase_preference.csv", "plot_gain_population.py", "population")
    for reg in ["CA", "amygdala", "anterior_hippocampus", "hippocampal_body"]:
        d = up[up.region == reg]
        add("population", "median phase preference", reg, d.PI.median(), "z", 4,
            "unit_phase_preference.csv", "plot_gain_population.py", "population")

    # ---- condition gain ----------------------------------------------------
    rows = []
    for r in ["yfz_1", "yfz_2", "yga_1", "yga_2"]:
        F = build_features(r)
        idx = np.flatnonzero(F["keep"])
        E = np.sqrt(np.clip(F["rate_decision"][:, idx].T, 0, None))
        Z = (E - E.mean(0)) / (E.std(0) + 1e-9)
        gain = Z.mean(1)
        fr = load_frames(get_run(r).behavior_path)
        tt = pd.read_csv(out_dir(r) / "trial_table.csv")
        entry = tt.entry_time_ms.to_numpy()
        choice = tt.choice_time_ms.to_numpy()
        speed = []
        for t in idx:
            m = (fr["time"] >= entry[t] + 50) & (fr["time"] < min(entry[t] + 350, choice[t]))
            speed.append(np.nanmean(np.hypot(fr["ball_vx"][m], fr["ball_vy"][m]))
                         if m.sum() > 1 else np.nan)
        d = F["cond"].loc[idx, ["conflict", "height", "side", "strategy"]].copy()
        d["gain"] = gain
        d["speed"] = speed
        d["run"] = r
        rows.append(d)
    tr = pd.concat(rows, ignore_index=True)
    tr.to_csv(AGG / "condition_gain.csv", index=False)
    for fac, names in [("conflict", {0: "low", 1: "high"}),
                       ("strategy", {0: "greedy", 1: "planning"})]:
        for lev, name in names.items():
            d = tr[tr[fac] == lev]
            add("condition gain", "mean trial gain", f"{fac}={name}",
                d.gain.mean(), "z", 4, "condition_gain.csv",
                "build_results_ledger.py", "conditions")
            add("condition gain", "mean speed", f"{fac}={name}",
                d.speed.mean(), "a.u.", 4, "condition_gain.csv",
                "build_results_ledger.py", "conditions")

    # ---- switch-direction tuning ------------------------------------------
    sw = pd.read_csv(AGG / "switch_summary.csv")
    for _, r in sw[sw.term == "phase:type"].iterrows():
        add("switch tuning", "% units FDR<.05", f"switch term ({r.run_id})",
            r.pct_sig_fdr, "percent", int(r.n_units),
            "switch_summary.csv", "neural_switch_tuning.py", "switch")
    se = pd.read_csv(AGG / "switch_effects.csv")
    for _, r in se.iterrows():
        add("switch tuning", "reversal - continuation transient", r.run_id,
            r.S_diff, "z", int(r.n_reversal), "switch_effects.csv",
            "neural_switch_tuning.py", "switch")
        add("switch tuning", "population pre-post d", r.run_id,
            r.pop_d, "Cohen d", int(r.n_reversal), "switch_effects.csv",
            "neural_switch_tuning.py", "switch")

    # ---- write -------------------------------------------------------------
    led = pd.DataFrame(ROWS)
    led.to_csv(AGG / "results_ledger.csv", index=False)
    lines = ["# Results ledger", "",
             "One row per headline result. Every number in the canonical doc",
             "should match a row here; each row points to its source CSV and script.", ""]
    for section, g in led.groupby("section", sort=False):
        lines += [f"## {section}", "",
                  "| metric | comparison | value | unit | n | source |",
                  "|---|---|---:|---|---:|---|"]
        for _, r in g.iterrows():
            lines.append(f"| {r.metric} | {r.comparison} | {r.value:.3g} | "
                         f"{r.unit} | {r.n_sessions} | `{r.source_csv}` |")
        lines.append("")
    Path("docs/neural_results_ledger.md").write_text("\n".join(lines), encoding="utf-8")
    print(led.to_string(index=False))
    print(f"\nwrote {len(led)} rows")


if __name__ == "__main__":
    main()
