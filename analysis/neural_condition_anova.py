# %% [markdown]
# # Single-unit factorial tuning (paper-matched ANOVA)
#
# Mirrors the Courellis et al. single-neuron analysis: count spikes per neuron
# per trial in a fixed epoch, then test each unit with an N-way ANOVA including
# all interaction terms. Units are classified as
#
#   main-effect tuned      >= 1 significant main effect
#   interaction tuned      >= 1 significant interaction
#   both / neither
#
# Models
# ------
#   M1  conflict * height * side        (the imposed 8-condition space)
#   M2  strategy * side                 (planning vs greedy only)
#   M1c M1 + ball path + ball speed + baseline rate (movement/baseline control)
#
# Epochs (fixed absolute time, not duration-normalised)
# -----------------------------------------------------
#   primary      entry + 50 -> 350 ms, clipped at choice
#   baseline     entry - 300 -> entry, clipped at trial start
#   sensitivity  entry + 50 -> 550 ms (coverage reported, not used for inference)
#
# Censoring is reported exactly as in the paper: the fraction of spikes inside
# the epoch that occur before the choice, and the fraction of trials for which
# the epoch is fully covered.
#
# Statistics: Type III sums of squares (sum-to-zero contrasts), sqrt-transformed
# rates, BH-FDR across units within each (model, term) family. Uncorrected
# p < 0.05 counts are reported alongside for comparability with the paper.
#
# Outputs (analysis/neural_outputs/<run>/ and aggregate/):
#   condition_anova_units.csv, condition_anova_summary.csv,
#   condition_anova_coverage.csv, figures/fig_condition_anova_*.png
#
# Run with:
#   .venv-analysis/bin/python analysis/neural_condition_anova.py --run all

# %%
import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests

from neural_common import RUNS, out_dir
from neural_condition_geometry import (build_features, load_run_arrays,
                                       rate_in_mask, epoch_mask)
from neural_duration_gain import load_behavior_frames, kinematics, unit_regions

PRIMARY = (50, 350)
SENSITIVITY = (50, 550)
BASELINE = (-300, 0)

M1 = "rate ~ C(conflict, Sum)*C(height, Sum)*C(side, Sum)"
M2 = "rate ~ C(strategy, Sum)*C(side, Sum)"
M1C = M1 + " + path_z + speed_z + baseline_z"

TERMS_M1 = ["conflict", "height", "side", "conflict:height",
            "conflict:side", "height:side", "conflict:height:side"]
TERMS_M2 = ["strategy", "side", "strategy:side"]


def clean_term(t):
    return t.replace("C(", "").replace(", Sum)", "")


def window_rates(run_id, idx, lo, hi, clip_choice=True):
    binned, bc, tt, _ = load_run_arrays(run_id)
    entry_rel = (tt.entry_time_ms - tt.choice_time_ms).to_numpy()
    masks = np.vstack([
        epoch_mask(bc, entry_rel[i] + lo,
                   min(entry_rel[i] + hi, 0.0) if clip_choice else entry_rel[i] + hi)
        for i in range(len(entry_rel))
    ])
    rate, counts, _ = rate_in_mask(binned, masks)
    return rate[:, idx], counts[:, idx], masks[idx]


def coverage_stats(run_id, idx):
    binned, bc, tt, _ = load_run_arrays(run_id)
    entry_rel = (tt.entry_time_ms - tt.choice_time_ms).to_numpy()
    rows = []
    for name, lo, hi in [("primary", *PRIMARY), ("sensitivity", *SENSITIVITY)]:
        masks = np.vstack([epoch_mask(bc, entry_rel[i] + lo,
                                      min(entry_rel[i] + hi, 0.0))
                           for i in range(len(entry_rel))])
        post_masks = np.vstack([(bc >= 0) & (bc < entry_rel[i] + hi)
                                for i in range(len(entry_rel))])
        masks, post_masks = masks[idx], post_masks[idx]
        pre = np.where(masks[None, :, :], binned[:, idx, :], np.nan)
        post = np.where(post_masks[None, :, :], binned[:, idx, :], np.nan)
        npre = np.nansum(pre, axis=(1, 2))
        npost = np.nansum(post, axis=(1, 2))
        frac = npre / np.maximum(npre + npost, 1e-9)
        rows.append({"run_id": run_id, "epoch": name,
                     "fully_covered_pct": float(((entry_rel + hi) <= 0)[idx].mean() * 100),
                     "pre_choice_spike_pct": float(np.nanmean(frac) * 100)})
    return rows


def build_base(run_id, F, idx):
    cond = F["cond"]
    binned, bc, tt, _ = load_run_arrays(run_id)
    entry_rel = (tt.entry_time_ms - tt.choice_time_ms).to_numpy()

    rate, _, _ = window_rates(run_id, idx, *PRIMARY)
    base_rate, _, _ = window_rates(run_id, idx, *BASELINE)

    run = __import__("neural_common").get_run(run_id)
    Tb, Xb, Yb, Cb = load_behavior_frames(run.behavior_path)
    kin = []
    for t in idx:
        t0 = tt.entry_time_ms.iloc[t] + PRIMARY[0]
        t1 = min(tt.entry_time_ms.iloc[t] + PRIMARY[1], tt.choice_time_ms.iloc[t])
        kin.append(kinematics(Tb, Xb, Yb, Cb, t0, t1))
    kdf = pd.DataFrame(kin)

    df = pd.DataFrame({
        "trial_pos": np.arange(len(idx)),
        "conflict": cond.loc[idx, "conflict"].to_numpy(),
        "height": cond.loc[idx, "height"].to_numpy(),
        "side": cond.loc[idx, "side"].to_numpy(),
        "strategy": cond.loc[idx, "strategy"].to_numpy(),
        "path_z": (np.log1p(kdf["path"].fillna(kdf["path"].median()))
                   - np.log1p(kdf["path"].fillna(kdf["path"].median())).mean())
                 / (np.log1p(kdf["path"].fillna(kdf["path"].median())).std() + 1e-9),
        "speed_z": (kdf["speed"].fillna(kdf["speed"].median())
                    - kdf["speed"].fillna(kdf["speed"].median()).mean())
                   / (kdf["speed"].fillna(kdf["speed"].median()).std() + 1e-9),
    })
    return df, rate, base_rate


def anova_unit(df, formula):
    if df["rate"].nunique() < 3 or len(df) < 60:
        return {}
    try:
        model = ols(formula, data=df).fit()
        aov = anova_lm(model, typ=3)
        out = {}
        for term, row in aov.iterrows():
            if term in ("Intercept", "Residual"):
                continue
            ss = row["sum_sq"]
            ss_res = aov.loc["Residual", "sum_sq"]
            out[clean_term(term)] = {
                "F": float(row["F"]) if np.isfinite(row["F"]) else np.nan,
                "p": float(row["PR(>F)"]) if np.isfinite(row["PR(>F)"]) else np.nan,
                "eta2": float(ss / (ss + ss_res)) if np.isfinite(ss) else np.nan,
            }
        return out
    except Exception:
        return {}


def analyse_run(run_id):
    F = build_features(run_id)
    keep = F["keep"]
    idx = np.flatnonzero(keep)
    cond = F["cond"]
    base, rate, base_rate = build_base(run_id, F, idx)
    regions = unit_regions(run_id)

    cov_rows = coverage_stats(run_id, idx)
    # baseline coverage: fraction of trials with the full 300 ms covered
    binned, bc, tt, _ = load_run_arrays(run_id)
    entry_rel = (tt.entry_time_ms - tt.choice_time_ms).to_numpy()
    start_rel = (tt.trial_start_ms - tt.choice_time_ms).to_numpy()
    base_cov = ((entry_rel - 300) >= start_rel)[idx].mean() * 100
    cov_rows.append({"run_id": run_id, "epoch": "baseline",
                     "fully_covered_pct": float(base_cov),
                     "pre_choice_spike_pct": 100.0})

    unit_rows = []
    for u in range(rate.shape[0]):
        r = rate[u]
        b = base_rate[u]
        d = base.copy()
        d["rate"] = np.sqrt(np.clip(r, 0, None))
        d["baseline_z"] = np.sqrt(np.clip(b, 0, None))
        bz = d["baseline_z"]
        d["baseline_z"] = (bz - bz.mean()) / (bz.std() + 1e-9)
        d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["rate", "baseline_z"])
        if len(d) < 60:
            continue
        for model_name, formula, terms in [("M1", M1, TERMS_M1),
                                           ("M2", M2, TERMS_M2),
                                           ("M1c", M1C, TERMS_M1)]:
            dd = d.dropna(subset=["strategy"]) if model_name == "M2" else d
            if model_name == "M2":
                dd = dd[dd["strategy"].isin([0, 1])]
                if len(dd) < 60 or dd["strategy"].nunique() < 2:
                    continue
            if model_name == "M1c":
                dd = dd.dropna(subset=["path_z", "speed_z"])
            res = anova_unit(dd, formula)
            for term, vals in res.items():
                unit_rows.append({"run_id": run_id, "unit_id": int(u),
                                  "region": regions[u], "model": model_name,
                                  "term": term, "F": vals["F"],
                                  "p": vals["p"], "eta2": vals["eta2"],
                                  "n_trials": len(dd)})
    units = pd.DataFrame(unit_rows)
    units["q_fdr"] = np.nan
    for (model, term), g in units.groupby(["model", "term"]):
        p = g["p"].to_numpy(float)
        ok = np.isfinite(p)
        if ok.sum():
            units.loc[g.index[ok], "q_fdr"] = multipletests(p[ok], method="fdr_bh")[1]
    units["sig_fdr"] = units["q_fdr"] < 0.05
    units["sig_unc"] = units["p"] < 0.05

    # summary per (model, term)
    rows = []
    for (model, term), g in units.groupby(["model", "term"]):
        rows.append({"run_id": run_id, "model": model, "term": term,
                     "n_units": len(g),
                     "n_sig_fdr": int(g["sig_fdr"].sum()),
                     "n_sig_unc": int(g["sig_unc"].sum()),
                     "pct_sig_fdr": float(g["sig_fdr"].mean() * 100),
                     "median_F": float(g["F"].median()),
                     "median_eta2": float(g["eta2"].median())})
    summary = pd.DataFrame(rows)

    # classification per unit (M1)
    m1 = units[units["model"] == "M1"]
    cls = []
    for uid, g in m1.groupby("unit_id"):
        main = g[~g["term"].str.contains(":")]["sig_fdr"].any()
        inter = g[g["term"].str.contains(":")]["sig_fdr"].any()
        cat = ("both" if main and inter else "main" if main else
               "interaction" if inter else "neither")
        cls.append({"run_id": run_id, "unit_id": int(uid),
                    "region": g["region"].iloc[0], "category": cat})
    classification = pd.DataFrame(cls)

    d = out_dir(run_id)
    units.to_csv(d / "condition_anova_units.csv", index=False)
    summary.to_csv(d / "condition_anova_summary.csv", index=False)
    classification.to_csv(d / "condition_anova_classification.csv", index=False)
    return summary, units, classification, pd.DataFrame(cov_rows)


def aggregate(summary, classification, coverage):
    rows = []
    for (model, term), g in summary.groupby(["model", "term"]):
        rows.append({"model": model, "term": term,
                     "n_sessions": len(g),
                     "mean_n_units": float(g["n_units"].mean()),
                     "mean_sig_fdr": float(g["n_sig_fdr"].mean()),
                     "mean_pct_sig_fdr": float(g["pct_sig_fdr"].mean()),
                     "sem_pct_sig_fdr": float(g["pct_sig_fdr"].std(ddof=1) / np.sqrt(len(g)))
                     if len(g) > 1 else np.nan,
                     "mean_sig_unc": float(g["n_sig_unc"].mean()),
                     "mean_median_eta2": float(g["median_eta2"].mean())})
    agg = pd.DataFrame(rows)
    cls = (classification.groupby(["run_id", "category"]).size()
           .rename("n").reset_index())
    cls_wide = cls.pivot(index="run_id", columns="category", values="n").fillna(0)
    cov = coverage.groupby("epoch").agg(
        fully_covered_pct=("fully_covered_pct", "mean"),
        pre_choice_spike_pct=("pre_choice_spike_pct", "mean")).reset_index()
    return agg, cls_wide, cov


def plot_tuning(summary, classification, tag):
    # fraction tuned per term (M1 main vs interaction, M2)
    models = [("M1", "conflict"), ("M1", "height"), ("M1", "side"),
              ("M1", "conflict:height"), ("M1", "conflict:side"),
              ("M1", "height:side"), ("M1", "conflict:height:side"),
              ("M2", "strategy"), ("M2", "strategy:side")]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    labels, vals = [], []
    for model, term in models:
        g = summary[(summary.model == model) & (summary.term == term)]
        labels.append(term)
        vals.append(float(g["pct_sig_fdr"].mean()) if len(g) else 0.0)
    colors = ["#4C72B0" if ":" not in t else "#C44E52" for t in labels]
    ax.bar(range(len(labels)), vals, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("% units FDR<.05")
    ax.set_title("Single-unit tuning (blue = main effect, red = interaction)", fontsize=9)
    fig.tight_layout()
    fig.savefig(tag, dpi=150)
    plt.close(fig)


def plot_regions(units, tag):
    m1 = units[units.model == "M1"]
    regs = sorted(m1.region.unique())
    terms = ["conflict", "height", "side", "conflict:height",
             "conflict:side", "height:side", "conflict:height:side"]
    mat = np.full((len(regs), len(terms)), np.nan)
    for i, r in enumerate(regs):
        for j, t in enumerate(terms):
            g = m1[(m1.region == r) & (m1.term == t)]
            mat[i, j] = g["sig_fdr"].mean() * 100 if len(g) else np.nan
    fig, ax = plt.subplots(figsize=(8, 3.0))
    im = ax.imshow(mat, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(terms)))
    ax.set_xticklabels(terms, rotation=30, ha="right", fontsize=7)
    ax.set_yticks(range(len(regs)))
    ax.set_yticklabels(regs, fontsize=7)
    fig.colorbar(im, ax=ax, label="% units FDR<.05")
    fig.tight_layout()
    fig.savefig(tag, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="all")
    args = ap.parse_args()
    runs = list(RUNS) if args.run == "all" else [args.run]

    summaries, units_all, classifications, coverages = [], [], [], []
    for r in runs:
        print(f"[condition-anova] {r}", flush=True)
        s, u, c, cov = analyse_run(r)
        summaries.append(s)
        units_all.append(u)
        classifications.append(c)
        coverages.append(cov)
        d = out_dir(r) / "figures"
        d.mkdir(exist_ok=True)
        plot_tuning(s, c, d / "fig_condition_anova_tuning.png")
        plot_regions(u, d / "fig_condition_anova_regions.png")

    summary = pd.concat(summaries, ignore_index=True)
    units = pd.concat(units_all, ignore_index=True)
    classification = pd.concat(classifications, ignore_index=True)
    coverage = pd.concat(coverages, ignore_index=True)
    agg_dir = Path("analysis") / "neural_outputs" / "aggregate"
    agg_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(agg_dir / "condition_anova_summary.csv", index=False)
    units.to_csv(agg_dir / "condition_anova_units.csv", index=False)
    classification.to_csv(agg_dir / "condition_anova_classification.csv", index=False)
    agg, cls_wide, cov = aggregate(summary, classification, coverage)
    agg.to_csv(agg_dir / "condition_anova_aggregate.csv", index=False)
    cls_wide.to_csv(agg_dir / "condition_anova_classification_aggregate.csv")
    cov.to_csv(agg_dir / "condition_anova_coverage.csv", index=False)

    fig_dir = Path("analysis") / "neural_outputs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_tuning(summary, classification,
                fig_dir / "fig_condition_anova_tuning_aggregate.png")
    plot_regions(units, fig_dir / "fig_condition_anova_regions_aggregate.png")

    print(agg.to_string(index=False))
    print("\nclassification:")
    print(cls_wide.to_string())
    print("\ncoverage:")
    print(cov.to_string(index=False))
    print("done")


if __name__ == "__main__":
    main()
