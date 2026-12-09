# %% [markdown]
# # What spatial/kinematic features are single units tuned to?
#
# Complements the condition ANOVA. Instead of task factors, this tests the
# continuous movement and position features that the ball produces during the
# fixed decision epoch:
#
#   vx        mean signed horizontal ball velocity  (left vs right motion)
#   vx_abs    mean absolute horizontal velocity
#   vy        mean signed vertical velocity
#   speed     mean 2-D speed
#   path      travelled distance
#   disp      net displacement
#   straight  disp / path
#   x         mean ball_x
#   rel_y     mean ball_y - camera_y
#   cam_y     mean camera_y
#   flips     number of horizontal direction changes
#
# plus a categorical left/right/still label from the sign of mean vx.
#
# Three tests per unit:
#   1. univariate    rate ~ z(feature)                       (does it covary?)
#   2. multivariable rate ~ all z(features) + baseline rate  (unique effect)
#   3. categorical   rate ~ C(vx_sign) + baseline rate       (left vs right)
#
# Epoch: entry + 50 -> 350 ms, clipped at choice (the paper-matched window).
# Statistics: sqrt-transformed rates, Type III SS, BH-FDR across units within
# each feature/model family. Regions from the channel->lead table.
#
# Outputs (analysis/neural_outputs/<run>/ and aggregate/):
#   kinematic_units.csv, kinematic_summary.csv, kinematic_regions.csv,
#   kinematic_feature_correlation.csv, figures/fig_kinematic_*.png
#
# Run with:
#   .venv-analysis/bin/python analysis/neural_kinematic_tuning.py --run all

# %%
import argparse
import json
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

from neural_common import RUNS, get_run, out_dir
from neural_condition_geometry import (build_features, load_run_arrays,
                                       rate_in_mask, epoch_mask)
from neural_duration_gain import unit_regions

PRIMARY = (50, 350)
FEATURES = ["vx", "vx_abs", "vy", "speed", "path", "disp", "straight",
            "x", "rel_y", "cam_y", "flips"]


def load_frames(behavior_path):
    d = json.load(open(behavior_path))
    keys = ["time", "ball_x", "ball_y", "ball_vx", "ball_vy", "camera_y"]
    out = {k: [] for k in keys}
    for b in d["blocks"]:
        gs = b.get("game_states") or {}
        if not gs or "time" not in gs:
            continue
        for k in keys:
            out[k].append(np.asarray(gs[k], float))
    out = {k: np.concatenate(v) for k, v in out.items()}
    o = np.argsort(out["time"])
    return {k: v[o] for k, v in out.items()}


def kinematics(frames, t0, t1):
    m = (frames["time"] >= t0 + 50.0) & (frames["time"] < t1)
    if m.sum() < 2:
        return {f: np.nan for f in FEATURES} | {"vx_sign": np.nan}
    t = frames["time"][m] / 1000.0
    x = frames["ball_x"][m]
    y = frames["ball_y"][m]
    vx = frames["ball_vx"][m]
    vy = frames["ball_vy"][m]
    cam = frames["camera_y"][m]
    step = np.hypot(np.diff(x), np.diff(y))
    path = float(step.sum())
    disp = float(np.hypot(x[-1] - x[0], y[-1] - y[0]))
    speed = float(np.mean(np.hypot(vx, vy)))
    sgn = np.sign(vx)
    sgn = sgn[sgn != 0]
    flips = int(np.sum(np.diff(sgn) != 0)) if len(sgn) > 1 else 0
    vxm = float(np.mean(vx))
    return {
        "vx": vxm,
        "vx_abs": float(np.mean(np.abs(vx))),
        "vy": float(np.mean(vy)),
        "speed": speed,
        "path": path,
        "disp": disp,
        "straight": disp / path if path > 0 else np.nan,
        "x": float(np.mean(x)),
        "rel_y": float(np.mean(y - cam)),
        "cam_y": float(np.mean(cam)),
        "flips": float(flips),
        "vx_sign": int(np.sign(vxm)) if abs(vxm) > 1e-6 else 0,
    }


def anova_terms(model, formula):
    try:
        aov = anova_lm(model, typ=3)
    except Exception:
        return {}
    out = {}
    ss_res = aov.loc["Residual", "sum_sq"]
    for term, row in aov.iterrows():
        if term in ("Intercept", "Residual"):
            continue
        ss = row["sum_sq"]
        out[term] = {"F": float(row["F"]) if np.isfinite(row["F"]) else np.nan,
                     "p": float(row["PR(>F)"]) if np.isfinite(row["PR(>F)"]) else np.nan,
                     "eta2": float(ss / (ss + ss_res)) if np.isfinite(ss) else np.nan}
    return out


def analyse_run(run_id):
    F = build_features(run_id)
    keep = F["keep"]
    idx = np.flatnonzero(keep)
    binned, bc, tt, _ = load_run_arrays(run_id)
    entry_rel = (tt.entry_time_ms - tt.choice_time_ms).to_numpy()

    masks = np.vstack([epoch_mask(bc, entry_rel[i] + PRIMARY[0],
                                  min(entry_rel[i] + PRIMARY[1], 0.0))
                       for i in range(len(entry_rel))])
    rate, _, _ = rate_in_mask(binned, masks)
    rate = rate[:, idx]

    # baseline rate for the control
    base_masks = np.vstack([epoch_mask(bc, entry_rel[i] - 300, entry_rel[i])
                            for i in range(len(entry_rel))])
    base_rate, _, _ = rate_in_mask(binned, base_masks)
    base_rate = base_rate[:, idx]

    frames = load_frames(get_run(run_id).behavior_path)
    kin = pd.DataFrame([kinematics(frames, tt.entry_time_ms.iloc[t],
                                   tt.choice_time_ms.iloc[t]) for t in idx])
    df = kin.copy()
    df["trial_pos"] = np.arange(len(idx))
    for f in FEATURES:
        v = df[f].astype(float)
        med = v.median()
        v = v.fillna(med)
        df[f + "_z"] = (v - v.mean()) / (v.std() + 1e-9)

    regions = unit_regions(run_id)
    rows, reg_rows = [], []
    for u in range(rate.shape[0]):
        d = df.copy()
        d["rate"] = np.sqrt(np.clip(rate[u], 0, None))
        b = np.sqrt(np.clip(base_rate[u], 0, None))
        d["baseline_z"] = (b - np.nanmean(b)) / (np.nanstd(b) + 1e-9)
        d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["rate", "baseline_z"])
        if len(d) < 60:
            continue
        # univariate
        for f in FEATURES:
            res = anova_terms(ols(f"rate ~ {f}_z", data=d).fit(),
                              f"rate ~ {f}_z")
            if f + "_z" in res:
                rows.append({"run_id": run_id, "unit_id": int(u), "region": regions[u],
                             "model": "univariate", "term": f, **res[f + "_z"]})
        # multivariable
        formula = "rate ~ " + " + ".join(f + "_z" for f in FEATURES) + " + baseline_z"
        res = anova_terms(ols(formula, data=d).fit(), formula)
        for f in FEATURES:
            if f + "_z" in res:
                rows.append({"run_id": run_id, "unit_id": int(u), "region": regions[u],
                             "model": "multivariate", "term": f, **res[f + "_z"]})
        # categorical left/right/still
        d2 = d[d["vx_sign"].isin([-1, 1])] if "vx_sign" in d else d
        if len(d2) >= 60 and d2["vx_sign"].nunique() == 2:
            res = anova_terms(ols("rate ~ C(vx_sign, Sum) + baseline_z", data=d2).fit(),
                              "rate ~ C(vx_sign, Sum) + baseline_z")
            if "C(vx_sign, Sum)" in res:
                rows.append({"run_id": run_id, "unit_id": int(u), "region": regions[u],
                             "model": "categorical", "term": "vx_sign",
                             **res["C(vx_sign, Sum)"]})

    units = pd.DataFrame(rows)
    units["q_fdr"] = np.nan
    for (model, term), g in units.groupby(["model", "term"]):
        p = g["p"].to_numpy(float)
        ok = np.isfinite(p)
        if ok.sum():
            units.loc[g.index[ok], "q_fdr"] = multipletests(p[ok], method="fdr_bh")[1]
    units["sig_fdr"] = units["q_fdr"] < 0.05

    summary = (units.groupby(["model", "term"])
               .agg(n_units=("unit_id", "size"),
                    n_sig_fdr=("sig_fdr", "sum"),
                    pct_sig_fdr=("sig_fdr", lambda x: float(x.mean() * 100)),
                    median_eta2=("eta2", "median"),
                    median_F=("F", "median"))
               .reset_index())
    summary.insert(0, "run_id", run_id)

    tuned = units[units["sig_fdr"]]
    reg = (tuned.groupby(["model", "term", "region"]).size()
           .rename("n_tuned").reset_index())
    reg.insert(0, "run_id", run_id)

    d = out_dir(run_id)
    units.to_csv(d / "kinematic_units.csv", index=False)
    summary.to_csv(d / "kinematic_summary.csv", index=False)
    reg.to_csv(d / "kinematic_regions.csv", index=False)
    df.drop(columns=[c for c in df.columns if c.endswith("_z")]).to_csv(
        d / "kinematic_trials.csv", index=False)
    corr = df[[f for f in FEATURES]].corr(method="spearman")
    corr.to_csv(d / "kinematic_feature_correlation.csv")
    return summary, units, reg, corr


def plot_summary(summary, tag):
    s = summary[summary.model.isin(["univariate", "multivariate"])]
    terms = FEATURES
    uni = [s[(s.model == "univariate") & (s.term == f)]["pct_sig_fdr"].mean()
           for f in terms]
    mul = [s[(s.model == "multivariate") & (s.term == f)]["pct_sig_fdr"].mean()
           for f in terms]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(terms))
    ax.bar(x - 0.2, uni, 0.4, label="univariate", color="#4C72B0")
    ax.bar(x + 0.2, mul, 0.4, label="multivariate (unique)", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels(terms, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("% units FDR<.05")
    ax.legend(fontsize=7)
    ax.set_title("Kinematic tuning in the decision epoch", fontsize=9)
    fig.tight_layout()
    fig.savefig(tag, dpi=150)
    plt.close(fig)


def plot_regions(units, tag):
    tuned = units[(units.sig_fdr) & (units.model == "univariate")]
    terms = FEATURES
    regs = sorted(tuned.region.unique())
    if not regs:
        return
    mat = np.full((len(regs), len(terms)), np.nan)
    for i, r in enumerate(regs):
        for j, f in enumerate(terms):
            g = tuned[(tuned.region == r) & (tuned.term == f)]
            n = units[(units.region == r) & (units.term == f) &
                      (units.model == "univariate")]["unit_id"].nunique()
            mat[i, j] = 100 * g.unit_id.nunique() / n if n else np.nan
    fig, ax = plt.subplots(figsize=(8, 3.0))
    im = ax.imshow(mat, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(terms)))
    ax.set_xticklabels(terms, rotation=30, ha="right", fontsize=7)
    ax.set_yticks(range(len(regs)))
    ax.set_yticklabels(regs, fontsize=7)
    fig.colorbar(im, ax=ax, label="% units tuned")
    fig.tight_layout()
    fig.savefig(tag, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="all")
    args = ap.parse_args()
    runs = list(RUNS) if args.run == "all" else [args.run]

    summaries, units_all, regs = [], [], []
    corr = None
    for r in runs:
        print(f"[kinematic-tuning] {r}", flush=True)
        s, u, rg, c = analyse_run(r)
        summaries.append(s)
        units_all.append(u)
        regs.append(rg)
        corr = c if corr is None else corr
        d = out_dir(r) / "figures"
        d.mkdir(exist_ok=True)
        plot_summary(s, d / "fig_kinematic_tuning.png")
        plot_regions(u, d / "fig_kinematic_regions.png")

    summary = pd.concat(summaries, ignore_index=True)
    units = pd.concat(units_all, ignore_index=True)
    regions = pd.concat(regs, ignore_index=True)
    agg_dir = Path("analysis") / "neural_outputs" / "aggregate"
    agg_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(agg_dir / "kinematic_summary.csv", index=False)
    units.to_csv(agg_dir / "kinematic_units.csv", index=False)
    regions.to_csv(agg_dir / "kinematic_regions.csv", index=False)
    agg = (summary.groupby(["model", "term"])
           .agg(n_sessions=("run_id", "size"),
                mean_pct_sig_fdr=("pct_sig_fdr", "mean"),
                sem_pct_sig_fdr=("pct_sig_fdr", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
                mean_n_sig=("n_sig_fdr", "mean"),
                mean_median_eta2=("median_eta2", "mean"))
           .reset_index())
    agg.to_csv(agg_dir / "kinematic_aggregate.csv", index=False)

    fig_dir = Path("analysis") / "neural_outputs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_summary(summary, fig_dir / "fig_kinematic_tuning_aggregate.png")
    plot_regions(units, fig_dir / "fig_kinematic_regions_aggregate.png")

    # feature correlation matrix (first run, representative)
    if corr is not None:
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(corr)))
        ax.set_yticklabels(corr.index, fontsize=7)
        fig.colorbar(im, ax=ax, label="Spearman rho")
        ax.set_title("Kinematic feature correlations", fontsize=9)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_kinematic_feature_correlation.png", dpi=150)
        plt.close(fig)

    print(agg.to_string(index=False))
    print("done")


if __name__ == "__main__":
    main()
