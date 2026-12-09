# %% [markdown]
# # Disentangling kinematic tuning: speed vs path vs gain
#
# The epoch-mean analysis cannot separate speed, vertical velocity, path and
# displacement because they are collinear (rho 0.87-0.96), and the global
# movement gain explains most of the shared variance. This script attacks that
# with three analyses:
#
#   1. WITHIN-TRIAL model. Bin each trial's entry+50 -> choice epoch at
#      100-300 ms, and regress single-bin rates on *instantaneous* speed,
#      vy, vx and *accumulated* path, after removing each trial's mean (so the
#      trial-level gain is gone). This asks whether rate tracks the current
#      velocity beyond how far the ball has already travelled.
#      Bin size is chosen by 5-fold cross-validated within-trial R^2 over
#      100, 150, 200, 250 and 300 ms.
#
#   2. PCA of the epoch-mean kinematic features. Tuning to PC1 (the shared
#      movement-magnitude axis) versus PC2/PC3 (possible separable dimensions).
#
#   3. GAIN-RESIDUAL tuning. Regress each unit's epoch rate on the global gain,
#      then test whether any kinematic feature still explains the residual.
#
# Epoch means use entry + 50 -> 350 ms clipped at choice; the within-trial
# analysis uses the full entry + 50 -> choice epoch (variable length, bins
# aligned to entry, incomplete final bin dropped).
#
# Outputs (analysis/neural_outputs/<run>/ and aggregate/):
#   kinematic_disambiguation_{summary,units,bin_cv}.csv,
#   figures/fig_disambiguation_*.png
#
# Run with:
#   .venv-analysis/bin/python analysis/neural_kinematic_disambiguation.py --run all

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
from scipy import stats
from statsmodels.stats.multitest import multipletests

from neural_common import RUNS, get_run, out_dir
from neural_condition_geometry import (build_features, load_run_arrays,
                                       rate_in_mask, epoch_mask)
from neural_kinematic_tuning import load_frames
from neural_duration_gain import unit_regions

BIN_SIZES = [100, 150, 200, 250, 300]
PRIMARY = (50, 350)
FEATURES = ["speed", "vy", "vx", "cum_path", "elapsed"]
N_FOLDS = 5


# %%
def build_bin_table(run_id, idx, B):
    """Rates (units x rows) and bin-level kinematics for one bin size."""
    binned, bc, tt, _ = load_run_arrays(run_id)
    frames = load_frames(get_run(run_id).behavior_path)
    entry = tt.entry_time_ms.to_numpy()
    choice = tt.choice_time_ms.to_numpy()

    rows, cols = [], []
    for t in idx:
        lo, hi = entry[t] + 50.0, choice[t]
        nb = int(np.floor((hi - lo) / B))
        if nb < 1:
            continue
        for b in range(nb):
            t0, t1 = lo + b * B, lo + (b + 1) * B
            m = (bc >= t0 - choice[t]) & (bc < t1 - choice[t])
            if not m.any():
                continue
            sub = binned[:, t, :][:, m]
            valid = ~np.isnan(sub)
            cnt = np.where(valid, sub, 0.0).sum(axis=1)
            dur = valid.sum(axis=1) * 0.025
            rate = np.divide(cnt, dur, out=np.full(cnt.shape, np.nan), where=dur > 0)

            fm = (frames["time"] >= t0) & (frames["time"] < t1)
            if fm.sum() < 1:
                continue
            vx = np.mean(frames["ball_vx"][fm])
            vy = np.mean(frames["ball_vy"][fm])
            speed = float(np.mean(np.hypot(frames["ball_vx"][fm],
                                           frames["ball_vy"][fm])))
            x = float(np.mean(frames["ball_x"][fm]))
            rel_y = float(np.mean(frames["ball_y"][fm] - frames["camera_y"][fm]))
            # accumulated path from epoch start to bin end
            fp = (frames["time"] >= lo) & (frames["time"] <= t1)
            if fp.sum() >= 2:
                step = np.hypot(np.diff(frames["ball_x"][fp]),
                                np.diff(frames["ball_y"][fp]))
                cum_path = float(step.sum())
            else:
                cum_path = np.nan
            rows.append({"trial": int(t), "bin": b,
                         "elapsed": (t0 + t1) / 2.0 - lo,
                         "cum_path": cum_path, "vx": float(vx),
                         "vy": float(vy), "speed": speed,
                         "x": x, "rel_y": rel_y,
                         "bin_ms": B, "n_bins_trial": nb})
            cols.append(rate)
    if not rows:
        return None, None
    R = np.array(cols).T                      # units x rows
    meta = pd.DataFrame(rows)
    return R, meta


def within_fit(y, meta, fold_rng=None):
    """Within-trial OLS (trial means removed) and optional 5-fold CV R^2."""
    d = meta.copy()
    d["y"] = y
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["y"] + FEATURES)
    if len(d) < 200 or d["trial"].nunique() < 30:
        return {}, np.nan
    # global z-score, then remove trial means
    for f in FEATURES:
        d[f] = (d[f] - d[f].mean()) / (d[f].std() + 1e-9)
    for f in FEATURES + ["y"]:
        d[f] = d[f] - d.groupby("trial")[f].transform("mean")
    X = d[FEATURES].to_numpy()
    yy = d["y"].to_numpy()
    trials = d["trial"].to_numpy()

    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    resid = yy - X @ beta
    df = len(yy) - X.shape[1]
    if df < 30:
        return {}, np.nan
    sigma2 = float(resid @ resid / df)
    cov = sigma2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    tval = beta / np.maximum(se, 1e-12)
    pval = 2 * stats.t.sf(np.abs(tval), df)
    eta = tval ** 2 / (tval ** 2 + df)
    out = {f: {"F": float(tval[i] ** 2), "p": float(pval[i]),
               "eta2": float(eta[i])} for i, f in enumerate(FEATURES)}

    cv_r2 = np.nan
    if fold_rng is not None:
        ut = np.unique(trials)
        fold_rng.shuffle(ut)
        folds = np.array_split(ut, N_FOLDS)
        r2s = []
        for te in folds:
            tr_mask = ~np.isin(trials, te)
            te_mask = np.isin(trials, te)
            if tr_mask.sum() < 100 or te_mask.sum() < 30:
                continue
            b, *_ = np.linalg.lstsq(X[tr_mask], yy[tr_mask], rcond=None)
            pred = X[te_mask] @ b
            sst = np.sum((yy[te_mask] - yy[te_mask].mean()) ** 2)
            if sst <= 0:
                continue
            r2s.append(1 - np.sum((yy[te_mask] - pred) ** 2) / sst)
        if r2s:
            cv_r2 = float(np.mean(r2s))
    return out, cv_r2


def epoch_features(run_id, idx, F):
    """Epoch-mean kinematic features and rates for the between-trial analyses."""
    binned, bc, tt, _ = load_run_arrays(run_id)
    frames = load_frames(get_run(run_id).behavior_path)
    entry = tt.entry_time_ms.to_numpy()
    choice = tt.choice_time_ms.to_numpy()
    feats = []
    for t in idx:
        t0, t1 = entry[t] + 50.0, min(entry[t] + PRIMARY[1], choice[t])
        fm = (frames["time"] >= t0) & (frames["time"] < t1)
        if fm.sum() < 1:
            feats.append({f: np.nan for f in ["speed", "vy", "vx", "cum_path",
                                              "x", "rel_y", "disp"]})
            continue
        vx = np.mean(frames["ball_vx"][fm])
        vy = np.mean(frames["ball_vy"][fm])
        speed = float(np.mean(np.hypot(frames["ball_vx"][fm], frames["ball_vy"][fm])))
        step = np.hypot(np.diff(frames["ball_x"][fm]), np.diff(frames["ball_y"][fm]))
        path = float(step.sum())
        disp = float(np.hypot(frames["ball_x"][fm][-1] - frames["ball_x"][fm][0],
                              frames["ball_y"][fm][-1] - frames["ball_y"][fm][0]))
        feats.append({"speed": speed, "vy": float(vy), "vx": float(vx),
                      "cum_path": path, "x": float(np.mean(frames["ball_x"][fm])),
                      "rel_y": float(np.mean(frames["ball_y"][fm] -
                                             frames["camera_y"][fm])),
                      "disp": disp})
    fdf = pd.DataFrame(feats)
    masks = np.vstack([epoch_mask(bc,
                                  entry[t] + 50.0 - choice[t],
                                  min(entry[t] + PRIMARY[1], choice[t]) - choice[t])
                       for t in range(len(entry))])
    rate, _, _ = rate_in_mask(binned, masks)
    return rate[:, idx], fdf


def univariate(y, x, rng=None):
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 60:
        return np.nan, np.nan
    yy, xx = y[ok], x[ok]
    xx = (xx - xx.mean()) / (xx.std() + 1e-9)
    X = np.c_[np.ones(len(xx)), xx]
    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    resid = yy - X @ beta
    df = len(yy) - 2
    sigma2 = float(resid @ resid / df)
    se = np.sqrt(np.clip(np.diag(sigma2 * np.linalg.pinv(X.T @ X)), 0, None))
    t = beta[1] / max(se[1], 1e-12)
    p = 2 * stats.t.sf(abs(t), df)
    eta = t ** 2 / (t ** 2 + df)
    return float(p), float(eta)


def analyse_run(run_id):
    F = build_features(run_id)
    keep = F["keep"]
    idx = np.flatnonzero(keep)
    rows, cv_rows = [], []

    # ---- 1. within-trial, bin-size cross-validation ---------------------
    for B in BIN_SIZES:
        R, meta = build_bin_table(run_id, idx, B)
        if R is None:
            continue
        rng = np.random.default_rng(0)
        r2s = []
        for u in range(R.shape[0]):
            _, r2 = within_fit(np.sqrt(np.clip(R[u], 0, None)), meta, fold_rng=rng)
            if np.isfinite(r2):
                r2s.append(r2)
        cv_rows.append({"run_id": run_id, "bin_ms": B,
                        "n_rows": len(meta),
                        "bins_per_trial": float(meta.groupby("trial").size().mean()),
                        "median_cv_r2": float(np.nanmedian(r2s)) if r2s else np.nan,
                        "n_units": len(r2s)})

    cv = pd.DataFrame(cv_rows)
    if len(cv) and np.isfinite(cv["median_cv_r2"]).any():
        best_B = int(cv.loc[cv["median_cv_r2"].idxmax(), "bin_ms"])
    else:
        best_B = 100

    # ---- 2. within-trial model at the chosen bin size -------------------
    R, meta = build_bin_table(run_id, idx, best_B)
    regions = unit_regions(run_id)
    unit_rows = []
    for u in range(R.shape[0]):
        res, _ = within_fit(np.sqrt(np.clip(R[u], 0, None)), meta)
        for term, v in res.items():
            unit_rows.append({"run_id": run_id, "unit_id": int(u),
                              "region": regions[u],
                              "model": f"within_{best_B}ms", "term": term, **v})

    # ---- 3. PCA of epoch-mean kinematics --------------------------------
    rate, fdf = epoch_features(run_id, idx, F)
    fz = fdf.copy()
    for c in fz.columns:
        v = fz[c].astype(float)
        v = v.fillna(v.median())
        fz[c] = (v - v.mean()) / (v.std() + 1e-9)
    U, S, Vt = np.linalg.svd(fz.to_numpy(), full_matrices=False)
    scores = U * S
    var = S ** 2 / np.sum(S ** 2)
    for pc in range(3):
        for u in range(rate.shape[0]):
            p, eta = univariate(rate[u], scores[:, pc])
            unit_rows.append({"run_id": run_id, "unit_id": int(u),
                              "region": regions[u],
                              "model": "pca", "term": f"PC{pc+1}",
                              "F": np.nan, "p": p, "eta2": eta})
    pca_var = {f"PC{i+1}": float(var[i]) for i in range(3)}

    # ---- 4. gain-residual tuning ---------------------------------------
    S_ = np.sqrt(np.clip(rate, 0, None))
    Z = (S_ - S_.mean(0)) / (S_.std(0) + 1e-9)
    for u in range(rate.shape[0]):
        # leave-one-out gain: do NOT include the tested unit in the gain
        gain = (Z.sum(0) - Z[u]) / max(Z.shape[0] - 1, 1)
        y = np.sqrt(np.clip(rate[u], 0, None))
        ok = np.isfinite(y) & np.isfinite(gain)
        if ok.sum() < 60:
            continue
        yy = y[ok]
        gz = (gain[ok] - gain[ok].mean()) / (gain[ok].std() + 1e-9)
        X0 = np.c_[np.ones(ok.sum()), gz]
        b0, *_ = np.linalg.lstsq(X0, yy, rcond=None)
        sst = float(np.sum((yy - yy.mean()) ** 2))
        r2_0 = 1 - float(np.sum((yy - X0 @ b0) ** 2)) / max(sst, 1e-12)
        for f in ["speed", "vy", "vx", "cum_path", "disp"]:
            x = fdf[f].to_numpy()[ok]
            x = np.where(np.isfinite(x), x, np.nanmedian(x))
            xz = (x - x.mean()) / (x.std() + 1e-9)
            X1 = np.c_[X0, xz]
            b1, *_ = np.linalg.lstsq(X1, yy, rcond=None)
            resid = yy - X1 @ b1
            df = len(yy) - X1.shape[1]
            sigma2 = float(resid @ resid / df)
            cov = sigma2 * np.linalg.pinv(X1.T @ X1)
            se = np.sqrt(np.clip(np.diag(cov), 0, None))
            t = b1[-1] / max(se[-1], 1e-12)
            p = 2 * stats.t.sf(abs(t), df)
            r2_1 = 1 - float(np.sum(resid ** 2)) / max(sst, 1e-12)
            unit_rows.append({"run_id": run_id, "unit_id": int(u),
                              "region": regions[u],
                              "model": "gain_resid", "term": f,
                              "F": float(t ** 2), "p": float(p),
                              "eta2": float(max(r2_1 - r2_0, 0.0))})

    units = pd.DataFrame(unit_rows)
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
                    median_eta2=("eta2", "median"))
               .reset_index())
    summary.insert(0, "run_id", run_id)
    for k, v in pca_var.items():
        summary.loc[len(summary)] = {"run_id": run_id, "model": "pca_var",
                                     "term": k, "n_units": np.nan,
                                     "n_sig_fdr": np.nan, "pct_sig_fdr": np.nan,
                                     "median_eta2": v}

    d = out_dir(run_id)
    units.to_csv(d / "kinematic_disambiguation_units.csv", index=False)
    summary.to_csv(d / "kinematic_disambiguation_summary.csv", index=False)
    cv.to_csv(d / "kinematic_disambiguation_bin_cv.csv", index=False)
    return summary, units, cv, best_B


def plot_cv(cv, tag):
    fig, ax = plt.subplots(figsize=(5, 3))
    for r, g in cv.groupby("run_id"):
        ax.plot(g["bin_ms"], g["median_cv_r2"], "-o", ms=4, label=r)
    ax.set_xlabel("bin size (ms)")
    ax.set_ylabel("median within-trial CV R²")
    ax.legend(fontsize=7)
    ax.set_title("Bin size chosen by cross-validation", fontsize=9)
    fig.tight_layout()
    fig.savefig(tag, dpi=150)
    plt.close(fig)


def plot_summary(summary, tag):
    s = summary[summary.model.str.startswith("within")]
    if not len(s):
        return
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.bar(range(len(s)), s["pct_sig_fdr"], color="#4C72B0")
    ax.set_xticks(range(len(s)))
    ax.set_xticklabels(s["term"], rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("% units FDR<.05")
    ax.set_title("Within-trial kinematic tuning (trial means removed)", fontsize=9)
    fig.tight_layout()
    fig.savefig(tag, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="all")
    args = ap.parse_args()
    runs = list(RUNS) if args.run == "all" else [args.run]

    sums, units_all, cvs = [], [], []
    for r in runs:
        print(f"[disambiguation] {r}", flush=True)
        s, u, c, best = analyse_run(r)
        sums.append(s)
        units_all.append(u)
        cvs.append(c)
        d = out_dir(r) / "figures"
        d.mkdir(exist_ok=True)
        plot_cv(c, d / "fig_disambiguation_bin_cv.png")
        plot_summary(s, d / "fig_disambiguation_within_trial.png")
        print(f"  chosen bin size: {best} ms", flush=True)

    summary = pd.concat(sums, ignore_index=True)
    units = pd.concat(units_all, ignore_index=True)
    cv = pd.concat(cvs, ignore_index=True)
    agg_dir = Path("analysis") / "neural_outputs" / "aggregate"
    agg_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(agg_dir / "kinematic_disambiguation_summary.csv", index=False)
    units.to_csv(agg_dir / "kinematic_disambiguation_units.csv", index=False)
    cv.to_csv(agg_dir / "kinematic_disambiguation_bin_cv.csv", index=False)

    agg = (summary[summary.model != "pca_var"]
           .groupby(["model", "term"])
           .agg(n_sessions=("run_id", "size"),
                mean_pct_sig_fdr=("pct_sig_fdr", "mean"),
                sem_pct_sig_fdr=("pct_sig_fdr",
                                 lambda x: x.std(ddof=1) / np.sqrt(len(x))),
                mean_n_sig=("n_sig_fdr", "mean"),
                mean_median_eta2=("median_eta2", "mean"))
           .reset_index())
    agg.to_csv(agg_dir / "kinematic_disambiguation_aggregate.csv", index=False)
    pca_var = summary[summary.model == "pca_var"].pivot_table(
        index="term", columns="run_id", values="median_eta2")
    pca_var.to_csv(agg_dir / "kinematic_disambiguation_pca_variance.csv")

    fig_dir = Path("analysis") / "neural_outputs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_cv(cv, fig_dir / "fig_disambiguation_bin_cv_aggregate.png")
    plot_summary(summary, fig_dir / "fig_disambiguation_within_trial_aggregate.png")

    print(cv.groupby("run_id").apply(
        lambda g: int(g.loc[g["median_cv_r2"].idxmax(), "bin_ms"])).to_string())
    print(agg.to_string(index=False))
    print("\nPCA variance:")
    print(pca_var.round(3).to_string())
    print("done")


if __name__ == "__main__":
    main()
