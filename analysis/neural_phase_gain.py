# %% [markdown]
# # Phase-specific gain: falling vs horizontal movement
#
# The gain is higher on long, slow, horizontal trials and lower on short, fast,
# falling trials. This asks whether that is a *within-trial phase* effect:
# is the gain higher in bins where the ball is moving horizontally than in bins
# where it is falling?
#
# Method
# ------
# Continuous 100 ms bins across the full trial [trial_start, exit] (the decision
# epoch alone has too few falling bins: ~3%). Each bin is classified from its
# mean kinematics:
#
#   horizontal : mean |vx| >= mean |vy|
#   falling    : mean vy > 0 and mean |vy| > mean |vx|
#   rising     : mean vy < 0 and mean |vy| > mean |vx|
#
# Population gain per bin = mean over units of z-scored sqrt rate (z across all
# bins). Comparisons:
#
#   1. overall: gain in falling vs horizontal bins
#   2. paired within trial: trials containing both phases
#   3. within-trial regression: phase effect controlling elapsed time
#   4. trial level: fraction of falling bins vs trial mean gain
#
# Outputs (analysis/neural_outputs/<run>/ and aggregate/):
#   phase_gain_{bins,trials,summary}.csv, figures/fig_phase_gain.png
#
# Run with:
#   .venv-analysis/bin/python analysis/neural_phase_gain.py --run all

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

from neural_common import RUNS, get_run, out_dir
from neural_condition_geometry import build_features, load_run_arrays
from neural_kinematic_tuning import load_frames

BIN_MS = 100


def phase_bins(run_id, idx, window="full"):
    binned, bc, tt, _ = load_run_arrays(run_id)
    fr = load_frames(get_run(run_id).behavior_path)
    start = tt.trial_start_ms.to_numpy()
    exit_ = tt.exit_time_ms.to_numpy()
    entry = tt.entry_time_ms.to_numpy()
    choice = tt.choice_time_ms.to_numpy()

    rows, cols = [], []
    for t in idx:
        if window == "full":
            lo, hi = start[t], exit_[t]
        else:
            lo, hi = entry[t] + 50.0, choice[t]
        edges = np.arange(lo, hi, BIN_MS)
        for a in edges:
            b = a + BIN_MS
            m = (bc >= a - choice[t]) & (bc < b - choice[t])
            if not m.any():
                continue
            sub = binned[:, t, :][:, m]
            valid = ~np.isnan(sub)
            cnt = np.where(valid, sub, 0.0).sum(axis=1)
            dur = valid.sum(axis=1) * 0.025
            rate = np.divide(cnt, dur, out=np.full(cnt.shape, np.nan), where=dur > 0)
            fm = (fr["time"] >= a) & (fr["time"] < b)
            if fm.sum() < 1:
                continue
            vx = float(np.mean(np.abs(fr["ball_vx"][fm])))
            vy_signed = float(np.mean(fr["ball_vy"][fm]))
            vy = abs(vy_signed)
            if vx >= vy:
                phase = "horizontal"
            elif vy_signed > 0:
                phase = "falling"
            else:
                phase = "rising"
            rows.append({"trial": int(t), "bin": int(a), "phase": phase,
                         "abs_vx": vx, "abs_vy": vy,
                         "elapsed": (a + BIN_MS / 2 - lo) / 1000.0})
            cols.append(rate)
    if not rows:
        return None, None
    R = np.array(cols).T
    meta = pd.DataFrame(rows)
    return R, meta


def bin_gain(R):
    S = np.sqrt(np.clip(R, 0, None))
    mu = np.nanmean(S, axis=1, keepdims=True)
    sd = np.nanstd(S, axis=1, keepdims=True)
    Z = (S - mu) / (sd + 1e-9)
    return np.nanmean(Z, axis=0)


def analyse_run(run_id, window="full"):
    F = build_features(run_id)
    idx = np.flatnonzero(F["keep"])
    R, meta = phase_bins(run_id, idx, window=window)
    if R is None:
        return pd.DataFrame(), pd.DataFrame()
    meta = meta.copy()
    meta["gain"] = bin_gain(R)
    meta = meta.dropna(subset=["gain"])

    # ---- overall phase comparison --------------------------------------
    rows = []
    for a, b in [("falling", "horizontal"), ("rising", "horizontal")]:
        x = meta.loc[meta.phase == a, "gain"].to_numpy()
        y = meta.loc[meta.phase == b, "gain"].to_numpy()
        if len(x) < 10 or len(y) < 10:
            continue
        d = float(np.mean(x) - np.mean(y))
        sd = np.sqrt((np.var(x, ddof=1) + np.var(y, ddof=1)) / 2)
        rows.append({"run_id": run_id, "window": window, "analysis": "overall",
                     "phase": a, "ref": b, "n_phase": len(x), "n_ref": len(y),
                     "mean_phase": float(np.mean(x)), "mean_ref": float(np.mean(y)),
                     "diff": d, "cohens_d": d / sd if sd > 0 else np.nan,
                     "p": float(stats.mannwhitneyu(x, y).pvalue)})

    # ---- paired within trial -------------------------------------------
    piv = meta.pivot_table(index="trial", columns="phase", values="gain", aggfunc="mean")
    cnt = meta.pivot_table(index="trial", columns="phase", values="gain", aggfunc="size")
    if {"falling", "horizontal"}.issubset(piv.columns):
        both = piv.dropna(subset=["falling", "horizontal"])
        both = both[(cnt["falling"] >= 1) & (cnt["horizontal"] >= 1)]
        if len(both) >= 10:
            diff = (both["falling"] - both["horizontal"]).to_numpy()
            t = stats.ttest_1samp(diff, 0.0)
            rows.append({"run_id": run_id, "window": window, "analysis": "paired",
                         "phase": "falling", "ref": "horizontal",
                         "n_phase": len(both), "n_ref": len(both),
                         "mean_phase": float(both["falling"].mean()),
                         "mean_ref": float(both["horizontal"].mean()),
                         "diff": float(diff.mean()),
                         "cohens_d": float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else np.nan,
                         "p": float(t.pvalue)})

    # ---- within-trial regression controlling elapsed time ---------------
    dd = meta.copy()
    for c in ["gain", "elapsed"]:
        dd[c] = dd[c] - dd.groupby("trial")[c].transform("mean")
    dd = dd[dd.phase.isin(["falling", "horizontal"])]
    dd["is_falling"] = (dd.phase == "falling").astype(float)
    if dd.is_falling.nunique() == 2 and len(dd) > 100:
        X = np.c_[np.ones(len(dd)), dd["is_falling"], dd["elapsed"]]
        y = dd["gain"].to_numpy()
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        df = len(dd) - X.shape[1]
        sigma2 = float(resid @ resid / df)
        cov = sigma2 * np.linalg.pinv(X.T @ X)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
        t = beta[1] / max(se[1], 1e-12)
        rows.append({"run_id": run_id, "window": window,
                     "analysis": "within_regression", "phase": "falling",
                     "ref": "horizontal", "n_phase": int(dd.is_falling.sum()),
                     "n_ref": int((1 - dd.is_falling).sum()),
                     "mean_phase": np.nan, "mean_ref": np.nan,
                     "diff": float(beta[1]),
                     "cohens_d": np.nan,
                     "p": float(2 * stats.t.sf(abs(t), df))})

    # ---- trial level: fraction falling vs trial gain --------------------
    trial = meta.groupby("trial").agg(gain=("gain", "mean"),
                                      frac_falling=("phase", lambda s: np.mean(s == "falling")),
                                      frac_horizontal=("phase", lambda s: np.mean(s == "horizontal")))
    piv_t = meta.pivot_table(index="trial", columns="phase", values="gain", aggfunc="mean")
    trial = trial.join(piv_t.add_prefix("gain_"))
    trial = trial.reset_index()
    if len(trial) > 30 and trial["frac_falling"].nunique() > 2:
        rho, p = stats.spearmanr(trial["gain"], trial["frac_falling"])
        rows.append({"run_id": run_id, "window": window, "analysis": "trial_level",
                     "phase": "frac_falling", "ref": "gain",
                     "n_phase": len(trial), "n_ref": len(trial),
                     "mean_phase": np.nan, "mean_ref": np.nan,
                     "diff": float(rho), "cohens_d": np.nan, "p": float(p)})

    return pd.DataFrame(rows), trial


def plot_paired(trials, tag):
    if not trials:
        return
    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    for i, (r, t) in enumerate(trials):
        if {"gain_falling", "gain_horizontal"}.issubset(t.columns):
            b = t.dropna(subset=["gain_falling", "gain_horizontal"])
            ax.scatter(b["gain_horizontal"], b["gain_falling"], s=8, alpha=0.5, label=r)
    lims = ax.get_xlim()
    ax.plot(lims, lims, "k--", lw=0.8)
    ax.set_xlabel("gain in horizontal bins")
    ax.set_ylabel("gain in falling bins")
    ax.set_title("Phase-specific gain (paired within trial)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(tag, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="all")
    args = ap.parse_args()
    runs = list(RUNS) if args.run == "all" else [args.run]

    sums, trials = [], []
    for r in runs:
        print(f"[phase-gain] {r}", flush=True)
        s, t = analyse_run(r, window="full")
        if len(s):
            sums.append(s)
        if len(t):
            t["run_id"] = r
            trials.append(t)

    if not sums:
        print("no results")
        return
    df = pd.concat(sums, ignore_index=True)
    tr = pd.concat(trials, ignore_index=True) if trials else pd.DataFrame()
    agg_dir = Path("analysis") / "neural_outputs" / "aggregate"
    agg_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(agg_dir / "phase_gain_summary.csv", index=False)
    if len(tr):
        tr.to_csv(agg_dir / "phase_gain_trials.csv", index=False)

    agg = (df.groupby(["window", "analysis", "phase", "ref"])
           .agg(n_sessions=("run_id", "size"),
                mean_diff=("diff", "mean"),
                sem_diff=("diff", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
                mean_d=("cohens_d", "mean"),
                n_phase=("n_phase", "mean"),
                p_median=("p", "median"))
           .reset_index())
    agg.to_csv(agg_dir / "phase_gain_aggregate.csv", index=False)

    fig_dir = Path("analysis") / "neural_outputs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    per_run = [(r, t) for r, t in tr.groupby("run_id")] if len(tr) else []
    plot_paired(per_run, fig_dir / "fig_phase_gain.png")

    print(agg.to_string(index=False))
    print(df.to_string(index=False))
    print("done")


if __name__ == "__main__":
    main()
