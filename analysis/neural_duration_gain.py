# # Duration gain: the decision-time signal and what it actually is
#
# The condition-geometry analysis showed that an entry->choice epoch mean
# decodes decision time at 0.62-0.71, and that condition decoding in that
# epoch was a duration artefact. This script characterises the duration signal
# itself:
#
#   * is it a within-trial clock (a ramp), or a trial-level state?
#   * is it a distributed code or one global gain direction?
#   * is it present from the start of the trial?
#   * does it survive within condition, and after removing condition means?
#   * is it uniform across mesial-temporal regions?
#   * is it explained by ball kinematics (speed / path length / displacement)?
#
# Findings on the four EMU sessions (see docs/neural_duration_gain.md):
#   - every unit's rate is positively correlated with decision time
#     (122/122 and 77/77); median rho ~ +0.26 to +0.30;
#   - PC1 of sqrt-stabilised rates explains 15-16% of variance, loads with the
#     same sign on all units, and correlates with duration at ~0.72;
#   - the normalized within-trial profile is FLAT and differs only by offset
#     between duration terciles: rho(first fifth, duration) ~ 0.48,
#     rho(last fifth, duration) ~ 0.47-0.51, rho(last - first) ~ 0.00;
#   - a single early gain value decodes duration terciles at 0.66-0.72;
#   - removing the global gain axis drops duration decoding to chance
#     (0.62 -> 0.46 and 0.64 -> 0.50).
#
# So the signal is a one-dimensional, multiplicative global gain that predicts
# how long the decision will take, not an elapsed-time clock.
#
# Outputs (analysis/neural_outputs/<run>/ and aggregate/):
#   duration_gain.csv, figures/fig_duration_gain_*.png
#
# Run with:
#   .venv-analysis/bin/python analysis/neural_duration_gain.py --run all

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
from scipy.stats import spearmanr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score

from neural_common import RUNS, get_run, out_dir, region_from_channel
from neural_condition_geometry import (build_features, load_run_arrays,
                                       rate_in_mask, epoch_mask)

N_NORM_BINS = 3

# %%
# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def prep(X):
    """sqrt-stabilise and standardise per unit across trials."""
    X = np.sqrt(np.clip(X, 0, None))
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    return np.nan_to_num((X - mu) / sd)


def decode(X, y, seed=0):
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[ok], y[ok].astype(int)
    if len(np.unique(y)) < 2 or len(y) < 40:
        return np.nan
    clf = LDA(solver="lsqr", shrinkage="auto")
    accs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        clf.fit(X[tr], y[tr])
        accs.append(balanced_accuracy_score(y[te], clf.predict(X[te])))
    return float(np.mean(accs))


def terciles(v):
    return pd.qcut(v, 3, labels=False, duplicates="drop")


def load_behavior_frames(behavior_path):
    d = json.load(open(behavior_path))
    T, X, Y, C = [], [], [], []
    for b in d["blocks"]:
        gs = b.get("game_states") or {}
        if not gs or "time" not in gs:
            continue
        T.append(np.asarray(gs["time"], float))
        X.append(np.asarray(gs["ball_x"], float))
        Y.append(np.asarray(gs["ball_y"], float))
        C.append(np.asarray(gs["camera_y"], float))
    T = np.concatenate(T)
    X = np.concatenate(X)
    Y = np.concatenate(Y)
    C = np.concatenate(C)
    o = np.argsort(T)
    return T[o], X[o], Y[o], C[o]


def kinematics(T, X, Y, C, t0, t1):
    m = (T >= t0 + 50.0) & (T < t1)
    if m.sum() < 2:
        return dict(path=np.nan, speed=np.nan, disp=np.nan, rel_y=np.nan)
    x, y, t = X[m], Y[m], T[m] / 1000.0
    step = np.hypot(np.diff(x), np.diff(y))
    dt = np.diff(t)
    dur = max(t[-1] - t[0], 1e-6)
    return dict(path=float(step.sum()),
                speed=float(step.sum() / dur),
                disp=float(np.hypot(x[-1] - x[0], y[-1] - y[0])),
                rel_y=float(np.mean(y - C[m])))


def unit_regions(run_id):
    npz = np.load(out_dir(run_id) / "segmented_spikes_binned.npz", allow_pickle=True)
    unit_ids = npz["unit_ids"]
    um = pd.read_csv(out_dir(run_id) / "unit_metadata.csv")
    mp = {int(r["unit_id"]): region_from_channel(int(r["channel"])) for _, r in um.iterrows()}
    return np.array([mp.get(int(u), "unknown") for u in unit_ids])


def normalized_gain_profile(run_id, mu, sd, nb=N_NORM_BINS):
    """Population gain in `nb` equal fractions of each trial's own epoch.

    ``mu``/``sd`` are the per-unit sqrt-rate mean and SD used to z-score the
    trial-average rates, so the profile is on the same scale as the global gain.
    """
    binned, bc, tt, _ = load_run_arrays(run_id)
    er = (tt.entry_time_ms - tt.choice_time_ms).to_numpy()
    prof = np.full((len(er), nb), np.nan)
    for t in range(len(er)):
        lo = er[t] + 50.0
        L = -lo
        if L < 150:
            continue
        ii = np.floor((bc - lo) / L * nb).astype(int)
        ok = (ii >= 0) & (ii < nb)
        for k in range(nb):
            m = ok & (ii == k)
            if not m.any():
                continue
            sub = binned[:, t, :][:, m]
            v = ~np.isnan(sub)
            cnt = np.where(v, sub, 0).sum(axis=1)
            dur = v.sum(axis=1) * 0.025
            rate = np.divide(cnt, dur, out=np.full(cnt.shape, np.nan), where=dur > 0)
            prof[t, k] = np.nanmean((np.sqrt(np.clip(rate, 0, None)) - mu) / sd)
    return prof


def early_window_controls(run_id, idx, dur, mu, sd):
    """Fixed absolute windows: does the gain predict duration, or only coverage?"""
    binned, bc, tt, _ = load_run_arrays(run_id)
    er = (tt.entry_time_ms - tt.choice_time_ms).to_numpy()
    td = terciles(dur)
    ybin = (dur > np.median(dur)).astype(int)
    rows = []
    for name, lo, hi in [("50_150", 50, 150), ("50_250", 50, 250),
                         ("50_350", 50, 350), ("50_550", 50, 550),
                         ("full", 50, None)]:
        hi2 = 1e9 if hi is None else hi
        masks = np.vstack([epoch_mask(bc, er[i] + lo, min(er[i] + hi2, 0.0))
                           for i in range(len(er))])
        R, _, _ = rate_in_mask(binned, masks)
        A = (np.sqrt(np.clip(R[:, idx], 0, None).T) - mu) / sd
        g = np.nanmean(A, axis=1)
        cov = np.sum((~np.isnan(binned)) & masks[None, :, :],
                     axis=(0, 2))[idx] * 0.025
        rows += [
            {"analysis": "early_window", "key": f"{name}_rho",
             "value": spearmanr(g, dur)[0]},
            {"analysis": "early_window", "key": f"{name}_decode3",
             "value": decode(g.reshape(-1, 1), td)},
            {"analysis": "early_window", "key": f"{name}_decode2",
             "value": decode(g.reshape(-1, 1), ybin)},
        ]
        if name == "50_550":
            rows.append({"analysis": "early_window", "key": "50_550_rho_coverage",
                         "value": spearmanr(g, cov)[0]})
            m = dur > 0.55
            if m.sum() > 40:
                rows += [
                    {"analysis": "censoring", "key": "over55_rho",
                     "value": spearmanr(g[m], dur[m])[0]},
                    {"analysis": "censoring", "key": "over55_decode",
                     "value": decode(g[m].reshape(-1, 1),
                                     (dur[m] > np.median(dur[m])).astype(int))},
                ]
    return rows


def boundary_control(run_id, idx, mu, sd):
    """Gain on the last 200 ms before exit vs the first 200 ms of the next trial."""
    binned, bc, tt, _ = load_run_arrays(run_id)
    exit_rel = (tt.exit_time_ms - tt.choice_time_ms).to_numpy()
    idxset = set(idx.tolist())
    pairs = [(i, i + 1) for i in range(len(tt) - 1)
             if tt.block_index.iloc[i] == tt.block_index.iloc[i + 1]
             and i in idxset and (i + 1) in idxset]
    pre, post = [], []
    for i, j in pairs:
        m1 = epoch_mask(bc, exit_rel[i] - 200.0, exit_rel[i])
        start_j = tt.trial_start_ms.iloc[j] - tt.choice_time_ms.iloc[j]
        m2 = epoch_mask(bc, start_j, start_j + 200.0)
        for trial, m, store in [(i, m1, pre), (j, m2, post)]:
            sub = binned[:, trial, :][:, m]
            v = ~np.isnan(sub)
            rate = np.divide(np.where(v, sub, 0).sum(1), v.sum(1) * 0.025,
                             out=np.full(sub.shape[0], np.nan), where=v.sum(1) > 0)
            store.append(np.nanmean((np.sqrt(np.clip(rate, 0, None)) - mu) / sd))
    pre, post = np.asarray(pre), np.asarray(post)
    ok = np.isfinite(pre) & np.isfinite(post)
    if ok.sum() < 20:
        return []
    return [
        {"analysis": "boundary", "key": "pre_exit_gain", "value": np.nanmean(pre)},
        {"analysis": "boundary", "key": "post_exit_gain", "value": np.nanmean(post)},
        {"analysis": "boundary", "key": "paired_diff", "value": np.nanmean(post - pre)},
        {"analysis": "boundary", "key": "rho_pre_post",
         "value": spearmanr(pre[ok], post[ok])[0]},
    ]


def stability_controls(gain, blocks):
    """How constant is the gain across the session?"""
    df = pd.DataFrame({"g": gain, "block": blocks})
    grp = df.groupby("block").g
    k = grp.size().mean()
    msb = (grp.size() * (grp.mean() - gain.mean()) ** 2).sum() / (len(grp) - 1)
    msw = grp.apply(lambda x: ((x - x.mean()) ** 2).sum()).sum() / (len(gain) - len(grp))
    icc = (msb - msw) / (msb + (k - 1) * msw)
    acf = []
    for lag in [1, 5, 10, 25]:
        a = [gain[i] for i in range(len(gain) - lag) if blocks[i] == blocks[i + lag]]
        b = [gain[i + lag] for i in range(len(gain) - lag) if blocks[i] == blocks[i + lag]]
        acf.append(spearmanr(a, b)[0] if len(a) > 30 else np.nan)
    return [
        {"analysis": "stability", "key": "gain_sd", "value": np.nanstd(gain)},
        {"analysis": "stability", "key": "acf_lag1", "value": acf[0]},
        {"analysis": "stability", "key": "acf_lag5", "value": acf[1]},
        {"analysis": "stability", "key": "acf_lag10", "value": acf[2]},
        {"analysis": "stability", "key": "acf_lag25", "value": acf[3]},
        {"analysis": "stability", "key": "block_icc", "value": icc},
        {"analysis": "stability", "key": "rho_trial_index",
         "value": spearmanr(np.arange(len(gain)), gain)[0]},
    ]

# %%
# --------------------------------------------------------------------------
# Per-run analysis
# --------------------------------------------------------------------------
def analyse_run(run_id):
    F = build_features(run_id)
    cond, keep = F["cond"], F["keep"]
    idx = np.flatnonzero(keep)
    dur = cond.loc[idx, "decision_s"].to_numpy()
    td = terciles(dur)
    A = prep(F["rate_decision"][:, idx].T)          # trials x units
    R = F["rate_decision"][:, idx].T
    mu = np.sqrt(np.clip(R, 0, None)).mean(axis=0)
    sd = np.sqrt(np.clip(R, 0, None)).std(axis=0) + 1e-9
    gain = np.nanmean(A, axis=1)                    # global gain
    rows = []

    def add(analysis, key, value, detail=""):
        rows.append({"run_id": run_id, "analysis": analysis, "key": key,
                     "value": float(value) if np.isfinite(value) else np.nan,
                     "detail": detail})

    # ---- basic properties ------------------------------------------------
    add("coverage", "n_trials", len(idx))
    add("coverage", "n_units", A.shape[1])
    add("gain", "rho_duration", spearmanr(gain, dur)[0])

    rho_u = np.array([spearmanr(A[:, u], dur)[0] for u in range(A.shape[1])])
    add("gain", "frac_units_positive", np.mean(rho_u > 0))
    add("gain", "median_unit_rho", np.median(rho_u))
    add("gain", "min_unit_rho", np.nanmin(rho_u))
    add("gain", "max_unit_rho", np.nanmax(rho_u))

    # PC1 of the standardized population
    Az = A - A.mean(axis=0)
    U, S, Vt = np.linalg.svd(Az, full_matrices=False)
    pc1 = U[:, 0] * S[0]
    add("gain", "pc1_var_explained", S[0] ** 2 / np.sum(S ** 2))
    r_pc = spearmanr(pc1, dur)[0]
    add("gain", "pc1_rho_duration", r_pc)
    add("gain", "pc1_abs_rho_duration", abs(r_pc))
    add("gain", "pc1_same_sign_fraction",
        max((Vt[0] > 0).mean(), (Vt[0] < 0).mean()))

    # ---- decode duration -------------------------------------------------
    g1 = gain.reshape(-1, 1)
    add("decode_duration", "full_epoch", decode(A, td))
    add("decode_duration", "gain_1d", decode(g1, td))
    A_res = A - gain[:, None]                        # remove global gain axis
    add("decode_duration", "after_gain_removal", decode(A_res, td))

    # within condition
    for fac in ["conflict", "strategy"]:
        sub = cond.loc[idx].dropna(subset=[fac])
        sel = sub.index.to_numpy()
        pos = np.isin(idx, sel)
        if pos.sum() < 80:
            continue
        y = sub[fac].to_numpy(int)
        add("decode_duration", f"within_{fac}", decode(A[pos], terciles(dur[pos])))
        # condition decode before / after removing gain
        add("condition_confound", f"{fac}_raw", decode(A[pos], y))
        add("condition_confound", f"{fac}_gain_removed",
            decode(A[pos] - gain[pos, None], y))

    # ---- within-trial profile -------------------------------------------
    prof = normalized_gain_profile(run_id, mu, sd)[idx]
    ok = np.isfinite(prof).all(axis=1)
    first, last = prof[:, 0], prof[:, -1]
    add("profile", "rho_first_bin", spearmanr(first[ok], dur[ok])[0])
    add("profile", "rho_last_bin", spearmanr(last[ok], dur[ok])[0])
    add("profile", "rho_slope_duration", spearmanr((last - first)[ok], dur[ok])[0])
    for q in range(3):
        m = (td == q) & ok
        for k in range(prof.shape[1]):
            add("profile", f"tercile{q}_bin{k}", np.nanmean(prof[m, k]))

    # ---- kinematics ------------------------------------------------------
    run = get_run(run_id)
    T, Xb, Yb, Cb = load_behavior_frames(run.behavior_path)
    tt = pd.read_csv(out_dir(run_id) / "trial_table.csv")
    kin = [kinematics(T, Xb, Yb, Cb, tt.entry_time_ms.iloc[t], tt.choice_time_ms.iloc[t])
           for t in idx]
    kdf = pd.DataFrame(kin)
    add("kinematics", "rho_gain_path", spearmanr(gain, kdf["path"].fillna(kdf["path"].median()))[0])
    add("kinematics", "rho_gain_speed", spearmanr(gain, kdf["speed"].fillna(kdf["speed"].median()))[0])
    add("kinematics", "rho_gain_displacement", spearmanr(gain, kdf["disp"].fillna(kdf["disp"].median()))[0])
    add("kinematics", "rho_path_duration", spearmanr(kdf["path"].fillna(kdf["path"].median()), dur)[0])

    design = np.c_[np.ones(len(gain)),
                   np.log1p(kdf["path"].fillna(kdf["path"].median())),
                   kdf["speed"].fillna(kdf["speed"].median()),
                   kdf["disp"].fillna(kdf["disp"].median()),
                   kdf["rel_y"].fillna(kdf["rel_y"].median())]
    beta = np.linalg.lstsq(design, gain, rcond=None)[0]
    gain_resid = gain - design @ beta
    add("kinematics", "rho_gain_resid_duration", spearmanr(gain_resid, dur)[0])
    add("kinematics", "decode_duration_gain_resid", decode(gain_resid.reshape(-1, 1), td))

    # ---- per region ------------------------------------------------------
    regions = unit_regions(run_id)
    for reg in sorted(set(regions)):
        m = regions == reg
        if m.sum() < 8:
            continue
        g = np.nanmean(A[:, m], axis=1)
        add("region", f"{reg}_n_units", int(m.sum()))
        add("region", f"{reg}_rho_duration", spearmanr(g, dur)[0])
        add("region", f"{reg}_frac_units_positive",
            np.mean([spearmanr(A[:, u], dur)[0] > 0 for u in np.flatnonzero(m)]))
        add("region", f"{reg}_decode_duration", decode(A[:, m], td))

    for extra in (early_window_controls(run_id, idx, dur, mu, sd)
                  + boundary_control(run_id, idx, mu, sd)
                  + stability_controls(gain, cond.loc[idx, "block_index"].to_numpy())):
        extra["run_id"] = run_id
        rows.append(extra)

    return pd.DataFrame(rows)

# %%
# --------------------------------------------------------------------------
# Aggregate + figures
# --------------------------------------------------------------------------
def aggregate(df):
    rows = []
    for (a, k), g in df.groupby(["analysis", "key"]):
        v = g["value"].to_numpy(float)
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        mean = float(v.mean())
        sem = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan
        p_sign = np.nan
        if len(v) >= 3 and not np.isclose(mean, 0):
            rng = np.random.default_rng(0)
            flips = np.array([abs(np.mean(v * rng.choice([-1, 1], len(v))))
                              for _ in range(5000)])
            p_sign = float((flips >= abs(mean)).mean())
        rows.append({"analysis": a, "key": k, "n_sessions": len(v),
                     "mean": mean, "sem": sem, "p_signflip": p_sign})
    return pd.DataFrame(rows)


def plot_scatter(df, saves):
    runs = sorted(df.run_id.unique())
    fig, axes = plt.subplots(1, len(runs), figsize=(3.4 * len(runs), 3.0), sharey=True)
    for ax, r in zip(np.atleast_1d(axes), runs):
        d = df[(df.run_id == r) & (df.analysis == "gain") & (df.key == "rho_duration")]
        rho = float(d["value"].iloc[0]) if len(d) else np.nan
        ax.set_title(f"{r}  rho(gain, duration)={rho:+.2f}", fontsize=9)
        ax.set_xlabel("fraction of trial (entry -> choice)", fontsize=8)
        ax.set_ylabel("global gain (z)", fontsize=8)
        ax.tick_params(labelsize=7)
        pr = df[(df.run_id == r) & (df.analysis == "profile")]
        for q, col in zip(range(3), ["#4C72B0", "#DD8452", "#55A868"]):
            vals = [pr[pr.key == f"tercile{q}_bin{k}"]["value"].mean()
                    for k in range(N_NORM_BINS)]
            ax.plot([(k + 0.5) / N_NORM_BINS for k in range(N_NORM_BINS)],
                    vals, "-o", color=col, ms=4, label=f"tercile {q}")
        ax.axhline(0, color="k", lw=0.6, alpha=0.4)
    np.atleast_1d(axes)[0].legend(fontsize=6, title="decision time", title_fontsize=6)
    fig.tight_layout()
    fig.savefig(saves, dpi=150)
    plt.close(fig)


def plot_control(df, saves):
    runs = sorted(df.run_id.unique())
    full = [df[(df.run_id == r) & (df.analysis == "decode_duration") & (df.key == "full_epoch")]["value"].mean() for r in runs]
    gain1 = [df[(df.run_id == r) & (df.analysis == "decode_duration") & (df.key == "gain_1d")]["value"].mean() for r in runs]
    rem = [df[(df.run_id == r) & (df.analysis == "decode_duration") & (df.key == "after_gain_removal")]["value"].mean() for r in runs]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    x = np.arange(len(runs))
    ax[0].bar(x - 0.25, full, 0.25, label="full epoch", color="#4C72B0")
    ax[0].bar(x, gain1, 0.25, label="gain only (1-D)", color="#55A868")
    ax[0].bar(x + 0.25, rem, 0.25, label="gain removed", color="#C44E52")
    ax[0].axhline(1 / 3, color="k", lw=0.8, ls="--")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(runs, fontsize=7)
    ax[0].set_ylabel("duration decode (balanced accuracy)")
    ax[0].legend(fontsize=7)
    ax[0].set_title("duration decoding", fontsize=9)

    cr = [df[(df.run_id == r) & (df.analysis == "condition_confound") & (df.key == "conflict_raw")]["value"].mean() for r in runs]
    cg = [df[(df.run_id == r) & (df.analysis == "condition_confound") & (df.key == "conflict_gain_removed")]["value"].mean() for r in runs]
    sr = [df[(df.run_id == r) & (df.analysis == "condition_confound") & (df.key == "strategy_raw")]["value"].mean() for r in runs]
    sg = [df[(df.run_id == r) & (df.analysis == "condition_confound") & (df.key == "strategy_gain_removed")]["value"].mean() for r in runs]
    ax[1].plot(x, cr, "o-", label="conflict raw", color="#4C72B0")
    ax[1].plot(x, cg, "o--", label="conflict - gain", color="#4C72B0", alpha=0.5)
    ax[1].plot(x, sr, "s-", label="strategy raw", color="#DD8452")
    ax[1].plot(x, sg, "s--", label="strategy - gain", color="#DD8452", alpha=0.5)
    ax[1].axhline(0.5, color="k", lw=0.8, ls="--")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(runs, fontsize=7)
    ax[1].set_ylabel("condition decode (balanced accuracy)")
    ax[1].legend(fontsize=6)
    ax[1].set_title("condition decoding", fontsize=9)
    fig.tight_layout()
    fig.savefig(saves, dpi=150)
    plt.close(fig)


def plot_regions(df, saves):
    runs = sorted(df.run_id.unique())
    regs = sorted({k.split("_rho_duration")[0] for k in df[df.analysis == "region"].key
                   if k.endswith("_rho_duration")})
    fig, ax = plt.subplots(figsize=(max(5, 1.3 * len(regs)), 3.2))
    x = np.arange(len(regs))
    for i, r in enumerate(runs):
        vals = [df[(df.run_id == r) & (df.analysis == "region") &
                   (df.key == f"{reg}_rho_duration")]["value"].mean() for reg in regs]
        ax.bar(x + (i - 1.5) * 0.2, vals, 0.2, label=r)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(regs, fontsize=7, rotation=20)
    ax.set_ylabel("rho(regional gain, duration)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(saves, dpi=150)
    plt.close(fig)

# %%
# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="all")
    args = ap.parse_args()
    runs = list(RUNS) if args.run == "all" else [args.run]

    per_run = []
    for r in runs:
        print(f"[duration-gain] {r}", flush=True)
        d = analyse_run(r)
        per_run.append(d)
        out_dir(r).joinpath("duration_gain.csv").write_text(d.to_csv(index=False), encoding="utf-8")
        fig_dir = out_dir(r) / "figures"
        fig_dir.mkdir(exist_ok=True)
        plot_scatter(d, fig_dir / "fig_duration_gain_profile.png")
        plot_control(d, fig_dir / "fig_duration_gain_control.png")
        plot_regions(d, fig_dir / "fig_duration_gain_regions.png")

    df = pd.concat(per_run, ignore_index=True)
    agg_dir = Path("analysis") / "neural_outputs" / "aggregate"
    agg_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(agg_dir / "duration_gain.csv", index=False)
    agg = aggregate(df)
    agg.to_csv(agg_dir / "duration_gain_aggregate.csv", index=False)

    fig_dir = Path("analysis") / "neural_outputs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_scatter(df, fig_dir / "fig_duration_gain_profile_aggregate.png")
    plot_control(df, fig_dir / "fig_duration_gain_control_aggregate.png")
    plot_regions(df, fig_dir / "fig_duration_gain_regions_aggregate.png")

    print(agg[agg.analysis.isin(["gain", "decode_duration", "kinematics",
                            "condition_confound", "early_window", "censoring",
                            "boundary", "stability"])]
          .to_string(index=False))
    print("done")


if __name__ == "__main__":
    main()
