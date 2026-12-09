# %% [markdown]
# # Condition geometry: rate, distance, variance, parallelism (Courellis-style)
#
# Imitates the Fig. 4 analysis of Courellis et al. 2024 (*Abstract
# representations emerge in human hippocampal neurons during inference*) on the
# falldown EMU sessions, for four conditions:
#
#   conflict   |Δplan − Δgreedy| from the level's costs (imposed by geometry)
#   height     ball_y − camera_y at entry (imposed by physics)
#   side       chosen hole >= 6  (chosen; motor positive control)
#   strategy   planning vs greedy (chosen)
#
# Experiment 1 (paper-faithful): 2 x 2 x 2 space of conflict x height x side
#   -> 8 conditions, all 35 balanced dichotomies available; named dichotomies
#   are conflict / height / side / the 3-way interaction.
# Experiment 2 (strategy): planning vs greedy, balanced by subsampling, with
#   side / height / conflict / entry-quartile as parallelism contexts.
#
# Time frames
# -----------
# fixed300 (PRIMARY) : choice - [300, 0] ms, equal duration for every trial
# epoch              : entry (+50 ms guard) -> choice, counts / covered duration
# epoch_resid        : epoch rates with a linear decision-time term removed per unit
# companions         : entry + [0, 300] ms; execution choice + 50 ms -> exit;
#                      Fano on fixed 500 ms counts (choice - [500, 0])
# No zero padding is used: rates are counts / covered duration and every
# projection uses only covered bins.
#
# Duration control
# ----------------
# Decision time is the epoch length, and the epoch mean still encodes its
# composition. Every representation therefore also decodes a median split of
# decision time with the same features and contexts (metric `ccgp_duration`).
# A condition result is only interpretable if it is not matched by duration.
# In the earlier epoch analysis duration decoded at 0.79-0.80 while conflict
# decoded at 0.54; the equal-duration window removes both, which is why
# fixed300 is the primary representation.
#
# Metrics (paper order)
# ---------------------
# M1 mean firing rate (Hz, per unit per condition; delta across conditions)
# M2 cross-validated (crossnobis-style) centroid distance between rate-space
#    classes, in Hz^2; the raw centroid distance is kept as a descriptive column
# M3 coding-direction variance, projected on the centroid-difference direction
#    (decoder-free; no LDA weights are used for this), averaged over splits
# M4 Fano factor per unit per condition (fixed 500 ms counts)
# M5 cross-validated parallelism score: cosine between coding vectors estimated
#    from disjoint trial halves in disjoint context cells
# M6 modulation consistency: sign agreement of a unit's modulation across contexts
# M7 CCGP: leave-one-context-out LDA on per-unit mean rates (one feature/unit)
#
# Outputs (analysis/neural_outputs/<run>/ and aggregate/):
#   condition_design_audit.csv, condition_trials.csv, condition_geometry.csv,
#   condition_geometry_aggregate.csv, figures/fig_condition_geometry.png
#
# Run with:
#   .venv-analysis/bin/python analysis/neural_condition_geometry.py --run yfz_1

# %%
import argparse
import json
import warnings
from itertools import combinations
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, spearmanr
from statsmodels.stats.multitest import multipletests
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score

from neural_common import RUNS, get_run, out_dir

BIN_MS = 25.0
N_PERM = 200
N_PERM_CCGP = 100

FACTORS = ["conflict", "height", "side", "strategy"]

# %%
# --------------------------------------------------------------------------
# Data loading and epoch extraction
# --------------------------------------------------------------------------
def load_run_arrays(run_id):
    d = out_dir(run_id)
    npz = np.load(d / "segmented_spikes_binned.npz", allow_pickle=True)
    binned = npz["binned"]              # (units, trials, bins), NaN outside coverage
    bc = npz["bin_centers"]             # ms relative to choice
    tt = pd.read_csv(d / "trial_table.csv")
    lab = pd.read_csv(d / "trial_labels.csv")
    assert len(tt) == binned.shape[1], (len(tt), binned.shape)
    return binned, bc, tt, lab


def load_ball_rel_y(behavior_path):
    """`ball_y - camera_y` sampled at every game-state frame, on the trial clock."""
    d = json.load(open(behavior_path))
    T, Y, C = [], [], []
    for b in d["blocks"]:
        gs = b.get("game_states") or {}
        if not gs or "time" not in gs:
            continue
        T.append(np.asarray(gs["time"], float))
        Y.append(np.asarray(gs["ball_y"], float))
        C.append(np.asarray(gs["camera_y"], float))
    T = np.concatenate(T)
    rel = np.concatenate(Y) - np.concatenate(C)
    o = np.argsort(T)
    return T[o], rel[o]


def sample_at(times, values, query_ms):
    idx = np.clip(np.searchsorted(times, query_ms), 0, len(times) - 1)
    return values[idx]


def epoch_mask(bc, lo_ms, hi_ms):
    return (bc >= lo_ms) & (bc < hi_ms)


def rate_in_mask(binned, mask):
    """Mean rate (Hz) per unit per trial inside ``mask``; NaN where no coverage.

    ``mask`` is either (bins,) or (trials, bins). Counts are summed and divided
    by the number of covered bins - never zero-padded.
    """
    mask = np.asarray(mask, bool)
    if mask.ndim == 1:
        m = np.broadcast_to(mask[None, None, :], binned.shape)
    else:
        m = np.broadcast_to(mask[None, :, :], binned.shape)
    valid = (~np.isnan(binned)) & m
    counts = np.where(valid, binned, 0.0).sum(axis=2)
    dur = valid.sum(axis=2) * (BIN_MS / 1000.0)
    rate = np.divide(counts, dur, out=np.full(counts.shape, np.nan, float), where=dur > 0)
    return rate, counts, dur


def build_features(run_id):
    binned, bc, tt, lab = load_run_arrays(run_id)
    run = get_run(run_id)
    times, rel_y = load_ball_rel_y(run.behavior_path)

    entry_rel = (tt.entry_time_ms - tt.choice_time_ms).to_numpy()   # ms, negative
    exit_rel = (tt.exit_time_ms - tt.choice_time_ms).to_numpy()
    decision_s = (tt.choice_time_ms - tt.entry_time_ms).to_numpy() / 1000.0
    exec_s = (tt.exit_time_ms - tt.choice_time_ms).to_numpy() / 1000.0

    feats = {}
    # decision epoch: entry + 50 ms guard -> choice
    masks = np.vstack([epoch_mask(bc, e + 50.0, 0.0) for e in entry_rel])
    feats["rate_decision"], _, _ = rate_in_mask(binned, masks)
    # entry-locked 300 ms
    masks = np.vstack([epoch_mask(bc, e + 50.0, e + 350.0) for e in entry_rel])
    feats["rate_entry300"], _, _ = rate_in_mask(binned, masks)
    # pre-choice 300 ms
    feats["rate_prechoice"], _, _ = rate_in_mask(binned, epoch_mask(bc, -300.0, 0.0))
    # execution epoch: choice + 50 ms guard -> exit
    masks = np.vstack([epoch_mask(bc, 50.0, x) for x in exit_rel])
    feats["rate_exec"], _, _ = rate_in_mask(binned, masks)
    # execution 300 ms
    feats["rate_exec300"], _, _ = rate_in_mask(binned, epoch_mask(bc, 50.0, 350.0))
    # Fano window: fixed 500 ms counts before choice
    _, fano_counts, _ = rate_in_mask(binned, epoch_mask(bc, -500.0, 0.0))

    # ---- condition table -------------------------------------------------
    conf = np.abs((lab["planning_cost_L"] - lab["planning_cost_R"])
                  - (lab["greedy_cost_L"] - lab["greedy_cost_R"])).to_numpy()
    ball_y = sample_at(times, rel_y, tt.entry_time_ms.to_numpy())
    side = (lab["choice_hole"].to_numpy() >= 6).astype(int)
    cond = pd.DataFrame({
        "trial_id": lab["trial_id"].to_numpy(),
        "block_index": lab["block_index"].to_numpy(),
        "entry_hole": lab["entry_hole"].to_numpy(),
        "choice_hole": lab["choice_hole"].to_numpy(),
        "condition": lab["condition"].to_numpy(),
        "conflict_mag": conf,
        "ball_y_entry": ball_y,
        "side": side,
        "decision_s": decision_s,
        "exec_s": exec_s,
        "n_units_covered": np.sum(~np.isnan(feats["rate_decision"]), axis=0),
    })
    cond["conflict"] = (conf > np.nanmedian(conf)).astype(int)          # 1 = high
    cond["height"] = (ball_y < np.nanmedian(ball_y)).astype(int)        # 1 = near death
    cond["strategy"] = np.where(cond["condition"] == "planning", 1,
                                np.where(cond["condition"] == "greedy", 0, np.nan))
    cond["entry_q"] = pd.qcut(cond["entry_hole"], 4, labels=False).astype(int)
    cond["block_half"] = (cond["block_index"] > cond["block_index"].median()).astype(int)

    # inclusion: epoch has coverage and is not censored by the +/-2 s window
    keep = ((cond["n_units_covered"] > 0)
            & (cond["decision_s"] <= 2.0)
            & np.isfinite(cond["ball_y_entry"])).to_numpy()

    feats["cond"] = cond
    feats["keep"] = keep
    feats["fano_counts"] = fano_counts
    feats["units"] = binned.shape[0]
    return feats


# %%
# --------------------------------------------------------------------------
# Phase 0 - design audit
# --------------------------------------------------------------------------
def audit_design(run_id, F):
    cond, keep = F["cond"], F["keep"]
    rows = []
    designs = {
        "8cell_conflict_height_side": ["conflict", "height", "side"],
        "strategy_x_side": ["strategy", "side"],
        "strategy_x_conflict": ["strategy", "conflict"],
        "strategy_x_height": ["strategy", "height"],
        "conflict_x_height": ["conflict", "height"],
    }
    for name, cols in designs.items():
        sub = cond[keep].dropna(subset=cols)
        for key, n in sub.groupby(cols).size().items():
            rows.append({"run_id": run_id, "check": "cell_count", "design": name,
                         "cell": str(key), "value": float(n), "detail": ""})
    for f in FACTORS:
        sub = cond[keep].dropna(subset=[f])
        for level, g in sub.groupby(f):
            rows.append({"run_id": run_id, "check": "duration", "design": f,
                         "cell": f"{f}={int(level)}",
                         "value": float(g["decision_s"].median()),
                         "detail": "median decision time (s)"})
        rho, p = spearmanr(sub[f], sub["decision_s"])
        rows.append({"run_id": run_id, "check": "factor_duration_rho", "design": f,
                     "cell": f, "value": float(rho), "detail": f"p={p:.3g}"})
    rows.append({"run_id": run_id, "check": "coverage", "design": "decision_epoch",
                 "cell": "included_trials", "value": float(keep.sum()),
                 "detail": f"{len(keep)} total"})
    return pd.DataFrame(rows)


# %%
# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------
def zscore_units(X):
    """sqrt-stabilise then standardise per unit across trials (for LDA only)."""
    X = np.sqrt(np.clip(X, 0, None))
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    return np.nan_to_num((X - mu) / sd)


def residualize_duration(X, dur):
    """Remove a linear decision-time component from every unit's rates."""
    dur = np.asarray(dur, float)
    A = np.c_[np.ones(len(dur)), dur]
    beta = np.linalg.lstsq(A, X, rcond=None)[0]
    return X - A @ beta


def feature_matrix(F, sel, rep):
    """Trial x unit matrix for one representation (one feature per unit)."""
    if rep == "fixed300":
        return F["rate_prechoice"][:, sel].T
    if rep == "epoch":
        return F["rate_decision"][:, sel].T
    if rep == "epoch_resid":
        X = F["rate_decision"][:, sel].T
        dur = F["cond"].loc[sel, "decision_s"].to_numpy()
        return residualize_duration(X, dur)
    if rep == "exec":
        return F["rate_exec"][:, sel].T
    raise ValueError(f"unknown representation: {rep}")


def centroid(X):
    return np.nanmean(X, axis=0)


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return np.nan
    return float(np.dot(a, b) / (na * nb))


def dichotomy_distance(X, y):
    return float(np.linalg.norm(centroid(X[y == 1]) - centroid(X[y == 0])))


def dichotomy_distance_cv(X, y, rng, n_splits=20):
    """Cross-validated (crossnobis-style) centroid distance, in Hz^2.

    Split each class in half; the dot product between the two independent
    difference vectors is unbiased under the null (E = 0 when the classes do not
    differ). This removes the shared rate-offset bias that makes a raw
    label-shuffle distance null larger than the observed distance.
    """
    idx1, idx0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if len(idx1) < 6 or len(idx0) < 6:
        return np.nan
    vals = []
    for _ in range(n_splits):
        a = rng.permutation(idx1)
        b = rng.permutation(idx0)
        n1, n0 = len(a) // 2, len(b) // 2
        da = centroid(X[a[:n1]]) - centroid(X[b[:n0]])
        db = centroid(X[a[n1:]]) - centroid(X[b[n0:]])
        vals.append(float(np.dot(da, db)))
    return float(np.mean(vals))


def label_shuffle_null(X, y, rng, n_perm=N_PERM, fn=dichotomy_distance_cv):
    """Null that destroys class structure: shuffle the condition labels."""
    out = []
    for _ in range(n_perm):
        out.append(fn(X, rng.permutation(y), rng))
    return np.asarray(out, float)


def _context_cells(y, cvals, rng, n_max=200):
    """Balanced (class1, class0) trial indices per context cell."""
    cells = []
    for ctx in np.unique(cvals, axis=0):
        m = np.all(cvals == ctx, axis=1)
        if m.sum() < 10 or len(np.unique(y[m])) < 2:
            continue
        i1, i0 = np.flatnonzero(m & (y == 1)), np.flatnonzero(m & (y == 0))
        n = min(len(i1), len(i0), n_max)
        if n < 5:
            continue
        cells.append((rng.choice(i1, n, replace=False), rng.choice(i0, n, replace=False)))
    return cells


def ps_from_cells(X, cells):
    if len(cells) < 2:
        return np.nan
    vecs = [centroid(X[a]) - centroid(X[b]) for a, b in cells]
    return float(np.nanmean([cos(vecs[i], vecs[j])
                             for i, j in combinations(range(len(vecs)), 2)]))


def ps_cv(X, cells, rng, n_draw=20):
    """Cross-validated parallelism score.

    Each context vector is estimated twice from disjoint trial halves; the PS is
    the cosine between half-A of one context and half-B of another (both
    directions). Noise that is independent across halves averages out, so the
    estimator is unbiased when there is no shared axis.
    """
    if len(cells) < 2:
        return np.nan
    vals = []
    for _ in range(n_draw):
        halves = []
        for a, b in cells:
            aa, bb = rng.permutation(a), rng.permutation(b)
            n1, n0 = len(aa) // 2, len(bb) // 2
            va = centroid(X[aa[:n1]]) - centroid(X[bb[:n0]])
            vb = centroid(X[aa[n1:]]) - centroid(X[bb[n0:]])
            halves.append((va, vb))
        cs = []
        for i, j in combinations(range(len(cells)), 2):
            cs.append(cos(halves[i][0], halves[j][1]))
            cs.append(cos(halves[i][1], halves[j][0]))
        vals.append(float(np.nanmean(cs)))
    return float(np.nanmean(vals))


def ps_geometric_null(X, cells, rng, n_perm=N_PERM, n_draw=5):
    """Paper-style geometric null: permute units independently per cell class.

    This preserves each cell's class separation but destroys the alignment of
    units across contexts, so a truly parallel code stays above this null.
    """
    U = X.shape[1]
    out = []
    for _ in range(n_perm):
        Xp = X.copy()
        for a, b in cells:
            Xp[a] = Xp[a][:, rng.permutation(U)]
            Xp[b] = Xp[b][:, rng.permutation(U)]
        out.append(ps_cv(Xp, cells, rng, n_draw=n_draw))
    return np.asarray(out, float)


def projected_variance(X, y, rng, n_splits=20):
    """Decoder-free coding-direction variance.

    Direction = centroid difference estimated on half the trials; variance is
    measured on the held-out half, separately per class. Averaged over random
    splits, because a single split is too noisy at these trial counts.
    """
    idx1, idx0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if len(idx1) < 6 or len(idx0) < 6:
        return np.nan, np.nan
    v1s, v0s = [], []
    for _ in range(n_splits):
        a, b = rng.permutation(idx1), rng.permutation(idx0)
        n1, n0 = len(a) // 2, len(b) // 2
        d = centroid(X[a[:n1]]) - centroid(X[b[:n0]])
        nd = np.linalg.norm(d)
        if not np.isfinite(nd) or nd == 0:
            continue
        d = d / nd
        v1s.append(float(np.var(X[a[n1:]] @ d)))
        v0s.append(float(np.var(X[b[n0:]] @ d)))
    if not v1s:
        return np.nan, np.nan
    return float(np.mean(v1s)), float(np.mean(v0s))


# %%
# --------------------------------------------------------------------------
# M1 - mean rate
# --------------------------------------------------------------------------
def rate_metrics(X, y, dur, rng):
    pop = np.nanmean(X, axis=1)              # one number per trial
    d_obs = float(np.nanmean(pop[y == 1]) - np.nanmean(pop[y == 0]))
    null = np.empty(500)
    for i in range(500):
        yp = rng.permutation(y)
        null[i] = np.nanmean(pop[yp == 1]) - np.nanmean(pop[yp == 0])
    p = float((np.abs(null) >= abs(d_obs)).mean())

    # duration-matched delta: equal n per class within decision-time terciles
    terr = pd.qcut(dur, 3, labels=False, duplicates="drop")
    diffs = []
    for t in np.unique(terr):
        m = terr == t
        i1, i0 = np.flatnonzero(m & (y == 1)), np.flatnonzero(m & (y == 0))
        n = min(len(i1), len(i0), 40)
        if n < 5:
            continue
        a = rng.choice(i1, n, replace=False)
        b = rng.choice(i0, n, replace=False)
        diffs.append(np.nanmean(pop[a]) - np.nanmean(pop[b]))
    d_matched = float(np.nanmean(diffs)) if diffs else np.nan

    pvals = []
    for u in range(X.shape[1]):
        x1, x0 = X[y == 1, u], X[y == 0, u]
        x1, x0 = x1[np.isfinite(x1)], x0[np.isfinite(x0)]
        pvals.append(mannwhitneyu(x1, x0, alternative="two-sided").pvalue
                     if len(x1) >= 5 and len(x0) >= 5 else np.nan)
    pvals = np.asarray(pvals, float)
    ok = np.isfinite(pvals)
    q = np.full_like(pvals, np.nan)
    if ok.sum():
        q[ok] = multipletests(pvals[ok], method="fdr_bh")[1]

    return {
        "delta_hz": d_obs,
        "p_perm": p,
        "delta_hz_duration_matched": d_matched,
        "mean_hz_level1": float(np.nanmean(pop[y == 1])),
        "mean_hz_level0": float(np.nanmean(pop[y == 0])),
        "n_units_fdr": int(np.sum(q < 0.05)),
        "n_units": int(X.shape[1]),
        "n_trials": int(len(y)),
    }


# %%
# --------------------------------------------------------------------------
# M2/M3/M5/M6 - distance, variance, parallelism, consistency
# --------------------------------------------------------------------------
def split_half_reliability(X, cells, rng, n_draw=10):
    """Reliability ceiling for the per-context coding vectors (cosine of halves)."""
    vals = []
    for _ in range(n_draw):
        cs = []
        for a, b in cells:
            n = len(a) // 2
            va = centroid(X[a[:n]]) - centroid(X[b[:n]])
            vb = centroid(X[a[n:]]) - centroid(X[b[n:]])
            cs.append(cos(va, vb))
        if cs:
            vals.append(np.nanmean(cs))
    return float(np.nanmean(vals)) if vals else np.nan


def geometry_metrics(X, y, cvals, rng, do_ps_null=True):
    good = np.isfinite(X).all(axis=0) & (np.nanstd(X, axis=0) > 0)
    X = X[:, good]
    cvals = np.asarray(cvals)

    out = {}
    # ---- M2 distance: descriptive + cross-validated unbiased estimate ----
    out["distance_hz"] = dichotomy_distance(X, y)
    d_cv = dichotomy_distance_cv(X, y, rng)
    null = label_shuffle_null(X, y, rng)
    out["distance_cv_hz2"] = d_cv
    out["distance_cv_null_mean"] = float(np.nanmean(null))
    out["distance_cv_p"] = float((null >= d_cv).mean()) if np.isfinite(d_cv) else np.nan

    # ---- M3 coding-direction variance vs label-shuffle null --------------
    v1, v0 = projected_variance(X, y, rng)
    out["variance_level1"] = v1
    out["variance_level0"] = v0
    out["variance_ratio"] = float(v1 / v0) if np.isfinite(v0) and v0 > 0 else np.nan
    null_ratio = []
    for _ in range(N_PERM):
        a, b = projected_variance(X, rng.permutation(y), rng)
        if np.isfinite(a) and np.isfinite(b) and b > 0:
            null_ratio.append(a / b)
    null_ratio = np.asarray(null_ratio, float)
    out["variance_null_median"] = float(np.nanmedian(null_ratio)) if len(null_ratio) else np.nan
    out["variance_p"] = (float((null_ratio <= out["variance_ratio"]).mean())
                         if len(null_ratio) and np.isfinite(out["variance_ratio"]) else np.nan)

    # ---- M5 parallelism score (cross-validated) --------------------------
    cells = _context_cells(y, cvals, rng)
    ps = ps_cv(X, cells, rng) if len(cells) >= 2 else np.nan
    out["ps"] = ps
    out["ps_n_contexts"] = len(cells)
    if np.isfinite(ps) and do_ps_null:
        null_ps = ps_geometric_null(X, cells, rng, n_perm=min(N_PERM, 50), n_draw=2)
        out["ps_null_mean"] = float(np.nanmean(null_ps))
        out["ps_p"] = float((null_ps >= ps).mean())
        out["ps_reliability"] = split_half_reliability(X, cells, rng)
    else:
        out["ps_null_mean"] = np.nan
        out["ps_p"] = np.nan
        out["ps_reliability"] = (split_half_reliability(X, cells, rng)
                                 if np.isfinite(ps) else np.nan)

    # ---- M6 modulation consistency (+ label-shuffle null) ----------------
    def consistency_scores(yv):
        scores = []
        for u in range(X.shape[1]):
            signs = []
            for ctx in np.unique(cvals, axis=0):
                m = np.all(cvals == ctx, axis=1)
                if m.sum() < 10 or len(np.unique(yv[m])) < 2:
                    continue
                d = np.nanmean(X[m & (yv == 1), u]) - np.nanmean(X[m & (yv == 0), u])
                if np.isfinite(d):
                    signs.append(np.sign(d))
            if len(signs) >= 2:
                s = np.asarray(signs)
                scores.append(float(max((s > 0).sum(), (s < 0).sum())))
        return np.asarray(scores, float)

    sc = consistency_scores(y)
    out["consistency_mean"] = float(np.mean(sc)) if len(sc) else np.nan
    out["consistency_n_units"] = len(sc)
    null_sc = []
    for _ in range(N_PERM):
        yp = y.copy()
        for ctx in np.unique(cvals, axis=0):
            m = np.all(cvals == ctx, axis=1)
            yp[m] = rng.permutation(yp[m])
        s = consistency_scores(yp)
        if len(s):
            null_sc.append(float(np.mean(s)))
    out["consistency_null_mean"] = float(np.nanmean(null_sc)) if null_sc else np.nan
    out["consistency_p"] = (float((np.asarray(null_sc) >= out["consistency_mean"]).mean())
                            if null_sc and np.isfinite(out["consistency_mean"]) else np.nan)

    out["n_trials"] = int(len(y))
    out["n_units_used"] = int(X.shape[1])
    return out


# %%
# --------------------------------------------------------------------------
# M4 - Fano factor
# --------------------------------------------------------------------------
def fano_by_class(C, y, level):
    vals = []
    for u in range(C.shape[1]):
        x = C[y == level, u]
        x = x[np.isfinite(x)]
        if len(x) >= 5 and x.mean() > 0:
            vals.append(x.var() / x.mean())
    return float(np.mean(vals)) if vals else np.nan


def fano_metrics(F, factor):
    cond, keep = F["cond"], F["keep"]
    counts = F["fano_counts"]
    idx = np.flatnonzero(keep)
    sub = cond.loc[idx].dropna(subset=[factor])
    sel = sub.index.to_numpy()
    y = sub[factor].to_numpy().astype(int)
    C = counts[:, sel].T
    (f1, f0) = (fano_by_class(C, y, 1), fano_by_class(C, y, 0))
    return {"fano_level1": f1, "fano_level0": f0,
            "fano_ratio": (f1 / f0) if np.isfinite(f0) and f0 > 0 else np.nan,
            "fano": float(np.nanmean([f1, f0]))}


# %%
# --------------------------------------------------------------------------
# M7 - CCGP on per-unit mean rates
# --------------------------------------------------------------------------
def ccgp_metrics(X, y, cvals, rng, n_perm=N_PERM_CCGP):
    good = np.isfinite(X).all(axis=0) & (np.nanstd(X, axis=0) > 0)
    X = zscore_units(X[:, good])
    ctx = np.asarray(cvals)
    ctx_keys = np.unique(ctx, axis=0)

    def score(Xa, ya, ca):
        accs = []
        for c in ctx_keys:
            te = np.all(ca == c, axis=1)
            if te.sum() < 6 or len(np.unique(ya[te])) < 2:
                continue
            tr = ~te
            if len(np.unique(ya[tr])) < 2:
                continue
            clf = LDA(solver="lsqr", shrinkage="auto")
            clf.fit(Xa[tr], ya[tr])
            accs.append(balanced_accuracy_score(ya[te], clf.predict(Xa[te])))
        return float(np.mean(accs)) if accs else np.nan

    obs = score(X, y, ctx)
    null = []
    for _ in range(n_perm):
        yp = y.copy()
        for c in ctx_keys:
            m = np.all(ctx == c, axis=1)
            yp[m] = rng.permutation(yp[m])
        null.append(score(X, yp, ctx))
    null = np.asarray(null, float)
    return {"ccgp": obs, "ccgp_null_mean": float(np.nanmean(null)),
            "ccgp_p": float((null >= obs).mean()) if len(null) else np.nan}


# %%
# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
DESIGNS = [
    # (experiment, label, base factor, contexts)
    ("exp1", "conflict", "conflict", ["height", "side"]),
    ("exp1", "height", "height", ["conflict", "side"]),
    ("exp1", "side", "side", ["conflict", "height"]),
    ("exp2", "strategy_side", "strategy", ["side"]),
    ("exp2", "strategy_height", "strategy", ["height"]),
    ("exp2", "strategy_conflict", "strategy", ["conflict"]),
    ("exp2", "strategy_entryq", "strategy", ["entry_q"]),
]


REPRESENTATIONS = ["fixed300", "epoch", "epoch_resid"]


def analyse_run(run_id):
    rng = np.random.default_rng(0)
    F = build_features(run_id)
    audit = audit_design(run_id, F)
    rows = []

    for exp, label, base, contexts in DESIGNS:
        idx = np.flatnonzero(F["keep"])
        sub = F["cond"].loc[idx].dropna(subset=[base])
        sel = sub.index.to_numpy()
        y = sub[base].to_numpy().astype(int)
        dur = F["cond"].loc[sel, "decision_s"].to_numpy()
        cvals = F["cond"].loc[sel, contexts].to_numpy()
        y_dur = (dur > np.median(dur)).astype(int)

        for rep in REPRESENTATIONS:
            X = feature_matrix(F, sel, rep)
            metrics = {}
            if rep != "epoch_resid":          # residualised rates are not rates
                metrics.update(rate_metrics(X, y, dur, rng))
            metrics.update(geometry_metrics(X, y, cvals, rng,
                                            do_ps_null=(rep != "epoch_resid")))
            metrics.update(ccgp_metrics(X, y, cvals, rng, n_perm=N_PERM_CCGP))
            # duration control: can the same features read decision time?
            if len(np.unique(y_dur)) == 2:
                dctl = ccgp_metrics(X, y_dur, cvals, rng, n_perm=0)
                metrics["ccgp_duration"] = dctl.get("ccgp", np.nan)
            for k, v in metrics.items():
                rows.append({"run_id": run_id, "experiment": exp, "factor": label,
                             "representation": rep, "context": "+".join(contexts),
                             "metric": k, "value": v})

        for k, v in fano_metrics(F, base).items():
            rows.append({"run_id": run_id, "experiment": exp, "factor": label,
                         "representation": "fano500", "context": "+".join(contexts),
                         "metric": k, "value": v})

    # side is an execution variable: repeat geometry on the execution epoch
    idx = np.flatnonzero(F["keep"])
    sub = F["cond"].loc[idx].dropna(subset=["side"])
    sel = sub.index.to_numpy()
    gm_exec = geometry_metrics(feature_matrix(F, sel, "exec"),
                               sub["side"].to_numpy().astype(int),
                               F["cond"].loc[sel, ["conflict", "height"]].to_numpy(),
                               rng, do_ps_null=True)
    for k, v in gm_exec.items():
        rows.append({"run_id": run_id, "experiment": "exec_control", "factor": "side_exec",
                     "representation": "exec", "context": "conflict+height",
                     "metric": k, "value": v})

    geom = pd.DataFrame(rows)
    geom["q_fdr"] = np.nan
    # BH-FDR across factors within each (representation, metric) family
    pm = geom[geom["metric"].str.endswith("_p")]
    for (rep, metric), g in pm.groupby(["representation", "metric"]):
        p = g["value"].to_numpy(float)
        ok = np.isfinite(p)
        if ok.sum():
            geom.loc[g.index[ok], "q_fdr"] = multipletests(p[ok], method="fdr_bh")[1]

    d = out_dir(run_id)
    audit.to_csv(d / "condition_design_audit.csv", index=False)
    geom.to_csv(d / "condition_geometry.csv", index=False)

    # trial-level table for debugging / follow-up analyses
    trial = F["cond"].copy()
    trial["included"] = F["keep"]
    trial["pop_rate_decision"] = np.nanmean(F["rate_decision"], axis=0)
    trial["pop_rate_prechoice"] = np.nanmean(F["rate_prechoice"], axis=0)
    trial["pop_rate_exec"] = np.nanmean(F["rate_exec"], axis=0)
    trial.to_csv(d / "condition_trials.csv", index=False)
    return audit, geom


def plot_run(run_id, geom):
    d = out_dir(run_id) / "figures"
    d.mkdir(exist_ok=True)
    g = geom[geom["representation"] == "fixed300"]
    wide = g.pivot_table(index="factor", columns="metric", values="value")
    factors = ["conflict", "height", "side", "strategy_side"]
    panels = [("delta_hz", "delta rate (Hz)", 0.0),
              ("distance_cv_hz2", "distance CV (Hz^2)", 0.0),
              ("variance_ratio", "variance ratio", 1.0),
              ("ps", "parallelism score", 0.0)]
    fig, axes = plt.subplots(len(factors), len(panels),
                             figsize=(3.2 * len(panels), 2.3 * len(factors)))
    for i, f in enumerate(factors):
        for j, (m, label, ref) in enumerate(panels):
            ax = axes[i, j]
            if f not in wide.index or m not in wide.columns:
                ax.set_axis_off()
                continue
            v = float(wide.loc[f, m])
            ax.bar([0], [v], color="#4C72B0")
            if ref is not None:
                ax.axhline(ref, color="k", lw=0.8, ls="--")
            ax.set_xticks([])
            ax.set_title(f"{f}: {label}", fontsize=8)
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(d / "fig_condition_geometry.png", dpi=150)
    plt.close(fig)


def plot_duration_control(run_id, geom):
    """Condition CCGP vs duration-label CCGP, per representation."""
    d = out_dir(run_id) / "figures"
    d.mkdir(exist_ok=True)
    factors = ["conflict", "height", "side", "strategy_side"]
    reps = REPRESENTATIONS
    fig, axes = plt.subplots(1, len(factors), figsize=(3.2 * len(factors), 3.0), sharey=True)
    for j, f in enumerate(factors):
        ax = axes[j]
        xs = np.arange(len(reps))
        cond_v = [geom[(geom.factor == f) & (geom.representation == r) & (geom.metric == "ccgp")]["value"].mean()
                  for r in reps]
        dur_v = [geom[(geom.factor == f) & (geom.representation == r) & (geom.metric == "ccgp_duration")]["value"].mean()
                 for r in reps]
        ax.bar(xs - 0.2, cond_v, 0.4, label="condition", color="#4C72B0")
        ax.bar(xs + 0.2, dur_v, 0.4, label="duration", color="#C44E52")
        ax.axhline(0.5, color="k", lw=0.8, ls="--")
        ax.set_xticks(xs)
        ax.set_xticklabels(reps, fontsize=7, rotation=20)
        ax.set_title(f, fontsize=9)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("CCGP (balanced accuracy)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(d / "fig_condition_duration_control.png", dpi=150)
    plt.close(fig)


def aggregate(geom):
    key = ["representation", "experiment", "factor", "metric"]
    rows = []
    for k, g in geom.groupby(key):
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
        rows.append({"representation": k[0], "experiment": k[1], "factor": k[2],
                     "metric": k[3], "n_sessions": len(v), "mean": mean,
                     "sem": sem, "p_signflip": p_sign})
    return pd.DataFrame(rows)


def plot_aggregate(agg):
    d = Path("analysis") / "neural_outputs" / "figures"
    d.mkdir(parents=True, exist_ok=True)
    a = agg[agg["representation"] == "fixed300"]
    wide = a.pivot_table(index="factor", columns="metric", values="mean")
    err = a.pivot_table(index="factor", columns="metric", values="sem")
    factors = ["conflict", "height", "side", "strategy_side"]
    panels = [("delta_hz", "delta rate (Hz)"), ("distance_cv_hz2", "distance CV (Hz^2)"),
              ("variance_ratio", "variance ratio"), ("ps", "parallelism score")]
    refs = {"delta_hz": 0.0, "distance_cv_hz2": 0.0, "variance_ratio": 1.0, "ps": 0.0}
    fig, axes = plt.subplots(len(factors), len(panels),
                             figsize=(3.4 * len(panels), 2.3 * len(factors)))
    for i, f in enumerate(factors):
        for j, (m, label) in enumerate(panels):
            ax = axes[i, j]
            if f not in wide.index or m not in wide.columns:
                ax.set_axis_off()
                continue
            v = float(wide.loc[f, m])
            e = float(err.loc[f, m]) if (f in err.index and m in err.columns
                                         and np.isfinite(err.loc[f, m])) else 0.0
            ax.bar([0], [v], yerr=[e], color="#55A868", capsize=3)
            ax.axhline(refs[m], color="k", lw=0.8, ls="--")
            ax.set_xticks([])
            ax.set_title(f"{f}: {label}", fontsize=8)
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(d / "fig_condition_geometry_aggregate.png", dpi=150)
    plt.close(fig)

    # duration control figure
    fig, axes = plt.subplots(1, len(factors), figsize=(3.2 * len(factors), 3.0), sharey=True)
    for j, f in enumerate(factors):
        ax = axes[j]
        xs = np.arange(len(REPRESENTATIONS))
        cond_v = [agg[(agg.factor == f) & (agg.representation == r) & (agg.metric == "ccgp")]["mean"].mean()
                  for r in REPRESENTATIONS]
        dur_v = [agg[(agg.factor == f) & (agg.representation == r) & (agg.metric == "ccgp_duration")]["mean"].mean()
                 for r in REPRESENTATIONS]
        ax.bar(xs - 0.2, cond_v, 0.4, label="condition", color="#4C72B0")
        ax.bar(xs + 0.2, dur_v, 0.4, label="duration", color="#C44E52")
        ax.axhline(0.5, color="k", lw=0.8, ls="--")
        ax.set_xticks(xs)
        ax.set_xticklabels(REPRESENTATIONS, fontsize=7, rotation=20)
        ax.set_title(f, fontsize=9)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("CCGP (balanced accuracy)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(d / "fig_condition_duration_control_aggregate.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="all")
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    globals()["N_PERM"] = int(args.iters)
    globals()["N_PERM_CCGP"] = int(min(args.iters, 100))
    runs = list(RUNS) if args.run == "all" else [args.run]

    agg_dir = Path("analysis") / "neural_outputs" / "aggregate"
    if args.plot_only:
        geom = pd.read_csv(agg_dir / "condition_geometry.csv")
        for r, g in geom.groupby("run_id"):
            plot_run(r, g)
            plot_duration_control(r, g)
        plot_aggregate(pd.read_csv(agg_dir / "condition_geometry_aggregate.csv"))
        print("figures redrawn")
        return

    audits, geoms = [], []
    for r in runs:
        print(f"[condition-geometry] {r}", flush=True)
        a, g = analyse_run(r)
        audits.append(a)
        geoms.append(g)
        plot_run(r, g)
        plot_duration_control(r, g)
        print(f"  audit rows {len(a)}, metric rows {len(g)}", flush=True)

    agg_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(audits, ignore_index=True).to_csv(agg_dir / "condition_design_audit.csv", index=False)
    geom = pd.concat(geoms, ignore_index=True)
    geom.to_csv(agg_dir / "condition_geometry.csv", index=False)
    agg = aggregate(geom)
    agg.to_csv(agg_dir / "condition_geometry_aggregate.csv", index=False)
    plot_aggregate(agg)
    print("done")


if __name__ == "__main__":
    main()
