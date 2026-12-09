# %% [markdown]
# # Are single units tuned to switching movement direction?
#
# Event-anchored ANOVA around **direction reversals**: the ball moves at a
# constant +-15.36 a.u. while a button is held and 0 otherwise, so a reversal is
# a discrete motor event (release -> stop -> opposite press). For every reversal
# we compare the population rate 500 ms before with 500 ms after.
#
# The confound is that a reversal is a stop, a direction flip and a re-onset at
# once. The model therefore includes **continuation onsets** (a re-onset in the
# *same* direction) as a control, plus the pre-event direction, so the
# switch-specific term is a difference-in-differences:
#
#     rate ~ phase * pre_sign * type
#
#   phase            pre vs post (symmetric transient)
#   pre_sign         direction tuning
#   phase:pre_sign   direction inversion
#   phase:type       reversal-specific transient   <- the switch term
#   phase:pre_sign:type  reversal-specific inversion
#
# Per unit, per session; sqrt-transformed rates, z-scored per unit across the
# stacked pre/post observations; OLS with **cluster-robust SE by trial** because
# ~73% of trials contain more than one event. BH-FDR across units within each
# (session, term). Effect sizes are reported as the symmetric component
# S = (pre+post)/2 - baseline and the antisymmetric component
# A = post_sign * (post - pre).
#
# Events excluded by design: stop events (offsets) and direct flips (sign change
# with no intervening stop). Runs whose own sign is mixed are dropped.
#
# Headline: **null.** No unit passes FDR on the switch term in any session, the
# population paired difference is |d| <= 0.05, and the 100 ms time course is
# flat. See `docs/neural_switch_tuning.md`.
#
# Outputs (analysis/neural_outputs/<run>/ and aggregate/):
#   switch_events.csv, switch_units.csv, switch_bins.csv,
#   aggregate/switch_summary.csv, aggregate/switch_effects.csv
#
# Run with:
#   .venv-analysis/bin/python analysis/neural_switch_tuning.py --run all

# %%
import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from neural_common import RUNS, get_run, out_dir
from neural_kinematic_tuning import load_frames

WIN = 500.0          # half-window, ms
BIN_MS = 25.0        # spike bin width
HALF = int(WIN / BIN_MS)   # 20 bins per side
BIN_EDGES = np.arange(-WIN, WIN + 100.0, 100.0)   # 100 ms bins for the time course
TERMS = ["phase", "pret", "type", "phase:pret", "phase:type",
         "pret:type", "phase:pret:type"]


# %% ------------------------------------------------------------ events
def moving_runs(vx):
    """Maximal runs of |vx|>1 with their sign.

    Returns (onset_idx, offset_idx, sign, mixed). ``mixed`` marks runs that
    contain both signs, which are dropped because they have no single direction.
    """
    mv = (np.abs(vx) > 1).astype(int)
    d = np.diff(mv)
    on = np.flatnonzero(d == 1) + 1
    off = np.flatnonzero(d == -1) + 1
    if len(off) and (len(on) == 0 or off[0] < on[0]):
        off = off[1:]
    n = min(len(on), len(off))
    on, off = on[:n], off[:n]
    sign, mixed = [], []
    for a, b in zip(on, off):
        seg = vx[a:b]
        pos, neg = (seg > 1).any(), (seg < -1).any()
        mixed.append(bool(pos and neg))
        sign.append(int(np.sign(np.median(seg))) if not mixed[-1] else 0)
    return on, off, np.array(sign), np.array(mixed)


def build_events(run_id):
    """Table of reversal and continuation events with +/-500 ms coverage."""
    binned, bc, tt = load_arrays(run_id)
    frames = load_frames(get_run(run_id).behavior_path)
    wx = frames["ball_vx"]
    t = frames["time"]

    st = tt.trial_start_ms.to_numpy()
    en = tt.entry_time_ms.to_numpy()
    ch = tt.choice_time_ms.to_numpy()
    ex = tt.exit_time_ms.to_numpy()

    on, off, sign, mixed = moving_runs(wx)
    on_t, off_t = t[on], t[off]

    rows = []
    for k in range(1, len(on)):
        if mixed[k] or mixed[k - 1]:
            continue
        stop = on_t[k] - off_t[k - 1]
        if stop <= 0:                      # direct flip: no stop at all
            continue
        tr = int(np.searchsorted(st, on_t[k], "right") - 1)
        if tr < 0 or tr >= len(tt):
            continue
        if not (st[tr] - 1e-6 <= on_t[k] < ex[tr]):
            continue
        rel = on_t[k] - ch[tr]
        pi = np.flatnonzero((bc >= rel - WIN) & (bc < rel))
        qi = np.flatnonzero((bc >= rel) & (bc < rel + WIN))
        if len(pi) != HALF or len(qi) != HALF:
            continue
        if not (np.isfinite(binned[0, tr, pi]).all()
                and np.isfinite(binned[0, tr, qi]).all()):
            continue
        epoch = ("decision" if en[tr] <= on_t[k] < ch[tr]
                 else "execution" if ch[tr] <= on_t[k] < ex[tr]
                 else "pre_entry")
        rows.append(dict(
            run_id=run_id, trial=tr, time=on_t[k],
            type="reversal" if sign[k] != sign[k - 1] else "continuation",
            pre_sign=int(sign[k - 1]), post_sign=int(sign[k]),
            stop_ms=float(stop), epoch=epoch,
            near_task=float(min(abs(on_t[k] - x) for x in
                                (st[tr], en[tr], ch[tr], ex[tr])))))
    ev = pd.DataFrame(rows)
    print(f"{run_id}: {len(ev)} events "
          f"({(ev.type == 'reversal').sum()} reversal, "
          f"{(ev.type == 'continuation').sum()} continuation)")
    return ev


def load_arrays(run_id):
    d = out_dir(run_id)
    z = np.load(d / "segmented_spikes_binned.npz", allow_pickle=True)
    tt = pd.read_csv(d / "trial_table.csv")
    return z["binned"], z["bin_centers"], tt


# %% ------------------------------------------------------------ rates
def event_windows(run_id, ev):
    """Pre/post mean rates (Hz) for every event: (n_events, n_units) x 2."""
    binned, bc, tt = load_arrays(run_id)
    ch = tt.choice_time_ms.to_numpy()
    dur = BIN_MS / 1000.0
    pre, post = [], []
    for _, r in ev.iterrows():
        rel = r.time - ch[int(r.trial)]
        pi = np.flatnonzero((bc >= rel - WIN) & (bc < rel))
        qi = np.flatnonzero((bc >= rel) & (bc < rel + WIN))
        pre.append(binned[:, int(r.trial), pi].sum(1) / (dur * len(pi)))
        post.append(binned[:, int(r.trial), qi].sum(1) / (dur * len(qi)))
    return np.array(pre), np.array(post)


def standardise(pre, post):
    """sqrt -> z per unit across the stacked pre/post observations."""
    R = np.vstack([np.sqrt(np.clip(pre, 0, None)),
                   np.sqrt(np.clip(post, 0, None))])
    return (R - R.mean(0)) / (R.std(0) + 1e-9)


def design(ph, pre_sign, is_rev):
    return np.column_stack([
        np.ones(len(ph)), ph, pre_sign, is_rev,
        ph * pre_sign, ph * is_rev, pre_sign * is_rev,
        ph * pre_sign * is_rev])


# %% ------------------------------------------------------------ anova
def fit_units(run_id, ev, pre, post):
    """Per-unit cluster-robust ANOVA. Returns long per-unit table."""
    n = len(ev)
    Z = standardise(pre, post)
    ph = np.r_[np.zeros(n), np.ones(n)]
    sign = np.r_[ev.pre_sign.to_numpy(), ev.pre_sign.to_numpy()].astype(float)
    is_rev = (ev.type == "reversal").to_numpy().astype(float)
    rev = np.r_[is_rev, is_rev]
    tid = np.r_[ev.trial.to_numpy(), ev.trial.to_numpy()]
    X = design(ph, sign, rev)
    g = len(np.unique(tid))
    rows = []
    for u in range(Z.shape[1]):
        m = sm.OLS(Z[:, u], X).fit(cov_type="cluster",
                                   cov_kwds={"groups": tid})
        for j, term in enumerate(TERMS, start=1):
            tval = float(m.tvalues[j])
            p = 2 * stats.t.sf(abs(tval), g - 1)
            F = tval ** 2
            rows.append(dict(run_id=run_id, unit=u, term=term, F=F,
                             eta2=F / (F + m.df_resid), p=p))
    out = pd.DataFrame(rows)
    out["p_fdr"] = np.nan
    for term, idx in out.groupby("term").groups.items():
        out.loc[idx, "p_fdr"] = multipletests(out.loc[idx, "p"], method="fdr_bh")[1]
    return out


# %% ------------------------------------------------------------ effects
def effect_sizes(run_id, ev, pre, post):
    """Symmetric / antisymmetric components and the population paired test."""
    Z = standardise(pre, post)
    n = len(ev)
    pre_z, post_z = Z[:n], Z[n:]
    is_rev = (ev.type == "reversal").to_numpy()
    S = (pre_z + post_z) / 2
    A = -ev.pre_sign.to_numpy()[:, None] * (post_z - pre_z)

    g_pre = Z[:n].mean(1)
    g_post = Z[n:].mean(1)
    dlt = g_post - g_pre
    rev_mask = is_rev
    t, p = stats.ttest_rel(g_post[rev_mask], g_pre[rev_mask])
    d = dlt[rev_mask].mean() / (dlt[rev_mask].std() + 1e-12)
    return dict(
        run_id=run_id, n_events=n, n_reversal=int(is_rev.sum()),
        n_continuation=int((~is_rev).sum()),
        S_reversal=float(np.median(S[is_rev].mean(0))),
        S_continuation=float(np.median(S[~is_rev].mean(0))) if (~is_rev).any() else np.nan,
        S_diff=float(np.median(S[is_rev].mean(0) - S[~is_rev].mean(0))) if (~is_rev).any() else np.nan,
        A_reversal=float(np.median(A[is_rev].mean(0))),
        pop_diff=float(dlt[rev_mask].mean()),
        pop_d=float(d), pop_p=float(p))


# %% ------------------------------------------------------------ time course
def time_course(run_id, ev):
    """100 ms population gain around the event, split by event type."""
    binned, bc, tt = load_arrays(run_id)
    ch = tt.choice_time_ms.to_numpy()
    n, U = len(ev), binned.shape[0]
    nb = len(BIN_EDGES) - 1
    X = np.empty((n, nb, U))
    for i, (_, r) in enumerate(ev.iterrows()):
        rel = r.time - ch[int(r.trial)]
        for j, (lo, hi) in enumerate(zip(BIN_EDGES[:-1], BIN_EDGES[1:])):
            idx = np.flatnonzero((bc >= rel + lo) & (bc < rel + hi))
            X[i, j, :] = binned[:, int(r.trial), idx].sum() / (BIN_MS / 1000.0 * len(idx))
    R = np.sqrt(np.clip(X, 0, None))
    R = (R - R.reshape(-1, U).mean(0)) / (R.reshape(-1, U).std(0) + 1e-9)
    g = R.mean(2)
    rows = []
    for j, c in enumerate((BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2):
        for typ in ["reversal", "continuation"]:
            m = (ev.type == typ).to_numpy()
            if not m.any():
                continue
            t, p = stats.ttest_1samp(g[m, j], 0.0)
            rows.append(dict(run_id=run_id, center_ms=float(c), type=typ,
                             n=int(m.sum()), gain=float(g[m, j].mean()),
                             t=float(t), p=float(p)))
    return pd.DataFrame(rows)


# %% ------------------------------------------------------------ driver
def analyse_run(run_id):
    ev = build_events(run_id)
    if not len(ev):
        return None, None, None, None
    pre, post = event_windows(run_id, ev)
    units = fit_units(run_id, ev, pre, post)
    eff = effect_sizes(run_id, ev, pre, post)
    bins = time_course(run_id, ev)

    d = out_dir(run_id)
    d.mkdir(parents=True, exist_ok=True)
    ev.to_csv(d / "switch_events.csv", index=False)
    units.to_csv(d / "switch_units.csv", index=False)
    bins.to_csv(d / "switch_bins.csv", index=False)

    summ = (units.groupby("term")
            .agg(n_units=("p_fdr", "size"),
                 pct_sig_fdr=("p_fdr", lambda s: float((s < .05).mean() * 100)),
                 median_eta2=("eta2", "median"),
                 p95_eta2=("eta2", lambda s: float(s.quantile(.95))))
            .reset_index())
    summ.insert(0, "run_id", run_id)
    return summ, pd.DataFrame([eff]), bins, ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="all",
                    help="run id, or 'all' (default)")
    args = ap.parse_args()
    runs = list(RUNS) if args.run == "all" else [args.run]

    summ, effs = [], []
    for r in runs:
        s, e, _, _ = analyse_run(r)
        if s is None:
            continue
        summ.append(s)
        effs.append(e)
    if not summ:
        raise SystemExit("no events found")

    agg = Path("analysis/neural_outputs/aggregate")
    agg.mkdir(parents=True, exist_ok=True)
    summ = pd.concat(summ, ignore_index=True)
    effs = pd.concat(effs, ignore_index=True)
    summ.to_csv(agg / "switch_summary.csv", index=False)
    effs.to_csv(agg / "switch_effects.csv", index=False)

    print("\n% units FDR<.05 (median partial eta2)")
    print(summ.pivot(index="term", columns="run_id",
                     values="pct_sig_fdr").round(1).to_string())
    print("\neffect sizes and population test")
    print(effs.round(3).to_string(index=False))
    print(f"\nwrote {agg / 'switch_summary.csv'}")
    print(f"wrote {agg / 'switch_effects.csv'}")


if __name__ == "__main__":
    main()
