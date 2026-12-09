# %% [markdown]
# # Exploratory: firing rates around movement events
#
# Three event classes covering one movement cycle, all anchored the same way:
#
#   reversal      still -> movement, opposite to the previous direction
#   continuation  still -> movement, same direction as before
#   stop          movement -> still
#
# For every event we take the mean firing rate in 25 ms bins from -500 to
# +500 ms and ask, descriptively, whether the population or any unit changes
# rate across the event. This is **exploratory**: no hypothesis test is treated
# as confirmatory, FDR is reported as a description, and the doc says so.
#
# Outputs (analysis/neural_outputs/<run>/ and aggregate/):
#   switch_explore_events.csv, switch_explore_trace.csv,
#   switch_explore_units.csv, aggregate/switch_explore_windows.csv,
#   aggregate/switch_explore_summary.csv, figures/fig_switch_explore_*.png
#
# Run with:
#   .venv-analysis/bin/python analysis/neural_switch_explore.py --run all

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
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neural_common import RUNS, get_run, out_dir
from neural_kinematic_tuning import load_frames
from neural_switch_tuning import load_arrays, moving_runs

WIN = 500.0
BIN_MS = 25.0
EDGES = np.arange(-WIN, WIN + BIN_MS, BIN_MS)      # 41 edges -> 40 bins
NB = len(EDGES) - 1
HALF = NB // 2
TYPES = ["reversal", "continuation", "stop"]
COLORS = {"reversal": "#c0392b", "continuation": "#2471a3", "stop": "#7f8c8d"}

WINDOWS = {
    "pre": (0, 16),        # -500 .. -100
    "during": (16, 24),    # -100 .. +100
    "post": (24, NB),      # +100 .. +500
}


# %% ------------------------------------------------------------ events
def _covered(binned, tr, rel, bc):
    pi = np.flatnonzero((bc >= rel - WIN) & (bc < rel))
    qi = np.flatnonzero((bc >= rel) & (bc < rel + WIN))
    if len(pi) != HALF or len(qi) != HALF:
        return None
    if not (np.isfinite(binned[0, tr, pi]).all()
            and np.isfinite(binned[0, tr, qi]).all()):
        return None
    return pi, qi


def build_events(run_id):
    """Reversal, continuation and stop events with full +/-500 ms coverage."""
    binned, bc, tt = load_arrays(run_id)
    frames = load_frames(get_run(run_id).behavior_path)
    vx, t = frames["ball_vx"], frames["time"]

    st = tt.trial_start_ms.to_numpy()
    en = tt.entry_time_ms.to_numpy()
    ch = tt.choice_time_ms.to_numpy()
    ex = tt.exit_time_ms.to_numpy()

    on, off, sign, mixed = moving_runs(vx)
    on_t, off_t = t[on], t[off]

    def epoch_of(tr, when):
        return ("decision" if en[tr] <= when < ch[tr]
                else "execution" if ch[tr] <= when < ex[tr]
                else "pre_entry")

    def trial_of(when):
        tr = int(np.searchsorted(st, when, "right") - 1)
        if tr < 0 or tr >= len(tt) or not (st[tr] <= when < ex[tr]):
            return None
        return tr

    rows = []

    # onsets: reversal / continuation
    for k in range(1, len(on)):
        if mixed[k] or mixed[k - 1]:
            continue
        if on_t[k] - off_t[k - 1] <= 0:          # direct flip
            continue
        tr = trial_of(on_t[k])
        if tr is None:
            continue
        rel = on_t[k] - ch[tr]
        cov = _covered(binned, tr, rel, bc)
        if cov is None:
            continue
        rows.append(dict(
            run_id=run_id, trial=tr, time=on_t[k],
            type="reversal" if sign[k] != sign[k - 1] else "continuation",
            pre_sign=int(sign[k - 1]), post_sign=int(sign[k]),
            stop_ms=float(on_t[k] - off_t[k - 1]),
            next_kind="", epoch=epoch_of(tr, on_t[k]),
            near_task=float(min(abs(on_t[k] - x) for x in
                                (st[tr], en[tr], ch[tr], ex[tr])))))

    # stops: movement -> still, labelled by what happens next
    for k in range(len(off)):
        if mixed[k]:
            continue
        tr = trial_of(off_t[k])
        if tr is None:
            continue
        nxt = "none"
        if k + 1 < len(on) and not mixed[k + 1] and trial_of(on_t[k + 1]) == tr:
            nxt = "reversal" if sign[k + 1] != sign[k] else "continuation"
        rel = off_t[k] - ch[tr]
        cov = _covered(binned, tr, rel, bc)
        if cov is None:
            continue
        rows.append(dict(
            run_id=run_id, trial=tr, time=off_t[k], type="stop",
            pre_sign=int(sign[k]), post_sign=0, stop_ms=0.0,
            next_kind=nxt, epoch=epoch_of(tr, off_t[k]),
            near_task=float(min(abs(off_t[k] - x) for x in
                                (st[tr], en[tr], ch[tr], ex[tr])))))

    ev = pd.DataFrame(rows)
    print(f"{run_id}: " + ", ".join(
        f"{t} {int((ev.type == t).sum())}" for t in TYPES))
    return ev


# %% ------------------------------------------------------------ rates
def rate_cube(run_id, ev):
    """(events, 40 bins, units) sqrt-rate, z-scored per unit."""
    binned, bc, tt = load_arrays(run_id)
    ch = tt.choice_time_ms.to_numpy()
    n, U = len(ev), binned.shape[0]
    X = np.full((n, NB, U), np.nan)
    for i, (_, r) in enumerate(ev.iterrows()):
        tr = int(r.trial)
        rel = r.time - ch[tr]
        for j in range(NB):
            idx = np.flatnonzero((bc >= rel + EDGES[j]) & (bc < rel + EDGES[j + 1]))
            if len(idx):
                X[i, j, :] = binned[:, tr, idx].sum(1) / (BIN_MS / 1000.0 * len(idx))
    R = np.sqrt(np.clip(X, 0, None))
    flat = R.reshape(-1, U)
    Z = (R - flat.mean(0)) / (flat.std(0) + 1e-9)
    return Z


def population_trace(ev, Z):
    """Population gain (mean over units) per bin, per event type."""
    g = Z.mean(2)
    rows = []
    for typ in TYPES:
        m = (ev.type == typ).to_numpy()
        if m.sum() < 5:
            continue
        for j, c in enumerate((EDGES[:-1] + EDGES[1:]) / 2):
            t, p = stats.ttest_1samp(g[m, j], 0.0)
            rows.append(dict(event_type=typ, center_ms=float(c),
                             n_events=int(m.sum()), gain=float(g[m, j].mean()),
                             se=float(g[m, j].std(ddof=1) / np.sqrt(m.sum())),
                             t=float(t), p=float(p)))
    return pd.DataFrame(rows)


def window_summary(ev, Z):
    """Population gain in pre / during / post windows, per event type."""
    g = Z.mean(2)
    rows = []
    for typ in TYPES:
        m = (ev.type == typ).to_numpy()
        if m.sum() < 5:
            continue
        for name, (a, b) in WINDOWS.items():
            v = g[m, a:b].mean(1)
            t, p = stats.ttest_1samp(v, 0.0)
            rows.append(dict(event_type=typ, window=name, n_events=int(m.sum()),
                             gain=float(v.mean()),
                             se=float(v.std(ddof=1) / np.sqrt(m.sum())),
                             t=float(t), p=float(p)))
    return pd.DataFrame(rows)


def unit_effects(run_id, ev, Z):
    """Per-unit post-minus-pre change, per event class."""
    pre = Z[:, :HALF, :].mean(1)
    post = Z[:, HALF:, :].mean(1)
    diff = post - pre
    rows = []
    for typ in TYPES:
        m = (ev.type == typ).to_numpy()
        if m.sum() < 5:
            continue
        d = diff[m]
        tid = ev.trial.to_numpy()[m]
        for u in range(Z.shape[2]):
            y = d[:, u]
            X = np.ones((len(y), 1))
            fit = sm.OLS(y, X).fit(cov_type="cluster",
                                   cov_kwds={"groups": tid})
            tval = float(fit.tvalues[0])
            sd = y.std(ddof=1)
            rows.append(dict(run_id=run_id, unit=u, event_type=typ,
                             n_events=int(m.sum()), diff_z=float(y.mean()),
                             cohens_d=float(y.mean() / (sd + 1e-12)),
                             t=tval, p=float(2 * stats.t.sf(abs(tval), len(np.unique(tid)) - 1))))
    out = pd.DataFrame(rows)
    out["p_fdr"] = np.nan
    for typ, idx in out.groupby("event_type").groups.items():
        out.loc[idx, "p_fdr"] = multipletests(out.loc[idx, "p"], method="fdr_bh")[1]
    return out


# %% ------------------------------------------------------------ plots
def plot_trace(traces, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for ax, (run_id, tr) in zip(axes.ravel(), traces.items()):
        for typ in TYPES:
            d = tr[tr.event_type == typ]
            if not len(d):
                continue
            ax.axvspan(EDGES[WINDOWS["during"][0]], EDGES[WINDOWS["during"][1]],
                       color="0.92", zorder=0)
            ax.axvline(0, color="0.6", lw=0.8, ls=":")
            ax.plot(d.center_ms, d.gain, color=COLORS[typ], lw=1.6, label=typ)
            ax.fill_between(d.center_ms, d.gain - d.se, d.gain + d.se,
                            color=COLORS[typ], alpha=0.18, lw=0)
        ax.set_title(run_id, fontsize=10)
        ax.set_ylabel("population gain (z)")
        ax.set_ylim(-0.12, 0.12)
    for ax in axes[-1]:
        ax.set_xlabel("time from event (ms)")
    axes[0, 0].legend(fontsize=8, frameon=False, ncol=3)
    fig.suptitle("Population firing rate around movement events (±SEM)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_units(units, path):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharey=True)
    for ax, (run_id, d) in zip(axes.ravel(), units.items()):
        data = [d[d.event_type == t].diff_z.values for t in TYPES]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                        medianprops=dict(color="black"))
        for patch, typ in zip(bp["boxes"], TYPES):
            patch.set_facecolor(COLORS[typ])
            patch.set_alpha(0.45)
        for i, (vals, typ) in enumerate(zip(data, TYPES), start=1):
            x = np.random.default_rng(0).normal(i, 0.06, len(vals))
            ax.scatter(x, vals, s=9, color=COLORS[typ], alpha=0.45, lw=0)
        ax.axhline(0, color="0.5", lw=0.8, ls=":")
        ax.set_xticklabels(TYPES, fontsize=8)
        ax.set_title(run_id, fontsize=10)
        ax.set_ylabel("post − pre (z)")
    fig.suptitle("Per-unit rate change across the event", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# %% ------------------------------------------------------------ driver
def analyse_run(run_id):
    ev = build_events(run_id)
    if len(ev) < 10:
        return None
    Z = rate_cube(run_id, ev)
    tr = population_trace(ev, Z)
    ws = window_summary(ev, Z)
    un = unit_effects(run_id, ev, Z)
    tr.insert(0, "run_id", run_id)
    ws.insert(0, "run_id", run_id)

    d = out_dir(run_id)
    ev.to_csv(d / "switch_explore_events.csv", index=False)
    tr.to_csv(d / "switch_explore_trace.csv", index=False)
    un.to_csv(d / "switch_explore_units.csv", index=False)

    summary = (un.groupby("event_type")
               .agg(n_units=("p_fdr", "size"),
                    pct_sig_fdr=("p_fdr", lambda s: float((s < .05).mean() * 100)),
                    median_diff_z=("diff_z", "median"),
                    median_d=("cohens_d", "median"),
                    pct_positive=("diff_z", lambda s: float((s > 0).mean() * 100)))
               .reset_index())
    summary.insert(0, "run_id", run_id)
    return dict(events=ev, trace=tr, windows=ws, units=un, summary=summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="all")
    args = ap.parse_args()
    runs = list(RUNS) if args.run == "all" else [args.run]

    out, traces, units = [], {}, {}
    for r in runs:
        res = analyse_run(r)
        if res is None:
            continue
        out.append(res)
        traces[r] = res["trace"]
        units[r] = res["units"]

    agg = Path("analysis/neural_outputs/aggregate")
    agg.mkdir(parents=True, exist_ok=True)
    figdir = Path("analysis/neural_outputs/figures")
    figdir.mkdir(parents=True, exist_ok=True)

    windows = pd.concat([o["windows"] for o in out], ignore_index=True)
    summary = pd.concat([o["summary"] for o in out], ignore_index=True)
    windows.to_csv(agg / "switch_explore_windows.csv", index=False)
    summary.to_csv(agg / "switch_explore_summary.csv", index=False)

    plot_trace(traces, figdir / "fig_switch_explore_trace.png")
    plot_units(units, figdir / "fig_switch_explore_units.png")

    print("\n=== population gain by window (z) ===")
    print(windows.pivot_table(index=["event_type", "window"],
                              columns="run_id", values="gain")
          .round(3).to_string())
    print("\n=== per-unit change ===")
    print(summary.pivot(index="event_type", columns="run_id",
                        values="median_diff_z").round(3).to_string())
    print("\n=== % units FDR<.05 ===")
    print(summary.pivot(index="event_type", columns="run_id",
                        values="pct_sig_fdr").round(1).to_string())
    print(f"\nwrote {agg/'switch_explore_windows.csv'}")
    print(f"wrote {agg/'switch_explore_summary.csv'}")
    print(f"wrote {figdir/'fig_switch_explore_trace.png'}")
    print(f"wrote {figdir/'fig_switch_explore_units.png'}")


if __name__ == "__main__":
    main()
