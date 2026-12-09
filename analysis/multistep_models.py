# %% [markdown]
# # Multi-step path model: fitting and sample size
#
# Fits the path-level conditional logit on the matched C3 families from
# `tools/design/make_matched_trials.py`, shows a worked fit, and simulates how
# many trials are needed to recover each coefficient.
#
# Model (one row per path, groups = trial):
#
#     P(P_p) = softmax( b_L*(-length) + b_Sw*(-switches) + b_H*history )
#
# `history` is 1 when the path's first hole equals the first hole chosen on the
# previous trial.
#
# Outputs (docs/multistep/):
#   tables/matched_example_fit.csv
#   tables/sample_size.csv
#   figures/fig_matched_trials.png
#   figures/fig_coefficient_recovery.png
#
# Run:
#   .venv-analysis/bin/python analysis/multistep_models.py

# %%
import itertools
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from statsmodels.discrete.conditional_models import ConditionalLogit

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools" / "level_generation"))
from generating_levels_multistep import (  # noqa: E402
    LEVEL_WIDTH, reachable_holes,
)

DOC = REPO / "docs" / "multistep"
TAB = DOC / "tables"
FIG = DOC / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

S = 13
MS = (LEVEL_WIDTH / S) / 921.6 * 1000.0
BASE = [[7], [3, 10], [1, 8], [4, 12], [5]]
N_PATHS = 5   # legal paths through BASE under the nearest-gap rule

TRUE = {"L": -0.10, "Sw": -0.40, "H": 0.50}
NAMES = ["L", "Sw", "H"]
LABELS = {"L": "length", "Sw": "switches", "H": "history"}


# %% ------------------------------------------------------------ data
def all_paths(levels):
    paths = []

    def rec(k, x, acc):
        if k == len(levels) - 1:
            paths.append(acc + [x])
            return
        for h in reachable_holes(levels[k + 1], x):
            rec(k + 1, h, acc + [x])

    for x in levels[0]:
        rec(0, x, [])
    return paths


def features(path):
    length = sum(abs(b - a) for a, b in zip(path, path[1:]))
    d = [b - a for a, b in zip(path, path[1:])]
    d = [x for x in d if x != 0]
    switches = sum(1 for a, b in zip(d, d[1:]) if (a > 0) != (b > 0))
    return length, switches


def sr_value(path, gamma):
    """Discounted cost along a path: early transitions weigh more."""
    return -sum(gamma ** t * abs(b - a)
                for t, (a, b) in enumerate(zip(path, path[1:])))


def load_trials():
    blocks = json.loads((REPO / "data" / "generated_levels"
                         / "multistep_matched_trials.json").read_text())
    trials = []
    for b in blocks:
        levels = b["levels"]
        paths = all_paths(levels)
        if not paths:
            continue
        trials.append({"levels": levels, "paths": paths,
                       "feat": [features(p) for p in paths]})
    return trials


# %% ------------------------------------------------------------ model
def simulate(rng, trials, n, betas=TRUE):
    """Path-level rows for ``n`` trials drawn from the pool."""
    idx = rng.choice(len(trials), n, replace=True)
    rows, ys, groups = [], [], []
    prev = None
    for g, i in enumerate(idx):
        t = trials[i]
        hist = [1.0 if prev is not None and p[1] == prev else 0.0
                for p in t["paths"]]
        V = np.array([betas["L"] * L + betas["Sw"] * sw + betas["H"] * h
                      for (L, sw), h in zip(t["feat"], hist)])
        p = np.exp(V - V.max())
        p /= p.sum()
        c = rng.choice(len(t["paths"]), p=p)
        for j, ((L, sw), h) in enumerate(zip(t["feat"], hist)):
            rows.append((L, sw, h))
            ys.append(1 if j == c else 0)
            groups.append(g)
        prev = t["paths"][c][1]
    return np.array(rows), np.array(ys), np.array(groups)


def fit(rows, ys, groups):
    """Fit, dropping separated/diverged small-sample solutions."""
    r = ConditionalLogit(ys, rows, groups=groups).fit(disp=0)
    if not (np.all(np.isfinite(r.params)) and np.all(np.isfinite(r.bse))):
        return None
    if np.max(np.abs(r.params)) > 5 or np.max(r.bse) > 5:
        return None
    return r


# %% ------------------------------------------------------------ experiments
def example_fit(trials, seed=1):
    rng = np.random.default_rng(seed)
    X, y, g = simulate(rng, trials, 500)
    r = fit(X, y, g)
    if r is None:
        raise RuntimeError("example fit did not converge")
    out = []
    for k, name in enumerate(NAMES):
        b, se = r.params[k], r.bse[k]
        out.append(dict(term=LABELS[name], true=TRUE[name], estimate=b,
                        se=se, z=b / se, p=r.pvalues[k],
                        ci_low=b - 1.96 * se, ci_high=b + 1.96 * se,
                        n_trials=500))
    df = pd.DataFrame(out)
    df.to_csv(TAB / "matched_example_fit.csv", index=False)
    print("\nExample fit, N=500")
    print(df.round(3).to_string(index=False))
    return df


def sample_size(trials, n_grid=(50, 100, 200, 300, 400, 500, 700, 1000,
                                1500, 2000), reps=150):
    rng = np.random.default_rng(2)
    rows = []
    for n in n_grid:
        est, se, pv = [], [], []
        dropped = 0
        for _ in range(reps):
            X, y, g = simulate(rng, trials, n)
            r = fit(X, y, g)
            if r is None:
                dropped += 1
                continue
            est.append(r.params)
            se.append(r.bse)
            pv.append(r.pvalues)
        est, se, pv = map(np.array, (est, se, pv))
        for k, name in enumerate(NAMES):
            rows.append(dict(
                n=n, param=LABELS[name], true=TRUE[name],
                mean=est[:, k].mean(), emp_sd=est[:, k].std(),
                mean_se=se[:, k].mean(),
                coverage=float(np.mean(np.abs(est[:, k] - TRUE[name])
                                       <= 1.96 * se[:, k])),
                power=float(np.mean(pv[:, k] < 0.05)),
            ))
        print(f"  N={n:5d} done ({dropped} dropped)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "sample_size.csv", index=False)
    return df


def sr_experiment(trials, n_grid=(100, 200, 500, 1000, 2000, 5000),
                  reps=40, beta=0.05, gamma=0.9):
    """Recover the SR coefficient and the horizon gamma."""
    rng = np.random.default_rng(5)
    grid = np.linspace(0.4, 0.99, 13)
    rows = []
    for n in n_grid:
        gh, bh, pw, cv = [], [], [], []
        for _ in range(reps):
            idx = rng.choice(len(trials), n, replace=True)
            ch = []
            for i in idx:
                P = trials[i]["paths"]
                V = np.array([beta * sr_value(p, gamma) for p in P])
                V -= V.max()
                p = np.exp(V)
                p /= p.sum()
                ch.append(rng.choice(len(P), p=p))
            def fit_at(g):
                rr, yy, gg = [], [], []
                for k, (i, c) in enumerate(zip(idx, ch)):
                    for j, p in enumerate(trials[i]["paths"]):
                        rr.append([sr_value(p, g)])
                        yy.append(1 if j == c else 0)
                        gg.append(k)
                return ConditionalLogit(np.array(yy), np.array(rr),
                                        groups=np.array(gg)).fit(disp=0)
            lls = [fit_at(g).llf for g in grid]
            ghat = grid[int(np.argmax(lls))]
            r = fit_at(gamma)
            gh.append(ghat)
            bh.append(r.params[0])
            pw.append(r.pvalues[0] < 0.05)
            cv.append(abs(r.params[0] - beta) <= 1.96 * r.bse[0])
        rows.append(dict(n=n, gamma_hat=float(np.mean(gh)),
                         gamma_abs_err=float(np.mean(np.abs(np.array(gh) - gamma))),
                         beta_hat=float(np.mean(bh)), power=float(np.mean(pw)),
                         coverage=float(np.mean(cv))))
        print(f"  SR N={n:5d} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "sr_sample_size.csv", index=False)
    return df


def summary_table(df):
    out = []
    for name in LABELS.values():
        g = df[df.param == name]
        pow_ok = g[g.power >= 0.8]
        prec = g[g.mean_se / abs(g.true.iloc[0]) <= 0.2]
        out.append(dict(
            coefficient=name,
            n_power_80=int(pow_ok.n.min()) if len(pow_ok) else np.nan,
            n_precision_20=int(prec.n.min()) if len(prec) else np.nan,
        ))
    return pd.DataFrame(out)


# %% ------------------------------------------------------------ figures
C = {"hole": "#34495e", "ink": "#2c3e50", "grid": "0.93"}
COLORS = {"L": "#2471a3", "Sw": "#c0392b", "H": "#1e8449"}


def draw_family(ax, levels, title):
    ax.set_xlim(-0.8, S - 0.2)
    ax.set_ylim(len(levels) - 0.4, -0.9)
    ax.set_xticks(range(S))
    ax.set_yticks(range(len(levels)))
    ax.set_yticklabels([f"L{i}" for i in range(len(levels))])
    ax.tick_params(labelsize=6)
    ax.grid(axis="x", color=C["grid"], lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for lv, holes in enumerate(levels):
        for h in holes:
            ax.scatter([h], [lv], s=80, color=C["hole"], zorder=4)

    paths = all_paths(levels)
    paths = sorted(paths, key=lambda q: (features(q)[0], q))
    colours = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e",
               "#a6761d", "#666666"]
    handles, labels = [], []
    for i, p in enumerate(paths):
        pts = [(p[0], 0)] + [(h, k + 1) for k, h in enumerate(p[1:])]
        ln, sw = features(p)
        h, = ax.plot([q[0] for q in pts], [q[1] for q in pts],
                     color=colours[i % len(colours)], lw=1.8, alpha=0.9,
                     marker="o", ms=2.5, zorder=3)
        handles.append(h)
        labels.append(f"P{i + 1:02d}  L={ln}  Sw={sw}")

    # one geometry-implied combination that the first-gap rule excludes
    legal = {tuple(p) for p in paths}
    combos = [tuple(c) for c in itertools.product(*levels) if tuple(c) not in legal]
    if combos:
        p = combos[0]
        pts = [(p[0], 0)] + [(h, k + 1) for k, h in enumerate(p[1:])]
        h, = ax.plot([q[0] for q in pts], [q[1] for q in pts],
                     color="0.55", lw=1.2, ls=(0, (3, 2)), zorder=2)
        handles.append(h)
        labels.append("ruled out (falls into a nearer gap)")

    lens = [features(p)[0] for p in paths]
    ax.set_title(f"{title}  ({min(lens)}-{max(lens)} seg)", fontsize=8,
                 loc="left", color=C["ink"])
    ax.legend(handles, labels, fontsize=5.4, frameon=False, ncol=3,
              loc="upper center", bbox_to_anchor=(0.5, -0.13),
              handlelength=1.5, columnspacing=1.1, labelspacing=0.2)


def plot_families(trials):
    fam = ["T1_base", "T2_mirror", "T3_goal", "T4_shift"]
    meta = pd.read_csv(REPO / "data" / "generated_levels"
                       / "multistep_matched_trials.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    for ax, name in zip(axes.ravel(), fam):
        levels = json.loads(meta[meta.family == name].levels.iloc[0])
        draw_family(ax, levels, name.replace("_", " "))
    fig.suptitle("Four geometrically matched C3 families", fontsize=11,
                 color=C["ink"])
    fig.tight_layout(h_pad=2.2, w_pad=1.5)
    fig.savefig(FIG / "fig_matched_trials.png", dpi=180)
    plt.close(fig)


def plot_sr(df):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))
    axes[0].plot(df.n, df.gamma_hat, "o-", color="#8e44ad", ms=3)
    axes[0].axhline(0.9, color="0.6", ls=":", lw=0.8)
    axes[0].set_ylabel("gamma estimate")
    axes[1].plot(df.n, df.gamma_abs_err, "o-", color="#8e44ad", ms=3)
    axes[1].axhline(0.1, color="0.6", ls=":", lw=0.8)
    axes[1].set_ylabel("|gamma - 0.9|")
    axes[2].plot(df.n, df.power, "o-", color="#8e44ad", ms=3)
    axes[2].axhline(0.8, color="0.6", ls=":", lw=0.8)
    axes[2].set_ylabel("power on beta_SR")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("trials")
        ax.grid(alpha=0.25)
    fig.suptitle("Successor-representation features: recovery vs trials", fontsize=10)
    fig.tight_layout(h_pad=2.2, w_pad=1.5)
    fig.savefig(FIG / "fig_sr_recovery.png", dpi=180)
    plt.close(fig)


def plot_recovery(df):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))
    for name in LABELS.values():
        g = df[df.param == name]
        axes[0].plot(g.n, g["mean"] / g.true, "o-", ms=3, label=name,
                     color=COLORS[[k for k, v in LABELS.items()
                                   if v == name][0]])
        axes[1].plot(g.n, g.mean_se / abs(g.true), "o-", ms=3, label=name,
                     color=COLORS[[k for k, v in LABELS.items()
                                   if v == name][0]])
        axes[2].plot(g.n, g.power, "o-", ms=3, label=name,
                     color=COLORS[[k for k, v in LABELS.items()
                                   if v == name][0]])
    axes[0].axhline(1.0, color="0.6", ls=":", lw=0.8)
    axes[1].axhline(0.2, color="0.6", ls=":", lw=0.8)
    axes[2].axhline(0.8, color="0.6", ls=":", lw=0.8)
    axes[0].set_ylabel("estimate / true")
    axes[1].set_ylabel("SE / |true|")
    axes[2].set_ylabel("power (α=.05)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("trials")
        ax.grid(alpha=0.25)
    axes[2].legend(fontsize=7, frameon=False)
    fig.suptitle("Coefficient recovery vs number of trials", fontsize=10)
    fig.tight_layout(h_pad=2.2, w_pad=1.5)
    fig.savefig(FIG / "fig_coefficient_recovery.png", dpi=180)
    plt.close(fig)


# %% ------------------------------------------------------------ main
def main():
    trials = load_trials()
    print(f"trials in pool: {len(trials)}")
    example_fit(trials)
    df = sample_size(trials)
    summ = summary_table(df)
    summ.to_csv(TAB / "sample_size_summary.csv", index=False)
    print("\nN required")
    print(summ.to_string(index=False))
    sr = sr_experiment(trials)
    plot_families(trials)
    plot_recovery(df)
    plot_sr(sr)
    print("\nwrote tables and figures")


if __name__ == "__main__":
    main()
