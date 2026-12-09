# %% [markdown]
# # Collinearity and choice-set design diagnostics
#
# Two problems that limit what the path model can identify:
#
# 1. **Feature collinearity.** Path length and SR value are almost the same
#    variable (r ~ -0.99), so they cannot be co-estimated. Length vs switches is
#    moderate; history is clean.
# 2. **Choice-set confounding.** In a sampled pool, large Delta2 (the gap between
#    the best and second-best path) only occurs together with a decoy (an
#    unchosen path sharing the first move). The 2x2 Delta2 x decoy design is
#    therefore rank-deficient, and the decoy coefficient is biased.
#
# Outputs (docs/multistep/):
#   tables/collinearity.csv
#   tables/choice_set_cells.csv
#   tables/choice_set_recovery.csv
#   figures/fig_collinearity.png
#   figures/fig_choice_sets.png
#
# Run:
#   .venv-analysis/bin/python analysis/multistep_diagnostics.py

# %%
import itertools
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools" / "level_generation"))
from generating_levels_multistep import (  # noqa: E402
    LEVEL_WIDTH, reachable_holes,
)

DOC = REPO / "docs" / "multistep"
TAB = DOC / "tables"
FIG = DOC / "figures"

S = 13
MS = (LEVEL_WIDTH / S) / 921.6 * 1000.0
BASE = [[7], [3, 10], [1, 8], [4, 12], [5]]
N_PATHS = 5   # legal paths through BASE under the nearest-gap rule


# %% ------------------------------------------------------------ pool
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


def plen(p):
    return sum(abs(b - a) for a, b in zip(p, p[1:]))


def psw(p):
    d = [b - a for a, b in zip(p, p[1:])]
    d = [x for x in d if x != 0]
    return sum(1 for a, b in zip(d, d[1:]) if (a > 0) != (b > 0))


def sr(p, gamma=0.9):
    return -sum(gamma ** t * abs(b - a)
                for t, (a, b) in enumerate(zip(p, p[1:])))


def build_pool():
    pool = []
    for shifts in itertools.product([-3, -2, -1, 0, 1, 2, 3], repeat=5):
        lv = []
        ok = True
        for level, sh in zip(BASE, shifts):
            h = [x + sh for x in level]
            if min(h) < 0 or max(h) > S - 1:
                ok = False
                break
            lv.append(h)
        if not ok:
            continue
        paths = all_paths(lv)
        if len(paths) != N_PATHS:
            continue
        pool.append((lv, paths))
    return pool


def choice_set(paths):
    lens = [plen(p) for p in paths]
    order = sorted(range(len(paths)), key=lambda i: (lens[i], i))
    t = order[0]
    d2 = lens[order[1]] - lens[t]
    decoy = int(any(paths[j][1] == paths[t][1] and lens[j] >= lens[t] + 6
                    for j in range(len(paths)) if j != t))
    return dict(target=t, best=lens[t], second=lens[order[1]],
                d2=d2, decoy=decoy,
                spread=max(lens) - min(lens))


# %% ------------------------------------------------------------ collinearity
def collinearity(pool):
    rows, groups = [], []
    rng = np.random.default_rng(0)
    for g, (lv, P) in enumerate(pool):
        prev = rng.choice(lv[1])
        for p in P:
            rows.append([plen(p), psw(p), sr(p), 1.0 if p[1] == prev else 0.0])
            groups.append(g)
    X = np.array(rows, float)
    groups = np.array(groups)
    Xd = X.copy()
    for g in np.unique(groups):
        m = groups == g
        Xd[m] -= Xd[m].mean(0)
    names = ["length", "switches", "SR", "history"]
    C = np.corrcoef(Xd.T)
    out = []
    for i, n in enumerate(names):
        others = [j for j in range(4) if j != i]
        A = sm.add_constant(Xd[:, others], has_constant="add")
        beta = np.linalg.lstsq(A, Xd[:, i], rcond=None)[0]
        r2 = 1 - np.sum((Xd[:, i] - A @ beta) ** 2) / np.sum(
            (Xd[:, i] - Xd[:, i].mean()) ** 2)
        out.append(dict(feature=n, vif=1 / (1 - r2),
                        max_abs_r=float(np.max(np.abs(np.delete(C[i], i))))))
    df = pd.DataFrame(out)
    df.to_csv(TAB / "collinearity.csv", index=False)
    return df, C, names


# %% ------------------------------------------------------------ choice sets
def cells_table(pool):
    rows = []
    for lv, P in pool:
        cs = choice_set(P)
        rows.append(dict(**cs))
    df = pd.DataFrame(rows)
    counts = (df.groupby(["d2", "decoy"]).size().unstack(fill_value=0)
              .reindex(columns=[0, 1], fill_value=0))
    counts.to_csv(TAB / "choice_set_cells.csv")
    rho = (np.corrcoef(df.d2, df.decoy)[0, 1]
           if df.decoy.nunique() > 1 else float("nan"))
    return df, counts, rho


def constructed_pool():
    """The four Delta2 x decoy cells, expanded by translation and mirroring.

    Translation and mirroring preserve every path length. A mirror can change
    which of two equal-length paths is the target, so a variant is kept only if
    it still lands in its source cell.
    """
    blocks = json.loads((REPO / "data" / "generated_levels"
                         / "multistep_design_cells.json").read_text())
    intended = [(0, 0), (2, 1), (4, 0), (4, 1)]   # small/large x no-decoy/decoy
    rows = []
    for b, (want_d2, want_dec) in zip(blocks, intended):
        levels = b["levels"]
        for d in range(-4, 5):
            cand = [[h + d for h in lv] for lv in levels]
            if min(min(lv) for lv in cand) < 0 or max(max(lv) for lv in cand) > S - 1:
                continue
            variants = (cand, [[S - 1 - h for h in lv] for lv in cand])
            for variant in variants:
                P = all_paths(variant)
                if len(P) != N_PATHS:
                    continue
                cs = choice_set(P)
                small = cs["d2"] <= 2
                if (cs["decoy"] != want_dec) or (small != (want_d2 <= 2)):
                    continue
                rows.append(cs)
    return pd.DataFrame(rows)


def recovery(natural_df, balanced_df):
    """Trial-level P(choose target) ~ d2 + decoy.

    The natural pool has decoy = 1 in every trial, so the decoy coefficient is
    not identified there (NaN). The balanced arm draws from the constructed
    2x2, expanded by translation and mirroring.
    """
    rng = np.random.default_rng(1)
    const_decoy = natural_df.decoy.nunique() == 1
    rows = []
    for n in (100, 200, 500, 1000, 2000):
        for scheme, df in (("natural", natural_df),
                           ("constructed", balanced_df)):
            cell = df.groupby(["d2", "decoy"]).size()
            w = df.set_index(["d2", "decoy"]).index.map(cell).to_numpy()
            bal = 1.0 / w
            bal /= bal.sum()
            est, se, pv = [], [], []
            for _ in range(200):
                idx = rng.choice(len(df), n, replace=True,
                                 p=bal if scheme == "constructed" else None)
                d = df.iloc[idx]
                eta = 0.5 * d.d2.to_numpy() - 0.8 * d.decoy.to_numpy()
                y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
                X = np.c_[np.ones(n), d.d2.to_numpy(), d.decoy.to_numpy()]
                if np.linalg.matrix_rank(X) < 3:
                    continue
                try:
                    fit = sm.Logit(y, X).fit(disp=0)
                except Exception:
                    continue
                if (not np.all(np.isfinite(fit.bse))) or np.max(fit.bse) > 10:
                    continue
                est.append(fit.params[1:])
                se.append(fit.bse[1:])
                pv.append(fit.pvalues[1:])
            for k, name in enumerate(["d2", "decoy"]):
                true = 0.5 if name == "d2" else -0.8
                if not est:
                    rows.append(dict(n=n, scheme=scheme, term=name,
                                     true=true, mean=np.nan, emp_sd=np.nan,
                                     mean_se=np.nan, power=np.nan))
                    continue
                e, s, p = map(np.array, (est, se, pv))
                rows.append(dict(n=n, scheme=scheme, term=name,
                                 true=true, mean=e[:, k].mean(),
                                 emp_sd=e[:, k].std(),
                                 mean_se=s[:, k].mean(),
                                 power=float(np.mean(p[:, k] < 0.05))))
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "choice_set_recovery.csv", index=False)
    return out


# %% ------------------------------------------------------------ combined model
def combined_experiment(pool, n_grid=(500, 1000, 2000, 4000), reps=60):
    """Path model + choice-set interactions: L, Sw, L*d2, L*decoy.

    The decoy interaction is only included when the pool actually varies the
    decoy indicator. In the natural pool every trial has a decoy, so
    ``L*decoy == L`` and the term is not identified; it is skipped there.
    """
    from statsmodels.discrete.conditional_models import ConditionalLogit
    cs_all = [choice_set(P) for _, P in pool]
    has_decoy = len({c["decoy"] for c in cs_all}) > 1
    names = ["L", "Sw", "Lxd2"] + (["Lxdecoy"] if has_decoy else [])
    truth = {"L": -0.10, "Sw": -0.40, "Lxd2": -0.02, "Lxdecoy": -0.05}
    cell = {}
    for c in cs_all:
        cell[(c["d2"], c["decoy"])] = cell.get((c["d2"], c["decoy"]), 0) + 1
    w = np.array([1.0 / cell[(c["d2"], c["decoy"])] for c in cs_all])
    w /= w.sum()
    rng = np.random.default_rng(3)
    rows = []

    def fit_idx(idx):
        ys, Xs, gg = [], [], []
        for k, i in enumerate(idx):
            lv, P = pool[i]
            c = cs_all[i]
            V = np.array([-0.10 * plen(p) - 0.40 * psw(p)
                          - 0.02 * plen(p) * c["d2"]
                          - 0.05 * plen(p) * c["decoy"] for p in P])
            V -= V.max()
            pr = np.exp(V)
            pr /= pr.sum()
            ch = rng.choice(len(P), p=pr)
            for j, p in enumerate(P):
                row = [plen(p), psw(p), plen(p) * c["d2"]]
                if has_decoy:
                    row.append(plen(p) * c["decoy"])
                Xs.append(row)
                ys.append(1 if j == ch else 0)
                gg.append(k)
        return ConditionalLogit(np.array(ys), np.array(Xs),
                                groups=np.array(gg)).fit(disp=0)

    for n in n_grid:
        for scheme in ("natural", "balanced"):
            est, se, pv = [], [], []
            for _ in range(reps):
                idx = rng.choice(len(pool), n, replace=n > len(pool),
                                 p=w if scheme == "balanced" else None)
                r = fit_idx(idx)
                est.append(r.params)
                se.append(r.bse)
                pv.append(r.pvalues)
            est, se, pv = map(np.array, (est, se, pv))
            for k, name in enumerate(names):
                rows.append(dict(n=n, scheme=scheme, term=name,
                                 true=truth[name], mean=est[:, k].mean(),
                                 se=se[:, k].mean(),
                                 power=float(np.mean(pv[:, k] < 0.05))))
        print(f"  combined N={n:5d} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "combined_power.csv", index=False)
    return df


# %% ------------------------------------------------------------ figures
def plot_collinearity(df, C, names):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    im = axes[0].imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0].set_xticks(range(4))
    axes[0].set_yticks(range(4))
    axes[0].set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    axes[0].set_yticklabels(names, fontsize=8)
    for i in range(4):
        for j in range(4):
            axes[0].text(j, i, f"{C[i, j]:.2f}", ha="center", va="center",
                         fontsize=7,
                         color="white" if abs(C[i, j]) > 0.6 else "black")
    axes[0].set_title("within-trial correlation", fontsize=9.5)
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.02)
    axes[1].barh(df.feature, df.vif, color="#c0392b")
    axes[1].axvline(5, color="0.5", ls=":", lw=0.8)
    axes[1].set_xlabel("VIF (within trial)")
    axes[1].set_xscale("log")
    axes[1].set_title("variance inflation", fontsize=9.5)
    for i, v in enumerate(df.vif):
        axes[1].text(v * 1.1, i, f"{v:.1f}", va="center", fontsize=7)
    fig.suptitle("Why length and SR cannot be co-estimated", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig_collinearity.png", dpi=180)
    plt.close(fig)


def plot_combined(df):
    terms = [t for t in ["L", "Lxd2", "Lxdecoy"] if t in set(df.term)]
    fig, axes = plt.subplots(1, len(terms), figsize=(11, 3.4), squeeze=False)
    axes = axes[0]
    for k, name in enumerate(terms):
        for scheme, col in (("natural", "#c0392b"), ("balanced", "#1e8449")):
            g = df[(df.term == name) & (df.scheme == scheme)]
            axes[k].plot(g.n, g.power, "o-", color=col, ms=3, label=scheme)
        axes[k].axhline(0.8, color="0.6", ls=":", lw=0.8)
        axes[k].set_title({"L": "length (main)", "Lxd2": "length x Delta2",
                           "Lxdecoy": "length x decoy"}[name], fontsize=9)
        axes[k].set_xscale("log")
        axes[k].set_xlabel("trials")
        axes[k].set_ylabel("power")
        axes[k].grid(alpha=0.25)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Joint model: fully powered, but the length term absorbs the "
                 "constant decoy effect", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig_combined_power.png", dpi=180)
    plt.close(fig)


def plot_choice_sets(counts, rec):
    fig = plt.figure(figsize=(11, 3.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.4])
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(counts.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(counts.shape[1]))
    ax.set_xticklabels(["no decoy", "decoy"], fontsize=8)
    ax.set_yticks(range(counts.shape[0]))
    ax.set_yticklabels([f"d2={i}" for i in counts.index], fontsize=8)
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            v = counts.values[i, j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                    color="white" if v > counts.values.max() / 2 else "black")
    ax.set_title("natural pool: every trial has a decoy", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    ax2 = fig.add_subplot(gs[0, 1])
    for scheme, col in (("natural", "#c0392b"), ("constructed", "#1e8449")):
        g = rec[(rec.scheme == scheme) & (rec.term == "decoy")]
        if g["mean"].notna().any():
            ax2.plot(g.n, g["mean"], "o-", color=col, ms=3, label=scheme)
    ax2.axhline(-0.8, color="0.4", ls=":", lw=0.8)
    ax2.set_xscale("log")
    ax2.set_xlabel("trials")
    ax2.set_ylabel("recovered decoy coefficient")
    ax2.set_title("natural pool: not identified; constructed 2x2 recovers it",
                  fontsize=9)
    ax2.legend(fontsize=7, frameon=False)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_choice_sets.png", dpi=180)
    plt.close(fig)


# %% ------------------------------------------------------------ main
def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    pool = build_pool()
    print(f"pool: {len(pool)} trials")
    col, C, names = collinearity(pool)
    print("\ncollinearity")
    print(col.round(2).to_string(index=False))
    df, counts, rho = cells_table(pool)
    print(f"\nDelta2 x decoy cells (rho = {rho:.2f})")
    print(counts.to_string())
    cdf = constructed_pool()
    print(f"\nconstructed 2x2 pool: {len(cdf)} trials")
    print(cdf.groupby(["d2", "decoy"]).size().to_string())
    rec = recovery(df, cdf)
    print("\nrecovery of the decoy coefficient")
    print(rec[rec.term == "decoy"].round(2).to_string(index=False))
    comb = combined_experiment(pool)
    print("\ncombined model")
    print(comb.round(2).to_string(index=False))
    plot_collinearity(col, C, names)
    plot_choice_sets(counts, rec)
    plot_combined(comb)
    print("\nwrote tables and figures")


if __name__ == "__main__":
    main()
