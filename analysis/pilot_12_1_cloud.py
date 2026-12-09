"""Pilot evidence for the multi-step plan: the 1-2-1 cloud data.

The cloud study is a two-hop task (entry -> two holes -> goal). It cannot test
planning depth, but it does identify how the *second* hop is weighted relative
to the first, which is the empirical prior for the discount parameter in the
multi-step design.

Reads   data/cloud_study/*.json, data/cloud_study/v2/*.json
Writes  docs/multistep/tables/pilot_12_1.csv
        docs/multistep/figures/fig_pilot_12_1.png

Run:
  .venv-analysis/bin/python analysis/pilot_12_1_cloud.py

Notes
  * One participant has several cumulative snapshots of the same session; only
    the snapshot with the most blocks is kept, otherwise those blocks are
    counted up to eight times.
  * Standard errors are clustered by participant.
  * The transition is the first-gap rule: from a hole the ball can only reach
    the nearest gap to the left and the nearest to the right.
"""

import collections
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint

REPO = Path(__file__).resolve().parents[1]
TAB = REPO / "docs" / "multistep" / "tables"
FIG = REPO / "docs" / "multistep" / "figures"

C = {"ink": "#2c3e50", "a": "#1e8449", "b": "#c0392b", "muted": "#7f8c8d"}


# %% ------------------------------------------------------------ data
def level_holes(trial):
    if trial.get("hole_locations"):
        return list(trial["hole_locations"])
    ev = trial.get("events") or []
    return list(ev[0]["hole_locations"]) if ev else []


def hole_used(trial):
    if "holeUsed" in trial:
        return trial["holeUsed"]
    ev = trial.get("events") or []
    return ev[0].get("holeUsed") if ev else None


def level_time(trial):
    if "time" in trial:
        return trial["time"]
    ev = trial.get("events") or []
    return ev[0].get("time") if ev else np.nan


def load_participants():
    """One file per participant: the snapshot with the most blocks."""
    files = [f for f in sorted(glob.glob(str(REPO / "data" / "cloud_study" / "*.json")))
             if "_cleaned" not in f]
    files += sorted(glob.glob(str(REPO / "data" / "cloud_study" / "v2" / "*.json")))
    by = collections.defaultdict(list)
    for f in files:
        d = json.load(open(f))
        by[os.path.basename(f)[:12]].append((len(d.get("blocks", [])), f, d))
    return {k: max(v, key=lambda x: x[0]) for k, v in by.items()}


def decisions():
    rows = []
    for pid, (_, _, d) in load_participants().items():
        for bi, block in enumerate(d.get("blocks", [])):
            trials = block.get("trials", [])
            L = [level_holes(t) for t in trials]
            U = [hole_used(t) for t in trials]
            T = [level_time(t) for t in trials]
            prev = None
            for i in range(1, len(trials) - 1):
                if len(L[i]) != 2 or len(L[i - 1]) != 1 or len(L[i + 1]) != 1:
                    continue
                x0 = U[i - 1]
                a, b = sorted(L[i])
                g = U[i + 1]
                if x0 is None or g is None or U[i] not in (a, b):
                    continue
                c0 = {a: abs(a - x0), b: abs(b - x0)}
                c1 = {a: abs(g - a), b: abs(g - b)}
                y = int(U[i] == b)          # 1 = higher-index hole
                rows.append(dict(
                    participant=pid, block=bi, n_blocks=len(d.get("blocks", [])),
                    dc0=c0[b] - c0[a], dc1=c1[b] - c1[a],
                    dL=(c0[b] + c1[b]) - (c0[a] + c1[a]),
                    y=y,
                    rt=T[i] - T[i - 1] if np.isfinite(T[i]) else np.nan,
                    hist=0 if prev is None else int(prev == y),
                ))
                prev = y
    return pd.DataFrame(rows)


# %% ------------------------------------------------------------ models
def clustered(formula, data):
    return smf.glm(formula, data=data,
                   family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": data.participant})


def mcfadden(formula, data):
    m = smf.glm(formula, data=data, family=sm.families.Binomial()).fit()
    null = smf.glm("y ~ 1", data=data, family=sm.families.Binomial()).fit()
    return 1 - m.llf / null.llf


def analyse(df):
    m = clustered("y ~ dc0 + dc1", df)
    b0, b1 = -m.params["dc0"], -m.params["dc1"]
    eq = df[np.abs(df.dL) < 1e-9]
    me = clustered("y ~ dc0", eq)
    mh = clustered("y ~ dc0 + dc1 + hist", df)
    df = df.assign(plan=np.where(df.dL < 0, 1, 0),
                   greedy=np.where(df.dc0 < 0, 1, 0),
                   half=np.where(df.block < df.n_blocks / 2, "first", "last"))
    mx = clustered("y ~ dc0 * half + dc1 * half", df)
    conflict = df[(df.dL != 0) & (df.dc0 != 0) & (df.plan != df.greedy)]
    rate = float((conflict.y == conflict.plan).mean())
    lo, hi = proportion_confint(int((conflict.y == conflict.plan).sum()),
                                len(conflict), method="wilson")
    per = conflict.groupby("participant").apply(
        lambda g: float((g.y == g.plan).mean()))

    rows = [
        dict(analysis="immediate", term="beta0", estimate=b0, se=m.bse["dc0"],
             p=m.pvalues["dc0"], n=len(df)),
        dict(analysis="downstream", term="beta1", estimate=b1, se=m.bse["dc1"],
             p=m.pvalues["dc1"], n=len(df)),
        dict(analysis="ratio", term="beta1/beta0", estimate=b1 / b0,
             se=np.nan, p=np.nan, n=len(df)),
        dict(analysis="wald_equal", term="dc0=dc1",
             estimate=float(m.wald_test("dc0 = dc1", scalar=True).statistic),
             se=np.nan,
             p=float(m.wald_test("dc0 = dc1", scalar=True).pvalue), n=len(df)),
        dict(analysis="equal_length", term="beta_dc0",
             estimate=-me.params["dc0"], se=me.bse["dc0"],
             p=me.pvalues["dc0"], n=len(eq)),
        dict(analysis="history", term="beta_hist", estimate=mh.params["hist"],
             se=mh.bse["hist"], p=mh.pvalues["hist"], n=len(df)),
        dict(analysis="conflict", term="planning_rate", estimate=rate,
             se=np.nan, p=np.nan, n=len(conflict)),
        dict(analysis="conflict_ci_low", term="planning_rate_lo", estimate=lo,
             se=np.nan, p=np.nan, n=len(conflict)),
        dict(analysis="conflict_ci_high", term="planning_rate_hi", estimate=hi,
             se=np.nan, p=np.nan, n=len(conflict)),
        dict(analysis="mcfadden", term="length",
             estimate=mcfadden("y ~ dL", df), se=np.nan, p=np.nan, n=len(df)),
        dict(analysis="mcfadden", term="immediate",
             estimate=mcfadden("y ~ dc0", df), se=np.nan, p=np.nan, n=len(df)),
        dict(analysis="mcfadden", term="immediate+downstream",
             estimate=mcfadden("y ~ dc0 + dc1", df), se=np.nan, p=np.nan,
             n=len(df)),
        dict(analysis="experience", term="dc1_x_last",
             estimate=mx.params["dc1:half[T.last]"],
             se=mx.bse["dc1:half[T.last]"],
             p=mx.pvalues["dc1:half[T.last]"], n=len(df)),
        dict(analysis="experience", term="beta1_first",
             estimate=-mx.params["dc1"], se=np.nan, p=np.nan, n=len(df)),
        dict(analysis="experience", term="beta1_last",
             estimate=-(mx.params["dc1"] + mx.params["dc1:half[T.last]"]),
             se=np.nan, p=np.nan, n=len(df)),
    ]
    out = pd.DataFrame(rows)
    return out, m, me, conflict, per, b0, b1


# %% ------------------------------------------------------------ figure
def plot(df, b0, b1, b0_se, b1_se, pooled_rate, per, conflict):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))

    ax = axes[0]
    vals = [b0, b1]
    errs = [b0_se, b1_se]
    ax.bar([0, 1], vals, yerr=errs, color=[C["a"], C["b"]], width=0.55,
           capsize=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["hop 1 (immediate)", "hop 2 (downstream)"], fontsize=8)
    ax.set_ylabel("logit per segment")
    ax.set_title(f"weighing of the two hops  (ratio {b1/b0:.2f})", fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    ax.hist(per.values, bins=np.linspace(0, 0.7, 15), color=C["muted"],
            alpha=0.8)
    ax.axvline(pooled_rate, color=C["b"], ls="-", lw=1.2,
               label=f"pooled {pooled_rate:.2f}")
    ax.axvline(per.mean(), color=C["muted"], ls="--", lw=0.9,
               label=f"participant mean {per.mean():.2f}")
    ax.set_xlabel("fraction of conflict trials choosing the total-length optimum")
    ax.set_ylabel("participants")
    ax.set_title("planning rate on conflict trials", fontsize=9)
    ax.legend(fontsize=7, frameon=False)

    ax = axes[2]
    d = df[np.abs(df.dL) < 1e-9]
    bins = np.linspace(d.dc0.min(), d.dc0.max(), 9)
    idx = np.digitize(d.dc0, bins) - 1
    xs, ys, ns = [], [], []
    for k in range(len(bins) - 1):
        m = idx == k
        if m.sum() < 20:
            continue
        xs.append(d.dc0[m].mean())
        ys.append(d.y[m].mean())
        ns.append(int(m.sum()))
    ax.plot(xs, ys, "o-", color=C["ink"], ms=4)
    ax.axhline(0.5, color="0.7", ls=":", lw=0.8)
    ax.set_xlabel("Δ immediate cost (higher hole − lower)")
    ax.set_ylabel("P(choose higher hole)")
    ax.set_title("equal-total-length trials", fontsize=9)
    ax.grid(alpha=0.25)

    fig.suptitle("Pilot: the 1-2-1 cloud task is dominated by the immediate hop",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig_pilot_12_1.png", dpi=180)
    plt.close(fig)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    df = decisions()
    out, m, me, conflict, per, b0, b1 = analyse(df)
    out.to_csv(TAB / "pilot_12_1.csv", index=False)
    plot(df, b0, b1, m.bse['dc0'], m.bse['dc1'],
         float(out.loc[out.term == 'planning_rate', 'estimate'].iloc[0]),
         per, conflict)

    print(f"participants {df.participant.nunique()}  blocks "
          f"{df.groupby('participant').block.nunique().sum()}  decisions {len(df)}")
    print(f"beta0 (immediate)  = {b0:.3f} (SE {m.bse['dc0']:.3f})")
    print(f"beta1 (downstream) = {b1:.3f} (SE {m.bse['dc1']:.3f})")
    print(f"ratio beta1/beta0  = {b1/b0:.3f}")
    print(f"Wald beta0=beta1   p = {m.wald_test('dc0 = dc1', scalar=True).pvalue:.3g}")
    print(f"equal-length n={int((np.abs(df.dL)<1e-9).sum())}  "
          f"beta={-me.params['dc0']:.3f}  p={me.pvalues['dc0']:.3g}")
    print(f"conflict n={len(conflict)}  planning rate {out.loc[out.term=='planning_rate','estimate'].iloc[0]:.3f}")
    print("wrote", TAB / "pilot_12_1.csv", "and", FIG / "fig_pilot_12_1.png")


if __name__ == "__main__":
    main()
