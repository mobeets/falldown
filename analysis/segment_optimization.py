"""Choose the segment grid S for the multi-step task.

The earlier justification for S = 13 came from the ballistic-reach model and
did not survive the first-gap correction. This script asks the design question
directly: over the legal configuration space, how does S affect

  * how often a configuration can be built at all,
  * how many legal paths it has,
  * how often it contains an equal-total-length pair,
  * how far apart the predicted choices are for two candidate planning models.

The models are the two-hop estimates from the 1-2-1 pilot
(analysis/pilot_12_1_cloud.py): hop weights beta0 * gamma**k with
beta0 = 0.464 and gamma = 0.179, so "myopic" is gamma = 0 and "shallow" is the
pilot value. Depth-2 versus full-depth compares a model truncated after the
second hop with the full four-hop model.

Span growth is the key design variable: with integer holes, the pair at each
level can only be offset from the parent midpoint if the span grows by more
than 2. The sampler therefore draws legal pairs from the full space subject to
a growth cap, rather than centring them.

Outputs
  docs/multistep/tables/segment_optimization.csv

Run:
  .venv-analysis/bin/python analysis/segment_optimization.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools" / "level_generation"))
from generating_levels_multistep import reachable_holes  # noqa: E402

TAB = REPO / "docs" / "multistep" / "tables"
FIG = REPO / "docs" / "multistep" / "figures"

BETA0 = 0.464      # pilot: immediate-hop weight, logit per segment
GAMMA = 0.179      # pilot: beta1 / beta0
SEGMENTS = [9, 13, 17, 22, 26, 30]
GROWTH = [2, 3, 6]
DRAWS = 6000


def paths(levels):
    out = []

    def rec(k, x, acc):
        if k == len(levels) - 1:
            out.append(acc + [x])
            return
        for h in reachable_holes(levels[k + 1], x):
            rec(k + 1, h, acc + [x])

    for x in levels[0]:
        rec(0, x, [])
    return out


def softmax(u):
    u = np.asarray(u, float)
    u = u - u.max()
    e = np.exp(u)
    return e / e.sum()


def utility(path, gamma, depth=None):
    c = [abs(b - a) for a, b in zip(path, path[1:])]
    if depth is not None:
        c = c[:depth] + [0] * (len(c) - depth)
    return -sum(BETA0 * gamma ** k * ck for k, ck in enumerate(c))


def sample_level(rng, S, parents, max_grow):
    lo, hi = min(parents), max(parents)
    cand = [(a, b) for a in range(0, lo) for b in range(hi + 1, S)
            if 1 <= b - a <= (hi - lo) + max_grow]
    if not cand:
        return None
    return list(cand[rng.integers(len(cand))])


def sample_trial(rng, S, max_grow):
    entry = int(rng.integers(1, S - 1))
    l1 = sample_level(rng, S, [entry], max_grow)
    if l1 is None:
        return None
    l2 = sample_level(rng, S, l1, max_grow)
    if l2 is None:
        return None
    l3 = sample_level(rng, S, l2, max_grow)
    if l3 is None:
        return None
    goal = int(rng.integers(0, S))
    return [[entry], list(l1), list(l2), list(l3), [goal]]


def evaluate(S, max_grow, seed):
    rng = np.random.default_rng(seed)
    tau = (1638.0 / S) / 921.6 * 1000.0
    built = 0
    n_paths, dp, dp_depth, eq = [], [], [], 0
    for _ in range(DRAWS):
        levels = sample_trial(rng, S, max_grow)
        if levels is None:
            continue
        P = paths(levels)
        if len(P) < 2:
            continue
        built += 1
        n_paths.append(len(P))
        lens = [sum(abs(b - a) for a, b in zip(p, p[1:])) for p in P]
        eq += int(any(abs(lens[i] - lens[j]) < 1e-9
                      for i in range(len(P)) for j in range(i + 1, len(P))))
        p_my = softmax([utility(p, 0.0) for p in P])
        p_sh = softmax([utility(p, GAMMA) for p in P])
        p_d2 = softmax([utility(p, GAMMA, depth=2) for p in P])
        dp.append(np.abs(p_my - p_sh).max())
        dp_depth.append(np.abs(p_sh - p_d2).max())
    dp = np.array(dp)
    dp_depth = np.array(dp_depth)
    return dict(
        segments=S, max_growth=max_grow, seg_ms=tau,
        builds=int(built), build_rate=built / DRAWS,
        median_paths=float(np.median(n_paths)) if n_paths else np.nan,
        equal_length_share=eq / built if built else np.nan,
        dp_median=float(np.median(dp)) if built else np.nan,
        dp_p99=float(np.percentile(dp, 99)) if built else np.nan,
        dp_max=float(dp.max()) if built else np.nan,
        dp_depth_p99=float(np.percentile(dp_depth, 99)) if built else np.nan,
    )


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    rows = []
    for S in SEGMENTS:
        for g in GROWTH:
            rows.append(evaluate(S, g, seed=1000 + S * 10 + g))
            print(f"S={S:2d} growth<={g}: done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "segment_optimization.csv", index=False)
    plot(df)
    print(df.round(3).to_string(index=False))
    print("wrote", TAB / "segment_optimization.csv")


def plot(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    cols = {2: "#c0392b", 3: "#e67e22", 6: "#1e8449"}
    for g, sub in df.groupby("max_growth"):
        sub = sub.sort_values("segments")
        axes[0].plot(sub.segments, 100 * sub.build_rate, "o-", ms=3,
                     color=cols[g], label=f"growth <={g}")
        axes[1].plot(sub.segments, sub.dp_p99, "o-", ms=3, color=cols[g])
        axes[2].plot(sub.segments, sub.equal_length_share, "o-", ms=3,
                     color=cols[g])
    axes[0].set_ylabel("% of configurations buildable")
    axes[1].set_ylabel("p99 |ΔP(myopic, shallow)|")
    axes[2].set_ylabel("share with an equal-length pair")
    for ax in axes:
        ax.axvline(17, color="0.6", ls=":", lw=0.9)
        ax.set_xlabel("segments S")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].set_title("discriminability", fontsize=9)
    axes[2].set_title("matched-length supply", fontsize=9)
    axes[0].set_title("feasibility", fontsize=9)
    fig.suptitle("S does not change discriminability; span growth does",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig_segment_optimization.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
