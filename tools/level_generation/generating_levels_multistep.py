# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format: .py
#     jupytext_version: 1.19.4
#   kernelspec:
#     display_name: python
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Multi-step level generator
#
# Emits **one 4-6 level trial per block** for the `1-2-2-...-1` design. The
# engine plays a block as a flat list of levels. The ball lands on a platform
# and **rolls along it to the gap it is aiming for**, so the induced graph is
#
#     state  = (level, hole segment)
#     edge   = every hole at level k+1 (complete bipartite between levels)
#     cost   = |hole_{k+1} - hole_k| segments of travel
#
# There is **no ballistic reach limit**: the ball covers the platform at
# constant speed, so the reachable set is the whole level and the path set is
# the full Cartesian product of the hole options at each level. A level can be
# a **choice** (2-3 holes), a **forced** probe (1 hole, placed at the far edge
# to maximise its downstream cost), a **branch** (two clusters, four holes), or
# the **goal**.
#
# Templates:
#   C3   1-2-2-2-1     three binary decisions
#   CFC  1-2-1-2-1     decision, forced probe, decision
#   CCF  1-2-2-1-1     two decisions, then a forced commit
#   C4   1-2-2-2-2-1   four binary decisions
#
# Outputs
#   data/generated_levels/multistep_<template>_S<segments>.json   blocks
#   data/generated_levels/multistep_<template>_S<segments>_meta.csv
#
# Run
#   .venv-analysis/bin/python tools/level_generation/generating_levels_multistep.py \
#       --segments 13 --template CFC --n 500 --planning-ms 2000

# %%
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "data" / "generated_levels"

LEVEL_WIDTH = 1638.0     # px (0.8 * 2048 canvas)
# The ball rolls along the platform to the gap it is aiming for. A hop of
# `d` segments therefore costs d * (LEVEL_WIDTH / S) / v seconds of travel,
# and every hole on level k+1 is reachable from every hole on level k.
DECISION_SPAN = 2        # segments between the two options at a choice level

TEMPLATES = {
    "C3": ["entry", "choice", "choice", "choice", "goal"],
    "CFC": ["entry", "choice", "forced", "choice", "goal"],
    "CCF": ["entry", "choice", "choice", "forced", "goal"],
    "C4": ["entry", "choice", "choice", "choice", "choice", "goal"],
    "DIV": ["entry", "choice", "branch", "merge", "goal"],
}


def reach_segments(n_segments):
    """Full level width, in segments.

    The ball lands on a platform and rolls along it to the gap it is aiming
    for, so every hole on the next level is reachable from every hole on the
    current one. Reach is the whole level; there is no ballistic limit.
    """
    return float(n_segments - 1)


# %% ------------------------------------------------------------ geometry
def reachable_holes(holes, x=None, R=None):
    """Gaps the ball can fall through from position ``x``.

    The ball rolls along the platform and drops into the **first gap it
    reaches**, so it cannot pass over a nearer gap to reach a farther one.
    From ``x`` the legal successors are therefore: ``x`` itself if that is a
    gap (a vertical drop), the nearest gap to the left, and the nearest gap to
    the right — at most three, usually two.

    ``R`` is accepted for call-site compatibility and ignored.
    """
    h = sorted(holes)
    if x is None:
        return h
    out = set()
    if x in h:
        out.add(x)
    left = [v for v in h if v < x]
    right = [v for v in h if v > x]
    if left:
        out.add(left[-1])
    if right:
        out.add(right[0])
    return sorted(out)


def place_choice(parents, rng, S, d=DECISION_SPAN, max_growth=2):
    """Two holes straddling the parents.

    A hole is only reachable if it is the nearest gap in that direction, so
    for **every** parent to see both holes, they must lie outside the parent
    span. That forces the span to grow: ``d > max(parents) - min(parents)``.

    ``max_growth`` caps how much the span may grow beyond the parent span.
    Growth 2 keeps the pair centred (no local cost conflict); larger values
    leave slack, which is spent on an offset of the pair from the midpoint.
    The offset is what creates a first-hop cost difference between the options.
    """
    lo, hi = min(parents), max(parents)
    width = hi - lo
    g = int(rng.integers(2, max_growth + 1)) if max_growth > 2 else 2
    d = max(int(d), width + g)
    slack = max(0, d - width - 1)
    c = 0.5 * (lo + hi) + rng.uniform(-slack / 2.0, slack / 2.0)
    a = int(round(c - d / 2.0))
    b = a + d
    if a >= lo:                     # enforce the straddle
        a, b = lo - 1, lo - 1 + d
    if b <= hi:
        b, a = hi + 1, hi + 1 - d
    if a < 0 or b >= S or a >= b:
        return None
    return [a, b]


def place_forced(parents, rng, S, edge=True):
    """One hole, reachable from every parent (a single gap always is).

    ``edge`` puts it outside the parent span, so the branches that lead to it
    differ in travel cost.
    """
    lo, hi = min(parents), max(parents)
    c = 0.5 * (lo + hi)
    if edge:
        left = max(0.0, lo - 1.0)
        right = min(S - 1.0, hi + 1.0)
        wl, wr = left, (S - 1.0) - right
        go_left = rng.random() < 0.5
        if wl <= 0 or (wr > 0 and not go_left):
            v = rng.uniform(right, S - 1.0) if wr > 0 else c
        else:
            v = rng.uniform(0.0, left)
    else:
        v = c + rng.uniform(-1.0, 1.0)
    return [int(np.clip(round(v), 0, S - 1))]


def place_merge(parents, rng, S, max_growth=2):
    """Two holes straddling the parents (the merge is not reachable otherwise)."""
    return place_choice(parents, rng, S, DECISION_SPAN, max_growth)


def place_branch(parents, rng, S):
    """Four holes: two just outside each end of the parent span.

    The ball still reaches only the nearest gap in each direction, so a parent
    sees two of the four; the extra holes widen the level rather than adding
    reachable options.
    """
    lo, hi = min(parents), max(parents)
    holes = sorted({lo - 2, lo - 1, hi + 1, hi + 2})
    holes = [h for h in holes if 0 <= h < S]
    return holes if len(holes) >= 2 else None


# %% ------------------------------------------------------------ graph
def build_graph(levels, R):
    nodes = [(k, h) for k, hs in enumerate(levels) for h in hs]
    edges = {}
    for k in range(len(levels) - 1):
        for p in levels[k]:
            for h in reachable_holes(levels[k + 1], p, R):
                edges[((k, p), (k + 1, h))] = abs(h - p)
    return nodes, edges


def cost_to_go(levels, R):
    """Minimum horizontal cost from every node to the last level (segments)."""
    K = len(levels)
    V = {(K - 1, h): 0.0 for h in levels[-1]}
    for k in range(K - 2, -1, -1):
        for p in levels[k]:
            nxt = reachable_holes(levels[k + 1], p, R)
            V[(k, p)] = (min(abs(h - p) + V[(k + 1, h)] for h in nxt)
                         if nxt else np.inf)
    return V


def successor_values(levels, R, gamma=0.9):
    """SR value V = (I - gamma*T)^-1 c on the induced graph."""
    K = len(levels)
    nodes = [(k, h) for k, hs in enumerate(levels) for h in hs]
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    T = np.zeros((n, n))
    c = np.zeros(n)
    for k in range(K - 1):
        for p in levels[k]:
            nxt = reachable_holes(levels[k + 1], p, R)
            if nxt:
                for h in nxt:
                    T[idx[(k, p)], idx[(k + 1, h)]] = 1.0 / len(nxt)
                c[idx[(k, p)]] = np.mean([abs(h - p) for h in nxt])
            else:
                T[idx[(k, p)], idx[(k, p)]] = 1.0
    for h in levels[-1]:
        T[idx[(K - 1, h)], idx[(K - 1, h)]] = 1.0
    M = np.linalg.inv(np.eye(n) - gamma * T)
    V = M @ c
    return {node: float(V[idx[node]]) for node in nodes}


def n_paths(levels, R=None):
    """Number of root-to-goal paths under the nearest-gap transition rule."""
    n = 0

    def rec(k, x):
        nonlocal n
        if k == len(levels) - 1:
            n += 1
            return
        for h in reachable_holes(levels[k + 1], x):
            rec(k + 1, h)

    for x in levels[0]:
        rec(0, x)
    return n


# %% ------------------------------------------------------------ trials
def sample_trial(S, R=None, template="C3", rng=None, branch_prob=0.0,
                 decision_span=DECISION_SPAN, max_growth=2):
    """One trial. ``R`` is accepted for call-site compatibility and ignored:
    the ball can reach every hole, so there is no reach budget to satisfy."""
    kinds = TEMPLATES[template]
    levels = []
    parents = None
    for kind in kinds:
        if kind == "entry":
            x = int(rng.integers(1, S - 1))
            levels.append([x])
            parents = [x]
            continue

        if kind == "goal":
            hs = place_forced(parents, rng, S, edge=False)
        elif kind == "forced":
            hs = place_forced(parents, rng, S, edge=True)
        elif kind == "branch":
            hs = place_branch(parents, rng, S)
        elif kind == "merge":
            hs = place_merge(parents, rng, S, max_growth)
        else:
            if rng.random() < branch_prob:
                hs = place_branch(parents, rng, S)
            else:
                hs = place_choice(parents, rng, S, decision_span,
                                  max_growth)
        if hs is None:
            return None
        levels.append(hs)
        parents = hs

    if any(len(lv) == 0 for lv in levels):
        return None
    return levels


def trial_features(levels, R):
    V = cost_to_go(levels, R)
    first = levels[1]
    vals = [V[(1, h)] for h in first if np.isfinite(V[(1, h)])]
    spread = float(max(vals) - min(vals)) if len(vals) > 1 else 0.0
    return dict(n_levels=len(levels), n_paths=int(n_paths(levels, R)),
                decision_width=len(first), cost_spread=spread,
                forced_after_first=int(len(levels) > 2 and len(levels[2]) == 1))


def to_block(levels, planning_ms):
    return {"params": {"startCameraMode": 1,
                       "planningPeriodMs": int(planning_ms)},
            "levels": [list(map(int, lv)) for lv in levels]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", type=int, default=17)
    ap.add_argument("--template", default="CFC", choices=list(TEMPLATES))
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--planning-ms", type=int, default=0)
    ap.add_argument("--branch-prob", type=float, default=0.0)
    ap.add_argument("--decision-span", type=int, default=DECISION_SPAN)
    ap.add_argument("--max-growth", type=int, default=2,
                    help="max span growth per level; 2 = centred pair, "
                         "6 = room for a first-hop cost conflict")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    R = reach_segments(args.segments)
    blocks, meta, seen = [], [], set()
    attempts = 0
    while len(blocks) < args.n and attempts < args.n * 80:
        attempts += 1
        lv = sample_trial(args.segments, R, args.template, rng,
                          args.branch_prob, args.decision_span,
                          args.max_growth)
        if lv is None:
            continue
        key = json.dumps(lv)
        if key in seen:
            continue
        seen.add(key)
        feat = trial_features(lv, R)
        feat.update(trial_id=len(blocks), template=args.template,
                    segments=args.segments, decision_span=args.decision_span,
                    max_growth=args.max_growth,
                    planning_ms=args.planning_ms)
        meta.append(feat)
        blocks.append(to_block(lv, args.planning_ms))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{args.template}_S{args.segments}"
    out_json = OUT_DIR / f"multistep_{tag}.json"
    out_meta = OUT_DIR / f"multistep_{tag}_meta.csv"
    out_json.write_text(json.dumps(blocks, indent=1), encoding="utf-8")
    df = pd.DataFrame(meta)
    df.to_csv(out_meta, index=False)

    print(f"segments={args.segments}  template={args.template}  "
          f"decision span={args.decision_span}  max growth={args.max_growth}")
    print(f"wrote {len(blocks)} blocks -> {out_json.relative_to(REPO)}")
    print(df[["n_paths", "decision_width", "cost_spread"]]
          .describe().round(2).to_string())
    print("failed attempts:", attempts - len(blocks))


if __name__ == "__main__":
    main()
