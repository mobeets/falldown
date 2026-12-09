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
# # Matched multi-step trial families
#
# Builds the four geometrically matched C3 families used in
# `docs/multistep/multistep_design.md`, plus the variant pool used for the
# sample-size simulation.
#
#   T1 base          [[7],[3,10],[1,8],[4,12],[5]]   5 legal paths
#   T2 mirror        x -> 12 - x            (identical lengths and switches)
#   T3 goal-moved    same holes, goal 1     (same geometry, different cost)
#   T4 shifted       same family, shifted   (held-out topology)
#
# The ball drops into the first gap it reaches, so from a hole it can only
# reach the nearest gap to the left and the nearest to the right. A C3 trial
# therefore has at most 8 paths and typically 5.
#
# The variant pool is every +/-1 shift of T1 (and its mirror) that keeps 5
# paths and a length range >= 6 segments.
#
# Outputs
#   data/generated_levels/multistep_matched_trials.json
#   data/generated_levels/multistep_matched_trials.csv
#   data/generated_levels/multistep_paths.csv
#
# Run:
#   .venv-analysis/bin/python tools/design/make_matched_trials.py

# %%
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "level_generation"))
from generating_levels_multistep import reachable_holes  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "generated_levels"
S = 13

FAMILIES = {
    "T1_base": [[7], [3, 10], [1, 8], [4, 12], [5]],
    "T2_mirror": [[5], [9, 2], [11, 4], [8, 0], [7]],
    "T3_goal": [[7], [3, 10], [1, 8], [4, 12], [1]],
    "T4_shift": [[8], [4, 11], [2, 9], [5, 12], [6]],
}


def n_product(levels):
    n = 1
    for lv in levels:
        n *= len(lv)
    return n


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


def path_features(path):
    length = sum(abs(b - a) for a, b in zip(path, path[1:]))
    d = [b - a for a, b in zip(path, path[1:])]
    d = [x for x in d if x != 0]
    switches = sum(1 for a, b in zip(d, d[1:]) if (a > 0) != (b > 0))
    return length, switches


def trial_rows(trial_id, family, levels):
    paths = all_paths(levels)
    paths.sort(key=lambda p: (path_features(p)[0], p))
    rows = []
    for i, p in enumerate(paths, start=1):
        L, sw = path_features(p)
        rows.append(dict(trial_id=trial_id, family=family, path=f"P{i:02d}",
                         sequence="-".join(map(str, p)), length=L,
                         switches=sw, first_hole=p[1]))
    return rows, paths


def mirror(levels):
    return [[S - 1 - x for x in lv] for lv in levels]


def build_variant_pool():
    base = FAMILIES["T1_base"]
    pool, seen = [], set()
    for shifts in itertools.product([-1, 0, 1], repeat=len(base)):
        lv = []
        ok = True
        for level, sh in zip(base, shifts):
            h = [x + sh for x in level]
            if min(h) < 0 or max(h) > S - 1:
                ok = False
                break
            lv.append(h)
        if not ok:
            continue
        for cand in (lv, mirror(lv)):
            key = json.dumps(cand)
            if key in seen:
                continue
            paths = all_paths(cand)
            if len(paths) != 5:
                continue
            L = [path_features(p)[0] for p in paths]
            if max(L) - min(L) < 6 or len(set(L)) < 3:
                continue
            seen.add(key)
            pool.append(cand)
    return pool


def to_block(levels):
    return {"params": {"startCameraMode": 1, "planningPeriodMs": 0},
            "levels": [list(map(int, lv)) for lv in levels]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    meta, path_rows, blocks = [], [], []
    for name, levels in FAMILIES.items():
        rows, paths = trial_rows(len(blocks), name, levels)
        meta.append(dict(trial_id=len(blocks), family=name,
                         levels=json.dumps(levels), n_paths=len(paths),
                         lengths=json.dumps([r["length"] for r in rows]),
                         switches=json.dumps([r["switches"] for r in rows])))
        path_rows.extend(rows)
        blocks.append(to_block(levels))

    pool = build_variant_pool()
    pool_meta = []
    for i, levels in enumerate(pool):
        tid = len(blocks)
        rows, paths = trial_rows(tid, "pool", levels)
        meta.append(dict(trial_id=tid, family="pool",
                         levels=json.dumps(levels), n_paths=len(paths),
                         lengths=json.dumps([r["length"] for r in rows]),
                         switches=json.dumps([r["switches"] for r in rows])))
        blocks.append(to_block(levels))
        pool_meta.append(levels)

    (OUT / "multistep_matched_trials.json").write_text(
        json.dumps(blocks, indent=1), encoding="utf-8")
    pd.DataFrame(meta).to_csv(OUT / "multistep_matched_trials.csv", index=False)
    pd.DataFrame(path_rows).to_csv(OUT / "multistep_paths.csv", index=False)

    print(f"families: {len(FAMILIES)}  variant pool: {len(pool)}")
    print("family     paths  lengths                         switches")
    for m in meta[:4]:
        print(f"{m['family']:10s} {m['n_paths']:5d}  {m['lengths']:30s} {m['switches']}")
    print(f"wrote {OUT/'multistep_matched_trials.json'}")
    print(f"wrote {OUT/'multistep_matched_trials.csv'}")
    print(f"wrote {OUT/'multistep_paths.csv'}")


if __name__ == "__main__":
    main()
