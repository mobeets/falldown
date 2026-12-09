"""The four Delta2 x decoy design cells, as concrete trials.

The ball falls into the first gap it reaches, so a path is only legal if each
hop is the nearest gap in that direction. Each trial keeps the same target
(7-3-0-1-0, first hole 3, 9 segments) and has 5 legal paths; only the
alternative set changes.

Outputs
  docs/multistep/figures/fig_design_cells.png
  data/generated_levels/multistep_design_cells.json

Run:
  .venv-analysis/bin/python tools/design/make_choice_set_trials.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "level_generation"))
from generating_levels_multistep import (  # noqa: E402
    LEVEL_WIDTH, reachable_holes,
)

FIG = REPO / "docs" / "multistep" / "figures"
OUT = REPO / "data" / "generated_levels" / "multistep_design_cells.json"
S = 13
MS = (LEVEL_WIDTH / S) / 921.6 * 1000.0

TRIALS = {
    "small d2, no decoy": [[7], [3, 10], [0, 4], [1, 4], [0]],
    "small d2, decoy": [[7], [3, 10], [0, 4], [1, 7], [0]],
    "large d2, no decoy": [[7], [3, 10], [0, 6], [1, 6], [0]],
    "large d2, decoy": [[7], [3, 10], [0, 6], [1, 7], [0]],
}

C = {"target": "#1e8449", "same_first": "#e67e22", "other": "#2471a3",
     "hole": "#34495e", "ink": "#2c3e50", "grid": "0.93"}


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


def cell_stats(paths):
    lens = [plen(p) for p in paths]
    order = sorted(range(len(paths)), key=lambda i: (lens[i], i))
    t = order[0]
    d2 = lens[order[1]] - lens[t]
    decoy = any(paths[j][1] == paths[t][1] and lens[j] >= lens[t] + 6
                for j in range(len(paths)) if j != t)
    return t, lens, d2, decoy


def draw(ax, levels, title):
    ax.set_xlim(-0.8, S - 0.2)
    ax.set_ylim(len(levels) - 0.5, -0.9)
    ax.set_xticks(range(S))
    ax.set_yticks(range(len(levels)))
    ax.set_yticklabels([f"L{i}" for i in range(len(levels))])
    ax.tick_params(labelsize=6)
    ax.grid(axis="x", color=C["grid"], lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for lv, holes in enumerate(levels):
        for h in holes:
            ax.scatter([h], [lv], s=90, color=C["hole"], zorder=4)

    paths = all_paths(levels)
    t, lens, d2, decoy = cell_stats(paths)
    for j, p in enumerate(paths):
        pts = [(p[0], 0)] + [(h, k + 1) for k, h in enumerate(p[1:])]
        if j == t:
            col, lw, z = C["target"], 2.6, 5
        elif p[1] == paths[t][1]:
            col, lw, z = C["same_first"], 1.5, 3
        else:
            col, lw, z = C["other"], 1.2, 2
        ax.plot([q[0] for q in pts], [q[1] for q in pts], color=col,
                lw=lw, alpha=0.8, zorder=z)

    ax.set_title(title, fontsize=8.5, loc="left", color=C["ink"])
    ax.text(0.0, -0.34,
            f"target {lens[t]} seg, first hole {paths[t][1]}\n"
            f"Delta2 = {d2}   decoy = {'yes' if decoy else 'no'}\n"
            f"lengths: {sorted(lens)}",
            transform=ax.transAxes, fontsize=6.8, color=C["ink"],
            va="top")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    blocks = [{"params": {"startCameraMode": 1, "planningPeriodMs": 0},
               "levels": lv} for lv in TRIALS.values()]
    OUT.write_text(json.dumps(blocks, indent=1), encoding="utf-8")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (name, lv) in zip(axes.ravel(), TRIALS.items()):
        draw(ax, lv, name)
    ax = axes[0, 0]
    ax.plot([], [], color=C["target"], lw=2.6, label="target (best)")
    ax.plot([], [], color=C["same_first"], lw=1.5,
            label="same first hole (decoy candidate)")
    ax.plot([], [], color=C["other"], lw=1.2, label="other first hole")
    fig.legend(loc="lower center", ncol=3, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Delta2 x decoy design cells: target fixed, alternatives varied",
                 fontsize=11, color=C["ink"])
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(FIG / "fig_design_cells.png", dpi=180)
    plt.close(fig)
    print("wrote", FIG / "fig_design_cells.png")
    print("wrote", OUT)
    for name, lv in TRIALS.items():
        paths = all_paths(lv)
        t, lens, d2, decoy = cell_stats(paths)
        print(f"{name:20s} target {lens[t]:2d}  d2 {d2}  decoy {int(decoy)}  "
              f"lengths {sorted(lens)}")


if __name__ == "__main__":
    main()
