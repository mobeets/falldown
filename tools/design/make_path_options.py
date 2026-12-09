"""Enumerate every path through a C3 trial and show the path-level analysis.

The ball falls into the first gap it meets, so a hop is only legal if it is
the nearest gap in that direction. T1 has 5 legal paths, lengths 10-20
segments (1,367-2,734 ms of travel).

Outputs
  docs/multistep/figures/fig_path_options.png

Run:
  .venv-analysis/bin/python tools/design/make_path_options.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "level_generation"))
from generating_levels_multistep import (  # noqa: E402
    LEVEL_WIDTH, cost_to_go, reachable_holes,
)

FIG = REPO / "docs" / "multistep" / "figures"
S = 13
MS = (LEVEL_WIDTH / S) / 921.6 * 1000
MAZE = [[7], [3, 10], [1, 8], [4, 12], [5]]

C = {"hole": "#34495e", "ink": "#2c3e50", "muted": "#7f8c8d",
     "grid": "0.93", "cheap": "#1e8449", "dear": "#c0392b"}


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


def path_len(p):
    return sum(abs(b - a) for a, b in zip(p, p[1:]))


def draw_maze(ax):
    ax.set_xlim(-0.8, S - 0.2)
    ax.set_ylim(len(MAZE) - 0.5, -0.9)
    ax.set_xticks(range(S))
    ax.set_yticks(range(len(MAZE)))
    ax.set_yticklabels([f"L{i}" for i in range(len(MAZE))])
    ax.tick_params(labelsize=7)
    ax.set_xlabel("segment index", fontsize=8)
    ax.grid(axis="x", color=C["grid"], lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for lv, holes in enumerate(MAZE):
        for h in holes:
            ax.scatter([h], [lv], s=150, color=C["hole"], zorder=4)
            ax.text(h, lv - 0.30, str(h), ha="center", fontsize=6.5,
                    color="white")


def main():
    paths = all_paths(MAZE)
    paths.sort(key=lambda p: (path_len(p), p))
    colors = plt.cm.tab10(np.linspace(0, 1, len(paths)))

    fig = plt.figure(figsize=(13, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[1, 1])
    ax = fig.add_subplot(gs[:, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 1])

    draw_maze(ax)
    for i, (p, col) in enumerate(zip(paths, colors), start=1):
        pts = [(p[0], 0)] + [(h, k + 1) for k, h in enumerate(p[1:])]
        xs = [q[0] for q in pts]
        ys = [q[1] for q in pts]
        ax.plot(xs, ys, color=col, lw=2.2 if i == 1 else 1.4,
                alpha=0.95 if i == 1 else 0.65, zorder=2,
                label=f"P{i:02d}  {path_len(p)} seg  {path_len(p)*MS:.0f} ms")
    ax.legend(fontsize=6.4, frameon=False, loc="lower left", ncol=2,
              title="path   len     time", title_fontsize=6.8)
    ax.set_title("C3: every possible path is a separate option",
                 fontsize=10, loc="left", color=C["ink"])

    # path cost bars
    idx = np.arange(len(paths))
    lens = np.array([path_len(p) for p in paths])
    ax2.barh(idx, lens * MS, color=colors, alpha=0.85)
    ax2.set_yticks(idx)
    ax2.set_yticklabels([f"P{i:02d}" for i in range(1, len(paths) + 1)],
                        fontsize=7)
    ax2.invert_yaxis()
    ax2.set_xlabel("path length (ms of travel)", fontsize=8)
    ax2.set_title("Path-level dataset", fontsize=9.5, loc="left",
                  color=C["ink"])
    for i, v in enumerate(lens * MS):
        ax2.text(v + 8, i, f"{v:.0f}", va="center", fontsize=6.5,
                 color=C["ink"])
    ax2.grid(axis="x", alpha=0.25)

    # analysis recipe
    ax3.axis("off")
    ax3.set_title("How we analyse it", fontsize=9.5, loc="left",
                  color=C["ink"])
    steps = [
        f"1. Enumerate paths P01..P{len(paths):02d} from the induced graph",
        "2. Features per path: length (ms), depth, SR value",
        "3. Choice = softmax over paths:",
        "     P(P_p) = exp(β·V_p) / Σ_q exp(β·V_q)",
        "4. Equivalent: sequential logit at each node",
        "     (Markov factorisation of the same likelihood)",
        "5. β on length tests H1/H6/H9; β by depth tests H2",
    ]
    for i, s in enumerate(steps):
        ax3.text(0.0, 0.96 - 0.115 * i, s, fontsize=7.3, color=C["ink"],
                 transform=ax3.transAxes, va="top",
                 family="monospace" if s.startswith("     P") else None)
    ax3.add_patch(FancyBboxPatch((0.0, 0.0), 0.98, 0.10,
                                 boxstyle="round,pad=0.015",
                                 transform=ax3.transAxes, fc="#f4f6f7",
                                 ec="0.8", lw=0.6))
    ax3.text(0.02, 0.05,
             "Each trial: one row per path; the chosen path is the outcome.",
             fontsize=7.0, color="0.3", transform=ax3.transAxes, va="center")

    fig.suptitle("From paths to a choice model (S=13, first-gap rule)",
                 fontsize=11, color=C["ink"])
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = FIG / "fig_path_options.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("wrote", out)
    for i, p in enumerate(paths, start=1):
        print(f"P{i:02d}", p, "len", path_len(p), "ms", round(path_len(p) * MS))


if __name__ == "__main__":
    main()
