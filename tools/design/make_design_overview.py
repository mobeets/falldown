"""Generate the schematic for docs/multistep/multistep_design.md.

Panels
  A  the ball lands on the platform and rolls to the gap it chooses, so every
     hole on the next level is reachable; cost is the travelled distance
  B  example CFC maze (1-2-1-2-1) at S=13 with a forced probe
  C  successor matrix for that maze (gamma = 0.9)
  D  the conditional-choice analysis chain

Run:
  .venv-analysis/bin/python tools/design/make_design_overview.py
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
    LEVEL_WIDTH, cost_to_go, reachable_holes, successor_values,
)

OUT = REPO / "docs" / "multistep" / "figures" / "multistep_design_overview.png"

S = 13
SEG_MS = (LEVEL_WIDTH / S) / 921.6 * 1000.0
MAZE = [[8], [8, 10], [8], [7, 9], [9]]   # a real CFC trial at S=13

C = {"short": "#2a9d8f", "dead": "#c0392b", "hole": "#34495e",
     "band": "#bdc3c7", "ink": "#2c3e50", "muted": "#7f8c8d"}


def panel_a(ax):
    ax.set_xlim(-0.8, S - 0.2)
    ax.set_ylim(1.55, -0.6)
    ax.set_xticks(range(S))
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["level k", "level k+1"], fontsize=8)
    ax.tick_params(labelsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="x", color="0.93", lw=0.6)
    ax.set_axisbelow(True)

    x0 = 5.0
    holes = [2, 4, 8]
    ax.scatter([x0], [0], s=130, color=C["hole"], zorder=4)
    ax.annotate("ball at x = 5", (x0, 0), xytext=(x0 - 1.6, -0.42),
                fontsize=7.5, color=C["ink"])
    for h in holes:
        ax.scatter([h], [1], s=110, color=C["hole"], zorder=3)
        ax.text(h, 1.28, str(h), ha="center", fontsize=7, color=C["ink"])
    # nearest gap left (4) and right (8) are the only reachable ones
    for h, col, lab in [(4, C["short"], "nearest left\n1 segment, 137 ms"),
                        (8, C["dead"], "nearest right\n3 segments, 410 ms")]:
        ax.annotate("", (h, 1), (x0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8,
                                    shrinkA=7, shrinkB=7))
    ax.annotate("2 is unreachable:\nthe ball falls into 4 first",
                (2, 1), xytext=(0.0, 0.55), fontsize=7.2, color=C["muted"],
                arrowprops=dict(arrowstyle="-|>", color=C["muted"], lw=0.8,
                                ls=":", shrinkA=7, shrinkB=7))
    ax.annotate("the ball drops into the first gap it meets",
                (0.0, 1.45), fontsize=7.6, color=C["ink"])
    ax.set_title("A  First gap wins: no rolling over a hole",
                 fontsize=9.5, loc="left", color=C["ink"])


def panel_b(ax):
    ax.set_xlim(-0.8, S - 0.2)
    ax.set_ylim(len(MAZE) - 0.4, -0.6)
    ax.set_xticks(range(S))
    ax.set_yticks(range(len(MAZE)))
    ax.set_yticklabels([f"L{i}" for i in range(len(MAZE))])
    ax.tick_params(labelsize=7)
    ax.set_xlabel("segment index", fontsize=8)
    ax.grid(axis="x", color="0.92", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for lv, holes in enumerate(MAZE):
        for h in holes:
            ax.scatter([h], [lv], s=150, color=C["hole"], zorder=3)
            ax.text(h, lv - 0.30, str(h), ha="center", fontsize=6.5,
                    color="white")
    # path A: 8 -> 8 -> 8 -> 7 -> 9  (cheap)
    # path B: 8 -> 10 -> 8 -> 9 -> 9 (expensive)
    cheap = [(8, 0, 8, 1), (8, 1, 8, 2), (8, 2, 7, 3), (7, 3, 9, 4)]
    dear = [(8, 0, 10, 1), (10, 1, 8, 2), (8, 2, 9, 3), (9, 3, 9, 4)]
    for seg in (cheap, dear):
        col = C["short"] if seg is cheap else C["dead"]
        for x0, y0, x1, y1 in seg:
            ax.annotate("", (x1, y1), (x0, y0),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=2.0,
                                        shrinkA=8, shrinkB=8))
    ax.annotate("forced probe: 0 vs 2 segments (0 vs 273 ms)", (0.0, 4.45),
                fontsize=7.5, color=C["dead"])
    ax.set_title("B  Example CFC maze at S=13", fontsize=9.5, loc="left",
                 color=C["ink"])


def panel_c(ax):
    states = [(k, h) for k, hs in enumerate(MAZE) for h in hs]
    idx = {s: i for i, s in enumerate(states)}
    n = len(states)
    T = np.zeros((n, n))
    for k in range(len(MAZE) - 1):
        for p in MAZE[k]:
            nxt = reachable_holes(MAZE[k + 1], p)
            for h in nxt:
                T[idx[(k, p)], idx[(k + 1, h)]] = 1.0 / max(1, len(nxt))
    for h in MAZE[-1]:
        T[idx[(len(MAZE) - 1, h)], idx[(len(MAZE) - 1, h)]] = 1.0
    M = np.linalg.inv(np.eye(n) - 0.9 * T)
    im = ax.imshow(M, cmap="viridis", aspect="auto")
    labels = [f"{lv}:{h}" for lv, h in states]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_xlabel("future state", fontsize=8)
    ax.set_ylabel("current state (level:segment)", fontsize=8)
    ax.set_title("C  Successor matrix M = (I − γT)⁻¹, γ = 0.9", fontsize=9.5,
                 loc="left", color=C["ink"])
    ax.figure.colorbar(im, ax=ax, fraction=0.046,
                       pad=0.02).ax.tick_params(labelsize=6)


def panel_d(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    xs = [1.2, 5.0, 8.8]
    for i, x in enumerate(xs):
        ax.add_patch(FancyBboxPatch((x - 0.9, 4.1), 1.8, 1.0,
                                    boxstyle="round,pad=0.06",
                                    fc="#ecf0f1", ec=C["ink"], lw=1.0))
        ax.text(x, 4.6, f"choice $d_{i+1}$", ha="center", va="center",
                fontsize=9, color=C["ink"])
        if i:
            ax.annotate("", (x - 1.0, 4.6), (xs[i - 1] + 0.95, 4.6),
                        arrowprops=dict(arrowstyle="-|>", color=C["muted"],
                                        lw=1.0))
    chips = ["local options", "history", "downstream"]
    colors = ["#aed6f1", "#f9e79f", "#a9dfbf"]
    for x in xs:
        for j, (chip, col) in enumerate(zip(chips, colors)):
            ax.add_patch(FancyBboxPatch((x - 0.85, 2.0 - 0.55 * j), 1.7, 0.4,
                                        boxstyle="round,pad=0.03",
                                        fc=col, ec="none"))
            ax.text(x, 2.2 - 0.55 * j, chip, ha="center", va="center",
                    fontsize=7)
    ax.annotate("", (9.3, 1.0), (0.7, 1.0),
                arrowprops=dict(arrowstyle="-|>", color=C["ink"], lw=1.1))
    ax.text(5.0, 0.55, "held-out log-likelihood  →  PSI, depth slope",
            ha="center", fontsize=7.5, color=C["ink"])
    ax.set_title("D  Conditional-choice chain", fontsize=9.5, loc="left",
                 color=C["ink"])


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
    panel_a(axes[0, 0])
    panel_b(axes[0, 1])
    panel_c(axes[1, 0])
    panel_d(axes[1, 1])
    fig.suptitle(f"Multi-step design at S={S}: the ball falls into the first gap it meets",
                 fontsize=12, color=C["ink"])
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT, dpi=180)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
