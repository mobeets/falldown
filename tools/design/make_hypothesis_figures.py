"""Hypothesis-to-path-preference map.

Output
  docs/multistep/figures/fig_hypothesis_paths.png

Run:
  .venv-analysis/bin/python tools/design/make_hypothesis_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIG = Path(__file__).resolve().parents[2] / "docs" / "multistep" / "figures"
C = {"cheap": "#1e8449", "dear": "#c0392b", "ink": "#2c3e50"}

# id, name, path-space signature, supports if, against if
HYP = [
    ("H1", "depth decay", "preference for short paths grows with depth",
     "10-seg paths over 20/30-seg paths, gap larger at d=3",
     "same gap at all depths"),
    ("H2", "finite horizon", "preference vanishes beyond d=3",
     "no length effect when the difference is at d=4",
     "effect persists at d=4+"),
    ("H3", "probe within horizon", "forced-hole decoding falls with depth",
     "n/a (neural)", "n/a (neural)"),
    ("H4", "forced intermediate", "length effect shrinks after a forced level",
     "smaller 10-seg advantage after a forced node", "unchanged advantage"),
    ("H5", "history", "chosen path repeats the previous prefix",
     "same prefix as the previous trial", "independent of history"),
    ("H6", "merge anticipation", "few-switch paths preferred",
     "10-seg over 14/16-seg paths", "longer paths not avoided"),
    ("H7", "time not distance", "fall-time manipulation",
     "n/a (needs fall-time variation)", "n/a (needs fall-time variation)"),
    ("H8", "matched kinematics", "length effect survives matched kinematics",
     "same 10-seg preference", "preference vanishes"),
    ("H9", "SR beats heuristics", "choice follows SR value, not raw length",
     "SR ranking predicts the chosen path", "length alone predicts"),
    ("H10", "zero-shot", "same path ranking on held-out topologies",
     "transfer of the short-vs-long ranking", "no transfer"),
    ("H11", "experience", "path preference stable across deciles",
     "n/a (across-trial pattern)", "n/a (across-trial pattern)"),
    ("H12", "first encounter", "first trial = later trials",
     "n/a (first vs later)", "n/a (first vs later)"),
    ("H13", "SR RDM", "partial RSA SR > place/distance",
     "n/a (neural)", "n/a (neural)"),
    ("H14", "depth decode", "decoding > chance",
     "n/a (neural)", "n/a (neural)"),
    ("H15", "forced state encoded", "probe decoding > chance",
     "n/a (neural)", "n/a (neural)"),
    ("H16", "neural = behaviour horizon", "γ_neural ≈ γ_behaviour",
     "n/a (neural)", "n/a (neural)"),
    ("H17", "T improves quality", "short-path choice rises with T, saturates",
     "short-path share rises with T", "flat across T"),
    ("H18", "t* scales with complexity", "T × complexity interaction",
     "n/a (needs T)", "n/a (needs T)"),
    ("H19", "distractor interference", "distractor × depth < 0",
     "n/a (needs T)", "n/a (needs T)"),
    ("H20", "T changes temperature", "softmax β increases with T",
     "n/a (needs T)", "n/a (needs T)"),
    ("H21", "release latency flat", "RT after release independent of T",
     "n/a (needs T)", "n/a (needs T)"),
    ("H22", "full path pre-release", "sequence decoding > chance",
     "n/a (neural)", "n/a (neural)"),
    ("H23", "plan stabilises", "change-point < T",
     "n/a (neural)", "n/a (neural)"),
    ("H24", "depth increases with T", "decoded depth vs T > 0",
     "n/a (neural)", "n/a (neural)"),
    ("H25", "release > onset", "decoding release > onset",
     "n/a (neural)", "n/a (neural)"),
    ("H26", "stable subspace", "cross-T RSA r > 0.8",
     "n/a (neural)", "n/a (neural)"),
    ("H27", "T × complexity (neural)", "interaction ≠ 0",
     "n/a (neural)", "n/a (neural)"),
]


def main():
    n = len(HYP)
    fig, ax = plt.subplots(figsize=(13, 0.42 * n + 1.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(n + 0.6, -0.6)
    ax.axis("off")
    headers = ["hypothesis", "path-space signature", "supports if", "against if"]
    xs = [0.15, 2.55, 5.55, 8.0]
    for x, h in zip(xs, headers):
        ax.text(x, 0, h, fontsize=8.5, fontweight="bold", color=C["ink"],
                va="bottom")
    ax.plot([0, 10], [0.45, 0.45], color="0.6", lw=0.8)
    for i, (hid, name, sig, sup, against) in enumerate(HYP, start=1):
        y = i + 0.1
        if i % 2 == 0:
            ax.add_patch(FancyBboxPatch((0.05, y - 0.38), 9.9, 0.42,
                                        boxstyle="square,pad=0",
                                        fc="0.97", ec="none", zorder=0))
        ax.text(xs[0], y, f"{hid}  {name}", fontsize=7.4, va="center",
                color=C["ink"])
        ax.text(xs[1], y, sig, fontsize=7.0, va="center", color="0.25")
        scol = "0.45" if sup.startswith("n/a") else C["cheap"]
        acol = "0.45" if against.startswith("n/a") else C["dear"]
        ax.text(xs[2], y, sup, fontsize=7.0, va="center", color=scol)
        ax.text(xs[3], y, against, fontsize=7.0, va="center", color=acol)
    ax.set_title("What the chosen path would mean, by hypothesis",
                 fontsize=11, loc="left", color=C["ink"])
    fig.text(0.01, 0.005,
             "Green = the observed path preference would support the hypothesis; "
             "red = it would count against it; grey = the path alone cannot test it.",
             fontsize=7.5, color="0.35")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    out = FIG / "fig_hypothesis_paths.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
