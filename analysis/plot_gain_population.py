# %% [markdown]
# # Visual summary: population gain, phase preference, and why the ANOVA overstates tuning
#
# Figure 1: population gain and phase preference
#   A trial-gain distribution (positive/negative common mode)
#   B common-mode scatter: mean z per unit on low- vs high-gain trials
#   C per-unit phase-preference distribution (horizontal vs falling)
#   D phase preference vs baseline rate
#   E phase preference by region
#   F phase-specific gain (falling vs horizontal) per session
#   G trial gain vs mean speed
#   H condition-wise gain (conflict, height, side, strategy)
#
# Figure 2: why the ANOVA overstates motion tuning
#   A univariate vs multivariable unique % tuned
#   B effect-size ladder (univariate eta2, unique eta2, gain-residual dR2)
#   C within-trial cross-validated R2 by bin size
#   D condition ANOVA % tuned vs control features
#   E phase-specific gain difference per session
#
# Run:
#   .venv-analysis/bin/python analysis/plot_gain_population.py

# %%
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neural_common import get_run, out_dir
from neural_condition_geometry import build_features, load_run_arrays
from neural_kinematic_tuning import load_frames
from neural_duration_gain import unit_regions
from neural_phase_gain import phase_bins

RUNS = ["yfz_1", "yfz_2", "yga_1", "yga_2"]
COL = {"falling": "#9ecae1", "horizontal": "#fdae6b"}


def unit_table():
    rows = []
    for r in RUNS:
        F = build_features(r)
        idx = np.flatnonzero(F["keep"])
        R, meta = phase_bins(r, idx, window="full")
        S = np.sqrt(np.clip(R, 0, None))
        Z = (S - np.nanmean(S, 1, keepdims=True)) / (np.nanstd(S, 1, keepdims=True) + 1e-9)
        ph = meta.phase.to_numpy()
        mf, mh = ph == "falling", ph == "horizontal"
        # epoch gain loading (leave-one-out)
        E = np.sqrt(np.clip(F["rate_decision"][:, idx].T, 0, None))
        E = (E - E.mean(0)) / (E.std(0) + 1e-9)
        U = E.shape[1]
        loo = (E.sum(1, keepdims=True) - E) / (U - 1)
        regs = unit_regions(r)
        for u in range(R.shape[0]):
            pi = np.nanmean(Z[u, mh]) - np.nanmean(Z[u, mf])
            load = spearmanr(E[:, u], loo[:, u])[0]
            rows.append({"run": r, "unit": u, "region": regs[u],
                         "PI": pi, "loading": load,
                         "rate_f": np.nanmean(R[u, mf]),
                         "rate_h": np.nanmean(R[u, mh]),
                         "base": np.nanmean(R[u])})
    d = pd.DataFrame(rows)
    d["region"] = d.region.replace("", "unmapped")
    return d


def trial_table():
    rows = []
    for r in RUNS:
        F = build_features(r)
        idx = np.flatnonzero(F["keep"])
        E = np.sqrt(np.clip(F["rate_decision"][:, idx].T, 0, None))
        Z = (E - E.mean(0)) / (E.std(0) + 1e-9)
        gain = Z.mean(1)
        fr = load_frames(get_run(r).behavior_path)
        tt = pd.read_csv(out_dir(r) / "trial_table.csv")
        entry = tt.entry_time_ms.to_numpy()
        choice = tt.choice_time_ms.to_numpy()
        speed = []
        for t in idx:
            m = (fr["time"] >= entry[t] + 50) & (fr["time"] < min(entry[t] + 350, choice[t]))
            speed.append(np.nanmean(np.hypot(fr["ball_vx"][m], fr["ball_vy"][m]))
                         if m.sum() > 1 else np.nan)
        d = F["cond"].loc[idx, ["conflict", "height", "side", "strategy"]].copy()
        d["gain"] = gain
        d["speed"] = speed
        d["run"] = r
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def fig_population(units, trials):
    fig, ax = plt.subplots(4, 2, figsize=(11, 13))
    fig.suptitle(
        "Population gain = mean over units of z-scored sqrt firing rate. "
        "The phase comparison is falling vs horizontal movement (paired within trial).",
        fontsize=9.5, y=0.995)

    # ---- A: the two conditions being compared (pooled) -----------------
    pg = pd.read_csv(Path("analysis/neural_outputs/aggregate/phase_gain_trials.csv"))
    d = pg.dropna(subset=["gain_falling", "gain_horizontal"])
    diff = (d.gain_falling - d.gain_horizontal)
    vals = [d.gain_falling.mean(), d.gain_horizontal.mean()]
    errs = [d.gain_falling.std(ddof=1) / np.sqrt(len(d)),
            d.gain_horizontal.std(ddof=1) / np.sqrt(len(d))]
    ax[0, 0].bar(["falling", "horizontal"], vals, yerr=errs, capsize=4,
                 color=[COL["falling"], COL["horizontal"]], edgecolor="k", lw=0.6)
    ax[0, 0].axhline(0, color="k", lw=0.8)
    ax[0, 0].set_ylabel("population gain (z)")
    ax[0, 0].set_title(
        f"A  falling vs horizontal (paired, all trials)\n"
        f"Δ = {diff.mean():+.3f} z, d = {diff.mean()/diff.std(ddof=1):+.2f}",
        fontsize=9)
    ax[0, 0].text(0.02, 0.95,
                  "gain_t = (1/U) Σ_u z(√r_ut)\n"
                  "z per unit across trials/bins",
                  transform=ax[0, 0].transAxes, va="top", fontsize=7.5)

    # ---- B: same comparison per session --------------------------------
    xs = np.arange(len(RUNS))
    fmean, hmean, fsem, hsem = [], [], [], []
    for r in RUNS:
        dr = pg[(pg.run_id == r)].dropna(subset=["gain_falling", "gain_horizontal"])
        fmean.append(dr.gain_falling.mean())
        hmean.append(dr.gain_horizontal.mean())
        fsem.append(dr.gain_falling.std(ddof=1) / np.sqrt(len(dr)))
        hsem.append(dr.gain_horizontal.std(ddof=1) / np.sqrt(len(dr)))
    ax[0, 1].bar(xs - 0.2, fmean, 0.4, yerr=fsem, capsize=3, color=COL["falling"],
                 edgecolor="k", lw=0.5, label="falling")
    ax[0, 1].bar(xs + 0.2, hmean, 0.4, yerr=hsem, capsize=3, color=COL["horizontal"],
                 edgecolor="k", lw=0.5, label="horizontal")
    ax[0, 1].axhline(0, color="k", lw=0.8)
    ax[0, 1].set_xticks(xs)
    ax[0, 1].set_xticklabels(RUNS, fontsize=7)
    ax[0, 1].set_ylabel("gain (z)")
    ax[0, 1].set_title("B  falling vs horizontal, per session", fontsize=9)
    ax[0, 1].legend(fontsize=7)

    # ---- C: per-unit phase preference ---------------------------------
    ax[1, 0].hist(units.PI.dropna(), bins=50, color="#C44E52", edgecolor="white", lw=0.4)
    ax[1, 0].axvline(0, color="k", lw=0.8, ls="--")
    ax[1, 0].set_title(
        f"C  per-unit preference: z(horizontal) − z(falling)\n"
        f"{np.mean(units.PI>0)*100:.0f}% horizontal, median {units.PI.median():+.2f} z",
        fontsize=9)
    ax[1, 0].set_xlabel("z(horizontal) − z(falling)")
    ax[1, 0].set_ylabel("units")

    # ---- D: preference vs baseline ------------------------------------
    ok = np.isfinite(units.PI) & np.isfinite(units.base)
    ax[1, 1].scatter(units.base[ok], units.PI[ok], s=10, alpha=0.4, color="#4C72B0")
    rho = spearmanr(units.PI[ok], units.base[ok])[0]
    ax[1, 1].set_title(f"D  preference vs baseline rate: rho = {rho:+.2f}", fontsize=9)
    ax[1, 1].set_xlabel("baseline rate (Hz)")
    ax[1, 1].set_ylabel("phase preference (z)")

    # ---- E: regional ---------------------------------------------------
    regs = ["CA", "amygdala", "anterior_hippocampus", "hippocampal_body"]
    data = [units.loc[units.region == r, "PI"].dropna() for r in regs]
    ax[2, 0].boxplot(data, tick_labels=[r.replace("_", " ") for r in regs], showfliers=False)
    ax[2, 0].axhline(0, color="k", lw=0.8, ls="--")
    ax[2, 0].set_title("E  phase preference by region", fontsize=9)
    ax[2, 0].set_ylabel("phase preference (z)")
    ax[2, 0].tick_params(axis="x", labelsize=7, rotation=15)

    # ---- F: condition gain --------------------------------------------
    factors = [("conflict", ["low", "high"]), ("height", ["far", "near"]),
               ("side", ["L", "R"]), ("strategy", ["greedy", "planning"])]
    labels, vals, errs = [], [], []
    for fac, names in factors:
        sub = trials.dropna(subset=[fac])
        for lev, name in zip(sorted(sub[fac].unique()), names):
            v = sub.loc[sub[fac] == lev, "gain"]
            labels.append(f"{fac}\n{name}")
            vals.append(v.mean())
            errs.append(v.std(ddof=1) / np.sqrt(len(v)))
    ax[2, 1].bar(range(len(vals)), vals, yerr=errs, capsize=3, color="#4C72B0")
    ax[2, 1].axhline(0, color="k", lw=0.8)
    ax[2, 1].set_xticks(range(len(labels)))
    ax[2, 1].set_xticklabels(labels, fontsize=6)
    ax[2, 1].set_ylabel("gain (z)")
    ax[2, 1].set_title("F  trial gain by task condition (movement-mediated)", fontsize=9)

    # ---- G: gain vs speed ---------------------------------------------
    t = trials.dropna(subset=["gain", "speed"])
    ax[3, 0].scatter(t.speed, t.gain, s=6, alpha=0.25, color="#4C72B0")
    rho = spearmanr(t.gain, t.speed)[0]
    ax[3, 0].set_title(f"G  trial gain vs mean speed: rho = {rho:+.2f}", fontsize=9)
    ax[3, 0].set_xlabel("mean speed (a.u.)")
    ax[3, 0].set_ylabel("trial gain (z)")

    # ---- H: loading ----------------------------------------------------
    ax[3, 1].hist(units.loading.dropna(), bins=40, color="#8172B2",
                  edgecolor="white", lw=0.4)
    ax[3, 1].axvline(0, color="k", lw=0.8, ls="--")
    ax[3, 1].set_title(
        f"H  per-unit gain loading: median {units.loading.median():+.2f}, "
        f"{np.mean(units.loading>0)*100:.0f}% positive", fontsize=9)
    ax[3, 1].set_xlabel("rho(unit rate, leave-one-out gain)")
    ax[3, 1].set_ylabel("units")

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def fig_anova():
    kin = pd.read_csv(Path("analysis/neural_outputs/aggregate/kinematic_aggregate.csv")
                      if Path("analysis/neural_outputs/aggregate/kinematic_aggregate.csv").exists()
                      else Path("analysis/neural_outputs/aggregate/kinematic_summary.csv"))
    if "mean_pct_sig_fdr" not in kin.columns:
        kin = (kin.groupby(["model", "term"])
               .agg(mean_pct_sig_fdr=("pct_sig_fdr", "mean"),
                    mean_median_eta2=("median_eta2", "mean"))
               .reset_index())
    dis = pd.read_csv(Path("analysis/neural_outputs/aggregate/kinematic_disambiguation_aggregate.csv"))
    cv = pd.read_csv(Path("analysis/neural_outputs/aggregate/kinematic_disambiguation_bin_cv.csv"))
    an = pd.read_csv(Path("analysis/neural_outputs/aggregate/condition_anova_aggregate.csv"))
    pg = pd.read_csv(Path("analysis/neural_outputs/aggregate/phase_gain_summary.csv"))

    fig, ax = plt.subplots(2, 3, figsize=(13, 7.5))
    feats = ["speed", "vy", "path", "disp"]
    univ = [kin[(kin.model == "univariate") & (kin.term == f)]["mean_pct_sig_fdr"].mean() for f in feats]
    mult = [kin[(kin.model == "multivariate") & (kin.term == f)]["mean_pct_sig_fdr"].mean() for f in feats]
    x = np.arange(len(feats))
    ax[0, 0].bar(x - 0.2, univ, 0.4, color="#4C72B0", label="univariate")
    ax[0, 0].bar(x + 0.2, mult, 0.4, color="#55A868", label="unique (multivariable)")
    ax[0, 0].set_xticks(x)
    ax[0, 0].set_xticklabels(feats, fontsize=8)
    ax[0, 0].set_ylabel("% units FDR<.05")
    ax[0, 0].set_title("A  tuning collapses after collinearity control", fontsize=9)
    ax[0, 0].legend(fontsize=7)

    univ_eta = [kin[(kin.model == "univariate") & (kin.term == f)]["mean_median_eta2"].mean() for f in feats]
    mult_eta = [kin[(kin.model == "multivariate") & (kin.term == f)]["mean_median_eta2"].mean() for f in feats]
    res_eta = [dis[(dis.model == "gain_resid") & (dis.term == f)]["mean_median_eta2"].mean() for f in feats]
    ax[0, 1].bar(x - 0.25, univ_eta, 0.25, color="#4C72B0", label="univariate")
    ax[0, 1].bar(x, mult_eta, 0.25, color="#55A868", label="unique")
    ax[0, 1].bar(x + 0.25, res_eta, 0.25, color="#C44E52", label="gain-residual")
    ax[0, 1].set_xticks(x)
    ax[0, 1].set_xticklabels(feats, fontsize=8)
    ax[0, 1].set_ylabel("median η² (marginal) / ΔR² (incremental)")
    ax[0, 1].set_title("B  effect sizes: marginal vs incremental", fontsize=9)
    ax[0, 1].legend(fontsize=7)

    for r, g in cv.groupby("run_id"):
        ax[0, 2].plot(g.bin_ms, g.median_cv_r2, "-o", ms=3, label=r)
    ax[0, 2].axhline(0, color="k", lw=0.8, ls="--")
    ax[0, 2].set_xlabel("bin size (ms)")
    ax[0, 2].set_ylabel("within-trial CV R²")
    ax[0, 2].set_title("C  no instantaneous prediction", fontsize=9)
    ax[0, 2].legend(fontsize=6)

    # condition ANOVA: factors vs controls
    factors = [("M1", "conflict"), ("M1", "height"), ("M1", "side"),
               ("M2", "strategy"), ("M2", "strategy:side"),
               ("M1c", "baseline_z"), ("M1c", "speed_z")]
    labels, vals = [], []
    for model, term in factors:
        v = an[(an.model == model) & (an.term == term)]["mean_pct_sig_fdr"]
        labels.append(term.replace("_z", ""))
        vals.append(float(v.mean()) if len(v) else 0.0)
    ax[1, 0].bar(range(len(vals)), vals,
                 color=["#4C72B0"] * 5 + ["#55A868"] * 2)
    ax[1, 0].set_xticks(range(len(labels)))
    ax[1, 0].set_xticklabels(labels, fontsize=7, rotation=30, ha="right")
    ax[1, 0].set_ylabel("% units FDR<.05")
    ax[1, 0].set_title("D  condition ANOVA: ≤2% vs 50%/27% controls", fontsize=9)

    # phase-specific difference per session
    d = pg[(pg.analysis == "paired") & (pg.phase == "falling")]
    ax[1, 1].bar(range(len(d)), d["diff"], yerr=None, color="#9ecae1", edgecolor="k", lw=0.5)
    ax[1, 1].axhline(0, color="k", lw=0.8)
    ax[1, 1].set_xticks(range(len(d)))
    ax[1, 1].set_xticklabels(d.run_id, fontsize=7)
    ax[1, 1].set_ylabel("falling - horizontal gain (z)")
    ax[1, 1].set_title("E  phase difference (paired)", fontsize=9)

    # speed tuning fraction vs condition fraction
    ax[1, 2].axis("off")
    ax[1, 2].text(0.0, 1.0,
                  "Summary\n\n"
                  "• speed/vy/path univariate: 56–82% 'tuned'\n"
                  "• unique after collinearity: 0–2%\n"
                  "• gain-residual ΔR²: 1–3%\n"
                  "• within-trial CV R²: < 0\n"
                  "• condition ANOVA: ≤2% of units\n"
                  "• phase effect: −0.04 z, d = −0.31\n\n"
                  "→ movement modulation, not motion tuning",
                  va="top", fontsize=8.5, family="monospace")
    fig.tight_layout()
    return fig


def main():
    units = unit_table()
    trials = trial_table()
    units.to_csv(Path("analysis/neural_outputs/aggregate/unit_phase_preference.csv"), index=False)
    f1 = fig_population(units, trials)
    f2 = fig_anova()
    out = Path.home() / "Downloads"
    f1.savefig(out / "gain_population_summary.png", dpi=200, bbox_inches="tight")
    f2.savefig(out / "gain_anova_summary.png", dpi=200, bbox_inches="tight")
    rep = Path("analysis/neural_outputs/figures")
    f1.savefig(rep / "fig_gain_population_summary.png", dpi=200, bbox_inches="tight")
    f2.savefig(rep / "fig_gain_anova_summary.png", dpi=200, bbox_inches="tight")
    print("saved", out / "gain_population_summary.png")
    print("saved", out / "gain_anova_summary.png")


if __name__ == "__main__":
    main()
