# %% [markdown]
# # Visualising the movement gain: phase time series and population statistics
#
# Left: one representative trial (yfz_1, trial 365) with a clean falling ->
# horizontal transition. Top panel shows the ball's |vx| and |vy|; the next two
# panels show two units with opposite phase preferences; the bottom panel shows
# the raw population mean rate. Falling and horizontal phases are shaded.
#
# Right: population-level statistics. Top: gain in falling vs horizontal bins
# (paired within trial), per session. Bottom: trial-level gain vs mean speed,
# showing the gain-speed relationship.
#
# Run:
#   .venv-analysis/bin/python analysis/plot_gain_phases.py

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
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neural_common import get_run, out_dir
from neural_condition_geometry import build_features, load_run_arrays
from neural_kinematic_tuning import load_frames

RUN = "yfz_1"
TRIAL = 365
UNIT_A = 115          # falling-preferring in this trial
UNIT_B = 81           # horizontal-preferring
BIN_MS = 25
SMOOTH = 2            # 2 bins = 50 ms

COL = {"falling": "#9ecae1", "horizontal": "#fdae6b", "rising": "#d9d9d9"}


def trial_series(run, t):
    F = build_features(run)
    binned, bc, tt, _ = load_run_arrays(run)
    fr = load_frames(get_run(run).behavior_path)
    s = tt.trial_start_ms.iloc[t]
    e = tt.exit_time_ms.iloc[t]
    c = tt.choice_time_ms.iloc[t]

    S_all = np.sqrt(np.clip(binned, 0, None))
    mu = np.nanmean(S_all, axis=(1, 2))
    sd = np.nanstd(S_all, axis=(1, 2)) + 1e-9

    edges = np.arange(s, e, BIN_MS)
    rates, phases, kin, gains = [], [], [], []
    for a in edges:
        b = a + BIN_MS
        m = (bc >= a - c) & (bc < b - c)
        if not m.any():
            continue
        sub = binned[:, t, :][:, m]
        v = ~np.isnan(sub)
        cnt = np.where(v, sub, 0.0).sum(axis=1)
        dur = v.sum(axis=1) * 0.025
        r = np.divide(cnt, dur, out=np.full(cnt.shape, np.nan), where=dur > 0)
        fm = (fr["time"] >= a) & (fr["time"] < b)
        if fm.sum() < 1:
            continue
        vx = float(np.mean(np.abs(fr["ball_vx"][fm])))
        vy = float(np.mean(fr["ball_vy"][fm]))
        ph = "horizontal" if vx >= abs(vy) else ("falling" if vy > 0 else "rising")
        rates.append(r)
        phases.append(ph)
        kin.append((vx, abs(vy)))
        gains.append(float(np.nanmean((np.sqrt(np.clip(r, 0, None)) - mu) / sd)))
    R = np.array(rates).T
    x = (edges[: R.shape[1]] - s) / 1000.0
    return R, np.array(phases), np.array(kin), x, np.array(gains)


def shade(ax, x, phases):
    if len(phases) == 0:
        return
    start = 0
    for i in range(1, len(phases) + 1):
        if i == len(phases) or phases[i] != phases[start]:
            x0 = x[start] - BIN_MS / 2000
            x1 = x[i - 1] + BIN_MS / 2000 if i < len(phases) else x[-1] + BIN_MS / 2000
            ax.axvspan(x0, x1, color=COL[phases[start]], alpha=0.35, lw=0)
            start = i


def main():
    R, phases, kin, x, gain = trial_series(RUN, TRIAL)
    Rs = gaussian_filter1d(np.nan_to_num(R, nan=0.0), sigma=SMOOTH, axis=1)
    gs = gaussian_filter1d(np.nan_to_num(gain), sigma=SMOOTH)
    gs = gs - np.nanmean(gs)          # trial-centred for display

    fig = plt.figure(figsize=(13, 8))
    grid = fig.add_gridspec(3, 2, width_ratios=[1.6, 1.0], hspace=0.4, wspace=0.25)

    # ---- kinematics ----------------------------------------------------
    ax0 = fig.add_subplot(grid[0, 0])
    ax0.plot(x, kin[:, 0], color="#4C72B0", lw=1.4, label="|vx| horizontal")
    ax0.plot(x, kin[:, 1], color="#C44E52", lw=1.4, label="|vy| vertical")
    ax0.set_ylabel("ball speed\n(a.u.)", fontsize=8)
    h, l = ax0.get_legend_handles_labels()
    h += [Patch(color=COL["falling"], alpha=0.35), Patch(color=COL["horizontal"], alpha=0.35)]
    l += ["falling", "horizontal"]
    ax0.legend(h, l, fontsize=6, loc="upper right", ncol=2)
    ax0.set_title(f"{RUN}, trial {TRIAL}: falling -> horizontal transition", fontsize=9)
    ax0.tick_params(labelsize=7)
    shade(ax0, x, phases)

    # ---- two units -----------------------------------------------------
    for k, (u, lab) in enumerate([(UNIT_A, f"unit {UNIT_A} (falling-preferring)"),
                                  (UNIT_B, f"unit {UNIT_B} (horizontal-preferring)")], start=1):
        ax = fig.add_subplot(grid[k, 0])
        ax.plot(x, Rs[u], color="#333333", lw=1.2)
        fmean = np.nanmean(R[u, phases == "falling"])
        hmean = np.nanmean(R[u, phases == "horizontal"])
        ax.axhline(fmean, color=COL["falling"], lw=1.0, ls="--")
        ax.axhline(hmean, color=COL["horizontal"], lw=1.0, ls="--")
        ax.set_ylabel("rate (Hz)", fontsize=8)
        ax.set_title(f"{lab}: falling {fmean:.1f} Hz, horizontal {hmean:.1f} Hz", fontsize=8)
        ax.tick_params(labelsize=7)
        shade(ax, x, phases)

    # ---- population phase gain bars -----------------------------------
    trials = pd.read_csv(Path("analysis/neural_outputs/aggregate/phase_gain_trials.csv"))
    agg = []
    for r, g in trials.groupby("run_id"):
        g = g.dropna(subset=["gain_falling", "gain_horizontal"])
        agg.append({"run": r, "falling": g.gain_falling.mean(), "horizontal": g.gain_horizontal.mean(),
                    "sem_f": g.gain_falling.std(ddof=1) / np.sqrt(len(g)),
                    "sem_h": g.gain_horizontal.std(ddof=1) / np.sqrt(len(g)),
                    "n": len(g)})
    agg = pd.DataFrame(agg)
    axb = fig.add_subplot(grid[0:2, 1])
    xx = np.arange(len(agg))
    axb.bar(xx - 0.2, agg.falling, 0.4, yerr=agg.sem_f, capsize=3,
            color=COL["falling"], edgecolor="k", lw=0.5, label="falling")
    axb.bar(xx + 0.2, agg.horizontal, 0.4, yerr=agg.sem_h, capsize=3,
            color=COL["horizontal"], edgecolor="k", lw=0.5, label="horizontal")
    axb.set_xticks(xx)
    axb.set_xticklabels(agg.run, fontsize=7)
    axb.set_ylabel("population gain (z)", fontsize=8)
    axb.set_title("phase-specific gain (paired within trial)", fontsize=9)
    axb.legend(fontsize=7)
    axb.tick_params(labelsize=7)
    axb.axhline(0, color="k", lw=0.6)

    # ---- trial gain vs mean speed -------------------------------------
    F = build_features(RUN)
    idx = np.flatnonzero(F["keep"])
    S = np.sqrt(np.clip(F["rate_decision"][:, idx].T, 0, None))
    gain = ((S - S.mean(0)) / (S.std(0) + 1e-9)).mean(1)
    binned, bc, tt, _ = load_run_arrays(RUN)
    fr = load_frames(get_run(RUN).behavior_path)
    entry = tt.entry_time_ms.to_numpy()
    choice = tt.choice_time_ms.to_numpy()
    speed = []
    for t in idx:
        m = (fr["time"] >= entry[t] + 50) & (fr["time"] < choice[t])
        if m.sum() < 2:
            speed.append(np.nan)
            continue
        vx = fr["ball_vx"][m]
        vy = fr["ball_vy"][m]
        speed.append(float(np.mean(np.hypot(vx, vy))))
    speed = np.array(speed)
    ok = np.isfinite(speed) & np.isfinite(gain)
    rho = spearmanr(gain[ok], speed[ok])[0]
    axs = fig.add_subplot(grid[2:4, 1])
    axs.scatter(speed[ok], gain[ok], s=8, alpha=0.35, color="#4C72B0")
    axs.set_xlabel("mean speed in decision epoch (a.u.)", fontsize=8)
    axs.set_ylabel("trial gain (z)", fontsize=8)
    axs.set_title(f"trial gain vs speed: rho = {rho:+.2f}", fontsize=9)
    axs.tick_params(labelsize=7)


    out1 = Path.home() / "Downloads" / "gain_phase_visualization.png"
    out2 = Path("analysis/neural_outputs/figures/fig_gain_phase_visualization.png")
    out2.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out2, dpi=200, bbox_inches="tight")
    fig.savefig(out1, dpi=200, bbox_inches="tight")
    print("saved", out1)


if __name__ == "__main__":
    main()
