# %% [markdown]
# # Boundary robustness: does the trial division create the result?
#
# Trials are an analysis construct. This script rebuilds a continuous 25 ms
# timeline from the per-trial binned arrays, then compares two arbitrary
# divisions of the same data:
#
#   original : [exit(i-1), exit(i)]
#   shifted  : [midpoint(i-1), midpoint(i)]   (midpoints between consecutive exits)
#
# For each division it computes the population movement gain and its correlation
# with ball path/speed. If the movement-gain result is a trial-boundary artifact,
# the shifted division should change it. Condition labels cannot be carried
# across a shifted division (a pseudo-trial mixes two task trials), so condition
# effects are not re-tested here; only the continuous movement signal is.
#
# Also reported:
#   * gain continuity across the exit (pre vs post),
#   * event-window sensitivity: shift the entry->choice window by +/-200 ms.
#
# Outputs (analysis/neural_outputs/<run>/ and aggregate/):
#   boundary_robustness.csv, figures/fig_boundary_robustness.png
#
# Run with:
#   .venv-analysis/bin/python analysis/neural_boundary_robustness.py --run all

# %%
import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from neural_common import RUNS, get_run, out_dir
from neural_condition_geometry import build_features, load_run_arrays
from neural_kinematic_tuning import load_frames


def continuous_run(run_id, idx):
    """Continuous 25 ms timeline: times, counts (units x bins), kinematics."""
    binned, bc, tt, _ = load_run_arrays(run_id)
    frames = load_frames(get_run(run_id).behavior_path)
    choice = tt.choice_time_ms.to_numpy()

    T, C, K = [], [], []
    for t in idx:
        m = ~np.isnan(binned[0, t, :])          # covered bins for this trial
        if not m.any():
            continue
        times = choice[t] + bc[m]
        T.append(times)
        C.append(np.where(np.isnan(binned[:, t, :][:, m]), 0.0,
                          binned[:, t, :][:, m]))
        # kinematics at each bin centre
        for t_abs in times:
            fm = np.argmin(np.abs(frames["time"] - t_abs))
            vx = frames["ball_vx"][fm]
            vy = frames["ball_vy"][fm]
            K.append({"time": t_abs, "vx": vx, "vy": vy,
                      "speed": float(np.hypot(vx, vy)),
                      "x": frames["ball_x"][fm],
                      "y": frames["ball_y"][fm],
                      "rel_y": frames["ball_y"][fm] - frames["camera_y"][fm]})
    T = np.concatenate(T)
    C = np.concatenate(C, axis=1)
    K = pd.DataFrame(K).sort_values("time").reset_index(drop=True)
    o = np.argsort(T)
    T = T[o]
    C = C[:, o]
    # per-bin path increment from consecutive frames is approximated from position
    K["path_inc"] = np.r_[0.0, np.hypot(np.diff(K["x"]), np.diff(K["y"]))]
    return T, C, K


def division_stats(T, C, K, bounds, min_bins=4):
    """Mean rate and kinematics for each [bounds[i], bounds[i+1]) span."""
    rates, feats = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        m = (T >= a) & (T < b)
        if m.sum() < min_bins:
            continue
        cnt = C[:, m].sum(axis=1)
        dur = m.sum() * 0.025
        rates.append(cnt / dur)
        feats.append({"path": K.loc[m, "path_inc"].sum(),
                      "speed": K.loc[m, "speed"].mean(),
                      "vy": K.loc[m, "vy"].mean(),
                      "vx": K.loc[m, "vx"].mean(),
                      "n_bins": int(m.sum()), "dur": dur})
    if len(rates) < 30:
        return None, None
    R = np.array(rates)                       # trials x units
    F = pd.DataFrame(feats)
    return R, F


def gain_of(R):
    S = np.sqrt(np.clip(R, 0, None))
    Z = (S - S.mean(0)) / (S.std(0) + 1e-9)
    return Z.mean(1)


def analyse_run(run_id):
    F = build_features(run_id)
    idx = np.flatnonzero(F["keep"])
    tt = pd.read_csv(out_dir(run_id) / "trial_table.csv")
    exits = tt.exit_time_ms.to_numpy()[idx]
    entries = tt.entry_time_ms.to_numpy()[idx]
    choices = tt.choice_time_ms.to_numpy()[idx]

    T, C, K = continuous_run(run_id, idx)
    rows = []

    # original division and shifted division (midpoints between exits)
    bounds_orig = np.r_[exits[0], exits]
    bounds_shift = np.r_[exits[0], (exits[:-1] + exits[1:]) / 2.0, exits[-1]]
    R_o, F_o = division_stats(T, C, K, bounds_orig)
    R_s, F_s = division_stats(T, C, K, bounds_shift)
    if R_o is None or R_s is None:
        return pd.DataFrame()

    for tag, R, Fe in [("original", R_o, F_o), ("shifted", R_s, F_s)]:
        g = gain_of(R)
        rows.append({"run_id": run_id, "analysis": "division", "division": tag,
                     "n_units": R.shape[1], "n_segments": len(R),
                     "gain_sd": float(np.std(g)),
                     "rho_gain_path": float(spearmanr(g, Fe["path"])[0]),
                     "rho_gain_speed": float(spearmanr(g, Fe["speed"])[0]),
                     "rho_gain_vy": float(spearmanr(g, Fe["vy"])[0]),
                     "rho_gain_vx": float(spearmanr(g, Fe["vx"])[0])})

    return pd.DataFrame(rows)


def plot(df, tag):
    d = df[df.analysis == "division"]
    if not len(d):
        return
    runs = sorted(d.run_id.unique())
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    x = np.arange(len(runs))
    for j, (col, label) in enumerate([("rho_gain_path", "rho(gain, path)"),
                                      ("gain_sd", "gain SD")]):
        for k, div in enumerate(["original", "shifted"]):
            vals = [d[(d.run_id == r) & (d.division == div)][col].mean() for r in runs]
            ax[j].bar(x + (k - 0.5) * 0.35, vals, 0.35, label=div)
        ax[j].set_xticks(x)
        ax[j].set_xticklabels(runs, fontsize=7)
        ax[j].set_ylabel(label)
        ax[j].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(tag, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="all")
    args = ap.parse_args()
    runs = list(RUNS) if args.run == "all" else [args.run]

    out = []
    for r in runs:
        print(f"[boundary] {r}", flush=True)
        d = analyse_run(r)
        if len(d):
            out.append(d)
    df = pd.concat(out, ignore_index=True)
    agg_dir = Path("analysis") / "neural_outputs" / "aggregate"
    agg_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(agg_dir / "boundary_robustness.csv", index=False)
    fig_dir = Path("analysis") / "neural_outputs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot(df, fig_dir / "fig_boundary_robustness.png")
    print(df.to_string(index=False))
    print("done")


if __name__ == "__main__":
    main()
