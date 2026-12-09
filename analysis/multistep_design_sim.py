# %% [markdown]
# # Multi-step design: numerical experiments
#
# Quantifies the geometry and the statistical power of the design in
# `docs/multistep/multistep_design.md`:
#
#   1. how the contrast scales with the number of segments S (spacing = width / S),
#   2. how orthogonal the downstream predictor is from local geometry,
#   3. how many trials are needed for the main downstream effect,
#   4. how many are needed for the depth slope.
#
# The generator is `tools/level_generation/generating_levels_multistep.py`.
#
# Outputs (docs/multistep/):
#   tables/geometry.csv, tables/power.csv, tables/depth_slope.csv
#   figures/fig_segments.png, figures/fig_power.png
#
# Run:
#   .venv-analysis/bin/python analysis/multistep_design_sim.py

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
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                       / "tools" / "level_generation"))
from generating_levels_multistep import (DECISION_SPAN, LEVEL_WIDTH, TEMPLATES,
                                         cost_to_go, n_paths, reach_segments,
                                         sample_trial)

DOC = Path(__file__).resolve().parents[1] / "docs" / "multistep"
TAB = DOC / "tables"
FIG = DOC / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

V_PX = 921.6          # px/s
SEG_MS = lambda S: (LEVEL_WIDTH / S) / V_PX * 1000.0
Z975, Z80 = 1.959964, 0.841621


# %% ------------------------------------------------------------ pools
def generate_pool(S, template, n, seed=0, branch_prob=0.25):
    rng = np.random.default_rng(seed)
    R = reach_segments(S)
    out, seen = [], set()
    tries = 0
    while len(out) < n and tries < n * 200:
        tries += 1
        lv = sample_trial(S, R, template, rng, branch_prob)
        if lv is None:
            continue
        key = str(lv)
        if key in seen:
            continue
        seen.add(key)
        out.append(lv)
    return out, R


def downstream_contrast(levels, R, S):
    """Signed cost difference between the two level-1 options (ms)."""
    V = cost_to_go(levels, R)
    f = levels[1]
    if len(f) < 2:
        return None
    v = [V[(1, h)] for h in f]
    if not all(np.isfinite(v)):
        return None
    return (v[1] - v[0]) * SEG_MS(S)


# %% ------------------------------------------------------------ geometry
def geometry_table(n_per_cell=400):
    rows = []
    for tmpl in ["C3", "CFC", "CCF", "DIV"]:
        for S in [9, 13, 17, 22, 26, 30]:
            pool, R = generate_pool(S, tmpl, n_per_cell, seed=S + 11)
            zs, xs, sp = [], [], []
            for lv in pool:
                z = downstream_contrast(lv, R, S)
                if z is None:
                    continue
                zs.append(z)
                xs.append((np.mean(lv[1]) - S / 2) / S)
                sp.append(n_paths(lv, R))
            zs = np.array(zs)
            if len(zs) < 30:
                continue
            rows.append(dict(
                template=tmpl, segments=S, seg_ms=SEG_MS(S),
                decision_ms=DECISION_SPAN * SEG_MS(S),
                n=len(zs),
                sd_z_ms=float(zs.std()),
                max_abs_z_ms=float(np.abs(zs).max()),
                frac_informative=float(np.mean(np.abs(zs) > 1e-9)),
                rho_local=float(np.corrcoef(xs, zs)[0, 1])
                if zs.std() > 0 else np.nan,
                median_paths=float(np.median(sp)),
            ))
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "geometry.csv", index=False)
    return df


# %% ------------------------------------------------------------ power
def simulate_choices(z, x, beta, bias=0.3, lapse=0.03, rng=None):
    """z in ms; beta in logit per 150 ms."""
    p = 1.0 / (1.0 + np.exp(-(beta * z / 150.0 + bias * x)))
    y = (rng.random(len(p)) < p).astype(float)
    m = rng.random(len(y)) < lapse
    y[m] = rng.integers(0, 2, m.sum())
    return y


def power_at_n(z, x, n, beta, reps=200, seed=0):
    rng = np.random.default_rng(seed)
    hits, betas = 0, []
    for _ in range(reps):
        idx = rng.choice(len(z), int(n),
                         replace=bool(n > len(z)))
        y = simulate_choices(z[idx], x[idx], beta, rng=rng)
        X = sm.add_constant(np.c_[x[idx], z[idx] / 150.0])
        try:
            fit = sm.Logit(y, X).fit(disp=0)
            hits += fit.pvalues[2] < 0.05
            betas.append(fit.params[2])
        except Exception:
            pass
    return hits / reps, float(np.mean(betas)) if betas else np.nan


def power_table(n_per_cell=4000):
    rows = []
    for tmpl in ["C3", "CFC"]:
        pool, R = generate_pool(13, tmpl, n_per_cell, seed=101)
        zs, xs = [], []
        for lv in pool:
            z = downstream_contrast(lv, R, 13)
            if z is not None:
                zs.append(z)
                xs.append((np.mean(lv[1]) - 13 / 2) / 13)
        z, x = np.array(zs), np.array(xs)
        for beta in [0.1, 0.2, 0.3, 0.5]:
            for n in [100, 300, 500, 910, 1500, 3000]:
                p, bhat = power_at_n(z, x, n, beta, reps=150, seed=n + 7)
                rows.append(dict(template=tmpl, beta=beta, n=n,
                                 power=p, beta_hat=bhat, sd_z=z.std()))
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "power.csv", index=False)
    return df


PILOT_GAMMA = 0.179      # beta1/beta0 in the 1-2-1 cloud data
DESIGN_GAMMA = 0.9
PILOT_SCALE = PILOT_GAMMA / DESIGN_GAMMA


def pilot_power_table(n_per_cell=4000):
    """Design power when the downstream weight is the pilot's, not 0.9.

    The pilot (analysis/pilot_12_1_cloud.py) puts the second hop at 0.18 of the
    first. The design's regressor assumes gamma = 0.9. Scaling the downstream
    contrast by gamma_pilot/gamma_design is a linear approximation to the
    resulting attenuation; it is a sensitivity check, not a fitted model.
    """
    pool, R = generate_pool(13, "CFC", n_per_cell, seed=101)
    zs, xs = [], []
    for lv in pool:
        z = downstream_contrast(lv, R, 13)
        if z is not None:
            zs.append(z)
            xs.append((np.mean(lv[1]) - 13 / 2) / 13)
    z, x = np.array(zs), np.array(xs)
    rows = []
    for label, scale in (("gamma=0.9 (design)", 1.0),
                         (f"gamma={PILOT_GAMMA} (pilot)", PILOT_SCALE)):
        for n in (300, 500, 910, 1500, 3000):
            p, _ = power_at_n(z * scale, x, n, 0.2, reps=150, seed=n + 7)
            rows.append(dict(label=label, template="CFC", beta=0.2, n=n,
                             power=p))
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "power_pilot.csv", index=False)
    return df


def depth_slope_table():
    rows = []
    for gamma in [0.4, 0.5, 0.7]:
        for beta0 in [0.1, 0.2, 0.3]:
            diff = beta0 * (1 - gamma ** 2)     # depth 1 vs depth 3
            n = ((Z975 + Z80) * np.sqrt(2) * 4 / diff) ** 2
            rows.append(dict(gamma=gamma, beta0=beta0, diff_logit=diff,
                             n80=float(n)))
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "depth_slope.csv", index=False)
    return df


# %% ------------------------------------------------------------ figures
def plot_segments(geo):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for tmpl, g in geo.groupby("template"):
        axes[0].plot(g.segments, g.sd_z_ms, "o-", label=tmpl, ms=4)
        axes[1].plot(g.segments, g.frac_informative, "o-", label=tmpl, ms=4)
        axes[2].plot(g.segments, g.rho_local.abs(), "o-", label=tmpl, ms=4)
    axes[0].axvline(13, color="0.55", ls="--", lw=0.9)
    axes[0].text(13.3, 0.95, "S=13", transform=axes[0].get_xaxis_transform(),
                 fontsize=7, color="0.4", rotation=90, va="top")
    axes[0].set_ylabel("SD downstream contrast (ms)")
    axes[1].set_ylabel("fraction informative trials")
    axes[2].set_ylabel("|ρ(local, downstream)|")
    for ax in axes:
        ax.set_xlabel("segments S")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Contrast is set by the decision span; S only sets its resolution",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig_segments.png", dpi=180)
    plt.close(fig)


def plot_power(pw, ds):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for (tmpl, beta), g in pw.groupby(["template", "beta"]):
        axes[0].plot(g.n, g.power, "o-", ms=3,
                     label=f"{tmpl} β={beta}")
    axes[0].axhline(0.8, color="0.6", ls=":", lw=0.8)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("trials N")
    axes[0].set_ylabel("power (α=.05)")
    axes[0].legend(fontsize=5.5, frameon=False, loc="lower right")

    for tmpl, g in pw.groupby("template"):
        n80 = []
        for beta, h in g.groupby("beta"):
            hit = h[h.power >= 0.8]
            n80.append((beta, hit.n.min() if len(hit) else np.nan))
        n80 = np.array(n80, dtype=float)
        axes[1].plot(n80[:, 0], n80[:, 1], "o-", label=tmpl)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("effect (logit / 150 ms)")
    axes[1].set_ylabel("N for 80% power")
    axes[1].legend(fontsize=7, frameon=False)

    for gamma, g in ds.groupby("gamma"):
        axes[2].plot(g.beta0, g.n80, "o-", label=f"γ={gamma}")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("β₀ (logit / 150 ms)")
    axes[2].set_ylabel("N for depth slope")
    axes[2].legend(fontsize=7, frameon=False)
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.suptitle("Power: main effect is cheap, the depth slope is not",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig_power.png", dpi=180)
    plt.close(fig)


def main():
    geo = geometry_table()
    pw = power_table()
    pp = pilot_power_table()
    print("\npilot-calibrated power (CFC)")
    print(pp.pivot_table(index="label", columns="n", values="power")
          .round(2).to_string())
    ds = depth_slope_table()
    plot_segments(geo)
    plot_power(pw, ds)
    print(geo.round(3).to_string(index=False))
    print()
    print(pw.pivot_table(index=["template", "beta"], columns="n",
                         values="power").round(2).to_string())
    print()
    print(ds.round(3).to_string(index=False))
    print("\nwrote", TAB, "and", FIG)


if __name__ == "__main__":
    main()
