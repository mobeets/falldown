> **Superseded.** Archived 2026-10-27. Results consolidated into [`docs/neural_movement_gain.md`](../../neural_movement_gain.md) and [`docs/neural_methods.md`](../../neural_methods.md). Numbers here may be stale; use the canonical doc and the results ledger.

# Boundary robustness: does the trial division create the result?

Trials are an analysis construct, not something the neurons can see. This tests
the movement-gain result against an arbitrary re-division of the same continuous
data.

Script: `analysis/neural_boundary_robustness.py`
Outputs: `analysis/neural_outputs/aggregate/boundary_robustness.csv`,
`figures/fig_boundary_robustness.png`.

Run: `.venv-analysis/bin/python analysis/neural_boundary_robustness.py --run all`

---

## Method

A continuous 25 ms timeline is rebuilt from the per-trial binned arrays (no
gaps and no overlap; each trial starts at the previous exit). Two divisions of
the same data are compared:

- **original**: `[exit(i-1), exit(i)]`
- **shifted**: `[midpoint(i-1), midpoint(i)]`, where midpoints are halfway
  between consecutive exits

For each division: population gain (mean z-scored sqrt rate across units) and
its Spearman correlation with the segment's ball path, mean speed, mean vy and
mean vx.

## Results

| run | division | gain SD | ρ(gain, path) | ρ(gain, speed) | ρ(gain, vy) |
|---|---|---|---|---|---|
| yfz_1 | original | 0.615 | 0.289 | −0.135 | −0.274 |
| yfz_1 | shifted | 0.621 | 0.201 | −0.019 | −0.068 |
| yfz_2 | original | 0.164 | 0.316 | −0.194 | −0.323 |
| yfz_2 | shifted | 0.158 | 0.196 | −0.113 | −0.152 |
| yga_1 | original | 0.352 | 0.278 | −0.225 | −0.270 |
| yga_1 | shifted | 0.355 | 0.222 | −0.100 | −0.116 |
| yga_2 | original | 0.425 | 0.252 | −0.126 | −0.260 |
| yga_2 | shifted | 0.422 | 0.180 | −0.067 | −0.069 |

Mean ρ(gain, path) falls from 0.283 to 0.200; ρ(gain, speed) from −0.170 to
−0.075; ρ(gain, vy) from −0.282 to −0.101. The gain SD is essentially
unchanged (≤2% difference).

## Interpretation

1. **The gain itself is not created by the trial division.** Its standard
   deviation is invariant to re-cutting, and the earlier exit test showed the
   gain is continuous across the boundary (pre-exit ≈ post-exit). The population
   modulation exists in the continuous data.
2. **The full-trial movement correlation is boundary-dependent.** Original
   exit-to-exit segments capture a coherent movement cycle, so mean path/speed/vy
   align with the gain. Cutting halfway through the cycle mixes phases and roughly
   halves the correlations (and removes the speed/vy relations). This is exactly
   what you would expect from an arbitrary boundary over a continuous signal.
3. **Our primary analyses are event-anchored, not boundary-based.** The
   entry→choice and fixed 300 ms windows are defined by task events, so they are
   unaffected by where the trial is cut (the epoch lies inside coverage). That is
   why the movement-gain correlation is 0.73–0.80 in those windows while the
   boundary-based full-trial correlation is only 0.25–0.32.
4. **Condition comparisons cannot be re-tested this way.** A shifted
   pseudo-trial contains half of trial *i* and half of trial *i+1*, so the
   condition label is undefined; any attenuation of condition effects under
   shifting would be label mixing, not evidence about the neurons.

## Conclusion

For the movement/kinematic results: **the event-locked results should replicate
under any re-division, because they do not use the boundary.** The gain is a
continuous signal; only averages taken over arbitrary trial windows are
sensitive to where those windows are cut. This supports using event-locked
windows and treating full-trial means as a descriptive, not inferential, unit.

## Caveats

- The shifted division mixes trials, so only continuous movement features
  (path, speed, vy, vx) can be compared; conditions and strategy cannot.
- The continuous timeline is reconstructed from the truncated ±2 s arrays;
  bins outside coverage are excluded.
- Four sessions; the effect direction (attenuation under shifting) is consistent
  in all four.

## Reproduce

```bash
.venv-analysis/bin/python analysis/neural_boundary_robustness.py --run all
```
