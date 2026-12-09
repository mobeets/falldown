# Prospective planning in Falldown: analysis plan and trial design

Status: **working analysis plan.** Behavioural models, design diagnostics and
sample-size simulations are implemented (§11). Every neural analysis is
proposed. Numerical claims below come from the scripts in `analysis/` and are
reproducible from §12; anything not produced by those scripts is marked as
design reasoning rather than a result.

---

## 0. Executive summary

**Question.** How do animals prospectively evaluate deterministic multistep
trajectories, and how do planning depth, temporal weighting of future costs,
planning time, and experience shape route selection?

**Task.** One 5-level Falldown trial per block. The ball lands on a platform,
rolls to a gap, falls, and repeats. With a forced pre-release planning period
$T\in\{1,2,4\}$ s, the plan is formed before the movement confound begins.

**Mechanics that constrain everything else.** The ball drops into the **first
gap it reaches**. From a hole it can only reach the nearest gap to the left,
the nearest to the right, and a gap directly below. The path set is *not* the
full Cartesian product: the canonical T1 trial has **5** legal paths, not 8.

**Model.** A conditional multinomial logit over the legal path set, with
length, switches, a discounted-cost term and history. The discounted term and
length are nearly collinear ($r=-0.992$, VIF 65.6 at $\gamma=0.9$), so the
model identifies **how cost is distributed over hops**, not "length plus
discount" as two independent quantities.

**What the design can support.** Length, switches and history are cheap
(80% power at 100 / 200 / 500 trials). A discount parameter $\beta_D$ is
recoverable at ~500 trials, but the horizon $\gamma$ needs ~1,000–5,000. The
decoy interaction needs a constructed $2\times2$ and ~500 trials; the joint
length $\times$ decoy term needs ~2,000–4,000.

**What it cannot support.** Anything that requires separating step-based from
elapsed-time discounting, because within a trial execution time is an affine
function of length ($T=K t_f+\tau L$). That separation requires a redesign
(§7).

**Empirical prior from the existing data.** The 1-2-1 cloud task (15
participants, 14,580 decisions) weights the second hop at **0.18** of the first
($\beta_0=0.464$, $\beta_1=0.083$) and follows the total-length optimum on only
30% of conflict trials. If that generalises, a discount of $\gamma\approx0.2$
is the right prior, not 0.9 — Appendix D and §4.2 give the power consequence.

**Interpretive limit.** Behavioural discounting is not evidence for a learned
hippocampal successor representation. Only §6.5 (matched current state,
different future) plus an explicit estimation of $M^\pi$ bears on that.

---

## 1. Theoretical foundation

The project draws on two papers that answer different questions. They are not
two routes to the same claim.

### 1.1 Stachenfeld, Botvinick & Gershman (2017) — a representational hypothesis

The successor representation encodes expected discounted future state
occupancy:

$$
M^\pi(s,s') = \mathbb{E}_\pi\!\left[\sum_{t=0}^{\infty}\gamma^t
\mathbf{1}(s_t=s')\,\middle|\,s_0=s\right],
\qquad
V^\pi = M^\pi R .
$$

Three properties matter for the design:

1. **Predictive map.** Row $s$ of $M^\pi$ is the future occupancy profile from
   $s$; place fields approximate rows of $M$, grid fields its eigenvectors.
2. **Policy dependence.** $M^\pi$ is defined relative to a transition policy.
   Changing the policy changes the representation, not just the value.
3. **Separation of prediction and reward.** $M$ encodes where the animal will
   be; $R$ says what those states are worth.

What this licenses: a hypothesis that neural activity at a state reflects the
*structure of futures* from that state, over and above current position and
visual input. What it does not license: inferring SR from a behavioural
discount parameter.

### 1.2 Bak et al. (2026) — a behavioural method for prospective planning

A chain of conditional choice models, each built to eliminate a rival:

| move | model | eliminates |
|---|---|---|
| 1 | choice = first committed attempt | feedback corrections after seeing a gap is impassable |
| 2 | `logit P(R1=U) = β0 + β1W1 + β2W2 + β3W3` | local-only choice; downstream obstacles still predict the first choice |
| 3 | add `β4·g(W2)·W3`, `g=1` if wall 2 permits one route | ignores that downstream influence depends on the state you would be in |
| 4 | compare with order-free summaries, leave-one-session-out CV | a Gestalt "which side looks more open" heuristic |
| 5 | branch points: node-specific chance $1/k$, deceptive dead ends, dead-end depth | a local goal-direction heuristic; measures the horizon |
| 6 | held-out configurations, texture randomisation, first encounters | memorisation of displays or configuration-specific learning |

The discipline to copy: **characterise the information dependence of the policy,
not the algorithm** — which variables, at what depth, conditional on what
history.

### 1.3 What each paper does and does not support

| claim | Stachenfeld | Bak |
|---|---|---|
| future states influence choice | — | yes (behavioural) |
| choice depends on ordered, not summarised, future structure | — | yes |
| planning has a measurable depth/horizon | — | yes (dead-end depth) |
| neural activity encodes a predictive map | hypothesised | — |
| a discount parameter implies SR | — | — |

Do not treat a fitted $\gamma$ as evidence for SR. Do not treat Bak's wall
statistics as a neural model.

### 1.4 Primary question and umbrella hypotheses

**Primary question.** How do animals prospectively evaluate deterministic
multistep trajectories, and how do planning depth, temporal weighting of future
costs, planning time, and experience influence route selection?

| id | hypothesis | primary test | status |
|---|---|---|---|
| **H1** | Prospective planning: first choices depend on future movement costs, not only immediate movement | A2, A1 | proposed |
| **H2** | Temporally structured evaluation: the *order* of future costs matters beyond total length | A1, A6, A7 | proposed |
| **H3** | Planning depth: animals evaluate a measurable number of future steps, possibly varying with complexity and planning time | A3, A10 | proposed |
| **H4** | Flexible and generalisable planning: transfer to novel configurations, change with experience | A11, A12 | proposed |
| **H5** | Neural prospective representation: activity reflects future states, costs or planned actions before they occur | N1, N5, N6 | proposed |

The detailed sub-hypotheses (H1a…, H2a…, etc.) are listed beside the analyses
that test them in §5–§6.

![Hypothesis paths](figures/fig_hypothesis_paths.png)

**Critical interpretive limitation.** A behavioural discount is consistent with
many mechanisms: temporally discounted utility, a learned value function, a
heuristic that prefers early progress, or motor hysteresis. Only the neural and
matched-future designs distinguish them.

---

## 2. Task mechanics and modelling assumptions

### 2.1 Geometry

A level is a horizontal platform of width $W=1638$ px divided into $S$
segments (S = 17 recommended, §4.2.1; the worked examples use 13). Holes are
gaps in the platform, indexed $0\ldots S-1$. The ball rolls at constant speed
$v=921.6$ px/s and falls $t_f=0.210$ s between levels.

> The recorded EMU build reports `levelWidth: 1024`, which scales every time by
> $1024/1638\approx0.63$. Segment counts, path sets and correlations are
> unaffected; only the ms column changes.

### 2.2 Transition rule — first gap wins

**The ball drops into the first gap it reaches.** It cannot roll over a nearer
gap to reach a farther one. From hole $h$ at level $k$, with hole set
$H_{k+1}$:

$$
\operatorname{succ}(h)=
\{\,h \text{ if } h\in H_{k+1}\,\}\;\cup\;
\{\max\{v\in H_{k+1}: v<h\}\}\;\cup\;
\{\min\{v\in H_{k+1}: v>h\}\}.
$$

Each node has at most three successors, usually two.

**Worked example.** `[[7],[3,10],[1,8]]` admits `7-3-1`, `7-3-8` and `7-10-8`.
It does **not** admit `7-10-1`: from 10 the ball rolls left and drops into 8
first.

**Design consequence — the straddle rule.** For *both* holes at level $k+1$ to
be reachable from *every* parent, they must lie outside the parent span:

$$
d > w_{\text{parent}}, \qquad w_k=\max H_k-\min H_k .
$$

The span therefore grows by 2 at each decision level (2, 4, 6, …), which is why
generated mazes widen like a funnel.

**Path-set size.** At most $2^{\#\text{decisions}}$, and typically fewer. A
straddling C3 trial has 8; the irregular hand-built T1 has 5.

### 2.3 Costs and time

A hop of $\Delta$ segments costs horizontal distance

$$
c_k=|h_{k+1}-h_k|\cdot\frac{W}{S},
\qquad
d_k = t_f+\tau c_k,\qquad \tau=\frac{W/S}{v}.
$$

A $K$-hop path takes

$$
T_{\text{exec}}=K t_f+\tau L,\qquad L=\sum_k c_k .
$$

**With $K$ fixed within a trial, execution time and length are affinely
related and cannot be separately identified in a within-trial choice model.**
This is the single most important structural limit of the design.

### 2.4 Canonical trial

```
L0 = {7}
L1 = {3, 10}
L2 = {1, 8}
L3 = {4, 12}
L4 = {5}
```

Five legal paths (not eight):

| path | sequence | length | switches | time |
|---|---|---|---|---|
| P01 | 7-3-1-4-5 | 10 | 1 | 1,367 ms |
| P02 | 7-10-8-4-5 | 10 | 2 | 1,367 ms |
| P03 | 7-3-8-4-5 | 14 | 3 | 1,914 ms |
| P04 | 7-10-8-12-5 | 16 | 3 | 2,188 ms |
| P05 | 7-3-8-12-5 | 20 | 2 | 2,734 ms |

`7-10-1-x-y` is excluded at the second hop. Switch count = number of sign
changes in the non-zero hop deltas.

### 2.5 Planning period

$T\in\{1,2,4\}$ s before release: planning time is controlled, the movement
gain is at baseline, and neural epochs are fixed-length.

---

## 3. Whole-path choice model

### 3.1 Model

$$
P(y=p\mid t)=\frac{\exp U_t(p)}{\sum_{q\in P_t}\exp U_t(q)},
\qquad
U_t(p)=-\beta_L L(p)-\beta_{Sw}Sw(p)+\beta_D V_D(p;\gamma)+\beta_H h_t(p).
$$

- $L(p)$: total movement length in segments.
- $Sw(p)$: number of direction switches.
- $h_t(p)$: indicator for repeating the previous trial's first hole.
- $V_D(p;\gamma)=-\sum_{k=0}^{K-1}\gamma^k c_k$.
- $\gamma\in[0,1]$: step-based discount. The only empirical estimate available
  is from the 1-2-1 pilot, $\gamma\approx0.18$ (Appendix D); 0.9 is the
  SR-style horizon the design was originally sized for, not a measured value.
- $\beta_D$ (also written $\beta_{\text{discount}}$): weight on discounted
  future movement cost.

> Naming: earlier drafts called $\beta_D$ "$\beta_{SR}$". That name overstates
> what is estimated — $V_D$ is an SR-*inspired* discounted cost, not the
> policy-dependent successor matrix of Stachenfeld et al.

### 3.2 Identifiability

Write

$$
V_D=-L+\sum_{k=1}^{K-1}(1-\gamma^k)c_k .
$$

Then

$$
-\beta_L L+\beta_D V_D
=-(\beta_L+\beta_D)L+\beta_D\sum_{k=1}^{K-1}(1-\gamma^k)c_k .
$$

So the independent contribution of discounting is **how movement cost is
distributed over future hops**, not length. At $\gamma=1$, $V_D=-L$ exactly and
only $\beta_L+\beta_D$ is identified.

More generally, a conditional logit identifies a coefficient only if no
non-zero linear combination of the regressors is constant across alternatives
within every trial. The formal check is the conditional-logit Fisher
information

$$
I(\beta)=\sum_t \operatorname{Cov}_{P_t}(X_t),
$$

computed with all nuisance variables included, after within-trial centring.

### 3.3 Collinearity diagnostics (implemented)

Measured on the 2,198-trial shifted pool (5 paths per trial), within-trial
centred:

| $\gamma$ | $r(L,V_D)$ | VIF |
|---:|---:|---:|
| 0.5 | −0.7986 | 2.76 |
| 0.6 | −0.8639 | 3.94 |
| 0.7 | −0.9223 | 6.70 |
| 0.8 | −0.9664 | 15.15 |
| 0.9 | **−0.9922** | **64.06** |

For canonical T1 alone at $\gamma=0.9$: $r=-0.99516$, VIF $=103.6$.

| feature | VIF | max abs $r$ |
|---|---:|---:|
| length | 65.6 | 0.992 (SR) |
| SR ($\gamma=0.9$) | 64.6 | 0.992 (length) |
| switches | 1.27 | 0.454 (length) |
| history | 1.00 | 0.006 |

A VIF of 64 implies a standard-error inflation of $\sqrt{64}\approx8$ and
roughly 64 times the information requirement of an orthogonal design, under a
linear approximation.

**Do not read the pool as independent observations.** The pool has 2,198 trial
configurations and $2{,}198\times5=10{,}990$ path rows. One presented trial
provides **one** observed trajectory. The pool is a design diagnostic, not a
behavioural sample.

### 3.4 Estimating $\gamma$

$$
\frac{\partial V_D}{\partial\gamma}
=-\sum_{k=1}^{K-1}k\gamma^{k-1}c_k .
$$

Joint local identification of $\beta_L,\beta_D,\gamma$ requires independent
variation in the centred predictors $-L$, $V_D$, and $\beta_D\,\partial
V_D/\partial\gamma$. Three hops is necessary for the unrestricted
three-parameter model but not sufficient: the hop profiles must vary.

For $\gamma$ near 1, $\beta_D$ and $(1-\gamma)$ are strongly confounded.
Under $\beta_D=0$, $\gamma$ is unidentified, so a naive $\chi^2$ likelihood-ratio
reference distribution is invalid for a test that adds an unrestricted discount
term. Use a calibrated bootstrap, a profile likelihood, or a simulation-based
null.

---

## 4. Design and trial families

### 4.1 Generator

`tools/level_generation/generating_levels_multistep.py`

```
for each level:
    choice/merge:  two holes straddling the parents, span w_parent + g,
                   g in [2, max_growth]; the slack (g - 2) is spent on an
                   offset of the pair from the parent midpoint
    forced:        one hole outside the parent span
    goal:          one hole near the centroid
    branch:        four holes just outside each end of the parent span
```

The straddle rule is what keeps both options reachable from every parent.
`--decision-span d` sets the minimum span and `--max-growth g` how far it may
grow beyond the parent span.

**Growth is not cosmetic.** With integer holes, growth 2 leaves no slack, so the
pair is centred and $|\Delta c_0|=0$ in **100%** of trials — every decision is
equidistant and no model comparison is possible. Growth 6 gives a non-zero
first-hop difference in 59% of trials (median $|\Delta c_0|=1$). Growth 2 is the
default for backward compatibility; 6 is the recommended design setting.

Templates: `C3` (1-2-2-2-1), `CFC` (1-2-1-2-1), `CCF` (1-2-2-1-1), `C4`
(1-2-2-2-2-1), `DIV` (1-2-B-M-1).

![Design overview](figures/multistep_design_overview.png)

### 4.2 Contrast

The contrast at a decision is the difference in rolled distance between the
two options, i.e. their span:

$$
\text{contrast}=d\cdot\frac{W}{S}\cdot\frac{1}{v}.
$$

At $S=13$: 136.7 ms per segment, so $d=2$ gives 273 ms.

| template | S | d | contrast | SD downstream | informative | paths |
|---|---:|---:|---:|---:|---:|---:|
| C3 | 9 | 2 | 395 ms | 320 ms | 89% | 4 |
| C3 | 13 | 2 | 273 ms | 196 ms | 85% | 8 |
| C3 | 17 | 2 | 209 ms | 144 ms | 84% | 8 |
| **CFC** | **13** | **2** | **273 ms** | **245 ms** | **100%** | **4** |
| CFC | 22 | 2 | 162 ms | 146 ms | 100% | 4 |

The **downstream contrast** is the cost-to-go difference between the two
level-1 options. `CFC` forces the probe immediately after the choice, so the
contrast is always $\pm d$: informative on every trial, but its sign correlates
with the local position ($\rho=0.70$ at $S=13$). `C3` trades that for a lower
$\rho$ (0.53) and a non-zero rate of uninformative trials.

**Design power** (simulated logit, S=13):

| template | effect | N=300 | 500 | 910 | 1,500 |
|---|---|---:|---:|---:|---:|
| C3 | 0.2 | .42 | .70 | .89 | .98 |
| **CFC** | **0.2** | **.41** | **.61** | **.89** | **.97** |
| CFC | 0.1 | .11 | .19 | .36 | .49 |
| CFC, pilot-calibrated | 0.2 | .06 | .07 | .06 | .13 |

The last row rescales the downstream contrast by
$\gamma_{\text{pilot}}/\gamma_{\text{design}}=0.18/0.9$ (Appendix D). It is a
linear approximation to the attenuation, not a fitted model, but it says the
design is **not** powered for a pilot-sized discount: 3,000 trials give 21%. A
pilot-sized discount has to be made detectable by design — the front/back-loaded
trials of §7 — not by adding trials.

![Segments and contrast](figures/fig_segments.png)

![Design power](figures/fig_power.png)

### 4.2.1 Choosing S — implemented

The original choice of $S=13$ came from the ballistic-reach argument and did
not survive the first-gap correction. It was re-derived on the legal
configuration space (`analysis/segment_optimization.py`; 6,000 draws per cell)
using the pilot hop weights ($\beta_0=0.464$, $\gamma=0.179$). The reported
quantity is the **maximum difference between the myopic ($\gamma=0$) and
shallow ($\gamma=0.18$) choice probabilities across the paths of a trial**,
summarised by its 99th percentile over trials.

| S | growth ≤ | buildable | equal-length pair | p99 $\lvert\Delta P\rvert$ | p99 depth-2 vs full |
|---:|---:|---:|---:|---:|---:|
| 9 | 2 | 43% | 1.00 | 0.015 | 0.005 |
| 13 | 2 | 63% | 1.00 | 0.015 | 0.005 |
| 17 | 2 | 73% | 1.00 | 0.015 | 0.005 |
| 13 | 6 | 23% | 0.73 | 0.087 | 0.022 |
| **17** | **6** | **44%** | **0.64** | **0.104** | **0.029** |
| 22 | 6 | 58% | 0.55 | 0.109 | 0.032 |
| 30 | 6 | 70% | 0.46 | 0.108 | 0.033 |

![Segment optimisation](figures/fig_segment_optimization.png)

1. **S alone does nothing.** At a fixed growth cap the discriminability is
   identical across S: 0.015 at growth 2, 0.038 at growth 3, for every grid.
2. **Span growth is the lever.** Growth 2 → 3 more than doubles the tail
   (0.015 → 0.038); 3 → 6 more than doubles it again (0.038 → 0.104), but only
   if $S\ge13$. At $S=9$ growth 6 is almost unbuildable
   (3.6%), which is why that cell does not appear above.
3. **There is a real trade-off.** Larger S raises the build rate and the
   discriminability ceiling, but reduces the supply of equal-length pairs, which
   A7 depends on.

**Recommendation: $S=17$, $\text{max growth}=6$.** 44% of sampled
configurations are buildable in the legal-space sampler (the shipped generator,
which grows sequentially and can run out of room, yields 34% at this setting;
13% at $S=13$ and 51% at $S=22$). The 99th-percentile model separation is 0.104
and 64% of trials still contain an equal-length pair. $S=13$ with growth 6 is the
conservative fallback (23%, 0.087). $S=22$ adds little beyond $S=17$.

**Depth does not survive at this $\gamma$.** Even the best cells give a
depth-2 versus full-depth separation of $\le0.033$: hops 3–4 carry
$0.18^2=0.032$ and $0.18^3=0.006$ of the first hop's weight. No choice of S
recovers them.

All worked families and design cells (§4.3–4.4, Appendix B) were instantiated
at $S=13$ with growth 2 and are retained as the conservative baseline. They
should be regenerated at $S=17$, growth 6 before data collection; their
statistics are time-scale invariant, so the probability statements carry over,
but the ms columns and the concrete hole indices do not.

### 4.3 Matched families (implemented)

| family | levels | paths | lengths | switches |
|---|---|---|---|---|
| **T1 base** | `[[7],[3,10],[1,8],[4,12],[5]]` | 5 | 10,10,14,16,20 | 1,2,3,3,2 |
| **T2 mirror** | `[[5],[9,2],[11,4],[8,0],[7]]` | 5 | 10,10,14,16,20 | 2,1,3,3,2 |
| **T3 goal-moved** | `[[7],[3,10],[1,8],[4,12],[1]]` | 5 | 12,12,16,20,24 | 2,1,2,3,2 |
| **T4 shifted** | `[[8],[4,11],[2,9],[5,12],[6]]` | 5 | 10,10,14,14,18 | 1,2,3,3,2 |

![Matched families](figures/fig_matched_trials.png)

- **T1 ↔ T2 (mirror):** identical lengths and switches — geometry control.
- **T1 ↔ T3 (goal moved):** holes fixed, goal moved 5 → 1.
- **T1 ↔ T4 (shifted):** held-out topology.
- **Dashed grey:** a combination the first-gap rule excludes.

Pool: 260 variants (`±1` shifts of T1 and its mirror).

### 4.4 Δ₂ × decoy design cells (implemented)

All four cells share the target `7-3-0-1-0` (first hole 3, 9 segments) and have
5 paths; only the alternatives change.

| cell | levels | lengths | target | $\Delta_2$ | decoy |
|---|---|---|---:|---:|---:|
| small $\Delta_2$, no decoy | `[[7],[3,10],[0,4],[1,4],[0]]` | 9,9,9,13,13 | 9 | 0 | no |
| small $\Delta_2$, decoy | `[[7],[3,10],[0,4],[1,7],[0]]` | 9,9,13,15,19 | 9 | 0 | yes |
| large $\Delta_2$, no decoy | `[[7],[3,10],[0,6],[1,6],[0]]` | 9,13,13,13,13 | 9 | 4 | no |
| large $\Delta_2$, decoy | `[[7],[3,10],[0,6],[1,7],[0]]` | 9,13,13,15,15 | 9 | 4 | yes |

![Design cells](figures/fig_design_cells.png)

For the natural pool, see §5.8.

---

## 5. Behavioural analysis catalogue

Status labels: **implemented** (code exists and has been run), **proposed**
(specified, no code), **requires redesign** (the current task cannot support it).

### A1. Whole-path choice model — PRIMARY, implemented

- **Question.** Do length, switches, discounted cost and history predict the
  chosen path?
- **H1, H2.** $H_0:\beta_L=\beta_D=\beta_H=0$; $H_1:$ at least one non-zero.
- **Model.** §3.1, fitted by conditional multinomial logit over the actual path
  set of each trial.
- **Data.** Chosen path per trial; all legal paths with $L$, $Sw$, $V_D$, $h$.
- **Estimation.** Conditional MLE; grouped CV by session; report $\hat\beta$,
  clustered SE, held-out log-likelihood, predicted-vs-observed.
- **Outputs.** Coefficient table; recovery plot (`fig_coefficient_recovery.png`);
  sample-size curves (`tables/sample_size.csv`).
- **Limitation.** $\beta_L$ and $\beta_D$ are not separately interpretable at
  $\gamma=0.9$; see §3.2.
- **Sample size (implemented simulation).**

  | coefficient | 80% power | SE / \|β\| ≤ 0.2 |
  |---|---:|---:|
  | length | 100 | 400 |
  | switches | 200 | 500 |
  | history | 500 | 2,000 |

  Worked fit at $N=500$: $\hat\beta_L=-0.107$ (SE 0.016),
  $\hat\beta_{Sw}=-0.409$ (0.072), $\hat\beta_H=0.683$ (0.193).

  ![Coefficient recovery](figures/fig_coefficient_recovery.png)

### A2. Immediate versus downstream cost — PRIMARY, proposed

- **Question.** Does the first-hole choice depend on what lies beyond it?
- **H1.** For first-hole candidate $a$, define $c_0(a)=|a-x_0|$ and
  $J_1(a)=\min$ over legal continuations of $\sum_{k\ge1}c_k$. Fit

  $$\operatorname{logit}P(\text{right})=\alpha-\theta_0\Delta c_0-\theta_F\Delta J_1+\text{nuisance},$$

  where $\Delta$ is right minus left. Test $\theta_F>0$ after $\theta_0$.
- **Data.** Binary first-hole choices; continuation costs computed from the
  configuration.
- **Estimation.** Logistic regression, cluster-robust by session; report
  $\theta_F$ with CI.
- **Output.** Coefficient plot by session; partial residual for $J_1$.
- **Limitation.** $J_1$ assumes a best-continuation rule. Treat as one
  candidate model, not a property of planning.
- **Why not yet implemented.** Requires the binary-first-choice view; the
  current code fits the full path likelihood.

### A3. Planning depth — PRIMARY, proposed

- **Question.** How many future steps enter the choice?
- **H3.** Compare limited-depth values
  $Q_d(a)=\min$ over legal $d$-hop continuations of $\sum_{k<d}c_k$ for
  $d=1,2,3$, and the full horizon.
- **Data.** Same as A2.
- **Estimation.** Held-out log-likelihood and CV accuracy per depth; do not
  rank by training fit.
- **Output.** Depth–fit curve; depth by planning time.
- **Limitation.** An inferred horizon depends on the evaluation rule and does
  not prove explicit simulation.
- **Status.** Needs the depth-restricted value function; not implemented.

### A4. Conditional stepwise decisions — PRIMARY, proposed

- **Question.** Are later choices conditioned on earlier ones and the remaining
  geometry?
- **Model.** $P(x_1\mid\text{config})$, $P(x_2\mid x_1,\text{config})$,
  $P(x_3\mid x_1,x_2,\text{config})$, each with current cost, future cost,
  switches, and preceding choices.
- **Data.** Hole sequence per trial.
- **Estimation.** Per-level logits with cluster-robust SE; compare with the
  factorised full-path model (A5).
- **Limitation.** A factorised likelihood is not evidence of on-line
  re-deciding; it is the same joint distribution.
- **Status.** Proposed. No code.

### A5. Whole-path softmax decomposed into conditional choices — PRIMARY, proposed

- **Question.** Is the route better described as one planned path or as a chain
  of local decisions?
- **Derivation.**

  $$P(x_1=a)=\frac{\sum_{p:x_1=a}\exp U(p)}{\sum_p\exp U(p)},\qquad
    P(x_2=b\mid x_1=a)=\frac{\sum_{p:x_1=a,x_2=b}\exp U(p)}{\sum_{p:x_1=a}\exp U(p)},$$

  and so on; the product of these equals the full-path likelihood exactly.
- **Interpretation.** This is the probability chain rule, not extra
  information. Fitting both ways cannot break the length–discount
  collinearity. What *would* differ is a model with genuinely different local
  utilities (e.g. max vs log-sum-exp continuation).
- **Status.** Derivation available; the two evaluation rules are not
  implemented.

### A6. Flexible hop-specific cost coefficients — HIGH, proposed

- **Question.** What shape does the cost profile have across hops?
- **Model.** $U(p)=-\sum_k\theta_k c_k+\text{switches/history}$.
- **Predicted profiles.** Uniform ($\theta_k=\text{const}$); exponential
  ($\theta_k=\beta_D\gamma^k$); combined length + discount
  ($\theta_k=\beta_L+\beta_D\gamma^k$); truncated; non-monotonic.
- **Estimation.** Fit as many $\theta_k$ as the design supports (4 hops →
  at most 3 free after a reference), with ridge or hierarchical shrinkage;
  compare with the parametric profile by held-out likelihood.
- **Output.** $\theta_k$ with CI, overlaid on the fitted exponential.
- **Limitation.** With 5 paths, hop-cost columns are badly conditioned; this
  needs the richer trial library of §7.
- **Status.** Not implemented.

### A7. Matched-length, different-order contrasts — PRIMARY, implemented (families)

- **Question.** At equal total length, does the *order* of costs change choice?
- **Example (verified against the current path enumeration).**

  ```
  Configuration: L0={10} L1={3,10} L2={3,10} L3={2,10} L4={2}
  Path A: 10-3-3-2-2   costs (7,0,1,0)   L=8  Sw=0  V_D(0.9)=-7.810
  Path B: 10-10-10-10-2 costs (0,0,0,8)  L=8  Sw=0  V_D(0.9)=-5.832
  ```

  The discounted scores differ by 1.978 at equal length and equal switches.
- **Caveat.** That configuration has **8** legal paths, four at $L=8$ and four
  at $L=22$. The pair is not the whole choice set: analyse it in the full
  conditional likelihood, or condition correctly.
- **Data.** The matched families T1–T4 and the constructed 2×2.
- **Estimation.** Contrast $\beta_D$ across the matched pair; report the
  within-pair choice rate with a binomial CI.
- **Status.** Families and design cells implemented; the pair-level test is not.

  ![Path options](figures/fig_path_options.png)

### A8. Global visual heuristics versus sequential structure — HIGH, proposed

- **Question.** Is choice explained by a whole-maze summary rather than ordered
  future structure?
- **Models.** Immediate cost; shortest-path length; aggregate geometry (mean
  hole position, spread, symmetry); step-specific cost sequence; discounted
  profile.
- **Estimation.** Held-out log-likelihood, leave-one-configuration-out;
  compare order-sensitive with order-free models on trials matched on
  aggregates.
- **Limitation.** Do not import Bak's wall restrictions: in Falldown every
  *reachable* hole is determined by the first-gap rule, not by a wall.
- **Status.** Not implemented.

### A9. Step-based versus elapsed-time discounting — EXPLORATORY, requires redesign

- **Question.** Is the discount over steps or over physical time?
- **Models.** $V_{\text{step}}=-\sum_k\gamma^k c_k$ versus
  $V_{\text{time}}=-\sum_k e^{-\rho t_{\text{start},k}}c_k$, with
  $t_{\text{start},k}=\sum_{j<k}(t_f+\tau c_j)$.
- **Problem.** With $K$ fixed, $t_{\text{start},k}$ is an affine function of
  cumulative length, so the two models are nearly indistinguishable in the
  current design.
- **Requirement.** Trials with the same total length but different *timing* of
  the expensive hops (§7).
- **Status.** Not implemented; needs the redesign.

### A10. Planning-time interactions — HIGH, proposed

- **Question.** Does $T$ change the weights, the depth, or the consistency?
- **Model.** Add $T$-interactions to A1/A3: $\beta_D\times T$, depth $\times T$,
  choice entropy vs $T$.
- **Estimation.** Categorical $T$ (1, 2, 4 s), not linear; cluster by session.
- **Limitation.** More planning time need not mean deeper planning; treat as a
  hypothesis.
- **Status.** The generator already sets `planningPeriodMs`; no analysis code.

### A11. Learning and session progression — HIGH, proposed

- **Question.** Do weights, depth, or motor performance change with experience?
- **Model.** Session (or block) as a moderator of $\beta_L,\beta_D$, depth, and
  completion time.
- **Estimation.** Hierarchical model with session random effects; separate
  strategy change from motor speed.
- **Status.** Not implemented.

### A12. Zero-shot generalisation — HIGH, proposed

- **Question.** Does the policy transfer to novel configurations?
- **Design.** Hold out structurally novel hole layouts; evaluate
  first-encounter choices against a model trained on familiar layouts.
- **Estimation.** Out-of-configuration log-likelihood; compare with a
  configuration-specific lookup.
- **Status.** T4 is the held-out family; no evaluation code yet.

### A13. Trial-history effects — HIGH, implemented (one lag)

- **Question.** Does the previous route influence the next first move?
- **Model.** $\beta_H h_t(p)$, $h_t(p)=\mathbf{1}[\text{first hole of }p =
  \text{first hole on }t-1]$.
- **Data.** Previous first hole; optionally the full previous path.
- **Estimation.** Included in A1; add lags where justified.
- **Limitation.** On trials where the previous first hole is not an option,
  $h$ is constant across alternatives and contributes no within-trial
  information. A deliberate reuse should grow with $T$; perseveration should
  not.
- **Status.** One lag implemented; longer lags proposed.

### A14. Planning versus motor execution — HIGH, proposed

- **Question.** Is a choice difference a planning difference or a movement
  difference?
- **Design.** Compare choice quality and prospective sensitivity with motor
  speed, pauses, corrections and completion time.
- **Hard constraint.** If physics enforces $T=Kt_f+\tau L$, completion time
  supplies no independent dimension beyond length.
- **Status.** The planning period removes the movement confound during $T$; the
  execution-side decomposition is not implemented.

### 5.15 Summary of behavioural status

| analysis | status | code |
|---|---|---|
| A1 whole-path logit | implemented | `analysis/multistep_models.py` |
| A2 immediate vs downstream | proposed | — |
| A3 planning depth | proposed | — |
| A4 conditional stepwise | proposed | — |
| A5 decomposition | proposed (algebra available) | — |
| A6 hop-specific coefficients | proposed | — |
| A7 matched-length contrasts | families implemented; test proposed | `tools/design/make_matched_trials.py` |
| A8 global heuristics | proposed | — |
| A9 step vs time | requires redesign | — |
| A10 planning-time interactions | proposed | — |
| A11 learning | proposed | — |
| A12 generalisation | proposed | — |
| A13 history | implemented (1 lag) | `analysis/multistep_models.py` |
| A14 planning vs motor | proposed | — |

Supporting diagnostics implemented: collinearity, choice-set cells, decoy
recovery, combined model (`analysis/multistep_diagnostics.py`); geometry and
power (`analysis/multistep_design_sim.py`); SR recovery
(`analysis/multistep_models.py`).

---

## 6. Neural analysis catalogue

None of the neural analyses below is implemented for the multi-step task. The
existing neural results (`docs/neural_movement_gain.md`,
`docs/neural_results_ledger.md`) are from the older 1-2-1 task.

### 6.1 The timing problem

Hop duration varies with movement length:

$$
d_k=t_f+\tau c_k .
$$

Do not force every hop to equal duration. Preserve the behavioural variation
and model duration explicitly.

### N1. Pre-release planning period — PRIMARY, proposed

- **Question.** Is the upcoming route represented before release?
- **Data.** Activity during $T\in\{1,2,4\}$ s, aligned to maze onset and to
  release; matched windows (first 500 ms, final 500 ms).
- **Targets.** First-hole choice; later holes; full trajectory; total cost;
  discounted cost; future-state occupancy.
- **Controls.** Visual layout is visible during planning, so encoding of future
  hole positions alone is not a prospective representation. Control for gaze
  and screen geometry.
- **Estimation.** Time-resolved decoding with trial-grouped CV; cluster-based
  permutation.
- **Status.** Proposed.

### N2. Event-locked execution — PRIMARY, proposed

- **Events.** Landing, rolling onset, gap crossing, next-level arrival, goal.
- **Method.** Align to each event separately; compare matched behavioural
  stages at different absolute times.
- **Caveat.** Do not let a window extend past the stage or overlap the next
  event.
- **Status.** Proposed.

### N3. Continuous-time encoding models — PRIMARY, proposed

- **Model.** Binned Poisson / negative-binomial GLM, or a point-process model
  for spikes:

  $$\log\mathbb{E}[N_k]=\log d_k+\eta_k,$$

  with $\eta_k$ containing level, position, elapsed time, direction, speed,
  event kernels, remaining cost, discounted cost, predicted occupancy, planned
  choice, gaze.
- **Exposure.** Hop duration enters as an offset, so longer observation does not
  become higher rate.
- **Caveat.** Do not apply spike-count assumptions to calcium, LFP, EEG or fMRI.
- **Status.** Proposed.

### N4. Piecewise time normalisation — SECONDARY, proposed

- Phase $u=(t-t_{\text{start},k})/d_k$ for aligned visualisation only.
- Keep unwarped data for primary temporal analyses; warping can remove the
  elapsed-time differences that A9 is about.

### N5. Matched current state, different future — HIGH, proposed

- **Design.** Hold current hole, preceding route and recent movement constant;
  vary future holes, future costs and future trajectories.
- **Test.** Does activity at the same state vary with future transition
  structure?
- **SR test.** Define the state space, estimate the behavioural policy, compute
  $M^\pi=(I-\gamma T^\pi)^{-1}$, and regress neural activity on its rows,
  controlling for position and visual features.
- **Limitation.** This is the only analysis that bears directly on
  Stachenfeld's hypothesis; N1 and N6 do not.

### N6. Representational similarity and decoding — HIGH / FUTURE, proposed

- Decode future choice from pre-release activity.
- Compare population geometry for trials with similar versus dissimilar
  predicted futures.
- Compare RDMs for current location, visual geometry, path cost, and
  SR-predicted occupancy, with partial RSA.
- Cross-validate across hole configurations.
- **Limitation.** Correlational coding is not causal implementation.

### N7. Planning-time effects on neural prospective coding — HIGH, proposed

- Does future information emerge earlier, grow, or extend deeper with $T$?
- Compare onset- and release-aligned windows; account for preparation.

### N8. State-sequence visualisation — SECONDARY, proposed

- Event-aligned rasters/PSTHs, population trajectories, phase-normalised
  plots. Supplementary to N3, not a substitute.

---

## 7. Experimental redesign for identifiability

### 7.1 Principles

1. Preserve the actual path set (first-gap rule); never enumerate illegal
   combinations.
2. Add levels only when they add informative cost-profile variation.
3. Prefer several levels so early-versus-late profiles can differ.
4. Avoid designs where every path differs mainly in total length.
5. Avoid paths whose choice probability is effectively zero.
6. Include equal-length, different-profile trials.
7. Include substantial length variation so $\beta_L$ is estimable.
8. Include layouts where shallow and deep models predict different first
   choices.
9. Match current state and history while varying the future.
10. Repeat diagnostic layouts across planning durations.
11. Hold out novel layouts.
12. Balance neural compatibility against behavioural informativeness.

### 7.2 Same total length, different hop order — verified example

A legal configuration from the shifted pool with five paths:

```
L0={5}  L1={5,12}  L2={0,7}  L3={4,12}  L4={2}

A: 5-5-7-12-2   L=17  Sw=1  V_D(0.9)=-13.140
B: 5-12-7-4-2   L=17  Sw=1  V_D(0.9)=-15.388
```

Equal length, equal switch count, discounted scores differing by 2.248
(13.2% of $L$). Both are legal under the first-gap rule, and the configuration's
other paths span $L=7$ to 27, so the length coefficient is also estimable from
the same trial.

**A trial in which every path has the same length cannot contain a real
choice.** A choice requires the ball to reach two gaps, one on each side of its
position, and those two routes differ in distance at that hop. Equal-length
contrasts therefore always live inside a configuration with other lengths, and
must be analysed in the full choice-set likelihood — not as an isolated pair.

> An earlier draft used `L0={0}, L1={2,4}, L2={4,8}, L3={8,10}, L4={12}` as a
> "same duration" example. It is **not legal**: from 0 the ball can only reach
> 2, from 2 only 4, and so on, so the configuration admits exactly one path and
> no choice. It is retained here only as a caution.

### 7.3 Trial-library optimisation — proposed

Explore 4-, 6-, 8- and 10-hop libraries. For each candidate configuration
compute:

- number of legal paths;
- number and range of distinct lengths;
- cost-profile diversity;
- number and strength of equal-length, equal-switch discount contrasts;
- within-trial-centred predictor correlations and VIFs;
- predictor-matrix rank;
- conditional-logit Fisher information;
- smallest eigenvalue and condition number of the standardised information
  matrix;
- expected held-out model discriminability at plausible parameters;
- expected duration and information per minute.

Account for realistic choice probabilities; do not treat all paths as equally
likely. Residualising regressors improves the parameterisation but does not
create information.

**Status.** Not implemented. The current diagnostics (`multistep_diagnostics.py`)
compute the correlation/VIF and cell structure for a given pool; the search over
libraries is the next step.

---

## 8. Model evaluation and statistical safeguards

- Grouped cross-validation by session; leave-one-configuration-out when the
  question is generalisation.
- Never split alternatives of the same trial across train and test.
- Report held-out negative log-likelihood, calibration and meaningful
  contrasts, not only in-sample fit.
- Hierarchical or animal-specific effects when pooling animals; clustered
  uncertainty for repeated measures.
- Include the $\gamma$ search inside the training folds.
- For nested models with $\gamma$ unidentified under the null, use a calibrated
  bootstrap or profile likelihood, not a naive $\chi^2$.
- Run parameter-recovery simulations before data collection; distinguish
  structural identifiability from practical estimability.
- Do not treat repeated representations of the same path as independent.
- Separate model comparison, neural encoding and mechanistic interpretation.
- Report failures to distinguish models; non-significance is not equivalence.

---

## 9. Data requirements

**Trial level**

`animal_id`, `session_id`, `trial_id`, `configuration_id`,
`hole_sets_by_level`, `planning_duration`, `maze_onset_time`, `release_time`,
`chosen_hole_sequence`, `legal_path_set` (or a generator reference),
`path_length`, `hop_costs`, `switch_count`, `discounted_cost` (for candidate
$\gamma$), `previous_trial_choices`, `reward_outcome`, `goal_arrival_time`,
`neural_recording_reference`.

**Level / event level**

Trial and step identifiers; current and next hole; landing time; movement
onset; gap-crossing time; position trajectory; hop duration and distance;
target changes where observed.

Record neural and game clocks with reliable synchronisation. Do not assume a
later hole crossing is a new deliberative decision unless the task provides a
new opportunity to decide.

---

## 10. Prioritised roadmap

**Stage 1 — establish prospective planning.** A1 (done), A2, A3, A4.
**Stage 2 — temporal weighting.** A7 (families done, test pending), A6, A8, A9
(after redesign).
**Stage 3 — flexibility.** A10, A11, A12, A13, A14.
**Stage 4 — neural.** N1, N2, N3, N5, N6; N7; causal work later.

---

## 11. Implementation status and next tasks

**Already implemented and run**

| module | what it does |
|---|---|
| `tools/level_generation/generating_levels_multistep.py` | first-gap transition rule, straddling generator, path enumeration, SR values |
| `tools/design/make_matched_trials.py` | T1–T4 + 260-variant pool |
| `tools/design/make_choice_set_trials.py` | four Δ₂×decoy cells |
| `tools/design/make_design_overview.py`, `make_path_options.py`, `make_hypothesis_figures.py` | figures |
| `analysis/multistep_models.py` | A1 conditional logit, sample size, SR recovery |
| `analysis/multistep_diagnostics.py` | collinearity, choice-set cells, decoy recovery, combined model |
| `analysis/multistep_design_sim.py` | geometry, power, depth-slope arithmetic, pilot-calibrated power |
| `analysis/segment_optimization.py` | S and span-growth sweep (§4.2.1) |
| `analysis/pilot_12_1_cloud.py` | two-hop estimates from the 1-2-1 cloud data (Appendix D) |

**Required now**

1. A2/A3/A4 first-choice and depth regression on the path enumeration.
2. A5 exact conditional probabilities from the full-path utilities.
3. A7 pair-level test (binomial + conditioned likelihood).

**After initial behavioural data**

4. A6 hop-specific coefficients with shrinkage.
5. A10 planning-time interactions.
6. A11 session progression, hierarchical.
7. A12 held-out configuration evaluation.

**After neural data**

8. N1/N2 event alignment and time-resolved decoding.
9. N3 duration-aware GLM.
10. N5 matched-state design and $M^\pi$ regression.
11. N6 RSA / cross-decoding.

---

## 12. Reproduce

```bash
.venv-analysis/bin/python tools/level_generation/generating_levels_multistep.py \
    --segments 17 --max-growth 6 --template CFC --n 500 --planning-ms 2000
.venv-analysis/bin/python analysis/multistep_design_sim.py
.venv-analysis/bin/python tools/design/make_matched_trials.py
.venv-analysis/bin/python analysis/multistep_models.py
.venv-analysis/bin/python analysis/multistep_diagnostics.py
.venv-analysis/bin/python analysis/pilot_12_1_cloud.py
.venv-analysis/bin/python analysis/segment_optimization.py
.venv-analysis/bin/python tools/design/make_design_overview.py
.venv-analysis/bin/python tools/design/make_path_options.py
.venv-analysis/bin/python tools/design/make_hypothesis_figures.py
.venv-analysis/bin/python tools/design/make_choice_set_trials.py
```

---

## 13. Open questions and assumptions to confirm

1. **Which transition rule is the engine's?** This plan implements the
   first-gap rule (the ball drops into the nearest gap in its direction of
   travel). An earlier draft assumed the full Cartesian product. The two give
   different path sets (T1: 5 vs 8) and different collinearity (VIF 66 vs 99).
   This must be settled against the engine before data collection.
2. **Level width.** The design uses $W=1638$ px; the recorded EMU build reports
   1024 px. Times scale; segment counts do not.
3. **Segment grid and span growth.** §4.2.1 recommends $S=17$ with growth
   $\le6$; the shipped pools and worked families are $S=13$ with growth 2.
   Regenerate before data collection and re-check that the families still have
   five paths and that the design cells still fall in their intended cells.
4. **Is the goal always a single hole?** The generator assumes so.
5. **Can the ball reverse direction on a platform?** The current rule allows
   left or right from every state, so reversals are possible and count as
   switches.
6. **Is the planning period enforced by the engine** (`planningPeriodMs`), and
   does the ball stay still during it?
7. **Which $\gamma$ grid** is pre-registered, and is $\gamma$ free or profiled?
8. **Recording coverage** for PFC/ACC, which the current MTL-only data cannot
   address.

---

# Appendix A. Successor representation: structure and collinearity

## A.1 Matrix form

$$
M=(I-\gamma T)^{-1}=I+\gamma T+\gamma^2T^2+\cdots,
\qquad
V=\sum_{s'}M[s,s']\,r(s').
$$

$T$ is the transition matrix of the estimated policy; $M[s,s']$ is the
expected discounted future occupancy of $s'$ from $s$.

## A.2 Adaptation to this task

- States: reachable `(level, segment)` pairs.
- $T$: uniform over the legal successors defined by the first-gap rule.
- Path discount: $V_D(p;\gamma)=-\sum_t\gamma^t c_t$.

## A.3 Why length and $V_D$ are nearly collinear

For equal hops, $V_D=-c(1-\gamma^K)/(1-\gamma)\propto L$. With $K=4$ and
$\gamma=0.9$ the last hop still carries $0.9^3=0.73$ of the first hop's weight,
so $V_D$ is close to a rescaling of $L$. Making the discount bite at
$\gamma=0.9$ needs $K\approx20$ hops, which a 5-level trial cannot provide.

## A.4 SR recovery (implemented)

Simulated from $V_D$ with $\gamma=0.9$, $\beta=0.05$, $\gamma$ profiled:

| N | $\hat\gamma$ | $\lvert\hat\gamma-0.9\rvert$ | $\hat\beta_D$ | power |
|---:|---:|---:|---:|---:|
| 100 | 0.775 | 0.201 | 0.055 | 0.38 |
| 200 | 0.784 | 0.193 | 0.052 | 0.55 |
| 500 | 0.850 | 0.126 | 0.050 | **0.93** |
| 1,000 | 0.881 | 0.089 | 0.050 | 1.00 |
| 2,000 | 0.899 | 0.063 | 0.050 | 1.00 |
| 5,000 | 0.898 | 0.061 | 0.051 | 1.00 |

![SR recovery](figures/fig_sr_recovery.png)

$\beta_D$ reaches 80% power between 200 and 500 trials (0.55 at 200, 0.93 at
500); $\gamma$ needs ~1,000 for ±0.09 and ~5,000 for ±0.06.

## A.5 Identifiability treatment

1. **Separate models + Vuong / held-out likelihood.** Answers "does discounting
   predict better than length?", not "how much of each". With $r=-0.992$ the
   two models' predictions are nearly identical, so this test also has low
   power.
2. **Residualised $V_D$.** Measures discount beyond length, but the unique
   component is ~1.6% of variance ($R^2=0.984$) — low power.
3. **Front/back-loaded trials.** Same total length, opposite hop profile. The
   only design that identifies both.

## A.6 Why the earlier SR test failed

The old 1-2-1 transition matrix is a near-deterministic 12-segment chain, so
$M$ is almost one-hot and correlates with place. Branching and staggered holes
give $M$ real off-diagonal structure; the current generator produces that.

---

# Appendix B. Collinearity diagnostics

![Collinearity](figures/fig_collinearity.png)

- **switches** VIF 1.27, $r=0.45$ with length — separable, but the coefficient
  is a partial effect.
- **history** VIF 1.00 — clean within trial.
- **trial-level features** ($\Delta_2$, decoy, spread, regret) are constant
  within a trial and absorbed by the conditional logit; they need interactions
  or a trial-level model.
- **chosen vs unchosen** correlations: chosen length vs $\Delta_2$ = −0.77, vs
  decoy = −0.46, vs SD unchosen = −0.29, vs mean unchosen = −0.16.
- **suffix analyses** are conditional: cluster by trial; half of the L3 states
  are forced, so restrict suffixes to L2.

## B.1 Δ₂ × decoy in the natural pool (implemented)

All ±3 shifts of T1 (2,198 trials, 5 paths each):

| $\Delta_2$ | no decoy | decoy |
|---:|---:|---:|
| 0 | 204 | 303 |
| 2 | 318 | 478 |
| 4 | **106** | 393 |
| 6 | **0** | 260 |
| 8–10 | **0** | 136 |

The $(\Delta_2=4,\text{no decoy})$ cell is thin and the no-decoy cells vanish at
$\Delta_2\ge6$, so the decoy indicator is confounded with $\Delta_2$ where the
two should separate. Hence the constructed 2×2 in §4.4.

## B.2 Decoy recovery (implemented)

Trial-level $\operatorname{logit}P(\text{choose target})=\beta_0+\beta_2\Delta_2+
\beta_D\,\text{decoy}$, true $\beta_2=0.5$, $\beta_D=-0.8$:

| N | natural pool | constructed 2×2 |
|---:|---:|---:|
| 100 | 0.34 | 0.39 |
| 200 | 0.58 | 0.71 |
| 500 | 0.93 | **0.99** |
| 1,000 | 1.00 | 1.00 |

![Choice sets](figures/fig_choice_sets.png)

## B.3 Combined model (implemented)

Path model plus interactions:

$$
P(p)=\operatorname{softmax}\!\big(\beta_L(-L_p)+\beta_{Sw}(-Sw_p)
+\beta_{L2}(-L_p\Delta_2)+\beta_{LD}(-L_p\,\text{decoy})\big).
$$

Recovered: $\hat\beta_L=-0.101$, $\hat\beta_{Sw}=-0.400$,
$\hat\beta_{L2}=-0.020$, $\hat\beta_{LD}=-0.050$ (true values).

| term | N=500 | 1,000 | 2,000 | 4,000 |
|---|---:|---:|---:|---:|
| length | 0.85 | 1.00 | 1.00 | 1.00 |
| switches | 1.00 | 1.00 | 1.00 | 1.00 |
| length × $\Delta_2$ | 0.85 | 1.00 | 1.00 | 1.00 |
| length × decoy | 0.23 | 0.50 | 0.87 | **1.00** |

The length × decoy interaction is the expensive term: it needs ~2,000–4,000
trials because the no-decoy cells are thin.

![Combined power](figures/fig_combined_power.png)

---

# Appendix C. Parameters

| parameter | value |
|---|---|
| segment grid | **S = 17** recommended (worked examples at 13, §4.2.1) |
| span growth | **≤ 6** (2 = centred pair, no first-hop conflict) |
| level width | 1638 px (recorded build: 1024) |
| horizontal speed | 15.36 px/frame |
| inter-level fall | 210 ms |
| transition rule | nearest gap left / right / below |
| decision span | d = 2 segments (minimum) |
| levels per trial | 5 |
| hops per trial | 4 |
| planning period | 1–4 s |
| momentum | `isMomentum: false` |


# Appendix D. Pilot evidence: the 1-2-1 cloud task

The cloud study is a two-hop task — entry hole, two options, goal — so it cannot
test planning depth. It does identify how the **second hop** is weighted
relative to the first, which is the only empirical prior for $\gamma$.

![Pilot](figures/fig_pilot_12_1.png)

## D.1 Data

15 participants, 1,258 blocks, **14,580 decisions**. One participant has eight
cumulative snapshots of the same session; only the snapshot with the most
blocks is kept, otherwise those blocks are counted up to eight times.
Standard errors are clustered by participant.

Only two geometries occur, both with the holes straddling the entry and the goal
on one side:

| ordering | share |
|---|---:|
| $a < x_0 < g < b$ | 72% |
| $a < g < x_0 < b$ | 28% |

So the short first hop always leads to the long second hop and vice versa — a
genuine greedy-versus-planning conflict. Every path has exactly one direction
switch, so switch count is constant and cannot confound the comparison.

## D.2 Estimates

$$\operatorname{logit}P(\text{higher hole})=\alpha-\beta_0\Delta c_0-\beta_1\Delta c_1 .$$

| quantity | estimate | SE | p |
|---|---:|---:|---:|
| $\beta_0$ (immediate) | 0.464 | 0.042 | <1e-6 |
| $\beta_1$ (downstream) | 0.083 | 0.013 | <1e-6 |
| $\beta_1/\beta_0$ | **0.179** | — | — |
| Wald $\beta_0=\beta_1$ | $\chi^2=110.5$ | — | $7.8\times10^{-26}$ |

**Model comparison** (McFadden): length only 0.141; immediate only 0.276;
immediate + downstream **0.289**. The downstream term is real but small.

**Equal-total-length trials** ($n=1{,}515$): $\beta=0.320$ (SE 0.083),
$p=1.2\times10^{-4}$; 56.9% choose the shorter first hop. Ordering matters even
when total length is fixed.

**Conflict trials** ($n=3{,}234$, the two rules disagree): 30.4% choose the
total-length optimum (95% CI 28.8–32.0%), 69.6% the immediate optimum.
Per-participant rates range 20%–52%.

**History:** $\beta=-0.145$ (SE 0.090), $p=0.11$ — a trend toward alternation,
not perseveration.

**Experience:** the downstream weight falls from 0.095 to 0.072 between the
first and second half of a participant's blocks (interaction SE 0.008,
$p=0.003$).

**Decision time** rises 11.7 ms per segment of downstream conflict
($p<10^{-6}$), so the second hop is processed, just weakly weighted — this is
not simple inattention.

## D.3 Interpretation

The behaviour is well described by a softmax on $-(c_0+\gamma c_1)$ with
$\gamma\approx0.18$: the second hop carries about a sixth of the first hop's
weight. Three readings are consistent with the data and are not separated here:

1. **Temporal discounting** of the future cost.
2. **Salience/attention**: the next gap is visually immediate, the goal is not.
3. **A learned local policy** that mostly minimises the current hop.

The conflict rate (70% greedy) and the weak but reliable equal-length effect
(57%) are the two facts any account must reproduce.

## D.4 Consequence for this design

The multi-step plan and its SR appendix were sized for $\gamma=0.9$. Rescaling
the downstream contrast by $0.18/0.9$ (a linear approximation) gives the
pilot-calibrated row of the §4.2 power table: **0.06–0.13 power at 300–1,500
trials, 0.21 at 3,000**. A pilot-sized discount is not detectable by adding
trials; it needs trials with large within-length profile differences
(§7.2–7.3), and the pre-registered analysis should treat
$\gamma\in[0.1,0.5]$ as the plausible range rather than $[0.7,0.95]$.

## D.5 Caveats

- Two hops only: $\gamma$ here is a single ratio, not a fitted horizon, and it
  cannot distinguish step-based from time-based discounting.
- The 1-2-1 generator places the goal beyond the holes, so every path has one
  switch; the multi-step task has more varied profiles.
- Cloud participants are humans; the EMU animals may weight differently.
- These are behavioural estimates; they say nothing about a neural successor
  representation.
