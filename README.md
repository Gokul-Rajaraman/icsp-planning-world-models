# icsp-planning-world-models

ICSP (imagined closed-loop skill planning) for frozen JEPA world models.

ICSP is a planner for pretrained [LeWorldModel (LeWM)](https://github.com/lucas-maes/le-wm) checkpoints. It leaves the
world model frozen, learns a 3M-parameter goal-conditioned skill prior on the model's own latents, and replaces LeWM's
action-space CEM with a search over chains of skill codes. The deployable variant estimates the time to the goal from
the current and goal images, so it needs nothing beyond what LeWM itself gets.

At LeWM's predictor budget and with goals 100 steps ahead, deployable ICSP averages 83.4% success over Cube, PushT,
Reacher and TwoRoom. The same setting gives 75.7% for the best skill-prior baseline, 61.9 to 66.2% for SAGE and LeFlow
(including LeFlow's released checkpoint), and 37.6% for LeWM. The gap widens with the horizon: at 150 steps on PushT, ICSP reaches 55.7% against 41.7% for the
best baseline and 9.2% for LeFlow's released checkpoint.

<p align="center">
  <img src="assets/cube_icsp.gif" width="80%"><br>
  <em>Cube, goal 50 steps ahead. ICSP on four evaluation episodes.</em>
</p>
<p align="center">
  <img src="assets/pusht_icsp.gif" width="80%"><br>
  <em>PushT, goal 50 steps ahead. ICSP on four evaluation episodes.</em>
</p>
<p align="center">
  <img src="assets/tworoom_icsp.gif" width="80%"><br>
  <em>TwoRoom, goal 50 steps ahead. ICSP on four evaluation episodes.</em>
</p>
<p align="center">
  <img src="assets/reacher_icsp.gif" width="80%"><br>
  <em>Reacher, goal 50 steps ahead. ICSP on four successful evaluation episodes.</em>
</p>

## Why LeWM's planner struggles at longer horizons

LeWM plans with CEM over raw action sequences, a 5-block horizon and a terminal latent cost. Its long-horizon failures
have three causes:

1. Gaussian action samples push the predictor far from its training data. On Cube, the predicted latents of CEM plans
   sit at a nearest-neighbour distance of 14.9 from the data, against 5.3 for demonstration plans and 1.4 for the true
   trajectory. Along demonstration-like plans the frozen predictor stays accurate for 20 blocks.
2. A 5-block terminal cost cannot express multi-stage tasks, where reaching the goal frame may first require moving
   away from it (grasp, lift, transport).
3. Each plan runs 25 steps open loop, so a slipped grasp leaves no time to recover.

## Method

This section gives the exact equations of the deployable variant (ICSP with estimated time to goal), the evaluation
tests, and how ICSP differs from the baselines. Everything is trained after the fact on frozen LeWM latents; no method
reads privileged simulator state.

### Notation and the frozen world model

LeWM has an image encoder $E$, an action encoder $G$ and a latent predictor $F$, all frozen. An observation $o_t$ is a
224 px frame and $z_t = E(o_t) \in \mathbb{R}^{192}$. Actions are normalised per dimension with the dataset's mean and
standard deviation, as in LeWM's own evaluation. One block is $f_s = 5$ consecutive actions,
$a_b \in \mathbb{R}^{5A}$, where $A$ is the action dimension. Given the action blocks so far, the predictor rolls the
latent forward one block with a 3-block history:

```math
\hat z_{b+1} = F\big(\hat z_{b-2:b},\; G(a_{b-2:b})\big), \qquad \hat z_0 = z_t .
```

$F$, $G$ and $E$ are never updated. The only learned parts of ICSP are a skill prior $(q_\phi, \pi_\theta)$ and a
steps-to-go regressor $r_\omega$, both trained on a bank $\mathcal{B}$ of frozen latents $z_i$, episode ids $e_i$,
step indices $s_i$ and normalised actions $a_i$. The bank holds the first 600k frames of the task's dataset after every
evaluation episode is removed.

### Skill prior: a goal- and time-conditioned VAE over 25-step chunks

**Training sample.** A start index $i$ is drawn uniformly, kept only if the next $L = 25$ steps lie in the same
episode. A hindsight goal is drawn $k$ steps ahead in the same episode:

```math
k \sim \mathcal{U}\{25, \dots, 150\}, \qquad e_{i+k} = e_i,\; s_{i+k} - s_i = k .
```

The labels are the 25 recorded actions after $i$, grouped into 5 blocks, $X = (x_0, \dots, x_4)$ with
$x_j = (a_{i+5j}, \dots, a_{i+5j+4})$. The condition is the goal latent and the log time to goal:

```math
c = \Big[\, z_{i+k},\; \tfrac{\log(1+k)}{5.3} \,\Big] \in \mathbb{R}^{193}.
```

The constant $5.3 \approx \log 201$ maps the trained range of $k$ into $[0, 1]$.

**Model.** The encoder is $q_\phi(u \mid z_i, c, X) = \mathcal{N}(\mu_\phi, \mathrm{diag}\sigma_\phi^2)$ with a
skill code $u \in \mathbb{R}^{d_z}$. The decoder depends on the data:

Demonstration data (Cube, PushT; lag-1 action autocorrelation about 0.87) gets a **closed-loop** decoder with
$d_z = 16$. Block $j$ is decoded from the latent observed at the start of that block:

```math
\hat x_j = \pi_\theta\big(z_{i+5j},\, c,\, u,\, \mathrm{onehot}(j)\big), \qquad j = 0, \dots, 4 .
```

Exploration data (TwoRoom 0.06, Reacher 0.00) contains no behaviour to imitate and gets an **open-loop chunk**
decoder with $d_z = 64$:

```math
(\hat x_0, \dots, \hat x_4) = \pi_\theta(z_i, c, u).
```

The decoder type is chosen by the rule autocorrelation $> 0.5$, computed from the dataset alone. Encoder, decoder
and regressor are MLPs with two hidden layers of 1024 units and GELU activations.

**Loss.** With $u = \mu_\phi + \sigma_\phi \odot \epsilon$, $\epsilon \sim \mathcal{N}(0, I)$:

```math
\mathcal{L}_{\text{prior}}(\phi, \theta) = \mathbb{E}\Big[\, \tfrac{1}{A} \sum_{j=0}^{4} \big\lVert \hat x_j - x_j \big\rVert_2^2
\;+\; \beta\, \mathrm{KL}\big(q_\phi(u \mid z_i, c, X) \,\big\Vert\, \mathcal{N}(0, I)\big) \Big], \qquad \beta = 0.03 .
```

It is trained for 8,000 steps on batches of up to 4,096 samples, with AdamW (learning rate $3 \times 10^{-4}$, weight
decay $10^{-4}$, cosine schedule). One model per training seed takes 20 to 35 s on one GPU. During training the
closed-loop decoder sees real latents $z_{i+5j}$; during planning it sees the frozen predictor's latents.

### Steps-to-go regressor

The deployable variant never receives the time to goal. It estimates it from the current and goal latents:

```math
r_\omega(z, z_g) = \mathrm{MLP}\big([\, z,\; z_g,\; z_g - z \,]\big), \qquad
\mathcal{L}_{\text{reg}}(\omega) = \mathbb{E}_{k \sim \mathcal{U}\{5,\dots,200\}}\Big[\big(r_\omega(z_i, z_{i+k}) - \tfrac{\log(1+k)}{5.3}\big)^2\Big],
```

with $(i, i+k)$ in the same episode. It uses the same optimiser for 8,000 steps (about 9 s). At test time:

```math
\hat k = \exp\!\big(5.3 \cdot \max(0,\, r_\omega(z_t, z_g))\big) - 1 .
```

### Planning: CEM over chains of skill codes with imagined closed-loop rollouts

At each replan, with current latent $z_t$ and goal latent $z_g = E(o_g)$:

**1. Horizon.** The plan covers up to 100 environment steps:

```math
H = \mathrm{clip}\big(\lceil \hat k / 5 \rceil,\, 5,\, 20\big) \text{ blocks}, \qquad C = \lceil H/5 \rceil \text{ codes } U = (u_0, \dots, u_{C-1}).
```

**2. Condition of each chunk.** The estimated time left at the start of chunk $c$ sets its condition:

```math
\hat k_c = \max(\hat k - 25c,\, 25), \qquad c_c = \Big[\, z_g,\; \tfrac{\log(1+\hat k_c)}{5.3} \,\Big].
```

**3. Imagined closed-loop rollout.** Starting from $\hat z_0 = z_t$, for block $b = 5c + j$:

```math
a_b = \pi_\theta\big(\hat z_b,\, c_c,\, u_c,\, \mathrm{onehot}(j)\big), \qquad
\hat z_{b+1} = F\big(\hat z_{b-2:b},\, G(a_{b-2:b})\big).
```

Each block is decoded from the latent the frozen predictor has just produced, so imagined trajectories stay on the
behaviour manifold where the predictor is accurate. With the chunk decoder, the 5 blocks of chunk $c$ are decoded at
once from $\hat z_{5c}$.

**4. Cost: closest approach to the goal.** This matches the success criterion, under which an episode succeeds if the
goal is reached at any step:

```math
J(U) = \min_{1 \le h \le H} \big\lVert \hat z_h - z_g \big\rVert_2^2 .
```

**5. CEM.** It starts at $\mu = 0$ and $\sigma = \sigma_0$ over $U \in \mathbb{R}^{C \times d_z}$. Each iteration
draws $S = 300$ samples $U^{(s)} = \mu + \sigma \odot \epsilon^{(s)}$ with $U^{(0)} = \mu$, keeps the $K$ lowest-cost
samples $\mathcal{E}$, and updates

```math
\mu \leftarrow \frac{1}{K} \sum_{U \in \mathcal{E}} U, \qquad \sigma \leftarrow \max\big(\mathrm{std}_{U \in \mathcal{E}}(U),\, 10^{-3}\big).
```

$(\sigma_0, K)$ is tuned per task on design seeds: (1, 30) for Cube and TwoRoom, (2, 15) for PushT, (1, 15) for
Reacher.

**6. Matched budget.** Each sample costs $H$ predictor block evaluations, and one more rollout decodes the final plan.
The iteration count is

```math
N_{\text{it}} = \max\Big(1,\; \Big\lfloor \frac{45000 - H}{300\, H} \Big\rfloor\Big),
```

so ICSP never exceeds LeWM's $300 \times 30 \times 5 = 45000$ block evaluations per replan. Every predictor call is
counted by a wrapper on $F$.

**7. Output.** The final mean $\mu$ is decoded through one more imagined rollout into the action plan.

### Execution

The policy executes the first chunk (5 blocks, 25 steps) and then replans, re-estimating $\hat k$ from the new
observation. With the closed-loop decoder, every block after the first is re-decoded from the real observation
using the chosen code and condition:

```math
a_{t+5j} = \pi_\theta\big(E(o_{t+5j}),\, c_0,\, u_0^\star,\, \mathrm{onehot}(j)\big), \qquad j = 1, \dots, 4 ,
```

so a slipped grasp is corrected within the skill instead of after 25 open-loop steps. The oracle-k variant replaces
$\hat k$ with the true remaining offset (and the planning horizon with the remaining episode budget on Cube and
PushT). The k-free variant drops $k$ from $c$ and fixes $H = 20$.

### Evaluation tests

The planner receives only the current frame and the goal frame. The environment is reset to the start's simulator
state, and success is checked against the goal's simulator state with each environment's own test, at every step
until the budget $T$ runs out:

| Task | Success when |
|---|---|
| Cube | block position within 0.04 m: $\lVert p - p_g \rVert_2 < 0.04$ |
| PushT | $\lVert s_{1:4} - g_{1:4} \rVert_2 < 20$ (agent and block position, px) and block angle within $\pi/9$ |
| Reacher | every joint within 0.05 rad: $\max_j \lvert q_j - q_{g,j} \rvert < 0.05$ |
| TwoRoom | agent position within 16: $\lVert x - x_g \rVert_2 < 16$ |

```math
\text{success} = \mathbb{1}\big[\, \exists\, t \le T :\ \text{the task test holds at } t \,\big].
```

**Standard test (LeWM's protocol).** For eval seed $\sigma$ and goal offset $k$, let $\mathcal{V}_k$ be the dataset
rows $(e, s)$ whose episode continues at least $k$ steps after $s$. Fifty starts are drawn without replacement with
`np.random.default_rng(σ)` (LeWM's sampler). The goal is the frame $k$ steps later in the same episode, and the budget
is twice the offset:

```math
(e, s) \sim \mathcal{U}(\mathcal{V}_k), \qquad o_g = o_{e,\, s+k}, \qquad T = 2k .
```

**Unknown deadline.** The same pairs at $k \in \lbrace 25, 50 \rbrace$, but with a fixed budget $T = 200$. In the standard
protocol the budget equals $2k$, so any planner that reads the remaining budget learns $k$ for free. Here it no
longer can. Planners that need the true $k$ (oracle ICSP, oracle SAGE) are not run.

**Cross-episode goals.** The start is a standard start $(e, s)$. The goal is a random state $(e', s')$ of a different
held-out episode, $e' \ne e$, whose privileged displacement from the start matches what a within-episode goal at
this offset would need:

```math
q_{10} \;\le\; d\big(x_{e,s},\, x_{e',s'}\big) \;\le\; q_{90}, \qquad
q_p = \text{the } p\text{-th percentile of } \big\{ d(x_{e,s},\, x_{e,s+k}) \big\} \text{ over the seed's 50 standard pairs}.
```

The displacement $d$ is block position (px) plus $50 \times$ angle (rad) on PushT, agent position on TwoRoom, and the
L2 norm of the privileged state on Cube and Reacher. Cube goals must have the block resting on the table (height within
1 cm of the 5th percentile). Up to 200 goals are tried per start; starts with no valid goal are dropped. The budget is
$T = 2k$. Goal episodes come from the held-out set, so goal images are never in the bank. Privileged state is used
only to build these pairs; no method sees it.

### What each method uses, and why ICSP's choice helps

| Method | World model | What it learns | Search space | Horizon and cost | Time to goal |
|---|---|---|---|---|---|
| LeWM (CEM) | frozen LeWM | nothing | raw actions, $5A$ numbers per block | 5 blocks, terminal distance | none |
| SPiRL-style prior | frozen LeWM | skill prior without goal or time | skill codes | up to 20 blocks, closest approach | none |
| SAGE | frozen LeWM | subgoal generator and option prior (34M released) | option-prior samples | next subgoal, 3 to 5 blocks | remaining offset, true or estimated |
| LeFlow | frozen LeWM, 320 calls per replan | flow over latent paths plus inverse dynamics (14M released) | sampled latent paths | 5 blocks, final distance | none |
| SkiMo | its own learned skill dynamics | skill prior plus a new dynamics model | skill codes | 2 to 4 skills, distance under its own model | none |
| GCBC, GCIQL, HIQL | none | a policy (and values) over the whole horizon | none, one block per step | none | none or true |
| **ICSP est. k** | **frozen LeWM** | **goal- and time-conditioned skill prior (3M) and a steps-to-go regressor (1.6M)** | **skill codes, 16 numbers per 25 steps** | **up to 20 blocks, closest approach** | **estimated from the two images** |

ICSP gets more out of the same frozen world model than the other planners:

- **It searches where the predictor is reliable.** LeWM samples Gaussian actions. On Cube its predicted latents sit
  at a nearest-neighbour distance of 14.9 from the data, against 5.3 for demonstration-like plans. ICSP decodes every
  imagined block from the predicted latent with a decoder trained on demonstrations, so its rollouts stay close to the
  data. The 16-dimensional skill code replaces 125 raw action numbers per 25 steps (Cube), which makes CEM's job
  easier.
- **It needs no new dynamics model and does not fine-tune the world model.** SkiMo plans with its own learned
  dynamics, which compound their own errors and throw away the pretrained predictor. ICSP's only dynamics is the
  frozen LeWM, whose accuracy along on-manifold plans holds for 20 blocks.
- **It plans to the goal, not to a proxy.** SAGE plans toward a generated subgoal 15 to 25 steps ahead, and LeFlow
  and LeWM score 5-block plans by their final distance. Errors in a generated subgoal, or a goal beyond 25 steps, are
  invisible to them. ICSP scores the real goal over the whole plan, up to 100 steps, with the cost that matches the
  success test.
- **It uses the time to goal without being given it.** The prior is conditioned on how far the goal is, which
  separates "move toward it now" from "first grasp, then transport". The deployable variant estimates this from the
  two images, so it needs exactly what LeWM gets: the current frame and the goal frame.
- **It is closed loop twice.** It is closed loop in imagination, decoding from predicted latents during the search,
  and closed loop in execution, decoding from real observations within a skill. Model-free policies are closed loop
  but have no model to look ahead with. Action-space planners look ahead but run 25 steps open loop.
- **It is small and cheap to train.** About 4.6 to 5.0M trained parameters, trained in under a minute, against 14.1M
  for LeFlow's and 34.3M for SAGE's released checkpoints.

## Results

All methods plan with the same frozen LeWM, train on the same 600k-frame latent bank (every evaluation episode
excluded; the released checkpoints were trained by their authors), use the environments' own success tests, and get at most LeWM's predictor budget per replan. Success is
averaged over 5 evaluation seeds (47 to 51, 50 episodes each) and 3 training seeds; the episode budget is twice the goal
offset. Every method, ICSP included, was tuned on separate design seeds (42 and 43). The baselines include a SPiRL-style skill prior with the same
planner, reimplementations of SAGE, LeFlow and SkiMo on frozen LeWM, LeFlow's released checkpoint, GCBC, GCIQL, HIQL, and
CEM, iCEM and MPPI variants. Full per-method numbers are in [`results/`](results/).

### One setting, all four tasks

Standard test, goal 100 steps ahead, budget 200 steps.

| Method | Time to goal | Cube | PushT | Reacher | TwoRoom | Mean |
|---|---|---|---|---|---|---|
| **ICSP est. k** | estimated | 98.4 | 68.1 | 68.3 | 98.8 | **83.4** |
| ICSP k-free | none | 98.5 | 69.2 | 59.5 | 99.1 | 81.6 |
| ICSP oracle k | true k | 99.1 | 75.6 | 73.6 | 98.3 | 86.6 |
| SPiRL-style skill prior | none | 98.4 | 49.7 | 64.1 | 90.7 | 75.7 |
| SAGE, est. k | estimated | 80.5 | 50.7 | 40.1 | 84.1 | 63.9 |
| SAGE, oracle k | true k | 71.1 | 42.7 | 52.3 | 98.7 | 66.2 |
| LeFlow (released checkpoint) | none | 84.4 | 16.0 | 74.4 | 78.0 | 63.2 |
| LeFlow (ours) | none | 81.5 | 18.1 | 70.4 | 77.7 | 61.9 |
| SkiMo | none | 97.2 | 12.9 | 52.9 | 75.2 | 59.6 |
| LeWM (CEM) | none | 62.0 | 10.8 | 66.8 | 10.8 | 37.6 |

### Average over tasks and offsets, per test

Means over the (task, offset) cells where every method ran. Cross-episode goals come from a different held-out
episode, stitching goals need parts of several training episodes, perturbation moves the object once mid-episode, and
the unknown-deadline test fixes the budget at 200 steps so that it no longer reveals `k`.

| Test (cells) | ICSP est. k | ICSP k-free | ICSP oracle k | SPiRL-style | SAGE est. k | SAGE oracle k | LeFlow (released) | LeFlow (ours) | SkiMo | LeWM |
|---|---|---|---|---|---|---|---|---|---|---|
| Standard (17) | **82.2** | 79.7 | 85.9 | 77.1 | 59.5 | 65.2 | 65.1 | 62.5 | 63.2 | 48.4 |
| Cross-episode (8) | **70.8** | 69.1 | 76.8 | 65.8 | 48.3 | 56.7 | 52.4 | 57.8 | 55.6 | 30.4 |
| Stitching (8) | **71.6** | 71.0 | 78.9 | 66.1 | 48.1 | 57.1 | 52.6 | 57.7 | 49.0 | 34.4 |
| Perturbation (4) | **60.0** | 55.1 | 63.2 | 53.7 | 49.4 | 43.8 | 46.1 | 43.5 | 37.3 | 35.2 |
| Unknown deadline (8) | 90.9 | 90.9 | - | 93.6* | 78.5 | - | 87.4 | 81.5 | 73.1 | 70.5 |
| All cells | **77.9** | 76.1 | 80.0 | 72.1 | 57.9 | 59.3 | 62.9 | 62.5 | 58.8 | 45.4 |

`-`: the method needs the true `k`, which this test hides. `*`: Cube and PushT only; on TwoRoom and Reacher the
SPiRL-style default horizon uses `k`. On the cells both ran, it and ICSP are tied.

Among methods that use no true time information, deployable ICSP ranks first on the standard, cross-episode, stitching
and perturbation tests and overall. On those four tests it leads SAGE, LeFlow and SkiMo by 10 to 23 points and the
SPiRL-style prior, which uses the same planner without closed-loop imagined rollouts, by 5 to 6 points. Most of that
margin comes from PushT and from longer goals. With an unknown deadline, ICSP and the SPiRL-style prior are tied and
LeFlow's checkpoint is 3.5 points behind.

### Per goal offset

Standard test, budget twice the offset. Δ is deployable ICSP minus the best other method in that cell that also uses
neither the true `k` nor the budget, picked on the evaluation seeds (which favours the baseline), with a hierarchical
paired bootstrap 95% interval; `*` marks an interval that excludes 0.

| Offset | Task | ICSP est. k | ICSP k-free | SPiRL-style | SAGE est. k | LeFlow (released) | SkiMo | LeWM | Δ vs best other (method) |
|---|---|---|---|---|---|---|---|---|---|
| 25 | Cube | 98.7 | 97.6 | 96.7 | 90.1 | 99.6 | 97.9 | 71.6 | -0.9 (LeFlow released) |
| 25 | PushT | 90.1 | 85.3 | 85.3 | 83.6 | 96.4 | 41.7 | 83.2 | -6.3* (LeFlow released) |
| 25 | Reacher | 66.5 | 56.9 | 61.1 | 39.9 | 56.0 | 55.9 | 62.0 | -7.5* (iCEM) |
| 25 | TwoRoom | 100.0 | 99.3 | 96.4 | 92.7 | 100.0 | 89.2 | 88.8 | 0.0 (HIQL) |
| 50 | Cube | 95.3 | 95.7 | 95.1 | 72.4 | 82.0 | 95.5 | 54.0 | -0.1 (HIQL) |
| 50 | PushT | 77.7 | 68.7 | 69.9 | 63.6 | 56.0 | 26.4 | 43.6 | +7.9 (SPiRL-style) |
| 50 | Reacher | 62.7 | 58.3 | 60.4 | 39.5 | 70.0 | 53.9 | 67.2 | -17.3* (iCEM) |
| 50 | TwoRoom | 99.3 | 99.9 | 94.5 | 88.5 | 99.2 | 84.0 | 52.8 | -0.7 (GCIQL) |
| 100 | Cube | 98.4 | 98.5 | 98.4 | 80.5 | 84.4 | 97.2 | 62.0 | 0.0 (SPiRL-style) |
| 100 | PushT | 68.1 | 69.2 | 49.7 | 50.7 | 16.0 | 12.9 | 10.8 | **+17.5*** (SAGE est. k) |
| 100 | Reacher | 68.3 | 59.5 | 64.1 | 40.1 | 74.4 | 52.9 | 66.8 | -10.5* (iCEM) |
| 100 | TwoRoom | 98.8 | 99.1 | 90.7 | 84.1 | 78.0 | 75.2 | 10.8 | -1.1 (GCIQL) |
| 150 | Cube | 96.9 | 97.3 | 96.8 | 56.9 | 30.4 | 96.0 | 16.0 | +0.1 (SPiRL-style) |
| 150 | PushT | 55.7 | 61.2 | 36.5 | 41.7 | 9.2 | 7.2 | 3.2 | **+14.0*** (SAGE est. k) |
| 150 | Reacher | 66.8 | 62.0 | 64.1 | 35.2 | 72.0 | 50.7 | 64.0 | -5.2 (LeFlow released) |
| 200 | Cube | 81.5 | 82.5 | 84.1 | 10.4 | 6.8 | 81.3 | 3.2 | -2.7 (SPiRL-style) |
| 200 | Reacher | 72.4 | 64.4 | 66.7 | 40.9 | 76.4 | 56.8 | 62.0 | -4.0 (LeFlow released) |

ICSP holds its success as the goal moves away, while the recent planners collapse. From offset 25 to 150, ICSP loses
1.8 points on Cube and 34 on PushT; LeFlow's released checkpoint loses 69 and 87, SAGE 33 and 42, and LeWM 56 and 80.
On PushT at offsets 100 and 150 ICSP beats every baseline by 14 to 18 points. It does not win everywhere. At offset 25
LeFlow's checkpoint is better on PushT, TwoRoom and Cube are at the ceiling for several methods, and on Reacher, where
the data are random exploration, short-horizon iCEM and LeFlow beat deployable ICSP by 4 to 17 points (oracle ICSP
reaches 73.6 to 80.1 there).

### On the published draws of SAGE and LeFlow

SAGE released its exact evaluation queries (3 seeds x 50 per horizon, PushT budget 2H, Cube budget H). ICSP was
retrained on SAGE's training split only, so no query episode is in its bank. SAGE's numbers are the authors' own
(`paper_results.json`, image-only SAGE).

| Cube, horizon H | 25 | 50 | 75 | 100 | 125 | 150 |
|---|---|---|---|---|---|---|
| ICSP est. k | 86.9 | **93.3** | **97.6** | **97.6** | **97.6** | **96.2** |
| SAGE (published) | 96.7 | 76.7 | 84.0 | 80.0 | 76.0 | 56.0 |

From H50 on, ICSP leads by 14 to 40 points (all intervals exclude 0). On SAGE's PushT queries, deployable ICSP trained
on 600k frames of SAGE's training split averages 73.7 against SAGE's 76.0 and oracle ICSP 77.0, with no significant
difference at any horizon; LeFlow's released checkpoint averages 35.6 and LeWM 30.1 on the same queries.

On LeFlow's own draws (goal 25 steps ahead, budget 50, seeds 44 to 46), deployable ICSP scores 99.6 on Cube, 90.7 on
PushT, 71.1 on Reacher and 100 on TwoRoom. LeFlow's paper reports 100, 95.2, 86.8 and 100; its released checkpoint
scores 100, 93.3, 60.0 and 100 in our harness. At this short horizon LeFlow and ICSP are both near the ceiling.

### Compute and model size

One H100, goal 100 steps ahead, 50 episodes. Plan time is solver time per episode, so planners that succeed sooner also
stop sooner. Peak memory includes the frozen LeWM.

| Method | Trained params | Training time / seed | Predictor blocks / replan | Plan time / episode, Cube / PushT | Peak GPU memory | Success, Cube / PushT |
|---|---|---|---|---|---|---|
| **ICSP est. k** | 4.6 to 5.0M | 30 to 45 s | 42,000 | 0.38 / 1.17 s | 0.66 GB | 98 / 72 |
| ICSP k-free, 13% budget | 3.0 to 3.3M | 20 to 35 s | 6,020 | 0.09 / 0.29 s | 0.65 GB | 96 / 30 |
| SPiRL-style | 2.6 to 2.8M | 16 to 30 s | 42,000 | 0.42 / 1.51 s | 0.65 GB | 98 / 52 |
| SAGE est. k (ours) | 7.8 to 9.0M | 60 to 65 s | 30,500 to 34,500 | 0.61 / 1.47 s | 0.45 GB | 78 / 48 |
| SAGE (released) | 34.3 to 34.5M | - | - | - | - | - |
| LeFlow (released) | 14.1M | - | 320 | 0.03 / 0.07 s | 0.28 GB | 88 / 14 |
| LeFlow (ours) | 6.0M | 220 to 250 s | 45,000 | 0.70 / 2.01 s | 0.42 GB | 80 / 18 |
| SkiMo | 5.1 to 5.4M | 50 to 80 s | 0 (own dynamics) | 0.02 / 0.05 s | 0.35 GB | 98 / 20 |
| LeWM (CEM) | 0 | - | 45,000 | 0.91 / 1.80 s | 0.42 GB | 62 / 14 |

ICSP's trained model is about 3 and 7 times smaller than the released LeFlow and SAGE checkpoints and trains in under a
minute. At the same predictor budget it plans 1.5 to 2.4 times faster per episode than LeWM, because it needs fewer
replans. The skill decoder costs about 1.5M MACs per block next to roughly 32M for the frozen predictor. With a single
CEM iteration (13% of LeWM's budget) ICSP still reaches 95.5% on Cube-100 and 76.8% on Cube-200, against 62.0% and 3.2%
for LeWM at its full budget, in a tenth of the time. LeFlow's checkpoint and SkiMo plan 12 to 23 times faster than ICSP
because they hardly use the world model, and that is where they lose: 14 to 20% on PushT-100 against ICSP's 72% (seed 47). ICSP
needs about 0.2 GB more peak memory than LeWM, for its 20-block rollouts.

### Ablations

Oracle-k ICSP, one change per row (seeds 47 to 51).

| Variant | Cube-50 | Cube-100 | PushT-50 | PushT-100 | TwoRoom-100 | Reacher-50 |
|---|---|---|---|---|---|---|
| Full ICSP | 97.6 | 99.1 | 77.7 | 75.6 | 98.3 | 79.3 |
| Terminal cost instead of closest approach | 95.5 | 96.3 | 61.9 | 58.5 | 82.3 | 53.1 |
| Random shooting instead of CEM | 93.2 | 93.6 | 68.7 | 63.2 | 92.4 | 58.7 |
| Execute the best sample, not the elite mean | 94.1 | 96.4 | 74.9 | 71.9 | 96.8 | 68.4 |
| The other prior type | 85.3 | 94.1 | 73.2 | 64.3 | 99.7 | 20.4 |
| Open-loop execution of the skill | 92.0 | 96.3 | 75.5 | 75.6 | n/a | n/a |

The closest-approach cost matters most: it is worth 15 to 26 points on PushT, TwoRoom and Reacher. Choosing the prior type from
the data's action autocorrelation picks the better one on five of the six settings.

### Where the numbers come from

Every number above can be recomputed from the per-run JSON files in `results/`.

| File | Contents |
|---|---|
| `results/HEADLINE.md` | the success tables above, from `scripts/headline.py` |
| `results/COMPARISON.md` | SAGE's queries, LeFlow's draws, compute, budget sweep and training-data check, from `scripts/compare.py` |
| `results/summary_<task>.md` | every method, ablation and test per task with paired bootstrap tests, from `scripts/report.py` |
| `results/IMPLEMENTATION.md` | what each method's code does, tuning grids and known deviations |
| `results/REFERENCE_NUMBERS.md` | published numbers, success tests and where reproductions differ |

## Quickstart

### 1. Install

```bash
git clone https://github.com/Gokul-Rajaraman/icsp-planning-world-models.git
cd icsp-planning-world-models
uv venv --python=3.10 && source .venv/bin/activate
uv pip install -r requirements.txt
```

A CUDA GPU is required. Mujoco renders headless through EGL (`MUJOCO_GL=egl` is set by the scripts).

### 2. Get the LeWM data

Download the datasets from the [LeWM collection on Hugging Face](https://huggingface.co/collections/quentinll/lewm) and
extract them under `$STABLEWM_HOME/datasets` (default `~/.stable-wm/datasets`), at the paths the configs expect:

| Task | Dataset file |
|---|---|
| cube | `ogbench/cube_single_expert.h5` |
| pusht | `pusht_expert_train.h5` |
| tworoom | `tworoom.h5` |
| reacher | `dmc/reacher_random.h5` |

The checkpoints (`quentinll/lewm-{cube,pusht,tworooms,reacher}`) download automatically on first use.

### 3. Encode the training data

```bash
python scripts/build_bank.py cube        # ~600k frames -> banks/cube_long.pt
```

By default the episodes used by evaluation seeds 42 to 51 are excluded, so one bank serves both seed sets.

### 4. Plan and evaluate

```bash
python scripts/evaluate.py cube --method icsp --k est --horizon nominal --offset 100 --seeds 47-51 --train_seeds 0   # deployable
python scripts/evaluate.py cube --method icsp --k none --horizon max --offset 100 --seeds 47-51 --train_seeds 0    # k-free
python scripts/evaluate.py cube --method lewm --offset 100 --seeds 47-51
python scripts/report.py       # results/results.csv and results/summary_<task>.md
python scripts/headline.py     # results/HEADLINE.md
```

The first run of a learned method trains its components (`scripts/train.py` trains them ahead of time) and caches them
in `banks/`. The goal is the frame `--offset` steps ahead in a held-out episode and the episode budget is twice that.
`--test` selects the cross-episode, stitching, perturbation or SAGE-query tests. Add `--video videos/` to save one mp4
per episode, then `python scripts/make_gifs.py videos/<run> out.gif` to tile a few of them into a GIF.

## Repository layout

```
icsp/priors.py      closed-loop and open-loop skill priors (conditional VAEs) and their training
icsp/planner.py     ICSP solver: CEM over chained skill codes with imagined closed-loop rollouts; group-A planners
icsp/policy.py      receding-horizon policy with closed-loop skill execution
icsp/baselines.py   GCBC, GCBC-warm, GCBC-seeded, retrieval and other learned-prior baselines
icsp/gcrl.py        GCIQL and HIQL on frozen latents
icsp/neighbours.py  SAGE, LeFlow and SkiMo reimplementations on frozen LeWM
icsp/released.py    wrapper that runs LeFlow's released checkpoint
icsp/tests.py       cross, stitch, perturb and SAGE-query test pairs
icsp/diag.py        predictor-call counting, timing, peak memory and off-manifold diagnostics
icsp/common.py      task table, evaluation episodes, LeWM loading, latent bank
scripts/            build_bank, train, evaluate, make_pairs, report, compare, headline, make_gifs
configs/eval/       environment and evaluation configs from LeWM
results/            per-run results and the tables above
```

## Acknowledgements

This work builds on [LeWorldModel](https://github.com/lucas-maes/le-wm) by Maes, Le Lidec, Scieur, LeCun and
Balestriero, and on [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel). The SAGE and LeFlow
comparisons use the authors' released query manifests, results and checkpoints. The files in
`configs/eval/` come from the LeWM repository (MIT license).

## License

MIT
