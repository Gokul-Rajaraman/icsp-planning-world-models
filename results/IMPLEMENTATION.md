# Implementation details: ICSP and every baseline

This file describes what the code does, method by method, so that each number in `summary_<task>.md` can be traced to
its implementation and checked. Paths are relative to the repository root. Numbers like `planner.py:166` are line
numbers in the current working tree.

Contents

1. Shared setup (frozen LeWM, data, bank, evaluation protocol, budget accounting)
2. ICSP
3. Group A: training-free planners
4. Group B: learned prior or policy plus LeWM planning
5. Recent planners on frozen LeWM: SAGE, LeFlow (ours and the authors' checkpoint) and SkiMo (group D); LePlanner
   is kept in the code but dropped from the comparison
6. Group C: model-free references
7. Hyperparameter tuning and the selected configurations
8. Which runs make up each table
9. Test construction (standard, cross, stitch, perturb, unknown deadline)
10. Statistics and the summary tables
11. Measured compute per replan
12. Known deviations and things worth checking
13. Reproducing one number

---

## 1. Shared setup

### 1.1 World model

Every method uses the released LeWM checkpoint for the task, frozen (`common.py:82`, `load_lewm`):

| task | checkpoint | latent | action block |
|---|---|---|---|
| Cube | `quentinll/lewm-cube` | 192-d | 5 env steps |
| PushT | `quentinll/lewm-pusht` | 192-d | 5 |
| TwoRoom | `quentinll/lewm-tworooms` | 192-d | 5 |
| Reacher | `quentinll/lewm-reacher` | 192-d | 5 |

`requires_grad_(False)` is set on the whole model and nothing ever calls an optimizer on it. Observations are 224 px
frames with ImageNet normalisation (`common.py:77`). A latent is `J.encode({"pixels": x})["emb"][:, -1]`.

One predictor step (`planner.py:111`, `_step`, and the same pattern in `neighbours.py:48`, `baselines.py` and
`diag.py`): the action sequence so far goes through `J.action_encoder`, then
`J.predict(latents[:, -3:], action_emb[:, -3:])[:, -1:]` returns the next block latent, which is appended. The history
size is 3 blocks everywhere.

Actions are planned in normalised units. `fit_scalers` (`common.py:64`) fits a per-dimension `StandardScaler` on the
dataset's action column, as LeWM's own evaluation does; the policy applies `inverse_transform` before sending actions
to the environment (`policy.py:84`). One "block" is `fs = 5` consecutive actions, so a block action vector has
`5 × A` entries.

### 1.2 Data and the latent bank

Every learned component in every method trains on one file per task, `banks/<task>_long.pt`, written by
`scripts/build_bank.py`. It holds, for each kept frame, the frozen LeWM latent `Z` (fp16), episode id `ep`, step index
`step` and the normalised action `act`.

Construction (`build_bank.py:20`):

1. `excluded_episodes` (`common.py:131`) lists every episode that `eval_episodes` would pick for seeds 42 to 51 (design
   and eval seeds) at every offset in `task_offsets(task)` (25, 50, 100, 150, 200). Those episodes are
   dropped.
2. Frames of the remaining episodes are encoded in file order until 600,000 frames are kept, then a trailing partial
   episode is dropped.

| task | dataset frames | episodes | held out | bank frames | lag-1 action autocorr. | prior mode |
|---|---|---|---|---|---|---|
| Cube | 2,010,000 | 10,000 | 1,006 | 600,186 | 0.878 | feedback |
| PushT | 2,336,736 | 18,685 | 1,932 | 600,346 | 0.872 | feedback |
| TwoRoom | 920,809 | 10,000 | 1,369 | 600,241 | 0.062 | chunk |
| Reacher | 2,010,000 | 10,000 | 1,006 | 600,186 | -0.001 | chunk |

The bank is the first 600k eligible frames in file order, not a random subset. All methods share it, so this affects
every method equally, ICSP included: ICSP's prior, SPiRL, SkiMo and every other learned component see 26 to 65% of
the eligible data. Released checkpoints (LeFlow, SAGE) were trained by their authors on a 90% split of the full
dataset, not on this bank.

Split bank (`banks_sagesplit/`, used for the SAGE comparison and the bank-size check): `build_bank.py --split
<SAGE split json> --split_key train --max_frames 0` keeps every frame of SAGE's released train split
(`ext/SAGE/data/splits/{pusht_episode_split_seed42, ogbench_cube_single_split_seed42}.json`) that is not also an
episode of our seeds 42 to 51 (the `excluded_episodes` rule above still applies). SAGE's test queries are therefore
never in it.

600k split bank (`banks_split600k/`, PushT only): the same split filter with `--max_frames 600000`, i.e. the main
bank's 600k file-order rule applied to SAGE's split (601,201 frames). The full split bank broadens ICSP's prior (KL
about 24 vs 14 on either 600k bank) under hyperparameters tuned on the 600k bank, and costs ICSP 20 to 26 points at
offsets 100 and 150 on our own draws. The 600k split bank reproduces the main bank's numbers (74.8 vs 75.6 at offset
100, 63.7 vs 62.5 at 150), so for PushT the comparison on SAGE's queries is reported with both banks; ICSP, SPiRL and
SkiMo are trained on each.

Cross-episode and stitching goals come only from held-out episodes (section 9), so goal images are never in the bank
either.

### 1.3 Evaluation protocol

`scripts/evaluate.py` is the only entry point. A run is one (method, flags, task, test, offset, train seed, eval seed)
and writes `results/<task>/<test>_off<offset>_b<budget>/<name>/ts<train_seed>_es<eval_seed>.json`.

- Start states: `eval_episodes` (`common.py:109`) reproduces LeWM's sampler. It lists every dataset row whose episode
  still has `offset` steps left, draws 50 of them with `np.random.default_rng(seed).choice(len(valid) - 1, 50,
  replace=False)` (the `- 1` is in LeWM's code and is kept), and sorts them.
- Goal: the dataset frame `offset` steps later in the same episode (standard test). The environment is reset to the
  start's simulator state and the goal's privileged state is set as the target, through the callables in
  `configs/eval/<task>.yaml`.
- Episode budget: `2 × offset` steps unless `--budget` is given. The environment terminates on success
  (`terminate_at_goal`), so success means the goal was reached at any step within the budget. `evaluate_pairs`
  (`common.py:143`) records the success flag and the first success step per episode.
- Seeds: eval seeds 47 to 51 (5 × 50 = 250 episodes per train seed); training seeds 0, 1, 2 for every learned
  component; training-free methods run once (train seed recorded as -1). Design seeds 42 and 43 are used only for
  tuning (section 7).

### 1.4 Budget accounting and diagnostics

The predictor budget per replan is LeWM's own: 300 samples × 30 CEM iterations × 5 blocks = 45,000 block evaluations
(`LEWM_BUDGET`, `planner.py:32`).

The budget is measured, not assumed. `BlockCounter` (`diag.py:13`) wraps `jepa.predict` and adds the batch size on
every call, so any predictor call made by any method (proposal rollouts, warm starts, final decodes) is counted.
`PlanDiag` (`diag.py:58`) wraps every solver and records per replan:

- `blocks_per_replan`: counted predictor blocks divided by the number of env solves;
- `wall_per_replan`: GPU-synchronised wall-clock of `solve`;
- `nn_plan`: the returned plan is rolled through the predictor (with the counter paused) and each predicted latent's
  squared distance to the nearest of 100,000 random bank latents (`BankNN`, `diag.py:37`) is averaged;
- `nn_real`: the same distance for the real observed latent, as a reference;
- `wall_total`: summed solve time over the run (planning time per episode = `wall_total / n_episodes`);
- `peak_mem_gb`: `torch.cuda.max_memory_allocated()` during `solve`, reset before each solve (`diag.py:79-82`). It
  includes the frozen LeWM weights and activations, so it is the total planning footprint, not the method's own.

---

## 2. ICSP

Code: `icsp/priors.py` (prior), `icsp/planner.py` (search), `icsp/policy.py` (execution), assembled in
`evaluate.py:108-131`.

### 2.1 Skill prior

A conditional VAE over a chunk of `Hc = 5` blocks (25 env steps) of normalised actions, trained on bank latents.

Condition: `c = [z_goal, log1p(k) / 5.3]` (`goal_time_cond`, `priors.py:21`), where `k` is the number of steps from the
chunk start to the goal.

Two decoders, chosen by a data statistic (`train.py:37`): if the lag-1 autocorrelation of dataset actions within
episodes (`common.py:211`) is above 0.5 the data is behavioural and the feedback prior is used, otherwise the chunk
prior.

| | FeedbackSkillPrior (Cube, PushT) | ChunkPrior (TwoRoom, Reacher) |
|---|---|---|
| code size `dz` | 16 | 64 |
| encoder | MLP([z_0, c, whole chunk]) → (μ, log σ²) | same |
| decoder | block j: MLP([z_j, c, u, onehot(j)]) → one block | MLP([z_0, c, u]) → whole chunk |
| file | `priors.py:46` | `priors.py:30` |

Every MLP here is `Linear(·, 1024), GELU, Linear(1024, 1024), GELU, Linear(1024, ·)` (`priors.py:26`).

Training (`train_prior`, `priors.py:71`):

- Sample 4096 start indices `i` whose next 25 frames lie in the same episode, contiguous.
- Hindsight goal: `k ~ U{25, …, 150}`, `j = i + k`, kept only if `j` is in the same episode and exactly `k` steps later.
  Condition from `Z[j]` and `k`.
- Feedback decoder: block `j` is decoded from the observed bank latent `Z[i + 5j]` (teacher forcing on real latents).
- Loss: `Σ (recon − chunk)² / A + 0.03 · KL(q(u) ‖ N(0, I))`.
- 8,000 steps, AdamW lr 3e-4, weight decay 1e-4, cosine schedule, seed = train seed.

Variants built from the same function: `prior_nok` (condition is `z_goal` only), `spirl` (no condition at all),
`prior_H3` and `prior_H8` (3 or 8 blocks per code), `prior_alt` (the other decoder).

### 2.2 Steps-to-go regressor (for the k-estimated variants)

`KRegressor` (`priors.py:113`): MLP on `[z, z_goal, z_goal − z]` predicting `log1p(k)/5.3`, trained with MSE on bank
pairs with `k ~ U{5, …, 200}` in the same episode (8,000 steps, same optimiser). At test time
`k̂ = expm1(5.3 · max(0, output))`. It sees only the two latents.

### 2.3 Search (`Planner.solve`, `planner.py:166`)

ICSP's settings: `decision='codes'`, `update='cem'`, `cost='min'`, `select='mean'`, horizon mode `deadline` for
feedback priors and `nominal` for chunk priors.

1. Encode the current frame `z_0` and the goal frame `z_g`.
2. Steps-to-go `k_0` (`_k0`, `planner.py:95`): oracle `offset − elapsed`; `none`; or `est` from the regressor.
3. Planning horizon in blocks `H` (`planner.py:176-185`):
   - `deadline`: `T_left = budget − elapsed`;
   - `nominal`: `T_left = k_0`;
   - `max`: `H = 20` regardless of k and budget;
   - then `H = clamp(ceil(T_left / 5), 5, 20)`.
   So the longest plan is 20 blocks (100 env steps) at every offset.
4. A plan is a chain of `C = ceil(H / 5)` codes, one per chunk. Chunk `c` is conditioned on
   `k_c = max(k_0 − 25c, 25)` (`_cond`, `planner.py:102`).
5. Rollout (`_roll`, `planner.py:117`): for a feedback prior, each block is decoded from the latent the predictor has
   just produced, then fed to the predictor. For a chunk prior, the whole chunk is decoded from the latent at the chunk
   start, then its 5 blocks go through the predictor.
6. Cost (`_costs`, `planner.py:151`): `min_h ‖z_h − z_g‖²` over the plan's blocks (`min`), or the last block's distance
   (`last`). Blocks beyond an env's own `H` are masked when envs of different `H` share a batch.
7. CEM: `N(μ, σ²)` over codes with `μ = 0`, `σ = var_scale`; 300 samples, sample 0 is always the current mean; the
   `topk` lowest-cost samples set the new mean and std (std floored at 1e-3).
8. Iteration count from the budget: `iters = max(1, (45,000 − H) // (300 · H))`. The `− H` reserves the final decode
   rollout. H = 5 gives 29 iterations; H = 20 gives 7.
9. Output: the final CEM mean is decoded once more through the predictor to produce the action plan.

### 2.4 Execution (`ICSPPolicy`, `policy.py:13`)

- The policy replans when its action buffer is empty. It executes `receding_horizon = 5` blocks (25 steps), i.e. the
  first skill.
- With a feedback prior (`exec='closed'`, the default), at each block boundary inside the skill the current frame is
  re-encoded and the next block is decoded from the real latent with the chosen code and condition
  (`_feedback`, `policy.py:20`). `--exec open` turns this off (an ablation).
- The solver is told the elapsed episode time (`hist_t`) so `k_0` and the deadline horizon are correct after replans.

### 2.5 ICSP variants in the tables

| row name | flags | what it knows about time to goal |
|---|---|---|
| `icsp` | defaults | oracle k (prior condition); feedback tasks also take the horizon from the budget (2k) |
| `icsp,k=none,horizon=max` | `--k none --horizon max` | nothing: prior without k input, fixed 20-block horizon |
| `icsp,k=est,horizon=nominal` | `--k est --horizon nominal` | k regressed from the two latents |
| `icsp,k=none` | `--k none` | no k in the prior, but the deadline horizon still reveals the budget |

---

## 3. Group A: training-free planners

All except `lewm` and `retrieval` use the same `Planner` class as ICSP with `decision='actions'` (raw action blocks,
`dz = 5 × A`). Main-table runs use each method in four cost/horizon combinations (`--cost last|min` ×
`--horizon short|deadline`), plus `--horizon max` for `cem`.

| method | implementation | details |
|---|---|---|
| `lewm` | `swm.solver.CEMSolver` + `LeWMCost` (`baselines.py:50`) | LeWM's own planner: 300 samples, 30 iterations, top 30, horizon 5 blocks, terminal latent cost, executes 5 blocks |
| `cem` | `Planner`, `update='cem'` | Gaussian CEM over action blocks, same update rule as ICSP |
| `icem` | `Planner`, `update='icem'` | colored noise with power `1/f^β` along time; population `300 · 1.25^(−it)` (at least 2·topk) until the budget is spent; 30% of elites carried to the next iteration; momentum 0.1 on mean and std; the previous plan, shifted by 5 blocks, seeds the mean at the next replan |
| `mppi` | `Planner`, `update='mppi'` | weights `softmax(−(c − c_min) / (T · (mean(c) − c_min)))`, mean update only, fixed `σ = mppi_sigma` |
| `cem_bank` | `Planner`, `init='bank'` | first iteration: samples 1..299 are the H-block action segments that follow the 299 bank frames nearest `z_0` (from a fixed 200k-frame subset), zero-padded at episode ends (`BankSegments`, `planner.py:49`) |
| `cem_manifold` | `Planner`, `nn_lambda > 0` | cost + λ × mean over the plan of the NN distance of predicted latents to the bank (100k reference latents) |
| `retrieval` | `RetrievalSolver` (`baselines.py:280`) | among the M bank frames nearest `z_t` (full bank), and their futures 5 to 200 steps later in the same episode, picks the (start, future) pair minimising `‖z_i − z_t‖² + ‖z_j − z_g‖²` and executes the recorded block at `i`; replans every block; no predictor calls |

`horizon='short'` is 5 blocks; `deadline` is the remaining budget (which is `2k − elapsed` in the standard protocol, so
it is reported as using k); `max` is 20 blocks.

---

## 4. Group B: learned prior or policy plus LeWM planning

### 4.1 GCBC (shared by GCBC-warm, GCBC-seeded and the model-free GCBC)

`GCBC` (`baselines.py:84`): MLP with three hidden layers of 1024 (GELU) on `[z, z_g, z_g − z]`, plus
`log1p(k)/5.3` when `use_k`. Output: one block of normalised actions.

Training (`train_gcbc`, `baselines.py:98`): bank pairs with `k ~ U{5, …, kmax}` in the same episode; target is the
recorded block at `i`; MSE; 6,000 steps, batch 4096 candidates, AdamW 3e-4, cosine. `kmax` is tuned in {50, 100, 200}
at offset 50; at longer offsets the main and long runs use `max(tuned kmax, offset)` so test goals are inside the
training range (`gen_queue.py`, `kmax_at`).

### 4.2 GCBC-warm (`gcbc_warm`)

`BCWarmSolver` (`baselines.py:210`): the GCBC policy is rolled 5 blocks through the frozen predictor from `z_0`
(each block's action from the predicted latent, `bc_plan`, `baselines.py:144`); that plan is the initial mean of
LeWM's CEM (`swm.solver.CEMSolver`, terminal cost, 300 × 30, horizon 5). With `--use_k`, the GCBC is k-conditioned
with `k = offset − elapsed`, decreasing by 5 per block.

### 4.3 GCBC-seeded (`gcbc_seeded`, TD-MPC style)

`PiMixCEM` (`baselines.py:169`): LeWM's CEM where, in every iteration, samples 1 to `n_pi` are replaced with `n_pi`
GCBC plans rolled through the predictor (the first noiseless, the others with Gaussian action noise `pi_noise`).
Sample 0 is the current mean. Cost is LeWM's terminal cost.

### 4.4 SPiRL-style (`spirl`)

The skill prior of section 2.1 without goal or k (`use_goal=False`), searched with exactly ICSP's planner (codes,
`min` cost, deadline/nominal horizon). The `--horizon max` row uses the fixed 20-block horizon and no time
information. This is the closest prior work: the only difference from ICSP is the condition of the prior.

### 4.5 TAP-style discrete codes (`vq`)

`VQPrior` (`priors.py:149`): VQ-VAE over 5-block chunks. Encoder MLP([z_0, chunk]) → 64-d, codebook of 512, decoder
MLP([z_0, code]) → chunk, plus a categorical prior MLP(z) → logits. Straight-through estimator, commitment 0.25, dead
codes re-seeded from the batch every 1,000 steps; 8,000 VQ steps, then 4,000 prior steps (cross-entropy on the encoded
tokens). No goal or k input.

Search (`decision='vq'`): a categorical distribution over tokens per chunk. In the first iteration tokens are sampled
sequentially from the learned prior at the imagined latent of each chunk; afterwards each chunk's distribution is
updated as `(1 − s) · p + s · elite frequency` (`vq_smooth = s`). `select='mean'` decodes the argmax tokens.
Cost `min`, same horizon rule as ICSP.

### 4.6 ICSP prior without search (`prior_mean`, `prior_bon`)

`PriorSolver` (`baselines.py:235`). Same prior and same condition as ICSP, no world model at all.

- `prior_mean`: executes the code `u = 0`.
- `prior_bon`: draws N codes from `N(0, I)`, decodes each (feedback blocks decoded from `z_0`), scores it by the prior's
  own negative free energy (re-encode, re-decode, reconstruction error + 0.03 KL), executes the best.

With a feedback prior the policy still re-decodes blocks from real observations, as in ICSP.

---

## 5. Recent planners on frozen LeWM

Code: `icsp/neighbours.py`. All components train on the same bank and frozen latents with train seeds 0 to 2.
Deviations from the papers are listed in section 12.

### 5.1 SAGE (arXiv 2607.17973)

Model (`neighbours.py:68`):

- Subgoal generator `G(z_t, z_g, Δ/200, τ/25)` predicts a residual on `z_g` for the latent `τ` steps ahead.
- An 8-mode diagonal GMM option prior over up to 5 blocks of actions, conditioned on `[z_t, z_g, Δ, τ, z_subgoal]`.
- Both are 3-hidden-layer MLPs (1024).

Training (`train_sage`, `neighbours.py:91`), two stages of 8,000 steps each:

- Offsets `Δ` come from SAGE's balanced set {15, …, 150} plus 175 and 200; `τ ∈ {15, 20, 25}`, capped at `Δ`.
- `G`: smooth-L1 (β 0.05) + 0.1 × (1 − cosine) to the true latent at `i + τ`.
- Option prior: trained on the generated subgoals (the paper's Gen100 setting). Loss: masked mixture NLL over the first
  `τ/5` blocks + 0.05 × the best component's MAE.
- Gradient clipping 1.0.

Solver (`SAGESolver`, `neighbours.py:149`):

- `Δ` is the remaining offset: oracle `offset − elapsed`, or with `--k est`, from the steps-to-go regressor.
- `τ`: oracle mode follows SAGE's published PushT execution schedule for the offset (`sage_schedule`). Estimated mode
  uses `τ = 15` if `Δ > 50`, else 25.
- Target: the generated subgoal, or `z_g` itself once `Δ ≤ τ`.
- 300 candidates from the GMM (candidate 0 = the mean of the top mode), 30 CEM iterations, top 30, cost
  `‖z_τ − target‖²` from a frozen-LeWM rollout.
- Executes the final mean for `τ/5` blocks, then replans.

### 5.2 LeFlow (arXiv 2608.24855)

Model (`neighbours.py:217`):

- Rectified-flow velocity field over the 4 interior block latents of a 5-block path whose endpoints are clamped to
  `(z_0, z_g)`. MLP with 4 hidden layers of 1024 and LayerNorm, plus a 64-d sinusoidal time embedding.
- Inverse-dynamics decoder MLP([z_a, z_b, z_b − z_a]) → one block of actions.

Training (`train_leflow`, `neighbours.py:239`), 20,000 steps, batch 1024, AdamW 1e-4, cosine. The loss sums:

- the flow-matching loss;
- the inverse-dynamics MSE on a random block of the window;
- 0.1 × a consistency loss: the decoded action, pushed through the frozen predictor, must land on `z_b`.

The `flow_kmax` setting chooses the goal range:

- `flow_kmax = 25` (paper): the endpoint is the latent 5 blocks ahead.
- `flow_kmax = 150`: the endpoint is a far goal up to 150 steps ahead, while the interior is still the next 4 block
  latents. This is our long-offset adaptation.

Solver (`LeFlowSolver`, `neighbours.py:274`):

- Sample `n_prop` paths with 16 Euler steps and decode actions by inverse dynamics.
- Roll each through the frozen predictor and execute the one whose final latent is closest to `z_g` (5 blocks).
- `n_prop = 9000` uses exactly 45,000 predictor blocks.

### 5.3 LePlanner (arXiv 2609.13845), dropped

Dropped from the comparison: the published numbers could not be matched with a reimplementation and no checkpoint is
released. The code and its earlier results are kept for reference only.

Model (`neighbours.py:318`):

- Transformer planner (d 256, 8 heads, 4 layers per stack) emits 5 action blocks from `[z_0, z_g]`. Actions are
  bounded with `tanh` into the bank's per-dimension action range.
- K = 3 refinements. Each reads the frozen-LeWM rollout of the current plan (latents, residual to goal, distances) and
  adds a gated update to the plan tokens.

Training (`train_leplanner`, `neighbours.py:354`): through the frozen predictor, 20,000 steps, batch 128, OneCycle
lr 3e-4.

- Objective at each refinement level: arrival distance at block `q`, plus 0.5 × the mean distance over later blocks
  ("hold").
- Deep supervision: level k is weighted ∝ 2^k.
- Support penalty: 0.01 × ReLU(r − c95), where r is the negative log-likelihood of each block under a 16-component GMM
  behaviour density, and c95 is its 95th percentile on 5% held-back bank episodes.
- Goal-offset curriculum `q ≤ 2 → 3 → max(5, qmax)` blocks at 25% and 50% of training. With `qmax = 30`, goals beyond
  5 blocks score only the terminal distance (our long-offset adaptation).

Solver (`LePlannerSolver`, `neighbours.py:410`): one forward pass (4 rollouts of 5 blocks = 20 predictor blocks);
executes the first `lp_m` blocks (1 or 5, tuned).

### 5.4 LeFlow, authors' checkpoint (`leflow_rel`, `icsp/released.py:18`)

- Weights: `ext/ckpt/leflow/<task>/latent_planner.pt` from the LeFlow repository (13.31M flow + 0.83M inverse
  dynamics = 14.1M parameters), loaded with `weights_only=True`. One model, so train seed is recorded as -1.
- Runs the authors' own `LatentPlannerRuntime` and `LearnedLatentPathSolver` (`ext/LeFlow/latent_planner.py`) with
  their eval settings: `score_mode = rollout_goal`, history 3, 16 flow steps, 64 samples, horizon 5 blocks, receding
  horizon 5. Our frozen LeWM object is passed in as its world model, so every predictor call goes through
  `BlockCounter` (320 blocks per replan).
- The authors trained it on a random 90% of the full dataset, which may include our eval episodes. Any leak favours
  LeFlow.

### 5.5 SAGE's exact queries (`--test sage`, `tests.py:115`)

`sage_pairs(task, seed, H)` reads SAGE's released query manifests (`ext/SAGE/data/manifests/<task>/seed<s>/h<H>.json`,
seeds 32, 42 and 52, H in 25 to 150, 50 queries each) and returns their (episode, start frame, goal frame = start +
H) triples. The mapping was checked: for all 36 manifests the number of valid start rows equals the manifest's count
and no goal frame is out of range. Budget is SAGE's: 2H steps on PushT, H on Cube. Learned components for these runs
are trained on the split bank (section 1.2). SAGE's own official evaluator was not run; its rows come from the
authors' `data/paper_results.json`.

### 5.6 SkiMo (arXiv 2207.07560), reported as group D

SkiMo plans with its own learned dynamics model, which the benchmark's fairness rule forbids for the main comparison.
It is reported separately for reference.

Components:

- Skill prior: the SPiRL prior of section 4.4 (no goal, no k).
- Skill dynamics `z' = z + f(z, u)` (MLP, 3 hidden layers of 1024 with LayerNorm, `neighbours.py:424`). Trained on
  the posterior-mean codes of recorded chunks under the frozen SPiRL encoder, with a 3-skill open-loop chained MSE
  (8,000 steps).

Solver (`SkiMoSolver`, `neighbours.py:463`):

- CEM over chains of `skimo_h` codes, scored only by the learned dynamics (0 LeWM calls). Cost: `min` or `last`
  distance to `z_g`.
- Settings: 300 samples, 30 iterations, top 30.
- Executes the first skill (5 blocks), closed loop with the feedback decoder.

---

## 6. Group C: model-free references (no planning)

All three are executed closed loop, one block per step of the policy, by re-encoding the current frame
(`GCBCSolver`, `baselines.py:123`; `GCRLSolver`, `gcrl.py:173`).

| method | model | training |
|---|---|---|
| `gcbc`, `gcbc,k` | GCBC of section 4.1 | as above |
| `iql` (GCIQL) | twin Q(z, a, g), V(z, g), actor π(a \| z, g); MLPs 4 layers of 512 with LayerNorm (`gcrl.py:29`) | 30,000 steps, batch 1024, Adam 3e-4, target EMA 0.005; one MDP step = one block; reward 0 at the goal and −1 otherwise; γ 0.99; V by expectile τ against target Q; Q to r + γV(next); actor by AWR with weight `exp(α(Q − V))` clipped at 100 |
| `hiql` | twin V(z, g); high-level π_h(z, g) → subgoal latent 5 blocks ahead; low-level π_l(z, w) → action (`gcrl.py:44`) | same optimiser; V by IVL expectile; π_h weighted by `exp(α(V(z_{t+K}, g) − V(z, g)))`, π_l by `exp(α(V(z', w) − V(z, w)))`; subgoal K = 5 blocks, given directly as a frozen latent |

Goal relabelling follows OGBench (`_Sampler`, `gcrl.py:65`):

- Value goals mix the current state (p 0.2), a geometric future of the same trajectory (p 0.5) and a random bank
  state (p 0.3).
- Actor goals are uniform futures of the same trajectory.

---

## 7. Hyperparameter tuning

Rule (`gen_queue.py`, `TUNE`, `tuned`):

- Each method gets a grid of at most 6 configurations, including its default.
- Every configuration is run on design seeds 42 and 43 (2 × 50 episodes), offset 50, train seed 0.
- The highest mean success wins; ties go to the default.
- Eval seeds 47 to 51 are never used for selection. The one exception is the "best baseline" column of the headline
  table (section 10), and that exception favours the baselines.

Grids:

| method | grid |
|---|---|
| lewm, cem, cem_bank, spirl, icsp | `var_scale` ∈ {0.5, 1, 2} × `topk` ∈ {15, 30} (gcbc_warm uses var_scale {0.25, 0.5, 1}) |
| icem | `icem_beta` ∈ {1, 2, 3} × `var_scale` ∈ {0.5, 1} |
| mppi | `mppi_temp` ∈ {0.03, 0.1, 0.3} × `mppi_sigma` ∈ {0.5, 1} |
| cem_manifold | `nn_lambda` ∈ {0.1, 0.3, 1, 3, 10, 30} |
| retrieval | `ret_m` ∈ {16, 64, 256, 1024, 4096} |
| gcbc_seeded | `n_pi` ∈ {24, 96} × `pi_noise` ∈ {0.1, 0.3, 0.6} |
| vq | `vq_smooth` ∈ {0.3, 0.5, 0.8} × `select` ∈ {mean, best} |
| prior_bon | `bon_n` ∈ {10, 100, 1000} |
| gcbc / gcbc_k | `bc_kmax` ∈ {50, 100, 200} |
| iql, hiql | `alpha` ∈ {1, 3, 10} × `tau` ∈ {0.7, 0.9} |
| sage | `topk` ∈ {30, 15} |
| leflow | `n_prop` ∈ {64, 1024, 9000} × `flow_kmax` ∈ {25, 150} |
| leplanner | `lp_m` ∈ {1, 5} × `lp_qmax` ∈ {5, 30} |
| skimo | `cost` ∈ {min, last} × `skimo_h` ∈ {4, 2} |

Grid runs for the planners in group A used `--cost min --horizon deadline`.

Selected configurations, with design-seed success in parentheses:

| method | Cube | PushT | TwoRoom | Reacher |
|---|---|---|---|---|
| lewm | var 0.5, top 30 (65) | var 1, top 30 (52) | var 1, top 30 (55) | var 1, top 30 (72) |
| cem | var 1, top 30 (63) | var 1, top 15 (59) | var 1, top 15 (94) | var 1, top 15 (72) |
| icem | β 1, var 0.5 (67) | β 1, var 0.5 (57) | β 1, var 1 (97) | β 1, var 1 (70) |
| mppi | T 0.3, σ 1 (67) | T 0.1, σ 0.5 (56) | T 0.3, σ 1 (97) | T 0.03, σ 1 (68) |
| cem_bank | var 1, top 30 (76) | var 1, top 15 (72) | var 1, top 30 (100) | var 1, top 30 (72) |
| cem_manifold | λ 10 (69) | λ 0.1 (60) | λ 3 (95) | λ 0.1 (76) |
| retrieval | M 64 (84) | M 16 (31) | M 256 (100) | M 1024 (27) |
| gcbc_warm | var 0.25, top 15 (75) | var 0.5, top 30 (61) | var 0.25, top 15 (99) | var 0.5, top 30 (77) |
| gcbc_seeded | n 96, noise 0.6 (70) | n 96, noise 0.6 (59) | n 96, noise 0.6 (93) | n 24, noise 0.3 (78) |
| spirl | var 1, top 15 (96) | var 1, top 30 (84) | var 1, top 15 (94) | var 1, top 30 (84) |
| vq | s 0.8, mean (98) | s 0.3, mean (50) | s 0.3, best (95) | s 0.8, mean (50) |
| **icsp** | var 1, top 30 (100) | var 2, top 15 (84) | var 1, top 30 (100) | var 1, top 15 (86) |
| prior_bon | N 10 (84) | N 100 (10) | N 10 (55) | N 10 (12) |
| gcbc | kmax 50 (69) | kmax 100 (27) | kmax 100 (100) | kmax 50 (11) |
| gcbc_k | kmax 50 (69) | kmax 50 (24) | kmax 100 (100) | kmax 50 (11) |
| iql | α 10, τ 0.9 (99) | α 3, τ 0.7 (31) | α 3, τ 0.9 (100) | α 10, τ 0.9 (28) |
| hiql | α 1, τ 0.7 (100) | α 10, τ 0.7 (45) | α 3, τ 0.7 (100) | α 1, τ 0.7 (21) |
| sage | top 30 (80) | top 30 (68) | top 30 (100) | top 30 (50) |
| leflow | N 9000, kmax 150 (79) | N 9000, kmax 150 (53) | N 1024, kmax 25 (98) | N 9000, kmax 25 (85) |
| leplanner | m 1, qmax 30 (75) | m 1, qmax 30 (67) | m 1, qmax 5 (97) | m 5, qmax 30 (73) |
| skimo | min, h 4 (97) | min, h 4 (28) | min, h 4 (82) | min, h 2 (63) |

All tuning results are listed at the bottom of each `summary_<task>.md`.

---

## 8. Which runs make up each table

The job lists are generated by `CSWM-JEPA/icsp_runs/gen_queue.py`. That file is outside this repository, so the stages
are written out here.

- Main table (offsets 25, 50, 100; `main_runs`). It runs every method with its tuned configuration, and every method
  that can use k both with and without it:
  - lewm;
  - the 5 Planner-based group-A methods in the 4 cost/horizon combinations, plus `cem --horizon max`;
  - retrieval;
  - gcbc_warm and gcbc_seeded, each with and without `--use_k`;
  - spirl and vq, each with the default horizon and with `--horizon max`;
  - icsp in its 3 variants;
  - prior_mean and prior_bon, each with and without k;
  - gcbc with and without k, iql, hiql.
- New baselines (`new_runs`): sage, `sage --k est`, leflow, leplanner, skimo. They run at offsets 25, 50 and 100 and
  at the long offsets.
- Long offsets (Cube 150/200, PushT 150, Reacher 150/200; `long_runs`) use a reduced set:
  - lewm;
  - the best group-A planner on the design seeds, with the deadline horizon and with `--horizon max`;
  - gcbc_warm with and without k, and gcbc_seeded, all with kmax 200;
  - icsp in its 3 variants;
  - `spirl --horizon max`;
  - gcbc with and without k;
  - the better of iql and hiql on the design seeds.
- Ablations (`abl_runs`, Cube 50/100, PushT 50/100, TwoRoom 100, Reacher 50). Each changes one flag of tuned ICSP:
  - `--k none`, `--k_scale 0.5` and `2`, `--k est`;
  - `--cost last`;
  - `--select best` and `shoot`;
  - `--budget_frac 0.25`;
  - the other horizon mode and the other prior mode;
  - `--skill_len 3` and `8`;
  - `--samples 100 --topk 10` and `--samples 1000 --topk 100`;
  - `--exec open` (feedback tasks only).
- Generalization (`gen_runs`, offsets 50/100; the unknown-deadline test uses offsets 25/50 with budget 200):
  - ICSP k-free and k-estimated (plus oracle, except in the unknown-deadline test);
  - lewm;
  - the best group-A planner, the best learned-prior planner and the best group-C method on the design seeds;
  - spirl, always included;
  - plus the new baselines (`stage_ngen`; oracle SAGE is skipped in the unknown-deadline test because its input is k).
- Comparison runs (`CSWM-JEPA/icsp_runs/proto/submit_c.py` and the `lfp_`/`lfm_`/`timing_` jobs):
  - LeFlow protocol (`results_protocol/`): offset 25, budget 50, seeds 42 to 46. Seeds 42 and 43 are our design seeds,
    so every table also reports seeds 44 to 46 alone.
  - SAGE queries (`results_sage/`): ICSP ×3, `lewm_default`, `leflow_rel`, `skimo,cost=min`, `spirl,horizon=max`.
  - Bank-size check (`results_fullsplit/`): ICSP oracle and k-free on PushT, seeds 47 to 51, split bank.
  - `leflow_rel` on the main protocol and generalization tests (`results/`).
  - Timing (`results_timing/`): offset 100, seed 47, train seed 0, one H100 per job, every method once.

---

## 9. Test construction (`icsp/tests.py`, `scripts/make_pairs.py`)

Privileged simulator state is used only here, to build and filter test pairs. No method receives it.

| test | start | goal | notes |
|---|---|---|---|
| standard | `eval_episodes(seed, offset)` | same episode, `+offset` steps | LeWM's protocol |
| sage | SAGE's released manifests | same episode, `+H` frames | SAGE's exact queries (section 5.5) |
| cross | standard starts | a random state of a different held-out episode | goal must be at a privileged displacement from the start inside the 10 to 90% range of within-episode displacements at this offset; Cube goals must have the cube resting on the table (z within 1 cm of the 5th percentile); up to 200 tries per start, starts with no valid goal are dropped; rng `1000 + seed` |
| stitch | random states of held-out episodes | cross-style goals | kept only if no single bank episode connects start and goal within the budget, but a graph over bank block-frames does (nodes every 5 steps; edges between consecutive blocks and to ≤ 8 nearest nodes of other episodes under τ = the median one-block latent move; reachability within budget/5 hops). At most 50 pairs per seed |
| perturb | standard pairs | standard goals | once per episode, at a random step in [offset/4, offset/2): the cube is moved 3 to 6 cm in xy (Cube), or the T block is moved 20 to 40 px and rotated up to 30° (PushT); rng `2000 + seed` |
| unknown deadline | standard pairs at offset 25 or 50 | standard goals | budget fixed at 200 steps, so a budget-derived horizon no longer reveals k |

Displacement measures: PushT uses position in px + 50 × angle in rad. TwoRoom uses agent xy. Reacher and Cube use the
L2 norm of the privileged vector.


---

## 10. Statistics and the summary tables (`scripts/report.py`)

- Success of a method is averaged over episodes, then eval seeds, then train seeds.
- `hboot` (`report.py:80`) is a hierarchical paired bootstrap with 2,000 draws and a fixed seed. Each draw:
  - resamples each method's train seeds independently;
  - resamples the eval seeds, shared between the two methods;
  - resamples episodes within each eval seed with shared indices, so the comparison is paired on episodes.

  The difference is averaged over train seeds, then eval seeds. `*` means the 95% percentile interval excludes 0.
- `k info` (`report.py:33`) labels what each run knows about the time to goal:
  - `k`: oracle steps-to-go;
  - `budget`: a horizon derived from the episode budget, which is 2k in the standard protocol;
  - `est`: regressed;
  - `-`: nothing.
- Headline table:
  - Each ICSP variant is compared with the best group A+B baseline, chosen on the same eval seeds (this favours the
    baseline).
  - It is also compared with the best baseline that uses no time information (`-`), and with the best group-C method.
  - In the unknown-deadline settings, "k-free" means the baseline does not use k; it may still use the budget.
- The "ICSP vs SAGE, LeFlow and SkiMo" section of `summary_<task>.md` (LeFlow ours and released; LePlanner runs are skipped) is the same bootstrap against each recent planner.
- `results.csv` has one row per run (method × train seed × eval seed). It includes success, blocks/replan, s/replan,
  NN distances, the CEM iteration count and the mean horizon.

---

## 11. Measured compute per replan

Predictor block evaluations per replan as counted by `BlockCounter`, with the budget at 45,000. Values are averages
over runs, Cube offset 50 (Reacher in brackets where different).

| method | blocks / replan | s / replan | why |
|---|---|---|---|
| lewm | 45,000 | 0.25 | 300 × 30 × 5 |
| cem / mppi / cem_bank / cem_manifold, short horizon | 45,000 | 0.23 to 0.30 | 300 × 30 × 5 |
| same, deadline horizon | 43,600 to 44,200 | 0.23 to 0.36 | integer iteration count at H > 5 |
| icem | 44,500 to 44,900 | 0.29 to 0.47 | decaying population |
| icsp (all variants) | 41,600 to 42,800 | 0.23 to 0.34 | integer iteration count, one decode rollout |
| spirl, vq | 41,700 to 43,100 | 0.24 to 0.40 | same planner as ICSP |
| gcbc_warm | 45,005 | 0.25 | LeWM CEM + one 5-block GCBC rollout |
| gcbc_seeded | 45,480 [45,120] | 0.25 | LeWM CEM + n_pi × 5 GCBC rollout blocks (n_pi 96 [24]) |
| sage | 45,000 (oracle, offset 50); 27,000 to 36,500 (est and long offsets) | 0.14 to 0.23 | 300 × 30 × τ/5 blocks, τ = 15 gives 3 blocks |
| leflow (N 9000) | 45,000 | 0.28 to 0.34 | 9,000 proposals × 5 blocks; flow sampling is not a predictor call |
| leplanner | 20 | 0.002 to 0.004 | 4 rollouts × 5 blocks |
| skimo | 0 | 0.004 to 0.016 | its own dynamics only |
| retrieval, prior_mean, prior_bon, iql, hiql | 0 | ≤ 0.002 | no predictor calls |
| gcbc | 1 | 0.001 | one unused latent prediction per block |
| icsp `--budget_frac 0.25` | 7,300 [9,900] | 0.05 | ablation |

Every method that searches with LeWM stays at or below 45,000 blocks per replan, except gcbc_seeded (+1.1% for
n_pi 96) and gcbc_warm (+0.01%). Both overshoots favour the baseline.

---

## 12. Known deviations and things worth checking

Where these choices help or hurt a method, it is said below.

1. Over-budget baselines. gcbc_seeded spends 45,120 to 45,480 blocks per replan and gcbc_warm 45,005, because the
   GCBC proposal rollouts are counted on top of LeWM's full CEM.
2. ICSP's default horizon on behavioural tasks uses the episode budget (2k). That is why the tables report the k-free
   variant `icsp,k=none,horizon=max`, which uses neither k nor the budget.
3. TwoRoom and Reacher ICSP (oracle) uses k twice: in the prior's condition and in the nominal horizon. The
   `k=none,horizon=max` and `k=est,horizon=nominal` rows remove or estimate both.
4. The prior is trained with `k ≤ 150`. At offset 200 the first chunk's condition is up to `log1p(200)/5.3 = 1.00`,
   against a training maximum of 0.95: a mild extrapolation. The steps-to-go regressor is trained up to 200.
5. All searched horizons are capped at 20 blocks (100 steps), including at offsets 150 and 200. ICSP, SPiRL, vq and
   the group-A planners all share this cap.
6. SAGE and LeFlow use MLPs in place of the papers' Transformers, with the same inputs and losses. All recent planners
   condition on the current latent only, because every planner here replans from the last frame. LePlanner's action
   bounds come from the bank's normalised action range. SAGE's τ schedule for offsets other than the paper's comes
   from `sage_schedule`. `flow_kmax 150` and `lp_qmax 30` are our long-goal extensions; each was chosen by the tuning
   rule only where it scored better on the design seeds.
7. SkiMo violates the frozen-LeWM rule by design (it plans with learned skill dynamics), so it is in group D and is not
   eligible for "best baseline" in the headline.
8. The LeWM row uses stable_worldmodel's own `CEMSolver` and `LeWMCost`. `cem,cost=last,horizon=short` is our
   reimplementation of the same planner. The two should agree up to the tuned `var_scale` and `topk`, which makes them
   a useful cross-check of `Planner`.
9. Long-offset GCBC baselines are trained with goals up to `max(tuned kmax, offset)` (kmax 200 for the long stage),
   the favourable choice for them.
10. `build_bank.py`'s docstring says the excluded episodes come from offsets 25, 50 and 100, but the code passes
    `task_offsets(task)` (25 to 200). The check in section 13 tests the code's behaviour directly
    on the episode ids recorded in the result files.
11. The bank is the first 600k eligible frames in file order (section 1.2), shared by every method. This caps ICSP's
    data too. The PushT split-bank runs (`results_fullsplit/`) measure how much.
12. Retrieval and bank-initialised CEM read the bank at test time. They are listed as training-free because they
    train nothing, not because they use less data.
13. `--budget_frac` floors at one CEM iteration (`planner.py:207`). At the 20-block horizon one iteration over 300
    chains is 6,020 blocks (13% of 45,000), so `budget_frac` 0.1 and 0.25 give identical runs with `--horizon max`.
    COMPARISON.md reports them once, as "13% budget".

---

## 13. Reproducing one number

```bash
# environment: LeWM's venv, data staged by tools/stage_lewm.sh, ICSP_BANKS / ICSP_RESULTS set
python scripts/build_bank.py cube                                    # banks/cube_long.pt
python scripts/train.py cube --seeds 0 1 2 --what prior prior_nok kreg
python scripts/evaluate.py cube --method icsp --offset 50 --seeds 47-51 --train_seeds 0,1,2 \
       --var_scale 1.0 --topk 30                                     # tuned Cube config
python scripts/evaluate.py cube --method icsp --k none --horizon max --offset 50 --seeds 47-51 --train_seeds 0,1,2
python scripts/report.py                                             # results.csv, summary_cube.md
```

Each result JSON stores:

- the full argparse config;
- the start/goal episode and step ids of every pair;
- per-episode success and first success step;
- `blocks_per_replan`, `wall_per_replan` and `nn_plan`.

A single cell of any table can therefore be recomputed from the JSON files alone.

Bank-leak check: every `init_eps` and `goal_eps` recorded in the result files was compared against the episode ids in
`banks/<task>_long.pt` on 2026-12-17. No overlap was found:

| task | result files | distinct eval episodes (standard / cross / stitch / perturb) | of those in the bank |
|---|---|---|---|
| Cube | 4,061 | 607 / 474 / 440 / 259 | 0 |
| PushT | 3,686 | 1,041 / 772 / 654 / 495 | 0 |
| TwoRoom | 2,931 | 800 / 713 / 552 / - | 0 |
| Reacher | 3,426 | 607 / 528 / 549 / - | 0 |

The check covers every run written so far, including tuning runs on the design seeds.
