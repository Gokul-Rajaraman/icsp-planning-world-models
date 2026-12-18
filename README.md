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

Everything is trained after the fact on frozen LeWM latents. No method reads privileged simulator state.

The skill prior is a conditional VAE over chunks of 5 blocks (25 environment steps). Its condition is the goal latent
and the remaining time, `c = [z_{t+k}, log(1+k)/5.3]` with `k ~ U[25, 150]` from hindsight relabelling. The decoder is
closed loop: block `j` of a chunk is decoded from the latent observed at that block, `a_j = pi(z_j, c, u, j)`.

A plan is a chain of skill codes `u_1..u_C` that covers the whole remaining horizon, up to 20 blocks. To score a plan,
ICSP rolls each skill out in imagination: it decodes a block from the predicted latent, feeds the actions to the frozen
predictor, and repeats. Imagined trajectories therefore stay on the behaviour manifold where the predictor is reliable.
The cost is the closest approach to the goal over the plan, `min_h ||z_h - z_goal||^2`, which matches the any-time
success criterion. CEM searches the codes with 300 samples and the iteration count is set so that the predictor block
evaluations per replan stay within LeWM's 45,000 (300 x 30 x 5). The first skill then runs closed loop on real
observations, and ICSP replans after 5 blocks.

The time to goal `k` enters twice, in the prior's condition and in the planning horizon. Three variants differ only in
where `k` comes from:

| Variant | Time to goal from | Role |
|---|---|---|
| ICSP est. k (`--k est --horizon nominal`) | a 1.6M-parameter regressor on the current and goal latents | deployable, headline |
| ICSP k-free (`--k none --horizon max`) | nowhere; the horizon is fixed at 20 blocks | no time information at all |
| ICSP oracle k (default) | the true offset, plus the episode budget on Cube and PushT | upper bound |

The prior type comes from dataset statistics alone. Demonstration data (Cube, PushT; lag-1 action autocorrelation about 0.87)
gets the closed-loop prior with a 16-dimensional code. Random exploration data (TwoRoom 0.06, Reacher 0.00) contains no
behaviour to imitate, so ICSP decodes whole chunks open loop from a 64-dimensional code.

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
