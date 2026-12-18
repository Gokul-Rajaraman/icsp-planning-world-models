# icsp-planning-world-models

ICSP (imagined closed-loop skill planning) for frozen JEPA world models.

ICSP is a planner for pretrained [LeWorldModel (LeWM)](https://github.com/lucas-maes/le-wm) checkpoints. It leaves the
world model frozen, learns a small goal-conditioned skill prior on the model's own latents, and replaces LeWM's
action-space CEM with a search over chains of skill codes. At the same predictor budget per replan as LeWM, it raises
goal-reaching success from 54% to 98% on Cube-50 and from 17% to 67% on PushT-100.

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

LeWM plans with CEM over raw action sequences, a 5-block horizon and a terminal latent cost. We traced its long-horizon
failures to three causes:

1. Gaussian action samples push the predictor far from its training data. On Cube, the predicted latents of CEM plans
   sit at a nearest-neighbour distance of 14.9 from the data, against 5.3 for demonstration plans and 1.4 for the true
   trajectory. Along demonstration-like plans the frozen predictor stays accurate for 20 blocks.
2. A 5-block terminal cost cannot express multi-stage tasks, where reaching the goal frame may first require moving
   away from it (grasp, lift, transport).
3. Each plan runs 25 steps open loop, so a slipped grasp leaves no time to recover.

## Method

Everything below is trained after the fact on frozen LeWM latents. The method never reads privileged simulator state.

The skill prior is a conditional VAE over chunks of 5 blocks (25 environment steps). Its condition is the goal latent
and the remaining time, `c = [z_{t+k}, log(1+k)/5.3]` with `k ~ U[25, 150]` from hindsight relabelling. The decoder is
closed loop: block `j` of a chunk is decoded from the latent observed at that block, `a_j = pi(z_j, c, u, j)`.

A plan is a chain of skill codes `u_1..u_C` that covers the whole remaining horizon, `H = clamp(ceil(T_left / 5), 5, 20)`
blocks. To score a plan, ICSP rolls each skill out in imagination. It decodes a block from the predicted latent, feeds
the actions to the frozen predictor, and repeats. Imagined trajectories therefore stay on the behaviour manifold where
the predictor is reliable.

The cost is the closest approach to the goal over the plan, `min_h ||z_h - z_goal||^2`, which matches the any-time
success criterion. CEM searches the codes with 300 samples and 30 elites. The iteration count is `floor(150 / H)`, so
the number of predictor block evaluations per replan equals LeWM's (300 x 30 x 5). The executed plan is decoded from
the final elite-mean code.

During execution, the first skill runs closed loop on real observations. At every block boundary the policy re-encodes
the current frame and decodes the next block with the chosen code. It replans after 5 blocks. With behavioural data,
`T_left` is the remaining episode budget, which leaves room for a second attempt after a failed grasp.

The choice of prior comes from dataset statistics alone. Demonstration data (Cube, PushT) has a lag-1 action
autocorrelation of 0.82 to 0.95 and gets the closed-loop prior with a 16-dimensional code. Random exploration data
(TwoRoom 0.06, Reacher 0.00) contains no behaviour to imitate, so ICSP decodes whole chunks open loop from a
64-dimensional code and plans to the goal's nominal arrival time. `scripts/evaluate.py --prior auto` applies this rule.

## Results

Success rate in percent, 50 episodes per seed and 5 seeds, all methods at LeWM's per-replan predictor budget. The
differences use a paired bootstrap over episodes; `*` means the 95% interval excludes zero. GCBC is goal-conditioned
behaviour cloning on the same frozen latents, run closed loop. TD-MPC-style is CEM with 24 noisy GCBC plans injected
per iteration, and BC-warm is CEM warm-started from a GCBC plan.

Design seeds 42 to 46:

| Setting | LeWM | TD-MPC-style | BC-warm | GCBC | ICSP | ICSP vs best baseline |
|---|---|---|---|---|---|---|
| Cube-25 | 68.0 | 86.4 | 81.6 | 67.6 | 98.8 | +12.4* |
| Cube-50 | 54.0 | 60.8 | 68.0 | 50.8 | 98.4 | +30.4* |
| Cube-100 | 58.0 | 75.2 | 77.2 | 87.2 | 98.8 | +11.6* |
| PushT-25 | 89.2 | 91.2 | 91.2 | 48.4 | 88.8 | -2.4 |
| PushT-50 | 46.0 | 57.6 | 56.4 | 30.0 | 82.4 | +24.8* |
| PushT-100 | 16.8 | 20.8 | 21.2 | 16.8 | 66.8 | +45.6* |
| TwoRoom-25 | 88.8 | 97.6 | 98.8 | 100.0 | 99.6 | -0.4 |
| TwoRoom-50 | 54.8 | 75.6 | 97.2 | 100.0 | 99.6 | -0.4 |
| TwoRoom-100 | 16.4 | 39.2 | 87.6 | 100.0 | 98.8 | -1.2 |
| Reacher-25 | 60.0 | 64.4 | 63.2 | 16.8 | 73.2 | +8.8* |
| Reacher-50 | 72.4 | 71.6 | 71.6 | 8.0 | 82.8 | +10.4* |
| Reacher-100 | 66.4 | 68.8 | 72.8 | 12.8 | 74.0 | +1.2 |

Held-out seeds 47 to 51, with banks and priors rebuilt so that the episodes of seeds 42 to 51 never enter training:

| Setting | LeWM | TD-MPC-style | BC-warm | GCBC | ICSP | ICSP vs best baseline |
|---|---|---|---|---|---|---|
| Cube-25 | 67.6 | 85.6 | 86.0 | 67.5 | 99.2 | +13.2* |
| Cube-50 | 49.6 | 62.0 | 67.2 | 57.3 | 97.6 | +30.4* |
| Cube-100 | 63.2 | 78.8 | 79.2 | 83.6 | 99.6 | +16.0* |
| PushT-25 | 83.6 | 88.8 | 86.8 | 51.2 | 92.0 | +3.2 |
| PushT-50 | 43.2 | 50.0 | 53.2 | 32.4 | 78.0 | +24.8* |
| PushT-100 | 10.4 | 11.2 | 22.8 | 20.8 | 71.6 | +48.8* |
| TwoRoom-25 | 88.8 | 97.2 | 98.8 | 100.0 | 99.6 | -0.4 |
| TwoRoom-50 | 52.8 | 76.0 | 97.6 | 100.0 | 98.4 | -1.6* |
| TwoRoom-100 | 10.8 | 37.6 | 83.2 | 100.0 | 98.4 | -1.6* |
| Reacher-25 | 62.0 | 62.0 | 64.4 | 14.4 | 76.0 | +11.6* |
| Reacher-50 | 67.2 | 65.6 | 72.8 | 10.8 | 78.8 | +6.0 |
| Reacher-100 | 66.8 | 71.2 | 72.8 | 6.8 | 71.2 | -1.6 |

ICSP leads every baseline by 8.8 to 48.8 points on Cube-25/50/100, PushT-50/100 and Reacher-25, on both seed sets. On
PushT-25 and TwoRoom all methods are near the ceiling; closed-loop GCBC already solves TwoRoom's random-walk navigation
data, and ICSP stays within 2 points of it. Against LeWM, ICSP gains 31 to 48 points on Cube, 35 to 61 on PushT-50/100
and 11 to 88 on TwoRoom.

### Ablations

Each row removes one component (design seeds, 5 seeds).

| Variant | Cube-50 | Cube-100 | PushT-50 | PushT-100 | Reacher-50 |
|---|---|---|---|---|---|
| Full ICSP | 98.4 | 98.8 | 82.4 | 66.8 | 82.8 |
| Open-loop execution of the skill | 92.4 | 94.0 | 79.6 | 63.6 | n/a |
| Nominal horizon instead of the deadline | 96.0 | 98.8 | 78.4 | 57.6 | n/a |
| Terminal cost instead of closest approach | 96.8 |  | 68.0 | 48.0 | 47.6 |
| Execute the best sample instead of the elite mean | 94.4 | 94.4 | 76.0 | 67.6 | 73.6 |

With 5-block skill plans instead of the full horizon, PushT-50 drops to 57.6.

### Compute

Search budget is not the bottleneck. At a quarter of LeWM's per-replan budget, ICSP still reaches 96.7 on Cube-50 and
80.7 on PushT-50 (3 seeds), while LeWM with twice its budget reaches 60 and 50. The skill decoder costs about 1.5M MACs
per block next to roughly 32M for the frozen predictor. A 50-episode Cube-50 evaluation takes 48 to 55 s with ICSP and
53 to 93 s with LeWM on the same H100/H200 nodes.

## Benchmark against recent planners

`results/` holds the full benchmark on Cube, PushT, TwoRoom and Reacher: every baseline, ablations, generalization
tests, comparisons on the published draws of SAGE and LeFlow, and compute measurements. Every number can be recomputed
from the per-run JSON files next to it.

| File | Contents |
|---|---|
| `results/COMPARISON.md` | ICSP on LeFlow's draws and SAGE's exact queries, the long-horizon ranking, compute (time, peak GPU memory, trained parameters), the budget sweep and the training-data check |
| `results/summary_<task>.md` | main tables, ablations, generalization tests and paired bootstrap tests per task |
| `results/IMPLEMENTATION.md` | what each method's code does, with file and line references, tuning grids and known deviations |
| `results/REFERENCE_NUMBERS.md` | published numbers, success tests and where our reproductions differ |
| `results/results.csv` | one row per run (method, train seed, eval seed) |

Headline results:

- SAGE's released queries on Cube (H = 25 to 150, budget H): ICSP scores 96 to 100 against 56 to 84 for published
  SAGE (visual), with significant gains of 14 to 40 points from H50 on.
- SAGE's PushT queries (budget 2H): with learned components trained on the first 600k frames of SAGE's training split,
  ICSP averages 77.0 against SAGE's 76.0, with no significant difference at any horizon. Trained on the full split
  under the same hyperparameters, ICSP falls 16 to 25 points behind from H75 on (`COMPARISON.md`, section 6).
- Long goal offsets on our protocol (Cube 100 to 200, PushT 100 and 150, Reacher 150 and 200, TwoRoom 100): ICSP
  averages 83.7 with the true time to goal and 79.3 without it, against 73.4 for the best baseline (a SPiRL-style
  skill prior, no time information) and 29.0 for LeWM.
- ICSP trains 3.0 to 3.3M parameters, against 14.1M for LeFlow's and 34.3M for SAGE's released checkpoints. It plans
  1.3 to 2.5 times faster per episode than LeWM at the same predictor budget. LeFlow and SkiMo plan 10 to 20 times
  faster than ICSP but trail it by 53 to 63 points on PushT at offsets 100 and 150.

Results for SAGE's own checkpoints come from the authors' released `paper_results.json`; SAGE's evaluator was not run.
LeFlow's released checkpoint was run in our harness (`--method leflow_rel`). Both comparisons need the authors'
repositories under `ext/` (or `ICSP_EXT`): `ext/SAGE` for the query manifests and `ext/LeFlow` plus
`ext/ckpt/leflow/<task>/latent_planner.pt` for LeFlow.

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
python scripts/evaluate.py cube --method icsp --offset 50 --seeds 47-51 --train_seeds 0
python scripts/evaluate.py cube --method lewm --offset 50 --seeds 47-51
python scripts/evaluate.py cube --method gcbc --offset 50 --seeds 47-51 --train_seeds 0
python scripts/report.py                 # results/results.csv and results/summary_<task>.md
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
scripts/            build_bank, train, evaluate, make_pairs, report, compare, make_gifs
configs/eval/       environment and evaluation configs from LeWM
results/            benchmark results (see above)
```

## Acknowledgements

This work builds on [LeWorldModel](https://github.com/lucas-maes/le-wm) by Maes, Le Lidec, Scieur, LeCun and
Balestriero, and on [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel). The SAGE and LeFlow
comparisons use the authors' released query manifests, results and checkpoints. The files in
`configs/eval/` come from the LeWM repository (MIT license).

## License

MIT
