# Published numbers we compare against

Only methods whose published numbers use the same success test as our harness, and whose evaluation draws we can
reproduce, are kept: SAGE and LeFlow. LePlanner is no longer used as a reference, because its query set is its own and
its PushT number is the best of eleven draws.

## Success tests

Every number below and every number in our tables uses the environment's own check from stable_worldmodel:

| task | success test | code |
|---|---|---|
| PushT | agent and block position error < 20 (first 4 state dims, L2) and block angle error < π/9 | `envs/pusht/env.py`, `eval_state` |
| Cube | block within 0.04 m of the target | `envs/ogbench/cube_env.py`, `_compute_successes` |
| Reacher (`qpos_match`) | every joint within 0.05 rad of the goal configuration | `envs/dmcontrol/custom_tasks/reacher.py`, threshold 0.05 |
| TwoRoom | agent within 16 px of the target | `envs/two_room/env.py` |

SAGE states the same PushT and Cube thresholds (its Table 5). LeFlow evaluates with the LeWM code base, which uses
these checks.

An earlier version of this file said our Reacher check was stricter than other papers'. That was wrong: the per-joint
0.05 rad test is the environment's own. The published LeWM Reacher figure of 86 is not reproduced by the released
LeWM checkpoint and evaluation script on seed 42:
- LeWM's own `eval.py` gave 52, 62 and 54 in three runs;
- our harness gives 64;
- LeFlow's own LeWM+CEM run gives 68.0 ± 9.2.

So the gap is not a success-test difference.

## SAGE (arXiv 2607.17973, github.com/PKU-ML/SAGE)

SAGE's evaluation uses:
- Queries: the released manifests `data/manifests/{pusht,cube}/seed{32,42,52}/h{25..150}.json`, 50 queries each.
  We run them unchanged (`--test sage`).
- Episode numbering: identical to our HDF5 files. For all 36 manifests, the number of valid starts in SAGE's test
  split computed from our episode lengths equals the manifest's `num_valid_starts`, and no goal frame falls outside
  its episode.
- Budget: 2H for PushT and H for Cube (`configs/paper.json`); 300 candidates, 30 CEM rounds, 30 elites.
- Training data: SAGE's components train on its training split (`data/splits/*_seed42.json`; PushT 14,948 episodes,
  Cube 8,000). Every query comes from the test split.
- Models: generator 20.71M parameters, option prior 13.61M (PushT) or 13.74M (Cube). These counts come from the
  released checkpoints.
- The released checkpoints are the state-assisted models: PushT inputs include 11 state and proprio coordinates,
  Cube the 28-d observation. The visual-only models (Tables 17 and 18) are not released.

Successes out of 150 (3 seeds × 50), from the authors' `data/paper_results.json`:

| row | H25 | H50 | H75 | H100 | H125 | H150 |
|---|---|---|---|---|---|---|
| PushT, Base LeWM | 134 (89.3) | 84 (56.0) | 31 (20.7) | 13 (8.7) | 13 (8.7) | 7 (4.7) |
| PushT, SAGE visual-only | 140 (93.3) | 125 (83.3) | 117 (78.0) | 108 (72.0) | 102 (68.0) | 92 (61.3) |
| PushT, SAGE state-assisted | 141 (94.0) | 122 (81.3) | 122 (81.3) | 109 (72.7) | 103 (68.7) | 97 (64.7) |
| Cube, Base LeWM | 100 (66.7) | 84 (56.0) | 100 (66.7) | 88 (58.7) | 68 (45.3) | 31 (20.7) |
| Cube, SAGE visual-only | 145 (96.7) | 115 (76.7) | 126 (84.0) | 120 (80.0) | 114 (76.0) | 84 (56.0) |
| Cube, SAGE state-assisted | 148 (98.7) | 114 (76.0) | 129 (86.0) | 128 (85.3) | 116 (77.3) | 101 (67.3) |

## LeFlow (arXiv 2608.24855, github.com/hsiangwei0903/LeFlow)

LeFlow's evaluation uses:
- Draws: LeWM's sampler (`eval.py`, `np.random.default_rng(seed)`). The released configs use offset 25, a 50-step
  budget and seed 42 for all four tasks. Table 1 reports seeds 42 to 46, 50 episodes each. These are exactly our
  `--seeds 42-46` draws. Seeds 42 and 43 are also our design seeds, so we report 44 to 46 separately.
- Models: the released checkpoints (H = 5 blocks, 64 proposals, 16 flow steps) have a 13.31M-parameter flow model and
  a 0.83 to 0.84M-parameter inverse-dynamics model.
- Training data: a random 90% of each full dataset (`train_split: 0.9`). Some of our evaluation episodes are therefore
  probably in its training data, which favours LeFlow.

LeFlow Table 1, mean ± std over seeds 42 to 46 (CEM is LeWM+CEM, over three seeds):

| method | TwoRoom | PushT | Reacher | Cube |
|---|---|---|---|---|
| LeWM + CEM | 82.0 ± 2.0 | 89.3 ± 6.4 | 68.0 ± 9.2 | 73.3 ± 9.0 |
| iCEM | 88.0 ± 2.0 | 84.7 ± 3.1 | 67.3 ± 11.4 | 76.0 ± 7.2 |
| MPPI | 71.3 ± 6.4 | 60.7 ± 4.2 | 42.7 ± 4.6 | 49.3 ± 9.5 |
| LeFlow | 100.0 ± 0.0 | 95.2 ± 3.0 | 86.8 ± 4.8 | 100.0 ± 0.0 |

LeFlow's Appendix D trains a separate planner per horizon on PushT and evaluates it on seed 42, 50 cases, with a
100-step budget: 94.0 at H = 5 blocks, 32.0 at H = 10 and 6.0 at H = 20. Those per-horizon checkpoints are not
released.

LeFlow's Table 2 reports end-to-end evaluation time for 50 episodes, including environment stepping and rendering, on
an unstated GPU. LeFlow / LeWM+CEM in seconds: TwoRoom 15.6 / 224.8, PushT 17.4 / 198.9, Reacher 27.7 / 326.0,
Cube 50.2 / 224.6.
