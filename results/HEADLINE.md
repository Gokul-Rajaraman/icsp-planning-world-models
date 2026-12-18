# Headline results

## One setting, all four tasks: standard test, goal 100 steps ahead, budget 200

| method | knows about time to goal | cube | pusht | reacher | tworoom | mean |
|---|---|---|---|---|---|---|
| ICSP est. k | est | 98.4 | 68.1 | 68.3 | 98.8 | 83.4 |
| ICSP k-free | - | 98.5 | 69.2 | 59.5 | 99.1 | 81.6 |
| ICSP oracle k | k/k+budget | 99.1 | 75.6 | 73.6 | 98.3 | 86.6 |
| SPiRL-style k-free | - | 98.4 | 49.7 | 64.1 | 90.7 | 75.7 |
| SAGE est. k | est | 80.5 | 50.7 | 40.1 | 84.1 | 63.9 |
| SAGE oracle k | k | 71.1 | 42.7 | 52.3 | 98.7 | 66.2 |
| LeFlow (authors') | - | 84.4 | 16.0 | 74.4 | 78.0 | 63.2 |
| LeFlow (ours) | - | 81.5 | 18.1 | 70.4 | 77.7 | 61.9 |
| SkiMo | - | 97.2 | 12.9 | 52.9 | 75.2 | 59.6 |
| LeWM | - | 62.0 | 10.8 | 66.8 | 10.8 | 37.6 |

## Average success per setting, across tasks and offsets

Mean over the (task, offset) cells where every listed method ran; '-' = not applicable (the method needs k, which the unknown-deadline test hides). Seeds 47-51, 3 train seeds, budget 2 x offset (200 in the unknown-deadline test).

| setting (cells) | ICSP est. k | ICSP k-free | ICSP oracle k | SPiRL-style k-free | SAGE est. k | SAGE oracle k | LeFlow (authors') | LeFlow (ours) | SkiMo | LeWM |
|---|---|---|---|---|---|---|---|---|---|---|
| Standard (17) | 82.2 | 79.7 | 85.9 | 77.1 | 59.5 | 65.2 | 65.1 | 62.5 | 63.2 | 48.4 |
| Cross-episode (8) | 70.8 | 69.1 | 76.8 | 65.8 | 48.3 | 56.7 | 52.4 | 57.8 | 55.6 | 30.4 |
| Stitching (8) | 71.6 | 71.0 | 78.9 | 66.1 | 48.1 | 57.1 | 52.6 | 57.7 | 49.0 | 34.4 |
| Perturbation (4) | 60.0 | 55.1 | 63.2 | 53.7 | 49.4 | 43.8 | 46.1 | 43.5 | 37.3 | 35.2 |
| Unknown deadline (8) | 90.9 | 90.9 | - | 93.6* | 78.5 | - | 87.4 | 81.5 | 73.1 | 70.5 |
| All cells | 77.9 | 76.1 | 80.0 | 72.1 | 57.9 | 59.3 | 62.9 | 62.5 | 58.8 | 45.4 |

In the unknown-deadline row, ICSP k-free uses the budget horizon (200 steps, which no longer reveals k) and * marks SPiRL-style, which counts only Cube and PushT there: on TwoRoom and Reacher its default horizon uses k.

## Standard test, per offset (seeds 47-51, 3 train seeds, budget 2 x offset)

Δ = ICSP est. k minus the best other method in that cell that, like it, uses neither the true k nor the episode budget (any such baseline in the benchmark, chosen on these eval seeds, which favours the baseline); 95% CI from the hierarchical paired bootstrap; * = CI excludes 0.

**Goal offset 25**

| task | ICSP est. k | ICSP k-free | SPiRL-style k-free | SAGE est. k | LeFlow (authors') | SkiMo | LeWM | best other method | Δ ICSP est. k vs best other |
|---|---|---|---|---|---|---|---|---|---|
| cube | 98.7 | 97.6 | 96.7 | 90.1 | 99.6 | 97.9 | 71.6 | 99.6 (leflow_rel) | -0.9 [-2.9, +1.1] |
| pusht | 90.1 | 85.3 | 85.3 | 83.6 | 96.4 | 41.7 | 83.2 | 96.4 (leflow_rel) | -6.3* [-10.5, -1.6] |
| reacher | 66.5 | 56.9 | 61.1 | 39.9 | 56.0 | 55.9 | 62.0 | 74.0 (icem,cost=min,horizon=short) | -7.5* [-14.4, -0.4] |
| tworoom | 100.0 | 99.3 | 96.4 | 92.7 | 100.0 | 89.2 | 88.8 | 100.0 (hiql) | +0.0 [+0.0, +0.0] |

**Goal offset 50**

| task | ICSP est. k | ICSP k-free | SPiRL-style k-free | SAGE est. k | LeFlow (authors') | SkiMo | LeWM | best other method | Δ ICSP est. k vs best other |
|---|---|---|---|---|---|---|---|---|---|
| cube | 95.3 | 95.7 | 95.1 | 72.4 | 82.0 | 95.5 | 54.0 | 95.5 (hiql) | -0.1 [-4.3, +3.6] |
| pusht | 77.7 | 68.7 | 69.9 | 63.6 | 56.0 | 26.4 | 43.6 | 69.9 (spirl,horizon=max) | +7.9 [-0.0, +16.0] |
| reacher | 62.7 | 58.3 | 60.4 | 39.5 | 70.0 | 53.9 | 67.2 | 80.0 (icem,cost=min,horizon=short) | -17.3* [-24.8, -9.2] |
| tworoom | 99.3 | 99.9 | 94.5 | 88.5 | 99.2 | 84.0 | 52.8 | 100.0 (iql) | -0.7 [-2.3, +0.0] |

**Goal offset 100**

| task | ICSP est. k | ICSP k-free | SPiRL-style k-free | SAGE est. k | LeFlow (authors') | SkiMo | LeWM | best other method | Δ ICSP est. k vs best other |
|---|---|---|---|---|---|---|---|---|---|
| cube | 98.4 | 98.5 | 98.4 | 80.5 | 84.4 | 97.2 | 62.0 | 98.4 (spirl,horizon=max) | +0.0 [-2.4, +2.1] |
| pusht | 68.1 | 69.2 | 49.7 | 50.7 | 16.0 | 12.9 | 10.8 | 50.7 (sage,k=est) | +17.5* [+9.1, +25.3] |
| reacher | 68.3 | 59.5 | 64.1 | 40.1 | 74.4 | 52.9 | 66.8 | 78.8 (icem,cost=last,horizon=short) | -10.5* [-18.8, -2.5] |
| tworoom | 98.8 | 99.1 | 90.7 | 84.1 | 78.0 | 75.2 | 10.8 | 99.9 (iql) | -1.1 [-3.2, +0.0] |

**Goal offset 150**

| task | ICSP est. k | ICSP k-free | SPiRL-style k-free | SAGE est. k | LeFlow (authors') | SkiMo | LeWM | best other method | Δ ICSP est. k vs best other |
|---|---|---|---|---|---|---|---|---|---|
| cube | 96.9 | 97.3 | 96.8 | 56.9 | 30.4 | 96.0 | 16.0 | 96.8 (spirl,horizon=max) | +0.1 [-3.1, +3.2] |
| pusht | 55.7 | 61.2 | 36.5 | 41.7 | 9.2 | 7.2 | 3.2 | 41.7 (sage,k=est) | +14.0* [+6.1, +21.6] |
| reacher | 66.8 | 62.0 | 64.1 | 35.2 | 72.0 | 50.7 | 64.0 | 72.0 (leflow_rel) | -5.2 [-13.7, +4.0] |

**Goal offset 200**

| task | ICSP est. k | ICSP k-free | SPiRL-style k-free | SAGE est. k | LeFlow (authors') | SkiMo | LeWM | best other method | Δ ICSP est. k vs best other |
|---|---|---|---|---|---|---|---|---|---|
| cube | 81.5 | 82.5 | 84.1 | 10.4 | 6.8 | 81.3 | 3.2 | 84.1 (spirl,horizon=max) | -2.7 [-11.5, +6.8] |
| reacher | 72.4 | 64.4 | 66.7 | 40.9 | 76.4 | 56.8 | 62.0 | 76.4 (leflow_rel) | -4.0 [-12.8, +4.0] |
