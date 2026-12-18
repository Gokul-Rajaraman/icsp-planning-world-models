# ICSP against published planners on their own draws, long horizons, and compute

## 1. LeFlow's draws (seeds 42-46, offset 25, budget 50)

Same draws as LeFlow's Table 1 (LeWM's sampler). Seeds 42 and 43 were also used to tune every method here, so the clean comparison is seeds 44-46 (second number). LeFlow (released) is the authors' checkpoint run in our harness; it was trained on a random 90% of each dataset, which may include these episodes.

| task | ICSP (oracle k) | ICSP, no k | ICSP, estimated k | LeWM (tuned) | LeWM (default) | LeFlow (released) | LeFlow (published) | LeWM+CEM (published) |
|---|---|---|---|---|---|---|---|---|
| pusht | 90.3 / 91.1 | 83.1 / 83.6 | 90.7 / 90.7 | 88.4 / 85.3 | 89.2 / 86.7 | 94.4 / 93.3 | 95.2 ± 3.0 | 89.3 ± 6.4 |
| cube | 99.9 / 99.8 | 98.4 / 98.2 | 99.2 / 99.6 | 68.8 / 64.7 | 68.0 / 64.0 | 100.0 / 100.0 | 100.0 ± 0.0 | 73.3 ± 9.0 |
| reacher | 70.5 / 70.7 | 57.6 / 57.8 | 68.5 / 71.1 | 61.6 / 63.3 | 61.6 / 63.3 | 58.0 / 60.0 | 86.8 ± 4.8 | 68.0 ± 9.2 |
| tworoom | 99.7 / 99.8 | 99.3 / 99.8 | 100.0 / 100.0 | 88.8 / 89.3 | 88.8 / 89.3 | 100.0 / 100.0 | 100.0 ± 0.0 | 82.0 ± 2.0 |

## 2. SAGE's exact queries (seeds 32/42/52 x 50 per horizon; PushT budget 2H, Cube budget H)

ICSP, SPiRL and SkiMo are trained on SAGE's training split only (no test-split episode in their bank). Published rows are success counts from SAGE's released `paper_results.json`. Δ = ICSP − SAGE visual-only [95% CI, unpaired bootstrap over train seeds and queries]; * = CI excludes 0.

**pusht**

| method | H25 | H50 | H75 | H100 | H125 | H150 | mean |
|---|---|---|---|---|---|---|---|
| SAGE visual-only (published) | 93.3 | 83.3 | 78.0 | 72.0 | 68.0 | 61.3 | 76.0 |
| SAGE state-assisted (published) | 94.0 | 81.3 | 81.3 | 72.7 | 68.7 | 64.7 | 77.1 |
| Base LeWM (published) | 89.3 | 56.0 | 20.7 | 8.7 | 8.7 | 4.7 | 31.3 |
| ICSP (oracle k) | 94.7 | 80.9 | 62.4 | 55.1 | 43.1 | 37.1 | 62.2 |
| ICSP, no k | 89.1 | 72.7 | 58.0 | 51.3 | 41.6 | 34.4 | 57.9 |
| ICSP, estimated k | 94.7 | 82.4 | 61.1 | 52.4 | 47.1 | 37.6 | 62.6 |
| SPiRL-style, no k | 89.3 | 75.8 | 58.0 | 46.2 | 35.3 | 27.6 | 55.4 |
| SkiMo (learned dynamics) | 66.9 | 49.8 | 26.2 | 15.3 | 13.1 | 9.6 | 30.1 |
| LeFlow (released) | 99.3 | 52.7 | 28.7 | 16.7 | 8.0 | 8.0 | 35.6 |
| LeWM (ours, default CEM) | 88.7 | 42.7 | 24.0 | 10.0 | 9.3 | 6.0 | 30.1 |
| Δ ICSP (oracle k) vs SAGE visual | +1.3 [-3.8, +6.7] | -2.4 [-11.3, +6.4] | -15.6* [-25.1, -6.0] | -16.9* [-27.6, -6.4] | -24.9* [-35.3, -14.4] | -24.2* [-34.4, -14.0] | |
| Δ ICSP, no k vs SAGE visual | -4.2 [-10.4, +2.0] | -10.7 [-22.0, +0.0] | -20.0* [-29.3, -10.4] | -20.7* [-30.9, -10.7] | -26.4* [-38.0, -15.5] | -26.9* [-37.3, -16.4] | |
| Δ ICSP, estimated k vs SAGE visual | +1.3 [-3.8, +6.7] | -0.9 [-8.9, +7.3] | -16.9* [-26.7, -7.3] | -19.6* [-29.8, -9.3] | -20.9* [-31.6, -10.4] | -23.8* [-34.7, -12.7] | |

Same queries, learned components trained on the first 600k frames of SAGE's training split (the main bank's 600k rule applied to SAGE's split; see section 6):

| method | H25 | H50 | H75 | H100 | H125 | H150 | mean |
|---|---|---|---|---|---|---|---|
| ICSP (oracle k) | 92.0 | 83.3 | 76.0 | 75.3 | 73.1 | 62.2 | 77.0 |
| ICSP, no k | 89.3 | 75.1 | 69.1 | 69.8 | 62.9 | 63.6 | 71.6 |
| ICSP, estimated k | 94.9 | 80.9 | 73.6 | 70.7 | 63.1 | 58.9 | 73.7 |
| SPiRL-style, no k | 89.8 | 76.0 | 64.7 | 57.3 | 40.7 | 38.9 | 61.2 |
| SkiMo (learned dynamics) | 44.4 | 24.7 | 17.6 | 11.8 | 6.4 | 6.4 | 18.6 |
| Δ ICSP (oracle k) vs SAGE visual | -1.3 [-6.9, +4.2] | +0.0 [-7.6, +8.0] | -2.0 [-10.9, +6.9] | +3.3 [-6.2, +12.9] | +5.1 [-5.6, +15.8] | +0.9 [-10.0, +12.0] | |
| Δ ICSP, no k vs SAGE visual | -4.0 [-10.2, +2.4] | -8.2 [-16.7, +0.4] | -8.9 [-18.9, +1.3] | -2.2 [-12.0, +7.1] | -5.1 [-15.6, +6.0] | +2.2 [-8.7, +13.3] | |
| Δ ICSP, estimated k vs SAGE visual | +1.6 [-3.3, +6.9] | -2.4 [-10.7, +5.8] | -4.4 [-13.3, +4.4] | -1.3 [-11.3, +8.2] | -4.9 [-15.1, +5.3] | -2.4 [-13.3, +8.2] | |

**cube**

| method | H25 | H50 | H75 | H100 | H125 | H150 | mean |
|---|---|---|---|---|---|---|---|
| SAGE visual-only (published) | 96.7 | 76.7 | 84.0 | 80.0 | 76.0 | 56.0 | 78.2 |
| SAGE state-assisted (published) | 98.7 | 76.0 | 86.0 | 85.3 | 77.3 | 67.3 | 81.8 |
| Base LeWM (published) | 66.7 | 56.0 | 66.7 | 58.7 | 45.3 | 20.7 | 52.3 |
| ICSP (oracle k) | 100.0 | 95.8 | 98.4 | 99.6 | 98.4 | 95.8 | 98.0 |
| ICSP, no k | 82.0 | 90.4 | 96.9 | 96.9 | 97.3 | 94.7 | 93.0 |
| ICSP, estimated k | 86.9 | 93.3 | 97.6 | 97.6 | 97.6 | 96.2 | 94.9 |
| SPiRL-style, no k | 87.6 | 89.1 | 96.9 | 97.6 | 96.7 | 94.7 | 93.7 |
| SkiMo (learned dynamics) | 91.3 | 90.0 | 95.3 | 98.0 | 96.2 | 93.1 | 94.0 |
| LeFlow (released) | 100.0 | 77.3 | 75.3 | 83.3 | 89.3 | 35.3 | 76.8 |
| LeWM (ours, default CEM) | 72.0 | 57.3 | 62.0 | 56.0 | 42.7 | 24.7 | 52.4 |
| Δ ICSP (oracle k) vs SAGE visual | +3.3* [+0.7, +6.7] | +19.1* [+11.6, +26.4] | +14.4* [+8.4, +20.7] | +19.6* [+13.3, +26.2] | +22.4* [+15.6, +29.6] | +39.8* [+31.3, +48.2] | |
| Δ ICSP, no k vs SAGE visual | -14.7* [-21.8, -8.0] | +13.8* [+5.8, +21.8] | +12.9* [+6.7, +19.6] | +16.9* [+10.0, +24.2] | +21.3* [+14.2, +28.7] | +38.7* [+29.8, +47.3] | |
| Δ ICSP, estimated k vs SAGE visual | -9.8* [-16.0, -3.8] | +16.7* [+9.1, +24.4] | +13.6* [+7.3, +20.2] | +17.6* [+10.7, +24.7] | +21.6* [+14.4, +28.7] | +40.2* [+32.0, +48.7] | |

## 3. Long horizons on our protocol (seeds 47-51, budget 2 x offset, 3 train seeds)

Success in %. Every method uses the same frozen LeWM, the same 600k-frame bank (eval episodes excluded) and the same success test. Only methods run at all eight long settings are ranked. 'knows' = what the method uses about the time to goal: k (oracle steps-to-go), budget (a horizon from the episode budget, which is 2k here), est (regressed), - (nothing).

| rank | method | knows | cube 100 | cube 150 | cube 200 | pusht 100 | pusht 150 | reacher 150 | reacher 200 | tworoom 100 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | icsp | k/k+budget | 99.1 | 96.4 | 81.7 | 75.6 | 62.5 | 76.0 | 80.1 | 98.3 | 83.7 |
| 2 | icsp,k=est,horizon=nominal | est | 98.4 | 96.9 | 81.5 | 68.1 | 55.7 | 66.8 | 72.4 | 98.8 | 79.8 |
| 3 | icsp,k=none,horizon=max | - | 98.5 | 97.3 | 82.5 | 69.2 | 61.2 | 62.0 | 64.4 | 99.1 | 79.3 |
| 4 | spirl,horizon=max | - | 98.4 | 96.8 | 84.1 | 49.7 | 36.5 | 64.1 | 66.7 | 90.7 | 73.4 |
| 5 | skimo,cost=min | - | 97.2 | 96.0 | 81.3 | 12.9 | 7.2 | 50.7 | 56.8 | 75.2 | 59.7 |
| 6 | sage | k | 71.1 | 55.1 | 11.3 | 42.7 | 28.1 | 58.8 | 57.5 | 98.7 | 52.9 |
| 7 | gcbc_warm,k | k | 79.1 | 52.4 | 6.3 | 22.3 | 15.1 | 62.4 | 68.9 | 98.1 | 50.6 |
| 8 | sage,k=est | est | 80.5 | 56.9 | 10.4 | 50.7 | 41.7 | 35.2 | 40.9 | 84.1 | 50.1 |
| 9 | gcbc_warm | - | 84.4 | 53.2 | 5.3 | 20.7 | 14.1 | 60.3 | 63.7 | 95.6 | 49.7 |
| 10 | leflow | - | 81.5 | 55.9 | 3.2 | 18.1 | 12.4 | 64.8 | 69.3 | 77.7 | 47.9 |
| 11 | leflow_rel | - | 84.4 | 30.4 | 6.8 | 16.0 | 9.2 | 72.0 | 76.4 | 78.0 | 46.7 |
| 12 | gcbc | - | 85.2 | 60.3 | 55.7 | 21.2 | 13.2 | 9.9 | 8.0 | 99.9 | 44.2 |
| 13 | gcbc,k | k | 82.1 | 58.9 | 54.0 | 21.3 | 14.7 | 8.8 | 8.5 | 100.0 | 43.5 |
| 14 | gcbc_seeded | - | 82.3 | 47.1 | 4.3 | 18.0 | 10.0 | 60.9 | 62.8 | 53.9 | 42.4 |
| 15 | lewm | - | 62.0 | 16.0 | 3.2 | 10.8 | 3.2 | 64.0 | 62.0 | 10.8 | 29.0 |

## 4. Compute: one H100, offset 100, eval seed 47 (50 episodes), train seed 0

Blocks = frozen-LeWM predictor block evaluations per replan (counted). Plan time per episode = total solver wall-clock / 50 (episodes end at success, so better planners also stop earlier). Peak memory = peak GPU memory allocated during a solve, LeWM weights included. Params = trained parameters used at test time. `budget_frac=0.25` is the single-iteration (13%) setting of section 5.

**cube**

| method | success (seed 47) | blocks / replan | ms / replan | replans / episode | plan s / episode | peak GPU GB | trained params (M) |
|---|---|---|---|---|---|---|---|
| icsp | 100 | 42,020 | 250 | 1.5 | 0.36 | 0.65 | 3.0-3.3 |
| vq,horizon=max | 100 | 42,020 | 264 | 1.7 | 0.45 | 0.65 | 4.5-4.7 |
| spirl,horizon=max | 98 | 42,020 | 255 | 1.7 | 0.42 | 0.65 | 2.6-2.8 |
| icsp,k=none,horizon=max | 98 | 42,020 | 259 | 1.5 | 0.40 | 0.65 | 3.0-3.3 |
| iql | 98 | 0 | 3 | 4.6 | 0.01 | 0.34 | 2.9 |
| skimo | 98 | 0 | 11 | 1.8 | 0.02 | 0.35 | 5.1-5.4 (prior + dynamics) |
| icsp,k=est,horizon=nominal | 98 | 41,965 | 259 | 1.5 | 0.38 | 0.66 | 4.6-5.0 (prior + k regressor) |
| icsp,k=none,horizon=max,budget_frac=0.25 | 96 | 6,020 | 47 | 1.8 | 0.09 | 0.65 | 3.0-3.3 |
| retrieval | 92 | 0 | 3 | 7.5 | 0.02 | 1.05 | 0 (reads the 600k-frame bank) |
| hiql | 92 | 0 | 2 | 6.2 | 0.01 | 0.34 | 3.0 |
| leflow_rel | 88 | 320 | 13 | 1.9 | 0.03 | 0.28 | 14.1 (released) |
| gcbc | 86 | 1 | 1 | 10.0 | 0.01 | 0.34 | 2.7 |
| prior_bon,k=none | 86 | 0 | 3 | 2.8 | 0.01 | 0.34 | 3.0-3.3 |
| cem_bank,cost=min,horizon=deadline | 86 | 42,594 | 237 | 2.1 | 0.50 | 0.80 | 0 (reads the bank) |
| gcbc_seeded | 82 | 45,480 | 247 | 2.3 | 0.56 | 0.56 | 2.7 |
| gcbc_warm | 82 | 45,005 | 253 | 2.3 | 0.58 | 0.43 | 2.7 |
| leflow | 80 | 45,000 | 287 | 2.5 | 0.70 | 0.42 | 6.0 (ours) |
| sage,k=est | 78 | 30,524 | 160 | 3.8 | 0.61 | 0.45 | 7.8-9.0 (ours + k regressor) |
| sage | 66 | 34,463 | 172 | 4.1 | 0.71 | 0.45 | 6.2-7.4 (ours); 34.3-34.5 (released) |
| lewm | 62 | 45,000 | 248 | 3.7 | 0.91 | 0.42 | 0 |

**pusht**

| method | success (seed 47) | blocks / replan | ms / replan | replans / episode | plan s / episode | peak GPU GB | trained params (M) |
|---|---|---|---|---|---|---|---|
| icsp | 76 | 41,975 | 238 | 5.6 | 1.34 | 0.63 | 3.0-3.3 |
| icsp,k=est,horizon=nominal | 72 | 42,282 | 240 | 4.9 | 1.17 | 0.64 | 4.6-5.0 (prior + k regressor) |
| icsp,k=none,horizon=max | 62 | 42,020 | 241 | 5.6 | 1.34 | 0.63 | 3.0-3.3 |
| spirl,horizon=max | 52 | 42,020 | 240 | 6.3 | 1.51 | 0.63 | 2.6-2.8 |
| sage,k=est | 48 | 34,518 | 181 | 8.1 | 1.47 | 0.45 | 7.8-9.0 (ours + k regressor) |
| cem_bank,cost=min,horizon=deadline | 46 | 42,879 | 233 | 6.4 | 1.49 | 0.78 | 0 (reads the bank) |
| hiql | 44 | 0 | 1 | 30.4 | 0.02 | 0.34 | 3.0 |
| sage | 40 | 34,379 | 169 | 8.4 | 1.43 | 0.44 | 6.2-7.4 (ours); 34.3-34.5 (released) |
| vq,horizon=max | 36 | 42,020 | 237 | 6.8 | 1.61 | 0.64 | 4.5-4.7 |
| icsp,k=none,horizon=max,budget_frac=0.25 | 30 | 6,020 | 40 | 7.2 | 0.29 | 0.63 | 3.0-3.3 |
| retrieval | 30 | 0 | 1 | 33.7 | 0.05 | 1.05 | 0 (reads the 600k-frame bank) |
| gcbc_seeded | 28 | 45,480 | 245 | 6.5 | 1.60 | 0.55 | 2.7 |
| gcbc_warm | 24 | 45,005 | 248 | 6.7 | 1.66 | 0.43 | 2.7 |
| skimo | 20 | 0 | 6 | 7.2 | 0.05 | 0.35 | 5.1-5.4 (prior + dynamics) |
| gcbc | 20 | 1 | 1 | 35.8 | 0.02 | 0.34 | 2.7 |
| leflow | 18 | 45,000 | 282 | 7.1 | 2.01 | 0.42 | 6.0 (ours) |
| iql | 18 | 0 | 1 | 36.1 | 0.02 | 0.34 | 2.9 |
| lewm | 14 | 45,000 | 254 | 7.1 | 1.80 | 0.42 | 0 |
| leflow_rel | 14 | 320 | 9 | 7.3 | 0.07 | 0.28 | 14.1 (released) |
| prior_bon,k=none | 2 | 0 | 1 | 7.9 | 0.01 | 0.34 | 3.0-3.3 |

## 5. ICSP at a fraction of LeWM's budget (no k; seeds 47-51, 3 train seeds)

With the 20-block horizon one CEM iteration over 300 skill chains costs 6,020 predictor blocks, 13% of LeWM's 45,000. `--budget_frac` 0.1 and 0.25 both round to that single iteration (the planner always runs at least one), so their runs are identical and are shown once.

| setting | ICSP, 13% budget | ICSP, 100% budget | LeWM, 100% | best other method at 100% (name) |
|---|---|---|---|---|
| cube off100 | 95.5 | 98.5 | 62.0 | 98.5 (spirl) |
| cube off200 | 76.8 | 82.5 | 3.2 | 84.1 (spirl,horizon=max) |
| pusht off100 | 32.5 | 69.2 | 10.8 | 56.3 (spirl) |
| pusht off150 | 20.9 | 61.2 | 3.2 | 41.7 (sage,k=est) |

SkiMo is excluded from 'best other' because it plans with its own dynamics model.

## 6. Training data: ICSP on PushT with three banks

All banks exclude every eval episode. '600k file order' is the main bank (first 600k eligible frames). '600k SAGE split' is the first 600k frames of SAGE's training split. 'full SAGE split' is all of SAGE's training split (1.63M frames). Same hyperparameters (tuned on the main bank) in all three.

| test | variant | 600k file order | 600k SAGE split | full SAGE split |
|---|---|---|---|---|
| ours, offset 25 | ICSP (oracle k) | 90.5 | - | 92.5 |
| ours, offset 25 | ICSP, no k | 85.3 | - | 86.7 |
| ours, offset 50 | ICSP (oracle k) | 77.7 | - | 76.1 |
| ours, offset 50 | ICSP, no k | 68.7 | - | 69.1 |
| ours, offset 100 | ICSP (oracle k) | 75.6 | 74.8 | 55.9 |
| ours, offset 100 | ICSP, no k | 69.2 | 70.3 | 51.9 |
| ours, offset 150 | ICSP (oracle k) | 62.5 | 63.7 | 36.1 |
| ours, offset 150 | ICSP, no k | 61.2 | 61.2 | 35.2 |
| SAGE queries, H100 | ICSP (oracle k) | (leaks) | 75.3 | 55.1 |
| SAGE queries, H100 | ICSP, no k | (leaks) | 69.8 | 51.3 |
| SAGE queries, H150 | ICSP (oracle k) | (leaks) | 62.2 | 37.1 |
| SAGE queries, H150 | ICSP, no k | (leaks) | 63.6 | 34.4 |

The main bank holds 139 of the 601 episodes in SAGE's PushT queries, so it cannot be used on them.
