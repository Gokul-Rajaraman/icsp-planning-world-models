# tworoom

Success in %, mean over train seeds x eval seeds x episodes. `icsp − method` is the difference in success points with a hierarchical paired bootstrap 95% CI (positive: the reference is ahead; * = CI excludes 0). Blocks and wall-clock are per env replan. k info: what the method knows about the time to goal (k = oracle steps-to-go; budget = a horizon derived from the episode budget, which is 2k in the standard protocol; est = regressed from the two latents; - = nothing). NN dist = mean squared distance from planned latents to the nearest bank latent.

## Headline: ICSP variants vs the best baseline in each setting

Best baselines are picked on these same eval seeds (an optimistic choice for the baselines).

| setting | ICSP variant | k info | success | best planner baseline (A+B) | Δ [95% CI] | best k-free planner baseline | Δ [95% CI] | best model-free (C) | Δ [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| cross_off100_b200 | ICSP (oracle k) | k | 95.5 | cem_bank,cost=min,horizon=deadline (98.4) | -2.9* [-5.3, -0.8] | gcbc_warm (92.0) | +3.5 [-0.9, +8.0] | gcbc (99.6) | -4.1* [-7.3, -1.3] |
| cross_off100_b200 | ICSP, no k, fixed horizon | - | 96.9 | cem_bank,cost=min,horizon=deadline (98.4) | -1.5 [-3.9, +0.1] | gcbc_warm (92.0) | +4.9* [+0.4, +9.6] | gcbc (99.6) | -2.7 [-5.9, +0.0] |
| cross_off100_b200 | ICSP, estimated k | est | 95.6 | cem_bank,cost=min,horizon=deadline (98.4) | -2.8* [-5.3, -0.8] | gcbc_warm (92.0) | +3.6 [-0.5, +7.9] | gcbc (99.6) | -4.0* [-7.1, -1.6] |
| cross_off50_b100 | ICSP (oracle k) | k | 95.1 | cem_bank,cost=min,horizon=deadline (98.0) | -2.9* [-6.3, -0.3] | gcbc_warm (96.7) | -1.6 [-5.5, +1.7] | gcbc (98.4) | -3.3* [-7.2, -0.5] |
| cross_off50_b100 | ICSP, no k, fixed horizon | - | 96.9 | cem_bank,cost=min,horizon=deadline (98.0) | -1.1 [-3.2, +0.8] | gcbc_warm (96.7) | +0.3 [-2.8, +3.2] | gcbc (98.4) | -1.5 [-3.6, +0.0] |
| cross_off50_b100 | ICSP, estimated k | est | 98.0 | cem_bank,cost=min,horizon=deadline (98.0) | +0.0 [-2.0, +2.0] | gcbc_warm (96.7) | +1.3 [-2.1, +4.5] | gcbc (98.4) | -0.4 [-2.0, +0.3] |
| standard_off100_b200 | ICSP (oracle k) | k | 98.3 | retrieval (99.6) | -1.3 [-3.9, +0.8] | retrieval (99.6) | -1.3 [-3.9, +0.8] | gcbc,k (100.0) | -1.7* [-4.1, -0.1] |
| standard_off100_b200 | ICSP, no k, fixed horizon | - | 99.1 | retrieval (99.6) | -0.5 [-2.4, +1.3] | retrieval (99.6) | -0.5 [-2.4, +1.3] | gcbc,k (100.0) | -0.9 [-2.8, +0.0] |
| standard_off100_b200 | ICSP, estimated k | est | 98.8 | retrieval (99.6) | -0.8 [-3.2, +1.2] | retrieval (99.6) | -0.8 [-3.2, +1.2] | gcbc,k (100.0) | -1.2 [-3.5, +0.0] |
| standard_off100_b200 | ICSP, no k (deadline horizon) | budget | 99.1 | retrieval (99.6) | -0.5 [-2.4, +1.3] | retrieval (99.6) | -0.5 [-2.4, +1.3] | gcbc,k (100.0) | -0.9 [-2.8, +0.0] |
| standard_off25_b200 | ICSP, estimated k | est | 100.0 | gcbc_warm (100.0) | +0.0 [+0.0, +0.0] | gcbc_warm (100.0) | +0.0 [+0.0, +0.0] | gcbc (100.0) | +0.0 [+0.0, +0.0] |
| standard_off25_b200 | ICSP, no k (deadline horizon) | - | 100.0 | gcbc_warm (100.0) | +0.0 [+0.0, +0.0] | gcbc_warm (100.0) | +0.0 [+0.0, +0.0] | gcbc (100.0) | +0.0 [+0.0, +0.0] |
| standard_off25_b50 | ICSP (oracle k) | k | 99.1 | gcbc_warm,k (100.0) | -0.9 [-2.5, +0.0] | leflow_rel (100.0) | -0.9 [-2.5, +0.0] | gcbc,k (100.0) | -0.9 [-2.5, +0.0] |
| standard_off25_b50 | ICSP, no k, fixed horizon | - | 99.3 | gcbc_warm,k (100.0) | -0.7 [-2.3, +0.0] | leflow_rel (100.0) | -0.7 [-2.4, +0.0] | gcbc,k (100.0) | -0.7 [-2.3, +0.0] |
| standard_off25_b50 | ICSP, estimated k | est | 100.0 | gcbc_warm,k (100.0) | +0.0 [+0.0, +0.0] | leflow_rel (100.0) | +0.0 [+0.0, +0.0] | gcbc,k (100.0) | +0.0 [+0.0, +0.0] |
| standard_off50_b100 | ICSP (oracle k) | k | 99.1 | gcbc_warm,k (100.0) | -0.9 [-2.8, +0.0] | retrieval (99.6) | -0.5 [-2.5, +0.9] | iql (100.0) | -0.9 [-2.8, +0.0] |
| standard_off50_b100 | ICSP, no k, fixed horizon | - | 99.9 | gcbc_warm,k (100.0) | -0.1 [-0.8, +0.0] | retrieval (99.6) | +0.3 [-0.7, +1.6] | iql (100.0) | -0.1 [-0.8, +0.0] |
| standard_off50_b100 | ICSP, estimated k | est | 99.3 | gcbc_warm,k (100.0) | -0.7 [-2.3, +0.0] | retrieval (99.6) | -0.3 [-2.0, +1.2] | iql (100.0) | -0.7 [-2.3, +0.0] |
| standard_off50_b200 | ICSP, estimated k | est | 99.6 | cem_bank,cost=min,horizon=deadline (99.6) | +0.0 [-0.8, +0.8] | cem_bank,cost=min,horizon=deadline (99.6) | +0.0 [-0.8, +0.8] | gcbc (100.0) | -0.4 [-1.6, +0.0] |
| standard_off50_b200 | ICSP, no k (deadline horizon) | - | 99.9 | cem_bank,cost=min,horizon=deadline (99.6) | +0.3 [+0.0, +1.3] | cem_bank,cost=min,horizon=deadline (99.6) | +0.3 [+0.0, +1.3] | gcbc (100.0) | -0.1 [-0.8, +0.0] |
| stitch_off100_b200 | ICSP (oracle k) | k | 91.1 | gcbc_warm (96.5) | -5.5* [-9.6, -1.5] | gcbc_warm (96.5) | -5.5* [-9.6, -1.5] | gcbc (99.5) | -8.4* [-12.7, -4.8] |
| stitch_off100_b200 | ICSP, no k, fixed horizon | - | 93.6 | gcbc_warm (96.5) | -2.9 [-7.2, +1.2] | gcbc_warm (96.5) | -2.9 [-7.2, +1.2] | gcbc (99.5) | -5.9* [-10.0, -2.5] |
| stitch_off100_b200 | ICSP, estimated k | est | 91.3 | gcbc_warm (96.5) | -5.2* [-9.5, -1.2] | gcbc_warm (96.5) | -5.2* [-9.5, -1.2] | gcbc (99.5) | -8.1* [-12.4, -4.5] |
| stitch_off50_b100 | ICSP (oracle k) | k | 96.7 | cem_bank,cost=min,horizon=deadline (98.8) | -2.1* [-4.3, -0.3] | gcbc_warm (98.0) | -1.3 [-4.3, +1.3] | gcbc (100.0) | -3.3* [-6.0, -1.2] |
| stitch_off50_b100 | ICSP, no k, fixed horizon | - | 98.1 | cem_bank,cost=min,horizon=deadline (98.8) | -0.7 [-2.4, +0.8] | gcbc_warm (98.0) | +0.1 [-2.7, +2.7] | gcbc (100.0) | -1.9* [-4.1, -0.4] |
| stitch_off50_b100 | ICSP, estimated k | est | 97.9 | cem_bank,cost=min,horizon=deadline (98.8) | -0.9 [-3.1, +0.9] | gcbc_warm (98.0) | -0.1 [-3.5, +2.7] | gcbc (100.0) | -2.1 [-5.2, +0.0] |

## ICSP vs SAGE, LeFlow and SkiMo

Cells: neighbour success, then ICSP variant − neighbour [95% CI]. SAGE uses the oracle remaining offset unless marked k=est; LeFlow and SkiMo use no k; leflow_rel is the authors' checkpoint; SkiMo plans with its own learned skill dynamics.

**cross_off100_b200**

| ICSP variant | success | sage (98.0) | sage,k=est (87.2) | leflow (80.8) | leflow_rel (82.8) | skimo,cost=min (74.5) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 95.5 | -2.5 [-5.5, +0.1] | +8.3* [+2.7, +14.5] | +14.7* [+9.7, +20.1] | +12.7* [+7.6, +17.7] | +20.9* [+14.4, +28.0] |
| ICSP, no k, fixed horizon | 96.9 | -1.1 [-4.0, +1.3] | +9.7* [+4.4, +15.7] | +16.1* [+10.9, +21.6] | +14.1* [+8.9, +19.3] | +22.4* [+16.1, +29.3] |
| ICSP, estimated k | 95.6 | -2.4 [-5.5, +0.4] | +8.4* [+3.1, +14.8] | +14.8* [+10.0, +20.1] | +12.8* [+7.7, +17.7] | +21.1* [+14.8, +28.0] |

**cross_off50_b100**

| ICSP variant | success | sage (96.8) | sage,k=est (84.3) | leflow (90.4) | leflow_rel (91.6) | skimo,cost=min (74.7) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 95.1 | -1.7 [-4.1, +0.0] | +10.8* [+6.9, +15.2] | +4.7* [+1.6, +8.5] | +3.5* [+0.5, +6.9] | +20.4* [+14.8, +26.4] |
| ICSP, no k, fixed horizon | 96.9 | +0.1 [-1.2, +1.5] | +12.7* [+8.3, +17.3] | +6.5* [+2.9, +10.8] | +5.3* [+1.6, +9.6] | +22.3* [+16.4, +28.8] |
| ICSP, estimated k | 98.0 | +1.2 [-0.4, +3.6] | +13.7* [+8.9, +19.2] | +7.6* [+3.3, +12.8] | +6.4* [+2.0, +11.3] | +23.3* [+17.2, +30.4] |

**standard_off100_b200**

| ICSP variant | success | sage (98.7) | sage,k=est (84.1) | leflow (77.7) | leflow_rel (78.0) | skimo,cost=min (75.2) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 98.3 | -0.4 [-2.8, +1.5] | +14.1* [+9.7, +19.1] | +20.5* [+14.8, +26.5] | +20.3* [+14.8, +25.9] | +23.1* [+16.8, +29.7] |
| ICSP, no k, fixed horizon | 99.1 | +0.4 [-1.5, +2.1] | +14.9* [+10.5, +19.9] | +21.3* [+15.6, +27.3] | +21.1* [+15.6, +26.8] | +23.9* [+17.3, +30.9] |
| ICSP, estimated k | 98.8 | +0.1 [-2.3, +2.0] | +14.7* [+10.1, +19.7] | +21.1* [+15.3, +26.9] | +20.8* [+15.2, +26.3] | +23.6* [+16.9, +30.7] |
| ICSP, no k (deadline horizon) | 99.1 | +0.4 [-1.5, +2.1] | +14.9* [+10.5, +19.9] | +21.3* [+15.6, +27.3] | +21.1* [+15.6, +26.8] | +23.9* [+17.3, +30.9] |

**standard_off25_b200**

| ICSP variant | success | sage,k=est (99.6) | leflow (99.9) | leflow_rel (100.0) | skimo,cost=min (93.9) |
|---|---|---|---|---|---|
| ICSP, estimated k | 100.0 | +0.4 [+0.0, +1.9] | +0.1 [+0.0, +0.8] | +0.0 [+0.0, +0.0] | +6.1* [+3.2, +9.5] |
| ICSP, no k (deadline horizon) | 100.0 | +0.4 [+0.0, +1.9] | +0.1 [+0.0, +0.8] | +0.0 [+0.0, +0.0] | +6.1* [+3.2, +9.5] |

**standard_off25_b50**

| ICSP variant | success | sage (99.7) | sage,k=est (92.7) | leflow (99.6) | leflow_rel (100.0) | skimo,cost=min (89.2) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 99.1 | -0.7 [-2.4, +0.8] | +6.4* [+2.7, +10.7] | -0.5 [-2.1, +0.8] | -0.9 [-2.5, +0.0] | +9.9* [+6.1, +14.1] |
| ICSP, no k, fixed horizon | 99.3 | -0.4 [-2.1, +0.9] | +6.7* [+2.8, +11.1] | -0.3 [-1.6, +0.8] | -0.7 [-2.4, +0.0] | +10.1* [+6.3, +14.4] |
| ICSP, estimated k | 100.0 | +0.3 [+0.0, +1.2] | +7.3* [+3.2, +12.0] | +0.4 [+0.0, +1.6] | +0.0 [+0.0, +0.0] | +10.8* [+6.7, +15.6] |

**standard_off50_b100**

| ICSP variant | success | sage (99.5) | sage,k=est (88.5) | leflow (96.1) | leflow_rel (99.2) | skimo,cost=min (84.0) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 99.1 | -0.4 [-2.4, +1.5] | +10.5* [+5.7, +15.6] | +2.9* [+0.1, +6.4] | -0.1 [-1.7, +1.3] | +15.1* [+9.9, +20.9] |
| ICSP, no k, fixed horizon | 99.9 | +0.4 [-0.7, +1.9] | +11.3* [+6.8, +16.4] | +3.7* [+1.3, +7.2] | +0.7 [-0.3, +2.4] | +15.9* [+10.5, +22.1] |
| ICSP, estimated k | 99.3 | -0.1 [-2.0, +1.6] | +10.8* [+5.9, +16.0] | +3.2* [+0.4, +6.8] | +0.1 [-1.6, +1.6] | +15.3* [+9.9, +21.5] |

**standard_off50_b200**

| ICSP variant | success | sage,k=est (96.4) | leflow (97.9) | leflow_rel (99.2) | skimo,cost=min (86.8) |
|---|---|---|---|---|---|
| ICSP, estimated k | 99.6 | +3.2* [+0.7, +6.7] | +1.7 [-0.3, +4.5] | +0.4 [-0.8, +2.0] | +12.8* [+7.3, +19.1] |
| ICSP, no k (deadline horizon) | 99.9 | +3.5* [+1.1, +6.9] | +2.0* [+0.0, +4.8] | +0.7 [-0.3, +2.4] | +13.1* [+7.6, +19.6] |

**stitch_off100_b200**

| ICSP variant | success | sage (96.0) | sage,k=est (78.5) | leflow (85.5) | leflow_rel (86.4) | skimo,cost=min (36.3) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 91.1 | -4.9* [-9.1, -1.5] | +12.5* [+6.7, +19.1] | +5.6* [+0.3, +11.9] | +4.7* [+0.4, +8.9] | +54.8* [+46.8, +62.3] |
| ICSP, no k, fixed horizon | 93.6 | -2.4 [-6.3, +0.8] | +15.1* [+9.3, +21.9] | +8.1* [+2.3, +14.7] | +7.2* [+3.1, +11.6] | +57.3* [+49.2, +64.8] |
| ICSP, estimated k | 91.3 | -4.7* [-8.5, -1.3] | +12.8* [+7.1, +19.6] | +5.9* [+0.5, +12.3] | +4.9* [+0.8, +9.2] | +55.1* [+46.9, +62.7] |

**stitch_off50_b100**

| ICSP variant | success | sage (98.3) | sage,k=est (85.1) | leflow (93.5) | leflow_rel (94.4) | skimo,cost=min (71.3) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 96.7 | -1.6 [-3.6, +0.0] | +11.6* [+5.9, +18.1] | +3.2* [+0.5, +6.9] | +2.3 [-0.1, +5.5] | +25.3* [+18.1, +32.9] |
| ICSP, no k, fixed horizon | 98.1 | -0.1 [-2.4, +1.7] | +13.1* [+7.2, +19.9] | +4.7* [+1.2, +8.9] | +3.7* [+0.7, +7.5] | +26.8* [+19.7, +34.3] |
| ICSP, estimated k | 97.9 | -0.4 [-2.3, +1.1] | +12.8* [+7.5, +19.1] | +4.4* [+1.5, +8.1] | +3.5* [+0.7, +6.8] | +26.5* [+19.3, +33.7] |

## cross_off100_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 98.4 | 5 | -2.9* [-5.3, -0.8] | 42085 | 0.233 | 10.8 |
| A | lewm | - | 11.2 | 5 | +84.3* [+78.8, +89.7] | 45000 | 0.250 | 35.0 |
| B | gcbc_warm | - | 92.0 | 15 | +3.5 [-0.9, +8.0] | 45005 | 0.255 | 14.5 |
| B | icsp | k | 95.5 | 15 | - | 41631 | 0.230 | 12.3 |
| B | icsp,k=est,horizon=nominal | est | 95.6 | 15 | -0.1 [-2.3, +1.9] | 42023 | 0.235 | 10.5 |
| B | icsp,k=none,horizon=max | - | 96.9 | 15 | -1.5 [-3.6, +0.1] | 42020 | 0.237 | 10.3 |
| B | leflow | - | 80.8 | 15 | +14.7* [+9.7, +20.1] | 5120 | 0.037 | 13.3 |
| B | leflow_rel | - | 82.8 | 5 | +12.7* [+7.6, +17.7] | 320 | 0.009 | 12.7 |
| B | sage | k | 98.0 | 15 | -2.5 [-5.5, +0.1] | 29965 | 0.219 | 29.2 |
| B | sage,k=est | est | 87.2 | 15 | +8.3* [+2.7, +14.5] | 35233 | 0.190 | 27.4 |
| B | spirl,horizon=max | - | 90.8 | 15 | +4.7* [+1.3, +8.3] | 42020 | 0.237 | 9.5 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 74.5 | 15 | +20.9* [+14.4, +28.0] | 0 | 0.006 | 9.2 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 99.6 | 15 | -4.1* [-7.3, -1.3] | 1 | 0.001 | - |

NN distance of real observed latents (reference): 0.4

## cross_off50_b100

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 98.0 | 5 | -2.9* [-6.3, -0.3] | 43275 | 0.232 | 10.7 |
| A | lewm | - | 57.6 | 5 | +37.5* [+29.1, +46.1] | 45000 | 0.246 | 25.0 |
| B | gcbc_warm | - | 96.7 | 15 | -1.6 [-5.5, +1.7] | 45005 | 0.252 | 10.9 |
| B | icsp | k | 95.1 | 15 | - | 42508 | 0.225 | 13.5 |
| B | icsp,k=est,horizon=nominal | est | 98.0 | 15 | -2.9* [-6.7, -0.4] | 42152 | 0.233 | 10.2 |
| B | icsp,k=none,horizon=max | - | 96.9 | 15 | -1.9* [-4.4, -0.1] | 42020 | 0.236 | 10.4 |
| B | leflow | - | 90.4 | 15 | +4.7* [+1.6, +8.5] | 5120 | 0.037 | 11.1 |
| B | leflow_rel | - | 91.6 | 5 | +3.5* [+0.5, +6.9] | 320 | 0.009 | 11.2 |
| B | sage | k | 96.8 | 15 | -1.7 [-4.1, +0.0] | 45000 | 0.228 | 17.6 |
| B | sage,k=est | est | 84.3 | 15 | +10.8* [+6.9, +15.2] | 39951 | 0.266 | 21.6 |
| B | spirl,horizon=max | - | 93.1 | 15 | +2.0 [-1.6, +5.9] | 42020 | 0.236 | 9.5 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 74.7 | 15 | +20.4* [+14.8, +26.4] | 0 | 0.007 | 9.0 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 98.4 | 15 | -3.3* [-7.2, -0.5] | 1 | 0.001 | - |

NN distance of real observed latents (reference): 0.2

## standard_off100_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem,cost=last,horizon=deadline | budget | 20.8 | 5 | +77.5* [+70.0, +84.3] | 43088 | 0.232 | 18.3 |
| A | cem,cost=last,horizon=short | - | 14.4 | 5 | +83.9* [+76.9, +90.3] | 45000 | 0.228 | 36.3 |
| A | cem,cost=min,horizon=deadline | budget | 55.6 | 5 | +42.7* [+36.4, +48.8] | 42750 | 0.235 | 20.4 |
| A | cem,cost=min,horizon=max | - | 56.4 | 5 | +41.9* [+35.3, +48.1] | 42000 | 0.227 | 18.7 |
| A | cem,cost=min,horizon=short | - | 21.6 | 5 | +76.7* [+70.4, +82.3] | 45000 | 0.228 | 38.1 |
| A | cem_bank,cost=last,horizon=deadline | budget | 82.0 | 5 | +16.3* [+8.7, +24.8] | 42741 | 0.231 | 8.7 |
| A | cem_bank,cost=last,horizon=short | - | 42.0 | 5 | +56.3* [+48.9, +62.9] | 45000 | 0.228 | 27.2 |
| A | cem_bank,cost=min,horizon=deadline | budget | 99.6 | 5 | -1.3 [-3.7, +0.8] | 42025 | 0.231 | 10.7 |
| A | cem_bank,cost=min,horizon=short | - | 62.8 | 5 | +35.5* [+28.1, +42.8] | 45000 | 0.228 | 34.2 |
| A | cem_manifold,cost=last,horizon=deadline | budget | 23.2 | 5 | +75.1* [+68.5, +81.2] | 43101 | 0.305 | 13.0 |
| A | cem_manifold,cost=last,horizon=short | - | 10.4 | 5 | +87.9* [+82.3, +92.7] | 45000 | 0.304 | 18.1 |
| A | cem_manifold,cost=min,horizon=deadline | budget | 61.6 | 5 | +36.7* [+29.9, +43.3] | 42689 | 0.295 | 14.3 |
| A | cem_manifold,cost=min,horizon=short | - | 25.2 | 5 | +73.1* [+64.4, +81.7] | 45000 | 0.305 | 15.9 |
| A | icem,cost=last,horizon=deadline | budget | 27.2 | 5 | +71.1* [+63.7, +77.9] | 44349 | 0.283 | 26.7 |
| A | icem,cost=last,horizon=short | - | 20.8 | 5 | +77.5* [+71.5, +83.2] | 44925 | 0.300 | 40.7 |
| A | icem,cost=min,horizon=deadline | budget | 74.4 | 5 | +23.9* [+14.9, +32.8] | 44237 | 0.289 | 19.1 |
| A | icem,cost=min,horizon=short | - | 26.0 | 5 | +72.3* [+65.3, +79.1] | 44925 | 0.296 | 43.9 |
| A | lewm | - | 10.8 | 5 | +87.5* [+80.8, +93.1] | 45000 | 0.249 | 34.1 |
| A | mppi,cost=last,horizon=deadline | budget | 27.2 | 5 | +71.1* [+64.8, +77.2] | 43094 | 0.232 | 16.1 |
| A | mppi,cost=last,horizon=short | - | 15.6 | 5 | +82.7* [+76.3, +88.4] | 45000 | 0.232 | 29.8 |
| A | mppi,cost=min,horizon=deadline | budget | 60.4 | 5 | +37.9* [+30.7, +45.1] | 42688 | 0.232 | 19.9 |
| A | mppi,cost=min,horizon=short | - | 24.4 | 5 | +73.9* [+66.9, +80.1] | 45000 | 0.228 | 37.1 |
| A | retrieval | - | 99.6 | 5 | -1.3 [-3.9, +0.8] | 0 | 0.001 | - |
| B | gcbc_seeded | - | 53.9 | 15 | +44.4* [+37.1, +51.5] | 45480 | 0.245 | 29.1 |
| B | gcbc_seeded,k | k | 88.7 | 15 | +9.6* [+4.4, +15.3] | 45480 | 0.243 | 21.4 |
| B | gcbc_warm | - | 95.6 | 15 | +2.7 [-2.0, +6.9] | 45005 | 0.254 | 13.0 |
| B | gcbc_warm,k | k | 98.1 | 15 | +0.1 [-3.1, +3.1] | 45005 | 0.251 | 13.0 |
| B | icsp | k | 98.3 | 15 | - | 41543 | 0.229 | 10.9 |
| B | icsp,budget_frac=0.25 | k | 95.3 | 15 | +2.9* [+0.8, +5.7] | 8305 | 0.053 | 9.2 |
| B | icsp,cost=last | k | 82.3 | 15 | +16.0* [+10.3, +22.3] | 42235 | 0.283 | 11.4 |
| B | icsp,horizon=deadline | k+budget | 99.2 | 15 | -0.9 [-2.4, +0.0] | 42020 | 0.238 | 10.2 |
| B | icsp,k=est | est | 98.8 | 15 | -0.5 [-2.0, +0.8] | 42121 | 0.236 | 10.1 |
| B | icsp,k=est,horizon=nominal | est | 98.8 | 15 | -0.5 [-2.0, +0.8] | 42121 | 0.239 | 10.1 |
| B | icsp,k=none | budget | 99.1 | 15 | -0.8 [-2.3, +0.0] | 42017 | 0.247 | 10.1 |
| B | icsp,k=none,horizon=max | - | 99.1 | 15 | -0.8 [-2.3, +0.0] | 42020 | 0.236 | 10.0 |
| B | icsp,k_scale=0.5 | k*0.5+k | 92.9 | 15 | +5.3* [+2.4, +8.7] | 42841 | 0.228 | 16.5 |
| B | icsp,k_scale=2.0 | k*2+k | 99.2 | 15 | -0.9 [-2.4, +0.0] | 42038 | 0.237 | 10.3 |
| B | icsp,prior_mode=feedback | k | 99.7 | 15 | -1.5 [-3.6, +0.0] | 41448 | 0.236 | 13.0 |
| B | icsp,samples=100 | k | 95.2 | 15 | +3.1* [+1.1, +5.6] | 43969 | 0.282 | 13.2 |
| B | icsp,samples=1000 | k | 96.7 | 15 | +1.6* [+0.3, +3.5] | 36823 | 0.195 | 9.3 |
| B | icsp,select=best | k | 96.8 | 15 | +1.5 [-0.9, +3.9] | 41870 | 0.295 | 12.4 |
| B | icsp,select=shoot | k | 92.4 | 15 | +5.9* [+2.1, +9.9] | 45000 | 0.249 | 10.9 |
| B | icsp,skill_len=3 | k | 97.9 | 15 | +0.4 [-0.8, +1.9] | 41551 | 0.237 | 10.8 |
| B | icsp,skill_len=8 | k | 99.2 | 15 | -0.9 [-3.2, +0.7] | 41890 | 0.226 | 10.4 |
| B | leflow | - | 77.7 | 15 | +20.5* [+14.8, +26.5] | 5120 | 0.037 | 12.9 |
| B | leflow_rel | - | 78.0 | 5 | +20.3* [+14.8, +25.9] | 320 | 0.009 | 11.7 |
| B | prior_bon | k | 47.5 | 15 | +50.8* [+42.8, +59.3] | 0 | 0.001 | - |
| B | prior_bon,k=none | - | 49.1 | 15 | +49.2* [+41.9, +56.7] | 0 | 0.001 | - |
| B | prior_mean | k | 35.2 | 15 | +63.1* [+56.3, +70.0] | 0 | 0.001 | - |
| B | prior_mean,k=none | - | 35.5 | 15 | +62.8* [+55.1, +70.4] | 0 | 0.001 | - |
| B | sage | k | 98.7 | 15 | -0.4 [-2.8, +1.5] | 29956 | 0.145 | 29.2 |
| B | sage,k=est | est | 84.1 | 15 | +14.1* [+9.7, +19.1] | 34388 | 0.182 | 27.1 |
| B | spirl | k | 90.4 | 15 | +7.9* [+4.5, +11.6] | 41870 | 0.225 | 14.9 |
| B | spirl,horizon=max | - | 90.7 | 15 | +7.6* [+3.7, +12.0] | 42020 | 0.236 | 9.5 |
| B | vq,horizon=max,select=best | - | 96.8 | 15 | +1.5 [-1.5, +4.4] | 42020 | 0.237 | 9.9 |
| B | vq,select=best | k | 94.1 | 15 | +4.1* [+1.2, +7.7] | 41893 | 0.229 | 10.3 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 75.2 | 15 | +23.1* [+16.8, +29.7] | 0 | 0.006 | 9.1 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 99.9 | 15 | -1.6* [-4.0, -0.1] | 1 | 0.001 | - |
| C | gcbc,k | k | 100.0 | 15 | -1.7* [-4.1, -0.1] | 1 | 0.001 | - |
| C | hiql | - | 99.9 | 15 | -1.6* [-4.0, -0.1] | 0 | 0.001 | - |
| C | iql | - | 99.9 | 15 | -1.6* [-4.0, -0.1] | 0 | 0.001 | - |

NN distance of real observed latents (reference): 0.3

## standard_off25_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | - | 100.0 | 5 | - | 42000 | 0.237 | 9.7 |
| A | lewm | - | 91.2 | 5 | - | 45000 | 0.262 | 17.9 |
| B | gcbc_warm | - | 100.0 | 15 | - | 45005 | 0.252 | 9.4 |
| B | icsp,k=est,horizon=nominal | est | 100.0 | 15 | - | 43030 | 0.231 | 9.7 |
| B | icsp,k=none | - | 100.0 | 15 | - | 42020 | 0.237 | 9.5 |
| B | leflow | - | 99.9 | 15 | - | 5120 | 0.038 | 9.3 |
| B | leflow_rel | - | 100.0 | 5 | - | 320 | 0.009 | 9.5 |
| B | sage,k=est | est | 99.6 | 15 | - | 44843 | 0.235 | 14.2 |
| B | spirl | k | 97.6 | 15 | - | 43505 | 0.275 | 15.6 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 93.9 | 15 | - | 0 | 0.008 | 9.0 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 100.0 | 15 | - | 1 | 0.001 | - |

NN distance of real observed latents (reference): 0.2

## standard_off25_b50

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem,cost=last,horizon=deadline | budget | 88.8 | 5 | +10.3* [+5.6, +15.9] | 45000 | 0.416 | 11.4 |
| A | cem,cost=last,horizon=short | - | 90.4 | 5 | +8.7* [+4.4, +13.5] | 45000 | 0.229 | 12.9 |
| A | cem,cost=min,horizon=deadline | budget | 99.2 | 5 | -0.1 [-2.3, +2.0] | 45000 | 0.240 | 10.4 |
| A | cem,cost=min,horizon=max | - | 97.6 | 5 | +1.5 [-0.8, +4.4] | 42000 | 0.319 | 10.3 |
| A | cem,cost=min,horizon=short | - | 94.8 | 5 | +4.3* [+1.2, +8.3] | 45000 | 0.225 | 12.1 |
| A | cem_bank,cost=last,horizon=deadline | budget | 95.2 | 5 | +3.9* [+0.9, +7.3] | 45000 | 0.439 | 9.7 |
| A | cem_bank,cost=last,horizon=short | - | 96.0 | 5 | +3.1* [+0.8, +5.6] | 45000 | 0.411 | 9.6 |
| A | cem_bank,cost=min,horizon=deadline | budget | 100.0 | 5 | -0.9 [-2.5, +0.0] | 45000 | 0.440 | 9.9 |
| A | cem_bank,cost=min,horizon=short | - | 98.4 | 5 | +0.7 [-0.7, +2.5] | 45000 | 0.417 | 10.6 |
| A | cem_manifold,cost=last,horizon=deadline | budget | 90.0 | 5 | +9.1* [+4.7, +14.1] | 45000 | 0.435 | 9.6 |
| A | cem_manifold,cost=last,horizon=short | - | 88.0 | 5 | +11.1* [+6.4, +16.4] | 45000 | 0.594 | 9.9 |
| A | cem_manifold,cost=min,horizon=deadline | budget | 98.8 | 5 | +0.3 [-1.9, +2.4] | 45000 | 0.440 | 9.1 |
| A | cem_manifold,cost=min,horizon=short | - | 93.6 | 5 | +5.5* [+1.7, +9.9] | 45000 | 0.417 | 8.6 |
| A | icem,cost=last,horizon=deadline | budget | 75.6 | 5 | +23.5* [+15.1, +32.1] | 44880 | 0.291 | 13.7 |
| A | icem,cost=last,horizon=short | - | 93.6 | 5 | +5.5* [+1.3, +9.9] | 44925 | 0.301 | 17.9 |
| A | icem,cost=min,horizon=deadline | budget | 99.2 | 5 | -0.1 [-2.3, +2.1] | 44853 | 0.310 | 10.7 |
| A | icem,cost=min,horizon=short | - | 94.8 | 5 | +4.3* [+0.8, +8.1] | 44925 | 0.296 | 17.2 |
| A | lewm | - | 88.8 | 5 | +10.3* [+5.6, +16.0] | 45000 | 0.250 | 13.0 |
| A | mppi,cost=last,horizon=deadline | budget | 93.6 | 5 | +5.5* [+1.5, +10.0] | 45000 | 0.424 | 9.9 |
| A | mppi,cost=last,horizon=short | - | 94.8 | 5 | +4.3* [+0.8, +8.5] | 45000 | 0.230 | 11.6 |
| A | mppi,cost=min,horizon=deadline | budget | 99.6 | 5 | -0.5 [-2.4, +1.3] | 45000 | 0.438 | 10.1 |
| A | mppi,cost=min,horizon=short | - | 96.8 | 5 | +2.3 [-0.8, +6.4] | 45000 | 0.232 | 11.8 |
| A | retrieval | - | 97.2 | 5 | +1.9 [-0.3, +4.3] | 0 | 0.002 | - |
| B | gcbc_seeded | - | 99.2 | 15 | -0.1 [-2.0, +2.0] | 45480 | 0.246 | 9.3 |
| B | gcbc_seeded,k | k | 100.0 | 15 | -0.9 [-2.5, +0.0] | 45480 | 0.243 | 9.0 |
| B | gcbc_warm | - | 99.9 | 15 | -0.8 [-2.4, +0.3] | 45005 | 0.331 | 9.4 |
| B | gcbc_warm,k | k | 100.0 | 15 | -0.9 [-2.5, +0.0] | 45005 | 0.247 | 9.0 |
| B | icsp | k | 99.1 | 15 | - | 43505 | 0.282 | 10.4 |
| B | icsp,k=est,horizon=nominal | est | 100.0 | 15 | -0.9 [-2.5, +0.0] | 43030 | 0.227 | 9.7 |
| B | icsp,k=none,horizon=max | - | 99.3 | 15 | -0.3 [-1.9, +1.1] | 42020 | 0.232 | 9.5 |
| B | leflow | - | 99.6 | 15 | -0.5 [-2.1, +0.8] | 5120 | 0.038 | 9.2 |
| B | leflow_rel | - | 100.0 | 5 | -0.9 [-2.5, +0.0] | 320 | 0.012 | 9.5 |
| B | prior_bon | k | 61.5 | 15 | +37.6* [+31.3, +44.4] | 0 | 0.002 | - |
| B | prior_bon,k=none | - | 62.7 | 15 | +36.4* [+29.1, +44.7] | 0 | 0.001 | - |
| B | prior_mean | k | 64.4 | 15 | +34.7* [+24.0, +48.0] | 0 | 0.001 | - |
| B | prior_mean,k=none | - | 64.3 | 15 | +34.8* [+23.1, +49.2] | 0 | 0.025 | - |
| B | sage | k | 99.7 | 15 | -0.7 [-2.4, +0.8] | 45000 | 0.230 | 9.6 |
| B | sage,k=est | est | 92.7 | 15 | +6.4* [+2.7, +10.7] | 44869 | 0.229 | 14.0 |
| B | spirl | k | 94.7 | 15 | +4.4* [+2.0, +7.5] | 43505 | 0.223 | 11.9 |
| B | spirl,horizon=max | - | 96.4 | 15 | +2.7* [+0.5, +5.2] | 42020 | 0.240 | 9.0 |
| B | vq,horizon=max,select=best | - | 88.1 | 15 | +10.9* [+6.7, +16.0] | 42020 | 0.248 | 9.2 |
| B | vq,select=best | k | 92.7 | 15 | +6.4* [+2.7, +11.1] | 43505 | 0.230 | 9.9 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 89.2 | 15 | +9.9* [+6.1, +14.1] | 0 | 0.007 | 9.2 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 100.0 | 15 | -0.9 [-2.5, +0.0] | 1 | 0.001 | - |
| C | gcbc,k | k | 100.0 | 15 | -0.9 [-2.5, +0.0] | 1 | 0.001 | - |
| C | hiql | - | 100.0 | 15 | -0.9 [-2.5, +0.0] | 0 | 0.001 | - |
| C | iql | - | 99.9 | 15 | -0.8 [-2.4, +0.4] | 0 | 0.001 | - |

NN distance of real observed latents (reference): 0.2

## standard_off50_b100

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem,cost=last,horizon=deadline | budget | 66.8 | 5 | +32.3* [+22.8, +41.7] | 44160 | 0.235 | 13.7 |
| A | cem,cost=last,horizon=short | - | 59.2 | 5 | +39.9* [+32.1, +47.5] | 45000 | 0.229 | 26.0 |
| A | cem,cost=min,horizon=deadline | budget | 94.8 | 5 | +4.3* [+1.6, +7.5] | 43499 | 0.243 | 11.8 |
| A | cem,cost=min,horizon=max | - | 95.2 | 5 | +3.9* [+0.8, +7.2] | 42000 | 0.228 | 11.3 |
| A | cem,cost=min,horizon=short | - | 64.8 | 5 | +34.3* [+26.5, +42.3] | 45000 | 0.231 | 26.9 |
| A | cem_bank,cost=last,horizon=deadline | budget | 84.8 | 5 | +14.3* [+9.6, +19.3] | 44043 | 0.235 | 9.0 |
| A | cem_bank,cost=last,horizon=short | - | 81.6 | 5 | +17.5* [+10.0, +26.4] | 45000 | 0.229 | 15.2 |
| A | cem_bank,cost=min,horizon=deadline | budget | 99.6 | 5 | -0.5 [-2.4, +0.0] | 43199 | 0.234 | 10.2 |
| A | cem_bank,cost=min,horizon=short | - | 89.2 | 5 | +9.9* [+4.8, +15.2] | 45000 | 0.230 | 19.6 |
| A | cem_manifold,cost=last,horizon=deadline | budget | 67.2 | 5 | +31.9* [+24.8, +39.1] | 44159 | 0.312 | 10.4 |
| A | cem_manifold,cost=last,horizon=short | - | 51.6 | 5 | +47.5* [+39.9, +54.4] | 45000 | 0.296 | 14.4 |
| A | cem_manifold,cost=min,horizon=deadline | budget | 95.2 | 5 | +3.9* [+1.3, +6.5] | 43464 | 0.315 | 10.4 |
| A | cem_manifold,cost=min,horizon=short | - | 66.0 | 5 | +33.1* [+26.0, +40.0] | 45000 | 0.294 | 12.6 |
| A | icem,cost=last,horizon=deadline | budget | 34.8 | 5 | +64.3* [+55.6, +72.1] | 44640 | 0.289 | 18.3 |
| A | icem,cost=last,horizon=short | - | 68.0 | 5 | +31.1* [+21.1, +41.2] | 44925 | 0.302 | 32.5 |
| A | icem,cost=min,horizon=deadline | budget | 98.4 | 5 | +0.7 [-2.1, +3.3] | 44415 | 0.300 | 11.8 |
| A | icem,cost=min,horizon=short | - | 73.6 | 5 | +25.5* [+18.8, +32.4] | 44925 | 0.306 | 34.0 |
| A | lewm | - | 52.8 | 5 | +46.3* [+37.6, +54.4] | 45000 | 0.248 | 25.6 |
| A | mppi,cost=last,horizon=deadline | budget | 80.0 | 5 | +19.1* [+12.8, +25.3] | 44170 | 0.235 | 10.5 |
| A | mppi,cost=last,horizon=short | - | 67.2 | 5 | +31.9* [+25.5, +38.1] | 45000 | 0.229 | 22.0 |
| A | mppi,cost=min,horizon=deadline | budget | 98.0 | 5 | +1.1 [-1.1, +3.6] | 43390 | 0.237 | 11.0 |
| A | mppi,cost=min,horizon=short | - | 76.8 | 5 | +22.3* [+16.0, +28.8] | 45000 | 0.229 | 25.8 |
| A | retrieval | - | 99.6 | 5 | -0.5 [-2.5, +0.9] | 0 | 0.001 | - |
| B | gcbc_seeded | - | 92.3 | 15 | +6.8* [+2.8, +11.5] | 45480 | 0.248 | 14.1 |
| B | gcbc_seeded,k | k | 99.5 | 15 | -0.4 [-2.1, +1.1] | 45480 | 0.248 | 11.6 |
| B | gcbc_warm | - | 98.3 | 15 | +0.8 [-1.7, +3.7] | 45005 | 0.308 | 10.9 |
| B | gcbc_warm,k | k | 100.0 | 15 | -0.9 [-2.8, +0.0] | 45005 | 0.250 | 10.6 |
| B | icsp | k | 99.1 | 15 | - | 42415 | 0.229 | 10.5 |
| B | icsp,k=est,horizon=nominal | est | 99.3 | 15 | -0.3 [-1.9, +0.8] | 42659 | 0.237 | 9.9 |
| B | icsp,k=none,horizon=max | - | 99.9 | 15 | -0.8 [-2.7, +0.0] | 42020 | 0.238 | 9.9 |
| B | leflow | - | 96.1 | 15 | +2.9* [+0.1, +6.4] | 5120 | 0.037 | 10.2 |
| B | leflow_rel | - | 99.2 | 5 | -0.1 [-1.7, +1.3] | 320 | 0.010 | 9.7 |
| B | prior_bon | k | 57.3 | 15 | +41.7* [+34.1, +49.3] | 0 | 0.001 | - |
| B | prior_bon,k=none | - | 59.7 | 15 | +39.3* [+31.2, +47.3] | 0 | 0.001 | - |
| B | prior_mean | k | 57.2 | 15 | +41.9* [+34.0, +49.6] | 0 | 0.001 | - |
| B | prior_mean,k=none | - | 57.2 | 15 | +41.9* [+34.1, +49.5] | 0 | 0.001 | - |
| B | sage | k | 99.5 | 15 | -0.4 [-2.4, +1.5] | 45000 | 0.230 | 17.2 |
| B | sage,k=est | est | 88.5 | 15 | +10.5* [+5.7, +15.6] | 41350 | 0.222 | 19.8 |
| B | spirl | k | 92.7 | 15 | +6.4* [+2.7, +10.8] | 42627 | 0.222 | 14.4 |
| B | spirl,horizon=max | - | 94.5 | 15 | +4.5* [+1.6, +8.3] | 42020 | 0.419 | 9.4 |
| B | vq,horizon=max,select=best | - | 94.0 | 15 | +5.1* [+2.0, +8.3] | 42020 | 0.237 | 9.7 |
| B | vq,select=best | k | 93.5 | 15 | +5.6* [+1.9, +9.7] | 42737 | 0.283 | 10.2 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 84.0 | 15 | +15.1* [+9.9, +20.9] | 0 | 0.007 | 9.0 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 100.0 | 15 | -0.9 [-2.8, +0.0] | 1 | 0.001 | - |
| C | gcbc,k | k | 100.0 | 15 | -0.9 [-2.8, +0.0] | 1 | 0.001 | - |
| C | hiql | - | 100.0 | 15 | -0.9 [-2.8, +0.0] | 0 | 0.001 | - |
| C | iql | - | 100.0 | 15 | -0.9 [-2.8, +0.0] | 0 | 0.001 | - |

NN distance of real observed latents (reference): 0.2

## standard_off50_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | - | 99.6 | 5 | - | 42021 | 0.233 | 10.2 |
| A | lewm | - | 57.6 | 5 | - | 45000 | 0.251 | 27.9 |
| B | gcbc_warm | - | 99.2 | 15 | - | 45005 | 0.258 | 11.2 |
| B | icsp,k=est,horizon=nominal | est | 99.6 | 15 | - | 42666 | 0.237 | 9.9 |
| B | icsp,k=none | - | 99.9 | 15 | - | 42020 | 0.237 | 9.9 |
| B | leflow | - | 97.9 | 15 | - | 5120 | 0.038 | 10.4 |
| B | leflow_rel | - | 99.2 | 5 | - | 320 | 0.010 | 9.8 |
| B | sage,k=est | est | 96.4 | 15 | - | 41253 | 0.227 | 20.1 |
| B | spirl | k | 94.8 | 15 | - | 42732 | 0.228 | 17.2 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 86.8 | 15 | - | 0 | 0.007 | 8.8 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 100.0 | 15 | - | 1 | 0.001 | - |

NN distance of real observed latents (reference): 0.2

## stitch_off100_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 95.6 | 5 | -4.5* [-8.5, -0.8] | 42179 | 0.583 | 12.3 |
| A | lewm | - | 23.2 | 5 | +67.9* [+59.7, +75.1] | 45000 | 0.638 | 24.9 |
| B | gcbc_warm | - | 96.5 | 15 | -5.5* [-9.6, -1.5] | 45005 | 0.260 | 12.3 |
| B | icsp | k | 91.1 | 15 | - | 41757 | 0.228 | 14.3 |
| B | icsp,k=est,horizon=nominal | est | 91.3 | 15 | -0.3 [-2.3, +1.6] | 42023 | 0.240 | 10.5 |
| B | icsp,k=none,horizon=max | - | 93.6 | 15 | -2.5* [-5.2, -0.1] | 42020 | 0.239 | 10.9 |
| B | leflow | - | 85.5 | 15 | +5.6* [+0.3, +11.9] | 5120 | 0.041 | 13.3 |
| B | leflow_rel | - | 86.4 | 5 | +4.7* [+0.4, +8.9] | 320 | 0.009 | 11.3 |
| B | sage | k | 96.0 | 15 | -4.9* [-9.1, -1.5] | 30460 | 0.179 | 27.8 |
| B | sage,k=est | est | 78.5 | 15 | +12.5* [+6.7, +19.1] | 36276 | 0.196 | 24.3 |
| B | spirl,horizon=max | - | 67.1 | 15 | +24.0* [+18.0, +30.4] | 42020 | 0.236 | 9.0 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 36.3 | 15 | +54.8* [+46.8, +62.3] | 0 | 0.006 | 8.5 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 99.5 | 15 | -8.4* [-12.7, -4.8] | 1 | 0.001 | - |

NN distance of real observed latents (reference): 0.2

## stitch_off50_b100

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 98.8 | 5 | -2.1* [-4.3, -0.3] | 43206 | 0.403 | 10.7 |
| A | lewm | - | 62.0 | 5 | +34.7* [+26.0, +43.6] | 45000 | 0.253 | 21.8 |
| B | gcbc_warm | - | 98.0 | 15 | -1.3 [-4.3, +1.3] | 45005 | 0.255 | 11.0 |
| B | icsp | k | 96.7 | 15 | - | 42433 | 0.230 | 12.9 |
| B | icsp,k=est,horizon=nominal | est | 97.9 | 15 | -1.2 [-3.1, +0.5] | 42526 | 0.346 | 10.0 |
| B | icsp,k=none,horizon=max | - | 98.1 | 15 | -1.5 [-3.6, +0.5] | 42020 | 0.237 | 10.1 |
| B | leflow | - | 93.5 | 15 | +3.2* [+0.5, +6.9] | 5120 | 0.038 | 10.7 |
| B | leflow_rel | - | 94.4 | 5 | +2.3 [-0.1, +5.5] | 320 | 0.010 | 10.5 |
| B | sage | k | 98.3 | 15 | -1.6 [-3.6, +0.0] | 45000 | 0.282 | 16.9 |
| B | sage,k=est | est | 85.1 | 15 | +11.6* [+5.9, +18.1] | 41866 | 0.223 | 20.0 |
| B | spirl,horizon=max | - | 91.3 | 15 | +5.3* [+1.6, +9.9] | 42020 | 0.240 | 9.5 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 71.3 | 15 | +25.3* [+18.1, +32.9] | 0 | 0.007 | 8.9 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 100.0 | 15 | -3.3* [-6.0, -1.2] | 1 | 0.001 | - |

NN distance of real observed latents (reference): 0.2

## Reproduction of the published held-out table (seeds 47-51)

| method | offset | published | this run (mean over train seeds) | train seeds |
|---|---|---|---|---|
| icsp | 25 | 99.6 | 99.1 | 3 |
| icsp | 50 | 98.4 | 99.1 | 3 |
| icsp | 100 | 98.4 | 98.3 | 3 |
| lewm | 25 | 88.8 | 88.8 | 1 |
| lewm | 50 | 52.8 | 52.8 | 1 |
| lewm | 100 | 10.8 | 10.8 | 1 |
| gcbc_seeded | 25 | 97.2 | 96.7 | 3 |
| gcbc_seeded | 50 | 76.0 | 74.5 | 3 |
| gcbc_seeded | 100 | 37.6 | 26.7 | 3 |
| gcbc_warm | 25 | 98.8 | 98.8 | 3 |
| gcbc_warm | 50 | 97.6 | 98.8 | 3 |
| gcbc_warm | 100 | 83.2 | 82.9 | 3 |
| gcbc | 25 | 100.0 | 100.0 | 3 |
| gcbc | 50 | 100.0 | 100.0 | 3 |
| gcbc | 100 | 100.0 | 99.9 | 3 |

## Tuning on design seeds 42, 43 (offset 50, train seed 0)

| method | config | success |
|---|---|---|
| cem | cost_min_horizon_deadline_var_scale_0.5_topk_15 | 64.0 |
| cem | cost_min_horizon_deadline_var_scale_0.5_topk_30 | 63.0 |
| cem | cost_min_horizon_deadline_var_scale_1.0_topk_15 | 94.0 |
| cem | cost_min_horizon_deadline_var_scale_1.0_topk_30 | 92.0 |
| cem | cost_min_horizon_deadline_var_scale_2.0_topk_15 | 86.0 |
| cem | cost_min_horizon_deadline_var_scale_2.0_topk_30 | 86.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_0.5_topk_15 | 100.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_0.5_topk_30 | 100.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_1.0_topk_15 | 100.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_1.0_topk_30 | 100.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_2.0_topk_15 | 100.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_2.0_topk_30 | 100.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_0.1 | 92.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_0.3 | 94.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_1.0 | 93.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_10.0 | 95.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_3.0 | 95.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_30.0 | 91.0 |
| gcbc | bc_kmax_100 | 100.0 |
| gcbc | bc_kmax_200 | 100.0 |
| gcbc | bc_kmax_50 | 100.0 |
| gcbc | use_k_bc_kmax_100 | 100.0 |
| gcbc | use_k_bc_kmax_200 | 100.0 |
| gcbc | use_k_bc_kmax_50 | 100.0 |
| gcbc_seeded | n_pi_24_pi_noise_0.1 | 68.0 |
| gcbc_seeded | n_pi_24_pi_noise_0.3 | 75.0 |
| gcbc_seeded | n_pi_24_pi_noise_0.6 | 76.0 |
| gcbc_seeded | n_pi_96_pi_noise_0.1 | 75.0 |
| gcbc_seeded | n_pi_96_pi_noise_0.3 | 83.0 |
| gcbc_seeded | n_pi_96_pi_noise_0.6 | 93.0 |
| gcbc_warm | var_scale_0.25_topk_15 | 99.0 |
| gcbc_warm | var_scale_0.25_topk_30 | 98.0 |
| gcbc_warm | var_scale_0.5_topk_15 | 99.0 |
| gcbc_warm | var_scale_0.5_topk_30 | 99.0 |
| gcbc_warm | var_scale_1.0_topk_15 | 96.0 |
| gcbc_warm | var_scale_1.0_topk_30 | 96.0 |
| hiql | alpha_1.0_tau_0.7 | 100.0 |
| hiql | alpha_1.0_tau_0.9 | 100.0 |
| hiql | alpha_10.0_tau_0.7 | 100.0 |
| hiql | alpha_10.0_tau_0.9 | 100.0 |
| hiql | alpha_3.0_tau_0.7 | 100.0 |
| hiql | alpha_3.0_tau_0.9 | 100.0 |
| icem | cost_min_horizon_deadline_icem_beta_1.0_var_scale_0.5 | 90.0 |
| icem | cost_min_horizon_deadline_icem_beta_1.0_var_scale_1.0 | 97.0 |
| icem | cost_min_horizon_deadline_icem_beta_2.0_var_scale_0.5 | 96.0 |
| icem | cost_min_horizon_deadline_icem_beta_2.0_var_scale_1.0 | 96.0 |
| icem | cost_min_horizon_deadline_icem_beta_3.0_var_scale_0.5 | 89.0 |
| icem | cost_min_horizon_deadline_icem_beta_3.0_var_scale_1.0 | 59.0 |
| icsp | var_scale_0.5_topk_15 | 84.0 |
| icsp | var_scale_0.5_topk_30 | 81.0 |
| icsp | var_scale_1.0_topk_15 | 99.0 |
| icsp | var_scale_1.0_topk_30 | 100.0 |
| icsp | var_scale_2.0_topk_15 | 95.0 |
| icsp | var_scale_2.0_topk_30 | 94.0 |
| iql | alpha_1.0_tau_0.7 | 100.0 |
| iql | alpha_1.0_tau_0.9 | 100.0 |
| iql | alpha_10.0_tau_0.7 | 100.0 |
| iql | alpha_10.0_tau_0.9 | 100.0 |
| iql | alpha_3.0_tau_0.7 | 100.0 |
| iql | alpha_3.0_tau_0.9 | 100.0 |
| leflow | n_prop_1024_flow_kmax_150 | 93.0 |
| leflow | n_prop_1024_flow_kmax_25 | 98.0 |
| leflow | n_prop_64_flow_kmax_150 | 94.0 |
| leflow | n_prop_64_flow_kmax_25 | 97.0 |
| leflow | n_prop_9000_flow_kmax_150 | 98.0 |
| leflow | n_prop_9000_flow_kmax_25 | 98.0 |
| lewm | var_scale_0.5_topk_15 | 39.0 |
| lewm | var_scale_0.5_topk_30 | 38.0 |
| lewm | var_scale_1.0_topk_15 | 51.0 |
| lewm | var_scale_1.0_topk_30 | 55.0 |
| lewm | var_scale_2.0_topk_15 | 42.0 |
| lewm | var_scale_2.0_topk_30 | 35.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.03_mppi_sigma_0.5 | 78.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.03_mppi_sigma_1.0 | 87.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.1_mppi_sigma_0.5 | 79.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.1_mppi_sigma_1.0 | 95.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.3_mppi_sigma_0.5 | 66.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.3_mppi_sigma_1.0 | 97.0 |
| prior_bon | bon_n_10 | 55.0 |
| prior_bon | bon_n_100 | 52.0 |
| prior_bon | bon_n_1000 | 51.0 |
| retrieval | ret_m_1024 | 100.0 |
| retrieval | ret_m_16 | 99.0 |
| retrieval | ret_m_256 | 100.0 |
| retrieval | ret_m_4096 | 100.0 |
| retrieval | ret_m_64 | 99.0 |
| sage | topk_15 | 100.0 |
| sage | topk_30 | 100.0 |
| skimo | cost_last_skimo_h_2 | 56.0 |
| skimo | cost_last_skimo_h_4 | 46.0 |
| skimo | cost_min_skimo_h_2 | 76.0 |
| skimo | cost_min_skimo_h_4 | 82.0 |
| spirl | var_scale_0.5_topk_15 | 74.0 |
| spirl | var_scale_0.5_topk_30 | 73.0 |
| spirl | var_scale_1.0_topk_15 | 94.0 |
| spirl | var_scale_1.0_topk_30 | 93.0 |
| spirl | var_scale_2.0_topk_15 | 87.0 |
| spirl | var_scale_2.0_topk_30 | 91.0 |
| vq | vq_smooth_0.3_select_best | 95.0 |
| vq | vq_smooth_0.3_select_mean | 90.0 |
| vq | vq_smooth_0.5_select_best | 92.0 |
| vq | vq_smooth_0.5_select_mean | 88.0 |
| vq | vq_smooth_0.8_select_best | 92.0 |
| vq | vq_smooth_0.8_select_mean | 91.0 |
