# reacher

Success in %, mean over train seeds x eval seeds x episodes. `icsp − method` is the difference in success points with a hierarchical paired bootstrap 95% CI (positive: the reference is ahead; * = CI excludes 0). Blocks and wall-clock are per env replan. k info: what the method knows about the time to goal (k = oracle steps-to-go; budget = a horizon derived from the episode budget, which is 2k in the standard protocol; est = regressed from the two latents; - = nothing). NN dist = mean squared distance from planned latents to the nearest bank latent.

## Headline: ICSP variants vs the best baseline in each setting

Best baselines are picked on these same eval seeds (an optimistic choice for the baselines).

| setting | ICSP variant | k info | success | best planner baseline (A+B) | Δ [95% CI] | best k-free planner baseline | Δ [95% CI] | best model-free (C) | Δ [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| cross_off100_b200 | ICSP (oracle k) | k | 72.1 | leflow_rel (79.6) | -7.5 [-15.7, +1.2] | leflow_rel (79.6) | -7.5 [-15.7, +1.2] | iql (10.8) | +61.3* [+54.3, +68.3] |
| cross_off100_b200 | ICSP, no k, fixed horizon | - | 54.1 | leflow_rel (79.6) | -25.5* [-34.0, -17.2] | leflow_rel (79.6) | -25.5* [-34.0, -17.2] | iql (10.8) | +43.3* [+35.3, +51.6] |
| cross_off100_b200 | ICSP, estimated k | est | 63.3 | leflow_rel (79.6) | -16.3* [-25.5, -6.5] | leflow_rel (79.6) | -16.3* [-25.5, -6.5] | iql (10.8) | +52.5* [+44.5, +60.4] |
| cross_off50_b100 | ICSP (oracle k) | k | 72.3 | leflow (71.6) | +0.7 [-6.1, +7.7] | leflow (71.6) | +0.7 [-6.1, +7.7] | iql (17.3) | +54.9* [+47.2, +62.5] |
| cross_off50_b100 | ICSP, no k, fixed horizon | - | 47.1 | leflow (71.6) | -24.5* [-34.3, -14.1] | leflow (71.6) | -24.5* [-34.3, -14.1] | iql (17.3) | +29.7* [+20.7, +38.5] |
| cross_off50_b100 | ICSP, estimated k | est | 56.3 | leflow (71.6) | -15.3* [-24.4, -5.5] | leflow (71.6) | -15.3* [-24.4, -5.5] | iql (17.3) | +38.9* [+30.0, +49.3] |
| standard_off100_b200 | ICSP (oracle k) | k | 73.6 | icem,cost=last,horizon=short (78.8) | -5.2 [-13.5, +2.5] | icem,cost=last,horizon=short (78.8) | -5.2 [-13.5, +2.5] | iql (19.3) | +54.3* [+45.7, +62.1] |
| standard_off100_b200 | ICSP, no k, fixed horizon | - | 59.5 | icem,cost=last,horizon=short (78.8) | -19.3* [-26.8, -12.3] | icem,cost=last,horizon=short (78.8) | -19.3* [-26.8, -12.3] | iql (19.3) | +40.1* [+31.5, +48.7] |
| standard_off100_b200 | ICSP, estimated k | est | 68.3 | icem,cost=last,horizon=short (78.8) | -10.5* [-18.8, -2.5] | icem,cost=last,horizon=short (78.8) | -10.5* [-18.8, -2.5] | iql (19.3) | +48.9* [+40.4, +57.5] |
| standard_off100_b200 | ICSP, no k (deadline horizon) | - | 68.9 | icem,cost=last,horizon=short (78.8) | -9.9* [-16.9, -3.1] | icem,cost=last,horizon=short (78.8) | -9.9* [-16.9, -3.1] | iql (19.3) | +49.6* [+40.8, +57.7] |
| standard_off150_b300 | ICSP (oracle k) | k | 76.0 | leflow_rel (72.0) | +4.0 [-3.6, +11.9] | leflow_rel (72.0) | +4.0 [-3.6, +11.9] | iql (15.3) | +60.7* [+52.0, +68.1] |
| standard_off150_b300 | ICSP, no k, fixed horizon | - | 62.0 | leflow_rel (72.0) | -10.0* [-20.0, -0.1] | leflow_rel (72.0) | -10.0* [-20.0, -0.1] | iql (15.3) | +46.7* [+39.2, +53.7] |
| standard_off150_b300 | ICSP, estimated k | est | 66.8 | leflow_rel (72.0) | -5.2 [-13.7, +4.0] | leflow_rel (72.0) | -5.2 [-13.7, +4.0] | iql (15.3) | +51.5* [+44.0, +58.7] |
| standard_off200_b400 | ICSP (oracle k) | k | 80.1 | leflow_rel (76.4) | +3.7 [-2.4, +10.1] | leflow_rel (76.4) | +3.7 [-2.4, +10.1] | iql (16.5) | +63.6* [+56.8, +70.1] |
| standard_off200_b400 | ICSP, no k, fixed horizon | - | 64.4 | leflow_rel (76.4) | -12.0* [-20.5, -4.0] | leflow_rel (76.4) | -12.0* [-20.5, -4.0] | iql (16.5) | +47.9* [+40.8, +54.1] |
| standard_off200_b400 | ICSP, estimated k | est | 72.4 | leflow_rel (76.4) | -4.0 [-12.8, +4.0] | leflow_rel (76.4) | -4.0 [-12.8, +4.0] | iql (16.5) | +55.9* [+48.0, +62.8] |
| standard_off25_b200 | ICSP, estimated k | est | 83.1 | spirl (87.6) | -4.5 [-10.5, +0.8] | cem_manifold,cost=min,horizon=deadline (82.8) | +0.3 [-6.9, +6.8] | iql (37.1) | +46.0* [+37.2, +54.5] |
| standard_off25_b200 | ICSP, no k (deadline horizon) | - | 77.6 | spirl (87.6) | -10.0* [-16.3, -3.9] | cem_manifold,cost=min,horizon=deadline (82.8) | -5.2 [-12.0, +1.6] | iql (37.1) | +40.5* [+30.7, +51.6] |
| standard_off25_b50 | ICSP (oracle k) | k | 74.1 | cem_manifold,cost=min,horizon=deadline (75.2) | -1.1 [-9.2, +7.1] | icem,cost=min,horizon=short (74.0) | +0.1 [-6.5, +6.4] | iql (36.9) | +37.2* [+28.4, +47.3] |
| standard_off25_b50 | ICSP, no k, fixed horizon | - | 56.9 | cem_manifold,cost=min,horizon=deadline (75.2) | -18.3* [-27.3, -8.5] | icem,cost=min,horizon=short (74.0) | -17.1* [-25.5, -8.0] | iql (36.9) | +20.0* [+10.5, +30.7] |
| standard_off25_b50 | ICSP, estimated k | est | 66.5 | cem_manifold,cost=min,horizon=deadline (75.2) | -8.7* [-16.8, -0.8] | icem,cost=min,horizon=short (74.0) | -7.5* [-14.4, -0.4] | iql (36.9) | +29.6* [+20.5, +39.2] |
| standard_off50_b100 | ICSP (oracle k) | k | 79.3 | icem,cost=min,horizon=short (80.0) | -0.7 [-9.6, +8.0] | icem,cost=min,horizon=short (80.0) | -0.7 [-9.6, +8.0] | iql (23.5) | +55.9* [+47.3, +64.5] |
| standard_off50_b100 | ICSP, no k, fixed horizon | - | 58.3 | icem,cost=min,horizon=short (80.0) | -21.7* [-31.2, -12.3] | icem,cost=min,horizon=short (80.0) | -21.7* [-31.2, -12.3] | iql (23.5) | +34.8* [+26.8, +43.1] |
| standard_off50_b100 | ICSP, estimated k | est | 62.7 | icem,cost=min,horizon=short (80.0) | -17.3* [-24.8, -9.2] | icem,cost=min,horizon=short (80.0) | -17.3* [-24.8, -9.2] | iql (23.5) | +39.2* [+31.5, +46.5] |
| standard_off50_b100 | ICSP, no k (deadline horizon) | budget | 64.3 | icem,cost=min,horizon=short (80.0) | -15.7* [-24.8, -6.9] | icem,cost=min,horizon=short (80.0) | -15.7* [-24.8, -6.9] | iql (23.5) | +40.8* [+33.2, +48.7] |
| standard_off50_b200 | ICSP, estimated k | est | 71.6 | spirl (86.4) | -14.8* [-21.6, -7.5] | leflow (81.7) | -10.1* [-17.5, -3.2] | iql (23.5) | +48.1* [+40.9, +55.2] |
| standard_off50_b200 | ICSP, no k (deadline horizon) | - | 75.2 | spirl (86.4) | -11.2* [-17.6, -4.7] | leflow (81.7) | -6.5 [-14.1, +0.5] | iql (23.5) | +51.7* [+44.3, +58.7] |
| stitch_off100_b200 | ICSP (oracle k) | k | 65.5 | leflow_rel (70.8) | -5.3 [-16.4, +6.5] | leflow_rel (70.8) | -5.3 [-16.4, +6.5] | iql (15.3) | +50.1* [+42.1, +58.7] |
| stitch_off100_b200 | ICSP, no k, fixed horizon | - | 53.6 | leflow_rel (70.8) | -17.2* [-27.9, -5.6] | leflow_rel (70.8) | -17.2* [-27.9, -5.6] | iql (15.3) | +38.3* [+29.2, +48.1] |
| stitch_off100_b200 | ICSP, estimated k | est | 59.1 | leflow_rel (70.8) | -11.7 [-22.9, +1.1] | leflow_rel (70.8) | -11.7 [-22.9, +1.1] | iql (15.3) | +43.7* [+36.0, +51.3] |
| stitch_off50_b100 | ICSP (oracle k) | k | 70.5 | leflow_rel (70.0) | +0.5 [-9.7, +10.8] | leflow_rel (70.0) | +0.5 [-9.7, +10.8] | iql (16.9) | +53.6* [+44.7, +62.4] |
| stitch_off50_b100 | ICSP, no k, fixed horizon | - | 44.5 | leflow_rel (70.0) | -25.5* [-34.0, -16.0] | leflow_rel (70.0) | -25.5* [-34.0, -16.0] | iql (16.9) | +27.6* [+20.0, +34.9] |
| stitch_off50_b100 | ICSP, estimated k | est | 52.3 | leflow_rel (70.0) | -17.7* [-25.6, -9.2] | leflow_rel (70.0) | -17.7* [-25.6, -9.2] | iql (16.9) | +35.3* [+26.1, +45.6] |

## ICSP vs SAGE, LeFlow and SkiMo

Cells: neighbour success, then ICSP variant − neighbour [95% CI]. SAGE uses the oracle remaining offset unless marked k=est; LeFlow and SkiMo use no k; leflow_rel is the authors' checkpoint; SkiMo plans with its own learned skill dynamics.

**cross_off100_b200**

| ICSP variant | success | sage (50.3) | sage,k=est (30.3) | leflow (76.3) | leflow_rel (79.6) | skimo,cost=min (46.5) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 72.1 | +21.9* [+14.8, +29.2] | +41.9* [+33.6, +50.4] | -4.1 [-12.5, +4.0] | -7.5 [-15.7, +1.2] | +25.6* [+17.1, +34.1] |
| ICSP, no k, fixed horizon | 54.1 | +3.9 [-3.6, +11.7] | +23.9* [+14.8, +33.5] | -22.1* [-29.6, -14.4] | -25.5* [-34.0, -17.2] | +7.6 [-1.5, +16.8] |
| ICSP, estimated k | 63.3 | +13.1* [+4.7, +21.2] | +33.1* [+23.5, +43.2] | -12.9* [-20.8, -5.3] | -16.3* [-25.5, -6.5] | +16.8* [+8.0, +25.5] |

**cross_off50_b100**

| ICSP variant | success | sage (42.5) | sage,k=est (27.3) | leflow (71.6) | leflow_rel (70.8) | skimo,cost=min (53.7) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 72.3 | +29.7* [+22.1, +37.3] | +44.9* [+37.1, +52.3] | +0.7 [-6.1, +7.7] | +1.5 [-6.4, +10.0] | +18.5* [+10.4, +26.8] |
| ICSP, no k, fixed horizon | 47.1 | +4.5 [-4.9, +14.7] | +19.7* [+10.1, +29.6] | -24.5* [-34.3, -14.1] | -23.7* [-35.1, -12.4] | -6.7 [-16.8, +2.8] |
| ICSP, estimated k | 56.3 | +13.7* [+3.9, +23.7] | +28.9* [+20.0, +38.0] | -15.3* [-24.4, -5.5] | -14.5* [-24.3, -4.1] | +2.5 [-6.8, +11.9] |

**standard_off100_b200**

| ICSP variant | success | sage (52.3) | sage,k=est (40.1) | leflow (70.4) | leflow_rel (74.4) | skimo,cost=min (52.9) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 73.6 | +21.3* [+11.5, +31.1] | +33.5* [+23.2, +42.7] | +3.2 [-6.5, +11.9] | -0.8 [-9.5, +6.8] | +20.7* [+9.7, +29.5] |
| ICSP, no k, fixed horizon | 59.5 | +7.2 [-0.7, +15.3] | +19.3* [+11.1, +27.2] | -10.9* [-19.2, -2.0] | -14.9* [-22.1, -7.5] | +6.5 [-2.4, +14.3] |
| ICSP, estimated k | 68.3 | +16.0* [+6.5, +24.9] | +28.1* [+20.1, +36.1] | -2.1 [-11.6, +6.8] | -6.1 [-14.0, +1.6] | +15.3* [+7.1, +24.7] |
| ICSP, no k (deadline horizon) | 68.9 | +16.7* [+9.6, +23.5] | +28.8* [+21.7, +35.9] | -1.5 [-9.5, +7.2] | -5.5 [-12.0, +1.5] | +16.0* [+7.3, +23.9] |

**standard_off150_b300**

| ICSP variant | success | sage (58.8) | sage,k=est (35.2) | leflow (64.8) | leflow_rel (72.0) | skimo,cost=min (50.7) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 76.0 | +17.2* [+9.6, +24.4] | +40.8* [+32.9, +48.4] | +11.2* [+3.9, +19.5] | +4.0 [-3.6, +11.9] | +25.3* [+16.1, +34.1] |
| ICSP, no k, fixed horizon | 62.0 | +3.2 [-5.5, +11.6] | +26.8* [+17.5, +35.5] | -2.8 [-12.9, +7.5] | -10.0* [-20.0, -0.1] | +11.3* [+0.3, +21.9] |
| ICSP, estimated k | 66.8 | +8.0 [-0.0, +16.8] | +31.6* [+23.5, +40.7] | +2.0 [-7.3, +12.4] | -5.2 [-13.7, +4.0] | +16.1* [+5.2, +26.5] |

**standard_off200_b400**

| ICSP variant | success | sage (57.5) | sage,k=est (40.9) | leflow (69.3) | leflow_rel (76.4) | skimo,cost=min (56.8) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 80.1 | +22.7* [+15.1, +30.9] | +39.2* [+32.0, +47.2] | +10.8* [+5.1, +16.7] | +3.7 [-2.4, +10.1] | +23.3* [+16.8, +29.9] |
| ICSP, no k, fixed horizon | 64.4 | +6.9 [-0.4, +14.0] | +23.5* [+15.6, +30.7] | -4.9 [-12.8, +2.7] | -12.0* [-20.5, -4.0] | +7.6 [-0.3, +15.6] |
| ICSP, estimated k | 72.4 | +14.9* [+7.5, +21.9] | +31.5* [+23.1, +39.3] | +3.1 [-4.4, +10.1] | -4.0 [-12.8, +4.0] | +15.6* [+6.8, +23.5] |

**standard_off25_b200**

| ICSP variant | success | sage,k=est (61.5) | leflow (81.1) | leflow_rel (82.4) | skimo,cost=min (67.9) |
|---|---|---|---|---|---|
| ICSP, estimated k | 83.1 | +21.6* [+13.5, +29.1] | +2.0 [-4.7, +8.4] | +0.7 [-7.1, +8.0] | +15.2* [+7.2, +23.5] |
| ICSP, no k (deadline horizon) | 77.6 | +16.1* [+8.0, +24.0] | -3.5 [-10.3, +3.2] | -4.8 [-13.2, +4.0] | +9.7* [+1.2, +17.7] |

**standard_off25_b50**

| ICSP variant | success | sage (64.1) | sage,k=est (39.9) | leflow (62.0) | leflow_rel (56.0) | skimo,cost=min (55.9) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 74.1 | +10.0* [+2.8, +17.5] | +34.3* [+26.3, +42.4] | +12.1* [+5.5, +19.2] | +18.1* [+7.3, +28.4] | +18.3* [+10.5, +26.3] |
| ICSP, no k, fixed horizon | 56.9 | -7.2 [-15.2, +0.8] | +17.1* [+8.3, +25.7] | -5.1 [-13.3, +3.5] | +0.9 [-10.8, +13.1] | +1.1 [-6.8, +10.0] |
| ICSP, estimated k | 66.5 | +2.4 [-4.5, +8.8] | +26.7* [+18.3, +35.2] | +4.5 [-2.3, +12.1] | +10.5 [-0.4, +21.3] | +10.7* [+3.2, +19.1] |

**standard_off50_b100**

| ICSP variant | success | sage (46.7) | sage,k=est (39.5) | leflow (74.0) | leflow_rel (70.0) | skimo,cost=min (53.9) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 79.3 | +32.7* [+23.7, +41.5] | +39.9* [+29.2, +50.0] | +5.3 [-2.0, +12.5] | +9.3* [+1.7, +16.8] | +25.5* [+15.3, +35.2] |
| ICSP, no k, fixed horizon | 58.3 | +11.6* [+0.4, +22.8] | +18.8* [+7.9, +29.3] | -15.7* [-24.1, -7.6] | -11.7* [-21.5, -2.0] | +4.4 [-5.6, +14.4] |
| ICSP, estimated k | 62.7 | +16.0* [+7.9, +24.8] | +23.2* [+14.1, +32.3] | -11.3* [-19.1, -4.1] | -7.3 [-15.3, +0.8] | +8.8* [+0.0, +16.9] |
| ICSP, no k (deadline horizon) | 64.3 | +17.6* [+8.5, +26.4] | +24.8* [+15.5, +34.1] | -9.7* [-17.2, -3.1] | -5.7 [-14.5, +2.3] | +10.4* [+0.4, +19.9] |

**standard_off50_b200**

| ICSP variant | success | sage,k=est (48.8) | leflow (81.7) | leflow_rel (81.2) | skimo,cost=min (61.1) |
|---|---|---|---|---|---|
| ICSP, estimated k | 71.6 | +22.8* [+13.1, +32.4] | -10.1* [-17.5, -3.2] | -9.6* [-17.2, -1.9] | +10.5* [+2.7, +17.9] |
| ICSP, no k (deadline horizon) | 75.2 | +26.4* [+17.5, +34.9] | -6.5 [-14.1, +0.5] | -6.0 [-14.0, +2.4] | +14.1* [+4.5, +23.5] |

**stitch_off100_b200**

| ICSP variant | success | sage (50.5) | sage,k=est (30.4) | leflow (66.3) | leflow_rel (70.8) | skimo,cost=min (42.4) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 65.5 | +14.9* [+6.4, +22.8] | +35.1* [+27.7, +43.2] | -0.8 [-9.5, +7.9] | -5.3 [-16.4, +6.5] | +23.1* [+16.0, +30.8] |
| ICSP, no k, fixed horizon | 53.6 | +3.1 [-5.7, +11.6] | +23.2* [+14.5, +32.5] | -12.7* [-21.3, -3.9] | -17.2* [-27.9, -5.6] | +11.2* [+3.2, +20.1] |
| ICSP, estimated k | 59.1 | +8.5 [-1.5, +18.5] | +28.7* [+20.1, +37.9] | -7.2 [-18.1, +2.5] | -11.7 [-22.9, +1.1] | +16.7* [+7.9, +25.1] |

**stitch_off50_b100**

| ICSP variant | success | sage (39.6) | sage,k=est (25.2) | leflow (66.9) | leflow_rel (70.0) | skimo,cost=min (48.4) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 70.5 | +30.9* [+22.0, +39.5] | +45.3* [+34.5, +55.7] | +3.6 [-5.3, +12.5] | +0.5 [-9.7, +10.8] | +22.1* [+13.5, +31.2] |
| ICSP, no k, fixed horizon | 44.5 | +4.9 [-4.9, +14.1] | +19.3* [+10.3, +29.2] | -22.4* [-31.9, -11.9] | -25.5* [-34.0, -16.0] | -3.9 [-12.7, +5.9] |
| ICSP, estimated k | 52.3 | +12.7* [+3.3, +22.1] | +27.1* [+18.0, +35.9] | -14.7* [-22.7, -6.5] | -17.7* [-25.6, -9.2] | +3.9 [-4.5, +12.9] |

## cross_off100_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_manifold,cost=min,horizon=deadline | budget | 66.0 | 5 | +6.1 [-2.4, +14.8] | 42770 | 0.304 | 10.7 |
| A | lewm | - | 62.4 | 5 | +9.7* [+0.1, +19.5] | 45000 | 0.251 | 41.5 |
| B | icsp | k | 72.1 | 15 | - | 42407 | 0.227 | 19.6 |
| B | icsp,k=est,horizon=nominal | est | 63.3 | 15 | +8.8* [+2.0, +15.9] | 41934 | 0.233 | 8.4 |
| B | icsp,k=none,horizon=max | - | 54.1 | 15 | +18.0* [+10.5, +25.5] | 42020 | 0.234 | 8.7 |
| B | leflow | - | 76.3 | 15 | -4.1 [-12.5, +4.0] | 45000 | 0.283 | 35.3 |
| B | leflow_rel | - | 79.6 | 5 | -7.5 [-15.7, +1.2] | 320 | 0.009 | 30.6 |
| B | sage | k | 50.3 | 15 | +21.9* [+14.8, +29.2] | 34600 | 0.169 | 55.3 |
| B | sage,k=est | est | 30.3 | 15 | +41.9* [+33.6, +50.4] | 29709 | 0.150 | 75.9 |
| B | spirl,horizon=max | - | 60.3 | 15 | +11.9* [+4.8, +19.2] | 42020 | 0.235 | 9.8 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 46.5 | 15 | +25.6* [+17.1, +34.1] | 0 | 0.003 | 30.9 |
| | *model-free references (no planning)* | | | | | | | |
| C | iql | - | 10.8 | 15 | +61.3* [+54.3, +68.3] | 0 | 0.000 | - |

NN distance of real observed latents (reference): 131.7

## cross_off50_b100

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_manifold,cost=min,horizon=deadline | budget | 60.0 | 5 | +12.3* [+1.6, +22.5] | 43990 | 0.309 | 11.8 |
| A | lewm | - | 65.6 | 5 | +6.7 [-0.4, +14.1] | 45000 | 0.250 | 21.6 |
| B | icsp | k | 72.3 | 15 | - | 42844 | 0.222 | 17.0 |
| B | icsp,k=est,horizon=nominal | est | 56.3 | 15 | +16.0* [+7.2, +23.7] | 41952 | 0.235 | 7.2 |
| B | icsp,k=none,horizon=max | - | 47.1 | 15 | +25.2* [+15.7, +34.1] | 42020 | 0.234 | 7.3 |
| B | leflow | - | 71.6 | 15 | +0.7 [-6.1, +7.7] | 45000 | 0.284 | 26.7 |
| B | leflow_rel | - | 70.8 | 5 | +1.5 [-6.4, +10.0] | 320 | 0.008 | 23.5 |
| B | sage | k | 42.5 | 15 | +29.7* [+22.1, +37.3] | 45000 | 0.226 | 25.3 |
| B | sage,k=est | est | 27.3 | 15 | +44.9* [+37.1, +52.3] | 31503 | 0.159 | 65.9 |
| B | spirl,horizon=max | - | 49.9 | 15 | +22.4* [+13.6, +31.1] | 42020 | 0.233 | 8.1 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 53.7 | 15 | +18.5* [+10.4, +26.8] | 0 | 0.004 | 25.5 |
| | *model-free references (no planning)* | | | | | | | |
| C | iql | - | 17.3 | 15 | +54.9* [+47.2, +62.5] | 0 | 0.000 | - |

NN distance of real observed latents (reference): 107.4

## standard_off100_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem,cost=last,horizon=deadline | budget | 36.8 | 5 | +36.8* [+24.7, +46.7] | 43019 | 0.228 | 13.1 |
| A | cem,cost=last,horizon=short | - | 66.4 | 5 | +7.2 [-2.5, +16.9] | 45000 | 0.225 | 35.2 |
| A | cem,cost=min,horizon=deadline | budget | 70.8 | 5 | +2.8 [-7.2, +11.2] | 42764 | 0.233 | 11.0 |
| A | cem,cost=min,horizon=max | - | 66.4 | 5 | +7.2 [-0.9, +14.9] | 42000 | 0.226 | 8.7 |
| A | cem,cost=min,horizon=short | - | 71.2 | 5 | +2.4 [-6.3, +10.5] | 45000 | 0.226 | 26.5 |
| A | cem_bank,cost=last,horizon=deadline | budget | 39.2 | 5 | +34.4* [+24.3, +44.1] | 43016 | 0.228 | 14.2 |
| A | cem_bank,cost=last,horizon=short | - | 70.4 | 5 | +3.2 [-7.3, +13.7] | 45000 | 0.226 | 38.3 |
| A | cem_bank,cost=min,horizon=deadline | budget | 70.8 | 5 | +2.8 [-8.0, +12.4] | 42777 | 0.229 | 11.9 |
| A | cem_bank,cost=min,horizon=short | - | 75.2 | 5 | -1.6 [-11.5, +7.2] | 45000 | 0.225 | 30.6 |
| A | cem_manifold,cost=last,horizon=deadline | budget | 34.4 | 5 | +39.2* [+29.6, +48.4] | 43061 | 0.295 | 13.4 |
| A | cem_manifold,cost=last,horizon=short | - | 67.2 | 5 | +6.4 [-1.9, +14.5] | 45000 | 0.297 | 35.8 |
| A | cem_manifold,cost=min,horizon=deadline | budget | 72.0 | 5 | +1.6 [-8.4, +10.0] | 42728 | 0.295 | 10.5 |
| A | cem_manifold,cost=min,horizon=short | - | 74.0 | 5 | -0.4 [-9.2, +8.0] | 45000 | 0.295 | 20.8 |
| A | icem,cost=last,horizon=deadline | budget | 27.2 | 5 | +46.4* [+37.1, +55.5] | 44353 | 0.281 | 12.0 |
| A | icem,cost=last,horizon=short | - | 78.8 | 5 | -5.2 [-13.5, +2.5] | 44925 | 0.311 | 28.1 |
| A | icem,cost=min,horizon=deadline | budget | 74.0 | 5 | -0.4 [-9.7, +8.5] | 44285 | 0.281 | 9.5 |
| A | icem,cost=min,horizon=short | - | 75.6 | 5 | -2.0 [-10.9, +6.4] | 44925 | 0.314 | 21.8 |
| A | lewm | - | 66.8 | 5 | +6.8 [-4.0, +17.5] | 45000 | 0.413 | 38.3 |
| A | mppi,cost=last,horizon=deadline | budget | 27.2 | 5 | +46.4* [+36.7, +55.2] | 43027 | 0.228 | 11.5 |
| A | mppi,cost=last,horizon=short | - | 62.0 | 5 | +11.6* [+2.3, +20.8] | 45000 | 0.225 | 24.9 |
| A | mppi,cost=min,horizon=deadline | budget | 70.8 | 5 | +2.8 [-8.7, +14.1] | 42768 | 0.229 | 9.7 |
| A | mppi,cost=min,horizon=short | - | 72.0 | 5 | +1.6 [-11.5, +13.6] | 45000 | 0.226 | 18.8 |
| A | retrieval | - | 28.4 | 5 | +45.2* [+35.9, +53.9] | 0 | 0.002 | - |
| B | gcbc_seeded | - | 66.4 | 15 | +7.2 [-2.1, +15.3] | 45120 | 0.379 | 38.7 |
| B | gcbc_seeded,k | k | 70.4 | 15 | +3.2 [-6.0, +11.2] | 45120 | 0.242 | 31.4 |
| B | gcbc_warm | - | 70.4 | 15 | +3.2 [-6.0, +11.7] | 45005 | 0.248 | 34.2 |
| B | gcbc_warm,k | k | 69.3 | 15 | +4.3 [-5.1, +12.1] | 45005 | 0.252 | 29.6 |
| B | icsp | k | 73.6 | 15 | - | 42404 | 0.228 | 19.5 |
| B | icsp,k=est,horizon=nominal | est | 68.3 | 15 | +5.3 [-4.5, +13.9] | 41949 | 0.238 | 8.3 |
| B | icsp,k=none | - | 68.9 | 15 | +4.7 [-4.7, +12.7] | 41983 | 0.240 | 11.1 |
| B | icsp,k=none,horizon=max | - | 59.5 | 15 | +14.1* [+5.5, +22.4] | 42020 | 0.236 | 8.6 |
| B | leflow | - | 70.4 | 15 | +3.2 [-6.5, +11.9] | 45000 | 0.282 | 37.0 |
| B | leflow_rel | - | 74.4 | 5 | -0.8 [-9.5, +6.8] | 320 | 0.009 | 32.4 |
| B | prior_bon | k | 11.9 | 15 | +61.7* [+52.7, +69.6] | 0 | 0.001 | - |
| B | prior_bon,k=none | - | 12.4 | 15 | +61.2* [+51.1, +69.9] | 0 | 0.001 | - |
| B | prior_mean | k | 4.3 | 15 | +69.3* [+60.9, +76.8] | 0 | 0.001 | - |
| B | prior_mean,k=none | - | 4.0 | 15 | +69.6* [+60.9, +77.1] | 0 | 0.001 | - |
| B | sage | k | 52.3 | 15 | +21.3* [+11.5, +31.1] | 34389 | 0.219 | 55.5 |
| B | sage,k=est | est | 40.1 | 15 | +33.5* [+23.2, +42.7] | 30607 | 0.156 | 74.0 |
| B | spirl | k | 74.5 | 15 | -0.9 [-9.2, +6.9] | 42393 | 0.225 | 20.2 |
| B | spirl,horizon=max | - | 64.1 | 15 | +9.5 [-0.0, +18.0] | 42020 | 0.237 | 9.3 |
| B | vq,horizon=max,select=mean | - | 32.3 | 15 | +41.3* [+32.0, +50.8] | 42020 | 0.236 | 13.1 |
| B | vq,select=mean | k | 35.3 | 15 | +38.3* [+28.4, +47.7] | 42640 | 0.226 | 33.4 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 52.9 | 15 | +20.7* [+9.7, +29.5] | 0 | 0.003 | 30.6 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 6.8 | 15 | +66.8* [+57.6, +74.9] | 1 | 0.000 | - |
| C | gcbc,k | k | 10.8 | 15 | +62.8* [+53.7, +70.7] | 1 | 0.001 | - |
| C | hiql | - | 15.3 | 15 | +58.3* [+48.5, +66.8] | 0 | 0.000 | - |
| C | iql | - | 19.3 | 15 | +54.3* [+45.7, +62.1] | 0 | 0.000 | - |

NN distance of real observed latents (reference): 130.5

## standard_off150_b300

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_manifold,cost=min,horizon=deadline | budget | 68.4 | 5 | +7.6 [-1.5, +15.6] | 42506 | 0.294 | 10.9 |
| A | cem_manifold,cost=min,horizon=max | - | 64.4 | 5 | +11.6* [+1.7, +21.7] | 42000 | 0.302 | 9.4 |
| A | lewm | - | 64.0 | 5 | +12.0* [+3.2, +19.7] | 45000 | 0.253 | 48.3 |
| B | gcbc_seeded | - | 60.9 | 15 | +15.1* [+6.9, +23.2] | 45120 | 0.241 | 47.0 |
| B | gcbc_warm | - | 60.3 | 15 | +15.7* [+7.1, +24.7] | 45005 | 0.310 | 43.5 |
| B | gcbc_warm,k | k | 62.4 | 15 | +13.6* [+3.5, +22.3] | 45005 | 0.274 | 36.8 |
| B | icsp | k | 76.0 | 15 | - | 42447 | 0.226 | 18.9 |
| B | icsp,k=est,horizon=nominal | est | 66.8 | 15 | +9.2* [+0.3, +17.2] | 41927 | 0.235 | 9.0 |
| B | icsp,k=none,horizon=max | - | 62.0 | 15 | +14.0* [+4.7, +22.5] | 42020 | 0.235 | 9.3 |
| B | leflow | - | 64.8 | 15 | +11.2* [+3.9, +19.5] | 45000 | 0.282 | 42.5 |
| B | leflow_rel | - | 72.0 | 5 | +4.0 [-3.6, +11.9] | 320 | 0.009 | 37.5 |
| B | sage | k | 58.8 | 15 | +17.2* [+9.6, +24.4] | 27000 | 0.164 | 63.6 |
| B | sage,k=est | est | 35.2 | 15 | +40.8* [+32.9, +48.4] | 29638 | 0.150 | 73.9 |
| B | spirl,horizon=max | - | 64.1 | 15 | +11.9* [+3.2, +21.2] | 42020 | 0.240 | 10.0 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 50.7 | 15 | +25.3* [+16.1, +34.1] | 0 | 0.003 | 32.9 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 9.9 | 15 | +66.1* [+59.2, +72.7] | 1 | 0.000 | - |
| C | gcbc,k | k | 8.8 | 15 | +67.2* [+59.9, +74.0] | 1 | 0.001 | - |
| C | iql | - | 15.3 | 15 | +60.7* [+52.0, +68.1] | 0 | 0.000 | - |

NN distance of real observed latents (reference): 142.9

## standard_off200_b400

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_manifold,cost=min,horizon=deadline | budget | 74.0 | 5 | +6.1 [-1.2, +12.9] | 42343 | 0.295 | 10.6 |
| A | cem_manifold,cost=min,horizon=max | - | 70.0 | 5 | +10.1* [+2.3, +17.9] | 42000 | 0.302 | 9.7 |
| A | lewm | - | 62.0 | 5 | +18.1* [+10.0, +25.7] | 45000 | 0.247 | 49.3 |
| B | gcbc_seeded | - | 62.8 | 15 | +17.3* [+10.5, +24.1] | 45120 | 0.244 | 51.4 |
| B | gcbc_warm | - | 63.7 | 15 | +16.4* [+10.1, +22.8] | 45005 | 0.253 | 46.8 |
| B | gcbc_warm,k | k | 68.9 | 15 | +11.2* [+4.3, +17.6] | 45005 | 0.253 | 41.4 |
| B | icsp | k | 80.1 | 15 | - | 42425 | 0.233 | 17.2 |
| B | icsp,k=est,horizon=nominal | est | 72.4 | 15 | +7.7* [+0.7, +16.3] | 41942 | 0.235 | 8.8 |
| B | icsp,k=none,horizon=max | - | 64.4 | 15 | +15.7* [+8.5, +23.3] | 42020 | 0.236 | 9.1 |
| B | leflow | - | 69.3 | 15 | +10.8* [+5.1, +16.7] | 45000 | 0.283 | 44.5 |
| B | leflow_rel | - | 76.4 | 5 | +3.7 [-2.4, +10.1] | 320 | 0.009 | 39.2 |
| B | sage | k | 57.5 | 15 | +22.7* [+15.1, +30.9] | 30241 | 0.145 | 65.9 |
| B | sage,k=est | est | 40.9 | 15 | +39.2* [+32.0, +47.2] | 29610 | 0.188 | 76.2 |
| B | spirl,horizon=max | - | 66.7 | 15 | +13.5* [+6.9, +20.0] | 42020 | 0.375 | 10.4 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 56.8 | 15 | +23.3* [+16.8, +29.9] | 0 | 0.003 | 33.1 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 8.0 | 15 | +72.1* [+64.8, +79.2] | 1 | 0.000 | - |
| C | gcbc,k | k | 8.5 | 15 | +71.6* [+64.3, +79.1] | 1 | 0.000 | - |
| C | iql | - | 16.5 | 15 | +63.6* [+56.8, +70.1] | 0 | 0.000 | - |

NN distance of real observed latents (reference): 144.9

## standard_off25_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_manifold,cost=min,horizon=deadline | - | 82.8 | 5 | - | 42653 | 0.305 | 9.6 |
| A | lewm | - | 82.4 | 5 | - | 45000 | 0.253 | 26.2 |
| B | icsp,k=est,horizon=nominal | est | 83.1 | 15 | - | 42018 | 0.237 | 7.4 |
| B | icsp,k=none | - | 77.6 | 15 | - | 41989 | 0.232 | 10.1 |
| B | leflow | - | 81.1 | 15 | - | 45000 | 0.285 | 30.7 |
| B | leflow_rel | - | 82.4 | 5 | - | 320 | 0.009 | 31.1 |
| B | sage,k=est | est | 61.5 | 15 | - | 34072 | 0.182 | 66.0 |
| B | spirl | k | 87.6 | 15 | - | 43505 | 0.223 | 19.3 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 67.9 | 15 | - | 0 | 0.004 | 28.3 |
| | *model-free references (no planning)* | | | | | | | |
| C | iql | - | 37.1 | 15 | - | 0 | 0.000 | - |

NN distance of real observed latents (reference): 117.6

## standard_off25_b50

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem,cost=last,horizon=deadline | budget | 29.2 | 5 | +44.9* [+35.2, +54.7] | 45000 | 0.229 | 15.0 |
| A | cem,cost=last,horizon=short | - | 65.6 | 5 | +8.5 [-0.4, +17.6] | 45000 | 0.228 | 11.5 |
| A | cem,cost=min,horizon=deadline | budget | 69.2 | 5 | +4.9 [-2.5, +12.8] | 45000 | 0.412 | 9.9 |
| A | cem,cost=min,horizon=max | - | 52.4 | 5 | +21.7* [+13.3, +29.7] | 42000 | 0.225 | 4.7 |
| A | cem,cost=min,horizon=short | - | 73.2 | 5 | +0.9 [-8.5, +10.0] | 45000 | 0.225 | 8.2 |
| A | cem_bank,cost=last,horizon=deadline | budget | 37.6 | 5 | +36.5* [+26.8, +45.6] | 45000 | 0.234 | 14.3 |
| A | cem_bank,cost=last,horizon=short | - | 63.6 | 5 | +10.5* [+1.6, +19.2] | 45000 | 0.229 | 12.2 |
| A | cem_bank,cost=min,horizon=deadline | budget | 73.2 | 5 | +0.9 [-5.9, +7.9] | 45000 | 0.236 | 8.6 |
| A | cem_bank,cost=min,horizon=short | - | 70.8 | 5 | +3.3 [-4.7, +11.5] | 45000 | 0.229 | 7.8 |
| A | cem_manifold,cost=last,horizon=deadline | budget | 36.8 | 5 | +37.3* [+29.1, +45.5] | 45000 | 0.300 | 14.6 |
| A | cem_manifold,cost=last,horizon=short | - | 62.8 | 5 | +11.3* [+2.7, +19.7] | 45000 | 0.306 | 12.0 |
| A | cem_manifold,cost=min,horizon=deadline | budget | 75.2 | 5 | -1.1 [-9.2, +7.1] | 45000 | 0.303 | 7.2 |
| A | cem_manifold,cost=min,horizon=short | - | 72.0 | 5 | +2.1 [-4.1, +8.3] | 45000 | 0.294 | 6.8 |
| A | icem,cost=last,horizon=deadline | budget | 28.4 | 5 | +45.7* [+36.0, +54.5] | 44886 | 0.293 | 15.7 |
| A | icem,cost=last,horizon=short | - | 64.8 | 5 | +9.3* [+1.2, +18.1] | 44925 | 0.297 | 12.1 |
| A | icem,cost=min,horizon=deadline | budget | 70.4 | 5 | +3.7 [-3.5, +11.2] | 44871 | 0.300 | 8.0 |
| A | icem,cost=min,horizon=short | - | 74.0 | 5 | +0.1 [-6.5, +6.4] | 44925 | 0.290 | 8.0 |
| A | lewm | - | 62.0 | 5 | +12.1* [+5.1, +19.2] | 45000 | 0.243 | 12.8 |
| A | mppi,cost=last,horizon=deadline | budget | 24.4 | 5 | +49.7* [+41.2, +57.7] | 45000 | 0.235 | 12.8 |
| A | mppi,cost=last,horizon=short | - | 43.6 | 5 | +30.5* [+21.5, +39.6] | 45000 | 0.228 | 11.3 |
| A | mppi,cost=min,horizon=deadline | budget | 71.2 | 5 | +2.9 [-5.5, +11.7] | 45000 | 0.237 | 6.5 |
| A | mppi,cost=min,horizon=short | - | 60.0 | 5 | +14.1* [+4.8, +23.6] | 45000 | 0.229 | 8.1 |
| A | retrieval | - | 19.2 | 5 | +54.9* [+45.9, +64.1] | 0 | 0.002 | - |
| B | gcbc_seeded | - | 60.3 | 15 | +13.9* [+7.1, +21.1] | 45120 | 0.238 | 13.1 |
| B | gcbc_seeded,k | k | 60.1 | 15 | +14.0* [+6.0, +22.0] | 45120 | 0.354 | 10.0 |
| B | gcbc_warm | - | 63.9 | 15 | +10.3* [+3.5, +17.3] | 45005 | 0.246 | 11.5 |
| B | gcbc_warm,k | k | 60.1 | 15 | +14.0* [+7.2, +20.9] | 45005 | 0.248 | 9.5 |
| B | icsp | k | 74.1 | 15 | - | 43505 | 0.218 | 8.5 |
| B | icsp,k=est,horizon=nominal | est | 66.5 | 15 | +7.6* [+1.2, +13.7] | 42013 | 0.331 | 4.3 |
| B | icsp,k=none,horizon=max | - | 56.9 | 15 | +17.2* [+9.7, +25.1] | 42020 | 0.231 | 4.5 |
| B | leflow | - | 62.0 | 15 | +12.1* [+5.5, +19.2] | 45000 | 0.285 | 14.5 |
| B | leflow_rel | - | 56.0 | 5 | +18.1* [+7.3, +28.4] | 320 | 0.009 | 15.5 |
| B | prior_bon | k | 12.9 | 15 | +61.2* [+54.1, +67.7] | 0 | 0.001 | - |
| B | prior_bon,k=none | - | 11.2 | 15 | +62.9* [+56.0, +69.6] | 0 | 0.001 | - |
| B | prior_mean | k | 6.9 | 15 | +67.2* [+60.7, +73.9] | 0 | 0.001 | - |
| B | prior_mean,k=none | - | 7.2 | 15 | +66.9* [+60.1, +73.7] | 0 | 0.001 | - |
| B | sage | k | 64.1 | 15 | +10.0* [+2.8, +17.5] | 45000 | 0.231 | 11.6 |
| B | sage,k=est | est | 39.9 | 15 | +34.3* [+26.3, +42.4] | 37115 | 0.191 | 41.9 |
| B | spirl | k | 73.5 | 15 | +0.7 [-5.5, +7.1] | 43505 | 0.399 | 8.5 |
| B | spirl,horizon=max | - | 61.1 | 15 | +13.1* [+4.9, +21.6] | 42020 | 0.375 | 4.7 |
| B | vq,horizon=max,select=mean | - | 32.7 | 15 | +41.5* [+30.9, +51.3] | 42020 | 0.233 | 6.9 |
| B | vq,select=mean | k | 44.4 | 15 | +29.7* [+20.4, +39.5] | 43505 | 0.220 | 19.0 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 55.9 | 15 | +18.3* [+10.5, +26.3] | 0 | 0.004 | 15.5 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 17.3 | 15 | +56.8* [+49.2, +64.8] | 1 | 0.001 | - |
| C | gcbc,k | k | 19.2 | 15 | +54.9* [+46.0, +63.7] | 1 | 0.001 | - |
| C | hiql | - | 33.5 | 15 | +40.7* [+31.2, +49.9] | 0 | 0.001 | - |
| C | iql | - | 36.9 | 15 | +37.2* [+28.4, +47.3] | 0 | 0.001 | - |

NN distance of real observed latents (reference): 69.3

## standard_off50_b100

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem,cost=last,horizon=deadline | budget | 30.0 | 5 | +49.3* [+36.8, +61.7] | 44189 | 0.231 | 15.6 |
| A | cem,cost=last,horizon=short | - | 67.2 | 5 | +12.1* [+4.0, +20.3] | 45000 | 0.226 | 21.3 |
| A | cem,cost=min,horizon=deadline | budget | 68.8 | 5 | +10.5* [+0.5, +21.5] | 43801 | 0.230 | 12.2 |
| A | cem,cost=min,horizon=max | - | 63.2 | 5 | +16.1* [+5.5, +28.1] | 42000 | 0.230 | 6.8 |
| A | cem,cost=min,horizon=short | - | 77.2 | 5 | +2.1 [-6.4, +10.8] | 45000 | 0.229 | 17.1 |
| A | cem_bank,cost=last,horizon=deadline | budget | 36.8 | 5 | +42.5* [+33.2, +51.7] | 44180 | 0.234 | 16.5 |
| A | cem_bank,cost=last,horizon=short | - | 68.0 | 5 | +11.3* [+1.3, +21.9] | 45000 | 0.229 | 23.5 |
| A | cem_bank,cost=min,horizon=deadline | budget | 69.6 | 5 | +9.7 [-1.6, +22.9] | 43816 | 0.232 | 11.7 |
| A | cem_bank,cost=min,horizon=short | - | 76.0 | 5 | +3.3 [-6.7, +15.2] | 45000 | 0.553 | 15.7 |
| A | cem_manifold,cost=last,horizon=deadline | budget | 29.2 | 5 | +50.1* [+42.7, +57.6] | 44190 | 0.311 | 15.5 |
| A | cem_manifold,cost=last,horizon=short | - | 69.6 | 5 | +9.7* [+1.5, +18.5] | 45000 | 0.295 | 21.9 |
| A | cem_manifold,cost=min,horizon=deadline | budget | 70.4 | 5 | +8.9 [-1.6, +19.1] | 43825 | 0.309 | 11.3 |
| A | cem_manifold,cost=min,horizon=short | - | 78.4 | 5 | +0.9 [-7.1, +9.3] | 45000 | 0.304 | 13.6 |
| A | icem,cost=last,horizon=deadline | budget | 21.2 | 5 | +58.1* [+49.6, +66.7] | 44651 | 0.283 | 14.5 |
| A | icem,cost=last,horizon=short | - | 75.6 | 5 | +3.7 [-8.9, +15.9] | 44925 | 0.306 | 18.6 |
| A | icem,cost=min,horizon=deadline | budget | 64.4 | 5 | +14.9* [+4.4, +24.8] | 44552 | 0.291 | 10.3 |
| A | icem,cost=min,horizon=short | - | 80.0 | 5 | -0.7 [-9.6, +8.0] | 44925 | 0.308 | 14.5 |
| A | lewm | - | 67.2 | 5 | +12.1* [+4.4, +20.5] | 45000 | 0.248 | 22.7 |
| A | mppi,cost=last,horizon=deadline | budget | 27.6 | 5 | +51.7* [+42.8, +60.5] | 44176 | 0.230 | 13.5 |
| A | mppi,cost=last,horizon=short | - | 50.8 | 5 | +28.5* [+18.4, +38.7] | 45000 | 0.225 | 17.8 |
| A | mppi,cost=min,horizon=deadline | budget | 68.0 | 5 | +11.3* [+2.1, +21.7] | 43846 | 0.235 | 10.0 |
| A | mppi,cost=min,horizon=short | - | 61.2 | 5 | +18.1* [+9.9, +26.8] | 45000 | 0.225 | 14.0 |
| A | retrieval | - | 23.2 | 5 | +56.1* [+47.7, +64.0] | 0 | 0.002 | - |
| B | gcbc_seeded | - | 67.3 | 15 | +12.0* [+2.9, +21.2] | 45120 | 0.242 | 21.2 |
| B | gcbc_seeded,k | k | 69.7 | 15 | +9.6* [+1.6, +17.9] | 45120 | 0.242 | 17.5 |
| B | gcbc_warm | - | 69.2 | 15 | +10.1* [+0.1, +19.3] | 45005 | 0.251 | 21.7 |
| B | gcbc_warm,k | k | 68.5 | 15 | +10.8* [+1.6, +20.1] | 45005 | 0.250 | 17.5 |
| B | icsp | k | 79.3 | 15 | - | 42781 | 0.225 | 15.3 |
| B | icsp,budget_frac=0.25 | k | 69.7 | 15 | +9.6* [+0.7, +18.1] | 9910 | 0.054 | 21.0 |
| B | icsp,cost=last | k | 53.1 | 15 | +26.3* [+15.9, +35.7] | 43037 | 0.223 | 22.1 |
| B | icsp,horizon=deadline | k+budget | 65.7 | 15 | +13.6* [+4.8, +23.2] | 41874 | 0.230 | 11.8 |
| B | icsp,k=est | est | 62.7 | 15 | +16.7* [+8.1, +25.6] | 41910 | 0.235 | 6.6 |
| B | icsp,k=est,horizon=nominal | est | 62.7 | 15 | +16.7* [+8.1, +25.6] | 41910 | 0.235 | 6.6 |
| B | icsp,k=none | budget | 64.3 | 15 | +15.1* [+7.1, +23.2] | 41885 | 0.230 | 11.7 |
| B | icsp,k=none,horizon=max | - | 58.3 | 15 | +21.1* [+11.2, +31.6] | 42020 | 0.237 | 7.0 |
| B | icsp,k_scale=0.5 | k*0.5+k | 76.1 | 15 | +3.2 [-4.8, +11.7] | 43505 | 0.223 | 15.3 |
| B | icsp,k_scale=2.0 | k*2+k | 64.9 | 15 | +14.4* [+5.3, +23.9] | 42551 | 0.229 | 15.3 |
| B | icsp,prior_mode=feedback | k | 20.4 | 15 | +58.9* [+50.4, +67.5] | 43076 | 0.225 | 16.5 |
| B | icsp,samples=100 | k | 73.5 | 15 | +5.9 [-3.1, +14.3] | 44279 | 0.273 | 18.3 |
| B | icsp,samples=1000 | k | 63.9 | 15 | +15.5* [+6.1, +24.7] | 40007 | 0.197 | 21.2 |
| B | icsp,select=best | k | 68.4 | 15 | +10.9* [+0.9, +21.1] | 42891 | 0.224 | 17.1 |
| B | icsp,select=shoot | k | 58.7 | 15 | +20.7* [+11.6, +29.3] | 45000 | 0.212 | 22.8 |
| B | icsp,skill_len=3 | k | 78.8 | 15 | +0.5 [-8.5, +9.5] | 42778 | 0.224 | 15.8 |
| B | icsp,skill_len=8 | k | 66.7 | 15 | +12.7* [+5.2, +21.3] | 42926 | 0.225 | 18.4 |
| B | leflow | - | 74.0 | 15 | +5.3 [-2.0, +12.5] | 45000 | 0.284 | 23.9 |
| B | leflow_rel | - | 70.0 | 5 | +9.3* [+1.7, +16.8] | 320 | 0.008 | 22.0 |
| B | prior_bon | k | 12.0 | 15 | +67.3* [+59.1, +75.9] | 0 | 0.001 | - |
| B | prior_bon,k=none | - | 14.5 | 15 | +64.8* [+56.4, +72.8] | 0 | 0.001 | - |
| B | prior_mean | k | 5.1 | 15 | +74.3* [+66.7, +81.3] | 0 | 0.001 | - |
| B | prior_mean,k=none | - | 5.1 | 15 | +74.3* [+67.2, +81.3] | 0 | 0.001 | - |
| B | sage | k | 46.7 | 15 | +32.7* [+23.7, +41.5] | 45000 | 0.225 | 23.4 |
| B | sage,k=est | est | 39.5 | 15 | +39.9* [+29.2, +50.0] | 32800 | 0.207 | 62.6 |
| B | spirl | k | 79.3 | 15 | +0.0 [-6.9, +7.1] | 42758 | 0.221 | 16.0 |
| B | spirl,horizon=max | - | 60.4 | 15 | +18.9* [+11.2, +27.1] | 42020 | 0.232 | 7.3 |
| B | vq,horizon=max,select=mean | - | 33.7 | 15 | +45.6* [+32.9, +57.6] | 42020 | 0.399 | 10.5 |
| B | vq,select=mean | k | 36.7 | 15 | +42.7* [+32.3, +53.6] | 43060 | 0.359 | 32.8 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 53.9 | 15 | +25.5* [+15.3, +35.2] | 0 | 0.004 | 24.1 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 12.8 | 15 | +66.5* [+58.8, +74.4] | 1 | 0.000 | - |
| C | gcbc,k | k | 14.3 | 15 | +65.1* [+55.7, +73.7] | 1 | 0.001 | - |
| C | hiql | - | 18.8 | 15 | +60.5* [+51.6, +68.9] | 0 | 0.000 | - |
| C | iql | - | 23.5 | 15 | +55.9* [+47.3, +64.5] | 0 | 0.000 | - |

NN distance of real observed latents (reference): 103.8

## standard_off50_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_manifold,cost=min,horizon=deadline | - | 78.0 | 5 | - | 42690 | 0.306 | 9.7 |
| A | lewm | - | 74.8 | 5 | - | 45000 | 0.256 | 30.7 |
| B | icsp,k=est,horizon=nominal | est | 71.6 | 15 | - | 41927 | 0.236 | 7.9 |
| B | icsp,k=none | - | 75.2 | 15 | - | 41986 | 0.231 | 10.3 |
| B | leflow | - | 81.7 | 15 | - | 45000 | 0.283 | 30.8 |
| B | leflow_rel | - | 81.2 | 5 | - | 320 | 0.009 | 27.3 |
| B | sage,k=est | est | 48.8 | 15 | - | 31793 | 0.164 | 71.1 |
| B | spirl | k | 86.4 | 15 | - | 42945 | 0.226 | 20.1 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 61.1 | 15 | - | 0 | 0.004 | 28.7 |
| | *model-free references (no planning)* | | | | | | | |
| C | iql | - | 23.5 | 15 | - | 0 | 0.000 | - |

NN distance of real observed latents (reference): 122.0

## stitch_off100_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_manifold,cost=min,horizon=deadline | budget | 63.2 | 5 | +2.3 [-5.5, +9.9] | 42803 | 0.311 | 11.0 |
| A | lewm | - | 59.2 | 5 | +6.3 [-2.9, +15.7] | 45000 | 0.253 | 41.6 |
| B | icsp | k | 65.5 | 15 | - | 42453 | 0.226 | 20.5 |
| B | icsp,k=est,horizon=nominal | est | 59.1 | 15 | +6.4 [-2.1, +15.9] | 41878 | 0.235 | 8.7 |
| B | icsp,k=none,horizon=max | - | 53.6 | 15 | +11.9* [+2.1, +20.7] | 42020 | 0.232 | 8.8 |
| B | leflow | - | 66.3 | 15 | -0.8 [-9.5, +7.9] | 45000 | 0.345 | 36.8 |
| B | leflow_rel | - | 70.8 | 5 | -5.3 [-16.4, +6.5] | 320 | 0.008 | 32.7 |
| B | sage | k | 50.5 | 15 | +14.9* [+6.4, +22.8] | 34477 | 0.209 | 56.3 |
| B | sage,k=est | est | 30.4 | 15 | +35.1* [+27.7, +43.2] | 29543 | 0.150 | 76.5 |
| B | spirl,horizon=max | - | 55.7 | 15 | +9.7* [+0.9, +18.7] | 42020 | 0.233 | 9.6 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 42.4 | 15 | +23.1* [+16.0, +30.8] | 0 | 0.003 | 32.0 |
| | *model-free references (no planning)* | | | | | | | |
| C | iql | - | 15.3 | 15 | +50.1* [+42.1, +58.7] | 0 | 0.000 | - |

NN distance of real observed latents (reference): 133.2

## stitch_off50_b100

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_manifold,cost=min,horizon=deadline | budget | 59.6 | 5 | +10.9 [-3.5, +25.1] | 43949 | 0.311 | 12.1 |
| A | lewm | - | 69.2 | 5 | +1.3 [-6.7, +9.9] | 45000 | 0.249 | 20.7 |
| B | icsp | k | 70.5 | 15 | - | 42873 | 0.229 | 17.5 |
| B | icsp,k=est,horizon=nominal | est | 52.3 | 15 | +18.3* [+9.1, +28.9] | 41765 | 0.233 | 7.2 |
| B | icsp,k=none,horizon=max | - | 44.5 | 15 | +26.0* [+16.7, +35.1] | 42020 | 0.236 | 7.4 |
| B | leflow | - | 66.9 | 15 | +3.6 [-5.3, +12.5] | 45000 | 0.282 | 25.9 |
| B | leflow_rel | - | 70.0 | 5 | +0.5 [-9.7, +10.8] | 320 | 0.009 | 23.6 |
| B | sage | k | 39.6 | 15 | +30.9* [+22.0, +39.5] | 45000 | 0.226 | 24.9 |
| B | sage,k=est | est | 25.2 | 15 | +45.3* [+34.5, +55.7] | 30958 | 0.156 | 65.3 |
| B | spirl,horizon=max | - | 55.9 | 15 | +14.7* [+5.6, +24.0] | 42020 | 0.236 | 8.0 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 48.4 | 15 | +22.1* [+13.5, +31.2] | 0 | 0.003 | 25.5 |
| | *model-free references (no planning)* | | | | | | | |
| C | iql | - | 16.9 | 15 | +53.6* [+44.7, +62.4] | 0 | 0.000 | - |

NN distance of real observed latents (reference): 108.8

## Reproduction of the published held-out table (seeds 47-51)

| method | offset | published | this run (mean over train seeds) | train seeds |
|---|---|---|---|---|
| icsp | 25 | 76.0 | 76.1 | 3 |
| icsp | 50 | 78.8 | 77.2 | 3 |
| icsp | 100 | 71.2 | 74.5 | 3 |
| lewm | 25 | 62.0 | 62.0 | 1 |
| lewm | 50 | 67.2 | 67.2 | 1 |
| lewm | 100 | 66.8 | 66.8 | 1 |
| gcbc_seeded | 25 | 62.0 | 63.5 | 3 |
| gcbc_seeded | 50 | 65.6 | 70.3 | 3 |
| gcbc_seeded | 100 | 71.2 | 67.3 | 3 |
| gcbc_warm | 25 | 64.4 | 63.7 | 3 |
| gcbc_warm | 50 | 72.8 | 70.7 | 3 |
| gcbc_warm | 100 | 72.8 | 78.3 | 3 |
| gcbc | 25 | 14.4 | 15.5 | 3 |
| gcbc | 50 | 10.8 | 11.1 | 3 |
| gcbc | 100 | 6.8 | 6.8 | 3 |

## Tuning on design seeds 42, 43 (offset 50, train seed 0)

| method | config | success |
|---|---|---|
| cem | cost_min_horizon_deadline_var_scale_0.5_topk_15 | 56.0 |
| cem | cost_min_horizon_deadline_var_scale_0.5_topk_30 | 57.0 |
| cem | cost_min_horizon_deadline_var_scale_1.0_topk_15 | 72.0 |
| cem | cost_min_horizon_deadline_var_scale_1.0_topk_30 | 68.0 |
| cem | cost_min_horizon_deadline_var_scale_2.0_topk_15 | 66.0 |
| cem | cost_min_horizon_deadline_var_scale_2.0_topk_30 | 58.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_0.5_topk_15 | 68.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_0.5_topk_30 | 72.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_1.0_topk_15 | 68.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_1.0_topk_30 | 72.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_2.0_topk_15 | 68.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_2.0_topk_30 | 72.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_0.1 | 76.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_0.3 | 71.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_1.0 | 68.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_10.0 | 63.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_3.0 | 68.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_30.0 | 68.0 |
| gcbc | bc_kmax_100 | 8.0 |
| gcbc | bc_kmax_200 | 7.0 |
| gcbc | bc_kmax_50 | 11.0 |
| gcbc | use_k_bc_kmax_100 | 11.0 |
| gcbc | use_k_bc_kmax_200 | 4.0 |
| gcbc | use_k_bc_kmax_50 | 12.0 |
| gcbc_seeded | n_pi_24_pi_noise_0.1 | 67.0 |
| gcbc_seeded | n_pi_24_pi_noise_0.3 | 78.0 |
| gcbc_seeded | n_pi_24_pi_noise_0.6 | 68.0 |
| gcbc_seeded | n_pi_96_pi_noise_0.1 | 65.0 |
| gcbc_seeded | n_pi_96_pi_noise_0.3 | 65.0 |
| gcbc_seeded | n_pi_96_pi_noise_0.6 | 76.0 |
| gcbc_warm | var_scale_0.25_topk_15 | 70.0 |
| gcbc_warm | var_scale_0.25_topk_30 | 69.0 |
| gcbc_warm | var_scale_0.5_topk_15 | 73.0 |
| gcbc_warm | var_scale_0.5_topk_30 | 77.0 |
| gcbc_warm | var_scale_1.0_topk_15 | 74.0 |
| gcbc_warm | var_scale_1.0_topk_30 | 65.0 |
| hiql | alpha_1.0_tau_0.7 | 21.0 |
| hiql | alpha_1.0_tau_0.9 | 14.0 |
| hiql | alpha_10.0_tau_0.7 | 16.0 |
| hiql | alpha_10.0_tau_0.9 | 20.0 |
| hiql | alpha_3.0_tau_0.7 | 17.0 |
| hiql | alpha_3.0_tau_0.9 | 19.0 |
| icem | cost_min_horizon_deadline_icem_beta_1.0_var_scale_0.5 | 67.0 |
| icem | cost_min_horizon_deadline_icem_beta_1.0_var_scale_1.0 | 70.0 |
| icem | cost_min_horizon_deadline_icem_beta_2.0_var_scale_0.5 | 68.0 |
| icem | cost_min_horizon_deadline_icem_beta_2.0_var_scale_1.0 | 64.0 |
| icem | cost_min_horizon_deadline_icem_beta_3.0_var_scale_0.5 | 66.0 |
| icem | cost_min_horizon_deadline_icem_beta_3.0_var_scale_1.0 | 44.0 |
| icsp | var_scale_0.5_topk_15 | 66.0 |
| icsp | var_scale_0.5_topk_30 | 70.0 |
| icsp | var_scale_1.0_topk_15 | 86.0 |
| icsp | var_scale_1.0_topk_30 | 79.0 |
| icsp | var_scale_2.0_topk_15 | 65.0 |
| icsp | var_scale_2.0_topk_30 | 74.0 |
| iql | alpha_1.0_tau_0.7 | 24.0 |
| iql | alpha_1.0_tau_0.9 | 20.0 |
| iql | alpha_10.0_tau_0.7 | 18.0 |
| iql | alpha_10.0_tau_0.9 | 28.0 |
| iql | alpha_3.0_tau_0.7 | 24.0 |
| iql | alpha_3.0_tau_0.9 | 24.0 |
| leflow | n_prop_1024_flow_kmax_150 | 70.0 |
| leflow | n_prop_1024_flow_kmax_25 | 65.0 |
| leflow | n_prop_64_flow_kmax_150 | 70.0 |
| leflow | n_prop_64_flow_kmax_25 | 78.0 |
| leflow | n_prop_9000_flow_kmax_150 | 72.0 |
| leflow | n_prop_9000_flow_kmax_25 | 85.0 |
| lewm | var_scale_0.5_topk_15 | 64.0 |
| lewm | var_scale_0.5_topk_30 | 58.0 |
| lewm | var_scale_1.0_topk_15 | 68.0 |
| lewm | var_scale_1.0_topk_30 | 72.0 |
| lewm | var_scale_2.0_topk_15 | 50.0 |
| lewm | var_scale_2.0_topk_30 | 54.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.03_mppi_sigma_0.5 | 60.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.03_mppi_sigma_1.0 | 68.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.1_mppi_sigma_0.5 | 54.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.1_mppi_sigma_1.0 | 63.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.3_mppi_sigma_0.5 | 52.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.3_mppi_sigma_1.0 | 61.0 |
| prior_bon | bon_n_10 | 12.0 |
| prior_bon | bon_n_100 | 6.0 |
| prior_bon | bon_n_1000 | 7.0 |
| retrieval | ret_m_1024 | 27.0 |
| retrieval | ret_m_16 | 25.0 |
| retrieval | ret_m_256 | 22.0 |
| retrieval | ret_m_4096 | 23.0 |
| retrieval | ret_m_64 | 26.0 |
| sage | topk_15 | 48.0 |
| sage | topk_30 | 50.0 |
| skimo | cost_last_skimo_h_2 | 15.0 |
| skimo | cost_last_skimo_h_4 | 12.0 |
| skimo | cost_min_skimo_h_2 | 63.0 |
| skimo | cost_min_skimo_h_4 | 45.0 |
| spirl | var_scale_0.5_topk_15 | 73.0 |
| spirl | var_scale_0.5_topk_30 | 65.0 |
| spirl | var_scale_1.0_topk_15 | 75.0 |
| spirl | var_scale_1.0_topk_30 | 84.0 |
| spirl | var_scale_2.0_topk_15 | 67.0 |
| spirl | var_scale_2.0_topk_30 | 64.0 |
| vq | vq_smooth_0.3_select_best | 42.0 |
| vq | vq_smooth_0.3_select_mean | 48.0 |
| vq | vq_smooth_0.5_select_best | 48.0 |
| vq | vq_smooth_0.5_select_mean | 49.0 |
| vq | vq_smooth_0.8_select_best | 47.0 |
| vq | vq_smooth_0.8_select_mean | 50.0 |
