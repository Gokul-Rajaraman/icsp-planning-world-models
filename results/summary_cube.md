# cube

Success in %, mean over train seeds x eval seeds x episodes. `icsp − method` is the difference in success points with a hierarchical paired bootstrap 95% CI (positive: the reference is ahead; * = CI excludes 0). Blocks and wall-clock are per env replan. k info: what the method knows about the time to goal (k = oracle steps-to-go; budget = a horizon derived from the episode budget, which is 2k in the standard protocol; est = regressed from the two latents; - = nothing). NN dist = mean squared distance from planned latents to the nearest bank latent.

## Headline: ICSP variants vs the best baseline in each setting

Best baselines are picked on these same eval seeds (an optimistic choice for the baselines).

| setting | ICSP variant | k info | success | best planner baseline (A+B) | Δ [95% CI] | best k-free planner baseline | Δ [95% CI] | best model-free (C) | Δ [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| cross_off100_b200 | ICSP (oracle k) | k+budget | 96.6 | spirl,horizon=max (93.9) | +2.7 [-1.1, +7.0] | spirl,horizon=max (93.9) | +2.7 [-1.1, +7.0] | hiql (92.3) | +4.3 [-0.3, +8.5] |
| cross_off100_b200 | ICSP, no k, fixed horizon | - | 96.8 | spirl,horizon=max (93.9) | +2.8 [-1.3, +7.3] | spirl,horizon=max (93.9) | +2.8 [-1.3, +7.3] | hiql (92.3) | +4.4* [+0.3, +8.8] |
| cross_off100_b200 | ICSP, estimated k | est | 95.2 | spirl,horizon=max (93.9) | +1.2 [-2.9, +5.6] | spirl,horizon=max (93.9) | +1.2 [-2.9, +5.6] | hiql (92.3) | +2.8 [-1.3, +7.3] |
| cross_off50_b100 | ICSP (oracle k) | k+budget | 97.3 | spirl,horizon=max (92.9) | +4.4* [+0.5, +9.0] | spirl,horizon=max (92.9) | +4.4* [+0.5, +9.0] | hiql (92.9) | +4.5* [+1.1, +7.8] |
| cross_off50_b100 | ICSP, no k, fixed horizon | - | 93.2 | spirl,horizon=max (92.9) | +0.3 [-5.1, +5.7] | spirl,horizon=max (92.9) | +0.3 [-5.1, +5.7] | hiql (92.9) | +0.3 [-4.5, +5.1] |
| cross_off50_b100 | ICSP, estimated k | est | 93.6 | spirl,horizon=max (92.9) | +0.7 [-4.5, +5.5] | spirl,horizon=max (92.9) | +0.7 [-4.5, +5.5] | hiql (92.9) | +0.7 [-3.8, +5.1] |
| perturb_off100_b200 | ICSP (oracle k) | k+budget | 76.5 | leflow_rel (81.6) | -5.1* [-9.2, -1.1] | leflow_rel (81.6) | -5.1* [-9.2, -1.1] | hiql (80.9) | -4.4 [-10.5, +0.7] |
| perturb_off100_b200 | ICSP, no k, fixed horizon | - | 75.7 | leflow_rel (81.6) | -5.9* [-9.9, -1.6] | leflow_rel (81.6) | -5.9* [-9.9, -1.6] | hiql (80.9) | -5.2 [-11.3, +0.0] |
| perturb_off100_b200 | ICSP, estimated k | est | 78.3 | leflow_rel (81.6) | -3.3 [-6.8, +0.4] | leflow_rel (81.6) | -3.3 [-6.8, +0.4] | hiql (80.9) | -2.7 [-7.5, +1.5] |
| perturb_off50_b100 | ICSP (oracle k) | k+budget | 51.3 | spirl,horizon=max (60.1) | -8.8* [-14.5, -3.1] | spirl,horizon=max (60.1) | -8.8* [-14.5, -3.1] | hiql (59.3) | -8.0* [-14.4, -2.4] |
| perturb_off50_b100 | ICSP, no k, fixed horizon | - | 50.5 | spirl,horizon=max (60.1) | -9.6* [-16.1, -2.8] | spirl,horizon=max (60.1) | -9.6* [-16.1, -2.8] | hiql (59.3) | -8.8* [-14.7, -3.1] |
| perturb_off50_b100 | ICSP, estimated k | est | 53.6 | spirl,horizon=max (60.1) | -6.5 [-12.5, +0.3] | spirl,horizon=max (60.1) | -6.5 [-12.5, +0.3] | hiql (59.3) | -5.7 [-11.2, +0.4] |
| standard_off100_b200 | ICSP (oracle k) | k+budget | 99.1 | spirl (98.5) | +0.5 [-1.9, +2.8] | spirl (98.5) | +0.5 [-1.9, +2.8] | iql (94.9) | +4.1* [+0.9, +7.6] |
| standard_off100_b200 | ICSP, no k, fixed horizon | - | 98.5 | spirl (98.5) | -0.0 [-2.3, +2.3] | spirl (98.5) | -0.0 [-2.3, +2.3] | iql (94.9) | +3.6* [+0.5, +6.9] |
| standard_off100_b200 | ICSP, estimated k | est | 98.4 | spirl (98.5) | -0.1 [-2.5, +2.0] | spirl (98.5) | -0.1 [-2.5, +2.0] | iql (94.9) | +3.5* [+0.5, +6.8] |
| standard_off100_b200 | ICSP, no k (deadline horizon) | budget | 98.7 | spirl (98.5) | +0.1 [-2.0, +2.4] | spirl (98.5) | +0.1 [-2.0, +2.4] | iql (94.9) | +3.7* [+0.8, +7.1] |
| standard_off150_b300 | ICSP (oracle k) | k+budget | 96.4 | spirl,horizon=max (96.8) | -0.4 [-3.2, +2.5] | spirl,horizon=max (96.8) | -0.4 [-3.2, +2.5] | hiql (93.9) | +2.5 [-0.7, +5.6] |
| standard_off150_b300 | ICSP, no k, fixed horizon | - | 97.3 | spirl,horizon=max (96.8) | +0.5 [-2.7, +3.9] | spirl,horizon=max (96.8) | +0.5 [-2.7, +3.9] | hiql (93.9) | +3.5* [+0.4, +6.8] |
| standard_off150_b300 | ICSP, estimated k | est | 96.9 | spirl,horizon=max (96.8) | +0.1 [-3.1, +3.2] | spirl,horizon=max (96.8) | +0.1 [-3.1, +3.2] | hiql (93.9) | +3.1 [-0.4, +6.4] |
| standard_off200_b400 | ICSP (oracle k) | k+budget | 81.7 | spirl,horizon=max (84.1) | -2.4 [-11.2, +6.0] | spirl,horizon=max (84.1) | -2.4 [-11.2, +6.0] | hiql (80.1) | +1.6 [-7.9, +10.8] |
| standard_off200_b400 | ICSP, no k, fixed horizon | - | 82.5 | spirl,horizon=max (84.1) | -1.6 [-9.7, +6.3] | spirl,horizon=max (84.1) | -1.6 [-9.7, +6.3] | hiql (80.1) | +2.4 [-7.3, +12.3] |
| standard_off200_b400 | ICSP, estimated k | est | 81.5 | spirl,horizon=max (84.1) | -2.7 [-11.5, +6.8] | spirl,horizon=max (84.1) | -2.7 [-11.5, +6.8] | hiql (80.1) | +1.3 [-8.8, +11.5] |
| standard_off25_b200 | ICSP, estimated k | est | 99.6 | vq,select=mean (99.6) | +0.0 [-1.6, +1.5] | vq,select=mean (99.6) | +0.0 [-1.6, +1.5] | hiql (96.4) | +3.2* [+0.4, +6.8] |
| standard_off25_b200 | ICSP, no k (deadline horizon) | - | 99.6 | vq,select=mean (99.6) | +0.0 [-1.6, +1.5] | vq,select=mean (99.6) | +0.0 [-1.6, +1.5] | hiql (96.4) | +3.2* [+0.4, +6.8] |
| standard_off25_b50 | ICSP (oracle k) | k+budget | 99.5 | leflow_rel (99.6) | -0.1 [-1.7, +1.5] | leflow_rel (99.6) | -0.1 [-1.7, +1.5] | gcbc,k (99.6) | -0.1 [-2.0, +1.6] |
| standard_off25_b50 | ICSP, no k, fixed horizon | - | 97.6 | leflow_rel (99.6) | -2.0* [-4.1, -0.0] | leflow_rel (99.6) | -2.0* [-4.1, -0.0] | gcbc,k (99.6) | -2.0 [-4.3, +0.0] |
| standard_off25_b50 | ICSP, estimated k | est | 98.7 | leflow_rel (99.6) | -0.9 [-2.9, +1.1] | leflow_rel (99.6) | -0.9 [-2.9, +1.1] | gcbc,k (99.6) | -0.9 [-3.1, +0.9] |
| standard_off50_b100 | ICSP (oracle k) | k+budget | 97.6 | spirl (96.3) | +1.3 [-2.1, +4.4] | spirl,horizon=max (95.1) | +2.5 [-0.8, +6.1] | hiql (95.5) | +2.1 [-1.1, +5.6] |
| standard_off50_b100 | ICSP, no k, fixed horizon | - | 95.7 | spirl (96.3) | -0.5 [-4.9, +3.7] | spirl,horizon=max (95.1) | +0.7 [-3.1, +4.5] | hiql (95.5) | +0.3 [-3.6, +4.4] |
| standard_off50_b100 | ICSP, estimated k | est | 95.3 | spirl (96.3) | -0.9 [-5.3, +2.7] | spirl,horizon=max (95.1) | +0.3 [-3.9, +4.0] | hiql (95.5) | -0.1 [-4.3, +3.6] |
| standard_off50_b100 | ICSP, no k (deadline horizon) | budget | 96.9 | spirl (96.3) | +0.7 [-2.8, +4.1] | spirl,horizon=max (95.1) | +1.9 [-1.3, +5.2] | hiql (95.5) | +1.5 [-1.9, +4.8] |
| standard_off50_b200 | ICSP, estimated k | est | 95.3 | spirl (97.5) | -2.1 [-6.7, +1.5] | spirl (97.5) | -2.1 [-6.7, +1.5] | hiql (96.8) | -1.5 [-5.5, +1.9] |
| standard_off50_b200 | ICSP, no k (deadline horizon) | - | 96.9 | spirl (97.5) | -0.5 [-3.6, +2.7] | spirl (97.5) | -0.5 [-3.6, +2.7] | hiql (96.8) | +0.1 [-2.8, +3.2] |
| stitch_off100_b200 | ICSP (oracle k) | k+budget | 97.6 | spirl,horizon=max (95.9) | +1.7 [-1.9, +4.9] | spirl,horizon=max (95.9) | +1.7 [-1.9, +4.9] | hiql (94.3) | +3.3 [-0.1, +6.7] |
| stitch_off100_b200 | ICSP, no k, fixed horizon | - | 97.2 | spirl,horizon=max (95.9) | +1.3 [-2.8, +4.9] | spirl,horizon=max (95.9) | +1.3 [-2.8, +4.9] | hiql (94.3) | +2.9 [-1.1, +6.8] |
| stitch_off100_b200 | ICSP, estimated k | est | 96.7 | spirl,horizon=max (95.9) | +0.8 [-3.7, +4.5] | spirl,horizon=max (95.9) | +0.8 [-3.7, +4.5] | hiql (94.3) | +2.4 [-1.9, +6.0] |
| stitch_off50_b100 | ICSP (oracle k) | k+budget | 96.7 | spirl,horizon=max (94.5) | +2.1 [-1.6, +5.5] | spirl,horizon=max (94.5) | +2.1 [-1.6, +5.5] | hiql (94.0) | +2.7 [-1.1, +6.5] |
| stitch_off50_b100 | ICSP, no k, fixed horizon | - | 91.6 | spirl,horizon=max (94.5) | -2.9 [-7.6, +1.5] | spirl,horizon=max (94.5) | -2.9 [-7.6, +1.5] | hiql (94.0) | -2.4 [-8.1, +2.5] |
| stitch_off50_b100 | ICSP, estimated k | est | 93.2 | spirl,horizon=max (94.5) | -1.3 [-5.3, +2.3] | spirl,horizon=max (94.5) | -1.3 [-5.3, +2.3] | hiql (94.0) | -0.8 [-5.2, +3.3] |

## ICSP vs SAGE, LeFlow and SkiMo

Cells: neighbour success, then ICSP variant − neighbour [95% CI]. SAGE uses the oracle remaining offset unless marked k=est; LeFlow and SkiMo use no k; leflow_rel is the authors' checkpoint; SkiMo plans with its own learned skill dynamics.

**cross_off100_b200**

| ICSP variant | success | sage (60.1) | sage,k=est (57.5) | leflow (59.4) | leflow_rel (34.6) | skimo,cost=min (95.3) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 96.6 | +36.6* [+29.7, +43.6] | +39.1* [+32.1, +46.7] | +37.2* [+30.0, +45.1] | +62.0* [+55.6, +68.9] | +1.4 [-2.4, +5.3] |
| ICSP, no k, fixed horizon | 96.8 | +36.7* [+29.3, +43.5] | +39.3* [+32.1, +47.1] | +37.4* [+30.0, +45.2] | +62.2* [+55.6, +68.8] | +1.5 [-2.3, +5.0] |
| ICSP, estimated k | 95.2 | +35.1* [+28.4, +42.1] | +37.7* [+30.4, +45.6] | +35.7* [+28.3, +43.5] | +60.5* [+53.8, +67.2] | -0.1 [-4.0, +3.6] |

**cross_off50_b100**

| ICSP variant | success | sage (72.9) | sage,k=est (65.8) | leflow (62.1) | leflow_rel (36.9) | skimo,cost=min (95.4) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 97.3 | +24.4* [+18.4, +31.1] | +31.5* [+25.0, +38.5] | +35.2* [+28.6, +41.9] | +60.4* [+53.0, +68.1] | +1.9 [-2.1, +6.2] |
| ICSP, no k, fixed horizon | 93.2 | +20.2* [+13.7, +27.0] | +27.4* [+20.4, +34.2] | +31.0* [+24.2, +38.2] | +56.3* [+48.4, +64.3] | -2.3 [-7.2, +3.4] |
| ICSP, estimated k | 93.6 | +20.6* [+14.5, +27.2] | +27.8* [+21.4, +34.9] | +31.4* [+25.2, +38.1] | +56.7* [+49.2, +64.8] | -1.9 [-7.1, +3.2] |

**perturb_off100_b200**

| ICSP variant | success | sage (68.9) | sage,k=est (75.1) | leflow (79.3) | leflow_rel (81.6) | skimo,cost=min (75.7) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 76.5 | +7.6* [+0.7, +14.4] | +1.5 [-4.0, +6.9] | -2.8 [-7.2, +2.3] | -5.1* [-9.2, -1.1] | +0.8 [-4.5, +5.6] |
| ICSP, no k, fixed horizon | 75.7 | +6.8* [+0.1, +13.3] | +0.7 [-4.4, +5.9] | -3.6 [-8.1, +1.9] | -5.9* [-9.9, -1.6] | +0.0 [-5.5, +5.2] |
| ICSP, estimated k | 78.3 | +9.3* [+3.7, +15.9] | +3.2 [-1.6, +8.3] | -1.1 [-4.7, +2.8] | -3.3 [-6.8, +0.4] | +2.5 [-2.1, +6.8] |

**perturb_off50_b100**

| ICSP variant | success | sage (45.2) | sage,k=est (51.6) | leflow (55.9) | leflow_rel (60.0) | skimo,cost=min (59.7) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 51.3 | +6.1* [+0.8, +11.9] | -0.3 [-6.0, +5.3] | -4.5 [-11.5, +1.2] | -8.7* [-15.3, -2.5] | -8.4* [-16.1, -1.7] |
| ICSP, no k, fixed horizon | 50.5 | +5.3 [-0.8, +11.6] | -1.1 [-6.4, +4.5] | -5.3 [-11.6, +0.8] | -9.5* [-16.5, -2.3] | -9.2* [-16.1, -2.8] |
| ICSP, estimated k | 53.6 | +8.4* [+2.1, +15.1] | +2.0 [-3.6, +8.5] | -2.3 [-7.6, +3.5] | -6.4* [-12.1, -0.7] | -6.1 [-12.5, +1.2] |

**standard_off100_b200**

| ICSP variant | success | sage (71.1) | sage,k=est (80.5) | leflow (81.5) | leflow_rel (84.4) | skimo,cost=min (97.2) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 99.1 | +28.0* [+21.6, +34.8] | +18.5* [+13.2, +23.7] | +17.6* [+12.8, +23.1] | +14.7* [+10.0, +19.6] | +1.9 [-0.5, +4.5] |
| ICSP, no k, fixed horizon | 98.5 | +27.5* [+21.2, +34.4] | +18.0* [+12.7, +23.6] | +17.1* [+12.1, +22.4] | +14.1* [+9.6, +19.1] | +1.3 [-0.9, +4.1] |
| ICSP, estimated k | 98.4 | +27.3* [+20.5, +34.3] | +17.9* [+12.4, +23.5] | +16.9* [+12.1, +22.0] | +14.0* [+9.5, +19.1] | +1.2 [-1.2, +3.9] |
| ICSP, no k (deadline horizon) | 98.7 | +27.6* [+21.2, +34.5] | +18.1* [+12.8, +23.6] | +17.2* [+12.3, +22.7] | +14.3* [+9.6, +19.6] | +1.5 [-0.7, +4.3] |

**standard_off150_b300**

| ICSP variant | success | sage (55.1) | sage,k=est (56.9) | leflow (55.9) | leflow_rel (30.4) | skimo,cost=min (96.0) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 96.4 | +41.3* [+34.5, +47.9] | +39.5* [+30.8, +47.6] | +40.5* [+31.9, +49.5] | +66.0* [+59.6, +72.4] | +0.4 [-2.9, +3.9] |
| ICSP, no k, fixed horizon | 97.3 | +42.3* [+35.1, +49.3] | +40.4* [+31.6, +48.9] | +41.5* [+32.3, +51.2] | +66.9* [+60.0, +73.7] | +1.3 [-2.0, +5.1] |
| ICSP, estimated k | 96.9 | +41.9* [+34.5, +48.7] | +40.0* [+30.8, +49.1] | +41.1* [+32.0, +50.4] | +66.5* [+59.6, +73.3] | +0.9 [-2.4, +4.5] |

**standard_off200_b400**

| ICSP variant | success | sage (11.3) | sage,k=est (10.4) | leflow (3.2) | leflow_rel (6.8) | skimo,cost=min (81.3) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 81.7 | +70.4* [+60.8, +78.8] | +71.3* [+61.9, +79.3] | +78.5* [+70.1, +85.2] | +74.9* [+65.1, +83.1] | +0.4 [-8.3, +7.9] |
| ICSP, no k, fixed horizon | 82.5 | +71.2* [+62.3, +80.3] | +72.1* [+63.1, +81.2] | +79.3* [+71.1, +87.2] | +75.7* [+66.8, +84.5] | +1.2 [-6.1, +8.4] |
| ICSP, estimated k | 81.5 | +70.1* [+60.0, +79.9] | +71.1* [+60.7, +80.4] | +78.3* [+69.2, +86.4] | +74.7* [+63.9, +83.9] | +0.1 [-8.8, +8.3] |

**standard_off25_b200**

| ICSP variant | success | sage,k=est (90.1) | leflow (89.5) | leflow_rel (99.6) | skimo,cost=min (99.3) |
|---|---|---|---|---|---|
| ICSP, estimated k | 99.6 | +9.5* [+3.7, +15.3] | +10.1* [+6.0, +14.9] | +0.0 [-1.6, +1.6] | +0.3 [-1.2, +1.7] |
| ICSP, no k (deadline horizon) | 99.6 | +9.5* [+3.7, +15.3] | +10.1* [+6.0, +14.9] | +0.0 [-1.6, +1.6] | +0.3 [-1.2, +1.7] |

**standard_off25_b50**

| ICSP variant | success | sage (98.1) | sage,k=est (90.1) | leflow (89.2) | leflow_rel (99.6) | skimo,cost=min (97.9) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 99.5 | +1.3 [-0.9, +4.0] | +9.3* [+3.5, +15.2] | +10.3* [+5.9, +15.3] | -0.1 [-1.7, +1.5] | +1.6 [-0.4, +3.7] |
| ICSP, no k, fixed horizon | 97.6 | -0.5 [-3.3, +2.0] | +7.5* [+1.9, +12.9] | +8.4* [+4.1, +13.3] | -2.0* [-4.1, -0.0] | -0.3 [-2.9, +2.3] |
| ICSP, estimated k | 98.7 | +0.5 [-2.1, +3.1] | +8.5* [+2.7, +14.3] | +9.5* [+5.2, +14.4] | -0.9 [-2.9, +1.1] | +0.8 [-1.5, +3.2] |

**standard_off50_b100**

| ICSP variant | success | sage (73.2) | sage,k=est (72.4) | leflow (69.3) | leflow_rel (82.0) | skimo,cost=min (95.5) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 97.6 | +24.4* [+17.9, +31.6] | +25.2* [+18.8, +32.7] | +28.3* [+21.9, +35.6] | +15.6* [+9.6, +22.0] | +2.1 [-1.2, +5.6] |
| ICSP, no k, fixed horizon | 95.7 | +22.5* [+16.3, +29.7] | +23.3* [+16.8, +31.2] | +26.4* [+20.4, +33.5] | +13.7* [+7.9, +19.5] | +0.3 [-4.0, +4.3] |
| ICSP, estimated k | 95.3 | +22.1* [+15.2, +29.1] | +22.9* [+16.1, +30.3] | +26.0* [+19.6, +32.8] | +13.3* [+7.6, +19.6] | -0.1 [-4.4, +3.7] |
| ICSP, no k (deadline horizon) | 96.9 | +23.7* [+17.5, +30.7] | +24.5* [+18.4, +32.0] | +27.6* [+21.5, +34.4] | +14.9* [+9.3, +20.4] | +1.5 [-2.0, +5.1] |

**standard_off50_b200**

| ICSP variant | success | sage,k=est (72.4) | leflow (69.3) | leflow_rel (82.0) | skimo,cost=min (97.3) |
|---|---|---|---|---|---|
| ICSP, estimated k | 95.3 | +22.9* [+16.1, +30.3] | +26.0* [+19.6, +32.8] | +13.3* [+7.6, +19.6] | -2.0 [-5.9, +1.5] |
| ICSP, no k (deadline horizon) | 96.9 | +24.5* [+18.4, +31.9] | +27.6* [+21.3, +34.4] | +14.9* [+9.5, +20.5] | -0.4 [-3.3, +2.3] |

**stitch_off100_b200**

| ICSP variant | success | sage (60.4) | sage,k=est (59.7) | leflow (60.5) | leflow_rel (32.0) | skimo,cost=min (94.8) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 97.6 | +37.2* [+28.5, +46.1] | +37.9* [+30.0, +46.5] | +37.1* [+30.1, +43.9] | +65.6* [+57.3, +73.9] | +2.8 [-0.5, +6.4] |
| ICSP, no k, fixed horizon | 97.2 | +36.8* [+27.9, +45.9] | +37.5* [+29.2, +46.0] | +36.7* [+29.9, +43.6] | +65.2* [+57.3, +73.1] | +2.4 [-1.5, +6.4] |
| ICSP, estimated k | 96.7 | +36.3* [+27.1, +45.2] | +36.9* [+28.7, +45.5] | +36.1* [+28.7, +43.6] | +64.7* [+55.7, +73.6] | +1.9 [-2.4, +5.7] |

**stitch_off50_b100**

| ICSP variant | success | sage (70.4) | sage,k=est (59.9) | leflow (60.5) | leflow_rel (34.4) | skimo,cost=min (91.6) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 96.7 | +26.3* [+18.9, +33.9] | +36.8* [+27.7, +45.3] | +36.1* [+28.1, +44.0] | +62.3* [+51.3, +71.7] | +5.1* [+0.5, +9.5] |
| ICSP, no k, fixed horizon | 91.6 | +21.2* [+14.5, +28.4] | +31.7* [+23.6, +39.7] | +31.1* [+23.5, +38.5] | +57.2* [+47.1, +66.5] | +0.0 [-5.2, +5.1] |
| ICSP, estimated k | 93.2 | +22.8* [+15.5, +30.5] | +33.3* [+24.4, +42.0] | +32.7* [+24.8, +40.7] | +58.8* [+47.9, +68.5] | +1.6 [-3.2, +6.5] |

## cross_off100_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 53.2 | 5 | +43.5* [+35.6, +51.3] | 42891 | 0.233 | 28.4 |
| A | lewm | - | 16.2 | 5 | +80.5* [+72.5, +87.9] | 45000 | 0.245 | 65.1 |
| B | icsp | k+budget | 96.6 | 15 | - | 42008 | 0.244 | 8.2 |
| B | icsp,k=est,horizon=nominal | est | 95.2 | 15 | +1.5 [-1.5, +4.5] | 41983 | 0.242 | 7.6 |
| B | icsp,k=none,horizon=max | - | 96.8 | 15 | -0.1 [-3.6, +2.9] | 42020 | 0.245 | 7.8 |
| B | leflow | - | 59.4 | 15 | +37.2* [+30.0, +45.1] | 45000 | 0.285 | 25.2 |
| B | leflow_rel | - | 34.6 | 5 | +62.0* [+55.6, +68.9] | 320 | 0.009 | 28.0 |
| B | sage | k | 60.1 | 15 | +36.6* [+29.7, +43.6] | 33761 | 0.201 | 26.2 |
| B | sage,k=est | est | 57.5 | 15 | +39.1* [+32.1, +46.7] | 27918 | 0.165 | 12.8 |
| B | spirl,horizon=max | - | 93.9 | 15 | +2.7 [-1.1, +7.0] | 42020 | 0.264 | 11.0 |
| B | vq,horizon=max,select=mean | - | 90.6 | 15 | +6.1* [+1.9, +10.5] | 42020 | 0.236 | 8.2 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 95.3 | 15 | +1.4 [-2.4, +5.3] | 0 | 0.008 | 14.9 |
| | *model-free references (no planning)* | | | | | | | |
| C | hiql | - | 92.3 | 15 | +4.3 [-0.3, +8.5] | 0 | 0.001 | - |

NN distance of real observed latents (reference): 11.1

## cross_off50_b100

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 56.7 | 5 | +40.6* [+34.4, +47.5] | 43912 | 0.237 | 27.0 |
| A | lewm | - | 17.5 | 5 | +79.8* [+73.2, +86.3] | 45000 | 0.249 | 57.2 |
| B | icsp | k+budget | 97.3 | 15 | - | 41522 | 0.233 | 7.7 |
| B | icsp,k=est,horizon=nominal | est | 93.6 | 15 | +3.7* [+0.2, +8.0] | 41914 | 0.237 | 7.6 |
| B | icsp,k=none,horizon=max | - | 93.2 | 15 | +4.1* [+0.4, +8.5] | 42020 | 0.244 | 7.6 |
| B | leflow | - | 62.1 | 15 | +35.2* [+28.6, +41.9] | 45000 | 0.287 | 20.8 |
| B | leflow_rel | - | 36.9 | 5 | +60.4* [+53.0, +68.1] | 320 | 0.009 | 24.9 |
| B | sage | k | 72.9 | 15 | +24.4* [+18.4, +31.1] | 45000 | 0.228 | 24.0 |
| B | sage,k=est | est | 65.8 | 15 | +31.5* [+25.0, +38.5] | 28833 | 0.168 | 11.2 |
| B | spirl,horizon=max | - | 92.9 | 15 | +4.4* [+0.5, +9.0] | 42020 | 0.239 | 11.5 |
| B | vq,horizon=max,select=mean | - | 79.3 | 15 | +18.1* [+11.9, +24.8] | 42020 | 0.235 | 8.1 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 95.4 | 15 | +1.9 [-2.1, +6.2] | 0 | 0.007 | 14.7 |
| | *model-free references (no planning)* | | | | | | | |
| C | hiql | - | 92.9 | 15 | +4.5* [+1.1, +7.8] | 0 | 0.001 | - |

NN distance of real observed latents (reference): 9.0

## perturb_off100_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 76.4 | 5 | +0.1 [-4.8, +5.6] | 42777 | 0.241 | 23.7 |
| A | lewm | - | 61.6 | 5 | +14.9* [+9.7, +20.1] | 45000 | 0.665 | 53.6 |
| B | icsp | k+budget | 76.5 | 15 | - | 42017 | 0.372 | 7.8 |
| B | icsp,k=est,horizon=nominal | est | 78.3 | 15 | -1.7 [-5.2, +1.5] | 41998 | 0.245 | 7.2 |
| B | icsp,k=none,horizon=max | - | 75.7 | 15 | +0.8 [-2.7, +4.3] | 42020 | 0.244 | 7.2 |
| B | leflow | - | 79.3 | 15 | -2.8 [-7.2, +2.3] | 45000 | 0.284 | 22.4 |
| B | leflow_rel | - | 81.6 | 5 | -5.1* [-9.2, -1.1] | 320 | 0.009 | 17.4 |
| B | sage | k | 68.9 | 15 | +7.6* [+0.7, +14.4] | 34206 | 0.171 | 24.9 |
| B | sage,k=est | est | 75.1 | 15 | +1.5 [-4.0, +6.9] | 31000 | 0.177 | 15.0 |
| B | spirl,horizon=max | - | 78.8 | 15 | -2.3 [-7.1, +2.1] | 42020 | 0.244 | 9.2 |
| B | vq,horizon=max,select=mean | - | 77.9 | 15 | -1.3 [-7.6, +4.9] | 42020 | 0.241 | 8.2 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 75.7 | 15 | +0.8 [-4.5, +5.6] | 0 | 0.007 | 14.3 |
| | *model-free references (no planning)* | | | | | | | |
| C | hiql | - | 80.9 | 15 | -4.4 [-10.5, +0.7] | 0 | 0.001 | - |

NN distance of real observed latents (reference): 13.9

## perturb_off50_b100

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 50.0 | 5 | +1.3 [-4.5, +7.1] | 43800 | 0.236 | 21.3 |
| A | lewm | - | 49.2 | 5 | +2.1 [-4.0, +8.3] | 45000 | 0.251 | 37.2 |
| B | icsp | k+budget | 51.3 | 15 | - | 41992 | 0.232 | 8.5 |
| B | icsp,k=est,horizon=nominal | est | 53.6 | 15 | -2.3 [-8.1, +2.9] | 41968 | 0.241 | 7.2 |
| B | icsp,k=none,horizon=max | - | 50.5 | 15 | +0.8 [-4.8, +6.0] | 42020 | 0.294 | 7.1 |
| B | leflow | - | 55.9 | 15 | -4.5 [-11.5, +1.2] | 45000 | 0.280 | 17.6 |
| B | leflow_rel | - | 60.0 | 5 | -8.7* [-15.3, -2.5] | 320 | 0.009 | 13.9 |
| B | sage | k | 45.2 | 15 | +6.1* [+0.8, +11.9] | 45000 | 0.224 | 22.8 |
| B | sage,k=est | est | 51.6 | 15 | -0.3 [-6.0, +5.3] | 33017 | 0.171 | 13.6 |
| B | spirl,horizon=max | - | 60.1 | 15 | -8.8* [-14.5, -3.1] | 42020 | 0.239 | 8.6 |
| B | vq,horizon=max,select=mean | - | 55.3 | 15 | -4.0 [-11.3, +2.1] | 42020 | 0.233 | 7.8 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 59.7 | 15 | -8.4* [-16.1, -1.7] | 0 | 0.006 | 14.6 |
| | *model-free references (no planning)* | | | | | | | |
| C | hiql | - | 59.3 | 15 | -8.0* [-14.4, -2.4] | 0 | 0.001 | - |

NN distance of real observed latents (reference): 12.0

## standard_off100_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem,cost=last,horizon=deadline | budget | 53.6 | 5 | +45.5* [+38.8, +52.5] | 42960 | 0.229 | 22.3 |
| A | cem,cost=last,horizon=short | - | 63.2 | 5 | +35.9* [+29.5, +42.4] | 45000 | 0.225 | 49.0 |
| A | cem,cost=min,horizon=deadline | budget | 68.0 | 5 | +31.1* [+24.5, +37.5] | 42853 | 0.228 | 38.1 |
| A | cem,cost=min,horizon=max | - | 67.6 | 5 | +31.5* [+24.7, +38.0] | 42000 | 0.227 | 33.9 |
| A | cem,cost=min,horizon=short | - | 65.6 | 5 | +33.5* [+26.7, +40.5] | 45000 | 0.226 | 54.8 |
| A | cem_bank,cost=last,horizon=deadline | budget | 74.8 | 5 | +24.3* [+18.0, +30.9] | 42733 | 0.427 | 18.5 |
| A | cem_bank,cost=last,horizon=short | - | 73.2 | 5 | +25.9* [+19.3, +32.3] | 45000 | 0.228 | 45.7 |
| A | cem_bank,cost=min,horizon=deadline | budget | 82.0 | 5 | +17.1* [+12.4, +22.5] | 42670 | 0.232 | 24.1 |
| A | cem_bank,cost=min,horizon=short | - | 77.2 | 5 | +21.9* [+16.0, +28.0] | 45000 | 0.377 | 47.3 |
| A | cem_manifold,cost=last,horizon=deadline | budget | 63.2 | 5 | +35.9* [+29.6, +42.4] | 42954 | 0.307 | 6.9 |
| A | cem_manifold,cost=last,horizon=short | - | 66.0 | 5 | +33.1* [+26.7, +39.6] | 45000 | 0.304 | 4.5 |
| A | cem_manifold,cost=min,horizon=deadline | budget | 69.6 | 5 | +29.5* [+23.5, +35.7] | 42837 | 0.296 | 6.2 |
| A | cem_manifold,cost=min,horizon=short | - | 66.0 | 5 | +33.1* [+26.0, +40.0] | 45000 | 0.304 | 3.6 |
| A | icem,cost=last,horizon=deadline | budget | 58.4 | 5 | +40.7* [+34.0, +47.2] | 44323 | 0.432 | 35.8 |
| A | icem,cost=last,horizon=short | - | 66.8 | 5 | +32.3* [+25.3, +38.5] | 44925 | 0.302 | 56.7 |
| A | icem,cost=min,horizon=deadline | budget | 67.2 | 5 | +31.9* [+25.6, +38.4] | 44308 | 0.296 | 40.5 |
| A | icem,cost=min,horizon=short | - | 66.0 | 5 | +33.1* [+26.0, +39.6] | 44925 | 0.411 | 57.7 |
| A | lewm | - | 62.0 | 5 | +37.1* [+30.4, +43.6] | 45000 | 0.246 | 55.1 |
| A | mppi,cost=last,horizon=deadline | budget | 64.8 | 5 | +34.3* [+28.1, +40.9] | 42928 | 0.424 | 21.0 |
| A | mppi,cost=last,horizon=short | - | 64.0 | 5 | +35.1* [+28.8, +41.3] | 45000 | 0.238 | 53.7 |
| A | mppi,cost=min,horizon=deadline | budget | 72.8 | 5 | +26.3* [+20.0, +32.8] | 42791 | 0.230 | 32.5 |
| A | mppi,cost=min,horizon=short | - | 66.0 | 5 | +33.1* [+26.7, +39.6] | 45000 | 0.384 | 59.7 |
| A | retrieval | - | 90.4 | 5 | +8.7* [+4.8, +12.8] | 0 | 0.002 | - |
| B | gcbc_seeded | - | 82.3 | 15 | +16.8* [+12.0, +22.1] | 45480 | 0.265 | 41.5 |
| B | gcbc_seeded,k | k | 79.1 | 15 | +20.0* [+14.5, +25.7] | 45480 | 0.249 | 41.2 |
| B | gcbc_warm | - | 84.4 | 15 | +14.7* [+9.7, +20.4] | 45005 | 0.252 | 27.5 |
| B | gcbc_warm,k | k | 79.1 | 15 | +20.0* [+14.5, +26.0] | 45005 | 0.249 | 27.9 |
| B | icsp | k+budget | 99.1 | 15 | - | 42018 | 0.332 | 7.0 |
| B | icsp,budget_frac=0.25 | k+budget | 96.9 | 15 | +2.1 [-0.4, +4.5] | 6297 | 0.052 | 6.5 |
| B | icsp,cost=last | k+budget | 96.3 | 15 | +2.8* [+0.1, +5.5] | 41993 | 0.241 | 6.7 |
| B | icsp,exec=open | k+budget | 96.3 | 15 | +2.8* [+0.7, +5.9] | 42016 | 0.361 | 8.4 |
| B | icsp,horizon=nominal | k | 99.1 | 15 | +0.0 [-1.2, +1.1] | 41801 | 0.239 | 7.1 |
| B | icsp,k=est | est+budget | 99.1 | 15 | -0.0 [-1.3, +1.6] | 42011 | 0.255 | 7.0 |
| B | icsp,k=est,horizon=nominal | est | 98.4 | 15 | +0.7 [-0.8, +2.4] | 41948 | 0.245 | 7.0 |
| B | icsp,k=none | budget | 98.7 | 15 | +0.4 [-1.2, +2.0] | 42014 | 0.248 | 7.0 |
| B | icsp,k=none,horizon=max | - | 98.5 | 15 | +0.5 [-1.1, +2.1] | 42020 | 0.251 | 7.0 |
| B | icsp,k=none,horizon=max,budget_frac=0.1 | - | 95.5 | 15 | +3.6 [+0.0, +7.6] | 6020 | 0.042 | 6.4 |
| B | icsp,k=none,horizon=max,budget_frac=0.25 | - | 95.5 | 15 | +3.6 [+0.0, +7.6] | 6020 | 0.042 | 6.4 |
| B | icsp,k_scale=0.5 | k*0.5+budget | 98.8 | 15 | +0.3 [-1.3, +2.0] | 42014 | 0.248 | 7.0 |
| B | icsp,k_scale=2.0 | k*2+budget | 98.8 | 15 | +0.3 [-0.8, +1.6] | 42012 | 0.253 | 7.1 |
| B | icsp,prior_mode=chunk | k+budget | 94.1 | 15 | +4.9* [+2.1, +8.4] | 42019 | 0.247 | 9.3 |
| B | icsp,samples=100 | k+budget | 97.5 | 15 | +1.6 [-0.5, +4.3] | 44016 | 0.333 | 7.8 |
| B | icsp,samples=1000 | k+budget | 99.3 | 15 | -0.3 [-2.1, +1.2] | 39789 | 0.222 | 6.4 |
| B | icsp,select=best | k+budget | 96.4 | 15 | +2.7* [+0.4, +5.3] | 42013 | 0.250 | 7.8 |
| B | icsp,select=shoot | k+budget | 93.6 | 15 | +5.5* [+2.5, +8.8] | 45000 | 0.375 | 7.5 |
| B | icsp,skill_len=3 | k+budget | 99.5 | 15 | -0.4 [-2.1, +0.9] | 42013 | 0.247 | 6.8 |
| B | icsp,skill_len=8 | k+budget | 98.4 | 15 | +0.7 [-1.3, +2.5] | 42001 | 0.242 | 7.2 |
| B | leflow | - | 81.5 | 15 | +17.6* [+12.8, +23.1] | 45000 | 0.402 | 23.0 |
| B | leflow_rel | - | 84.4 | 5 | +14.7* [+10.0, +19.6] | 320 | 0.009 | 19.4 |
| B | prior_bon | k | 87.1 | 15 | +12.0* [+6.9, +17.9] | 0 | 0.001 | - |
| B | prior_bon,k=none | - | 88.7 | 15 | +10.4* [+6.4, +14.9] | 0 | 0.001 | - |
| B | prior_mean | k | 69.1 | 15 | +30.0* [+22.4, +38.0] | 0 | 0.001 | - |
| B | prior_mean,k=none | - | 72.4 | 15 | +26.7* [+18.8, +36.1] | 0 | 0.001 | - |
| B | sage | k | 71.1 | 15 | +28.0* [+21.6, +34.8] | 33949 | 0.208 | 22.9 |
| B | sage,k=est | est | 80.5 | 15 | +18.5* [+13.2, +23.7] | 30876 | 0.160 | 12.2 |
| B | spirl | budget | 98.5 | 15 | +0.5 [-1.9, +2.8] | 42020 | 0.244 | 9.1 |
| B | spirl,horizon=max | - | 98.4 | 15 | +0.7 [-1.7, +2.9] | 42020 | 0.245 | 9.0 |
| B | vq,horizon=max,select=mean | - | 97.5 | 15 | +1.6 [-0.4, +4.0] | 42020 | 0.241 | 7.3 |
| B | vq,select=mean | budget | 96.9 | 15 | +2.1 [-0.1, +4.8] | 41995 | 0.241 | 7.3 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 97.2 | 15 | +1.9 [-0.5, +4.5] | 0 | 0.008 | 14.9 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 85.2 | 15 | +13.9* [+9.1, +19.5] | 1 | 0.001 | - |
| C | gcbc,k | k | 82.1 | 15 | +16.9* [+10.9, +23.6] | 1 | 0.001 | - |
| C | hiql | - | 94.3 | 15 | +4.8* [+1.6, +8.7] | 0 | 0.001 | - |
| C | iql | - | 94.9 | 15 | +4.1* [+0.9, +7.6] | 0 | 0.001 | - |

NN distance of real observed latents (reference): 11.8

## standard_off150_b300

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 51.6 | 5 | +44.8* [+35.6, +54.0] | 42643 | 0.229 | 28.7 |
| A | cem_bank,cost=min,horizon=max | - | 51.6 | 5 | +44.8* [+35.6, +54.0] | 42000 | 0.227 | 25.7 |
| A | lewm | - | 16.0 | 5 | +80.4* [+75.2, +85.5] | 45000 | 0.251 | 67.6 |
| B | gcbc_seeded | - | 47.1 | 15 | +49.3* [+41.5, +57.7] | 45480 | 0.247 | 54.0 |
| B | gcbc_warm | - | 53.2 | 15 | +43.2* [+34.7, +51.3] | 45005 | 0.254 | 37.4 |
| B | gcbc_warm,k | k | 52.4 | 15 | +44.0* [+36.0, +52.4] | 45005 | 0.249 | 36.8 |
| B | icsp | k+budget | 96.4 | 15 | - | 42018 | 0.250 | 7.3 |
| B | icsp,k=est,horizon=nominal | est | 96.9 | 15 | -0.5 [-3.1, +2.3] | 41831 | 0.246 | 7.0 |
| B | icsp,k=none,horizon=max | - | 97.3 | 15 | -0.9 [-3.2, +1.3] | 42020 | 0.249 | 7.1 |
| B | leflow | - | 55.9 | 15 | +40.5* [+31.9, +49.5] | 45000 | 0.427 | 28.8 |
| B | leflow_rel | - | 30.4 | 5 | +66.0* [+59.6, +72.4] | 320 | 0.008 | 31.7 |
| B | sage | k | 55.1 | 15 | +41.3* [+34.5, +47.9] | 27000 | 0.165 | 37.8 |
| B | sage,k=est | est | 56.9 | 15 | +39.5* [+30.8, +47.6] | 27640 | 0.142 | 13.8 |
| B | spirl,horizon=max | - | 96.8 | 15 | -0.4 [-3.2, +2.5] | 42020 | 0.248 | 10.7 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 96.0 | 15 | +0.4 [-2.9, +3.9] | 0 | 0.008 | 15.3 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 60.3 | 15 | +36.1* [+28.0, +44.7] | 1 | 0.001 | - |
| C | gcbc,k | k | 58.9 | 15 | +37.5* [+30.1, +44.9] | 1 | 0.001 | - |
| C | hiql | - | 93.9 | 15 | +2.5 [-0.7, +5.6] | 0 | 0.001 | - |

NN distance of real observed latents (reference): 16.4

## standard_off200_b400

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 3.6 | 5 | +78.1* [+68.8, +85.2] | 42559 | 0.315 | 31.9 |
| A | cem_bank,cost=min,horizon=max | - | 4.0 | 5 | +77.7* [+68.4, +85.1] | 42000 | 0.228 | 29.6 |
| A | lewm | - | 3.2 | 5 | +78.5* [+69.5, +85.3] | 45000 | 0.250 | 66.7 |
| B | gcbc_seeded | - | 4.3 | 15 | +77.5* [+69.2, +84.0] | 45480 | 0.240 | 55.6 |
| B | gcbc_warm | - | 5.3 | 15 | +76.4* [+67.2, +84.0] | 45005 | 0.247 | 39.4 |
| B | gcbc_warm,k | k | 6.3 | 15 | +75.5* [+65.7, +83.5] | 45005 | 0.250 | 39.1 |
| B | icsp | k+budget | 81.7 | 15 | - | 42019 | 0.303 | 7.7 |
| B | icsp,k=est,horizon=nominal | est | 81.5 | 15 | +0.3 [-8.8, +9.2] | 41964 | 0.245 | 7.2 |
| B | icsp,k=none,horizon=max | - | 82.5 | 15 | -0.8 [-8.4, +6.7] | 42020 | 0.241 | 7.2 |
| B | icsp,k=none,horizon=max,budget_frac=0.1 | - | 76.8 | 15 | +4.9 [-3.7, +14.5] | 6020 | 0.056 | 6.8 |
| B | icsp,k=none,horizon=max,budget_frac=0.25 | - | 76.8 | 15 | +4.9 [-3.7, +14.5] | 6020 | 0.040 | 6.8 |
| B | leflow | - | 3.2 | 15 | +78.5* [+70.1, +85.2] | 45000 | 0.339 | 32.0 |
| B | leflow_rel | - | 6.8 | 5 | +74.9* [+65.1, +83.1] | 320 | 0.008 | 27.0 |
| B | sage | k | 11.3 | 15 | +70.4* [+60.8, +78.8] | 31185 | 0.151 | 30.8 |
| B | sage,k=est | est | 10.4 | 15 | +71.3* [+61.9, +79.3] | 27295 | 0.136 | 14.6 |
| B | spirl,horizon=max | - | 84.1 | 15 | -2.4 [-11.2, +6.0] | 42020 | 0.242 | 10.1 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 81.3 | 15 | +0.4 [-8.3, +7.9] | 0 | 0.016 | 15.3 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 55.7 | 15 | +26.0* [+16.8, +34.5] | 1 | 0.001 | - |
| C | gcbc,k | k | 54.0 | 15 | +27.7* [+16.5, +37.2] | 1 | 0.001 | - |
| C | hiql | - | 80.1 | 15 | +1.6 [-7.9, +10.8] | 0 | 0.001 | - |

NN distance of real observed latents (reference): 18.0

## standard_off25_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | - | 86.4 | 5 | - | 42610 | 0.233 | 13.9 |
| A | lewm | - | 72.0 | 5 | - | 45000 | 0.261 | 31.2 |
| B | icsp,k=est,horizon=nominal | est | 99.6 | 15 | - | 42504 | 0.245 | 6.6 |
| B | icsp,k=none | - | 99.6 | 15 | - | 42018 | 0.248 | 6.5 |
| B | leflow | - | 89.5 | 15 | - | 45000 | 0.290 | 10.3 |
| B | leflow_rel | - | 99.6 | 5 | - | 320 | 0.010 | 6.8 |
| B | sage,k=est | est | 90.1 | 15 | - | 40674 | 0.261 | 8.8 |
| B | spirl | - | 99.3 | 15 | - | 42018 | 0.250 | 7.3 |
| B | vq,select=mean | - | 99.6 | 15 | - | 42008 | 0.248 | 7.2 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 99.3 | 15 | - | 0 | 0.017 | 15.9 |
| | *model-free references (no planning)* | | | | | | | |
| C | hiql | - | 96.4 | 15 | - | 0 | 0.002 | - |

NN distance of real observed latents (reference): 7.0

## standard_off25_b50

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem,cost=last,horizon=deadline | budget | 63.2 | 5 | +36.3* [+28.5, +44.0] | 45000 | 0.237 | 16.1 |
| A | cem,cost=last,horizon=short | - | 68.0 | 5 | +31.5* [+24.4, +38.5] | 45000 | 0.229 | 19.6 |
| A | cem,cost=min,horizon=deadline | budget | 71.6 | 5 | +27.9* [+20.4, +35.6] | 45000 | 0.246 | 17.3 |
| A | cem,cost=min,horizon=max | - | 73.2 | 5 | +26.3* [+18.8, +34.0] | 42000 | 0.231 | 17.1 |
| A | cem,cost=min,horizon=short | - | 71.6 | 5 | +27.9* [+21.9, +33.9] | 45000 | 0.229 | 19.0 |
| A | cem_bank,cost=last,horizon=deadline | budget | 68.0 | 5 | +31.5* [+24.0, +38.8] | 45000 | 0.235 | 14.6 |
| A | cem_bank,cost=last,horizon=short | - | 89.2 | 5 | +10.3* [+6.1, +14.8] | 45000 | 0.229 | 10.2 |
| A | cem_bank,cost=min,horizon=deadline | budget | 88.8 | 5 | +10.7* [+6.0, +15.6] | 45000 | 0.238 | 10.0 |
| A | cem_bank,cost=min,horizon=short | - | 91.6 | 5 | +7.9* [+4.4, +12.0] | 45000 | 0.230 | 9.6 |
| A | cem_manifold,cost=last,horizon=deadline | budget | 76.0 | 5 | +23.5* [+16.9, +30.0] | 45000 | 0.310 | 4.7 |
| A | cem_manifold,cost=last,horizon=short | - | 80.4 | 5 | +19.1* [+14.4, +24.4] | 45000 | 0.304 | 2.6 |
| A | cem_manifold,cost=min,horizon=deadline | budget | 80.4 | 5 | +19.1* [+13.7, +24.4] | 45000 | 0.312 | 4.4 |
| A | cem_manifold,cost=min,horizon=short | - | 80.8 | 5 | +18.7* [+13.3, +24.4] | 45000 | 0.305 | 2.6 |
| A | icem,cost=last,horizon=deadline | budget | 70.0 | 5 | +29.5* [+23.6, +35.3] | 44878 | 0.431 | 17.5 |
| A | icem,cost=last,horizon=short | - | 72.0 | 5 | +27.5* [+22.0, +33.5] | 44925 | 0.299 | 20.0 |
| A | icem,cost=min,horizon=deadline | budget | 71.6 | 5 | +27.9* [+21.6, +34.4] | 44871 | 0.427 | 23.6 |
| A | icem,cost=min,horizon=short | - | 71.2 | 5 | +28.3* [+22.3, +34.5] | 44925 | 0.299 | 21.7 |
| A | lewm | - | 71.6 | 5 | +27.9* [+22.4, +33.9] | 45000 | 0.252 | 17.7 |
| A | mppi,cost=last,horizon=deadline | budget | 69.6 | 5 | +29.9* [+22.9, +36.8] | 45000 | 0.237 | 15.5 |
| A | mppi,cost=last,horizon=short | - | 67.2 | 5 | +32.3* [+25.6, +39.2] | 45000 | 0.358 | 19.6 |
| A | mppi,cost=min,horizon=deadline | budget | 76.8 | 5 | +22.7* [+15.5, +30.8] | 45000 | 0.238 | 17.9 |
| A | mppi,cost=min,horizon=short | - | 70.8 | 5 | +28.7* [+21.6, +36.4] | 45000 | 0.354 | 21.7 |
| A | retrieval | - | 84.0 | 5 | +15.5* [+9.6, +21.6] | 0 | 0.002 | - |
| B | gcbc_seeded | - | 95.9 | 15 | +3.6 [-0.1, +7.6] | 45480 | 0.247 | 7.7 |
| B | gcbc_seeded,k | k | 97.7 | 15 | +1.7 [-0.8, +4.7] | 45480 | 0.246 | 6.8 |
| B | gcbc_warm | - | 95.7 | 15 | +3.7* [+0.4, +7.3] | 45005 | 0.254 | 7.5 |
| B | gcbc_warm,k | k | 97.6 | 15 | +1.9 [-0.5, +4.8] | 45005 | 0.255 | 6.7 |
| B | icsp | k+budget | 99.5 | 15 | - | 42203 | 0.227 | 6.7 |
| B | icsp,k=est,horizon=nominal | est | 98.7 | 15 | +0.8 [-0.3, +2.4] | 42472 | 0.238 | 6.7 |
| B | icsp,k=none,horizon=max | - | 97.6 | 15 | +1.9* [+0.3, +4.0] | 42020 | 0.241 | 6.6 |
| B | leflow | - | 89.2 | 15 | +10.3* [+5.9, +15.3] | 45000 | 0.280 | 8.7 |
| B | leflow_rel | - | 99.6 | 5 | -0.1 [-1.7, +1.5] | 320 | 0.009 | 6.7 |
| B | prior_bon | k | 73.5 | 15 | +26.0* [+18.4, +33.7] | 0 | 0.002 | - |
| B | prior_bon,k=none | - | 75.9 | 15 | +23.6* [+16.9, +30.8] | 0 | 0.002 | - |
| B | prior_mean | k | 61.3 | 15 | +38.1* [+25.6, +50.8] | 0 | 0.001 | - |
| B | prior_mean,k=none | - | 66.0 | 15 | +33.5* [+20.5, +48.8] | 0 | 0.001 | - |
| B | sage | k | 98.1 | 15 | +1.3 [-0.9, +4.0] | 45000 | 0.225 | 6.5 |
| B | sage,k=est | est | 90.1 | 15 | +9.3* [+3.5, +15.2] | 41089 | 0.211 | 8.1 |
| B | spirl | budget | 99.1 | 15 | +0.4 [-0.4, +1.7] | 42125 | 0.232 | 7.2 |
| B | spirl,horizon=max | - | 96.7 | 15 | +2.8* [+0.5, +5.5] | 42020 | 0.240 | 7.3 |
| B | vq,horizon=max,select=mean | - | 91.3 | 15 | +8.1* [+4.0, +12.8] | 42020 | 0.237 | 7.1 |
| B | vq,select=mean | budget | 96.7 | 15 | +2.8* [+0.3, +5.7] | 42192 | 0.228 | 6.8 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 97.9 | 15 | +1.6 [-0.4, +3.7] | 0 | 0.008 | 16.0 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 78.5 | 15 | +20.9* [+15.5, +26.8] | 1 | 0.001 | - |
| C | gcbc,k | k | 99.6 | 15 | -0.1 [-2.0, +1.6] | 1 | 0.001 | - |
| C | hiql | - | 95.6 | 15 | +3.9* [+0.8, +7.6] | 0 | 0.001 | - |
| C | iql | - | 98.5 | 15 | +0.9 [-0.8, +2.9] | 0 | 0.001 | - |

NN distance of real observed latents (reference): 6.3

## standard_off50_b100

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem,cost=last,horizon=deadline | budget | 48.4 | 5 | +49.2* [+41.6, +56.8] | 43904 | 0.358 | 24.2 |
| A | cem,cost=last,horizon=short | - | 50.8 | 5 | +46.8* [+40.3, +53.5] | 45000 | 0.226 | 35.8 |
| A | cem,cost=min,horizon=deadline | budget | 56.8 | 5 | +40.8* [+33.3, +48.3] | 43736 | 0.244 | 31.0 |
| A | cem,cost=min,horizon=max | - | 56.8 | 5 | +40.8* [+32.8, +48.5] | 42000 | 0.227 | 26.2 |
| A | cem,cost=min,horizon=short | - | 52.4 | 5 | +45.2* [+38.5, +51.7] | 45000 | 0.227 | 39.0 |
| A | cem_bank,cost=last,horizon=deadline | budget | 62.0 | 5 | +35.6* [+28.3, +43.2] | 43680 | 0.235 | 18.1 |
| A | cem_bank,cost=last,horizon=short | - | 60.8 | 5 | +36.8* [+30.0, +43.9] | 45000 | 0.225 | 28.4 |
| A | cem_bank,cost=min,horizon=deadline | budget | 67.6 | 5 | +30.0* [+23.9, +36.5] | 43575 | 0.230 | 17.8 |
| A | cem_bank,cost=min,horizon=short | - | 63.2 | 5 | +34.4* [+27.5, +42.0] | 45000 | 0.225 | 29.8 |
| A | cem_manifold,cost=last,horizon=deadline | budget | 56.0 | 5 | +41.6* [+34.5, +48.9] | 43834 | 0.307 | 6.2 |
| A | cem_manifold,cost=last,horizon=short | - | 55.2 | 5 | +42.4* [+35.6, +49.1] | 45000 | 0.297 | 3.8 |
| A | cem_manifold,cost=min,horizon=deadline | budget | 59.2 | 5 | +38.4* [+31.6, +45.5] | 43722 | 0.308 | 6.1 |
| A | cem_manifold,cost=min,horizon=short | - | 57.2 | 5 | +40.4* [+33.7, +46.8] | 45000 | 0.298 | 3.5 |
| A | icem,cost=last,horizon=deadline | budget | 55.6 | 5 | +42.0* [+34.8, +49.3] | 44585 | 0.467 | 25.5 |
| A | icem,cost=last,horizon=short | - | 55.6 | 5 | +42.0* [+34.9, +49.3] | 44925 | 0.464 | 37.6 |
| A | icem,cost=min,horizon=deadline | budget | 56.4 | 5 | +41.2* [+32.9, +49.6] | 44541 | 0.316 | 31.5 |
| A | icem,cost=min,horizon=short | - | 54.0 | 5 | +43.6* [+36.5, +50.9] | 44925 | 0.296 | 41.7 |
| A | lewm | - | 54.0 | 5 | +43.6* [+36.4, +51.3] | 45000 | 0.247 | 35.6 |
| A | mppi,cost=last,horizon=deadline | budget | 58.4 | 5 | +39.2* [+32.3, +46.3] | 43926 | 0.231 | 24.2 |
| A | mppi,cost=last,horizon=short | - | 49.6 | 5 | +48.0* [+41.5, +54.5] | 45000 | 0.230 | 37.1 |
| A | mppi,cost=min,horizon=deadline | budget | 58.0 | 5 | +39.6* [+32.3, +47.1] | 43793 | 0.232 | 28.8 |
| A | mppi,cost=min,horizon=short | - | 48.8 | 5 | +48.8* [+41.3, +56.1] | 45000 | 0.227 | 39.9 |
| A | retrieval | - | 76.8 | 5 | +20.8* [+15.2, +26.3] | 0 | 0.001 | - |
| B | gcbc_seeded | - | 68.5 | 15 | +29.1* [+22.5, +36.1] | 45480 | 0.248 | 25.3 |
| B | gcbc_seeded,k | k | 64.4 | 15 | +33.2* [+25.7, +41.6] | 45480 | 0.246 | 23.0 |
| B | gcbc_warm | - | 70.3 | 15 | +27.3* [+21.1, +34.5] | 45005 | 0.253 | 21.3 |
| B | gcbc_warm,k | k | 66.7 | 15 | +30.9* [+23.1, +39.7] | 45005 | 0.254 | 18.8 |
| B | icsp | k+budget | 97.6 | 15 | - | 41635 | 0.237 | 6.9 |
| B | icsp,budget_frac=0.25 | k+budget | 97.7 | 15 | -0.1 [-3.5, +4.1] | 7311 | 0.052 | 6.5 |
| B | icsp,cost=last | k+budget | 95.5 | 15 | +2.1 [-0.8, +5.2] | 41732 | 0.231 | 6.6 |
| B | icsp,exec=open | k+budget | 92.0 | 15 | +5.6* [+1.2, +10.5] | 41698 | 0.238 | 7.3 |
| B | icsp,horizon=nominal | k | 95.3 | 15 | +2.3 [-0.4, +5.9] | 42497 | 0.232 | 6.8 |
| B | icsp,k=est | est+budget | 97.7 | 15 | -0.1 [-2.7, +2.5] | 41629 | 0.277 | 6.9 |
| B | icsp,k=est,horizon=nominal | est | 95.3 | 15 | +2.3 [-0.9, +6.4] | 41958 | 0.343 | 6.8 |
| B | icsp,k=none | budget | 96.9 | 15 | +0.7 [-2.0, +3.7] | 41630 | 0.239 | 6.8 |
| B | icsp,k=none,horizon=max | - | 95.7 | 15 | +1.9 [-1.5, +6.0] | 42020 | 0.251 | 6.8 |
| B | icsp,k_scale=0.5 | k*0.5+budget | 97.9 | 15 | -0.3 [-2.9, +2.3] | 41645 | 0.243 | 6.9 |
| B | icsp,k_scale=2.0 | k*2+budget | 97.5 | 15 | +0.1 [-2.5, +3.1] | 41620 | 0.238 | 6.9 |
| B | icsp,prior_mode=chunk | k+budget | 85.3 | 15 | +12.3* [+7.7, +17.6] | 41792 | 0.342 | 7.9 |
| B | icsp,samples=100 | k+budget | 93.5 | 15 | +4.1* [+0.7, +7.9] | 43905 | 0.387 | 7.5 |
| B | icsp,samples=1000 | k+budget | 98.9 | 15 | -1.3 [-4.1, +0.8] | 37142 | 0.228 | 6.3 |
| B | icsp,select=best | k+budget | 94.1 | 15 | +3.5* [+0.1, +7.2] | 41679 | 0.247 | 7.5 |
| B | icsp,select=shoot | k+budget | 93.2 | 15 | +4.4* [+0.3, +8.5] | 45000 | 0.232 | 7.4 |
| B | icsp,skill_len=3 | k+budget | 98.3 | 15 | -0.7 [-3.5, +1.7] | 41635 | 0.350 | 6.6 |
| B | icsp,skill_len=8 | k+budget | 97.3 | 15 | +0.3 [-2.8, +3.5] | 41687 | 0.232 | 7.5 |
| B | leflow | - | 69.3 | 15 | +28.3* [+21.9, +35.6] | 45000 | 0.284 | 15.6 |
| B | leflow_rel | - | 82.0 | 5 | +15.6* [+9.6, +22.0] | 320 | 0.009 | 15.3 |
| B | prior_bon | k | 76.1 | 15 | +21.5* [+15.9, +28.3] | 0 | 0.001 | - |
| B | prior_bon,k=none | - | 80.4 | 15 | +17.2* [+11.6, +23.3] | 0 | 0.001 | - |
| B | prior_mean | k | 52.0 | 15 | +45.6* [+31.5, +59.1] | 0 | 0.002 | - |
| B | prior_mean,k=none | - | 57.6 | 15 | +40.0* [+23.9, +60.1] | 0 | 0.001 | - |
| B | sage | k | 73.2 | 15 | +24.4* [+17.9, +31.6] | 45000 | 0.229 | 12.7 |
| B | sage,k=est | est | 72.4 | 15 | +25.2* [+18.8, +32.7] | 34482 | 0.182 | 11.2 |
| B | spirl | budget | 96.3 | 15 | +1.3 [-2.1, +4.4] | 41684 | 0.238 | 8.0 |
| B | spirl,horizon=max | - | 95.1 | 15 | +2.5 [-0.8, +6.1] | 42020 | 0.242 | 7.8 |
| B | vq,horizon=max,select=mean | - | 87.9 | 15 | +9.7* [+4.9, +14.9] | 42020 | 0.245 | 7.3 |
| B | vq,select=mean | budget | 93.1 | 15 | +4.5* [+0.7, +8.5] | 41790 | 0.237 | 7.2 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 95.5 | 15 | +2.1 [-1.2, +5.6] | 0 | 0.007 | 14.2 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 66.8 | 15 | +30.8* [+23.2, +38.3] | 1 | 0.001 | - |
| C | gcbc,k | k | 92.5 | 15 | +5.1* [+1.1, +9.3] | 1 | 0.001 | - |
| C | hiql | - | 95.5 | 15 | +2.1 [-1.1, +5.6] | 0 | 0.001 | - |
| C | iql | - | 93.2 | 15 | +4.4* [+0.7, +9.3] | 0 | 0.001 | - |

NN distance of real observed latents (reference): 9.1

## standard_off50_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | - | 68.4 | 5 | - | 42844 | 0.234 | 19.2 |
| A | lewm | - | 54.0 | 5 | - | 45000 | 0.253 | 42.2 |
| B | icsp,k=est,horizon=nominal | est | 95.3 | 15 | - | 42015 | 0.246 | 6.7 |
| B | icsp,k=none | - | 96.9 | 15 | - | 42015 | 0.252 | 6.8 |
| B | leflow | - | 69.3 | 15 | - | 45000 | 0.280 | 17.9 |
| B | leflow_rel | - | 82.0 | 5 | - | 320 | 0.009 | 19.2 |
| B | sage,k=est | est | 72.4 | 15 | - | 33793 | 0.282 | 12.2 |
| B | spirl | - | 97.5 | 15 | - | 42016 | 0.243 | 7.8 |
| B | vq,select=mean | - | 96.3 | 15 | - | 41991 | 0.236 | 7.2 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 97.3 | 15 | - | 0 | 0.009 | 14.0 |
| | *model-free references (no planning)* | | | | | | | |
| C | hiql | - | 96.8 | 15 | - | 0 | 0.001 | - |

NN distance of real observed latents (reference): 9.3

## stitch_off100_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 51.2 | 5 | +46.4* [+38.7, +54.0] | 42907 | 0.233 | 27.2 |
| A | lewm | - | 16.4 | 5 | +81.2* [+76.0, +86.1] | 45000 | 0.253 | 63.0 |
| B | icsp | k+budget | 97.6 | 15 | - | 42005 | 0.245 | 7.7 |
| B | icsp,k=est,horizon=nominal | est | 96.7 | 15 | +0.9 [-1.7, +4.4] | 41932 | 0.244 | 7.4 |
| B | icsp,k=none,horizon=max | - | 97.2 | 15 | +0.4 [-2.4, +3.7] | 42020 | 0.246 | 7.4 |
| B | leflow | - | 60.5 | 15 | +37.1* [+30.1, +43.9] | 45000 | 0.284 | 24.5 |
| B | leflow_rel | - | 32.0 | 5 | +65.6* [+57.3, +73.9] | 320 | 0.008 | 28.1 |
| B | sage | k | 60.4 | 15 | +37.2* [+28.5, +46.1] | 33605 | 0.174 | 27.2 |
| B | sage,k=est | est | 59.7 | 15 | +37.9* [+30.0, +46.5] | 28057 | 0.142 | 12.0 |
| B | spirl,horizon=max | - | 95.9 | 15 | +1.7 [-1.9, +4.9] | 42020 | 0.245 | 11.3 |
| B | vq,horizon=max,select=mean | - | 94.4 | 15 | +3.2 [-0.5, +7.2] | 42020 | 0.239 | 7.9 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 94.8 | 15 | +2.8 [-0.5, +6.4] | 0 | 0.007 | 15.4 |
| | *model-free references (no planning)* | | | | | | | |
| C | hiql | - | 94.3 | 15 | +3.3 [-0.1, +6.7] | 0 | 0.001 | - |

NN distance of real observed latents (reference): 11.0

## stitch_off50_b100

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 52.8 | 5 | +43.9* [+35.5, +51.7] | 43927 | 0.236 | 27.0 |
| A | lewm | - | 17.6 | 5 | +79.1* [+68.7, +86.9] | 45000 | 0.251 | 54.3 |
| B | icsp | k+budget | 96.7 | 15 | - | 41563 | 0.234 | 7.6 |
| B | icsp,k=est,horizon=nominal | est | 93.2 | 15 | +3.5* [+0.4, +6.9] | 41958 | 0.241 | 7.5 |
| B | icsp,k=none,horizon=max | - | 91.6 | 15 | +5.1* [+0.7, +9.9] | 42020 | 0.242 | 7.5 |
| B | leflow | - | 60.5 | 15 | +36.1* [+28.1, +44.0] | 45000 | 0.396 | 21.3 |
| B | leflow_rel | - | 34.4 | 5 | +62.3* [+51.3, +71.7] | 320 | 0.009 | 24.9 |
| B | sage | k | 70.4 | 15 | +26.3* [+18.9, +33.9] | 45000 | 0.224 | 25.1 |
| B | sage,k=est | est | 59.9 | 15 | +36.8* [+27.7, +45.3] | 28704 | 0.140 | 11.5 |
| B | spirl,horizon=max | - | 94.5 | 15 | +2.1 [-1.6, +5.5] | 42020 | 0.240 | 10.1 |
| B | vq,horizon=max,select=mean | - | 78.8 | 15 | +17.9* [+11.5, +24.3] | 42020 | 0.398 | 8.0 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 91.6 | 15 | +5.1* [+0.5, +9.5] | 0 | 0.006 | 15.7 |
| | *model-free references (no planning)* | | | | | | | |
| C | hiql | - | 94.0 | 15 | +2.7 [-1.1, +6.5] | 0 | 0.001 | - |

NN distance of real observed latents (reference): 9.3

## Reproduction of the published held-out table (seeds 47-51)

| method | offset | published | this run (mean over train seeds) | train seeds |
|---|---|---|---|---|
| icsp | 25 | 99.2 | 99.5 | 3 |
| icsp | 50 | 97.6 | 97.6 | 3 |
| icsp | 100 | 99.6 | 99.1 | 3 |
| lewm | 25 | 67.6 | 68.0 | 1 |
| lewm | 50 | 49.6 | 50.8 | 1 |
| lewm | 100 | 63.2 | 63.2 | 1 |
| gcbc_seeded | 25 | 85.6 | 83.5 | 3 |
| gcbc_seeded | 50 | 62.0 | 60.7 | 3 |
| gcbc_seeded | 100 | 78.8 | 79.3 | 3 |
| gcbc_warm | 25 | 86.0 | 82.4 | 3 |
| gcbc_warm | 50 | 67.2 | 63.5 | 3 |
| gcbc_warm | 100 | 79.2 | 80.9 | 3 |
| gcbc | 25 | 67.5 | 66.9 | 3 |
| gcbc | 50 | 57.3 | 56.3 | 3 |
| gcbc | 100 | 83.6 | 85.1 | 3 |

## Tuning on design seeds 42, 43 (offset 50, train seed 0)

| method | config | success |
|---|---|---|
| cem | cost_min_horizon_deadline_var_scale_0.5_topk_15 | 61.0 |
| cem | cost_min_horizon_deadline_var_scale_0.5_topk_30 | 61.0 |
| cem | cost_min_horizon_deadline_var_scale_1.0_topk_15 | 58.0 |
| cem | cost_min_horizon_deadline_var_scale_1.0_topk_30 | 63.0 |
| cem | cost_min_horizon_deadline_var_scale_2.0_topk_15 | 51.0 |
| cem | cost_min_horizon_deadline_var_scale_2.0_topk_30 | 56.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_0.5_topk_15 | 76.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_0.5_topk_30 | 76.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_1.0_topk_15 | 76.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_1.0_topk_30 | 76.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_2.0_topk_15 | 76.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_2.0_topk_30 | 76.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_0.1 | 62.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_0.3 | 62.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_1.0 | 63.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_10.0 | 69.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_3.0 | 68.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_30.0 | 66.0 |
| gcbc | bc_kmax_100 | 61.0 |
| gcbc | bc_kmax_200 | 51.0 |
| gcbc | bc_kmax_50 | 69.0 |
| gcbc | use_k_bc_kmax_100 | 73.0 |
| gcbc | use_k_bc_kmax_200 | 51.0 |
| gcbc | use_k_bc_kmax_50 | 97.0 |
| gcbc_seeded | n_pi_24_pi_noise_0.1 | 68.0 |
| gcbc_seeded | n_pi_24_pi_noise_0.3 | 65.0 |
| gcbc_seeded | n_pi_24_pi_noise_0.6 | 66.0 |
| gcbc_seeded | n_pi_96_pi_noise_0.1 | 69.0 |
| gcbc_seeded | n_pi_96_pi_noise_0.3 | 69.0 |
| gcbc_seeded | n_pi_96_pi_noise_0.6 | 70.0 |
| gcbc_warm | var_scale_0.25_topk_15 | 75.0 |
| gcbc_warm | var_scale_0.25_topk_30 | 74.0 |
| gcbc_warm | var_scale_0.5_topk_15 | 75.0 |
| gcbc_warm | var_scale_0.5_topk_30 | 73.0 |
| gcbc_warm | var_scale_1.0_topk_15 | 71.0 |
| gcbc_warm | var_scale_1.0_topk_30 | 74.0 |
| hiql | alpha_1.0_tau_0.7 | 100.0 |
| hiql | alpha_1.0_tau_0.9 | 96.0 |
| hiql | alpha_10.0_tau_0.7 | 96.0 |
| hiql | alpha_10.0_tau_0.9 | 96.0 |
| hiql | alpha_3.0_tau_0.7 | 97.0 |
| hiql | alpha_3.0_tau_0.9 | 98.0 |
| icem | cost_min_horizon_deadline_icem_beta_1.0_var_scale_0.5 | 67.0 |
| icem | cost_min_horizon_deadline_icem_beta_1.0_var_scale_1.0 | 58.0 |
| icem | cost_min_horizon_deadline_icem_beta_2.0_var_scale_0.5 | 66.0 |
| icem | cost_min_horizon_deadline_icem_beta_2.0_var_scale_1.0 | 55.0 |
| icem | cost_min_horizon_deadline_icem_beta_3.0_var_scale_0.5 | 65.0 |
| icem | cost_min_horizon_deadline_icem_beta_3.0_var_scale_1.0 | 55.0 |
| icsp | var_scale_0.5_topk_15 | 99.0 |
| icsp | var_scale_0.5_topk_30 | 100.0 |
| icsp | var_scale_1.0_topk_15 | 100.0 |
| icsp | var_scale_1.0_topk_30 | 100.0 |
| icsp | var_scale_2.0_topk_15 | 97.0 |
| icsp | var_scale_2.0_topk_30 | 99.0 |
| iql | alpha_1.0_tau_0.7 | 91.0 |
| iql | alpha_1.0_tau_0.9 | 87.0 |
| iql | alpha_10.0_tau_0.7 | 95.0 |
| iql | alpha_10.0_tau_0.9 | 99.0 |
| iql | alpha_3.0_tau_0.7 | 95.0 |
| iql | alpha_3.0_tau_0.9 | 93.0 |
| leflow | n_prop_1024_flow_kmax_150 | 77.0 |
| leflow | n_prop_1024_flow_kmax_25 | 67.0 |
| leflow | n_prop_64_flow_kmax_150 | 73.0 |
| leflow | n_prop_64_flow_kmax_25 | 67.0 |
| leflow | n_prop_9000_flow_kmax_150 | 79.0 |
| leflow | n_prop_9000_flow_kmax_25 | 75.0 |
| lewm | var_scale_0.5_topk_15 | 62.0 |
| lewm | var_scale_0.5_topk_30 | 65.0 |
| lewm | var_scale_1.0_topk_15 | 61.0 |
| lewm | var_scale_1.0_topk_30 | 62.0 |
| lewm | var_scale_2.0_topk_15 | 47.0 |
| lewm | var_scale_2.0_topk_30 | 52.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.03_mppi_sigma_0.5 | 50.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.03_mppi_sigma_1.0 | 46.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.1_mppi_sigma_0.5 | 63.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.1_mppi_sigma_1.0 | 58.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.3_mppi_sigma_0.5 | 60.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.3_mppi_sigma_1.0 | 67.0 |
| prior_bon | bon_n_10 | 84.0 |
| prior_bon | bon_n_100 | 78.0 |
| prior_bon | bon_n_1000 | 77.0 |
| retrieval | ret_m_1024 | 84.0 |
| retrieval | ret_m_16 | 78.0 |
| retrieval | ret_m_256 | 81.0 |
| retrieval | ret_m_4096 | 83.0 |
| retrieval | ret_m_64 | 84.0 |
| sage | topk_15 | 78.0 |
| sage | topk_30 | 80.0 |
| skimo | cost_last_skimo_h_2 | 76.0 |
| skimo | cost_last_skimo_h_4 | 74.0 |
| skimo | cost_min_skimo_h_2 | 96.0 |
| skimo | cost_min_skimo_h_4 | 97.0 |
| spirl | var_scale_0.5_topk_15 | 94.0 |
| spirl | var_scale_0.5_topk_30 | 92.0 |
| spirl | var_scale_1.0_topk_15 | 96.0 |
| spirl | var_scale_1.0_topk_30 | 95.0 |
| spirl | var_scale_2.0_topk_15 | 95.0 |
| spirl | var_scale_2.0_topk_30 | 81.0 |
| vq | vq_smooth_0.3_select_best | 97.0 |
| vq | vq_smooth_0.3_select_mean | 96.0 |
| vq | vq_smooth_0.5_select_best | 96.0 |
| vq | vq_smooth_0.5_select_mean | 95.0 |
| vq | vq_smooth_0.8_select_best | 97.0 |
| vq | vq_smooth_0.8_select_mean | 98.0 |
