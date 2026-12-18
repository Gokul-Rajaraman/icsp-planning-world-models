# pusht

Success in %, mean over train seeds x eval seeds x episodes. `icsp − method` is the difference in success points with a hierarchical paired bootstrap 95% CI (positive: the reference is ahead; * = CI excludes 0). Blocks and wall-clock are per env replan. k info: what the method knows about the time to goal (k = oracle steps-to-go; budget = a horizon derived from the episode budget, which is 2k in the standard protocol; est = regressed from the two latents; - = nothing). NN dist = mean squared distance from planned latents to the nearest bank latent.

## Headline: ICSP variants vs the best baseline in each setting

Best baselines are picked on these same eval seeds (an optimistic choice for the baselines).

| setting | ICSP variant | k info | success | best planner baseline (A+B) | Δ [95% CI] | best k-free planner baseline | Δ [95% CI] | best model-free (C) | Δ [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| cross_off100_b200 | ICSP (oracle k) | k+budget | 44.3 | spirl,horizon=max (26.3) | +18.0* [+11.7, +24.5] | spirl,horizon=max (26.3) | +18.0* [+11.7, +24.5] | hiql (5.1) | +39.2* [+31.9, +46.3] |
| cross_off100_b200 | ICSP, no k, fixed horizon | - | 40.8 | spirl,horizon=max (26.3) | +14.5* [+8.5, +20.7] | spirl,horizon=max (26.3) | +14.5* [+8.5, +20.7] | hiql (5.1) | +35.7* [+28.7, +43.6] |
| cross_off100_b200 | ICSP, estimated k | est | 33.1 | spirl,horizon=max (26.3) | +6.8 [-0.0, +14.3] | spirl,horizon=max (26.3) | +6.8 [-0.0, +14.3] | hiql (5.1) | +28.0* [+21.6, +34.5] |
| cross_off50_b100 | ICSP (oracle k) | k+budget | 41.3 | cem_bank,cost=min,horizon=deadline (21.2) | +20.1* [+12.0, +27.6] | spirl,horizon=max (19.2) | +22.1* [+14.1, +30.1] | hiql (6.0) | +35.3* [+27.6, +43.9] |
| cross_off50_b100 | ICSP, no k, fixed horizon | - | 26.8 | cem_bank,cost=min,horizon=deadline (21.2) | +5.6 [-2.0, +12.9] | spirl,horizon=max (19.2) | +7.6* [+1.2, +14.3] | hiql (6.0) | +20.8* [+14.3, +28.3] |
| cross_off50_b100 | ICSP, estimated k | est | 31.7 | cem_bank,cost=min,horizon=deadline (21.2) | +10.5* [+0.9, +20.5] | spirl,horizon=max (19.2) | +12.5* [+4.3, +22.0] | hiql (6.0) | +25.7* [+15.2, +37.2] |
| perturb_off100_b200 | ICSP (oracle k) | k+budget | 69.6 | spirl,horizon=max (40.5) | +29.1* [+21.3, +36.5] | spirl,horizon=max (40.5) | +29.1* [+21.3, +36.5] | hiql (20.5) | +49.1* [+41.1, +56.7] |
| perturb_off100_b200 | ICSP, no k, fixed horizon | - | 60.4 | spirl,horizon=max (40.5) | +19.9* [+11.9, +28.7] | spirl,horizon=max (40.5) | +19.9* [+11.9, +28.7] | hiql (20.5) | +39.9* [+32.0, +48.1] |
| perturb_off100_b200 | ICSP, estimated k | est | 58.7 | spirl,horizon=max (40.5) | +18.1* [+10.5, +25.5] | spirl,horizon=max (40.5) | +18.1* [+10.5, +25.5] | hiql (20.5) | +38.1* [+30.5, +45.6] |
| perturb_off50_b100 | ICSP (oracle k) | k+budget | 55.2 | cem_bank,cost=min,horizon=deadline (40.4) | +14.8* [+3.5, +25.7] | spirl,horizon=max (35.5) | +19.7* [+11.6, +27.9] | hiql (16.4) | +38.8* [+31.2, +46.5] |
| perturb_off50_b100 | ICSP, no k, fixed horizon | - | 33.7 | cem_bank,cost=min,horizon=deadline (40.4) | -6.7 [-18.8, +5.5] | spirl,horizon=max (35.5) | -1.7 [-9.5, +6.7] | hiql (16.4) | +17.3* [+8.7, +26.3] |
| perturb_off50_b100 | ICSP, estimated k | est | 49.5 | cem_bank,cost=min,horizon=deadline (40.4) | +9.1 [-1.1, +19.1] | spirl,horizon=max (35.5) | +14.0* [+6.3, +22.0] | hiql (16.4) | +33.1* [+25.7, +41.1] |
| standard_off100_b200 | ICSP (oracle k) | k+budget | 75.6 | spirl (56.3) | +19.3* [+12.3, +26.4] | spirl (56.3) | +19.3* [+12.3, +26.4] | hiql (31.9) | +43.7* [+35.5, +51.7] |
| standard_off100_b200 | ICSP, no k, fixed horizon | - | 69.2 | spirl (56.3) | +12.9* [+4.3, +21.5] | spirl (56.3) | +12.9* [+4.3, +21.5] | hiql (31.9) | +37.3* [+29.3, +45.2] |
| standard_off100_b200 | ICSP, estimated k | est | 68.1 | spirl (56.3) | +11.9* [+5.3, +18.7] | spirl (56.3) | +11.9* [+5.3, +18.7] | hiql (31.9) | +36.3* [+28.8, +43.1] |
| standard_off100_b200 | ICSP, no k (deadline horizon) | budget | 76.9 | spirl (56.3) | +20.7* [+13.7, +27.7] | spirl (56.3) | +20.7* [+13.7, +27.7] | hiql (31.9) | +45.1* [+37.2, +53.1] |
| standard_off150_b300 | ICSP (oracle k) | k+budget | 62.5 | sage,k=est (41.7) | +20.8* [+11.9, +29.6] | spirl,horizon=max (36.5) | +26.0* [+16.8, +34.7] | hiql (22.8) | +39.7* [+30.3, +48.4] |
| standard_off150_b300 | ICSP, no k, fixed horizon | - | 61.2 | sage,k=est (41.7) | +19.5* [+11.5, +27.2] | spirl,horizon=max (36.5) | +24.7* [+17.6, +32.4] | hiql (22.8) | +38.4* [+30.8, +46.3] |
| standard_off150_b300 | ICSP, estimated k | est | 55.7 | sage,k=est (41.7) | +14.0* [+6.1, +21.6] | spirl,horizon=max (36.5) | +19.2* [+11.5, +26.8] | hiql (22.8) | +32.9* [+23.3, +41.6] |
| standard_off25_b200 | ICSP, estimated k | est | 94.1 | leflow_rel (96.8) | -2.7 [-6.8, +1.5] | leflow_rel (96.8) | -2.7 [-6.8, +1.5] | hiql (64.8) | +29.3* [+21.3, +37.2] |
| standard_off25_b200 | ICSP, no k (deadline horizon) | - | 94.9 | leflow_rel (96.8) | -1.9 [-5.2, +2.3] | leflow_rel (96.8) | -1.9 [-5.2, +2.3] | hiql (64.8) | +30.1* [+22.4, +37.7] |
| standard_off25_b50 | ICSP (oracle k) | k+budget | 90.5 | leflow_rel (96.4) | -5.9* [-11.2, -0.9] | leflow_rel (96.4) | -5.9* [-11.2, -0.9] | hiql (62.7) | +27.9* [+18.0, +37.6] |
| standard_off25_b50 | ICSP, no k, fixed horizon | - | 85.3 | leflow_rel (96.4) | -11.1* [-15.9, -6.4] | leflow_rel (96.4) | -11.1* [-15.9, -6.4] | hiql (62.7) | +22.7* [+13.7, +31.5] |
| standard_off25_b50 | ICSP, estimated k | est | 90.1 | leflow_rel (96.4) | -6.3* [-10.5, -1.6] | leflow_rel (96.4) | -6.3* [-10.5, -1.6] | hiql (62.7) | +27.5* [+19.1, +36.0] |
| standard_off50_b100 | ICSP (oracle k) | k+budget | 77.7 | spirl (78.1) | -0.4 [-7.3, +6.4] | spirl,horizon=max (69.9) | +7.9* [+0.5, +15.2] | hiql (42.4) | +35.3* [+28.0, +43.3] |
| standard_off50_b100 | ICSP, no k, fixed horizon | - | 68.7 | spirl (78.1) | -9.5* [-16.7, -2.7] | spirl,horizon=max (69.9) | -1.2 [-9.1, +6.8] | hiql (42.4) | +26.3* [+18.8, +33.9] |
| standard_off50_b100 | ICSP, estimated k | est | 77.7 | spirl (78.1) | -0.4 [-6.9, +6.5] | spirl,horizon=max (69.9) | +7.9 [-0.0, +16.0] | hiql (42.4) | +35.3* [+27.6, +43.3] |
| standard_off50_b100 | ICSP, no k (deadline horizon) | budget | 77.1 | spirl (78.1) | -1.1 [-7.7, +5.5] | spirl,horizon=max (69.9) | +7.2 [-0.9, +14.5] | hiql (42.4) | +34.7* [+27.9, +41.9] |
| standard_off50_b200 | ICSP, estimated k | est | 83.6 | spirl (81.7) | +1.9 [-6.0, +9.6] | spirl (81.7) | +1.9 [-6.0, +9.6] | hiql (42.4) | +41.2* [+32.4, +50.5] |
| standard_off50_b200 | ICSP, no k (deadline horizon) | - | 83.5 | spirl (81.7) | +1.7 [-3.3, +6.9] | spirl (81.7) | +1.7 [-3.3, +6.9] | hiql (42.4) | +41.1* [+33.6, +48.1] |
| stitch_off100_b200 | ICSP (oracle k) | k+budget | 52.4 | spirl,horizon=max (35.9) | +16.5* [+9.5, +23.6] | spirl,horizon=max (35.9) | +16.5* [+9.5, +23.6] | hiql (9.7) | +42.7* [+34.8, +50.5] |
| stitch_off100_b200 | ICSP, no k, fixed horizon | - | 48.1 | spirl,horizon=max (35.9) | +12.3* [+4.8, +19.3] | spirl,horizon=max (35.9) | +12.3* [+4.8, +19.3] | hiql (9.7) | +38.4* [+31.1, +45.6] |
| stitch_off100_b200 | ICSP, estimated k | est | 35.9 | spirl,horizon=max (35.9) | +0.0 [-7.3, +7.2] | spirl,horizon=max (35.9) | +0.0 [-7.3, +7.2] | hiql (9.7) | +26.1* [+17.6, +34.9] |
| stitch_off50_b100 | ICSP (oracle k) | k+budget | 61.1 | cem_bank,cost=min,horizon=deadline (34.0) | +27.1* [+18.8, +35.3] | spirl,horizon=max (32.7) | +28.4* [+21.9, +35.7] | hiql (12.3) | +48.8* [+41.7, +56.5] |
| stitch_off50_b100 | ICSP, no k, fixed horizon | - | 40.8 | cem_bank,cost=min,horizon=deadline (34.0) | +6.8 [-3.1, +16.9] | spirl,horizon=max (32.7) | +8.1* [+1.6, +15.2] | hiql (12.3) | +28.5* [+20.9, +36.3] |
| stitch_off50_b100 | ICSP, estimated k | est | 46.3 | cem_bank,cost=min,horizon=deadline (34.0) | +12.3* [+3.9, +20.8] | spirl,horizon=max (32.7) | +13.6* [+6.5, +20.9] | hiql (12.3) | +34.0* [+27.3, +41.1] |

## ICSP vs SAGE, LeFlow and SkiMo

Cells: neighbour success, then ICSP variant − neighbour [95% CI]. SAGE uses the oracle remaining offset unless marked k=est; LeFlow and SkiMo use no k; leflow_rel is the authors' checkpoint; SkiMo plans with its own learned skill dynamics.

**cross_off100_b200**

| ICSP variant | success | sage (17.5) | sage,k=est (21.5) | leflow (10.8) | leflow_rel (8.0) | skimo,cost=min (2.3) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 44.3 | +26.8* [+18.9, +34.7] | +22.8* [+15.5, +30.1] | +33.5* [+26.4, +40.5] | +36.3* [+28.8, +44.1] | +42.0* [+34.5, +49.2] |
| ICSP, no k, fixed horizon | 40.8 | +23.3* [+16.1, +30.9] | +19.3* [+12.1, +26.8] | +30.0* [+23.3, +36.7] | +32.8* [+24.9, +40.3] | +38.5* [+31.1, +46.3] |
| ICSP, estimated k | 33.1 | +15.6* [+8.8, +22.3] | +11.6* [+4.7, +18.7] | +22.3* [+17.3, +27.3] | +25.1* [+19.5, +30.9] | +30.8* [+25.1, +36.8] |

**cross_off50_b100**

| ICSP variant | success | sage (15.2) | sage,k=est (12.8) | leflow (11.2) | leflow_rel (14.8) | skimo,cost=min (2.3) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 41.3 | +26.1* [+18.1, +34.5] | +28.5* [+20.7, +36.3] | +30.1* [+22.5, +38.3] | +26.5* [+18.8, +34.1] | +39.1* [+31.6, +47.3] |
| ICSP, no k, fixed horizon | 26.8 | +11.6* [+4.7, +19.1] | +14.0* [+7.3, +20.7] | +15.6* [+9.3, +22.1] | +12.0* [+3.7, +19.9] | +24.5* [+17.9, +31.6] |
| ICSP, estimated k | 31.7 | +16.5* [+7.6, +27.1] | +18.9* [+9.6, +28.8] | +20.5* [+11.5, +30.4] | +16.9* [+6.0, +28.7] | +29.5* [+18.9, +40.4] |

**perturb_off100_b200**

| ICSP variant | success | sage (26.7) | sage,k=est (35.2) | leflow (12.8) | leflow_rel (13.2) | skimo,cost=min (6.3) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 69.6 | +42.9* [+34.8, +50.3] | +34.4* [+26.3, +42.1] | +56.8* [+48.4, +64.3] | +56.4* [+46.9, +64.7] | +63.3* [+55.9, +69.9] |
| ICSP, no k, fixed horizon | 60.4 | +33.7* [+24.8, +42.4] | +25.2* [+16.4, +33.3] | +47.6* [+40.4, +55.3] | +47.2* [+39.7, +54.1] | +54.1* [+46.9, +61.2] |
| ICSP, estimated k | 58.7 | +32.0* [+23.9, +39.7] | +23.5* [+15.5, +30.7] | +45.9* [+38.0, +53.2] | +45.5* [+37.2, +53.2] | +52.4* [+44.9, +59.3] |

**perturb_off50_b100**

| ICSP variant | success | sage (34.4) | sage,k=est (35.6) | leflow (26.1) | leflow_rel (29.6) | skimo,cost=min (7.5) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 55.2 | +20.8* [+13.1, +28.3] | +19.6* [+11.1, +27.5] | +29.1* [+21.2, +36.3] | +25.6* [+16.0, +35.1] | +47.7* [+40.8, +54.4] |
| ICSP, no k, fixed horizon | 33.7 | -0.7 [-9.6, +7.7] | -1.9 [-10.4, +7.6] | +7.6 [-0.0, +16.4] | +4.1 [-5.5, +15.1] | +26.3* [+18.8, +34.3] |
| ICSP, estimated k | 49.5 | +15.1* [+7.2, +22.7] | +13.9* [+6.1, +21.6] | +23.3* [+16.4, +30.5] | +19.9* [+10.9, +28.8] | +42.0* [+35.3, +48.8] |

**standard_off100_b200**

| ICSP variant | success | sage (42.7) | sage,k=est (50.7) | leflow (18.1) | leflow_rel (16.0) | skimo,cost=min (12.9) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 75.6 | +32.9* [+24.4, +41.7] | +24.9* [+16.3, +33.1] | +57.5* [+49.1, +67.2] | +59.6* [+53.2, +66.4] | +62.7* [+55.1, +70.1] |
| ICSP, no k, fixed horizon | 69.2 | +26.5* [+18.9, +34.0] | +18.5* [+9.7, +27.2] | +51.1* [+42.8, +59.2] | +53.2* [+46.5, +60.1] | +56.3* [+48.1, +64.3] |
| ICSP, estimated k | 68.1 | +25.5* [+17.6, +33.2] | +17.5* [+9.1, +25.3] | +50.0* [+41.6, +58.8] | +52.1* [+45.3, +59.1] | +55.2* [+48.9, +61.3] |
| ICSP, no k (deadline horizon) | 76.9 | +34.3* [+26.5, +43.1] | +26.3* [+18.0, +34.0] | +58.8* [+49.6, +68.3] | +60.9* [+54.4, +67.5] | +64.0* [+56.8, +71.2] |

**standard_off150_b300**

| ICSP variant | success | sage (28.1) | sage,k=est (41.7) | leflow (12.4) | leflow_rel (9.2) | skimo,cost=min (7.2) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 62.5 | +34.4* [+26.1, +42.3] | +20.8* [+11.9, +29.6] | +50.1* [+42.1, +58.3] | +53.3* [+45.3, +60.8] | +55.3* [+47.5, +63.1] |
| ICSP, no k, fixed horizon | 61.2 | +33.1* [+25.5, +40.3] | +19.5* [+11.5, +27.2] | +48.8* [+41.9, +55.6] | +52.0* [+44.8, +58.9] | +54.0* [+47.2, +60.7] |
| ICSP, estimated k | 55.7 | +27.6* [+19.3, +34.8] | +14.0* [+6.1, +21.6] | +43.3* [+36.3, +50.8] | +46.5* [+39.1, +54.0] | +48.5* [+41.1, +55.1] |

**standard_off25_b200**

| ICSP variant | success | sage,k=est (88.9) | leflow (80.5) | leflow_rel (96.8) | skimo,cost=min (48.1) |
|---|---|---|---|---|---|
| ICSP, estimated k | 94.1 | +5.2* [+0.7, +9.9] | +13.6* [+8.1, +19.3] | -2.7 [-6.8, +1.5] | +46.0* [+37.9, +54.3] |
| ICSP, no k (deadline horizon) | 94.9 | +6.0* [+2.1, +10.1] | +14.4* [+8.7, +20.1] | -1.9 [-5.2, +2.3] | +46.8* [+39.5, +54.7] |

**standard_off25_b50**

| ICSP variant | success | sage (89.1) | sage,k=est (83.6) | leflow (73.6) | leflow_rel (96.4) | skimo,cost=min (41.7) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 90.5 | +1.5 [-4.8, +7.5] | +6.9* [+0.4, +13.5] | +16.9* [+10.0, +23.9] | -5.9* [-11.2, -0.9] | +48.8* [+40.7, +56.9] |
| ICSP, no k, fixed horizon | 85.3 | -3.7 [-9.3, +1.7] | +1.7 [-3.3, +7.1] | +11.7* [+5.6, +17.7] | -11.1* [-15.9, -6.4] | +43.6* [+35.9, +51.3] |
| ICSP, estimated k | 90.1 | +1.1 [-3.9, +6.1] | +6.5* [+0.8, +12.9] | +16.5* [+10.4, +23.2] | -6.3* [-10.5, -1.6] | +48.4* [+40.3, +56.1] |

**standard_off50_b100**

| ICSP variant | success | sage (62.5) | sage,k=est (63.6) | leflow (45.9) | leflow_rel (56.0) | skimo,cost=min (26.4) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 77.7 | +15.2* [+6.0, +24.3] | +14.1* [+5.7, +22.9] | +31.9* [+23.6, +40.4] | +21.7* [+12.4, +31.5] | +51.3* [+44.3, +58.4] |
| ICSP, no k, fixed horizon | 68.7 | +6.1 [-2.7, +15.1] | +5.1 [-2.9, +13.2] | +22.8* [+13.2, +32.8] | +12.7* [+2.4, +24.1] | +42.3* [+34.8, +49.7] |
| ICSP, estimated k | 77.7 | +15.2* [+7.7, +23.1] | +14.1* [+6.5, +22.7] | +31.9* [+24.0, +40.3] | +21.7* [+12.3, +31.6] | +51.3* [+44.1, +58.5] |
| ICSP, no k (deadline horizon) | 77.1 | +14.5* [+7.2, +21.9] | +13.5* [+6.5, +20.4] | +31.2* [+23.3, +39.2] | +21.1* [+12.1, +30.8] | +50.7* [+43.7, +57.5] |

**standard_off50_b200**

| ICSP variant | success | sage,k=est (70.0) | leflow (51.9) | leflow_rel (58.0) | skimo,cost=min (30.0) |
|---|---|---|---|---|---|
| ICSP, estimated k | 83.6 | +13.6* [+5.7, +22.8] | +31.7* [+23.9, +39.9] | +25.6* [+15.2, +34.9] | +53.6* [+44.3, +62.7] |
| ICSP, no k (deadline horizon) | 83.5 | +13.5* [+6.9, +20.1] | +31.6* [+23.3, +40.1] | +25.5* [+17.3, +34.8] | +53.5* [+45.2, +61.3] |

**stitch_off100_b200**

| ICSP variant | success | sage (17.9) | sage,k=est (22.8) | leflow (14.8) | leflow_rel (11.2) | skimo,cost=min (3.5) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 52.4 | +34.5* [+26.9, +42.9] | +29.6* [+22.8, +36.8] | +37.6* [+30.5, +44.7] | +41.2* [+33.3, +49.5] | +48.9* [+42.0, +56.4] |
| ICSP, no k, fixed horizon | 48.1 | +30.3* [+23.2, +37.5] | +25.3* [+18.3, +32.4] | +33.3* [+25.5, +40.7] | +36.9* [+29.3, +44.8] | +44.7* [+37.9, +51.2] |
| ICSP, estimated k | 35.9 | +18.0* [+10.1, +27.3] | +13.1* [+5.3, +20.9] | +21.1* [+12.4, +28.9] | +24.7* [+16.7, +33.3] | +32.4* [+24.7, +40.8] |

**stitch_off50_b100**

| ICSP variant | success | sage (23.5) | sage,k=est (22.8) | leflow (13.7) | leflow_rel (21.2) | skimo,cost=min (4.1) |
|---|---|---|---|---|---|---|
| ICSP (oracle k) | 61.1 | +37.6* [+30.4, +44.8] | +38.3* [+30.7, +46.3] | +47.3* [+39.5, +55.2] | +39.9* [+30.8, +49.2] | +56.9* [+49.9, +64.4] |
| ICSP, no k, fixed horizon | 40.8 | +17.3* [+10.0, +24.5] | +18.0* [+10.0, +25.9] | +27.1* [+19.9, +34.7] | +19.6* [+11.3, +27.7] | +36.7* [+30.1, +43.6] |
| ICSP, estimated k | 46.3 | +22.8* [+15.6, +30.9] | +23.5* [+16.3, +31.1] | +32.5* [+24.0, +41.1] | +25.1* [+15.2, +35.6] | +42.1* [+35.3, +49.1] |

## cross_off100_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 25.2 | 5 | +19.1* [+12.0, +26.3] | 43022 | 0.228 | 37.4 |
| A | lewm | - | 3.2 | 5 | +41.1* [+33.1, +48.7] | 45000 | 0.243 | 41.3 |
| B | icsp | k+budget | 44.3 | 15 | - | 41993 | 0.268 | 36.0 |
| B | icsp,k=est,horizon=nominal | est | 33.1 | 15 | +11.2* [+4.0, +18.3] | 41930 | 0.269 | 37.8 |
| B | icsp,k=none,horizon=max | - | 40.8 | 15 | +3.5 [-2.8, +9.2] | 42020 | 0.245 | 35.1 |
| B | leflow | - | 10.8 | 15 | +33.5* [+26.4, +40.5] | 45000 | 0.279 | 33.3 |
| B | leflow_rel | - | 8.0 | 5 | +36.3* [+28.8, +44.1] | 320 | 0.008 | 34.9 |
| B | sage | k | 17.5 | 15 | +26.8* [+18.9, +34.7] | 35475 | 0.236 | 34.9 |
| B | sage,k=est | est | 21.5 | 15 | +22.8* [+15.5, +30.1] | 35838 | 0.229 | 34.9 |
| B | spirl,horizon=max | - | 26.3 | 15 | +18.0* [+11.7, +24.5] | 42020 | 0.238 | 31.4 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 2.3 | 15 | +42.0* [+34.5, +49.2] | 0 | 0.006 | 34.2 |
| | *model-free references (no planning)* | | | | | | | |
| C | hiql | - | 5.1 | 15 | +39.2* [+31.9, +46.3] | 0 | 0.000 | - |

NN distance of real observed latents (reference): 33.4

## cross_off50_b100

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 21.2 | 5 | +20.1* [+12.0, +27.6] | 44214 | 0.231 | 36.8 |
| A | lewm | - | 9.6 | 5 | +31.7* [+22.8, +39.9] | 45000 | 0.247 | 42.1 |
| B | icsp | k+budget | 41.3 | 15 | - | 41956 | 0.263 | 34.7 |
| B | icsp,k=est,horizon=nominal | est | 31.7 | 15 | +9.6 [-0.5, +19.9] | 42069 | 0.234 | 36.1 |
| B | icsp,k=none,horizon=max | - | 26.8 | 15 | +14.5* [+8.7, +21.2] | 42020 | 0.310 | 32.6 |
| B | leflow | - | 11.2 | 15 | +30.1* [+22.5, +38.3] | 45000 | 0.282 | 33.2 |
| B | leflow_rel | - | 14.8 | 5 | +26.5* [+18.8, +34.1] | 320 | 0.008 | 33.7 |
| B | sage | k | 15.2 | 15 | +26.1* [+18.1, +34.5] | 45000 | 0.222 | 37.4 |
| B | sage,k=est | est | 12.8 | 15 | +28.5* [+20.7, +36.3] | 37325 | 0.249 | 34.7 |
| B | spirl,horizon=max | - | 19.2 | 15 | +22.1* [+14.1, +30.1] | 42020 | 0.238 | 29.0 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 2.3 | 15 | +39.1* [+31.6, +47.3] | 0 | 0.006 | 35.0 |
| | *model-free references (no planning)* | | | | | | | |
| C | hiql | - | 6.0 | 15 | +35.3* [+27.6, +43.9] | 0 | 0.000 | - |

NN distance of real observed latents (reference): 30.8

## perturb_off100_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 37.2 | 5 | +32.4* [+20.5, +43.5] | 42928 | 0.242 | 33.9 |
| A | lewm | - | 8.4 | 5 | +61.2* [+52.7, +68.9] | 45000 | 0.255 | 43.4 |
| B | icsp | k+budget | 69.6 | 15 | - | 41954 | 0.237 | 26.7 |
| B | icsp,k=est,horizon=nominal | est | 58.7 | 15 | +10.9* [+4.3, +17.7] | 41912 | 0.238 | 29.9 |
| B | icsp,k=none,horizon=max | - | 60.4 | 15 | +9.2* [+1.1, +16.7] | 42020 | 0.241 | 25.7 |
| B | leflow | - | 12.8 | 15 | +56.8* [+48.4, +64.3] | 45000 | 0.364 | 31.4 |
| B | leflow_rel | - | 13.2 | 5 | +56.4* [+46.9, +64.7] | 320 | 0.008 | 33.9 |
| B | sage | k | 26.7 | 15 | +42.9* [+34.8, +50.3] | 35094 | 0.169 | 31.6 |
| B | sage,k=est | est | 35.2 | 15 | +34.4* [+26.3, +42.1] | 34267 | 0.174 | 30.2 |
| B | spirl,horizon=max | - | 40.5 | 15 | +29.1* [+21.3, +36.5] | 42020 | 0.238 | 26.4 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 6.3 | 15 | +63.3* [+55.9, +69.9] | 0 | 0.006 | 33.1 |
| | *model-free references (no planning)* | | | | | | | |
| C | hiql | - | 20.5 | 15 | +49.1* [+41.1, +56.7] | 0 | 0.000 | - |

NN distance of real observed latents (reference): 30.3

## perturb_off50_b100

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 40.4 | 5 | +14.8* [+3.5, +25.7] | 44150 | 0.235 | 29.4 |
| A | lewm | - | 21.6 | 5 | +33.6* [+25.6, +40.8] | 45000 | 0.249 | 35.8 |
| B | icsp | k+budget | 55.2 | 15 | - | 41923 | 0.231 | 27.3 |
| B | icsp,k=est,horizon=nominal | est | 49.5 | 15 | +5.7 [-0.9, +12.4] | 42313 | 0.236 | 28.2 |
| B | icsp,k=none,horizon=max | - | 33.7 | 15 | +21.5* [+12.7, +29.9] | 42020 | 0.239 | 26.3 |
| B | leflow | - | 26.1 | 15 | +29.1* [+21.2, +36.3] | 45000 | 0.506 | 29.9 |
| B | leflow_rel | - | 29.6 | 5 | +25.6* [+16.0, +35.1] | 320 | 0.008 | 29.5 |
| B | sage | k | 34.4 | 15 | +20.8* [+13.1, +28.3] | 45000 | 0.227 | 30.6 |
| B | sage,k=est | est | 35.6 | 15 | +19.6* [+11.1, +27.5] | 38980 | 0.204 | 30.1 |
| B | spirl,horizon=max | - | 35.5 | 15 | +19.7* [+11.6, +27.9] | 42020 | 0.240 | 24.4 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 7.5 | 15 | +47.7* [+40.8, +54.4] | 0 | 0.006 | 32.7 |
| | *model-free references (no planning)* | | | | | | | |
| C | hiql | - | 16.4 | 15 | +38.8* [+31.2, +46.5] | 0 | 0.000 | - |

NN distance of real observed latents (reference): 29.3

## standard_off100_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem,cost=last,horizon=deadline | budget | 10.0 | 5 | +65.6* [+57.2, +74.7] | 43117 | 0.227 | 42.6 |
| A | cem,cost=last,horizon=short | - | 10.4 | 5 | +65.2* [+57.9, +72.7] | 45000 | 0.224 | 43.2 |
| A | cem,cost=min,horizon=deadline | budget | 18.0 | 5 | +57.6* [+48.9, +66.7] | 43054 | 0.238 | 39.8 |
| A | cem,cost=min,horizon=max | - | 15.2 | 5 | +60.4* [+52.4, +68.7] | 42000 | 0.230 | 37.4 |
| A | cem,cost=min,horizon=short | - | 12.4 | 5 | +63.2* [+54.0, +72.4] | 45000 | 0.226 | 46.2 |
| A | cem_bank,cost=last,horizon=deadline | budget | 32.8 | 5 | +42.8* [+35.2, +50.1] | 43035 | 0.232 | 32.9 |
| A | cem_bank,cost=last,horizon=short | - | 20.0 | 5 | +55.6* [+45.5, +65.6] | 45000 | 0.228 | 39.8 |
| A | cem_bank,cost=min,horizon=deadline | budget | 49.2 | 5 | +26.4* [+18.5, +34.4] | 42841 | 0.228 | 31.8 |
| A | cem_bank,cost=min,horizon=short | - | 20.4 | 5 | +55.2* [+44.8, +66.1] | 45000 | 0.229 | 43.6 |
| A | cem_manifold,cost=last,horizon=deadline | budget | 10.0 | 5 | +65.6* [+57.6, +74.5] | 43119 | 0.295 | 37.7 |
| A | cem_manifold,cost=last,horizon=short | - | 12.4 | 5 | +63.2* [+55.3, +71.6] | 45000 | 0.295 | 38.9 |
| A | cem_manifold,cost=min,horizon=deadline | budget | 16.8 | 5 | +58.8* [+49.2, +69.2] | 43055 | 0.306 | 32.5 |
| A | cem_manifold,cost=min,horizon=short | - | 13.2 | 5 | +62.4* [+54.5, +70.8] | 45000 | 0.296 | 37.0 |
| A | icem,cost=last,horizon=deadline | budget | 14.4 | 5 | +61.2* [+53.2, +70.0] | 44377 | 0.278 | 44.1 |
| A | icem,cost=last,horizon=short | - | 10.0 | 5 | +65.6* [+57.9, +74.3] | 44925 | 0.293 | 37.7 |
| A | icem,cost=min,horizon=deadline | budget | 16.4 | 5 | +59.2* [+51.7, +66.5] | 44363 | 0.278 | 43.0 |
| A | icem,cost=min,horizon=short | - | 10.0 | 5 | +65.6* [+56.8, +74.5] | 44925 | 0.295 | 43.2 |
| A | lewm | - | 10.8 | 5 | +64.8* [+56.8, +72.9] | 45000 | 0.527 | 43.2 |
| A | mppi,cost=last,horizon=deadline | budget | 12.0 | 5 | +63.6* [+53.3, +74.0] | 43123 | 0.227 | 40.3 |
| A | mppi,cost=last,horizon=short | - | 10.8 | 5 | +64.8* [+57.7, +72.0] | 45000 | 0.225 | 42.2 |
| A | mppi,cost=min,horizon=deadline | budget | 18.4 | 5 | +57.2* [+48.4, +66.4] | 43086 | 0.231 | 38.8 |
| A | mppi,cost=min,horizon=short | - | 10.4 | 5 | +65.2* [+58.0, +72.1] | 45000 | 0.224 | 45.2 |
| A | retrieval | - | 25.2 | 5 | +50.4* [+41.6, +59.2] | 0 | 0.001 | - |
| B | gcbc_seeded | - | 18.0 | 15 | +57.6* [+49.6, +66.1] | 45480 | 0.244 | 39.4 |
| B | gcbc_seeded,k | k | 17.9 | 15 | +57.7* [+48.4, +67.2] | 45480 | 0.365 | 39.4 |
| B | gcbc_warm | - | 20.7 | 15 | +54.9* [+46.4, +64.8] | 45005 | 0.249 | 36.2 |
| B | gcbc_warm,k | k | 22.3 | 15 | +53.3* [+44.1, +62.8] | 45005 | 0.376 | 36.1 |
| B | icsp | k+budget | 75.6 | 15 | - | 41981 | 0.241 | 26.7 |
| B | icsp,budget_frac=0.25 | k+budget | 52.3 | 15 | +23.3* [+16.1, +30.3] | 7116 | 0.045 | 22.8 |
| B | icsp,cost=last | k+budget | 58.5 | 15 | +17.1* [+10.1, +24.3] | 42003 | 0.232 | 26.1 |
| B | icsp,exec=open | k+budget | 75.6 | 15 | +0.0 [-5.6, +5.1] | 41974 | 0.233 | 25.9 |
| B | icsp,horizon=nominal | k | 69.3 | 15 | +6.3* [+0.5, +12.1] | 42354 | 0.232 | 31.0 |
| B | icsp,k=est | est+budget | 75.2 | 15 | +0.4 [-5.9, +6.3] | 41978 | 0.237 | 26.5 |
| B | icsp,k=est,horizon=nominal | est | 68.1 | 15 | +7.5* [+1.5, +13.2] | 42014 | 0.237 | 29.6 |
| B | icsp,k=none | budget | 76.9 | 15 | -1.3 [-7.1, +3.9] | 41977 | 0.375 | 26.5 |
| B | icsp,k=none,horizon=max | - | 69.2 | 15 | +6.4 [-0.0, +12.5] | 42020 | 0.242 | 25.8 |
| B | icsp,k=none,horizon=max,budget_frac=0.1 | - | 32.5 | 15 | +43.1* [+35.1, +51.6] | 6020 | 0.039 | 21.7 |
| B | icsp,k=none,horizon=max,budget_frac=0.25 | - | 32.5 | 15 | +43.1* [+34.9, +51.2] | 6020 | 0.039 | 21.7 |
| B | icsp,k_scale=0.5 | k*0.5+budget | 77.1 | 15 | -1.5 [-7.5, +4.4] | 41973 | 0.433 | 25.8 |
| B | icsp,k_scale=2.0 | k*2+budget | 74.1 | 15 | +1.5 [-4.8, +8.0] | 41980 | 0.247 | 26.5 |
| B | icsp,prior_mode=chunk | k+budget | 64.3 | 15 | +11.3* [+4.4, +18.1] | 41982 | 0.232 | 32.4 |
| B | icsp,samples=100 | k+budget | 69.6 | 15 | +6.0 [-0.4, +12.5] | 44006 | 0.287 | 29.9 |
| B | icsp,samples=1000 | k+budget | 60.4 | 15 | +15.2* [+8.3, +22.0] | 39006 | 0.208 | 22.9 |
| B | icsp,select=best | k+budget | 71.9 | 15 | +3.7 [-3.2, +10.8] | 41973 | 0.233 | 28.0 |
| B | icsp,select=shoot | k+budget | 63.2 | 15 | +12.4* [+6.1, +18.4] | 45000 | 0.440 | 26.5 |
| B | icsp,skill_len=3 | k+budget | 73.6 | 15 | +2.0 [-3.9, +8.1] | 41982 | 0.238 | 27.1 |
| B | icsp,skill_len=8 | k+budget | 75.2 | 15 | +0.4 [-6.1, +6.5] | 41972 | 0.235 | 24.8 |
| B | leflow | - | 18.1 | 15 | +57.5* [+49.1, +67.2] | 45000 | 0.279 | 32.6 |
| B | leflow_rel | - | 16.0 | 5 | +59.6* [+53.2, +66.4] | 320 | 0.008 | 33.8 |
| B | prior_bon | k | 1.5 | 15 | +74.1* [+67.1, +81.3] | 0 | 0.001 | - |
| B | prior_bon,k=none | - | 1.9 | 15 | +73.7* [+66.1, +81.5] | 0 | 0.001 | - |
| B | prior_mean | k | 2.8 | 15 | +72.8* [+65.3, +80.5] | 0 | 0.001 | - |
| B | prior_mean,k=none | - | 2.8 | 15 | +72.8* [+65.7, +80.1] | 0 | 0.001 | - |
| B | sage | k | 42.7 | 15 | +32.9* [+24.4, +41.7] | 34339 | 0.167 | 29.1 |
| B | sage,k=est | est | 50.7 | 15 | +24.9* [+16.3, +33.1] | 34481 | 0.230 | 28.5 |
| B | spirl | budget | 56.3 | 15 | +19.3* [+12.3, +26.4] | 41988 | 0.232 | 27.5 |
| B | spirl,horizon=max | - | 49.7 | 15 | +25.9* [+18.9, +33.2] | 42020 | 0.240 | 26.8 |
| B | vq,horizon=max,select=mean | - | 32.8 | 15 | +42.8* [+36.4, +49.5] | 42020 | 0.315 | 28.9 |
| B | vq,select=mean | budget | 34.1 | 15 | +41.5* [+34.8, +48.4] | 42001 | 0.303 | 28.5 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 12.9 | 15 | +62.7* [+55.1, +70.1] | 0 | 0.006 | 33.0 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 21.2 | 15 | +54.4* [+45.3, +64.1] | 1 | 0.000 | - |
| C | gcbc,k | k | 21.3 | 15 | +54.3* [+44.3, +64.8] | 1 | 0.001 | - |
| C | hiql | - | 31.9 | 15 | +43.7* [+35.5, +51.7] | 0 | 0.000 | - |
| C | iql | - | 20.8 | 15 | +54.8* [+47.5, +62.0] | 0 | 0.000 | - |

NN distance of real observed latents (reference): 30.6

## standard_off150_b300

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 30.8 | 5 | +31.7* [+21.6, +41.6] | 42655 | 0.231 | 36.5 |
| A | cem_bank,cost=min,horizon=max | - | 28.8 | 5 | +33.7* [+22.7, +44.9] | 42000 | 0.235 | 35.1 |
| A | lewm | - | 3.2 | 5 | +59.3* [+51.5, +66.8] | 45000 | 0.243 | 42.1 |
| B | gcbc_seeded | - | 10.0 | 15 | +52.5* [+44.1, +60.3] | 45480 | 0.309 | 40.0 |
| B | gcbc_warm | - | 14.1 | 15 | +48.4* [+38.7, +57.7] | 45005 | 0.312 | 36.3 |
| B | gcbc_warm,k | k | 15.1 | 15 | +47.5* [+38.9, +56.0] | 45005 | 0.247 | 36.9 |
| B | icsp | k+budget | 62.5 | 15 | - | 42010 | 0.323 | 30.5 |
| B | icsp,k=est,horizon=nominal | est | 55.7 | 15 | +6.8* [+0.1, +13.6] | 42048 | 0.239 | 33.0 |
| B | icsp,k=none,horizon=max | - | 61.2 | 15 | +1.3 [-5.6, +8.3] | 42020 | 0.240 | 29.7 |
| B | icsp,k=none,horizon=max,budget_frac=0.1 | - | 20.8 | 15 | +41.7* [+32.0, +51.5] | 6020 | 0.039 | 22.9 |
| B | icsp,k=none,horizon=max,budget_frac=0.25 | - | 20.9 | 15 | +41.6* [+32.5, +51.1] | 6020 | 0.039 | 22.7 |
| B | leflow | - | 12.4 | 15 | +50.1* [+42.1, +58.3] | 45000 | 0.279 | 33.2 |
| B | leflow_rel | - | 9.2 | 5 | +53.3* [+45.3, +60.8] | 320 | 0.008 | 35.5 |
| B | sage | k | 28.1 | 15 | +34.4* [+26.1, +42.3] | 27000 | 0.127 | 32.5 |
| B | sage,k=est | est | 41.7 | 15 | +20.8* [+11.9, +29.6] | 33764 | 0.224 | 30.4 |
| B | spirl,horizon=max | - | 36.5 | 15 | +26.0* [+16.8, +34.7] | 42020 | 0.241 | 28.5 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 7.2 | 15 | +55.3* [+47.5, +63.1] | 0 | 0.006 | 33.3 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 13.2 | 15 | +49.3* [+40.4, +57.3] | 1 | 0.000 | - |
| C | gcbc,k | k | 14.7 | 15 | +47.9* [+38.7, +56.5] | 1 | 0.001 | - |
| C | hiql | - | 22.8 | 15 | +39.7* [+30.3, +48.4] | 0 | 0.000 | - |

NN distance of real observed latents (reference): 31.1

## standard_off25_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | - | 90.0 | 5 | - | 42437 | 0.237 | 28.9 |
| A | lewm | - | 88.0 | 5 | - | 45000 | 0.258 | 34.5 |
| B | icsp,k=est,horizon=nominal | est | 94.1 | 15 | - | 42977 | 0.244 | 27.9 |
| B | icsp,k=none | - | 94.9 | 15 | - | 42009 | 0.245 | 26.9 |
| B | leflow | - | 80.5 | 15 | - | 45000 | 0.284 | 30.7 |
| B | leflow_rel | - | 96.8 | 5 | - | 320 | 0.011 | 25.8 |
| B | sage,k=est | est | 88.9 | 15 | - | 43091 | 0.239 | 33.7 |
| B | spirl | - | 95.7 | 15 | - | 42013 | 0.245 | 24.1 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 48.1 | 15 | - | 0 | 0.006 | 41.4 |
| | *model-free references (no planning)* | | | | | | | |
| C | hiql | - | 64.8 | 15 | - | 0 | 0.001 | - |

NN distance of real observed latents (reference): 32.0

## standard_off25_b50

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem,cost=last,horizon=deadline | budget | 60.4 | 5 | +30.1* [+21.9, +37.7] | 45000 | 0.234 | 29.9 |
| A | cem,cost=last,horizon=short | - | 82.0 | 5 | +8.5* [+0.4, +16.8] | 45000 | 0.229 | 28.7 |
| A | cem,cost=min,horizon=deadline | budget | 84.8 | 5 | +5.7 [-0.9, +12.7] | 45000 | 0.236 | 29.6 |
| A | cem,cost=min,horizon=max | - | 58.4 | 5 | +32.1* [+24.3, +39.7] | 42000 | 0.230 | 33.0 |
| A | cem,cost=min,horizon=short | - | 89.6 | 5 | +0.9 [-6.1, +7.6] | 45000 | 0.229 | 28.6 |
| A | cem_bank,cost=last,horizon=deadline | budget | 66.0 | 5 | +24.5* [+15.7, +32.8] | 45000 | 0.241 | 28.8 |
| A | cem_bank,cost=last,horizon=short | - | 88.8 | 5 | +1.7 [-6.0, +9.5] | 45000 | 0.236 | 27.9 |
| A | cem_bank,cost=min,horizon=deadline | budget | 88.4 | 5 | +2.1 [-5.6, +9.3] | 45000 | 0.244 | 25.8 |
| A | cem_bank,cost=min,horizon=short | - | 92.4 | 5 | -1.9 [-8.8, +5.5] | 45000 | 0.234 | 26.8 |
| A | cem_manifold,cost=last,horizon=deadline | budget | 58.4 | 5 | +32.1* [+23.5, +41.3] | 45000 | 0.307 | 26.6 |
| A | cem_manifold,cost=last,horizon=short | - | 83.2 | 5 | +7.3 [-1.2, +16.3] | 45000 | 0.321 | 26.6 |
| A | cem_manifold,cost=min,horizon=deadline | budget | 84.4 | 5 | +6.1 [-1.5, +13.2] | 45000 | 0.309 | 21.8 |
| A | cem_manifold,cost=min,horizon=short | - | 86.8 | 5 | +3.7 [-4.5, +11.3] | 45000 | 0.346 | 22.3 |
| A | icem,cost=last,horizon=deadline | budget | 66.4 | 5 | +24.1* [+15.9, +31.9] | 44887 | 0.291 | 27.9 |
| A | icem,cost=last,horizon=short | - | 83.2 | 5 | +7.3* [+0.8, +14.0] | 44925 | 0.303 | 28.2 |
| A | icem,cost=min,horizon=deadline | budget | 79.2 | 5 | +11.3* [+5.3, +17.3] | 44883 | 0.295 | 27.7 |
| A | icem,cost=min,horizon=short | - | 88.4 | 5 | +2.1 [-3.7, +8.0] | 44925 | 0.299 | 28.5 |
| A | lewm | - | 83.2 | 5 | +7.3* [+2.0, +12.7] | 45000 | 0.372 | 30.5 |
| A | mppi,cost=last,horizon=deadline | budget | 66.8 | 5 | +23.7* [+14.5, +32.3] | 45000 | 0.241 | 28.3 |
| A | mppi,cost=last,horizon=short | - | 82.8 | 5 | +7.7* [+1.3, +14.1] | 45000 | 0.230 | 29.2 |
| A | mppi,cost=min,horizon=deadline | budget | 85.2 | 5 | +5.3 [-2.0, +12.7] | 45000 | 0.242 | 27.7 |
| A | mppi,cost=min,horizon=short | - | 85.2 | 5 | +5.3* [+0.1, +10.4] | 45000 | 0.230 | 28.7 |
| A | retrieval | - | 44.0 | 5 | +46.5* [+39.3, +53.7] | 0 | 0.001 | - |
| B | gcbc_seeded | - | 89.3 | 15 | +1.2 [-6.0, +8.5] | 45480 | 0.244 | 28.3 |
| B | gcbc_seeded,k | k | 89.2 | 15 | +1.3 [-7.1, +9.7] | 45480 | 0.293 | 28.3 |
| B | gcbc_warm | - | 87.7 | 15 | +2.8 [-4.1, +10.0] | 45005 | 0.249 | 28.6 |
| B | gcbc_warm,k | k | 86.1 | 15 | +4.4 [-2.5, +12.0] | 45005 | 0.250 | 28.5 |
| B | icsp | k+budget | 90.5 | 15 | - | 42477 | 0.233 | 25.3 |
| B | icsp,k=est,horizon=nominal | est | 90.1 | 15 | +0.4 [-4.1, +5.5] | 42946 | 0.235 | 25.3 |
| B | icsp,k=none,horizon=max | - | 85.3 | 15 | +5.2* [+0.1, +10.1] | 42020 | 0.246 | 25.0 |
| B | leflow | - | 73.6 | 15 | +16.9* [+10.0, +23.9] | 45000 | 0.279 | 26.9 |
| B | leflow_rel | - | 96.4 | 5 | -5.9* [-11.2, -0.9] | 320 | 0.032 | 26.7 |
| B | prior_bon | k | 14.8 | 15 | +75.7* [+68.8, +82.3] | 0 | 0.001 | - |
| B | prior_bon,k=none | - | 13.6 | 15 | +76.9* [+70.1, +83.3] | 0 | 0.001 | - |
| B | prior_mean | k | 29.2 | 15 | +61.3* [+52.8, +68.8] | 0 | 0.001 | - |
| B | prior_mean,k=none | - | 29.6 | 15 | +60.9* [+53.1, +68.4] | 0 | 0.001 | - |
| B | sage | k | 89.1 | 15 | +1.5 [-4.8, +7.5] | 45000 | 0.223 | 28.4 |
| B | sage,k=est | est | 83.6 | 15 | +6.9* [+0.4, +13.5] | 43639 | 0.226 | 28.8 |
| B | spirl | budget | 90.9 | 15 | -0.4 [-5.6, +4.5] | 42510 | 0.309 | 25.0 |
| B | spirl,horizon=max | - | 85.3 | 15 | +5.2 [-1.2, +12.0] | 42020 | 0.299 | 23.7 |
| B | vq,horizon=max,select=mean | - | 56.3 | 15 | +34.3* [+24.3, +43.6] | 42020 | 0.236 | 28.0 |
| B | vq,select=mean | budget | 62.0 | 15 | +28.5* [+18.7, +38.0] | 42573 | 0.225 | 27.0 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 41.7 | 15 | +48.8* [+40.7, +56.9] | 0 | 0.007 | 37.6 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 53.1 | 15 | +37.5* [+29.9, +45.1] | 1 | 0.001 | - |
| C | gcbc,k | k | 61.5 | 15 | +29.1* [+20.0, +38.5] | 1 | 0.001 | - |
| C | hiql | - | 62.7 | 15 | +27.9* [+18.0, +37.6] | 0 | 0.001 | - |
| C | iql | - | 54.3 | 15 | +36.3* [+27.6, +44.8] | 0 | 0.001 | - |

NN distance of real observed latents (reference): 29.5

## standard_off50_b100

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem,cost=last,horizon=deadline | budget | 37.2 | 5 | +40.5* [+31.7, +49.5] | 44245 | 0.234 | 31.0 |
| A | cem,cost=last,horizon=short | - | 45.6 | 5 | +32.1* [+22.9, +42.1] | 45000 | 0.226 | 36.0 |
| A | cem,cost=min,horizon=deadline | budget | 57.2 | 5 | +20.5* [+12.1, +29.2] | 44119 | 0.232 | 31.9 |
| A | cem,cost=min,horizon=max | - | 39.6 | 5 | +38.1* [+29.1, +46.8] | 42000 | 0.453 | 31.8 |
| A | cem,cost=min,horizon=short | - | 41.2 | 5 | +36.5* [+27.2, +46.1] | 45000 | 0.232 | 38.6 |
| A | cem_bank,cost=last,horizon=deadline | budget | 46.8 | 5 | +30.9* [+22.0, +40.4] | 44207 | 0.235 | 26.7 |
| A | cem_bank,cost=last,horizon=short | - | 50.4 | 5 | +27.3* [+18.3, +36.8] | 45000 | 0.415 | 31.2 |
| A | cem_bank,cost=min,horizon=deadline | budget | 63.2 | 5 | +14.5* [+7.3, +22.4] | 44003 | 0.427 | 26.1 |
| A | cem_bank,cost=min,horizon=short | - | 53.6 | 5 | +24.1* [+12.9, +36.4] | 45000 | 0.229 | 35.1 |
| A | cem_manifold,cost=last,horizon=deadline | budget | 37.2 | 5 | +40.5* [+31.3, +50.1] | 44245 | 0.315 | 30.0 |
| A | cem_manifold,cost=last,horizon=short | - | 41.6 | 5 | +36.1* [+27.6, +45.2] | 45000 | 0.295 | 33.8 |
| A | cem_manifold,cost=min,horizon=deadline | budget | 54.4 | 5 | +23.3* [+15.2, +31.7] | 44116 | 0.300 | 26.1 |
| A | cem_manifold,cost=min,horizon=short | - | 44.0 | 5 | +33.7* [+26.3, +41.9] | 45000 | 0.296 | 32.0 |
| A | icem,cost=last,horizon=deadline | budget | 39.6 | 5 | +38.1* [+28.8, +46.9] | 44661 | 0.282 | 32.8 |
| A | icem,cost=last,horizon=short | - | 36.0 | 5 | +41.7* [+31.2, +53.6] | 44925 | 0.296 | 34.1 |
| A | icem,cost=min,horizon=deadline | budget | 49.6 | 5 | +28.1* [+20.0, +36.5] | 44635 | 0.284 | 32.6 |
| A | icem,cost=min,horizon=short | - | 35.6 | 5 | +42.1* [+34.1, +51.5] | 44925 | 0.298 | 37.7 |
| A | lewm | - | 43.6 | 5 | +34.1* [+25.7, +43.1] | 45000 | 0.250 | 36.8 |
| A | mppi,cost=last,horizon=deadline | budget | 42.8 | 5 | +34.9* [+26.4, +43.6] | 44250 | 0.235 | 29.6 |
| A | mppi,cost=last,horizon=short | - | 44.8 | 5 | +32.9* [+24.8, +42.1] | 45000 | 0.225 | 37.6 |
| A | mppi,cost=min,horizon=deadline | budget | 54.4 | 5 | +23.3* [+12.7, +34.0] | 44191 | 0.235 | 29.1 |
| A | mppi,cost=min,horizon=short | - | 42.0 | 5 | +35.7* [+26.3, +45.1] | 45000 | 0.229 | 38.0 |
| A | retrieval | - | 34.8 | 5 | +42.9* [+35.2, +50.8] | 0 | 0.001 | - |
| B | gcbc_seeded | - | 57.9 | 15 | +19.9* [+9.2, +31.9] | 45480 | 0.244 | 31.5 |
| B | gcbc_seeded,k | k | 54.8 | 15 | +22.9* [+13.3, +34.1] | 45480 | 0.245 | 31.4 |
| B | gcbc_warm | - | 54.4 | 15 | +23.3* [+15.3, +32.8] | 45005 | 0.249 | 31.3 |
| B | gcbc_warm,k | k | 52.4 | 15 | +25.3* [+17.2, +34.3] | 45005 | 0.249 | 30.8 |
| B | icsp | k+budget | 77.7 | 15 | - | 41727 | 0.232 | 25.0 |
| B | icsp,budget_frac=0.25 | k+budget | 70.5 | 15 | +7.2* [+0.8, +14.0] | 8323 | 0.049 | 23.1 |
| B | icsp,cost=last | k+budget | 61.9 | 15 | +15.9* [+7.6, +23.7] | 41991 | 0.230 | 25.1 |
| B | icsp,exec=open | k+budget | 75.5 | 15 | +2.3 [-4.3, +8.1] | 41766 | 0.228 | 25.2 |
| B | icsp,horizon=nominal | k | 78.1 | 15 | -0.4 [-7.9, +6.4] | 42908 | 0.225 | 25.7 |
| B | icsp,k=est | est+budget | 78.8 | 15 | -1.1 [-7.6, +4.8] | 41742 | 0.318 | 24.7 |
| B | icsp,k=est,horizon=nominal | est | 77.7 | 15 | +0.0 [-6.9, +7.3] | 42388 | 0.236 | 24.9 |
| B | icsp,k=none | budget | 77.1 | 15 | +0.7 [-5.9, +7.9] | 41744 | 0.400 | 25.1 |
| B | icsp,k=none,horizon=max | - | 68.7 | 15 | +9.1* [+2.3, +16.3] | 42020 | 0.240 | 24.6 |
| B | icsp,k_scale=0.5 | k*0.5+budget | 77.7 | 15 | +0.0 [-6.7, +6.5] | 41727 | 0.236 | 24.7 |
| B | icsp,k_scale=2.0 | k*2+budget | 79.2 | 15 | -1.5 [-7.6, +4.5] | 41722 | 0.228 | 24.6 |
| B | icsp,prior_mode=chunk | k+budget | 73.2 | 15 | +4.5 [-3.6, +12.5] | 41751 | 0.227 | 28.4 |
| B | icsp,samples=100 | k+budget | 76.0 | 15 | +1.7 [-5.1, +9.1] | 43925 | 0.282 | 26.4 |
| B | icsp,samples=1000 | k+budget | 73.2 | 15 | +4.5 [-2.1, +11.9] | 37006 | 0.191 | 22.7 |
| B | icsp,select=best | k+budget | 74.9 | 15 | +2.8 [-3.5, +9.6] | 41759 | 0.231 | 25.9 |
| B | icsp,select=shoot | k+budget | 68.7 | 15 | +9.1* [+2.0, +16.3] | 45000 | 0.224 | 25.7 |
| B | icsp,skill_len=3 | k+budget | 79.3 | 15 | -1.6 [-8.8, +5.5] | 41731 | 0.232 | 24.9 |
| B | icsp,skill_len=8 | k+budget | 75.2 | 15 | +2.5 [-3.7, +9.2] | 41765 | 0.231 | 24.4 |
| B | leflow | - | 45.9 | 15 | +31.9* [+23.6, +40.4] | 45000 | 0.279 | 28.1 |
| B | leflow_rel | - | 56.0 | 5 | +21.7* [+12.4, +31.5] | 320 | 0.009 | 28.0 |
| B | prior_bon | k | 6.5 | 15 | +71.2* [+65.3, +77.6] | 0 | 0.001 | - |
| B | prior_bon,k=none | - | 6.7 | 15 | +71.1* [+64.5, +77.6] | 0 | 0.001 | - |
| B | prior_mean | k | 14.1 | 15 | +63.6* [+57.1, +70.7] | 0 | 0.001 | - |
| B | prior_mean,k=none | - | 14.0 | 15 | +63.7* [+56.7, +71.6] | 0 | 0.001 | - |
| B | sage | k | 62.5 | 15 | +15.2* [+6.0, +24.3] | 45000 | 0.223 | 27.7 |
| B | sage,k=est | est | 63.6 | 15 | +14.1* [+5.7, +22.9] | 39768 | 0.208 | 27.4 |
| B | spirl | budget | 78.1 | 15 | -0.4 [-7.3, +6.4] | 41732 | 0.232 | 23.2 |
| B | spirl,horizon=max | - | 69.9 | 15 | +7.9* [+0.5, +15.2] | 42020 | 0.239 | 23.0 |
| B | vq,horizon=max,select=mean | - | 45.6 | 15 | +32.1* [+23.2, +41.1] | 42020 | 0.238 | 26.1 |
| B | vq,select=mean | budget | 50.3 | 15 | +27.5* [+19.3, +36.4] | 41840 | 0.229 | 25.1 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 26.4 | 15 | +51.3* [+44.3, +58.4] | 0 | 0.006 | 32.3 |
| | *model-free references (no planning)* | | | | | | | |
| C | gcbc | - | 35.2 | 15 | +42.5* [+34.8, +50.9] | 1 | 0.001 | - |
| C | gcbc,k | k | 38.4 | 15 | +39.3* [+30.1, +49.6] | 1 | 0.001 | - |
| C | hiql | - | 42.4 | 15 | +35.3* [+28.0, +43.3] | 0 | 0.000 | - |
| C | iql | - | 33.1 | 15 | +44.7* [+35.6, +54.5] | 0 | 0.000 | - |

NN distance of real observed latents (reference): 28.4

## standard_off50_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | - | 69.2 | 5 | - | 42711 | 0.231 | 28.2 |
| A | lewm | - | 44.4 | 5 | - | 45000 | 0.250 | 38.4 |
| B | icsp,k=est,horizon=nominal | est | 83.6 | 15 | - | 42239 | 0.305 | 27.4 |
| B | icsp,k=none | - | 83.5 | 15 | - | 41997 | 0.301 | 27.0 |
| B | leflow | - | 51.9 | 15 | - | 45000 | 0.286 | 29.8 |
| B | leflow_rel | - | 58.0 | 5 | - | 320 | 0.008 | 31.0 |
| B | sage,k=est | est | 70.0 | 15 | - | 39662 | 0.218 | 29.5 |
| B | spirl | - | 81.7 | 15 | - | 42003 | 0.235 | 24.3 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 30.0 | 15 | - | 0 | 0.006 | 33.8 |
| | *model-free references (no planning)* | | | | | | | |
| C | hiql | - | 42.4 | 15 | - | 0 | 0.000 | - |

NN distance of real observed latents (reference): 29.1

## stitch_off100_b200

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 27.2 | 5 | +25.2* [+17.6, +33.1] | 43019 | 0.232 | 34.4 |
| A | lewm | - | 8.8 | 5 | +43.6* [+36.5, +51.2] | 45000 | 0.248 | 40.6 |
| B | icsp | k+budget | 52.4 | 15 | - | 41990 | 0.237 | 31.3 |
| B | icsp,k=est,horizon=nominal | est | 35.9 | 15 | +16.5* [+9.7, +22.9] | 41950 | 0.237 | 35.3 |
| B | icsp,k=none,horizon=max | - | 48.1 | 15 | +4.3 [-2.1, +11.2] | 42020 | 0.239 | 30.2 |
| B | leflow | - | 14.8 | 15 | +37.6* [+30.5, +44.7] | 45000 | 0.283 | 32.2 |
| B | leflow_rel | - | 11.2 | 5 | +41.2* [+33.3, +49.5] | 320 | 0.008 | 33.9 |
| B | sage | k | 17.9 | 15 | +34.5* [+26.9, +42.9] | 35419 | 0.174 | 31.9 |
| B | sage,k=est | est | 22.8 | 15 | +29.6* [+22.8, +36.8] | 37983 | 0.198 | 32.5 |
| B | spirl,horizon=max | - | 35.9 | 15 | +16.5* [+9.5, +23.6] | 42020 | 0.234 | 27.8 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 3.5 | 15 | +48.9* [+42.0, +56.4] | 0 | 0.006 | 32.1 |
| | *model-free references (no planning)* | | | | | | | |
| C | hiql | - | 9.7 | 15 | +42.7* [+34.8, +50.5] | 0 | 0.000 | - |

NN distance of real observed latents (reference): 27.1

## stitch_off50_b100

| group | method | k info | success | runs | icsp − method [95% CI] | blocks/replan | s/replan | NN dist (plan) |
|---|---|---|---|---|---|---|---|---|
| A | cem_bank,cost=min,horizon=deadline | budget | 34.0 | 5 | +27.1* [+18.8, +35.3] | 44187 | 0.245 | 30.6 |
| A | lewm | - | 18.4 | 5 | +42.7* [+34.0, +51.3] | 45000 | 0.248 | 37.2 |
| B | icsp | k+budget | 61.1 | 15 | - | 41917 | 0.231 | 25.1 |
| B | icsp,k=est,horizon=nominal | est | 46.3 | 15 | +14.8* [+7.7, +22.5] | 41937 | 0.233 | 28.9 |
| B | icsp,k=none,horizon=max | - | 40.8 | 15 | +20.3* [+12.8, +28.7] | 42020 | 0.240 | 24.5 |
| B | leflow | - | 13.7 | 15 | +47.3* [+39.5, +55.2] | 45000 | 0.284 | 29.9 |
| B | leflow_rel | - | 21.2 | 5 | +39.9* [+30.8, +49.2] | 320 | 0.008 | 29.5 |
| B | sage | k | 23.5 | 15 | +37.6* [+30.4, +44.8] | 45000 | 0.297 | 30.8 |
| B | sage,k=est | est | 22.8 | 15 | +38.3* [+30.7, +46.3] | 38156 | 0.194 | 28.7 |
| B | spirl,horizon=max | - | 32.7 | 15 | +28.4* [+21.9, +35.7] | 42020 | 0.238 | 24.3 |
| | *learned skill dynamics instead of LeWM (reference only)* | | | | | | | |
| D | skimo,cost=min | - | 4.1 | 15 | +56.9* [+49.9, +64.4] | 0 | 0.006 | 30.3 |
| | *model-free references (no planning)* | | | | | | | |
| C | hiql | - | 12.3 | 15 | +48.8* [+41.7, +56.5] | 0 | 0.000 | - |

NN distance of real observed latents (reference): 22.0

## Reproduction of the published held-out table (seeds 47-51)

| method | offset | published | this run (mean over train seeds) | train seeds |
|---|---|---|---|---|
| icsp | 25 | 92.0 | 92.5 | 3 |
| icsp | 50 | 78.0 | 78.1 | 3 |
| icsp | 100 | 71.6 | 67.6 | 3 |
| lewm | 25 | 83.6 | 83.2 | 1 |
| lewm | 50 | 43.2 | 43.6 | 1 |
| lewm | 100 | 10.4 | 10.8 | 1 |
| gcbc_seeded | 25 | 88.8 | 89.5 | 3 |
| gcbc_seeded | 50 | 50.0 | 50.0 | 3 |
| gcbc_seeded | 100 | 11.2 | 12.5 | 3 |
| gcbc_warm | 25 | 86.8 | 85.5 | 3 |
| gcbc_warm | 50 | 53.2 | 52.7 | 3 |
| gcbc_warm | 100 | 22.8 | 18.7 | 3 |
| gcbc | 25 | 51.2 | 53.1 | 3 |
| gcbc | 50 | 32.4 | 35.2 | 3 |
| gcbc | 100 | 20.8 | 21.2 | 3 |

## Tuning on design seeds 42, 43 (offset 50, train seed 0)

| method | config | success |
|---|---|---|
| cem | cost_min_horizon_deadline_var_scale_0.5_topk_15 | 47.0 |
| cem | cost_min_horizon_deadline_var_scale_0.5_topk_30 | 45.0 |
| cem | cost_min_horizon_deadline_var_scale_1.0_topk_15 | 59.0 |
| cem | cost_min_horizon_deadline_var_scale_1.0_topk_30 | 58.0 |
| cem | cost_min_horizon_deadline_var_scale_2.0_topk_15 | 48.0 |
| cem | cost_min_horizon_deadline_var_scale_2.0_topk_30 | 43.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_0.5_topk_15 | 69.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_0.5_topk_30 | 70.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_1.0_topk_15 | 72.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_1.0_topk_30 | 68.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_2.0_topk_15 | 69.0 |
| cem_bank | cost_min_horizon_deadline_var_scale_2.0_topk_30 | 69.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_0.1 | 60.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_0.3 | 57.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_1.0 | 53.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_10.0 | 26.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_3.0 | 43.0 |
| cem_manifold | cost_min_horizon_deadline_nn_lambda_30.0 | 9.0 |
| gcbc | bc_kmax_100 | 27.0 |
| gcbc | bc_kmax_200 | 25.0 |
| gcbc | bc_kmax_50 | 24.0 |
| gcbc | use_k_bc_kmax_100 | 31.0 |
| gcbc | use_k_bc_kmax_200 | 30.0 |
| gcbc | use_k_bc_kmax_50 | 36.0 |
| gcbc_seeded | n_pi_24_pi_noise_0.1 | 54.0 |
| gcbc_seeded | n_pi_24_pi_noise_0.3 | 58.0 |
| gcbc_seeded | n_pi_24_pi_noise_0.6 | 57.0 |
| gcbc_seeded | n_pi_96_pi_noise_0.1 | 57.0 |
| gcbc_seeded | n_pi_96_pi_noise_0.3 | 53.0 |
| gcbc_seeded | n_pi_96_pi_noise_0.6 | 59.0 |
| gcbc_warm | var_scale_0.25_topk_15 | 57.0 |
| gcbc_warm | var_scale_0.25_topk_30 | 58.0 |
| gcbc_warm | var_scale_0.5_topk_15 | 58.0 |
| gcbc_warm | var_scale_0.5_topk_30 | 61.0 |
| gcbc_warm | var_scale_1.0_topk_15 | 61.0 |
| gcbc_warm | var_scale_1.0_topk_30 | 59.0 |
| hiql | alpha_1.0_tau_0.7 | 39.0 |
| hiql | alpha_1.0_tau_0.9 | 28.0 |
| hiql | alpha_10.0_tau_0.7 | 45.0 |
| hiql | alpha_10.0_tau_0.9 | 38.0 |
| hiql | alpha_3.0_tau_0.7 | 35.0 |
| hiql | alpha_3.0_tau_0.9 | 35.0 |
| icem | cost_min_horizon_deadline_icem_beta_1.0_var_scale_0.5 | 57.0 |
| icem | cost_min_horizon_deadline_icem_beta_1.0_var_scale_1.0 | 53.0 |
| icem | cost_min_horizon_deadline_icem_beta_2.0_var_scale_0.5 | 56.0 |
| icem | cost_min_horizon_deadline_icem_beta_2.0_var_scale_1.0 | 34.0 |
| icem | cost_min_horizon_deadline_icem_beta_3.0_var_scale_0.5 | 35.0 |
| icem | cost_min_horizon_deadline_icem_beta_3.0_var_scale_1.0 | 16.0 |
| icsp | var_scale_0.5_topk_15 | 63.0 |
| icsp | var_scale_0.5_topk_30 | 68.0 |
| icsp | var_scale_1.0_topk_15 | 79.0 |
| icsp | var_scale_1.0_topk_30 | 81.0 |
| icsp | var_scale_2.0_topk_15 | 84.0 |
| icsp | var_scale_2.0_topk_30 | 83.0 |
| iql | alpha_1.0_tau_0.7 | 28.0 |
| iql | alpha_1.0_tau_0.9 | 25.0 |
| iql | alpha_10.0_tau_0.7 | 29.0 |
| iql | alpha_10.0_tau_0.9 | 31.0 |
| iql | alpha_3.0_tau_0.7 | 31.0 |
| iql | alpha_3.0_tau_0.9 | 28.0 |
| leflow | n_prop_1024_flow_kmax_150 | 46.0 |
| leflow | n_prop_1024_flow_kmax_25 | 40.0 |
| leflow | n_prop_64_flow_kmax_150 | 27.0 |
| leflow | n_prop_64_flow_kmax_25 | 33.0 |
| leflow | n_prop_9000_flow_kmax_150 | 53.0 |
| leflow | n_prop_9000_flow_kmax_25 | 48.0 |
| lewm | var_scale_0.5_topk_15 | 48.0 |
| lewm | var_scale_0.5_topk_30 | 41.0 |
| lewm | var_scale_1.0_topk_15 | 51.0 |
| lewm | var_scale_1.0_topk_30 | 52.0 |
| lewm | var_scale_2.0_topk_15 | 41.0 |
| lewm | var_scale_2.0_topk_30 | 38.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.03_mppi_sigma_0.5 | 53.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.03_mppi_sigma_1.0 | 35.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.1_mppi_sigma_0.5 | 56.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.1_mppi_sigma_1.0 | 53.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.3_mppi_sigma_0.5 | 48.0 |
| mppi | cost_min_horizon_deadline_mppi_temp_0.3_mppi_sigma_1.0 | 51.0 |
| prior_bon | bon_n_10 | 10.0 |
| prior_bon | bon_n_100 | 10.0 |
| prior_bon | bon_n_1000 | 8.0 |
| retrieval | ret_m_1024 | 30.0 |
| retrieval | ret_m_16 | 31.0 |
| retrieval | ret_m_256 | 30.0 |
| retrieval | ret_m_4096 | 31.0 |
| retrieval | ret_m_64 | 29.0 |
| sage | topk_15 | 66.0 |
| sage | topk_30 | 68.0 |
| skimo | cost_last_skimo_h_2 | 15.0 |
| skimo | cost_last_skimo_h_4 | 2.0 |
| skimo | cost_min_skimo_h_2 | 24.0 |
| skimo | cost_min_skimo_h_4 | 28.0 |
| spirl | var_scale_0.5_topk_15 | 71.0 |
| spirl | var_scale_0.5_topk_30 | 67.0 |
| spirl | var_scale_1.0_topk_15 | 79.0 |
| spirl | var_scale_1.0_topk_30 | 84.0 |
| spirl | var_scale_2.0_topk_15 | 72.0 |
| spirl | var_scale_2.0_topk_30 | 80.0 |
| vq | vq_smooth_0.3_select_best | 50.0 |
| vq | vq_smooth_0.3_select_mean | 50.0 |
| vq | vq_smooth_0.5_select_best | 49.0 |
| vq | vq_smooth_0.5_select_mean | 43.0 |
| vq | vq_smooth_0.8_select_best | 46.0 |
| vq | vq_smooth_0.8_select_mean | 43.0 |
