## Record integrity
e8a_selftest.jsonl: 7 rows (RESULT 7) OK
e8a_check1.jsonl: 102 rows (RESULT 102) OK
e8a_grid.jsonl: 63 rows (RESULT 63) OK
e8a_sgd_a.jsonl: 3978 rows (RESULT 3978) OK
e8a_adamtune.jsonl: 459 rows (RESULT 459) OK
e8a_adam_a.jsonl: 2652 rows (RESULT 2652) OK
e8a_sgd_b.jsonl: 1989 rows (RESULT 1989) OK
nets 534 (RESULT 534), compression rows 8544 (RESULT 8544), error rows 0
code identities of run rows: {'b4b6731d1ee23902': 9078}
nets with a comp-row count other than 16: none
tuning-seed rows 2448; rows with any test field: 0
rows over budget: 0
values rows whose budget / stored / leftover disagree with the shapes: 0
int8 rows whose budget / bytes / seed bytes disagree with the shapes: 0

## Check 1 table
SGD, float64 | recurrence | 24 | 9.30e-15 | 24/24
SGD, float32 | recurrence | 24 | 98.4 | 21/24
SGD, float32, E7a's decays 1e-3 and 1e-2 only | recurrence | 6 | 6.49e-06 | 6/6
AdamW, float64 | SPEC (1 - eta lambda)^T | 27 | 3.57e-15 | 27/27
AdamW, float32 | SPEC (1 - eta lambda)^T | 27 | 1.13e-04 | 0/27
AdamW, float32 | fl32(1 - eta lambda)^T | 27 | 1.97e-06 | 27/27

## Check 2: E7a reproduction (my own join to results/e7a_runs_*.jsonl)
duplicate E7a keys: 0
dense: 120/120 equal (test, val, ranks)
kfac-W rho 0.05: 120/120 equal (test, val, ranks)
kfac-W rho 0.1: 120/120 equal (test, val, ranks)
kfac-W rho 0.2: 120/120 equal (test, val, ranks)
seed rho 0.05: 120/120 equal (test, val, ranks)
seed rho 0.1: 120/120 equal (test, val, ranks)
seed rho 0.2: 120/120 equal (test, val, ranks)

## Check 3: seedA == seed at a_T = 1
312/312 (RESULT 312/312)
int8 seed vs E7b seed+kfac-dW-q8: 30/30

## Decay grids
digits10 wd0 0.0 1
digits10 aT0.9 8.8e-05 0.9
digits10 aT0.7 0.000298 0.7
digits10 aT0.5 0.000578 0.5
digits10 wd0.001 0.001 0.301
digits10 aT0.1 0.00191 0.1
digits10 aT0.03 0.0029 0.0302
digits10 wd0.01 0.01 4.4e-06
digits10 wd0.03 0.03 6.04e-18
planted wd0 0.0 1
planted aT0.9 8.8e-05 0.9
planted aT0.7 0.000298 0.7
planted aT0.5 0.000578 0.5
planted wd0.001 0.001 0.301
planted aT0.1 0.00191 0.1
planted aT0.03 0.0029 0.0302
planted wd0.01 0.01 4.4e-06
planted wd0.03 0.03 6.04e-18
global wd0 0.0 1
global aT0.9 5.29e-05 0.9
global aT0.7 0.000179 0.7
global aT0.5 0.000347 0.5
global wd0.001 0.001 0.134
global aT0.1 0.00114 0.101
global aT0.03 0.00173 0.0301
global wd0.01 0.01 2.16e-10
global wd0.03 0.03 4.46e-46
adam lr pick ['digits10', '0.9526 / 0.9545 / 0.9601', '3e-3'] n per lr {0.0003: 3, 0.001: 3, 0.003: 3}
adam lr pick ['planted', '0.8788 / 0.8749 / 0.8750', '3e-4'] n per lr {0.0003: 3, 0.001: 3, 0.003: 3}
adam lr pick ['global', '0.8251 / 0.8327 / 0.8644', '3e-3'] n per lr {0.0003: 3, 0.001: 3, 0.003: 3}
adam lambda ['digits10', '0.0297 / 0.1 / 0.292', '0.700 / 0.301 / 0.0300']
adam lambda ['planted', '0.297 / 1 / 2.92', '0.700 / 0.301 / 0.0300']
adam lambda ['global', '0.0594 / 0.201 / 0.584', '0.700 / 0.299 / 0.0300']

## HE1
digits10 | wd0 | 1 | 0.963 | 0.895 | 0.660 | +23.5 [+19.7, +26.4] 10/10 | WORKS
digits10 | aT0.9 | 0.9 | 0.969 | 0.900 | 0.710 | +18.9 [+15.3, +22.4] 10/10 | WORKS
digits10 | aT0.7 | 0.7 | 0.972 | 0.894 | 0.763 | +13.1 [+11.0, +15.2] 10/10 | WORKS
digits10 | aT0.5 | 0.5 | 0.976 | 0.881 | 0.787 | +9.3 [+6.9, +11.7] 10/10 | WORKS
digits10 | wd0.001 | 0.301 | 0.979 | 0.893 | 0.831 | +6.3 [+3.6, +9.4] 10/10 | WORKS
digits10 | aT0.1 | 0.1 | 0.979 | 0.905 | 0.892 | +1.2 [+0.6, +1.9] 8/10 | WORKS
digits10 | aT0.03 | 0.0302 | 0.977 | 0.926 | 0.915 | +1.1 [+0.1, +2.3] 8/10 | WORKS
digits10 | wd0.01 | 4.4e-06 | 0.976 | 0.945 | 0.945 | +0.0 [+0.0, +0.0] 0/10 | FAILS
digits10 | wd0.03 | 6.04e-18 | 0.966 | 0.952 | 0.952 | +0.0 [+0.0, +0.0] 0/10 | FAILS
planted | wd0 | 1 | 0.882 | 0.885 | 0.878 | +0.7 [+0.2, +1.1] 8/10 | WORKS
planted | aT0.9 | 0.9 | 0.885 | 0.887 | 0.884 | +0.4 [-0.0, +0.7] 7/10 | UNCLEAR
planted | aT0.7 | 0.7 | 0.882 | 0.887 | 0.883 | +0.4 [+0.0, +0.8] 6/10 | UNCLEAR
planted | aT0.5 | 0.5 | 0.886 | 0.889 | 0.888 | +0.1 [-0.1, +0.4] 7/10 | FAILS
planted | wd0.001 | 0.301 | 0.884 | 0.886 | 0.887 | -0.1 [-0.3, -0.0] 3/10 | FAILS
planted | aT0.1 | 0.1 | 0.882 | 0.882 | 0.882 | +0.0 [-0.0, +0.1] 8/10 | FAILS
planted | aT0.03 | 0.0302 | 0.880 | 0.880 | 0.880 | -0.0 [-0.0, +0.0] 3/10 | FAILS
planted | wd0.01 | 4.4e-06 | 0.843 | 0.843 | 0.843 | +0.0 [+0.0, +0.0] 0/10 | FAILS
planted | wd0.03 | 6.04e-18 | 0.668 | 0.668 | 0.668 | +0.0 [+0.0, +0.0] 0/10 | FAILS
global | wd0 | 1 | 0.887 | 0.894 | 0.896 | -0.2 [-0.4, +0.0] 2/10 | FAILS
global | aT0.9 | 0.9 | 0.889 | 0.894 | 0.898 | -0.4 [-0.5, -0.4] 0/10 | FAILS
global | aT0.7 | 0.7 | 0.888 | 0.892 | 0.894 | -0.2 [-0.3, -0.1] 2/10 | FAILS
global | aT0.5 | 0.5 | 0.890 | 0.894 | 0.895 | -0.1 [-0.3, -0.0] 4/10 | FAILS
global | wd0.001 | 0.134 | 0.881 | 0.883 | 0.883 | -0.0 [-0.1, +0.0] 3/10 | FAILS
global | aT0.1 | 0.101 | 0.883 | 0.884 | 0.884 | -0.0 [-0.0, +0.0] 4/10 | FAILS
global | aT0.03 | 0.0301 | 0.880 | 0.881 | 0.881 | -0.0 [-0.0, +0.0] 2/10 | FAILS
global | wd0.01 | 2.16e-10 | 0.756 | 0.756 | 0.756 | +0.0 [+0.0, +0.0] 0/10 | FAILS
global | wd0.03 | 4.46e-46 | 0.499 | 0.499 | 0.499 | +0.0 [+0.0, +0.0] 0/10 | FAILS
digits10: HURTS cells []; (b) literal cells ['wd0', 'aT0.9', 'aT0.7', 'aT0.5', 'wd0.001'] nominal ['wd0', 'aT0.9', 'aT0.7', 'aT0.5', 'wd0.001']; not WORKS [] -> supported
planted: HURTS cells [] -> supported
global: HURTS cells [] -> supported
negative cells with CI upper < 0: [(('planted', 'wd0.001'), -0.143, -0.037), (('global', 'aT0.9'), -0.437, -0.362), (('global', 'aT0.7'), -0.214, -0.094), (('global', 'aT0.5'), -0.139, -0.009)]

## HE2 sgd
digits10 literal cells ['aT0.7', 'aT0.5', 'wd0.001', 'aT0.1', 'aT0.03', 'wd0.01', 'wd0.03']: not WORKS [('aT0.7', 'HURTS'), ('aT0.5', 'HURTS'), ('wd0.001', 'UNCLEAR')] -> not supported
digits10 nominal cells ['aT0.7', 'aT0.5', 'wd0.001', 'aT0.1', 'aT0.03', 'wd0.01', 'wd0.03']: not WORKS [('aT0.7', 'HURTS'), ('aT0.5', 'HURTS'), ('wd0.001', 'UNCLEAR')] -> not supported
planted literal cells ['aT0.7', 'aT0.5', 'wd0.001', 'aT0.1', 'aT0.03', 'wd0.01', 'wd0.03']: not WORKS [] -> supported
planted nominal cells ['aT0.7', 'aT0.5', 'wd0.001', 'aT0.1', 'aT0.03', 'wd0.01', 'wd0.03']: not WORKS [] -> supported
global literal cells ['aT0.7', 'aT0.5', 'wd0.001', 'aT0.1', 'aT0.03', 'wd0.01', 'wd0.03']: not WORKS [('aT0.7', 'FAILS'), ('aT0.5', 'UNCLEAR'), ('wd0.03', 'FAILS')] -> not supported
global nominal cells ['aT0.7', 'aT0.5', 'wd0.001', 'aT0.1', 'aT0.03', 'wd0.01', 'wd0.03']: not WORKS [('aT0.7', 'FAILS'), ('aT0.5', 'UNCLEAR'), ('wd0.03', 'FAILS')] -> not supported
wd0 +0.0 [+0.0, +0.0] 0/10 FAILS | +0.0 [+0.0, +0.0] 0/10 FAILS | +0.0 [+0.0, +0.0] 0/10 FAILS  a_T ['1', '1', '1']
aT0.9 -1.6 [-2.4, -0.6] 1/10 HURTS | +0.2 [+0.2, +0.4] 9/10 FAILS | +0.1 [+0.1, +0.2] 10/10 FAILS  a_T ['0.9', '0.9', '0.9']
aT0.7 -4.4 [-6.2, -2.8] 0/10 HURTS | +0.7 [+0.5, +1.0] 10/10 WORKS | +0.3 [+0.0, +0.4] 9/10 FAILS  a_T ['0.7', '0.7', '0.7']
aT0.5 -4.6 [-7.1, -2.1] 2/10 HURTS | +2.0 [+1.3, +2.7] 10/10 WORKS | +0.4 [+0.1, +0.6] 8/10 UNCLEAR  a_T ['0.5', '0.5', '0.5']
wd0.001 +0.2 [-2.5, +2.8] 6/10 UNCLEAR | +3.5 [+2.4, +4.6] 10/10 WORKS | +2.7 [+0.6, +5.7] 9/10 WORKS  a_T ['0.301', '0.301', '0.134']
aT0.1 +11.8 [+7.9, +16.2] 10/10 WORKS | +4.6 [+1.8, +8.5] 9/10 WORKS | +1.8 [+0.6, +3.2] 9/10 WORKS  a_T ['0.1', '0.1', '0.101']
aT0.03 +18.5 [+14.6, +22.3] 10/10 WORKS | +3.9 [+2.7, +5.2] 10/10 WORKS | +1.7 [+1.0, +2.4] 10/10 WORKS  a_T ['0.0302', '0.0302', '0.0301']
wd0.01 +31.2 [+29.2, +33.3] 10/10 WORKS | +7.1 [+2.5, +12.2] 8/10 WORKS | +3.8 [+0.7, +8.3] 6/10 WORKS  a_T ['4.4e-06', '4.4e-06', '2.16e-10']
wd0.03 +42.5 [+38.2, +47.1] 10/10 WORKS | +2.3 [+0.1, +4.8] 4/10 WORKS | +0.0 [+0.0, +0.0] 0/10 FAILS  a_T ['6.04e-18', '6.04e-18', '4.46e-46']

## HE3
wd0 ['1.312 / 0.312', '1.408 / 0.408', '2.241 / 1.241']
aT0.9 ['1.214 / 0.315', '1.393 / 0.493', '2.122 / 1.222']
aT0.7 ['1.072 / 0.372', '1.241 / 0.542', '1.911 / 1.211']
aT0.5 ['0.985 / 0.485', '1.211 / 0.711', '1.767 / 1.267']
wd0.001 ['0.935 / 0.634', '1.114 / 0.813', '1.339 / 1.205']
aT0.1 ['0.926 / 0.826', '1.035 / 0.935', '1.281 / 1.181']
aT0.03 ['0.937 / 0.907', '1.002 / 0.972', '1.136 / 1.106']
wd0.01 ['0.952 / 0.952', '0.980 / 0.980', '0.813 / 0.813']
wd0.03 ['1.017 / 1.017', '0.851 / 0.851', '-0.000 / 0.000']
cells > 0.1: 26 of 27
pooled: {'wd0': 0.414, 'aT0.9': 0.473, 'aT0.7': 0.533, 'aT0.5': 0.664, 'wd0.001': 0.785, 'aT0.1': 0.886, 'aT0.03': 0.941, 'wd0.01': 0.933, 'wd0.03': 0.633}
sensitivity layers 1-4: cells with median <= 0.1: 1/27
sensitivity all 6 layers: cells with median <= 0.1: 1/27
digits10 seedC - seedA: [('wd0', 1.9, 'WORKS'), ('aT0.9', 1.9, 'WORKS'), ('aT0.7', 3.8, 'WORKS'), ('aT0.5', 5.6, 'WORKS'), ('wd0.001', 4.2, 'WORKS'), ('aT0.1', 1.5, 'UNCLEAR'), ('aT0.03', -2.1, 'UNCLEAR'), ('wd0.01', -15.8, 'HURTS'), ('wd0.03', -41.6, 'HURTS')]
planted seedC - seedA: [('wd0', -3.7, 'HURTS'), ('aT0.9', -4.6, 'HURTS'), ('aT0.7', -3.9, 'HURTS'), ('aT0.5', -7.1, 'HURTS'), ('wd0.001', -5.8, 'HURTS'), ('aT0.1', -6.1, 'HURTS'), ('aT0.03', -6.0, 'HURTS'), ('wd0.01', -11.1, 'HURTS'), ('wd0.03', -5.1, 'HURTS')]
global seedC - seedA: [('wd0', -13.4, 'HURTS'), ('aT0.9', -14.4, 'HURTS'), ('aT0.7', -12.8, 'HURTS'), ('aT0.5', -13.4, 'HURTS'), ('wd0.001', -13.4, 'HURTS'), ('aT0.1', -12.3, 'HURTS'), ('aT0.03', -9.1, 'HURTS'), ('wd0.01', -6.0, 'HURTS'), ('wd0.03', 0.0, 'FAILS')]

## HE4
digits10: pick (wd0.03, kfac-W) val 0.9480; ties [('wd0.03', 'kfac-W'), ('wd0.03', 'seedA')]; default val 0.8942; test 0.952 / 0.895; +5.7 [+4.1, +7.3] 10/10 WORKS; top5 [('wd0.03', 'kfac-W', 0.948), ('wd0.03', 'seedA', 0.948), ('wd0.01', 'kfac-W', 0.9471), ('wd0.01', 'seedA', 0.9471), ('aT0.7', 'seed', 0.9387)]
planted: pick (wd0, seed) val 0.8906; ties [('wd0', 'seed'), ('wd0', 'seedA')]; default val 0.8906; test 0.885 / 0.885; +0.0 [+0.0, +0.0] 0/10 FAILS; top5 [('wd0', 'seed', 0.8906), ('wd0', 'seedA', 0.8906), ('wd0', 'kfac-W', 0.8833), ('aT0.9', 'seedA', 0.8806), ('aT0.9', 'seed', 0.8789)]
global: pick (aT0.7, kfac-W) val 0.9026; ties [('aT0.7', 'kfac-W')]; default val 0.8927; test 0.894 / 0.894; +0.1 [-0.3, +0.4] 7/10 FAILS; top5 [('aT0.7', 'kfac-W', 0.9026), ('wd0', 'kfac-W', 0.8999), ('aT0.9', 'kfac-W', 0.8999), ('aT0.9', 'seedA', 0.897), ('aT0.9', 'seed', 0.8954)]

## HE5
['digits10', '0.963 / 0.965', '+23.5', '+20.7', '+2.8 [-0.6, +6.2] 6/10'] UNCLEAR
['planted', '0.882 / 0.881', '+0.7', '+1.0', '-0.3 [-1.1, +0.5] 4/10'] UNCLEAR
['global', '0.887 / 0.859', '-0.2', '-1.9', '+1.7 [+1.2, +2.3] 10/10'] WORKS
digits10 | SGD | 0.198 [0.279] | 0.074 [0.132] | 0.516 [0.570] | 0.090 [0.167] | 0.065
digits10 | Adam | 0.232 [0.313] | 0.076 [0.132] | 0.515 [0.571] | 0.099 [0.183] | 0.0719
planted | SGD | 0.294 [0.412] | 0.074 [0.229] | 0.547 [0.622] | 0.079 [0.232] | 0.368
planted | Adam | 0.329 [0.441] | 0.061 [0.218] | 0.568 [0.640] | 0.087 [0.239] | 0.0481
global | SGD | 0.314 [0.428] | 0.075 [0.229] | 0.507 [0.589] | 0.073 [0.228] | 0.805
global | Adam | 0.426 [0.522] | 0.098 [0.248] | 0.541 [0.617] | 0.094 [0.245] | 0.508

## 4.1 AdamW grid

## HE2 adamw
digits10 literal cells ['aT0.3', 'aT0.03']: not WORKS [] -> supported
digits10 nominal cells ['aT0.7', 'aT0.3', 'aT0.03']: not WORKS [('aT0.7', 'HURTS')] -> not supported
planted literal cells ['aT0.3', 'aT0.03']: not WORKS [] -> supported
planted nominal cells ['aT0.7', 'aT0.3', 'aT0.03']: not WORKS [] -> supported
global literal cells ['aT0.3', 'aT0.03']: not WORKS [] -> supported
global nominal cells ['aT0.7', 'aT0.3', 'aT0.03']: not WORKS [] -> supported
digits10 | aT1 | 0.965 | +20.7 [+16.7, +25.0] WORKS | +0.0 [+0.0, +0.0] FAILS | +20.7 WORKS | 0.235 (a_T 1.00000)
digits10 | aT0.7 | 0.970 | +19.3 [+15.4, +23.0] WORKS | -3.3 [-5.1, -1.5] HURTS | +22.6 WORKS | 0.304 (a_T 0.70016)
digits10 | aT0.3 | 0.971 | +5.7 [+2.1, +9.9] WORKS | +30.3 [+25.1, +35.8] WORKS | -24.6 HURTS | 0.320 (a_T 0.30115)
digits10 | aT0.03 | 0.981 | +0.9 [+0.3, +1.7] WORKS | +43.6 [+38.3, +48.7] WORKS | -42.6 HURTS | 0.665 (a_T 0.03003)
planted | aT1 | 0.881 | +1.0 [+0.2, +1.7] WORKS | +0.0 [+0.0, +0.0] FAILS | +1.0 WORKS | 0.077 (a_T 1.00000)
planted | aT0.7 | 0.895 | +0.7 [+0.1, +1.2] WORKS | +6.7 [+6.0, +7.4] WORKS | -6.0 HURTS | 0.148 (a_T 0.70016)
planted | aT0.3 | 0.908 | +0.1 [-0.3, +0.6] UNCLEAR | +24.0 [+22.3, +25.8] WORKS | -23.8 HURTS | 0.219 (a_T 0.30115)
planted | aT0.03 | 0.898 | +0.0 [-0.0, +0.0] FAILS | +15.9 [+12.6, +19.5] WORKS | -15.8 HURTS | 1.189 (a_T 0.03003)
global | aT1 | 0.859 | -1.9 [-2.6, -1.4] HURTS | +0.0 [+0.0, +0.0] FAILS | -1.9 HURTS | 0.681 (a_T 1.00000)
global | aT0.7 | 0.870 | -1.4 [-1.7, -1.1] HURTS | +1.4 [+1.0, +1.8] WORKS | -2.8 HURTS | 0.726 (a_T 0.70015)
global | aT0.3 | 0.880 | -0.3 [-0.5, -0.1] FAILS | +3.2 [+3.0, +3.6] WORKS | -3.5 HURTS | 0.853 (a_T 0.29927)
global | aT0.03 | 0.882 | -0.0 [-0.0, +0.0] FAILS | +3.0 [+2.4, +3.7] WORKS | -3.0 HURTS | 1.776 (a_T 0.02998)

## 4.2 other rho
wd0 | +32.1 W / +4.3 W / -2.3 H | +0.8 W / -0.1 F / -0.1 F | 0 F / 0 F / 0 F | 0 F / 0 F / 0 F
aT0.9 | +29.7 W / +6.7 W / -2.7 H | +0.6 W / -0.2 F / -0.1 F | -7.1 H / -0.4 F / +0.7 W | +0.1 F / +0.1 F / +0.0 F
aT0.7 | +23.9 W / +5.1 W / -1.6 H | +0.4 U / -0.0 F / -0.1 F | -15.5 H / +2.3 W / +2.0 W | +0.6 W / +0.1 F / -0.0 F
aT0.5 | +11.0 W / +2.4 W / -1.1 H | +0.1 F / -0.1 F / +0.0 F | -24.0 H / +5.6 W / +3.3 W | +0.4 U / +0.3 U / +0.1 F
wd0.001 | +7.7 W / +2.3 W / -0.2 F | -0.0 F / -0.0 F / -0.0 F | -14.2 H / +9.4 W / +10.5 W | +0.6 W / +0.4 U / +0.0 F
aT0.1 | +1.6 W / +0.8 W / -0.1 F | +0.0 F / -0.0 F / -0.0 F | -7.2 H / +14.7 W / +8.8 W | +1.5 W / +0.1 F / +0.1 F
aT0.03 | +0.8 W / +0.1 F / +0.0 F | -0.0 F / -0.0 F / -0.0 F | -3.4 F / +16.8 W / +10.2 W | +3.9 W / +0.1 F / +0.3 F
wd0.01 | 0 F / 0 F / 0 F | 0 F / 0 F / 0 F | +5.6 U / +21.7 W / +10.2 W | +7.4 W / +0.0 F / +0.0 F
wd0.03 | 0 F / 0 F / 0 F | 0 F / 0 F / 0 F | +3.4 U / +15.4 W / 0 F | +5.8 W / +0.0 F / 0 F
rho 0.2 planted/global: max |mean| over the three pairs 0.485
  rho 0.05 Adv_A HURTS: global wd0 -2.3 [-3.6, -0.8] 2/10
  rho 0.05 Adv_A HURTS: global aT0.9 -2.7 [-3.6, -1.7] 1/10
  rho 0.05 Adv_A HURTS: global aT0.7 -1.6 [-2.2, -1.1] 0/10
  rho 0.05 Adv_A HURTS: global aT0.5 -1.1 [-1.6, -0.5] 1/10

## 4.3 int8
wd0 | .657/.895/.895/.915 | +23.8 W, 0 F | .879/.885/.885/.847 | +0.6 W, 0 F | .896/.894/.894/.757 | -0.2 F, 0 F
aT0.9 | .711/.917/.901/.920 | +19.0 W, -1.6 H | .883/.884/.887/.840 | +0.4 U, +0.2 F | .898/.892/.894/.746 | -0.5 F, +0.1 F
aT0.7 | .761/.939/.896/.932 | +13.4 W, -4.3 H | .882/.879/.887/.846 | +0.4 U, +0.8 W | .895/.889/.892/.761 | -0.2 F, +0.3 F
aT0.5 | .786/.927/.886/.937 | +9.9 W, -4.2 H | .887/.869/.889/.816 | +0.2 U, +2.0 W | .895/.890/.894/.758 | -0.2 F, +0.4 U
wd0.001 | .831/.891/.892/.934 | +6.1 W, +0.1 U | .888/.851/.886/.826 | -0.2 F, +3.5 W | .883/.854/.883/.744 | -0.0 F, +2.8 W
aT0.1 | .898/.786/.905/.920 | +0.7 U, +11.9 W | .881/.836/.881/.815 | +0.0 F, +4.5 W | .884/.864/.884/.754 | +0.0 F, +2.0 W
aT0.03 | .921/.739/.925/.904 | +0.4 U, +18.6 W | .880/.841/.880/.815 | +0.1 F, +3.9 W | .881/.862/.881/.788 | -0.0 F, +1.8 W
wd0.01 | .957/.635/.944/.787 | -1.2 H, +30.9 W | .842/.765/.842/.719 | +0.0 F, +7.8 W | .756/.719/.756/.680 | 0 F, +3.6 W
wd0.03 | .959/.525/.953/.536 | -0.6 H, +42.8 W | .668/.638/.668/.623 | 0 F, +3.0 W | .499/.499/.499/.499 | 0 F, 0 F
digits10 | +20.7 W, +19.3 W, +5.4 W, +1.4 W | 0 F, -2.9 H, +30.0 W, +43.0 W
planted | +1.1 W, +0.7 W, +0.1 U, -0.0 F | 0 F, +6.7 W, +24.5 W, +18.0 W
global | -2.1 H, -1.4 H, -0.3 F, +0.0 F | 0 F, +1.5 W, +3.3 W, +3.4 W
example digits10 wd0.01 seed 0: kfac-W bytes 4218 [8, 5, 5, 5, 5, 5] ; seedA bytes 4172 [7, 5, 5, 5, 5, 6] budget 4224
int8 bytes seed 0 decay 0 digits10 {'kfac-W': (4192, 0, 4224), 'seed': (4172, 8, 4224), 'seedA': (4172, 8, 4224), 'seedC': (4196, 32, 4224)}
int8 bytes seed 0 decay 0 planted {'kfac-W': (3489, 0, 3545), 'seed': (3541, 8, 3545), 'seedA': (3541, 8, 3545), 'seedC': (3517, 32, 3545)}
int8 bytes seed 0 decay 0 global {'kfac-W': (3537, 0, 3545), 'seed': (3545, 8, 3545), 'seedA': (3545, 8, 3545), 'seedC': (3525, 32, 3545)}

## 4.4 layer stats
digits10 | 0.198 / 0.198 / 0.516 | 0.518 / 0.088 / 0.088
planted | 0.294 / 0.294 / 0.547 | 0.565 / 0.054 / 0.137
global | 0.314 / 0.314 / 0.507 | 0.566 / 0.552 / 0.552
whitened rel erank90 (hidden means) outside the three excluded cells: min 0.047 max 0.093
   outside [0.044, 0.090]: digits10 aT0.9 [0.072, 0.077, 0.093]
   R plain erank above decay-0 dW: global wd0.03 0.552 > 0.314
rel_R digits10 [0.23, 0.241, 0.288, 0.396, 0.588, 0.873, 0.968, 1.0, 1.0]
rel_R planted [0.449, 0.456, 0.475, 0.515, 0.599, 0.827, 0.961, 1.0, 0.913]
rel_R global [0.569, 0.576, 0.589, 0.617, 0.803, 0.849, 0.964, 0.861, 1.005]

## 5 costs, 6 failures
values rows 6084 leftover mean 37.04 max 68
bytes_int8 rows 2028 leftover mean 46.73 max 128
nets 534 SGD 351 Adam grid 156 Adam tune 27 steps 1780000
CPU minutes 12.8
first 2026-12-24T15:45:31 last 2026-12-24T15:52:23
diverged 0
collapsed final 16 [('sgd', 'planted', 'wd0.03', 2), ('sgd', 'planted', 'wd0.03', 6), ('sgd', 'planted', 'wd0.03', 7), ('sgd', 'planted', 'wd0.03', 9), ('sgd', 'global', 'wd0.01', 0), ('sgd', 'global', 'wd0.01', 8), ('sgd', 'global', 'wd0.03', 0), ('sgd', 'global', 'wd0.03', 1), ('sgd', 'global', 'wd0.03', 2), ('sgd', 'global', 'wd0.03', 3), ('sgd', 'global', 'wd0.03', 4), ('sgd', 'global', 'wd0.03', 5), ('sgd', 'global', 'wd0.03', 6), ('sgd', 'global', 'wd0.03', 7), ('sgd', 'global', 'wd0.03', 8), ('sgd', 'global', 'wd0.03', 9)]
collapsed tune (val) 6 [('sgd', 'planted', 'wd0.03', 100), ('sgd', 'planted', 'wd0.03', 102), ('sgd', 'global', 'wd0.01', 100), ('sgd', 'global', 'wd0.03', 100), ('sgd', 'global', 'wd0.03', 101), ('sgd', 'global', 'wd0.03', 102)]
global wd0.03 max layer |W|_F over seeds 5.2374643163835146e-43

## EDGE cases (a mark statistic within 1e-9 of a threshold): [('hi vs 0', 0.0, {'mean': -0.027777552604675293, 'lo': -0.08333265781402588, 'hi': 0.0, 'n': 10, 'wins': 0, 'losses': 1})]

## MISMATCHES: 0 (rows / items compared: 121)
