# X41 same-size comparator table: result

Engineer Y6, 2026-12-28. **Description only: every set is exposed [E].** Nothing here passes or kills anything, and no number is generalization. Rules: `RULES.md` (sha256 27f88492…; sections 1–6 frozen before any run as 47d3d22b…, section 7 = the lead's MoGe-3 amendment, written before MoGe-3 ran).

**Status: all 8 new runs are complete and in the tables below.** MoGe-3 was added on 2026-12-29: its run had finished at 22:17 on 2026-12-28, just before the iLab login closed; see the section "MoGe-3".

## Setup (as run)
- **Protocol (X22):** the six public sets, 3,554 photos (`$VO/code/x22/list.json`, sha256 eeb3ded0…): NYUv2 654, KITTI 652, ETH3D 373 (locked scenes excluded), iBims-1 100, DDAD 1,000, HAMMER 775. Frame W (whole stored photo), level top (MoGe-like: most tokens; Uni: resolution level 9), cameras U (none) and K (the benchmark's); DA3METRIC-L K only. X (focal × 1.10, every 20th photo) as the positive control. DIODE not run (decided in RULES §2 before any number).
- **Runner:** `nextgen/evaluate.py` at commit 191fba2f (sha256 a035dfa4…) with `models.py` of 1179957f (4885e86e…), deployed to `$VO/code/ra_y6`; hashes logged by every job. Weights sha256-checked at load by `models.py` (MoGe-2 S/B against X34's `SMALL_SHA`, the other new names against `PINNED`); the `"checked": "no"` in `results/x41/meta.json` is evaluate.py's own flag for names outside x22's table, not a missing check.
- **Counting:** `nextgen/judge.py` (sha256 3030acf2…): photos equal within a place, places equal within a set, sets equal; 95% intervals from 10,000 redraws of whole places within each set, seed 20261223. Gains: size error and AbsRel `100(1 − cand/ref)` %, δ1 `cand − ref` in points; > 0 = the row's model is better. ▲ = interval above 0, ▼ = below 0.
- **Stored models were not rerun:** MoGe-2 L, MetricAnything PointMap, FoundationGeo-1.1, UniK3D-L, UniDepthV2-L (X22 records), Depth Pro 2 H (X36). Their records hold the size error only, so **AbsRel and δ1 are not measured for them, nor for `const`** (absent from those tables).
- **Hardware:** lab desktops cpp, perl, batch (and assembly for MoGe-3), each **NVIDIA GeForce RTX 4060 8 GB**, outside Slurm, 0 users logged in, idle GPU, `nice 10`.

## Checks
- **Parity (RULES §3), holds for both:** the X41 runner on 20 photos (every 20th of each set), cameras U and K, against the stored X22 records (RTX A6000). MoGe-2 L: 40/40 values, n_truth identical, n identical, median |Δe| .00005, max .00021. UniK3D-L: 40/40, identical n_truth and n, median .00010, max .00097 (thresholds .001 / .005).
- **Positive control X:** DA3METRIC-L gives e_X − e_K = ln 1.1 = .0953 on **all 179** X photos (max deviation < .0001), as do the stored Depth Pro 2 H records: the camera K reaches DA3. The other models move by .053–.083 (median), less than ln 1.1, as their X22 counterparts do (they use the camera only partly); description only.
- **No lost maps and no missing photos** for any of the 8 new runs (every model has a value on all 3,554 photos in each camera it ran). MoGe-3 ran U and K only (§7), so it has no X control.

## Parameters (counted: `sum(p.numel())` of the loaded network)
MoGe-2 ViT-S 35,103,656; **MoGe-2 ViT-B 104,743,592**; UniK3D ViT-S 35,436,684 / ViT-B 117,233,804; UniDepthV2 ViT-S 34,184,323 / ViT-B 114,421,379; DA3METRIC-L 334,171,394; MoGe-3 ViT-L 370,284,393 (refiner 39,382,849); MoGe-2 ViT-L 326,209,221; MetricAnything PointMap 326,209,221; FoundationGeo-1.1 312,997,735 (on CUDA, its code needs it); UniK3D-L 358,826,124; UniDepthV2-L 353,831,043. **Depth Pro 2 H: not counted.** `models.py` refuses to load it without the owner's written yes (licence guard, not bypassed); 872 M is the documented figure (X36 RULES, from its model card), shown as "872 (doc.)".

## Plain statements
- **Best same-size model (MoGe-2 S/B, UniK3D S/B, UniDepthV2 S/B):**
  - **With the camera (K), MoGe-2 ViT-B is clearly the best same-size model** on size error (.092), AbsRel (.130) and δ1 (.865). Its interval over each of the other five same-size models lies wholly on its side.
  - **Without the camera (U):**
    - AbsRel: **MoGe-2 ViT-B is clearly best** (.154).
    - Size error: ViT-B is best on the point estimate (.142) but **not separated** from UniK3D ViT-B (.143) and UniDepthV2 ViT-B (.165).
    - δ1: **UniK3D ViT-B is best on the point estimate** (.780) and not separated from ViT-B (.761).
  - The S models are behind ViT-B everywhere except U δ1 for UniK3D-S (not separated).
- **ViT-B against the large models, size error:**
  - **U:** MoGe-2 L (+12.9% [+1.7, +22.7]), MetricAnything (+26.3%), FoundationGeo (+19.4%), UniK3D-L (+20.4%), Depth Pro 2 H (+25.4%) and the trivial **MoGe-2 L + .0407** (+18.9% [+6.3, +30.0]) are all ahead of ViT-B. UniDepthV2-L is not separated (+3.7%).
    - The MoGe-2 L lead hangs on KITTI, ETH3D or iBims-1 (leaving any one out loses it). FoundationGeo's lead hangs on KITTI, and UniK3D-L's on KITTI or iBims-1.
  - **K:** ViT-B equals MoGe-2 L (−0.0% [−11.7, +10.9]).
    - Not separated from ViT-B: DA3METRIC-L (+8.8% [−2.4, +19.3]), UniK3D-L (+8.2%), FoundationGeo (−4.6%) and const (−6.4%).
    - Ahead of ViT-B: only Depth Pro 2 H (+22.2% [+11.0, +32.6]; 872 M, ~8× ViT-B).
    - Behind ViT-B: MetricAnything (−15.5%) and UniDepthV2-L (−18.1%).
- **MoGe-3 ViT-L (370 M, the new large MoGe):**
  - Size error: not separated from MoGe-2 L or from ViT-B in either camera (U .132, K .094).
  - δ1: ahead of ViT-B (U +5.0, K +2.6 points).
  - Without the camera it is behind `const` (−14.4%).
- **For the NEXTGEN "less" claim:**
  - The student's start, ViT-B (32% of MoGe-2 L's parameters), already matches every measured large model except Depth Pro 2 H on size error when K is given. MoGe-3 included: .094 against ViT-B's .092, not separated.
  - Without the camera it trails MoGe-2 L + .0407 by 18.9%, so the U gap is the one a smaller model must close.
  - All sets are exposed, so this is a description, not a test.

## Tables
Absolute marks: per-set values (point estimates) and the six-set mean with its 95% interval; gains over ViT-B and over `const` with intervals. Raw metres, frame W, level top, all 3,554 photos (generated by `code/x41_table.py` + `code/render.py` from `results/x41/records.jsonl.gz` + `records_moge3.jsonl.gz`; also in `tables_with_moge3.md`. `tables.md` / `tables.json` are the committed 7-run version; every row other than MoGe-3's is identical in both).

#### Camera U: size error \|e\| (raw, metres; frame W, level top; all 3,554 photos)

| Model | Params (M) | NYUv2 | KITTI | ETH3D | iBims-1 | DDAD | HAMMER | six-set mean [95% CI] | over ViT-B, % [CI] | over const, % [CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| MoGe-2 ViT-S | 35.1 | 0.104 | 0.240 | 0.153 | 0.169 | 0.157 | 0.198 | 0.170 [0.155, 0.185] | -19.9 [-31.8, -9.0] ▼ | -47.8 [-67.0, -32.8] ▼ |
| **MoGe-2 ViT-B** (start) | 104.7 | 0.076 | 0.177 | 0.129 | 0.132 | 0.135 | 0.202 | 0.142 [0.132, 0.151] | — | -23.3 [-42.8, -6.7] ▼ |
| UniK3D ViT-S | 35.4 | 0.105 | 0.087 | 0.273 | 0.102 | 0.157 | 0.380 | 0.184 [0.150, 0.220] | -29.9 [-54.6, -6.8] ▼ | -60.1 [-84.3, -38.2] ▼ |
| UniK3D ViT-B | 117.2 | 0.081 | 0.043 | 0.212 | 0.083 | 0.113 | 0.328 | 0.143 [0.119, 0.170] | -1.0 [-19.3, +15.0] | -24.5 [-39.9, -9.9] ▼ |
| UniDepthV2 ViT-S | 34.2 | 0.110 | 0.085 | 0.358 | 0.118 | 0.191 | 0.473 | 0.222 [0.185, 0.260] | -56.8 [-81.8, -32.2] ▼ | -93.3 [-122.6, -68.4] ▼ |
| UniDepthV2 ViT-B | 114.4 | 0.097 | 0.048 | 0.245 | 0.110 | 0.123 | 0.366 | 0.165 [0.136, 0.196] | -16.3 [-37.8, +2.6] | -43.4 [-65.3, -22.8] ▼ |
| MoGe-3 ViT-L | 370.3 | 0.063 | 0.160 | 0.095 | 0.131 | 0.129 | 0.213 | 0.132 [0.120, 0.145] | +7.2 [-2.8, +16.7] | -14.4 [-27.8, -3.4] ▼ |
| MoGe-2 ViT-L | 326.2 | 0.065 | 0.143 | 0.091 | 0.114 | 0.127 | 0.201 | 0.124 [0.108, 0.140] | +12.9 [+1.7, +22.7] ▲ | — |
| MetricAnything PointMap | 326.2 | 0.082 | 0.079 | 0.096 | 0.115 | 0.085 | 0.171 | 0.105 [0.088, 0.123] | +26.3 [+13.4, +37.9] ▲ | +9.2 [+3.4, +14.8] ▲ |
| FoundationGeo-1.1 | 313.0 | 0.063 | 0.076 | 0.158 | 0.090 | 0.146 | 0.154 | 0.114 [0.101, 0.129] | +19.4 [+9.9, +28.3] ▲ | +0.7 [-13.9, +12.5] |
| UniK3D ViT-L | 358.8 | 0.067 | 0.060 | 0.146 | 0.066 | 0.140 | 0.200 | 0.113 [0.096, 0.130] | +20.4 [+7.4, +32.7] ▲ | +1.8 [-10.8, +12.2] |
| UniDepthV2 ViT-L | 353.8 | 0.075 | 0.041 | 0.203 | 0.075 | 0.133 | 0.292 | 0.137 [0.115, 0.159] | +3.7 [-12.7, +18.8] | -18.7 [-33.2, -6.8] ▼ |
| Depth Pro 2 H | 872 (doc.) | 0.092 | 0.091 | 0.121 | 0.115 | 0.105 | 0.112 | 0.106 [0.097, 0.117] | +25.4 [+16.5, +32.8] ▲ | +8.0 [-4.1, +18.1] |
| MoGe-2 L + .0407 ln (const) | – | 0.058 | 0.108 | 0.098 | 0.101 | 0.140 | 0.186 | 0.115 [0.099, 0.134] | +18.9 [+6.3, +30.0] ▲ | — |

#### Camera U: AbsRel (raw, metres; frame W, level top; all 3,554 photos)

| Model | Params (M) | NYUv2 | KITTI | ETH3D | iBims-1 | DDAD | HAMMER | six-set mean [95% CI] | over ViT-B, % [CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| MoGe-2 ViT-S | 35.1 | 0.114 | 0.216 | 0.156 | 0.171 | 0.209 | 0.257 | 0.187 [0.168, 0.208] | -22.0 [-34.7, -10.6] ▼ |
| **MoGe-2 ViT-B** (start) | 104.7 | 0.090 | 0.169 | 0.145 | 0.137 | 0.180 | 0.199 | 0.154 [0.143, 0.163] | — |
| UniK3D ViT-S | 35.4 | 0.135 | 0.119 | 0.371 | 0.118 | 0.235 | 0.634 | 0.269 [0.205, 0.341] | -74.9 [-117.4, -37.1] ▼ |
| UniK3D ViT-B | 117.2 | 0.104 | 0.073 | 0.265 | 0.100 | 0.183 | 0.471 | 0.199 [0.159, 0.249] | -29.9 [-57.0, -6.9] ▼ |
| UniDepthV2 ViT-S | 34.2 | 0.140 | 0.122 | 0.533 | 0.134 | 0.275 | 0.777 | 0.330 [0.256, 0.409] | -115.1 [-161.2, -72.0] ▼ |
| UniDepthV2 ViT-B | 114.4 | 0.121 | 0.078 | 0.322 | 0.119 | 0.186 | 0.527 | 0.226 [0.179, 0.281] | -46.9 [-78.7, -19.5] ▼ |
| MoGe-3 ViT-L | 370.3 | 0.076 | 0.151 | 0.103 | 0.130 | 0.170 | 0.230 | 0.143 [0.128, 0.162] | +6.7 [-4.2, +16.0] |

#### Camera U: δ1 (raw, metres; frame W, level top; all 3,554 photos)

| Model | Params (M) | NYUv2 | KITTI | ETH3D | iBims-1 | DDAD | HAMMER | six-set mean [95% CI] | over ViT-B, points [CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| MoGe-2 ViT-S | 35.1 | 0.867 | 0.447 | 0.750 | 0.695 | 0.634 | 0.670 | 0.677 [0.643, 0.709] | -8.4 [-11.9, -4.8] ▼ |
| **MoGe-2 ViT-B** (start) | 104.7 | 0.939 | 0.691 | 0.809 | 0.798 | 0.698 | 0.629 | 0.761 [0.731, 0.793] | — |
| UniK3D ViT-S | 35.4 | 0.856 | 0.922 | 0.512 | 0.874 | 0.663 | 0.523 | 0.725 [0.674, 0.775] | -3.6 [-8.8, +1.4] |
| UniK3D ViT-B | 117.2 | 0.909 | 0.964 | 0.580 | 0.933 | 0.791 | 0.504 | 0.780 [0.737, 0.822] | +2.0 [-2.5, +6.1] |
| UniDepthV2 ViT-S | 34.2 | 0.856 | 0.885 | 0.401 | 0.811 | 0.573 | 0.354 | 0.647 [0.594, 0.701] | -11.4 [-16.3, -6.6] ▼ |
| UniDepthV2 ViT-B | 114.4 | 0.889 | 0.963 | 0.533 | 0.870 | 0.766 | 0.412 | 0.739 [0.695, 0.784] | -2.2 [-6.8, +2.1] |
| MoGe-3 ViT-L | 370.3 | 0.964 | 0.781 | 0.878 | 0.820 | 0.727 | 0.692 | 0.810 [0.779, 0.842] | +5.0 [+1.7, +8.4] ▲ |

#### Camera K: size error \|e\| (raw, metres; frame W, level top; all 3,554 photos)

| Model | Params (M) | NYUv2 | KITTI | ETH3D | iBims-1 | DDAD | HAMMER | six-set mean [95% CI] | over ViT-B, % [CI] | over const, % [CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| MoGe-2 ViT-S | 35.1 | 0.067 | 0.108 | 0.125 | 0.097 | 0.081 | 0.270 | 0.125 [0.104, 0.147] | -35.8 [-48.8, -23.5] ▼ | -27.6 [-44.2, -14.5] ▼ |
| **MoGe-2 ViT-B** (start) | 104.7 | 0.057 | 0.057 | 0.134 | 0.082 | 0.070 | 0.151 | 0.092 [0.078, 0.107] | — | +6.0 [-5.3, +15.5] |
| UniK3D ViT-S | 35.4 | 0.062 | 0.072 | 0.220 | 0.075 | 0.069 | 0.405 | 0.150 [0.119, 0.183] | -63.7 [-84.6, -42.8] ▼ | -53.8 [-78.3, -32.9] ▼ |
| UniK3D ViT-B | 117.2 | 0.055 | 0.091 | 0.147 | 0.067 | 0.068 | 0.340 | 0.128 [0.102, 0.156] | -39.4 [-53.1, -23.5] ▼ | -31.0 [-49.0, -12.8] ▼ |
| UniDepthV2 ViT-S | 34.2 | 0.073 | 0.079 | 0.272 | 0.079 | 0.067 | 0.478 | 0.175 [0.141, 0.208] | -90.1 [-115.5, -66.7] ▼ | -78.6 [-112.3, -52.5] ▼ |
| UniDepthV2 ViT-B | 114.4 | 0.068 | 0.075 | 0.169 | 0.079 | 0.069 | 0.344 | 0.134 [0.106, 0.164] | -45.7 [-64.5, -25.9] ▼ | -37.0 [-62.5, -12.7] ▼ |
| DA3METRIC-L (K only) | 334.2 | 0.056 | 0.070 | 0.128 | 0.055 | 0.033 | 0.160 | 0.084 [0.069, 0.099] | +8.8 [-2.4, +19.3] | +14.3 [-1.7, +26.5] |
| MoGe-3 ViT-L | 370.3 | 0.046 | 0.121 | 0.086 | 0.078 | 0.062 | 0.171 | 0.094 [0.078, 0.113] | -2.4 [-10.8, +6.1] | +3.8 [-3.1, +9.8] |
| MoGe-2 ViT-L | 326.2 | 0.050 | 0.088 | 0.094 | 0.079 | 0.061 | 0.179 | 0.092 [0.074, 0.113] | -0.0 [-11.7, +10.9] | — |
| MetricAnything PointMap | 326.2 | 0.106 | 0.108 | 0.091 | 0.090 | 0.054 | 0.187 | 0.106 [0.089, 0.126] | -15.5 [-25.2, -6.3] ▼ | -8.5 [-17.5, -1.4] ▼ |
| FoundationGeo-1.1 | 313.0 | 0.051 | 0.043 | 0.141 | 0.062 | 0.069 | 0.210 | 0.096 [0.077, 0.117] | -4.6 [-19.4, +8.6] | +1.7 [-13.4, +14.2] |
| UniK3D ViT-L | 358.8 | 0.046 | 0.038 | 0.109 | 0.053 | 0.048 | 0.212 | 0.084 [0.066, 0.102] | +8.2 [-2.9, +20.6] | +13.7 [-1.8, +26.3] |
| UniDepthV2 ViT-L | 353.8 | 0.053 | 0.065 | 0.140 | 0.057 | 0.078 | 0.258 | 0.109 [0.089, 0.129] | -18.1 [-30.0, -5.9] ▼ | -11.0 [-26.4, +1.2] |
| Depth Pro 2 H | 872 (doc.) | 0.084 | 0.033 | 0.085 | 0.070 | 0.056 | 0.101 | 0.071 [0.064, 0.080] | +22.2 [+11.0, +32.6] ▲ | +26.9 [+14.5, +37.5] ▲ |
| MoGe-2 L + .0407 ln (const) | – | 0.055 | 0.055 | 0.104 | 0.084 | 0.073 | 0.215 | 0.098 [0.079, 0.119] | -6.4 [-18.3, +5.0] | — |

#### Camera K: AbsRel (raw, metres; frame W, level top; all 3,554 photos)

| Model | Params (M) | NYUv2 | KITTI | ETH3D | iBims-1 | DDAD | HAMMER | six-set mean [95% CI] | over ViT-B, % [CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| MoGe-2 ViT-S | 35.1 | 0.089 | 0.130 | 0.146 | 0.118 | 0.166 | 0.374 | 0.170 [0.140, 0.205] | -31.2 [-45.0, -18.4] ▼ |
| **MoGe-2 ViT-B** (start) | 104.7 | 0.075 | 0.092 | 0.155 | 0.109 | 0.149 | 0.200 | 0.130 [0.112, 0.150] | — |
| UniK3D ViT-S | 35.4 | 0.089 | 0.091 | 0.290 | 0.097 | 0.152 | 0.644 | 0.227 [0.169, 0.296] | -75.0 [-109.4, -43.5] ▼ |
| UniK3D ViT-B | 117.2 | 0.077 | 0.099 | 0.179 | 0.086 | 0.143 | 0.500 | 0.181 [0.136, 0.233] | -39.0 [-58.4, -17.9] ▼ |
| UniDepthV2 ViT-S | 34.2 | 0.100 | 0.096 | 0.404 | 0.104 | 0.142 | 0.759 | 0.267 [0.201, 0.340] | -105.8 [-143.9, -69.5] ▼ |
| UniDepthV2 ViT-B | 114.4 | 0.090 | 0.089 | 0.217 | 0.094 | 0.134 | 0.489 | 0.186 [0.141, 0.237] | -42.8 [-65.9, -19.1] ▼ |
| DA3METRIC-L (K only) | 334.2 | 0.071 | 0.095 | 0.134 | 0.073 | 0.125 | 0.198 | 0.116 [0.100, 0.135] | +10.7 [+1.8, +19.2] ▲ |
| MoGe-3 ViT-L | 370.3 | 0.062 | 0.122 | 0.100 | 0.091 | 0.131 | 0.242 | 0.125 [0.100, 0.154] | +3.9 [-6.3, +13.2] |

#### Camera K: δ1 (raw, metres; frame W, level top; all 3,554 photos)

| Model | Params (M) | NYUv2 | KITTI | ETH3D | iBims-1 | DDAD | HAMMER | six-set mean [95% CI] | over ViT-B, points [CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| MoGe-2 ViT-S | 35.1 | 0.930 | 0.834 | 0.800 | 0.864 | 0.780 | 0.534 | 0.790 [0.750, 0.830] | -7.5 [-10.1, -4.9] ▼ |
| **MoGe-2 ViT-B** (start) | 104.7 | 0.962 | 0.918 | 0.793 | 0.909 | 0.823 | 0.786 | 0.865 [0.833, 0.895] | — |
| UniK3D ViT-S | 35.4 | 0.939 | 0.947 | 0.643 | 0.921 | 0.844 | 0.434 | 0.788 [0.743, 0.834] | -7.7 [-10.9, -4.4] ▼ |
| UniK3D ViT-B | 117.2 | 0.961 | 0.952 | 0.788 | 0.944 | 0.874 | 0.474 | 0.832 [0.786, 0.877] | -3.3 [-6.2, -0.3] ▼ |
| UniDepthV2 ViT-S | 34.2 | 0.926 | 0.945 | 0.548 | 0.897 | 0.852 | 0.291 | 0.743 [0.698, 0.794] | -12.2 [-16.2, -8.2] ▼ |
| UniDepthV2 ViT-B | 114.4 | 0.945 | 0.956 | 0.755 | 0.930 | 0.874 | 0.453 | 0.819 [0.773, 0.865] | -4.6 [-7.7, -1.5] ▼ |
| DA3METRIC-L (K only) | 334.2 | 0.970 | 0.919 | 0.833 | 0.962 | 0.864 | 0.752 | 0.883 [0.846, 0.918] | +1.8 [-0.2, +3.8] |
| MoGe-3 ViT-L | 370.3 | 0.974 | 0.913 | 0.910 | 0.934 | 0.858 | 0.757 | 0.891 [0.854, 0.923] | +2.6 [+1.0, +4.1] ▲ |

#### MoGe-3 ViT-L against MoGe-2 L and the same-size models (gain of MoGe-3, > 0 = MoGe-3 better; size error and AbsRel %, δ1 points)

| Camera | Mark | MoGe-3 six-set mean | vs MoGe-2 ViT-L | vs MoGe-2 ViT-S | vs MoGe-2 ViT-B (start) | vs UniK3D ViT-S | vs UniK3D ViT-B | vs UniDepthV2 ViT-S | vs UniDepthV2 ViT-B |
|---|---|---|---|---|---|---|---|---|---|
| U | size error \|e\| | 0.132 [0.120, 0.145] | -6.5 [-16.2, +1.3] | +22.6 [+14.2, +29.7] ▲ | +7.2 [-2.8, +16.7] | +28.5 [+13.4, +39.0] ▲ | +8.1 [-8.9, +22.1] | +40.8 [+29.3, +49.3] ▲ | +20.2 [+4.0, +33.0] ▲ |
| U | AbsRel | 0.143 [0.128, 0.162] | not measured | +23.5 [+16.8, +29.8] ▲ | +6.7 [-4.2, +16.0] | +46.7 [+34.4, +54.4] ▲ | +28.2 [+14.1, +40.4] ▲ | +56.6 [+47.1, +62.9] ▲ | +36.5 [+21.2, +48.3] ▲ |
| U | δ1 | 0.810 [0.779, 0.842] | not measured | +13.3 [+9.2, +17.1] ▲ | +5.0 [+1.7, +8.4] ▲ | +8.5 [+3.3, +13.8] ▲ | +3.0 [-1.1, +7.3] | +16.4 [+10.9, +22.0] ▲ | +7.2 [+3.0, +11.4] ▲ |
| K | size error \|e\| | 0.094 [0.078, 0.113] | -2.4 [-9.6, +3.7] | +24.6 [+17.6, +31.4] ▲ | -2.4 [-10.8, +6.1] | +37.5 [+29.5, +44.2] ▲ | +26.5 [+17.4, +33.5] ▲ | +46.1 [+39.2, +52.6] ▲ | +29.7 [+18.0, +38.6] ▲ |
| K | AbsRel | 0.125 [0.100, 0.154] | not measured | +26.7 [+20.6, +33.1] ▲ | +3.9 [-6.3, +13.2] | +45.1 [+36.5, +51.6] ▲ | +30.8 [+20.6, +38.6] ▲ | +53.3 [+45.9, +59.5] ▲ | +32.7 [+18.2, +42.8] ▲ |
| K | δ1 | 0.891 [0.854, 0.923] | not measured | +10.1 [+7.3, +12.9] ▲ | +2.6 [+1.0, +4.1] ▲ | +10.3 [+7.0, +13.8] ▲ | +5.9 [+2.7, +9.2] ▲ | +14.8 [+10.7, +18.8] ▲ | +7.2 [+4.0, +10.4] ▲ |

#### Best same-size model

- size error \|e\|, camera U: **MoGe-2 ViT-B (start)** (0.142) is best on the point estimate, not separated from UniK3D ViT-B, UniDepthV2 ViT-B.
- AbsRel, camera U: **MoGe-2 ViT-B (start)** (0.154) is clearly best (ahead of every other same-size model).
- δ1, camera U: **UniK3D ViT-B** (0.780) is best on the point estimate, not separated from MoGe-2 ViT-B (start).
- size error \|e\|, camera K: **MoGe-2 ViT-B (start)** (0.092) is clearly best (ahead of every other same-size model).
- AbsRel, camera K: **MoGe-2 ViT-B (start)** (0.130) is clearly best (ahead of every other same-size model).
- δ1, camera K: **MoGe-2 ViT-B (start)** (0.865) is clearly best (ahead of every other same-size model).

#### X camera (focal × 1.10) minus K, median e over the X photos (ln 1.1 = .0953 if metres are proportional to the focal)

| Model | photos | median | 10% | 90% | max \|· − ln 1.1\| |
|---|---:|---:|---:|---:|---:|
| DA3METRIC-L (K only) | 179 | 0.0953 | 0.0953 | 0.0953 | 0.0000 |
| Depth Pro 2 H | 179 | 0.0953 | 0.0953 | 0.0953 | 0.0000 |
| FoundationGeo-1.1 | 179 | 0.0757 | 0.0459 | 0.0935 | 0.0881 |
| MetricAnything PointMap | 179 | 0.0738 | 0.0486 | 0.0921 | 0.0726 |
| MoGe-2 ViT-L | 179 | 0.0797 | 0.0512 | 0.0982 | 0.0615 |
| **MoGe-2 ViT-B** (start) | 179 | 0.0815 | 0.0555 | 0.0998 | 0.0660 |
| MoGe-2 ViT-S | 179 | 0.0827 | 0.0546 | 0.0989 | 0.0810 |
| UniDepthV2 ViT-L | 179 | 0.0548 | 0.0397 | 0.0691 | 0.0727 |
| UniDepthV2 ViT-B | 179 | 0.0555 | 0.0379 | 0.0783 | 0.0732 |
| UniDepthV2 ViT-S | 179 | 0.0530 | 0.0305 | 0.0769 | 0.0762 |
| UniK3D ViT-L | 179 | 0.0619 | 0.0524 | 0.0708 | 0.0519 |
| UniK3D ViT-B | 179 | 0.0655 | 0.0462 | 0.0751 | 0.0598 |
| UniK3D ViT-S | 179 | 0.0604 | 0.0403 | 0.0787 | 0.0715 |

## MoGe-3 (lead amendments, RULES §7 and §8): complete, in the table
- **Run:** started 20:48:46 EST on desktop **assembly** (RTX 4060 8 GB, 0 users, idle GPU), fp32, 3 refinement steps, cameras U and K (no X), all 3,554 photos, hard timeout 12,600 s.
- **300-photo rule:** t(1) = 50 s, t(179) = 310 s → r = 1.46 s/photo. At 303 photos (470 s) the projected total was **5,456 s, below the cap**, so the run continued.
- **It finished on its own before the login closed:**
  - log: `DONE moge3 0 3554 photos 5285 s`, then `== moge3 exit 0 seconds 5326 photos 3554 end 2026-12-28T22:17:32`;
  - records file last written 22:17:19.
  - So the session drop (seen at 22:26) came after the end of the run. Only the job's final output to my terminal was lost.
  - **No resume was needed:** §8's resume script `code/moge3_resume.sh` was never deployed or run.
- **Timeline of the access gap:**
  - 22:26: the iLab login was found closed;
  - 22:44: the lead's §8 ruling was recorded;
  - checks every 10 minutes until the 6-hour limit found no login;
  - about 04:55 on 2026-12-29: the owner logged in;
  - 04:56: log and records read.
- **Records:** 7,108 lines (3,554 photos × U, K), no lost maps, no missing photos. In `results/x41/records_moge3.jsonl.gz`, beside the committed `records.jsonl.gz`, which was not changed. Its meta is in `results/x41/meta_moge3.json`, the log in `logs/assembly_moge3.log`.
- **Its log has one extra line:** `FlexGEMM: autotune started … after 100 calls with the same key` (the refiner's Triton kernels tuning themselves once; not an error).
- **Results** (tables above; description only, all sets exposed):
  - **Size error, U:** .132 [.120, .145]. Not separated from MoGe-2 L (−6.5% [−16.2, +1.3]) or from ViT-B (+7.2% [−2.8, +16.7]). Behind `const` (−14.4% [−27.8, −3.4]).
  - **Size error, K:** .094 [.078, .113]. Not separated from MoGe-2 L (−2.4%), ViT-B (−2.4%) or `const` (+3.8%).
  - **δ1:** ahead of ViT-B in both cameras (U +5.0 points [+1.7, +8.4]; K +2.6 [+1.0, +4.1]).
  - **AbsRel:** not separated from ViT-B (U +6.7%, K +3.9%).
  - **Same-size models:** MoGe-3 is ahead of every S model and of UniDepthV2 ViT-B on every mark and camera. Against UniK3D ViT-B it is ahead on every mark and camera except U size error (+8.1% [−8.9, +22.1]) and U δ1 (+3.0 [−1.1, +7.3]), where it is not separated.
  - **Against MoGe-2 L,** AbsRel and δ1 are not measured, because the stored X22 records hold e only.

## Budget and timings (RTX 4060 numbers only)
Wall time of each desktop job, loading included. These are times of the whole harness, which is dominated by photo reading, x25's loader cut and scoring on the CPU. They are not network speeds (for those see `nextgen/EXTRA_MODELS.md`, same GPU type).

| Job | Desktop | Wall s | of which photo loop s |
|---|---|---:|---:|
| parity moge2 (20 photos, U K) | cpp | 55 | 24 |
| parity unik3d (20 photos, U K) | cpp | 37 | 14 |
| moge2_vitb (U K X) | cpp | 2,042 | 2,027 |
| moge2_vits (U K X) | cpp | 1,616 | 1,610 |
| unik3d_s (U K X) | perl | 1,142 | 1,119 |
| unik3d_b (U K X) | perl | 1,461 | 1,450 |
| unidepth_v2_s (U K X) | batch | 1,123 | 1,101 |
| unidepth_v2_b (U K X) | batch | 1,440 | 1,428 |
| da3metric_l (K X) | batch | 653 | 637 |
| parameter counts on CUDA (FoundationGeo, MoGe-3) | perl | 35 | – |
| **sum (cap 4 GPU-h = 14,400 s)** | | **9,639 = 2.68 GPU-h** | |
| moge3 (U K; own cap +3.5 GPU-h = 12,600 s) | assembly | **5,326 = 1.48 GPU-h** | 5,285 |

Parameter counts on CPU (perl, 108 s) used no GPU.

## Deviations and notes
1. **Parity moved from `python` to `cpp`.** The first parity launch on desktop `python` was refused by the queue's own check (GPU 100%, 7.4 GB: another engineer's `train_student.py` smoke under the same account). Nothing was loaded there, and the run moved to `cpp`.
2. **`cpp` queue stopped for the amendment.** The queue was stopped during `moge2_vitb`, before the MoGe-3 timing run that §7 superseded, and `moge2_vits` ran from a new queue on `cpp`. So the §5 output `moge3_timing.jsonl.gz` does not exist. Four desktops were in use at once while MoGe-3 ran (allowed by §7).
3. **Depth Pro 2 H parameters were not measured.** `models.py` licence guard; not bypassed.
4. **Warnings from the Uni models.** They print warnings about missing optional compiled operators (KNN, xFormers; for UniDepth also EdgeGuidedLocalSSI, a loss). The UniK3D-L parity holds in this environment. UniDepthV2 has no parity check (RULES §3 named two models).
5. **Extra output file.** `results/x41/tables.json` (the full output of x41_table.py: per-set intervals, left-one-set-out words, sets-as-sample, all same-size pairs) was added to the outputs that RULES lists.
6. **Exposure.** Every set is exposed [E]. ETH3D's locked scenes are excluded by the list. Places follow the X22 records.

## Files
- `RULES.md`, `RULES.sha256`, `RULES.sha256.before_amendment`
- `code/`: `queue.sh`, `moge3_job.sh`, `moge3_resume.sh` (§8; not needed), `parity_list.json`, `x41_table.py` (now takes several record files joined by commas and adds `moge3_pairs`), `render.py`, `params.py`
- `params.json`, `tables.md` (7 runs, as committed), `tables_with_moge3.md` (all 8)
- `logs/`: desktop job outputs, scrubbed of the login name
- `research_autonomy/results/x41/`:
  - `records.jsonl.gz`: the 7 new runs, 47,455 lines (as committed)
  - `records_moge3.jsonl.gz`: MoGe-3, 7,108 lines; `meta_moge3.json`; `tables_with_moge3.json` (all 8 runs)
  - `parity_records.jsonl.gz`
  - `meta.json`
  - `tables.json`
  - `SHA256.txt`
- Remote scratch: `/common/users/$USER/x41_tmp` (logs, tmp) and `$VO/results/x41*`.
