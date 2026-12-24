# K42: result (one look, 2026-12-23)
**A description. No mark, no PASS, no KILL.** Rules: `AMENDMENT_1.md`. Choices made before the score: `NOTES.md`. All numbers: `result.json`.

## In short
- On these seven exposed sets, the constant +.0407, chosen on C1's stop sites, lowers MoGe-2's size error by **7.9% [5.4, 10.8]**.
- The constant chosen on the other six sets lowers it by 4.2% [0.8, 8.7]. The constant chosen on the scored photos (hindsight) lowers it by 9.0% [5.5, 13.8].
- 18 published runs were compared with MoGe-2 plus .0407 (column B). The interval is above 0 for 2, includes 0 for 3 and is below 0 for 13.

**What may not be done with this:** K42 cannot support or close an idea, change a mark, choose a model or a constant, or be cited about C1. It covers size error only, not AbsRel or delta1. "One constant is worth as much as a new method" may not be written from K42.

## What was asked
Published models are compared with MoGe-2 by their size error. How do the comparisons look when MoGe-2 also gets one fixed constant?

| Word | Formula | Example |
|---|---|---|
| Size error of a photo | e = ln(predicted depth / truth), median per photo. Below 0 = too near | 1.8 m predicted, 2.0 m true: e = -.105 |
| Error of a model | mean \|e\|: photos equal in a site, sites equal in a set, sets equal | six sets at .10, one at .24: .84 / 7 = .12 |
| Gain | 100 x (1 - error of the model / error of the reference). Below 0 = worse | `metricanything_pointmap` .112, MoGe-2 .141: 1 - .112 / .141 = +20.6% |
| Constant k | the k with the lowest mean \|e + k\| | three equal photos need +.3, +.1, -.2: k = +.1 |

| Number | Model | Reference |
|---|---|---|
| A | raw | MoGe-2 raw |
| B | raw | MoGe-2 plus .0407 |
| C | plus its own constant from the other six sets | MoGe-2 plus its own constant from the other six sets |
| D, hindsight | plus its own constant from the scored photos | MoGe-2 plus its own constant from the scored photos |

In C and D every model has its own constants. They are not shared.

## Data
- **Seven sets:** published per-photo results of `hljiang/DIMED` at `4e0fb8cb` (`experiments/R1/PROTOCOL.md`). 19 runs without a camera, MoGe-2 (`moge2`) included, so 18 comparisons. `metric3d_v2` and `metricanything_depthmap` are left out, because they got the true camera.
- **Same 4,325 photos in all 19 runs**, none missing or invalid. Locked ETH3D scenes were dropped while reading. No Block B file was opened. No model was run.

| | NYUv2 | KITTI | ETH3D | iBims-1 | DDAD | DIODE | HAMMER | ZEDD | RELLIS-3D | FIORD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Photos | 654 | 652 | 373 | 100 | 1,000 | 771 | 775 | 46 | 200 | 92 |
| Sites | 157 | 28 | 10 | 100 | 50 | 20 | 7 | 46 | 20 | 4 |

- **Gate 1 sets** (the last three): `experiments/R2/gate1_records/`, no-camera runs of MoGe-2 and the four members only.
- **Brackets** are 95% site intervals from 2,000 draws. Fitted constants are fitted again in every draw. The .0407 is not.

## 1. MoGe-2 plus one constant, against MoGe-2 (raw error .141)
| Constant added to MoGe-2 | Chosen on | Error | Gain, % |
|---|---|---:|---:|
| +0.0407 | C1's stop sites, outside these seven sets | 0.130 | +7.9 [+5.4, +10.8] |
| +0.0406 to +0.0831 | the other six sets | 0.135 | +4.2 [+0.8, +8.7] |
| +0.0637 | **hindsight:** the scored photos | 0.129 | +9.0 [+5.5, +13.8] |

| Left-out set | NYUv2 | KITTI | ETH3D | iBims-1 | DDAD | DIODE | HAMMER |
|---|---:|---:|---:|---:|---:|---:|---:|
| Constant from the other six | +0.0831 | +0.0406 | +0.0760 | +0.0624 | +0.0723 | +0.0547 | +0.0608 |

## 2. The 18 published runs, gain in %
Order: families as in the ruling, small to large. **Not sorted by any result.** Sizes of one family are not separate methods.

| Family | Run | Raw error | A | B | C | D, hindsight |
|---|---|---:|---:|---:|---:|---:|
| Depth Pro | `depth_pro` | 0.282 | -99.4 [-133.2, -70.1] | -116.5 [-154.7, -83.6] | -118.8 [-160.6, -85.5] | -110.0 [-146.5, -79.1] |
| Depth Pro 2 | `depthpro2_s` | 0.175 | -24.1 [-40.8, -10.0] | -34.7 [-53.9, -19.3] | -30.4 [-50.0, -14.7] | -35.8 [-55.3, -20.2] |
|  | `depthpro2_b` | 0.159 | -12.4 [-22.5, -1.4] | -22.0 [-33.1, -10.7] | -20.3 [-32.9, -8.8] | -23.5 [-35.5, -11.9] |
|  | `depthpro2` | 0.128 | +9.1 [+1.7, +15.4] | +1.3 [-7.1, +8.1] | +4.4 [-4.5, +11.5] | +0.4 [-8.2, +7.7] |
|  | `depthpro2_h` | 0.108 | +23.7 [+17.0, +29.3] | +17.1 [+8.6, +24.3] | +19.6 [+10.5, +26.8] | +16.4 [+7.0, +24.0] |
| FoundationGeo | `foundationgeo` | 0.125 | +11.3 [+0.7, +20.2] | +3.7 [-8.3, +13.7] | +5.8 [-6.6, +15.3] | +3.3 [-8.6, +13.2] |
| MetricAnything | `metricanything_pointmap` | 0.112 | +20.6 [+14.7, +26.8] | +13.8 [+8.4, +19.3] | +17.5 [+10.9, +24.3] | +14.6 [+9.1, +20.5] |
| other MoGe-2 | `moge2_vits` | 0.182 | -29.0 [-40.8, -18.9] | -40.0 [-54.8, -28.5] | -26.8 [-39.7, -16.8] | -27.5 [-40.3, -17.7] |
|  | `moge2_vitb` | 0.158 | -12.0 [-22.5, -1.9] | -21.6 [-35.2, -8.8] | -14.6 [-27.9, -2.0] | -12.3 [-23.7, -1.2] |
|  | `moge2_vitl_normal` | 0.141 | +0.2 [-4.2, +4.3] | -8.4 [-15.8, -2.1] | +2.4 [-1.6, +6.3] | +2.7 [-1.0, +6.5] |
| MoGe-3 | `moge3` | 0.149 | -5.4 [-12.6, +0.9] | -14.4 [-24.4, -5.8] | -4.5 [-11.9, +1.6] | -2.2 [-7.6, +3.1] |
|  | `moge3_vitg` | 0.144 | -1.8 [-8.7, +4.6] | -10.5 [-19.3, -2.4] | +0.7 [-7.4, +7.6] | -0.7 [-8.8, +6.6] |
| UniDepthV2 | `unidepth_v2_vits` | 0.241 | -71.0 [-93.0, -49.6] | -85.6 [-110.0, -62.9] | -77.0 [-101.5, -55.4] | -78.9 [-102.6, -57.8] |
|  | `unidepth_v2_vitb` | 0.193 | -36.6 [-56.3, -18.9] | -48.3 [-69.5, -29.3] | -48.1 [-68.8, -29.9] | -46.1 [-66.4, -27.7] |
|  | `unidepth_v2` | 0.158 | -11.9 [-24.2, -0.6] | -21.5 [-35.0, -9.5] | -19.9 [-33.6, -8.2] | -19.7 [-33.0, -8.3] |
| UniK3D | `unik3d_vits` | 0.205 | -45.2 [-62.6, -28.1] | -57.7 [-76.8, -39.5] | -55.2 [-75.0, -37.2] | -57.0 [-76.6, -39.6] |
|  | `unik3d_vitb` | 0.159 | -12.6 [-26.2, -0.3] | -22.3 [-36.7, -9.2] | -24.1 [-38.9, -10.2] | -23.2 [-36.9, -10.3] |
|  | `unik3d` | 0.124 | +11.9 [+2.3, +21.0] | +4.3 [-5.7, +13.8] | +10.2 [+0.4, +19.3] | +7.6 [-2.0, +16.4] |

**Reading B, with the ruling's meaning**
- **Interval includes 0:** `depthpro2`, `foundationgeo`, `unik3d`. Where B is near 0, the model's lead on these sets is no larger than that of one constant. This does not show that the model learned only a constant. The intervals are wide: they reach up to +8.1, +13.7 and +13.8, so a real lead is not ruled out.
- **Interval above 0:** `depthpro2_h` and `metricanything_pointmap`. They beat one constant here, not elsewhere.
- **Interval below 0:** the other 13. Their raw size error on these sets is higher than that of MoGe-2 plus .0407.

Errors and constants behind C and D:

| Run | Error with constant C | Error with constant D | C constants, lowest to highest | D constant |
|---|---:|---:|---:|---:|
| `moge2` | 0.135 | 0.129 | +0.0406 to +0.0831 | +0.0637 |
| `depth_pro` | 0.296 | 0.270 | +0.0444 to +0.1313 | +0.0771 |
| `depthpro2_s` | 0.176 | 0.174 | -0.0310 to -0.0086 | -0.0182 |
| `depthpro2_b` | 0.163 | 0.159 | -0.0133 to +0.0185 | +0.0044 |
| `depthpro2` | 0.129 | 0.128 | +0.0046 to +0.0210 | +0.0098 |
| `depthpro2_h` | 0.109 | 0.107 | +0.0043 to +0.0199 | +0.0087 |
| `foundationgeo` | 0.127 | 0.124 | +0.0058 to +0.0283 | +0.0169 |
| `metricanything_pointmap` | 0.112 | 0.110 | +0.0175 to +0.0359 | +0.0265 |
| `moge2_vits` | 0.172 | 0.164 | +0.0628 to +0.1115 | +0.0916 |
| `moge2_vitb` | 0.155 | 0.144 | +0.0451 to +0.1055 | +0.0759 |
| `moge2_vitl_normal` | 0.132 | 0.125 | +0.0506 to +0.0943 | +0.0713 |
| `moge3` | 0.141 | 0.131 | +0.0548 to +0.1071 | +0.0810 |
| `moge3_vitg` | 0.134 | 0.129 | +0.0456 to +0.0818 | +0.0658 |
| `unidepth_v2_vits` | 0.239 | 0.230 | -0.1030 to -0.0465 | -0.0746 |
| `unidepth_v2_vitb` | 0.200 | 0.188 | -0.0730 to -0.0260 | -0.0492 |
| `unidepth_v2` | 0.162 | 0.154 | -0.0552 to -0.0174 | -0.0386 |
| `unik3d_vits` | 0.210 | 0.202 | -0.0620 to -0.0190 | -0.0373 |
| `unik3d_vitb` | 0.168 | 0.158 | -0.0410 to +0.0027 | -0.0180 |
| `unik3d` | 0.121 | 0.119 | -0.0520 to -0.0309 | -0.0398 |

## 3. Gate 1 step: 5 of 19 models
Each model gets its constant from all seven sets. Gains in %, per set, no average over the three. "Raw against raw MoGe-2" is an addition of the builder, not in the ruling; it changes no other number.

| Set | Run | Constant | Error raw | Error with constant | With its constant against itself raw | Raw against raw MoGe-2 (addition) | Both with constant, against MoGe-2 |
|---|---|---:|---:|---:|---:|---:|---:|
| ZEDD | `moge2` | +0.0637 | 0.388 | 0.341 | +11.9 [+8.3, +16.5] | - | - |
|  | `metricanything_pointmap` | +0.0265 | 0.291 | 0.277 | +4.7 [+1.9, +8.6] | +25.0 [+18.2, +32.1] | +18.9 [+11.5, +26.1] |
|  | `foundationgeo` | +0.0169 | 0.391 | 0.376 | +3.9 [+1.0, +7.1] | -0.9 [-22.7, +17.4] | -10.1 [-37.4, +11.4] |
|  | `unidepth_v2` | -0.0386 | 0.271 | 0.285 | -5.3 [-10.7, -1.3] | +30.1 [+10.3, +45.9] | +16.4 [-5.8, +34.0] |
|  | `unik3d` | -0.0398 | 0.289 | 0.296 | -2.6 [-7.7, +1.4] | +25.4 [-4.2, +46.9] | +13.2 [-17.9, +36.9] |
| RELLIS-3D | `moge2` | +0.0637 | 0.234 | 0.172 | +26.7 [+20.2, +33.5] | - | - |
|  | `metricanything_pointmap` | +0.0265 | 0.171 | 0.194 | -13.7 [-21.0, -6.6] | +27.0 [+11.2, +41.0] | -13.3 [-50.3, +12.4] |
|  | `foundationgeo` | +0.0169 | 0.106 | 0.110 | -3.8 [-11.0, +0.5] | +54.6 [+43.9, +63.2] | +35.7 [+15.4, +49.9] |
|  | `unidepth_v2` | -0.0386 | 0.244 | 0.211 | +13.5 [+8.0, +18.4] | -4.0 [-24.3, +13.2] | -22.7 [-57.8, +1.3] |
|  | `unik3d` | -0.0398 | 0.110 | 0.096 | +12.8 [+4.6, +20.1] | +53.0 [+40.8, +63.2] | +44.0 [+27.6, +56.3] |
| FIORD | `moge2` | +0.0637 | 0.083 | 0.072 | +13.8 [-31.7, +40.8] | - | - |
|  | `metricanything_pointmap` | +0.0265 | 0.127 | 0.111 | +12.6 [+6.0, +20.0] | -52.4 [-70.2, -23.1] | -54.6 [-138.3, +15.2] |
|  | `foundationgeo` | +0.0169 | 0.097 | 0.096 | +1.3 [-8.0, +15.9] | -16.5 [-109.2, +30.3] | -33.4 [-76.4, +7.6] |
|  | `unidepth_v2` | -0.0386 | 0.162 | 0.165 | -1.8 [-11.1, +21.9] | -94.4 [-191.6, +9.0] | -129.7 [-410.9, +0.2] |
|  | `unik3d` | -0.0398 | 0.136 | 0.152 | -11.9 [-31.9, +12.0] | -63.2 [-144.3, +21.8] | -111.9 [-330.3, -4.3] |

- The constant +.0637, chosen on the seven exposed sets, lowers MoGe-2's size error by 11.9% [8.3, 16.5] on ZEDD and by 26.7% [20.2, 33.5] on RELLIS-3D. On FIORD it is 13.8% [-31.7, 40.8], so the direction is open.
- For each of the four members, its own constant has a gain above 0 on some of these sets and below 0 on others.
- FIORD has 4 sites and RELLIS-3D is one campus. The FIORD intervals are rough and probably too narrow.

## Deviations and open points
| Point | What happened |
|---|---|
| Code not in git | `code/x4_constant.py` and `NOTES.md` were not committed before the score. I was not allowed to use git for changes. The md5 values below stand in for it. **Still to do: commit** |
| Doubt about .0407 | B treats .0407 as known. Its own uncertainty is not in the interval |
| .0469 | Not scored. It is C1's constant refitted at MoGe-2's normal setting. Nobody asked for it in writing before the score, and it cannot be added to this look now |
| Printed header | The program's header for C and D reads like one shared constant. The calculation is right; the table above has the clear wording |
| Python | The project's `.venv`, as the task said, not the shared environment of AGENTS.md section 1 |
| Checks after the score | Photos and sites counted again; every gain worked out again from the stored errors (no difference). No second score, no changed code |

Nothing else differs from the ruling.

## What it shows and does not show
- **Shows:** size errors of 19 published runs on seven exposed sets, with and without one constant. Nothing more.
- **Does not show** how any of these models or constants does on new photos. Claim 2 needs a registered test on data that none of these constants has seen.
- 18 runs x 4 numbers were looked at, with no correction, because nothing is tested.
- All seven sets are exposed, and their makers or the model builders may have tuned on them. The three Gate 1 sets are spent.
- HAMMER has 7 sites and ETH3D 10, so their part of the intervals is rough.
- Column A is not news: raw size errors of 17 of the 19 runs were already in `experiments/R1/r10b_attack.json`. There photos are equal within a set, here sites are equal.

## Run record
- **Self test:** passed right before the score. **Score:** run once, 2026-12-23 12:49 EST, exit 0, 18 s, 819 MB, one process on the Mac's CPU. Python 3.14.8, numpy 2.5.1. Seeds: 0 for the seven sets, 1 for Gate 1. Git HEAD `9d2b60b`, with the script untracked.
- **Input check:** the published files give exactly the raw errors that R1 stored on 2026-12-22 for those 17 runs (difference 0). `moge2_vitl_normal` and `moge3_vitg` have no older value to compare with. The files lie in a temporary folder that a restart may clear.

```sh
source ../.venv/bin/activate
python code/x4_constant.py selftest
python code/x4_constant.py score /private/tmp/claude-501/s/926784174036/scratchpad/dimed experiments/X4/K42/result.json
```

| File | md5 |
|---|---|
| `code/x4_constant.py` (same before and after) | `0f981ad6929583edf68295b26b795d0e` |
| `code/c1_score.py` | `937384a78dfa5c0acbfd548e41fbce8c` |
| `experiments/R1/r10_dimed.py` | `e681c0bfd3f798d6f8614fa7d0c2e2ca` |
| `gate1_records/zedd.jsonl.gz` | `0d0008c818ea3d0eabdf8c18cdeb23da` |
| `gate1_records/rellis.jsonl.gz` | `e0dc99e7575dca28ee6402ed4cbf1a02` |
| `gate1_records/fiord.jsonl.gz` | `8b22640bc125f96b7de4849cc4a46d98` |
| `experiments/X4/K42/result.json` | `a1302b20032453c010991b8f19566081` |
