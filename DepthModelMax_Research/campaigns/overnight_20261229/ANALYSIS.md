# Overnight results (seed 0 unless said; dev AbsRel raw, camera unknown)

## Run 1: detail12 with MoGe-2's shape terms x 5 (`detail12_moge5`, old photos, 03:30)
0.224 against `detail12` 0.234: -0.010 (95 % -0.019 to -0.001), 4.3 %: under the 5 % bar.  Shape 0.099 / 0.136 against
0.107 / 0.149 (-7.4 % / -8.8 %; -0.0105, -0.015 to -0.006): under the 8 % bar on ARKit, over it on Hypersim, so not a
"shape gain" by the rule.  Against the MoGe-2 copy read its best way (0.217): +0.007 (-0.007 to +0.022), neither beaten
nor matched; shape still behind (+0.006, +0.002 to +0.009).  Hypersim raw 0.184 against the copy's 0.192, ARKit 0.264
against 0.242.  22.9 M weights against 35.1 M.  Opus predicted .225.

Where the rest is (ARKit dev, raw / signed log size bias; after the result, so a hint, not a test):
photos under 1 m (91 of 300): ours 0.430 / +0.27, copy (own readout) 0.394 / +0.15; photos over 1 m: ours 0.191 / -0.01,
copy 0.203 / -0.07.  Our design is ahead on the farther photos and loses on close-ups, which it sizes too big.

One wrong label: ARKit dev photo 47895666/368861.194 is a whole washing machine labelled at 0.11 m.  Every model fails
it.  It and the two other photos nearer than 0.3 m make 0.012 of each dev score; without them ours 0.212, the copy 0.209.
It stays in every score.

## Test A: one size constant per model, fitted on 360 new rooms (protocol "calibrated"; 03:45)
| | size offset there | constant | dev raw, plain -> calibrated |
|---|---:|---:|---|
| detail12_moge5 | +0.038 +- 0.011 | -0.085 | 0.2240 -> 0.2172 |
| detail12 | +0.025 +- 0.011 | -0.070 | 0.2341 -> 0.2309 |
| copy, better readout | -0.050 +- 0.011 | -0.015 | 0.2172 -> 0.2159 |
| detail_vitb | -0.003 +- 0.010 | -0.030 | 0.2087 -> 0.2074 |

Calibrated, ours and the copy are level (0.2172 against 0.2159).  The offset is just under the 0.04 set for "real".  Ours
gains much more from the constant than the copy does: the score charges too-large harder, and our loss does not.
## Test B: the grey border
At 0.8 on the grey canvas our predicted size moves -0.01 (ARKit) and -0.04 (Hypersim), the copy's +0.11 and +0.10.  Not
the cause of our offset on real photos.

## Run 2: detail12 on all photos (`detail12_all`, plain loss, 04:03)
ARKit 24,099 photos of 407 rooms (from 6,649 of 47), Hypersim 6,780 of 113 scenes (from 2,400); same 8,000 steps.
0.2106 against `detail12` 0.2341: -0.024 (95 % -0.042 to -0.006), 10 %.  ARKit 0.272 -> 0.221 (better in 24 of 30
rooms), Hypersim 0.196 -> 0.200 (1.9 % worse, inside the 2 % limit), so the data rule says: use all photos.
ARKit under 1 m 0.444 -> 0.332, over 1 m 0.197 -> 0.173; signed size +0.069 -> +0.015.  The new rooms removed most of
the too-large guessing.  The MoGe-2 copy has not run on all photos yet, so this is not a comparison with it.
The 360 rooms of Test A are training rooms for all-photo models: a size constant fitted there is no longer held out.

## The camera guess is where we lose outside the training cameras (04:10-04:25)
NYU (diagnostic only): `detail12` 0.228 with the camera guessed, 0.154 with it given; the copy 0.144 / 0.143.  Mean log
error of the guessed focal: NYU ours +0.24 to +0.27, copy +0.10 to +0.12; DIODE indoor (narrow lens) all about -0.35.
Development cannot show this: its cameras are the training cameras.
Test C (development photos, `remote/camera.py`): blur alone raises our guess by +0.08 to +0.13 (copy +0.01): H-blur is
supported.  A 1.3x centre cut (ideal +0.26) moves ours +0.09 to +0.18, the copy +0.02; 0.8 on grey (ideal -0.22) moves
ours -0.21 to -0.28, the copy -0.02 to -0.06.  The copy barely reads the lens and guesses about 0.9, which happens to
suit NYU (0.83); ours reads it, partly from marks our own augmentation leaves (enlarged photos are blurrier).

Cause in the data (`frames.fit`): upright ARKit photos, 57 % of the real training photos, were cut to landscape and
enlarged 1.33x, so their focal length is longer (fx/W 1.11 against 0.83) and they are softer.
Controls measured before the camera runs (04:37; `rtx4080/analysis/camera_screen.json`), `detail12_all` / copy:
Gaussian blur (never trained on) moves the guessed focal +0.21 / +0.01 to +0.03, size +0.03 to +0.12 / -0.01 to -0.03,
and raw from 0.221, 0.200 to 0.290, 0.274 / 0.242, 0.192 to 0.239, 0.205.  With sharpness matched, a 1.3x cut (ideal
+0.26) moves our guess only +0.05 to +0.07 (copy +0.01 to +0.02): neither model reads the lens from what is in the
picture, and ours reads sharpness instead.

## Run 3: MoGe-2's terms x 5 on all photos (`detail12_moge5_all`, 05:16, 73 min)
0.1967 against `detail12_all` 0.2106: -0.014 (95 %% -0.026 to -0.004).  Shape 0.109 against 0.121 (-10 %%, both sets;
-0.012, -0.015 to -0.009).  By the rule this is the recipe.  Known camera 0.194.  NYU unchanged (0.234 guessed, 0.133
given).  Not yet compared with a copy on the same photos (`moge_s_all` is training).

## Run 4: the MoGe-2 copy on all photos (`moge_s_all` + fitted readout, 07:18): the first fair comparison
| seed 0, camera guessed | weights / GFLOP | dev raw | shape | size (ARKit, Hypersim) | camera given | NYU guessed / given |
|---|---|---:|---:|---|---:|---|
| ours `detail12_moge5_all` | 22.9 M / 89 | 0.1967 | 0.1086 | 0.168, 0.109 | 0.194 | 0.234 / 0.133 |
| copy, fitted readout (the bar) | 35.1 M / 351 | 0.1973 | 0.1054 | 0.194, 0.107 | 0.188 | 0.122 / 0.135 |

Ours minus the bar: raw -0.0006 (95 %% by scene -0.012 to +0.012): level.  By the registered rule it is not yet "matches"
(upper end +0.0124 against +0.011), and seed 1 of both and the confirmation set are still to come.  Shape +0.0031
(+0.0014 to +0.0048): the copy is better; size -0.012 (-0.023 to -0.001): ours is better.  Error per edge pixel is
higher (ARKit 0.186 against 0.171, Hypersim 0.218 against 0.193; flat 0.090 / 0.087 and 0.117 / 0.115), but edge pixels
are only 2.3 % and 6.7 % of the picture, so they carry about a third of the gap (ARKit 0.0004 of 0.0033, Hypersim 0.0016
of 0.0031) and flat areas the rest.  (This corrects the first version of this entry, which put the gap at the edges;
Opus caught it.)  Outside
the training cameras the copy is far better (NYU 0.122 against 0.234 with the camera guessed).

## Run 5: blurred training passes (`detail12_moge5_blur_all`, 08:18, 60 min; control `detail12_moge5_all`)
| seed 0 | dev raw | shape | Gaussian blur: size change, raw | NYU guessed / given | iBims | DIODE |
|---|---:|---:|---|---|---:|---:|
| without blur | 0.1967 | 0.1086 | +0.085, 0.254 | 0.234 / 0.133 | 0.143 | 0.309 |
| with blur | 0.1977 | 0.1060 | +0.004, 0.202 | 0.149 / 0.117 | 0.138 | 0.280 |

All three conditions of stage 5 hold (raw +0.5 %%, shape -2.4 %%, both within 2 %% worse; size change 0.004 < 0.03; blurred
raw 0.202 < 0.254), so it is the recipe.  On clean development photos it changes nothing measurable (raw +0.001, 95 %%
-0.007 to +0.011).  On NYU, which took no part in the choice, the guessed-camera error falls from 0.234 to 0.149 (the
unblurred copy: 0.122), and with the camera given 0.133 to 0.117 (copy 0.124 to 0.135).  It still reads the lens from
content only weakly (sharpness-matched 1.3x cut: +0.12 on ARKit, +0.04 on Hypersim, ideal +0.26).

## Run 6: depth without the focal multiplied in fails (`detail12_metric_all`, 08:48; control `detail12_all`)
Raw 0.2098 against 0.2106, shape 0.1247 against 0.1208 (+3.2 %, over the 2 % limit), Gaussian blur still moves size
+0.064 (limit 0.03; control +0.078).  Rejected.  NYU 0.233 with or without the camera: keeping the guessed focal out of
the depth does not help, because the network learns the same soft-photo cue in the size itself.  The cure was in the
training photos, not in the wiring.

## Run 7: the copy with the same blur (`moge_s_blur_all`, 10:47): the like-for-like pair, seed 0
| camera guessed | weights / GFLOP | dev raw | shape | NYU guessed / given | iBims | DIODE |
|---|---|---:|---:|---|---:|---:|
| ours `detail12_moge5_blur_all` | 22.9 M / 89 | 0.1977 | 0.1060 | 0.149 / 0.117 | 0.138 | 0.280 |
| copy `moge_s_blur_all` (its own readout is the lower) | 35.1 M / 351 | 0.1971 | 0.1061 | 0.139 / 0.119 | 0.136 | 0.306 |

Ours minus copy: raw +0.0006 (95 % by scene -0.019 to +0.020), shape -0.0001 (-0.005 to +0.004), size -0.010 (-0.024 to
+0.005).  Level on everything measured; one seed, so no verdict.  The shape gap of the unblurred pair (+0.0031) is gone:
ours improved with blur (0.109 -> 0.106), the copy did not change (0.105 -> 0.106).
The interval is wider than the unblurred pair's (+-0.019 against +-0.012).  With 30 rooms and only 5 rendered scenes in
development, a match within 5 % (upper end below 0.011) may not be provable however good the model is; the limit stays
as registered, and the confirmation set (40 rooms, 20 scenes) remains a veto only.

## Run 8: our recipe, seed 1 (11:50): the raw score is noisy between identical runs
| `detail12_moge5_blur_all` | dev raw | shape | signed size, ARKit / Hypersim | NYU guessed / given | Gaussian, iBims, DIODE |
|---|---:|---:|---|---|---|
| seed 0 | 0.1977 | 0.1060 | +0.035 / +0.034 | 0.149 / 0.117 | iBims 0.138, DIODE 0.280 |
| seed 1 | 0.2230 | 0.1068 | +0.089 / +0.051 | 0.151 / 0.118 | iBims 0.141, DIODE 0.278 |

Both trained normally (no skipped steps).  Shape and the outside sets repeat closely; the raw score differs by 0.025,
nearly all of it one shift in judged size on the development rooms (seed 1 minus seed 0, ARKit: +0.054 in log size).
Consequences, to read all of tonight with:
- A raw difference of a few percent between two single runs is inside this noise.  That covers "blur costs nothing", the
  seed-0 "level" of ours and the copy, and the raw part of the MoGe-2-terms gain (its 10 % shape gain is far outside the
  shape noise and stands).
- The stage-6 interval resamples rooms only and does not include this run-to-run noise; the rule that each seed's own
  difference must also clear the bound is the only guard.  The seed spread will be reported beside the verdict.
- Whether the copy is as noisy is not yet known (its seed 1 is training).

## Two-seed reading (13:49): level, not proven within 5 %  (interim; stage 6 ends at seed 2)
`verdict_2seeds.json`, written by `remote/verdict.py` as registered.

| camera guessed | seed 0 | seed 1 | mean |
|---|---:|---:|---:|
| ours `detail12_moge5_blur_all`, raw | 0.1977 | 0.2230 | 0.2104 |
| copy, lower readout per seed, raw | 0.1971 (own) | 0.1984 (fitted) | 0.1978 |
| copy, own readout, raw | 0.1971 | 0.2335 | 0.2153 |
| copy, fitted readout, raw | 0.1973 | 0.1984 | 0.1979 |

Difference +0.0126 (95 % by room/scene -0.005 to +0.032; by seed +0.001, +0.025).  Shape +0.0005 (-0.003 to +0.004),
size error -0.002 (-0.017 to +0.015).  The upper end is above +0.011, so no "matches".
The copy's own readout swings as much as ours (0.197 -> 0.234); its fitted readout does not (0.197 -> 0.198), and the
registered rule takes the lower of the two for the copy each seed, which we have no counterpart for.

## Run 9: our recipe, seed 2 (14:49)
| `detail12_moge5_blur_all` | dev raw | shape | camera given | NYU | iBims | DIODE |
|---|---:|---:|---:|---:|---:|---:|
| seed 0 | 0.1977 | 0.1060 | 0.1871 | 0.149 | 0.138 | 0.280 |
| seed 1 | 0.2230 | 0.1068 | 0.2033 | 0.151 | 0.141 | 0.278 |
| seed 2 | 0.2046 | 0.1087 | 0.1960 | 0.156 | 0.136 | 0.291 |
| mean | 0.2084 | 0.1072 | 0.1955 | 0.152 | 0.138 | 0.283 |

The copy's seed 2 (first run keeping averaged weights beside) started 14:49; the three-seed verdict follows it.

## The raw gap is a lean towards "too big" (15:40, measured on a Mac copy of the weights; `why_20261228/scripts/size_lean.py`)
Mean over photos of s = median log(predicted / true), camera guessed; last column divides by exp(mean s), which uses the
development truth: diagnosis only.
| | ARKit lean / mean abs s / raw -> without lean | Hypersim lean / mean abs s / raw -> without lean |
|---|---|---|
| ours s0 | +0.035 / 0.163 / 0.216 -> 0.208 | +0.034 / 0.111 / 0.180 -> 0.170 |
| ours s1 | +0.089 / 0.178 / 0.244 -> 0.216 | +0.051 / 0.130 / 0.202 -> 0.184 |
| ours s2 | +0.060 / 0.170 / 0.225 -> 0.209 | +0.023 / 0.117 / 0.185 -> 0.179 |
| copy s0 | -0.019 / 0.185 / 0.216 -> 0.219 | +0.024 / 0.108 / 0.178 -> 0.173 |
| copy s1 | +0.035 / 0.213 / 0.295 -> 0.288 | +0.003 / 0.105 / 0.173 -> 0.172 |
Our per-photo size error is no larger than the copy's; it leans positive in all three runs, and the lean moves with the
seed.  Per-photo signed errors of the two models correlate 0.85.  The Mac copy reproduces the GPU scores within 0.001.

## Development verdict of stage 6, three paired seeds (16:55): level, not proven within 5 %
`verdict_3seeds.json`.  Copy readout per seed: own, fitted, fitted.
| camera guessed | seed 0 | seed 1 | seed 2 | mean |
|---|---:|---:|---:|---:|
| ours, raw | 0.1977 | 0.2230 | 0.2046 | 0.2085 |
| copy (lower readout), raw | 0.1971 | 0.1984 | 0.2031 | 0.1996 |

Ours minus copy, raw +0.0089 (95 % by room/scene -0.004 to +0.023; by seed +0.001, +0.025, +0.002): the upper end is
above +0.011.  Shape +0.0008 (-0.002 to +0.003): level.  Size error -0.006 (-0.019 to +0.006).  NYU (diagnostic) ours
0.152, copy 0.130.  With one fixed copy readout instead: own -0.003 (-0.023 to +0.015), fitted +0.009 (-0.005 to +0.024);
the reading is the same.  Ours 22.9 M weights / 89 GFLOP, copy 35.1 M / 351.  Confirmation set not scored (checkpoint 8).

Averaged weights, first pair (copy seed 2, last -> averaged): own raw 0.2038 -> 0.2023, shape 0.1073 -> 0.1062, NYU
0.129 -> 0.126; fitted raw 0.2031 -> 0.2020, shape 0.1075 -> 0.1064, NYU 0.126 -> 0.121.  Our pairs: seeds 3 and 4.

## Stage 8a: centring (18:20; size/focal constants from 2 untouched photos per training room)
Fresh check, our seed 3 (run not seen before the rule): raw 0.2107 -> 0.1946, camera given 0.1926 -> 0.1963 (+1.9 %, limit
2 %): **kept as a standard step**.  DIODE 0.274 -> 0.300.  Averaged weights, our first pair: 0.2107 -> 0.2078.

Seeds 0-2, camera guessed (the fix was chosen after looking at these; a separate protocol, never in place of stage 6):
| | raw | camera given | NYU | iBims | DIODE |
|---|---:|---:|---:|---:|---:|
| ours | 0.2085 | 0.1955 | 0.152 | 0.139 | 0.283 |
| ours centred | 0.1943 | 0.1972 | 0.133 | 0.145 | 0.309 |
| copy own | 0.2115 | 0.1935 | 0.132 | 0.138 | 0.321 |
| copy own centred | 0.2134 | 0.1962 | 0.136 | 0.138 | 0.318 |
| copy fitted | 0.1996 | 0.1941 | 0.129 | 0.140 | 0.329 |
| copy fitted centred | 0.2046 | 0.2008 | 0.141 | 0.137 | 0.317 |

`verdict_centred_3seeds.json` (lower readout per seed): 0.1943 against 0.2030, -0.0087 (-0.019 to +0.002): "matches".
Centring makes the copy slightly worse, so the stricter reading is ours centred against the copy as it is: 0.1943
against 0.1995, about 3 % lower, level.  The confirmation set stays unscored: the rule asks for a recipe registered
before its runs, and these runs came first.

## The finest local loss term barely runs (21:20; found by gpt-6.3-astra, measured by the lead)
`why_20261228/scripts/local_patches.py`, 24 rendered training photos, the loss grid our code uses (every 2nd pixel, 240x320):
| MoGe term | patches with the 32 points the loss requires | median points |
|---|---:|---:|
| patch_4 | 100 % | 2549 |
| patch_16 | 96.5 % | 185 |
| patch_64 | 5.6 % | 13 |
The pinned loss drops smaller patches and still divides by all 4,096, so level 64 has about 1/18 of its intended weight.
Ours and the copy share it, on rendered photos only, where most of the shape gap to released MoGe-2 ViT-S lies (Hypersim
0.124 against 0.056; ARKit 0.091 against 0.074).  Not yet tested: whether restoring it improves shape.  Existing variants
must stay as they are (queued comparisons); a fix goes in new variant names.

## Stage 8b verdict (21:32): not adopted, on the margin test alone (`experiments/gate_still/result.json`)
| mean of seeds 0-2 | raw by seed | raw | shape | camera given | NYU | DIODE | 3 px margin, size change by seed |
|---|---|---:|---:|---:|---:|---:|---|
| without | 0.198 0.223 0.205 | 0.2085 | 0.1072 | 0.1955 | 0.152 | 0.283 | -0.064 -0.070 -0.071 |
| `--still 0.5` | 0.187 0.194 0.193 | 0.1911 | 0.1070 | 0.1929 | 0.132 | 0.312 | -0.021 -0.019 -0.022 |

Passed: raw 8.3 % lower (5 % needed), both sets lower, shape, camera given.  Failed: margin under 0.02 in every seed
(0.021, 0.019, 0.022).  As registered, `--still` is **not adopted**, and the queue keeps the old recipe.  Against the
MoGe-2 copy without untouched photos: -0.0085 (-0.019 to +0.003); not a registered comparison.

## Corrections from the second review (22:00; `why_20261228/reviews/WHERE_opus.md`)
- The released MoGe-2 ViT-S shape figures are not like for like with ours (wider training that includes our two sources,
  3,600 tokens).  The gap is about 1.2x on ARKit and 2.2x on Hypersim, not 1.6x.
- The dead patch_64 term is real, but perfect detail finer than 16 px would improve shape only 2-5 %: not run alone.
- More Hypersim: the last download stopped at 93 of 150 because the pool of usable scenes ran out.  191 more eligible
  scenes have tilt-shift cameras, which our preparation does not handle (`hypersim_work`, hypersim.log).  Rerunning
  `more_data.py` in place would also empty the present frames.jsonl.

## Stage 10: a faster encoder learning rate is clearly worse (01:03, 12-30)
| ours, seed 0, still views, 8,000 steps | raw | shape | ARKit shape | Hypersim shape |
|---|---|---|---|---|
| encoder 1e-5 (seeds 0-2 mean) | 0.1911 | 0.1070 | 0.0913 | 0.1227 |
| encoder 3e-5 | 0.2052 | 0.1178 | 0.0990 | 0.1366 |

Development photos, camera guessed.  Lower is better.  The other sets moved the same way (NYU 0.153, DIODE indoor 0.325).
1e-4 was stopped at the start; 3e-6 runs instead, to learn whether the usual rate is already too high.
3e-6 (03:07): raw 0.1891, shape 0.1074, ARKit 0.0930, Hypersim 0.1217: no change.  The encoder's rate is not a lever.

## Stage 11: more rendered rooms, one seed (02:06, 12-30)
| development, camera guessed; lower is better | 113 rooms (seeds 0-2 mean, spread) | 267 rooms (seed 0) | change |
|---|---|---|---|
| raw | 0.1911 (0.0039) | 0.1868 | -2 % |
| shape, both | 0.1070 (0.0010) | 0.1022 | -4.5 % |
| shape, rendered (Hypersim) | 0.1227 (0.0019) | 0.1118 | -8.9 % |
| shape, real (ARKit) | 0.0913 (0.0011) | 0.0925 | +1.3 % |
| scene size, rendered | 0.115 (0.011) | 0.113 | none |
| NYU (diagnostic) | 0.132 (0.004) | 0.142 | +8 % |

Passes the screen.  The shape gain is about what the second review projected; the size gain it projected did not appear.

## Stage 11, three seeds: more rendered rooms adopted (05:13, 12-30)
| development, camera guessed; lower is better | 113 rooms | 267 rooms | change | seed spread before |
|---|---|---|---|---|
| raw | 0.1911 | 0.1936 | +1.3 % | 0.0039 |
| shape, both | 0.1070 | 0.1021 | -4.6 % | 0.0010 |
| shape, rendered | 0.1227 | 0.1128 | -8.1 % | 0.0019 |
| shape, real | 0.0913 | 0.0914 | none | 0.0011 |
| scene size, rendered / real | 0.115 / 0.164 | 0.116 / 0.163 | none | 0.012 / 0.005 |
| NYU / iBims / DIODE indoor (diagnostic) | 0.132 / 0.145 / 0.312 | 0.139 / 0.144 / 0.295 | +5 / -1 / -5 % | |

A real gain in shape on rendered rooms, nowhere else.

## The MoGe-2 copy on the same rooms, seed 0 (07:14, 12-30; provisional, one copy run)
| development, camera guessed | ours, 3 seeds | ours s0 | copy s0, its lower readout | copy s0 before the rooms |
|---|---|---|---|---|
| raw | 0.1936 | 0.1868 | 0.2096 | 0.1992 |
| shape | 0.1021 | 0.1022 | 0.0994 | 0.1041 |
| scene size, rendered | 0.116 | 0.113 | 0.141 | 0.117 |

The rooms helped the copy's shape about as much as ours (-4.5 % and -4.6 %), so the gain is the data's, not our
design's, and shape stays level with the copy slightly ahead.  Ours reads lower on raw because the copy's scene size got
worse; one run, and identical repeats differ by up to 0.025 in raw.  Its seeds 1 and 2 are queued.

## Stage 12: twice the training on the rooms list, two paired seeds (11:16 on 12-30): under the bar
Our model, last weights, camera guessed; error means lower is better.  "Clean" leaves out the two rendered test scenes
whose building also has training rooms.
| | 8,000 steps | 16,000 steps | change | bar |
|---|---:|---:|---:|---:|
| shape, real rooms | 0.0916 | 0.0867 | -5.4 % | -8 % |
| shape, rendered rooms | 0.1132 | 0.1052 | -7.1 % | -8 % |
| shape, rendered rooms, clean | 0.1180 | 0.1112 | -5.8 % | -8 % |
| raw, mean of both | 0.1944 | 0.1915 | -1.5 % | not worse |
| raw, clean | 0.1924 | 0.1934 | +0.5 % | not worse |

The rule of stages 7b and 12 is **not met**: 8,000 steps stays the length for comparisons.  The gain is nevertheless in
the same direction in every pairing: both 16,000-step seeds are ahead of both 8,000-step seeds on shape, on real rooms,
rendered rooms and the clean subset.  So longer training buys some shape, about 5-7 % for twice the hours, and raw error
does not move.  Seen beside it, not part of the rule: NYU 0.1395 -> 0.1325, iBims 0.1469 -> 0.1349.

## Stage 13: our model on a DINOv2-B encoder, seed 0 (13:06 on 12-30): the screen passes
Rooms list, still views, 8,000 steps, camera guessed, last weights.  87.8 M parameters against 22.9 M.
| | ViT-S, seeds 0-2 | ViT-B, seed 0 | change |
|---|---:|---:|---:|
| shape, mean of both sets | 0.1021 | 0.0849 | -17 % |
| shape, real rooms | 0.0914 | 0.0742 | -19 % |
| shape, rendered rooms | 0.1128 | 0.0955 | -15 % |
| shape, rendered rooms, clean | 0.1172 | 0.1082 | -8 % |
| raw, mean of both | 0.1936 | 0.1695 | -12 % |
| raw, clean | 0.1935 | 0.1790 | -8 % |

Registered bar (shape <= 0.0980, neither set 2 % worse, raw <= 0.1975): met, also without the shared buildings (shape
0.091 against 0.104).  Seeds 1 and 2 queued, as the rule says.  The bigger model gains much more from the shared buildings
than the small one does, so the clean rendered figure is the one to quote.  Beside it: NYU 0.1393 -> 0.1294 (diagnostic).
This is the largest gain of any change in the round, but it is not a smaller-than-MoGe-2 model: the copy has 35.1 M, and
no copy of that size class has been trained to set against it.

## Stage 11, the primary comparison, three seeds each (17:25, 12-30): **matches**, not beats
Ours ViT-S (22.9 M) against the MoGe-2 ViT-S copy (35.1 M), both on the rooms list, 8,000 steps, last weights, camera
guessed; `remote/verdict.py --margin-share 0.05`; files `rtx4080/verdict_stage11_{all,clean}.json`.
| | every development photo | without the two shared scenes |
|---|---|---|
| raw, ours by seed | 0.1868, 0.2019, 0.1921 | 0.1845, 0.2003, 0.1958 |
| raw, copy by seed (lower read-out) | 0.2096, 0.2113, 0.2082 | 0.2182, 0.2205, 0.2184 |
| raw, means | 0.1936 against 0.2097 | 0.1935 against 0.2190 |

Differences, ours minus copy, with the 95 % interval over rooms and the t-interval:
| | every development photo | without the two shared scenes |
|---|---|---|
| raw | -0.0161 [-0.0327, -0.0007], t [-0.0374, +0.0053] | -0.0255 [-0.0410, -0.0070], t [-0.0585, +0.0075] |
| shape | +0.0030 [+0.0008, +0.0051], t [+0.0002, +0.0057] | +0.0030 [-0.0000, +0.0059], t [-0.0034, +0.0094] |
| size | -0.0286 [-0.0445, -0.0142], t [-0.0489, -0.0084] | -0.0384 [-0.0535, -0.0224], t [-0.0669, -0.0100] |

- "matches": every seed favours ours on raw, and the upper end is below 5 % of the copy's mean.
- Not "beats": the room interval lies below zero on both readings, but the t-interval added in stage 16 (before the copy's
  seeds 1 and 2) crosses zero.  Under stage 6's rule as first written it would have read "beats"; the stricter rule stands.
- Shape: ours is 0.0030 (3 %) behind.  Scene size: ours is clearly better, and the raw lead comes from there.
- Limits: development photos; our recipe was chosen on them and the copy's was not tuned; the copy is our restricted
  re-implementation.  The sealed photos are unopened.

## Stage 14: the finest patch loss, our design (18:27, 12-30): fails the screen
`detail12_moge5_blur_fine`, seed 0, against our rooms seed 0.
| development, camera guessed; lower is better | rooms seed 0 | with the finest loss | change |
|---|---|---|---|
| shape, both (without shared scenes) | 0.1022 (0.1051) | 0.1035 (0.1055) | +1.3 % (+0.4 %) |
| shape, real / rendered | 0.0925 / 0.1118 | 0.0927 / 0.1142 | +0.2 % / +2.1 % |
| raw (without shared scenes) | 0.1868 (0.1845) | 0.1853 (0.1868) | -1 % (+1 %) |

Needed shape 3 % lower.  No effect we can detect, so our recipe stays; no repeats.  The copy's version runs next: its
result matters for fairness, since the copy lacked one of MoGe-2's own losses.

## Stage 14: the finest patch loss, the copy (20:40, 12-30): fails the screen on shape
| copy, seed 0, lower read-out | rooms | with the finest loss | change |
|---|---|---|---|
| shape (without shared scenes) | 0.0994 (0.1003) | 0.0995 (0.1007) | none |
| shape, real / rendered | 0.0886 / 0.1103 | 0.0871 / 0.1119 | -1.7 % / +1.5 % |
| raw (without shared scenes) | 0.2096 (0.2182) | 0.2042 (0.2083) | -2.6 % (-4.5 %) |

No recipe change.  Our rooms seed 0 (raw 0.1868) is still ahead of this fuller copy on the matched seed.  Two more seeds of
the fuller copy are queued at the end (PREREG addendum).

## Stage 13, three seeds (00:20, 12-31): the ViT-B encoder holds
| development, camera guessed, means of three seeds; lower is better | ViT-S (22.9 M) | ViT-B (87.8 M) | change |
|---|---|---|---|
| shape, both (without shared scenes) | 0.1021 (0.1043) | 0.0870 (0.0916) | -15 % (-12 %) |
| shape, real / rendered | 0.0914 / 0.1128 | 0.0746 / 0.0995 | -18 % / -12 % |
| raw (without shared scenes) | 0.1936 (0.1935) | 0.1777 (0.1851) | -8 % (-4 %) |
| NYU / iBims / DIODE indoor (diagnostic) | 0.139 / 0.144 / 0.295 | 0.118 / 0.138 / 0.313 | |

By seed, raw 0.1695 / 0.1774 / 0.1862: the first was the luckiest.  Shape is steady (0.0849 / 0.0883 / 0.0879).  The
bigger encoder buys shape; raw gains are smaller than the first run said.  Its opponent is the ViT-B copy (stage 15).

## Stage 16, reading A: equal training time (02:30, 12-31; secondary, chosen after 2 of our 3 seeds were seen)
Ours at 16,000 steps against the copy at 8,000, three seeds each, camera guessed, lower is better.
| | every development photo | without the two shared scenes |
|---|---|---|
| raw, ours / copy | 0.1918 / 0.2097 | 0.1923 / 0.2190 |
| raw difference [rooms], t | -0.0179 [-0.0347, -0.0006], [-0.0390, +0.0032] | -0.0267 [-0.0424, -0.0089], [-0.0521, -0.0013] |
| shape, ours / copy | 0.0966 / 0.0992 | 0.1001 / 0.1013 |
| shape difference [rooms] | -0.0025 [-0.0046, -0.0003] | -0.0012 [-0.0036, +0.0008] |
| verdict | matches | beats |

Every pair of seeds favours ours on raw, shape and size.  The word must hold on both readings, so it is "matches", not
"beats" (the t-interval on all photos reaches +0.0032).  Training seconds: ours 7,049 / 7,085 / 7,204, copy 6,986 /
7,230 / 6,993: 0.6 % longer on average, one pair 3 % longer.  Cannot open the sealed photos.

## Stage 16 screen: taught by the ViT-B model (03:45, 12-31): fails
`detail12_moge5_blur_taught`, seed 0, against our rooms three-seed means.
| development, camera guessed; lower is better | ours rooms | taught | change |
|---|---|---|---|
| shape, both (without shared scenes) | 0.1021 (0.1043) | 0.1049 (0.1053) | +2.7 % (+1 %) |
| shape, real / rendered | 0.0914 / 0.1128 | 0.0923 / 0.1174 | +1 % / +4 % |
| raw (without shared scenes) | 0.1936 (0.1935) | 0.1865 (0.1855) | within the seed spread |

Needed shape 4 % lower.  No repeats.  All four reviewers expected a gain.  A guess at why, not tested: the teacher was
trained on the same photos, so on them it repeats what the labels already say.

## Stage 16 screen: 1,600 image tokens (05:05, 12-31): fails
`detail12_moge5_blur_1600`, seed 0, against our rooms three-seed means.
| development, camera guessed; lower is better | 1,200 tokens | 1,600 tokens | change |
|---|---|---|---|
| shape, both (without shared scenes) | 0.1021 (0.1043) | 0.1052 (0.1087) | +3 % (+4 %) |
| shape, real / rendered | 0.0914 / 0.1128 | 0.0922 / 0.1183 | +1 % / +5 % |
| raw (without shared scenes) | 0.1936 (0.1935) | 0.1896 (0.1898) | within the seed spread |

Needed shape 3 % lower.  No repeats.  None of the three screens of our ViT-S (finest loss, taught, more tokens) helped.

## Stage 16, reading B: mirrored scoring (05:35, 12-31; secondary): matches, unchanged
Each photo and its mirror image, log depths averaged; three seeds each; the copy takes its better of mirrored or plain.
| | ours plain / mirrored | copy plain / mirrored |
|---|---|---|
| raw | 0.1936 / 0.1910 | 0.2097 / 0.2067 |
| shape | 0.1021 / 0.1012 | 0.0992 / 0.0982 |

Raw difference -0.0157, t [-0.0368, +0.0054] on all photos; -0.0254, t [-0.0564, +0.0055] without the shared scenes:
"matches" on both.  Both designs gain about 1 %; the earlier 120-photo hint that only ours gains did not hold.

## Stage 18: where does our relative geometry lose? (about 08:44, 12-31; ViT-S, rooms list, seeds 0-2): the registered rule says stop
`remote/geometry.py` on the development photos (300 real, 300 rendered), last weights, camera guessed (U), seeds averaged per
photo, scenes resampled for the intervals (`scripts/stage18_decision.py`; data and per-photo files in `rtx4080/analysis/
geometry_stage18/`).  The copy's readout per seed is the one with the lower raw error (seeds 0 and 1: fitted reference; seed 2:
its own readout, 0.2082 against 0.2083).  Mean squared log error e^2 by band; difference is ours minus the copy, so positive means ours is worse.
| | real rooms: ours / copy | difference [95 %] | rendered: ours / copy | difference [95 %] |
|---|---|---|---|---|
| global (whole-scene size) | 0.0513 / 0.0652 | -0.0139 [-0.0263, -0.0022] | 0.0207 / 0.0288 | -0.0081 [-0.0162, +0.0001] |
| coarse (80 px cells) | 0.01942 / 0.01921 | +0.00021 [-0.00094, +0.00135] | 0.01960 / 0.02088 | -0.00128 [-0.00285, -0.00000] |
| mid (20 px cells) | 0.00331 / 0.00328 | +0.00003 [-0.00010, +0.00016] | 0.00528 / 0.00496 | +0.00032 [+0.00009, +0.00062] |
| fine (below 20 px) | 0.00162 / 0.00145 | +0.00017 [+0.00010, +0.00023] | 0.00592 / 0.00534 | +0.00058 [+0.00023, +0.00104] |
| shape energy (coarse + mid + fine) | 0.02435 / 0.02394 | +0.00041 [-0.00088, +0.00168] | 0.03079 / 0.03118 | -0.00039 [-0.00229, +0.00156] |
| scale-aligned AbsRel (the shape score) | 0.0914 / 0.0880 | +0.0034 [+0.0009, +0.0060] | 0.1128 / 0.1103 | +0.0025 [-0.0011, +0.0059] |
| size (abs median log error) | 0.163 / 0.196 | -0.033 [-0.049, -0.017] | 0.116 / 0.141 | -0.025 [-0.051, +0.001] |
**Registered rule 1 is not met:** the shape-energy gap is positive in the real rooms and negative in the rendered ones, and both
intervals include zero.  So the gap in scale-aligned AbsRel (ours 3.9 % worse on real rooms, 2.3 % on rendered, the latter
not significant here) is **not visible as a squared log error**.  The fine share f of the registered rule is meaningless
(shape energy is about zero; the script prints 29.6): not used.  Verdict of the rule: **no challenger; the single next
experiment is registered separately (stage 20).**
Next to it, not part of the rule (exploratory, labelled so):
- Fine energy is higher for ours in both sets (about +11 % relative, intervals above zero), but it is 7 % (real) and 19 % (rendered)
  of the shape energy.  Coarse and mid are level or better.
- On true-depth jumps (pixels within 2 px of a log-depth step above 0.1; 1.9 % of real and 5.7 % of rendered pixels) our scale-aligned
  AbsRel is worse by 8.5 % (real) and 11.2 % (rendered); on smooth pixels by 3.6 % and 1.3 %.  The boundary condition of rule
  2 would have been met (excess over smooth: 4.9 and 9.9 points, at least 3 needed).  Splitting the AbsRel gap exactly: real rooms
  +0.0036 = boundary +0.0004 + smooth +0.0032; rendered +0.0025 = boundary +0.0013 + smooth +0.0013.  **Edges carry 12 % of the real-room gap
  and 50 % of the rendered one.**  Bringing the boundary pixels to the copy's level (not to zero) would lower our shape error by about 0.5 % (real) and 1.1 % (rendered),
  far from the 5 % target of stage 19.
- Jump F1 (predicted log-depth step above 0.1 between neighbouring pixels, within 2 px): ours 0.045 / 0.038, the copy 0.254 / 0.228.  This
  is partly the threshold: a step spread over several pixels never exceeds 0.1 between neighbours; not measured with a wider window.
- Surviving at 20 px cells: 81 % of the real-room gap (+0.0028 of +0.0034), 16 % of the rendered one.
- Camera given (oracle focal): our shape error does not change (as designed); the copy's improves slightly, so the gap grows
  (+0.0035 real, +0.0050 rendered, both intervals above zero).  The guess of the camera is not what costs us shape.
- Size and raw error: we are better (size -0.033 / -0.025, raw -0.011 / -0.021), as in the verdicts.
Smoke test note: I saw output for six real and six rendered photos of two models before the full run (only to check that it ran);
the rules were already written and are applied unchanged.

## Depth Pro copies: focal or shape? (audit tests 1 and 2, 12-31, existing files and CPU only)
Test 1 (`tests/test_depthpro_roundtrip.py`, run on the 4080's CPU because the Mac environment has no `timm`; no weights): with the network replaced
by an oracle that returns the exact canonical inverse depth and the true field of view, the copy's `predict` returns the true depth to under 1 %
(the cost of resizing to the network grid and back) with the camera estimated and given, the two agree to 1e-4, a focal 10 % too long makes
every depth exactly 10 % too long, and the loss target and loss are consistent (focal term 0, depth term under 2 % of the target's mean).
One of my first expectations in the test was wrong (I had the direction of the focal effect reversed); the code was right and the test was corrected.
So the representation and conversions of the copy are not the cause of its results (this supports audit item 2.1 and 1.2 by execution, not only by reading).

Test 2 (`scripts/depthpro_focal_split.py`; first-round runs `depthpro_s*`, `moge_s`, 8,000 steps, seed 0, one run each, development photos plus NYU as an
exposed diagnostic; intervals resample scenes; positive = Depth Pro copy worse; data in `analysis/depthpro_focal_split.json`):
| set, run | raw U / raw K | focal cost (U - K) [95 %] | gap to MoGe-2 copy, camera given [95 %] | shape gap (scale-aligned) [95 %] |
|---|---|---|---|---|
| ARKit dev (30 scenes), depthpro_s | .343 / .293 | +.050 [+.018, +.085] | +.053 [+.029, +.078] | +.041 [+.035, +.048] |
| ARKit dev, no focal branch | .291 / .288 | +.003 [-.021, +.028] | +.048 [+.024, +.073] | +.043 [+.037, +.049] |
| ARKit dev, one ViT | .306 / .281 | +.025 [-.003, +.055] | +.041 [+.020, +.063] | +.041 [+.036, +.048] |
| Hypersim dev (5 scenes only), depthpro_s | .276 / .261 | +.015 [-.024, +.054] | +.071 [+.029, +.100] | +.069 [+.041, +.096] |
| Hypersim dev, no focal branch | .250 / .251 | -.001 [-.005, +.003] | +.060 [+.012, +.111] | +.063 [+.034, +.093] |
| Hypersim dev, one ViT | .255 / .246 | +.009 [-.022, +.044] | +.056 [+.021, +.084] | +.058 [+.033, +.083] |
| NYU (215 scenes; diagnostic), depthpro_s | .238 / .173 | +.065 [+.053, +.076] | +.036 [+.029, +.044] | +.039 [+.036, +.042] |
Reading (observed): the shape gap to the MoGe-2 copy is +0.04 AbsRel on ARKit and NYU and +0.06-0.07 on the rendered set, every interval above zero, and it is the same
for all three Depth Pro variants; with the true camera the raw gap is almost the same size.  An oracle focal removes 0.00-0.065 of raw error
(significant only for the jointly trained `depthpro_s`: +.050 on ARKit, +.065 on NYU), which is 36 % of its raw gap on ARKit and 58 % on NYU but 15 % on the
rendered set (not significant, five scenes); for the other two variants it removes 0-17 % (or nothing).  The conclusion of the audit stands, now with intervals:
**the Depth Pro copies' deficit is mainly relative geometry; the focal estimate adds a secondary cost for the jointly trained variant.**
Limits: one run per variant at one seed; the comparison copy is the older `moge_s` first-round run, not the rooms recipe; five rendered scenes.
Not run: audit tests 3-6 (clamp fractions, per-term gradients, frozen-feature token-budget probe, released-model re-scoring with K); no Depth Pro training in this campaign
so far, as the brief asks, because the baseline's shape deficit is not yet explained or repaired (a bigger token grid per crop is the first thing to screen, see PRIOR_ART / audit 2.4).

## Scale or shape: our model against the MoGe-2 copy (observed, three seeds each, existing runs; `scripts/size_decomposition.py`, data `analysis/size_decomposition.json`)
Protocol: rooms recipe (8,000 steps, ViT-S), development photos, both models' own read-outs, three seeds averaged per photo, paired per photo, intervals from scenes resampled with replacement (2,000 draws; 30 real-room scenes, 5 rendered scenes;
only five rendered scenes, so those intervals are wide).  size = |median log(pred / true)| of a photo (the global scale), shape = scale-aligned AbsRel, raw = AbsRel.  "copy - ours" > 0 means ours is better.
| measure | camera | ARKit rooms (30 scenes): ours / copy, copy - ours [interval] | Hypersim (5 scenes): ours / copy, copy - ours [interval] |
|---|---|---|---|
| size | guessed (U) | 0.1634 / 0.1963, +0.033 [+0.017, +0.048] | 0.1160 / 0.1408, +0.025 [-0.001, +0.052] |
| size | given (K) | 0.1659 / 0.1783, +0.012 [+0.003, +0.022] | 0.1145 / 0.1335, +0.019 [+0.005, +0.033] |
| shape | U | 0.0914 / 0.0880, -0.0035 [-0.0061, -0.0010] | 0.1128 / 0.1103, -0.0025 [-0.0059, +0.0010] |
| shape | K | 0.0914 / 0.0869, -0.0045 [-0.0066, -0.0023] | 0.1128 / 0.1088, -0.0040 [-0.0077, -0.0004] |
| raw | U | 0.2127 / 0.2258, +0.013 [-0.004, +0.029] | 0.1745 / 0.1963, +0.022 [-0.005, +0.049] |
| raw | K | 0.2171 / 0.2184, +0.001 [-0.009, +0.011] | 0.1722 / 0.1852, +0.013 [-0.004, +0.030] |
Reading: the copy's relative geometry is better (the interval excludes zero on real rooms with either camera protocol); our model's global scale is better (the interval excludes zero on real rooms in both protocols and on rendered rooms with the camera given);
raw AbsRel, which mixes the two, is level (intervals include zero), which is what the earlier verdicts ("level, not proven within 5 %") saw.  Giving the copy the true camera narrows its scale gap (0.033 -> 0.012 on real rooms) but does not close it, and our own model
gains nothing from the true camera (U 0.1634, K 0.1659 on real rooms): its scale is not limited by its focal guess.  Per seed, size error U: ours 0.137, 0.142, 0.140; copy 0.172, 0.170, 0.164 (no overlap; K: ours 0.137, 0.141, 0.143; copy 0.156, 0.158, 0.154).
What this does not say: why (head input, trunk features, canonical field, loss): stage 24 splits the head from the rest.  Only the rooms recipe at 8,000 steps on one data list is covered.

## Stage 21, screen 1 of 6: p3 (camera-normalised RoPE in blocks 9-12), seed 0 (11:35 on 12-31; rules as registered, `scripts/screen_decision.py`, data `analysis/stage21/`)
Protocol: rooms recipe, 8,000 steps, development photos, own read-out, camera guessed (U) unless K is named; reference = three-seed means of `detail12_moge5_blur` (S 0.1021, raw 0.1936) and its seed 0 (S 0.1022, raw 0.1868).
| | S (arkit / hypersim) | raw | size |
|---|---|---|---|
| p3, U | 0.1043 (0.0920 / 0.1165) | 0.1870 | 0.1395 |
| baseline seed 0, U | 0.1022 (0.0925 / 0.1118) | 0.1868 | 0.1370 |
| p3, K (true camera in encoder and read-out) | 0.1043 (0.0921 / 0.1165) | 0.1870 | 0.1396 |
Screen: not passed (rule a needs S <= 0.0970, rule b needs raw <= 0.1839).  Against its own seed: shape +0.0021 (2.1 % worse; real rooms -0.0005, rendered +0.0047), raw unchanged.  Single seed, shape spread of a run about 0.0006, so the rendered-room loss
is a real difference of this run, small in size; the raw difference is nothing.  The early camera estimate from block 8 is as good as the final head's (loss 0.0286 against 0.0278 at the last step): that failure mode did not occur.
The zero-started rotation gates moved little (mean |gate| 0.0108, largest 0.077 over 768 values; the angle gain is 4 x gate): the model learned a small rotation and it did not help.  Giving the true camera in the encoder (K) changes raw by -0.0001
and size by +0.0001: the model barely reads the camera it is given (the baseline's own K and U scores are as close).  NYU (exposed, diagnostic only, not used for ranking): raw U 0.131 against 0.142.  Decision (registered): no promotion to three seeds; p3 stays as the reference
for the camera-aware claim, which needs p1 and cc.

## Stage 21, screen 2 of 6: cc (the camera rays as input features to block 9, no rotation), seed 0 (12:36 on 12-31; same protocol as screen 1)
| | S (arkit / hypersim) | raw | size |
|---|---|---|---|
| cc, U | 0.1056 (0.0922 / 0.1190) | 0.1925 | 0.1387 |
| cc, K | 0.1055 | 0.1897 | 0.1356 |
| p3, U (screen 1) | 0.1043 (0.0920 / 0.1165) | 0.1870 | 0.1395 |
| baseline seed 0, U | 0.1022 (0.0925 / 0.1118) | 0.1868 | 0.1370 |
Screen: not passed.  The control that gives the camera to the tokens as features is 3.3 % worse in shape than the baseline's own seed (rendered rooms +0.0072, real rooms unchanged) and its raw error is within the seed spread (+0.006).  So in this single run
neither way of putting the camera in the encoder (p3 by rotation, cc by features) helped; the two are within 0.0013 of each other in shape.  The camera-aware claim remains open for p4 (principal point and angles) against p1 and cc.

## Stage 21, screen 3 of 6: p1 (gated axial 2D RoPE, no camera), seed 0 (13:39 on 12-31; same protocol)
| | S (arkit / hypersim) | raw | size |
|---|---|---|---|
| p1, U | 0.1036 (0.0926 / 0.1147) | 0.1870 | 0.1383 |
| p1, K | 0.1036 | 0.1859 | 0.1375 |
| p3 / cc, U | 0.1043 / 0.1056 | 0.1870 / 0.1925 | 0.1395 / - |
| baseline seed 0, U | 0.1022 (0.0925 / 0.1118) | 0.1868 | 0.1370 |
Screen: not passed.  Gates: mean |gate| 0.0089, largest 0.058 (smaller than p3's).  Rotation without any camera is as good as the camera version: p3's gain over p1 on protocol K is -0.6 % in shape (p3 is not better) and over cc +1.2 %; the registered claim
(p3 or p4 at least 2 % better than both p1 and cc, not worse on U) does not hold for p3.  All three arms are slightly worse than the baseline's own seed in rendered-room shape (+0.003 to +0.007) and equal in raw; none is outside what one extra seed could move
except possibly cc's rendered shape.  Reading so far: in the last four blocks, neither a rotation nor camera features changes accuracy within eight thousand steps.  p4 (angles) runs next.

## Stage 21, screen 4 of 6: p4 (RoPE on atan x, atan y: angles carry the principal point), seed 0 (14:42 on 12-31; same protocol)
| arm (seed 0, U) | S (arkit / hypersim) | raw | size |
|---|---|---|---|
| p4 | 0.1026 (0.0925 / 0.1128) | 0.1883 | 0.1388 |
| p1 (rotation, no camera) | 0.1036 (0.0926 / 0.1147) | 0.1870 | - |
| p3 (rotation, camera-normalised) | 0.1043 (0.0920 / 0.1165) | 0.1870 | 0.1395 |
| cc (camera as features) | 0.1056 (0.0922 / 0.1190) | 0.1925 | - |
| baseline seed 0 | 0.1022 (0.0925 / 0.1118) | 0.1868 | 0.1370 |
Screen: not passed (needs S <= 0.0970 or raw <= 0.1839).  p4 is the closest to the baseline of the four (shape +0.0004, raw +0.0015, both inside a run's spread).  Gates: mean |gate| 0.0109, largest 0.072.
Camera-aware claim (p4 at least 2 % better in shape on protocol K than BOTH p1 and cc, and not worse on U): p4 against p1 +1.0 %, against cc +2.8 %: the claim does not hold (it fails on p1).  Ordering of the four in shape, p4 < p1 < p3 < cc, is
what the camera-aware idea would predict only for p4 against cc; the differences between p4, p1 and p3 are at most 0.0017, i.e. a few seed spreads of the shape measure (0.0006) but single seeds each, so I do not rank them.
Open: the consistency measurement under zoom, crop, resolution and aspect changes is running now for the baseline seeds, the copy and p3, cc, p1, p4; the registered retention rule (consistency at least 25 % lower, scene intervals excluding zero, S not worse than +2 %)
is the only route left for these arms.

## Stage 21, consistency under zoom, crop, resolution and aspect changes (14:51 on 12-31; `remote/consistency.py`, data `rtx4080/analysis/consistency_stage21/`, 150 photos per development set = every second photo, all scenes)
Index = mean over five pixel-exact changes (centre zoom x 1.3, central 16:9 band, central square, half resolution, top-left 75 %) of the mean absolute log ratio of the changed photo's predicted depth to the original photo's prediction at the same scene points;
lower is better; U = camera guessed in both, K = true cameras given (each change's camera computed exactly).  The baseline is the mean over its three seeds; each arm is one seed.  Intervals: scenes resampled.
Noise scale: one baseline seed against the other two differs by -3.4 % to +1.9 % with intervals that include zero (U).
| arm vs baseline (reduction of the index, positive = more consistent) | ARKit U | ARKit K | Hypersim U | Hypersim K |
|---|---|---|---|---|
| p3 | -7.0 % (+0.0059 [+0.0015, +0.0105]) | -4.0 % | -3.4 % (+0.0046 [+0.0028, +0.0064]) | -2.8 % |
| cc | -18.3 % (+0.0156 [+0.0106, +0.0204]) | -2.4 % | +1.1 % | -0.1 % |
| p1 | -9.3 % (+0.0079 [+0.0041, +0.0115]) | -2.0 % | +4.9 % (-0.0066 [-0.0106, -0.0032]) | -3.0 % |
| p4 | -17.1 % (+0.0145 [+0.0095, +0.0199]) | -2.2 % | +0.1 % | +0.1 % |
(values in brackets are arm minus baseline index with its interval; the baseline's index is 0.085 for ARKit U, 0.134 for Hypersim U, 0.112 and 0.118 with the camera given.)
Registered retention rule (at least 25 % lower on both development sets, intervals excluding zero, S not worse than +2 %): met by none.  The best single entry is p1 on Hypersim with the camera guessed (+4.9 %), and p1 is worse on ARKit.
Reading: with the camera guessed, the camera-aware arms cc and p4 are LESS consistent on real rooms (about 17-18 % higher index, outside the baseline's seed noise of about 3 %), consistent with an early camera estimate that moves under cropping and then moves the features;
with the true camera given (K) they are as consistent as the baseline.  So camera information entering the encoder makes the model depend on the camera estimate; nothing here shows it makes the depth more robust to the changes tested.
Camera probe (true camera in the read-out always; in the encoder: the true K, the nominal camera f = 0.9 W, or a focal 1.3 x too long; same 150 photos per set, scale-aligned S / raw AbsRel):
| arm | ARKit true | ARKit nominal | ARKit focal x1.3 | Hypersim true | Hypersim nominal | Hypersim focal x1.3 |
|---|---|---|---|---|---|---|
| p1 (no camera) | 0.0929 / 0.1827 | same | same | 0.1141 / 0.1677 | same | same |
| p3 | 0.0939 / 0.1836 | 0.0942 / 0.1833 | 0.0945 / 0.1856 | 0.1158 / 0.1693 | 0.1158 / 0.1694 | 0.1164 / 0.1700 |
| cc | 0.0933 / 0.1769 | 0.0956 / 0.1981 | 0.0990 / 0.1857 | 0.1192 / 0.1707 | 0.1192 / 0.1714 | 0.1289 / 0.1796 |
| p4 | 0.0942 / 0.1815 | 0.0951 / 0.1920 | 0.0976 / 0.1851 | 0.1125 / 0.1730 | 0.1127 / 0.1737 | 0.1168 / 0.1750 |
Reading: p1's rows are identical (control: it never reads the camera).  p3 hardly reacts (its rotation gates are small: it learned to ignore the camera).  cc and p4 do use the camera in the encoder: a wrong camera costs them 0.002-0.012 in shape and up to 0.02 in raw on real rooms,
a correct one gives them the lowest raw error of the group on real rooms (cc 0.1769, p4 0.1815, p1 0.1827, 150 photos, single seeds).  So the information is used, and wrong information hurts as much as right information helps; with the guessed camera it nets out to nothing.
Not yet analysed: the change of the guessed focal against the ideal (stored per photo).

## Stage 21, screen 5 of 6: p2 (gated RoPE with learned mixed frequencies, no camera), seed 0 (15:54 on 12-31; same protocol)
p2, U: S 0.1039 (arkit 0.0924 / hypersim 0.1153), raw 0.1864, size 0.1373; K: S 0.1039, raw 0.1840.  Gates: mean |gate| 0.0080, largest 0.051.  Screen: not passed (S +1.7 % against its seed's baseline, raw level).
Table of the five no-camera and camera arms so far (seed 0, U; S / raw): baseline 0.1022 / 0.1868; p4 0.1026 / 0.1883; p1 0.1036 / 0.1870; p2 0.1039 / 0.1864; p3 0.1043 / 0.1870; cc 0.1056 / 0.1925.  All within 0.0034 in shape and 0.006 in raw of the baseline's own seed;
the learned mixed frequencies do not beat axial ones (p2 vs p1 +0.0003).  p5 (2D ALiBi) is the last position-encoding screen.

## Stage 21, screen 6 of 6: p5 (2D ALiBi, no camera), seed 0 (17:01 on 12-31; same protocol)
p5, U: S 0.1026 (arkit 0.0919 / hypersim 0.1132), raw 0.1837, size 0.1355; K: S 0.1026, raw 0.1834.  Gates: mean |gate| 0.0119, largest 0.054 over 24 values (one per head and block): the penalty slopes stayed small.
Screen: PASSED by rule (b) (raw <= 0.1839 with S <= 0.1041), the only arm of the six to do so; margin 0.0002 in raw.  Against the baseline's own seed 0 (S 0.1022, raw 0.1868): shape +0.0004, raw -0.0031, both inside single-run spread (shape 0.0006, raw 0.007).
The pass is largely the high three-seed reference of the baseline (its seeds 1 and 2 had raw 0.2019 and 0.1921).  Seeds 1 and 2 registered in PREREG ("Stage 21, p5 passes the screen") with the verification rule fixed before they run.
Camera arms (p3, p4, cc) did not pass; the one arm that passes is the one with no camera in it, so the screen offers no evidence for camera geometry in attention.

## Stage 22, screen 1: a1 (talking-heads attention, identity start), seed 0 (18:14 on 12-31; same protocol as stage 21)
a1, U: S 0.1030 (arkit 0.0932 / hypersim 0.1129), raw 0.1823, size 0.1332; K: S 0.1030, raw 0.1834.  Mixing matrices after training: mean deviation from the identity 0.012 (before the softmax) and 0.021 (after), largest 0.076 over 144 values each.
Screen: PASSED by rule (b), margin 0.0016 in raw; vs the baseline's own seed 0 (S 0.1022, raw 0.1868): shape +0.0008, raw -0.0045, inside single-run spread.  Training time 4,305 s against about 3,640 s for the stage 21 arms (explicit logits: no fused kernel).
Seeds 1 and 2 registered (PREREG, "Stage 22, a1 passes the screen").  Table of the screens so far (seed 0, U; S / raw): baseline 0.1022 / 0.1868; a1 0.1030 / 0.1823; p5 0.1026 / 0.1837; p4 0.1026 / 0.1883; p1 0.1036 / 0.1870; p2 0.1039 / 0.1864; p3 0.1043 / 0.1870; cc 0.1056 / 0.1925.

## Stage 22, screen 2: a2 (differential attention, zero start, blocks 9-12), seed 0 (19:19 on 12-31; same protocol)
a2, U: S 0.1061 (arkit 0.0914 / hypersim 0.1207), raw 0.1903, size 0.1426; K: S 0.1061, raw 0.1896.  Lambda after training: mean 0.0193, largest 0.050 over 24 values (gain 4 x lambda).  Screen: not passed.
Against the baseline's own seed 0 (S 0.1022, raw 0.1868): shape +0.0039 (real rooms -0.0011, rendered +0.0089), raw +0.0035; the second softmax map did not help edges or anything else measured here and hurt the rendered rooms.
a5 (the differential change in three heads only) is registered only if a2 gains: not built.  a3, a4, a6 were registered as "not built until a1 or a2 passes the screen"; a1 passed at seed 0 but that pass is in question (PREREG, "Stage 22, a1 passes the screen"), so they wait for a1's three seeds:
building three more arms on a possible seed effect would spend GPU time the rest of the queue needs.

## Stage 21, verification of p5 (2D ALiBi) over three seeds (21:34 on 12-31; rule fixed in PREREG before seeds 1 and 2 ran; development photos, camera guessed, paired with the baseline's same seed)
| seed | baseline S / raw / size | p5 S / raw / size | paired S | paired raw | K raw base -> p5 |
|---|---|---|---|---|---|
| 0 | 0.1022 / 0.1868 / 0.1370 | 0.1026 / 0.1837 / 0.1355 | +0.0004 | -0.0032 | 0.1887 -> 0.1834 |
| 1 | 0.1027 / 0.2019 / 0.1423 | 0.1019 / 0.1991 / 0.1408 | -0.0008 | -0.0029 | 0.2001 -> 0.1947 |
| 2 | 0.1015 / 0.1921 / 0.1398 | 0.1060 / 0.1998 / 0.1434 | +0.0045 | +0.0077 | 0.1950 -> 0.1987 |
| mean | 0.1021 / 0.1936 | 0.1035 / 0.1942 | +0.0014 (+1.4 %) | +0.0005 | |
Registered claim needs: mean paired raw difference negative, at most one of three pairs positive, shape not worse than +2 % on average.  Result: one pair positive (fine), shape +1.4 % (fine), mean paired raw difference POSITIVE (+0.0005): the claim is NOT met.
The three-seed means do not meet either screen rule (S 0.1035 > 0.0970; raw 0.1942 > 0.1839).  p5 is reported as: no demonstrated effect.  Seed 2 is the outlier (Hypersim shape 0.1199 against 0.1132 and 0.1134 in seeds 0 and 1), which is what a seed effect looks like; the two better seeds do not outweigh it, and the pass at seed 0 was, as written in advance, inside the seed spread.
Consequence for a1 (talking-heads), whose seed-0 pass rested on the same margin: its seeds 1 and 2 are still run under its own rule, but the expectation after p5 is the same outcome; a3, a4, a6 stay unbuilt unless a1's three seeds show an effect.  Still to read for p5: consistency (`consistency_stage21b__long`, running now) and cost (not measured: no claim to cost).

## Stage 21, consistency of p5 (21:36 on 12-31; same measurement as the camera arms: index = mean |log ratio| over zoom x 1.3, 16:9 band, square, half resolution, corner; 150 photos per set; lower is better)
Reduction of the index against the mean of the baseline's three seeds (positive = more consistent; the seed-to-seed noise of the baseline is about 3 %):
| p5 seed | ARKit U | ARKit K | Hypersim U | Hypersim K |
|---|---|---|---|---|
| 0 | -5.1 % (paired +0.0044 [+0.0010, +0.0078]) | -2.8 % | +4.2 % (-0.0057 [-0.0067, -0.0047]) | -1.2 % |
| 1 | -3.2 % (+0.0027 [-0.0007, +0.0062]) | -1.4 % | +0.2 % | -1.9 % |
| 2 | -4.8 % (+0.0041 [-0.0001, +0.0084]) | -3.3 % | +1.2 % | -0.9 % |
Registered retention rule (at least 25 % lower on both development sets, intervals excluding zero, S not worse than +2 %): not met by any seed (best single entry +4.2 % on Hypersim, and it is the only one whose interval excludes zero on that set).
On real rooms the three p5 seeds are all less consistent than the baseline (3-5 %, at the edge of the seed noise); on rendered rooms they are level to slightly better.  ALiBi's distance penalty gives no measurable robustness to zoom, crop, resolution or aspect here.
p5 conclusion: no shape or raw effect over three seeds, no consistency effect, extra cost of explicit logits (no fused kernel): nothing to keep.  Stage 21 closes with no position-encoding arm retained; P0 (the original encoding) remains the recommendation.

## Stage 22, verification of a1 (talking-heads attention) over three seeds (00:02 on 2027-01-01; rule fixed in PREREG before seeds 1 and 2 ran; development photos, camera guessed, paired with the baseline's same seed)
| seed | baseline S / raw / size | a1 S / raw / size | paired S | paired raw | K raw base -> a1 |
|---|---|---|---|---|---|
| 0 | 0.1022 / 0.1868 / 0.1370 | 0.1030 / 0.1823 / 0.1332 | +0.0009 | -0.0045 | 0.1887 -> 0.1834 |
| 1 | 0.1027 / 0.2019 / 0.1423 | 0.1028 / 0.2029 / 0.1445 | +0.0001 | +0.0010 | 0.2001 -> 0.1974 |
| 2 | 0.1015 / 0.1921 / 0.1398 | 0.1043 / 0.1951 / 0.1447 | +0.0028 | +0.0030 | 0.1950 -> 0.1956 |
| mean | 0.1021 / 0.1936 / 0.1397 | 0.1034 / 0.1934 / 0.1408 | +0.0013 (+1.2 %) | -0.0002 | |
Registered claim needs: mean paired raw difference negative, at most one of three pairs positive, shape not worse than +2 % on average.  Result: mean paired raw -0.0002 (negative, but zero to the precision of the seeds), TWO of three pairs positive (fails), shape +1.2 % (fine).  The claim is NOT met: **no demonstrated effect**.
The three-seed means meet neither screen rule (S 0.1034 > 0.0970; raw 0.1934 > 0.1839).  Seed 0's gain of 0.0045 in raw was, as written beforehand, inside the seed spread; it was the baseline's low seed 0 against a1's ordinary seed 0 that looked like a gain only against the high three-seed mean.
The mixing matrices again stayed near the identity (mean deviation 0.012 before and 0.020 after the softmax, largest 0.079; seeds 1 and 2 the same within 0.001), so the arm changed little.  a1 also costs about 22 % more training time (no fused kernel): nothing to keep.
Both screen passes of stages 21 and 22 (p5, a1) were seed-0 effects against a high reference; neither verified.  Stage 22 closes: a1 no effect, a2 no pass.  Nothing is retained from briefs C's position-encoding and attention phases.

## Stage 24, validity check of the control head `h_cls` (00:17 on 2027-01-01; the pooled heads are still running; decision rules in PREREG "Stage 24")
The copy's seed-0 trunk frozen completely, its class-token scale head retrained from random weights for 1,500 steps (684 s, 0 skipped steps), development photos, camera guessed (U) / given (K):
| | S | raw | size U | size K |
|---|---|---|---|---|
| original copy, seed 0 (own read-out) | 0.0995 | 0.2122 | 0.1722 | 0.1556 |
| `h_cls`, retrained on the frozen trunk | 0.0995 | 0.2217 | 0.1833 | 0.1666 |
Validity (registered): size U must lie within 10 % of 0.1722 (0.155 to 0.189): 0.1833 does (+6.4 %); shape must equal the original within 0.0005 (frozen trunk: identical, 0.0995).  The control is valid, so the pooled heads' comparison is interpretable;
the retrained head is slightly worse than the original (raw +4.5 %), within the gap between the copy's own seeds for size (0.164-0.172) plus a short schedule.  The rules compare the pooled heads with this control, not with the original: `h_pool` matters if its size U is at most 0.85 x 0.1833 = 0.1558; the "explains our advantage" bar (size U <= 0.150) is unchanged.

## Stage 24, result: how the scale is found (00:42 on 2027-01-01; copy seed-0 trunk frozen, only a new scale head trained, 1,500 steps, 680-685 s each, 0 skipped steps; rules as registered)
Development photos, size = |median log(pred / true)| per photo (mean of the two sets), camera guessed (U) and given (K); shape is the same for all heads (S 0.0995 U, 0.0975 K: the freezing works).
| head | extra params | size U (ARKit / Hypersim) | size K (ARKit / Hypersim) | raw U | raw K |
|---|---|---|---|---|---|
| original copy head (reference, trained with the trunk) | - | 0.1722 | 0.1556 | 0.2122 | 0.1977 |
| `h_cls` (control: class token, retrained) | 0 | 0.1833 (0.2056 / 0.1611) | 0.1666 (0.1792 / 0.1539) | 0.2217 | 0.2071 |
| `h_pool` (class token + mean patch token) | +149 k | 0.1730 (0.2030 / 0.1430) | 0.1577 (0.1759 / 0.1395) | 0.2106 | 0.1973 |
| `h_pool_k` (pooled + true log(fx/W) and flag) | +149 k | 0.1795 (0.2007 / 0.1582) | 0.1627 (0.1752 / 0.1501) | 0.2180 | 0.2030 |
Registered checks and rules: validity met (h_cls 0.1833 within 10 % of 0.1722; shape identical).  **Pooled input matters** (h_pool <= 0.85 x h_cls): 0.943: NOT met (5.7 % lower, 0.0103 in size, inside the copy's own seed spread 0.164-0.172).
**Camera input matters** (h_pool_k <= 0.90 x h_pool on K): 1.031: NOT met (the true focal made it no better).  **Explains our scale advantage** (best head <= 0.150 U): best is 0.1730: NOT met; our model's 0.1370 is not approached.
Reading (observed): the copy's scale error is not the head's input or its use of the camera: a richer head closes about a tenth of the gap to ours (0.1833 -> 0.1730 against ours 0.1370), and the same pooled input that our own scene head uses does not bring it over.  By the rule the advantage "lies elsewhere": the trunk features
(four taps and twelve blocks against the class token of the copy's decoder path), the canonical field with an explicit focal, or the loss.  What this does not show: that the difference is the trunk (stage 20's 2 x 2 is the first test of trunk against decoder; the reverse transplant, our scale mechanism on the copy's trunk,
named by the registered rule as the next test, is **not queued**: the 24 GPU hours beyond the old queue are nearly used by stages 21-24, so it waits for the owner's word or for a free slot).  Single trunk, single seed for every head; differences under about 0.01 in size are not evidence.

## Stage 23, phase 2: how well linear attention copies the softmax ViT-S (00:51 on 2027-01-01; `dualres --align`, 1,500 steps, batch 2, 6 blocks at the 60 x 80 grid, training photos of both sources, no depth labels; data `rtx4080/experiments/dual_align_*__long/`)
Per-block normalised mean squared error between the linear-attention block's output and the frozen softmax block's output on the same input (as defined in `dualres.align`; block 1 is the first of six).  Start of training / mean of the last ten logged steps.  These errors are measured on the training photos: no held-out alignment error exists.
| variant (job, time) | block 1 | block 2 | block 3 | block 4 | block 5 | block 6 | loss: start -> end |
|---|---|---|---|---|---|---|---|
| plain linear, phi = elu + 1 (`lin6`, 138 s) | 1.15 -> 0.020 | 2.66 -> 0.044 | 2.79 -> 0.076 | 2.50 -> 0.147 | 2.57 -> 0.214 | 1.84 -> 0.272 | 2.249 -> 0.129 |
| hybrid, softmax kept in blocks 3 and 6 (`hyb6`, 203 s) | 1.15 -> 0.019 | 2.66 -> 0.042 | 1.61 -> 0.036 | 1.51 -> 0.082 | 1.71 -> 0.144 | 1.38 -> 0.109 | 1.669 -> 0.072 |
| exact class-token row + linear (`cls6`, 161 s) | 1.15 -> 0.020 | 2.66 -> 0.044 | 2.79 -> 0.074 | 2.50 -> 0.148 | 2.57 -> 0.217 | 1.84 -> 0.273 | 2.249 -> 0.129 |
Reading (observed): a plain linear attention aligned for 1,500 steps reproduces the softmax blocks closely at the start of the stack (0.02) and progressively worse later (0.27 at block 6), the errors compounding with depth.  Keeping softmax in two of six blocks halves the last block's error (0.109) and lowers the mean loss by 44 %, at the cost of the quadratic attention in those blocks (4,800 tokens; its cost was not measured and D as registered is the plain linear arm).
An exact softmax row for the class token changes nothing in these errors (0.129 against 0.129): the mismatch is in the patch tokens, so that variant is not expected to differ from plain linear in the depth task either; whether the block-6 error of 0.27 matters for depth is the question arm D's screen answers.  Registered: the hybrid and exact-class variants are trained for depth only if D passes its screen.
Limits: training photos only; one run each; the normalisation of the error is the script's own and is not a fraction of any documented signal variance; no claim about depth accuracy follows from these numbers alone.

## Stage 23, arm D: a second 6-block ViT-S reading the whole 2x photo (4,800 tokens) with linear attention, joined at decoder level 1, seed 0 (03:15 on 2027-01-01; own read-out, rooms lists, 8,000 steps, batch 6 + 2, still 0.5; encoder aligned beforehand, see the fidelity table)
Development photos; reference = the MoGe-2 copy `moge_s_blur` (three-seed means S 0.0991, raw 0.2110; its seed 0: S 0.0995, raw 0.2122, size 0.1722).  Screen (registered): (a) S <= 0.0941 with raw <= 0.2152, or (b) raw <= 0.2005 with S <= 0.1011.
| | params / GFLOP (Mac counter) | S (ARKit / Hypersim) | raw (ARKit / Hypersim) | size | camera given: S / raw / size | NYU raw (diagnostic) | training time |
|---|---|---|---|---|---|---|---|
| D (seed 0) | 46.57 M / 459 | 0.0977 (0.0882 / 0.1072) | 0.2090 (0.2151 / 0.2030) | 0.1687 | 0.0959 / 0.1974 / 0.1554 | 0.141 | 8,426 s (1.053 s/step) |
| copy seed 0 | 35.10 M / 351 | 0.0995 (0.0884 / 0.1105) | 0.2122 (0.2256 / 0.1988) | 0.1722 | 0.0975 / 0.1977 / 0.1556 | 0.139 | 6,986 s (0.873 s/step) |
| change, D vs copy seed 0 | +33 % / +31 % | -1.8 % (ARKit -0.3 %, Hypersim -3.0 %) | -1.5 % | -2.0 % | -1.6 % / -0.2 % / -0.1 % | | +21 % |
Against the copy's three-seed means: S -1.4 %, raw -0.9 %.  **Screen: not passed** (S needs -5 %; neither rule met).  D's S (0.0977) lies just under the range of the copy's own seeds (0.0979-0.1000) and its raw inside it (0.2082-0.2127): one run, a difference of this size is not evidence of an effect.
As written before the run: no arm passes, S moves by under 2 %, raw unchanged (raw -1.5 % here, within the copy's seed spread of about 2 %).  What was not predicted: the change is largest on the rendered set (Hypersim -3.0 %, 5 scenes) and absent on real rooms (ARKit -0.3 %), the set where the photos really are 480 x 640 (the 2x grid reads an upsampled image).
Checks: 0 skipped steps, no non-finite value, gradient norm median 4.1 and maximum 20 (the copy's 4.1 and 25-39): stable.  Branch used? The weights of the decoder's level-1 input layer for the 64 local channels have mean column norm 1.06 against 1.10 for the two uv channels and 0.55 for the level-0 feature channels: they did not shrink or grow away from the
initialisation scale, so this norm cannot tell use from neglect (an uninformative check; the registered gradient check was not run).  Not measured for D: band energies and boundary error (`geometry.py`), consistency (`consistency.py`), latency, VRAM: deferred to after the queue (they need the GPU while B and C train), and only worth running if B or C passes or D is to be repeated.
Decision: D does not pass; no repeat; the hybrid and exact-class variants (trained only if D passes) are not trained.  B and C (softmax tiles, separate and shared weights) run next by the same rule.

## Stage 23, arm B: a separate 6-block local ViT-S on four overlapping softmax tiles of the 2x photo, joined at decoder level 1, seed 0 (05:58 on 2027-01-01; same protocol, reference and rule as arm D)
Screen (registered, against the copy's three-seed means S 0.0991, raw 0.2110): (a) S <= 0.0941 with raw <= 0.2152, or (b) raw <= 0.2005 with S <= 0.1011.
| | params / GFLOP | S (ARKit / Hypersim) | raw (ARKit / Hypersim) | size | camera given: S / raw / size | NYU raw | training time |
|---|---|---|---|---|---|---|---|
| B (seed 0) | 46.57 M / 535 | 0.1000 (0.0882 / 0.1117) | 0.2019 (0.2200 / 0.1837) | 0.1602 | 0.0985 / 0.1948 / 0.1511 | 0.137 | 9,679 s (1.210 s/step) |
| D (seed 0) | 46.57 M / 459 | 0.0977 (0.0882 / 0.1072) | 0.2090 (0.2151 / 0.2030) | 0.1687 | 0.0959 / 0.1974 / 0.1554 | 0.141 | 8,426 s |
| copy seed 0 | 35.10 M / 351 | 0.0995 (0.0884 / 0.1105) | 0.2122 (0.2256 / 0.1988) | 0.1722 | 0.0975 / 0.1977 / 0.1556 | 0.139 | 6,986 s |
| B vs copy seed 0 | +33 % / +52 % | +0.5 % (ARKit -0.2 %, Hypersim +1.1 %) | -4.9 % | -7.0 % | +1.0 % / -1.5 % / -2.9 % | | +39 % |
Against the copy's three-seed means: S +0.9 %, raw -4.3 %.  **Screen: not passed.**  Rule (b) misses on raw by 0.0014 (0.2019 against 0.2005); rule (a) is far off (S would need -5 %).  By the rule there is no repeat.
Reading (observed, one run): B's shape is level with the copy (+0.5 %) and its raw error is lower (-4.9 % against the same seed, -4.3 % against the mean), which comes with a lower scale error (size 0.1602 against 0.1722; the copy's own three seeds span 0.164-0.172), i.e. the gain is in the global scale, not in geometry, and is on the real rooms' raw only through the rendered set
(Hypersim raw 0.1837 against 0.1988; ARKit 0.2200 against 0.2256).  That pattern (local branch added, shape unchanged, scale better) is the opposite of what the branch was built for (fine detail), so it is more likely run-to-run scale variation than an effect of the branch; D, which has the same branch and its size in the opposite direction (0.1687), points the same way.
Cost: +33 % parameters, +52 % FLOPs, +39 % training time for a shape change of +0.5 %.  Stable (0 skipped steps, no non-finite values, gradient norm median 4.1, maximum 31).  B is not better than D on shape (+2.3 %) and is better on raw (-3.4 %); neither passes.
Predictions written before the runs: no arm passes, S moves by under 2 % (true for B and D: +0.5 % and -1.8 %).  Not measured for B: band energies and boundary error, consistency, latency, VRAM (after the queue).  C (shared weights) runs next; the hybrid and exact-class linear variants stay untrained because D did not pass.

## Stage 23, arm C: the same four-tile local branch with its weights shared with the global encoder, seed 0 (08:42 on 2027-01-01; same protocol, reference and rule as arms B and D)
Screen (registered, against the copy's three-seed means S 0.0991, raw 0.2110): (a) S <= 0.0941 with raw <= 0.2152, or (b) raw <= 0.2005 with S <= 0.1011.
| | params / GFLOP | S (ARKit / Hypersim) | raw (ARKit / Hypersim) | size | camera given: S / raw / size | NYU raw (diagnostic) | training time |
|---|---|---|---|---|---|---|---|
| C (seed 0) | 35.17 M / 535 | 0.0989 (0.0884 / 0.1095) | 0.2104 (0.2224 / 0.1985) | 0.1722 | 0.0977 / 0.2009 / 0.1609 | 0.126 | 9,695 s (1.212 s/step) |
| B (seed 0) | 46.57 M / 535 | 0.1000 (0.0882 / 0.1117) | 0.2019 (0.2200 / 0.1837) | 0.1602 | 0.0985 / 0.1948 / 0.1511 | 0.137 | 9,679 s |
| copy seed 0 | 35.10 M / 351 | 0.0995 (0.0884 / 0.1105) | 0.2122 (0.2256 / 0.1988) | 0.1722 | 0.0975 / 0.1977 / 0.1556 | 0.139 | 6,986 s |
| C vs copy seed 0 | +0.2 % / +52 % | -0.5 % (ARKit 0.0 %, Hypersim -1.0 %) | -0.8 % | 0.0 % | +0.2 % / +1.6 % / +3.4 % | | +39 % |
Against the copy's three-seed means: S -0.2 %, raw -0.3 %.  **Screen: not passed** (neither rule met).  C is level with the copy on every development number: all differences are inside the copy's seed spread (S 0.0979-0.1000, raw 0.2082-0.2127), so no effect is shown.  Its parameter count is the copy's (+66 k for the local stem and the fusion weights), its cost is +52 % FLOPs and +39 % training time.
Observed, not tested: on NYU (exposed, diagnostic only) C reads 0.126 against the copy's 0.139 for its seed 0; one run, one set that has been used before: no conclusion is drawn from it, and it did not enter any rule.
Stable: 0 skipped steps, no non-finite value, gradient norm median 4.1, maximum 38.

### Stage 23 closes: none of the arms passes its screen (08:42)
| arm | what it adds to the copy | parameters | S vs copy seed 0 | raw vs copy seed 0 | size vs copy seed 0 | training time vs copy | screen |
|---|---|---|---|---|---|---|---|
| D | local 6-block ViT-S on the whole 2x photo, linear attention | 46.57 M | -1.8 % | -1.5 % | -2.0 % | +21 % | no |
| B | local 6-block ViT-S on four softmax tiles | 46.57 M | +0.5 % | -4.9 % | -7.0 % | +39 % | no (raw 0.2019 vs 0.2005) |
| C | the same, weights shared with the global encoder | 35.17 M | -0.5 % | -0.8 % | 0.0 % | +39 % | no |
What the three runs show (one seed each, development photos only): a second, high-resolution encoder does not lower the shape error by more than the copy's seed spread (about 2 %), whether it sees tiles or the whole photo, with separate or shared weights; the largest shape difference is -1.8 % (D).  The predictions registered before the runs (no arm passes; S moves by under 2 %) held for all three.  What they do not show: whether the branch is used (the registered gradient check and the band-energy / boundary measurements were not run: they were conditional on a pass), whether a second encoder helps at a resolution above the photos' native 480 x 640 (the rooms and the rendered scenes have none above it), or any effect on a different dataset.
Retained: nothing.  Not trained, as registered: the hybrid and exact-class linear variants (they were conditional on D passing).  The scale-only reading of B (raw -4.9 %, size -7.0 %, shape +0.5 %) is not repeated: by the rule there is no second seed, and D and C (same branch) do not move the size the same way (-2.0 %, 0.0 %).

## Stage 15 verdict: our ViT-B design against the ViT-B MoGe-2 copy, three paired seeds (11:20 on 2027-01-01): matches; the copy is ahead on shape, ours on scale
Registered in PREREG stage 15 (`remote/verdict.py --margin-share 0.05`; the copy's lower of its own and the fitted read-out per seed; camera guessed; development photos, ARKit 300 photos / 30 rooms and Hypersim 300 photos / 5 scenes, equal weight; differences are ours minus copy, averaged over seeds photo by photo, intervals resample rooms and scenes).  Files `rtx4080/verdict_stage15_{all,clean,ema}.json`; runs `detail12_moge5_blur_vitb_all_still_rooms{,_s1,_s2}` and `moge_b_blur_all_still_rooms{,_s1,_s2}` with `reference_fit_b_blur_all_still_rooms{,_s1,_s2}`.  No failed predictions, 0 skipped steps in all six training runs.
| three seeds, own read-out | ours ViT-B | copy ViT-B | ours minus copy |
|---|---|---|---|
| parameters / GFLOP (Mac counter) | 87.76 M / 269.5 | 104.74 M / 541.3 | 84 % / 50 % of the copy |
| training time per run (RTX 4080) | 6,292 / 6,350 / 6,328 s | 8,823 / 9,087 / 8,814 s | -29 % |
| raw AbsRel, by seed | 0.1695 / 0.1774 / 0.1862 | 0.1799 / 0.2014 / 0.1867 | -0.0103 / -0.0239 / -0.0005 |
| raw AbsRel, mean (ARKit / Hypersim) | 0.1777 (0.1838 / 0.1717) | 0.1893 (0.1994 / 0.1793) | -0.0116, -6.1 % |
| shape (scale-aligned AbsRel), mean (ARKit / Hypersim) | 0.0870 (0.0746 / 0.0995) | 0.0821 (0.0708 / 0.0935) | +0.0049, ours +5.9 % worse |
| size error, mean | 0.1351 | 0.1574 | -0.0223, -14.2 % |
| NYU raw (exposed, diagnostic only) | 0.118 | 0.123 | |
Verdicts (rule: "beats" needs the room interval wholly below zero and every seed below; "matches" needs its upper end and every seed below 5 % of the copy's mean raw, margin 0.0095):
| | raw difference [95 % interval] (by seed) | shape difference [interval] (by seed) | size difference [interval] | word |
|---|---|---|---|---|
| every development photo | -0.0116 [-0.0262, +0.0017] (-0.0103, -0.0239, -0.0005); t-interval [-0.0301, +0.0069] | +0.0049 [+0.0033, +0.0066] (+0.0047, +0.0046, +0.0053) | -0.0223 [-0.0358, -0.0103] (-0.0177, -0.0345, -0.0147) | **matches** |
| without the two scenes that share a building with training | -0.0136 [-0.0345, +0.0033] (-0.0096, -0.0295, -0.0018) | +0.0055 [+0.0032, +0.0076] (+0.0068, +0.0036, +0.0062) | -0.0259 [-0.0433, -0.0119] (-0.0152, -0.0418, -0.0207) | **matches** |
| averaged weights of both designs (secondary) | -0.0117 [-0.0240, +0.0005] (-0.0116, -0.0206, -0.0030) | +0.0045 [+0.0027, +0.0063] | -0.0234 [-0.0351, -0.0127] | matches |
"Beats" fails on one condition: the raw interval's upper end is +0.0017 (+0.0033 without the shared scenes) and it must be below zero; every seed is below zero.  Raw error is level with the copy within the registered 5 % margin, with a point estimate 6 % in our favour.
What the split shows (observed, all three seeds agree in sign on shape and size, intervals of both exclude zero): the copy's shape is better by 0.0049 (5.9 %), ours is worse on both real rooms (+5.4 %) and rendered scenes (+6.4 %); our scale is better by 0.0223 (14 %).  Raw AbsRel mixes the two, which is why it comes out level.
Against the ViT-S comparison (same rules, ViT-S paired seeds): shape gap +0.0030 (the copy 3 % ahead) grows to +0.0049 (6 % ahead) with the bigger encoder; our size advantage stays (-0.0286 to -0.0223); our raw advantage shrinks (-0.0161 to -0.0116); the word is "matches" at both sizes.  So the encoder size gives the copy more on shape than it gives ours.
Cost: our ViT-B runs in 50 % of the copy's FLOPs, 84 % of its parameters and 71 % of its training time.  Not equal between the designs (as registered): our recipe was chosen on these development photos and the copy's was not tuned; the copy has MoGe-2's LiDAR term set on real photos.  No win is announced, so the sealed confirmation photos are not opened.

## Stage 25, result: our scale form and loss on the copy's frozen network do not bring its scale to ours (11:29 on 2027-01-01; run `scalehead_ours_all_still_rooms__long`, 1,500 steps, 316 s; rule in PREREG stage 25)
Same frozen copy seed-0 network and shape as stage 24 (trunk file regenerated, same size 139,337,355 bytes and same checksum prefix a76a291f2c4677d7 as the file of stage 24); one new head `h_ours` trained 1,500 steps with the focal multiplied into the depth and our depth terms.  Size error = |median log(pred / true)| per photo, development photos.
| head | U: mean (ARKit / Hypersim) | K: mean (ARKit / Hypersim) | raw AbsRel U / K | shape U / K |
|---|---|---|---|---|
| copy's original head (the same trunk) | 0.1722 (0.2012 / 0.1433) | 0.1556 (0.1764 / 0.1348) | 0.2122 / 0.1977 | 0.0995 / 0.0975 |
| h_cls (control) | 0.1833 (0.2056 / 0.1611) | 0.1666 (0.1792 / 0.1539) | 0.2217 / 0.2071 | 0.0995 / 0.0975 |
| h_pool | 0.1730 (0.2030 / 0.1430) | 0.1577 (0.1759 / 0.1395) | 0.2106 / 0.1973 | 0.0995 / 0.0975 |
| **h_ours** | **0.1652 (0.1960 / 0.1345)** | 0.2007 (0.2662 / 0.1352) | 0.2126 / 0.2528 | 0.0995 / 0.0975 |
| our model, seed 0 | 0.1370 (0.1608 / 0.1132) | 0.1370 (0.1614 / 0.1125) | | |
Validity (registered): shape identical to the other heads (0.0995 and 0.0975, equal to four digits); the head's training loss fell (first ten logged steps 0.474, last ten 0.248; metric term 0.296 to 0.159, true-camera term 0.356 to 0.179); 0 skipped steps; no non-finite value; no failed prediction.  Valid.
**Rule (protocol U): h_ours 0.1652 > 0.1557 -> "does not help"; the advantage is not in the scale path as implemented here.**  The change from h_pool is -0.0078 (-4.5 %), inside the noise of about 0.01 (seed spread of the copy's original runs 0.164-0.172), and it closes 16 % of the 0.1722-0.1370 gap (the rule for "explains" needed 80 %).  It is in the registered forecast range (0.155-0.175).
Observed but not registered: with the true camera (protocol K) h_ours is much worse on the real rooms, 0.2662 against 0.1960 with the guessed camera (raw 0.332 against 0.237), and unchanged on rendered scenes (0.1352 against 0.1345).  The other heads and our own model improve or stay level with the true camera.  Mechanism (hypothesis, not tested): the head learned one log-scale against two focals, the one the copy's points imply and the true one (weights 1 and 0.5); if the two differ systematically on the real rooms, multiplying the focal into the depth makes the true-camera read-out inconsistent with what the head learned, while the rendered scenes (ideal pinhole) do not show it.  A test that would decide it: the copy's recovered focal against the true focal on the development photos (a forward pass of the frozen copy; not run).  A consequence only if the hypothesis holds: the canonical form helps only with a focal estimate that is right, which is what our own model has (size equal with guessed and true camera).
What is left as explanation of our scale advantage, after stages 24 and 25 (hypotheses, not shown): the trunk's features (our four taps of twelve blocks read by the scene head; the copy reads the last block only), or a focal estimate that our model obtains from a separate network and the copy does not.  Stage 20's cells (queued) give a size reading of the decoder-versus-trunk split; the two cross cells of this stage (form only, loss only) are not queued (the rule registered them only if h_ours helped).
Limits: one seed of one trunk; the copy's focal recovery is the copy's own, not our separate focal network; 1,500 head-only steps, not a full training run; nothing here is a statement about the full models.
Cleanup: the trunk file was deleted after this record (ledger entry 2).

## Profile of the four designs (job `profile_designs_20261231__long`, `remote/profile.py`; 11:29 on 2027-01-01)
640 x 480, camera not given, fp32, batch 1 for inference, RTX 4080; the machine's GPU was shared with the paused old study's processes (1.4-2.1 GB in use by others), so the job flagged every row "contaminated": latency and VRAM are indicative, not a controlled measurement, and must not be set against Lambda numbers.
| design | parameters | GFLOP inference / training step (batch 2) | latency, median (p10-p90) | VRAM inference / training step |
|---|---|---|---|---|
| ours ViT-S (`detail12_moge5_blur`) | 22.94 M | 88.85 / 278.5 | 7.8 ms (7.6-8.6) | 153 MB / 1,464 MB |
| ours ViT-B | 87.76 M | 269.5 / 1,090.3 | 15.8 ms (15.7-16.1) | 421 MB / 1,066 MB |
| MoGe-2 copy ViT-S (`moge_s_blur`) | 35.10 M | 351.0 / 1,065.7 | 20.9 ms (20.9-21.2) | 487 MB / 4,622 MB |
| MoGe-2 copy ViT-B | 104.74 M | 541.3 / 1,649.3 | 29.9 ms (29.6-30.3) | 759 MB / 5,688 MB |
Reading (observed): at both encoder sizes our design is about 1.9 (ViT-B) to 2.7 (ViT-S) times faster per photo in this (shared, contaminated) measurement and uses a fifth to a third of the training memory of the copy (19 % and 32 % by the table); the copy's training memory is large in part because its losses run on a pixel grid (a property of the copy's loss code, not of its architecture).  Our ViT-B figure for training memory (1,066 MB) is below our ViT-S figure (1,464 MB), which cannot be right for the same step; I did not investigate it, and the training-memory column is not reliable for these two rows.

## Stage 17 screen, ours on the larger list of real rooms (12:29 on 2027-01-01; run `detail12_moge5_blur_all_still_rooms2__long`, seed 0; rule in PREREG stage 17): fails
Same recipe as every rooms run (`detail12_moge5_blur`, 22.94 M, 8,000 steps, batch 6 real + 2 rendered, still 0.5, seed 0); the only change is the list: ARKit photos 24,099 -> 42,596 (+77 %; the fetch of the extra rooms was 400 of 400 videos, 19,450 photos, 6 skipped), Hypersim unchanged at 16,020.  0 skipped steps, no non-finite value, 0 failed predictions, 3,568 s (0.446 s/step; the reference runs took 3,518-3,557 s).  Development photos, camera guessed.
| | ARKit shape | Hypersim shape | raw (ARKit / Hypersim) | size | NYU raw (diagnostic) |
|---|---|---|---|---|---|
| larger list, seed 0 | 0.0903 | 0.1174 | 0.1978 (0.2207 / 0.1749) | 0.1387 | 0.148 |
| reference, rooms list, seed 0 | 0.0925 | 0.1118 | 0.1868 (0.2029 / 0.1708) | | |
| reference, rooms list, seeds 0-2: mean (range) | 0.0914 (0.0907-0.0925) | 0.1128 (0.1118-0.1147) | 0.1936 (0.1868-0.2019) | 0.1397 | 0.139 |
| registered limit for a pass | <= 0.0877 (4 % lower) | <= 0.1151 (2 % worse) | <= 0.1975 (2 % worse) | | |
| change, against the three-seed mean | -1.3 % | +4.1 % | +2.2 % | -0.7 % | |
Screen: **not passed** on all three conditions (ARKit shape needed -4 %, got -1.3 %; Hypersim shape 0.1174 against a limit of 0.1151; raw 0.1978 against 0.1975, a miss of 0.0003).  By the rule: no seeds 1 and 2, no repeat, the larger list is not adopted.  The copy's seed 0 on the same list runs regardless (registered amendment), as a reading of "does more scene variety help both designs".
Reading (observed, one seed): ARKit shape sits at the bottom edge of the reference seeds' range (0.0903 against 0.0907-0.0925), i.e. a gain of at most about 1-2 % on the real rooms from 77 % more photos and about 90 % more rooms at this schedule; Hypersim shape is above the reference range (0.1174 against 0.1118-0.1147); raw is inside it (the seed spread of raw is 0.015).  What is not shown: whether more steps would use the larger list (at equal 64,000 photos shown, each real photo is expected to appear at least once with probability 1 - exp(-48,000 / 42,596) = 68 % against 86 % for the rooms list, 24,099 photos; uniform sampling with replacement assumed, the sampler's own weighting not checked).  The earlier gain of 47 -> 407 rooms (shape -10 %, raw -10 %) is not repeated by a second doubling at this schedule: the data slope on real rooms has flattened for this design at 8,000 steps.
Status: reading runs that still use the new rooms: the copy's seed 0 on the list and its rescoring; the folder is deleted after them (ledger).

## Stage 17 closes: the copy's seed 0 on the larger list; more real rooms do not help either design at this schedule (14:37 on 2027-01-01; runs `moge_s_blur_all_still_rooms2__long` with `reference_fit_blur_all_still_rooms2__long`, and the ours run recorded above)
The larger list: 783 ARKit rooms (407 before, +92 %), 42,596 ARKit photos (24,099 before), Hypersim unchanged (267 scenes, 16,020 photos); list identity `rtx4080/manifests/merged_train_20261231_summary.json` (id checksums, held-out scenes).  Seed 0, 8,000 steps, batch 6 + 2, still 0.5, the same recipe for both designs.  Development photos, camera guessed unless stated; the copy's lower read-out (fitted: raw 0.2087 against 0.2098 own).  Both runs: 0 skipped steps, 0 failed predictions.  A single seed of each: the noise is the range of the three-seed reference (ARKit shape +-1 %, rendered +-1.3 %, raw +-4 %, size +-2 % for ours; the copy's own seeds span size 0.164-0.172), not a confidence interval.
| seed 0 | ARKit shape | Hypersim shape | shape mean | raw (ARKit / Hypersim) | size | NYU raw | training time |
|---|---|---|---|---|---|---|---|
| ours, rooms list | 0.0925 | 0.1118 | 0.1022 | 0.1868 (0.2029 / 0.1708) | 0.1370 | 0.142 | 3,518 s |
| ours, larger list | 0.0903 | 0.1174 | 0.1038 | 0.1978 (0.2207 / 0.1749) | 0.1387 | 0.148 | 3,568 s |
| change | -2.4 % | +5.0 % | +1.6 % | +5.9 % | +1.2 % | | |
| copy, rooms list (fitted) | 0.0886 | 0.1103 | 0.0994 | 0.2096 (0.2226 / 0.1965) | 0.1711 | 0.137 | 6,986 s (own) |
| copy, larger list (fitted) | 0.0861 | 0.1133 | 0.0997 | 0.2087 (0.2215 / 0.1959) | 0.1628 | 0.141 | 7,146 s (own) |
| change | -2.8 % | +2.7 % | +0.3 % | -0.4 % | -4.9 % | | |
Both designs: real-room shape 2-3 % lower with the larger list, rendered shape 3-5 % worse, the mean shape level (+1.6 % and +0.3 %), raw within the reference range.  So the second doubling of real rooms changes neither design by more than the seed noise, and the small shift between sets (real up, rendered down) is the same in both.  No "does more scene variety help both designs": no, not at this schedule, with one seed each.  The design that would benefit from more steps with more data was not tested (the registered protocol fixes 8,000 steps and 64,000 photos shown).
Pair on the larger list, seed 0 (`rtx4080/verdict_stage17_seed0.json`, one seed: the rule's own count of seeds is not met, so it is not a verdict): raw ours minus copy -0.0108 [-0.0306, +0.0070], shape +0.0042 [-0.0001, +0.0079] (the copy 4 % ahead, interval touches zero), size -0.0241 [-0.0427, -0.0065]: the same picture as the rooms list and the ViT-B pair (level raw, the copy ahead on shape, ours on scale).  The gap in shape at seed 0 was +0.0028 on the rooms list, +0.0042 here.
Decision (registered): ours failed its screen, so seeds 1 and 2 of both designs are not run; the list is not adopted.  Stage 17 ends.
Cleanup: the fetched rooms (`more_rooms_20261231`, 37,380 files, 3,540,177,969 bytes) and the merged list folder (`merged_train_20261231`, 54,299,115 bytes) were deleted on the 4080 after the last run that read them; ledger entries 3 and 4.  Disk free there 881 GB.

## Stage 20, result: decoder and trunk swapped on frozen trunks (17:42 on 2027-01-01; runs `xplant_<decoder>_on_<trunk>__long` and the fitted rescoring of the copy's decoder; `scripts/stage20_decision.py`, output `rtx4080/analysis/stage20_decision.json`)
Each cell: the ViT of a trained seed-0 rooms run (ours `detail12_moge5_blur`, or the MoGe-2 copy `moge_s_blur`) frozen, a fresh decoder of either design trained on it 4,000 steps (batch 6 + 2, still 0.5, seed 0, learning rate 2e-4 for the decoder), each decoder with its own loss.  Development photos, camera guessed (U) unless stated; S = shape (scale-aligned AbsRel); the copy's decoder takes the lower raw of its own and the fitted read-out (fitted in every cell).  0 skipped steps, 0 failed predictions, our cells 1,276 s, the copy's 3,052-3,056 s.
| cell (decoder on trunk) | shape S (ARKit / Hypersim) | raw | size U (ARKit / Hypersim) | size K (true camera) | NYU raw (diagnostic) |
|---|---|---|---|---|---|
| ours on ours | 0.1004 (0.0929 / 0.1079) | 0.1900 | 0.1365 (0.1581 / 0.1148) | 0.1367 | 0.149 |
| ours on copy's | 0.1003 (0.0894 / 0.1111) | 0.2111 | 0.1618 (0.1771 / 0.1465) | 0.1598 | 0.140 |
| copy's on ours | 0.1010 (0.0952 / 0.1067) | 0.1953 | 0.1701 (0.1954 / 0.1448); own read-out 0.1680 | 0.1553 | 0.136 |
| copy's on copy's | 0.1002 (0.0934 / 0.1070) | 0.2115 | 0.1755 (0.2020 / 0.1491); own read-out 0.1828 | 0.1563 | 0.147 |
Registered rules (shape, threshold 0.003 for "matters", 0.0015 for "not limiting"): decoder gap (ours minus copy's decoder) -0.0005 on our trunk and +0.0001 on the copy's trunk; trunk gap (our trunk minus the copy's) +0.0001 for our decoder and +0.0008 for the copy's.  **Reading: "our decoder is not limiting"** (both decoder gaps under 0.0015); neither "decoder matters" nor "trunk matters" holds.  With the trunk frozen, all four cells reach the same shape (0.1002-0.1010, spread 0.0008 against a seed spread of 0.0006 in the full runs): neither the trunk nor the decoder explains the copy's shape lead at 8,000 steps of full training (0.0995 against 0.1022), which therefore lives in the joint training of trunk and decoder (the trunk adapted to its decoder) and not in either part alone.
Not a registered rule; read from the same files (one seed each; noise in size error about 0.005-0.01, in raw about 0.01-0.02): **the scale is where the cells differ.**
- Protocol K (true camera given), size error: our decoder on our trunk 0.1367; the other three cells 0.1553-0.1598 (ours on copy's 0.1598, copy's on ours 0.1553, copy's on copy's 0.1563).  Only the pairing of our decoder with our trunk is good: our decoder on the copy's trunk is 0.023 worse than on ours, and the copy's decoder gets no help from our trunk (0.1553 against 0.1563).
- Protocol U (camera guessed), size error: 0.1365 for ours on ours; 0.1618 ours on copy's; 0.1701 copy's on ours; 0.1755 copy's on copy's.  The copy's decoder pays 0.019 for guessing the camera (0.1755 against 0.1563), ours 0.002 (0.1618 against 0.1598, on the copy's trunk) and none on its own trunk: **our decoder's focal estimate is the reason it beats the copy's decoder in protocol U on the same trunk** (0.1618 against 0.1755), while with the true camera the two decoders are level on the copy's trunk (0.1598 against 0.1563).
- Raw AbsRel: our trunk gives 0.190 and 0.195 with either decoder, the copy's trunk 0.211 for both: the trunk moves the raw error by 0.016-0.021, the decoder by at most 0.005 (on our trunk) and 0 (on the copy's).
Reading (observed): (1) our scale advantage needs both parts: our trunk features AND our decoder reading them (size error 0.137 for the pair, 0.155-0.160 for every other pairing under the true camera); neither part alone moves the scale, which agrees with stages 24 and 25 (new heads on the copy's frozen trunk did not); (2) the copy's decoder loses 0.019 of scale error to its own focal recovery under a guessed camera, and our decoder's focal path avoids that loss even on the copy's trunk; (3) shape does not separate the cells once the trunk is frozen.
Hypotheses, not tested: the trunk's advantage comes from the scale term during its training (our metric loss acts on the whole tokens; the copy's scale term has weight 0.1 and reads only the class token), so that the trunk learns to carry absolute scale only under our loss.  A direct test would train the copy with a heavier scale term, or our model with a lighter one: one run of about 2 hours each; not queued (GPU hours beyond the registered queue are nearly used).
Limits: one seed of each cell; frozen trunks are the trunks of seed-0 runs only; 4,000 steps, half the usual; each decoder keeps its own loss, so "decoder" means decoder + loss (stated before the runs).
Cleanup: the two trunk files (88,267,010 bytes each) were deleted on the 4080 after this record (ledger entries 5 and 6); no queued job reads them.

## Stage 26, result: a tenfold scale term does not give the copy our scale, and costs it shape (21:24 on 2027-01-01; run `moge_s_blur_scale10_all_still_rooms__long`, seed 0, 8,000 steps, 6,968 s; rule in PREREG stage 26)
The copy exactly as in every rooms run except that its metric-scale term enters the loss ten times as heavy (weight 1.0 instead of 0.1).  Development photos, camera guessed (U) unless stated, own read-out (the fitted rescoring gives the same: size 0.1620, shape 0.1101, raw 0.2045).  0 skipped steps, no non-finite value, 0 failed predictions.
| | size error U (ARKit / Hypersim) | size K | shape S (ARKit / Hypersim) | raw (ARKit / Hypersim) | NYU raw (diagnostic) |
|---|---|---|---|---|---|
| copy, tenfold scale term | 0.1613 (0.1904 / 0.1322) | 0.1474 | 0.1100 (0.0988 / 0.1212) | 0.2053 (0.2206 / 0.1901) | 0.141 |
| copy, seed 0 (reference) | 0.1722 (0.2012 / 0.1433) | 0.1556 | 0.0995 (0.0884 / 0.1105) | 0.2122 (0.2256 / 0.1988) | 0.139 |
| copy, seeds 1 / 2 | 0.1695 / 0.1639 | 0.1584 / 0.1535 | 0.0979 / 0.1000 | 0.2127 / 0.2082 | 0.131 / 0.152 |
| ours, seed 0 | 0.1370 (0.1608 / 0.1132) | 0.1370 | 0.1022 (0.0925 / 0.1118) | 0.1868 (0.2029 / 0.1708) | 0.142 |
Rules (registered): size error U <= 0.150 "explains", <= 0.155 "helps", above "does not help"; shape <= 0.1025 or a gain is a trade.  **Result: 0.1613 > 0.155: "does not help"; and the shape guard fails (0.1100 against 0.1025: +10.6 % over the copy's seed 0; ARKit +11.8 %, Hypersim +9.7 %).**  The size error is 6 % below the copy's seed 0 and 4 % below its three-seed mean (0.1685), the lowest of all four copy runs by 0.003, inside the noise of about 0.005-0.01, and it closes 31 % of the 0.1722-0.1370 gap against seed 0 (25 % against the mean); the rule needed 80 % for "explains" and a size error of at most 0.155 (10 % below seed 0) for "helps".
What the training log adds (observed): the scale term itself hardly moved: its training value falls from 0.99 to 0.029 for the normal copy and from 0.99 to 0.027 for the tenfold one (the logged value of the tenfold run is 10 x this: 9.88 to 0.274), a 7 % lower value at ten times the weight.  The gradient norm is larger (median 11.0, maximum 321, against about 4 for the normal copy) and nothing diverged.  So the class-token scale head does not fit the per-photo scale target much better when pushed ten times harder: the limit is not the weight.  (The target is the scale that aligns the copy's own predicted shape to the labels, so it inherits the shape's errors; with the shape worse by 10 % the target is noisier, which could hide a small gain; not separated here.)
Reading: the hypothesis of stage 20's note (our trunk carries scale because our loss weights it fully; the copy's is weighted 0.1) is not supported at the tested weight and in the copy's squared-log form.  The cost is the shape.  What is not excluded (one seed; the confounds registered before the run): our L1-like form of the term, or a term that acts on every pixel's depth rather than on one number per photo, which the copy's scalar target cannot imitate, and the joint training of the decoder with the trunk.  No further arm is queued for this question.
After stages 20, 24, 25 and 26 the record on "why our scale is better" is: not the class-token head (24), not our form and loss on a frozen copy trunk (25), not the weight of the copy's own scale term (26); it needs our trunk and our decoder together (20), and the copy's decoder loses 0.019 to its own focal recovery under a guessed camera (20).  Each of these is a single seed.

## Stage 14 addendum, result: the comparison against the fuller copy (three seeds; 23:43 on 2027-01-01): matches, as against the plain copy
The copy with MoGe-2's finest patch loss on every labelled pixel (`moge_s_blur_fine`, 35.10 M; PREREG stage 14 addendum), seeds 0, 1, 2, against our ViT-S (`detail12_moge5_blur`, 22.94 M) on the same three seeds, same rooms recipe, 8,000 steps, last weights, camera guessed, development photos, `remote/verdict.py --margin-share 0.05`, the copy's lower of own and fitted read-out per seed (the fitted one won in all three).  Files `rtx4080/verdict_fullcopy_{all,clean}.json`.  All six runs complete, 0 skipped steps, 0 failed predictions.
| | every development photo | without the two shared scenes |
|---|---|---|
| raw, ours by seed | 0.1868, 0.2019, 0.1921 | 0.1845, 0.2003, 0.1958 |
| raw, fuller copy by seed | 0.2042, 0.2165, 0.2131 | 0.2083, 0.2221, 0.2235 |
| raw difference, ours minus copy (room interval; t-interval) | -0.0176 [-0.0322, -0.0041]; [-0.0363, +0.0010] | -0.0244 [-0.0399, -0.0068]; [-0.0580, +0.0092] |
| by seed | -0.0174, -0.0146, -0.0210 | -0.0237, -0.0219, -0.0276 |
| shape (scale-aligned), ours minus copy | +0.0030 [-0.0002, +0.0058] | +0.0028 [-0.0025, +0.0065] |
| size, ours minus copy | -0.0284 [-0.0429, -0.0161] | -0.0346 [-0.0524, -0.0192] |
Margin (5 % of the copy's mean raw): 0.0106 and 0.0109.  **Verdict: "matches" in both readings**: the upper end of the room interval is below the margin and every seed is below it; "beats" fails because the t-interval reaches above zero (+0.0010; +0.0092).  The plain-copy verdict of stage 11 is the same: "matches" (raw -0.0161 [-0.0327, -0.0007] on all photos; -0.0255 [-0.0410, -0.0070] without shared scenes).
What the finest loss did to the copy (observed, three paired seeds): raw by seed 0.2042 / 0.2165 / 0.2131 against 0.2096 / 0.2113 / 0.2082 for the plain copy (fitted read-out for the fuller copy's three, lower read-out for the plain one's three): -0.0054, +0.0052, +0.0049, mean +0.0016 (worse, inside the copy's own seed spread of 0.208-0.211); shape 0.0995 / 0.0979 / 0.0999 against 0.0995 / 0.0979 / 0.1000 (no difference); size error 0.1673 / 0.1731 / 0.1640 (fitted read-out) against the plain copy's 0.1722 / 0.1695 / 0.1639 (own read-out), no difference.  So MoGe-2's finest patch loss, restored on the copy, changes nothing measurable at this size and schedule, in agreement with the screen of stage 14; our design's shortfall in the comparison does not come from the copy lacking it.  NYU raw (diagnostic only): 0.1273 / 0.1333 / 0.1503 for the fuller copy.
The ViT-S comparison therefore stands as: ours is level with the copy on raw AbsRel within 5 % (it is lower by 7.7-8.3 % of the copy's mean, with the lower end of the room interval far below and the t-interval reaching zero), better on the scale (size error about 17 % lower on all photos), and about 3 % behind on shape.  Against the larger copy (35.10 M vs 22.94 M, 351 vs 88.85 GFLOP) that is about 35 % fewer parameters and a quarter of the compute.
