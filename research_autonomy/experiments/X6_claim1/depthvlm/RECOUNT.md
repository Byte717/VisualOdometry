# DepthVLM as a fifth member: independent recount
Filed by the lead 2026-12-23 14:02 EST. Checks section 1 of `context/driver/X8_ideas.md`. The driver's 20 numbers agree; four of the sentences around them change. Exposed data, screening only.

## table
Protocol: exposed data; e = -ln(metric_scale) from DIMED's public per-photo files; true camera given to every model; raw size error, no alignment. The base is the equal log average of metricanything_pointmap, foundationgeo, unidepth_v2 L and unik3d L (all `_withK`); the fifth model joins at weight 1/5.
Photos: 4,325 (NYUv2 654, KITTI 652, ETH3D 373, iBims-1 100, DDAD 1000, DIODE 771, HAMMER 775). Places: 654 / 28 / 10 / 100 / 1000 / 20 / 7. No unusable rows. The 81 rows of ETH3D delivery_area, pipes and terrace were dropped by name before their values were parsed.
Four alone: mean |e| .0853 [.0706, .1007]. Brackets are 95% intervals, 2,000 draws of places inside each set. Gain = % lower mean |e| (minus = worse).

**A. Main table (my definitions, fixed before I read the driver's text)**
s = weighted mean |e| of the fifth model / that of the four. r = weighted Pearson correlation over all photos.

| Fifth | alone | five | s | r | gain % | gain %, set averages made equal | gain % without DDAD |
|---|---|---|---|---|---|---|---|
| DepthVLM (4B) | .1675 | .0943 | 1.96 [1.71, 2.27] | .65 [.42, .75] | **-10.55 [-15.58, -4.88]** | +3.72 [2.04, 5.74] | -10.97 [-16.44, -4.75] |
| Metric3D-v2 giant | .1457 | .0864 | 1.71 [1.51, 1.98] | .54 [.41, .63] | -1.36 [-4.99, 1.79] | +6.53 [4.69, 8.99] | -2.38 [-6.44, 1.06] |
| DA3METRIC | .0947 | .0793 | 1.11 [1.01, 1.23] | .65 [.42, .79] | +6.98 [5.07, 9.48] | +4.35 [2.76, 6.29] | +6.58 [4.54, 9.26] |
| Depth Pro 2 L | .0958 | .0809 | 1.12 [1.03, 1.22] | .67 [.45, .76] | +5.14 [3.27, 7.29] | +2.22 [1.04, 3.67] | +5.11 [3.09, 7.48] |
| MoGe-2 | .0921 | .0831 | 1.08 [0.97, 1.18] | .81 [.64, .89] | +2.58 [0.40, 5.03] | +0.67 [-0.56, 1.96] | +2.53 [0.17, 5.18] |

"Set averages made equal" = in each set the fifth model's error is shifted so its set average equals the four's. This uses the truth, so it is a diagnostic only.

**B. Same s and r in the driver's definition (worked out after reading his table)**
Inside each set, s = root-mean-square ratio and r = uncentred correlation; then averaged over the seven sets. Last column: ordinary (centred) correlation inside each set, averaged.

| Fifth | s | r uncentred | r centred |
|---|---|---|---|
| DepthVLM | 1.54 [1.46, 1.72] | .42 [.37, .48] | .34 [.26, .39] |
| Metric3D-v2 giant | 1.40 [1.30, 1.57] | .41 (.415) [.35, .47] | .47 [.41, .53] |
| DA3METRIC | 1.16 [1.05, 1.29] | .44 [.37, .53] | .54 [.48, .62] |
| Depth Pro 2 L | 1.39 [1.30, 1.47] | .56 [.48, .61] | .59 [.49, .64] |
| MoGe-2 | 1.21 [1.13, 1.28] | .72 [.68, .76] | .75 [.69, .79] |

**C. Gain % per set**

| Fifth | NYUv2 | KITTI | ETH3D | iBims-1 | DDAD | DIODE | HAMMER |
|---|---|---|---|---|---|---|---|
| DepthVLM | 6.5 [4.8, 8.1] | -6.0 [-10.0, -2.4] | 18.4 [16.2, 20.2] | 6.1 [-0.1, 11.6] | -5.5 [-9.1, -2.1] | 0.3 [-7.4, 7.3] | **-37.3 [-64.0, -26.0]** |
| Metric3D-v2 giant | 0.3 [-2.5, 3.0] | 19.3 [14.7, 23.9] | 5.1 [-10.5, 18.4] | 7.1 [-1.3, 14.8] | 11.2 [10.0, 12.4] | -16.5 [-25.8, -8.3] | -4.0 [-14.0, 1.2] |
| DA3METRIC | 1.0 [-0.9, 2.7] | 16.0 [10.2, 21.0] | 14.0 [4.5, 25.5] | 5.0 [1.4, 8.4] | 11.9 [10.7, 13.0] | 11.5 [7.0, 15.4] | 1.3 [-1.4, 3.3] |
| Depth Pro 2 L | -0.6 [-3.1, 2.0] | -10.6 [-16.1, -5.8] | 5.4 [1.0, 10.5] | 3.8 [-1.4, 9.4] | 5.5 [3.4, 7.4] | 9.8 [6.1, 13.1] | 6.2 [2.4, 12.9] |
| MoGe-2 | 0.3 [-0.9, 1.6] | 4.8 [0.3, 9.2] | 3.3 [-1.5, 9.4] | -4.4 [-7.8, -1.1] | 3.1 [1.5, 4.7] | 5.5 [0.8, 9.9] | 2.7 [-1.9, 9.1] |

**D. DepthVLM and HAMMER (looked at afterwards)**
- Leaving out HAMMER, DepthVLM's gain is **+4.8 [2.2, 7.3]**. Leaving out any other single set, it stays between -10.8 and -15.3.
- Points of the -10.55 by set: HAMMER -13.58, DDAD -0.41, KITTI -0.31, DIODE +0.05, NYUv2 +0.48, iBims-1 +0.61, ETH3D +2.61.
- Making only HAMMER's set average equal turns -10.55 into +2.75. Doing it for any other single set leaves -9.9 to -10.9.
- On HAMMER, DepthVLM's average e is +.631 (depth too large by a factor of about 1.9); the four's is +.215.

**E. Which runs always had the true camera**
- No `_withK` in the name, but always the true camera: only `metric3d_v2` (the L size) and `metricanything_depthmap`. The dataset card says so, and they are the only two of the 44 runs that have neither the suffix nor a `_withK` twin.
- Four more runs also exist only with the camera, and their names say it: `metric3d_v2_vits_withK`, `metric3d_v2_vitg_withK`, `da3_metric_withK`, `depthvlm_withK`.
- The trap: the four WITHOUT camera plus `metric3d_v2` seems to gain +13.1 [9.6, 17.1]. `metricanything_depthmap` gives +14.5 in the same way.

## agrees_with_driver
True

## differences
**The numbers agree; four of the sentences around them need a change.**

**Number by number (driver / mine)**

| Fifth | s | r | gain | gain, equal set averages |
|---|---|---|---|---|
| DepthVLM | 1.54 / 1.54 | .42 / .42 | -10.6 / -10.55 | +3.7 / +3.72 |
| Metric3D-v2 giant | 1.40 / 1.40 | .42 / .415 | -1.4 / -1.36 | +6.5 / +6.53 |
| DA3METRIC | 1.16 / 1.165 | .44 / .44 | +7.0 / +6.98 | +4.4 / +4.35 |
| Depth Pro 2 L | 1.39 / 1.39 | .56 / .56 | +5.1 / +5.14 | +2.2 / +2.22 |
| MoGe-2 | 1.21 / 1.21 | .72 / .72 | +2.6 / +2.58 | +.7 / +.67 |

- All 20 agree up to rounding. The table gives no intervals; mine are in the table field.
- His +13% trap: confirmed, 13.1 [9.6, 17.1].
- His 4.4 million photos, eight sources, 80 GPUs for two days: confirmed in the paper. 80 x 48 h = 3,840 GPU hours.

**What s and r mean.** The text says "error relative to the average" and "correlation". The table holds the root-mean-square ratio and the UNCENTRED correlation, each taken inside a set and then averaged over sets. With the plain reading (ratio of mean |e|, ordinary correlation over all photos) DepthVLM is 1.96 and .65, not 1.54 and .42. State the definition.

**Sentences to change**
1. "It still harms the average, because its set averages wander." Too broad. One set does it: HAMMER costs 13.6 points of a net loss of 10.55. Without HAMMER, DepthVLM HELPS by 4.8 [2.2, 7.3] (looked at afterwards). Making only HAMMER's average equal gives +2.75.
2. "Low correlation does not need another trunk. Two DINOv2 models have it as well." True only for the uncentred r. With the set average removed inside each set, DepthVLM is .34, Metric3D-v2 giant .47 and DA3METRIC .54. The differences are -.13 [-.20, -.07] and -.20 [-.29, -.14]. So the non-DINO model does have the least related errors once set averages are out. One model cannot show that the trunk is the reason.
3. "The table flatters three models" (DDAD). Dropping DDAD moves the three gains by only 0.4 to 1.0 points. DepthVLM does not profit there: joining makes DDAD 5.5% worse. DIMED also lists MetricAnything pointmap, a member of the frozen four, as trained on DDAD. That is not mentioned.
4. "Over 15 published runs with s below 2.2 ... about ±4 points."
   - I also get 15 runs and a leftover of 4.4, but 8 of the 15 are runs WITHOUT camera and many are sizes of the same model.
   - 4.4 is the leftover of a line fitted to the same 15 runs. Leaving one run out each time gives 4.9.
   - The largest miss, 13.9 points, is DepthVLM itself.

**Outside section 1, but it matters for K51 (section 4).** K51 says DepthVLM's encoder "has already seen 4.4 million photos with metres". The sources point the other way:
- The paper's stage 1 freezes the whole vision-language model.
- Its full strategy is labelled "Stage-1 + Stage-2 (freeze ViT)".
- The public script train-stage2.sh passes `--freeze_vision`.

So the picture encoder was most likely never trained on metres; the language model and the depth head were. I did not compare the weights. Check that before spending anything on K51.

**Size of the encoder.** The 4B model uses SigLIP2-Large (300M), as the Qwen3-VL report says. K3 tests so400m. Section 1 calls it "one of K3's two trunks"; it is the same family, not the same model. Section 4 does say this.

## wording
"On seven public sets that were already exposed (4,325 photos, true camera given to every model, no alignment), adding DepthVLM-4B as a fifth equal member made our four-model log average worse: mean |log size error| rose from .085 to .094, or 10.6% (95% interval 4.9 to 15.6%, places redrawn within sets). The whole net loss comes from one set, HAMMER (close-range table scenes, 7 places); without it, a check made afterwards, the same step lowers the error by 4.8% (2.2 to 7.3%). DepthVLM-4B is built on the Qwen3-VL 4B vision-language model, whose picture encoder is a SigLIP 2 Large of about 300M parameters. It was trained on 4.4 million photos from eight sources (ScanNet++, Taskonomy, HM3D, Matterport3D, Argoverse 2, Waymo, DDAD, nuScenes), and DDAD is also one of the seven test sets."

Do not write:
- "a trunk outside DINO does not help" (one model, one size, one set decides it);
- "DepthVLM harms the average" without naming HAMMER;
- anything about the 8B model (it is in the paper, but not in these files);
- that the encoder learned metres (the public training script freezes it).

## warnings
['The intervals redraw places inside the seven sets. They do not cover the choice of sets, and here one set (HAMMER, 7 places) flips the sign for DepthVLM.', 'NYUv2, iBims-1 and DDAD photos each count as their own place, as in r10_dimed.py. DDAD photos come from shared drives and NYUv2 photos can share rooms, so the intervals on those sets are probably too narrow.', 'All seven sets are exposed. Per the DepthVLM paper, NYUv2, iBims-1, ETH3D and DDAD are also its own test sets. DDAD is in the training data of DepthVLM, Metric3D-v2, DA3METRIC and MetricAnything pointmap (one of the frozen four), according to DIMED. I did not check the training lists of the other models myself.', "'Set averages made equal' uses the truth. It is a diagnostic, not a result a user could get.", "Section B of the table, the without-HAMMER numbers and the 15-run check were made after I read the driver's section 1. Section A, the per-set gains and the without-DDAD gains were saved before that. I opened x8_vlm.py and x8_limit.py only after my numbers were final, and did not run them.", "Disclosure: I printed DIMED's public results.json for depthvlm_withK, metric3d_v2 and metricanything_depthmap. Their ETH3D summary covers all 454 photos, including the three locked scenes. I used none of those summary numbers; the per-photo rows of locked scenes were skipped by name before parsing.", 'The paper, model card, Qwen3-VL report and training script were read through a web tool that answers questions about a page, not in full by me. Which exact settings made the released 4B weights was not checked, nor whether its encoder weights equal those of Qwen3-VL-4B.', "The model card lists 5B parameters in total for DepthVLM-4B; '4B' is the name of the language model size.", 'No repo file was changed and no depth model was run. My code and logs are in /private/tmp/claude-501/s/926784174036/scratchpad/recount_vlm (recount.py, log_final_before_reading_driver.txt, out.json, after.py, after.txt, digits.py, last.py, last.txt). That folder is temporary, so copy it if it should be kept.']
