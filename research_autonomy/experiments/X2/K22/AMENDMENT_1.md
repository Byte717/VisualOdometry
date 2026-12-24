# K22, amendment 1 (2026-12-23, judge's ruling accepted by the lead before any code or score)

**AMENDMENT 1 to K22, 2026-12-23. Committed before any K22 code exists and before K3 is scored.** The text below is unchanged; where the two differ, this box rules. One bullet makes a PASS easier and says so.

- **When it runs.** Per trunk, and only if K3 ends for that trunk in PASS, "not read" or "not resolved". After a K3 KILL or "inconclusive" it is not run for that trunk. One scoring run, logged as the second look at X1.9.
- **Places.** MetricScenes: `train` places without any MegaDepth (`amd_`) frame, also counting frames the C1 filter removed: **566** (119 landmark, 442 video, 5 with both). PanoInfinigen: **692** (422 indoor, 270 nature). Stop if the counts differ. The 82 removed MetricScenes places are never scored and stay in the training part of every fold.
- **A place is the `scene` name**, whatever the folder (ms1, ms2) or family name (photo, video). Folds, bootstrap and counts use it, never the pair (family, scene).
- **One photo per place:** the full view (v0, al < .25, |e| < 1) with the lowest sha256 of `x1:<id>`. Its own family name decides its part.
- **Folds:** sha256 of `k22:<scene>`, modulo 5. All views of a held-out place leave the training part. All heads, the MoGe-2 control too, are trained again in each fold with K3's settings and five seeds. K3's saved heads are never used, because they have seen these photos. Assert that no scored place is in the training part of its fold.
- **Ensemble's error E:** computed as `e_ens` in `b_panel.py`, four members, no camera given, on the same full view cut from the source frame.
- **Two controls:** DINOv2 at 518 px, and at the trunk's own grid (378 px for SigLIP 2, 224 px for V-JEPA 2). Every mark on the drop must hold against both.
- **Two fits, one family at a time.** Fit 1: p = c + a t + b E. Fit 2 adds t², t³ and one intercept per part (landmark, video; indoor, nature). Share = b/a, with a from fit 1 in both. Every mark on a share or a drop must hold in both fits, unless a fit is named. Intervals: 2,000 bootstrap draws over places.
- **A family is readable** if the 518 px control's within-family spread is ≤ .20, the MoGe-2 control's share has its lower end above 0, and at least 250 places remain. **It has room** if the 518 px control's share has its lower end ≥ .20. Without room a drop of .20 cannot show.
- **PASS, per trunk, on MetricScenes:** readable; drop ≥ .20 with its lower end ≥ .05; spread ≤ 1.15 × each control; and the drop in fit 1, as a point value, is above 0 in the landmark part alone and in the video part alone.
- **PanoInfinigen can block a PASS but need not pass.** If it is readable, has room, and the upper end of its drop is below .20, a MetricScenes PASS becomes "not resolved". **This is the one change that makes a PASS easier than the text.** Reason: the ensemble's error on rendered scenes is probably wide (on record for MoGe-2: .26 indoor, .63 nature). In made-up data with a true photo drop of .37, the old rule then passes in 0% of runs.
- **KILL, per trunk, on MetricScenes only:** readable, has room, upper end of the drop below .20, and PanoInfinigen, if readable, does not reach drop ≥ .20 with lower end ≥ .05 and spread ≤ 1.15 × each control. There is no pooled reading.
- **Else:** "not read" if MetricScenes is not readable, otherwise "not resolved".

| K3 | K22 | X1.9 with this trunk |
|---|---|---|
| PASS | KILL | parked |
| PASS | anything else | prototype |
| not read or not resolved | PASS | prototype |
| not read or not resolved | KILL | closed |
| not read or not resolved | not read or not resolved | parked |
| KILL or inconclusive | not run | as K3 says, no prototype |

- **One prototype at most.** If both trunks qualify: the one with a K3 PASS first, then the larger fit 1 drop against the 518 px control on MetricScenes.
- **What a KILL says:** "no gain on new places of families the heads were trained on". The rule that closes every other-encoder idea stays with K3 alone.
- **What a PASS says:** this encoder makes other mistakes than DINOv2. All controls are one network, so it does not prove that DINO is the cause.
- **Report only, no marks:** share and drop for landmark, video, indoor and nature, and the number of views the C1 filter removed in each. Note beside the landmark line: DINOv2 was pretrained, without depth, on Google Landmarks v2 pictures, and some landmarks may be MegaDepth places that the index does not name.
- **Power, made-up data, control spread about .18:** PASS 0% with no DINO part, about 60% at a true drop of .20 and 90% at .25 to .30. KILL about 100% with no DINO part, 50% at a true drop of .10, 0% at .20 or more. At a control spread near .20 the KILL rate falls to about half.
- **Cost:** about 1.5 GPU hours, not .4: .35 for 5,032 ensemble predictions at an assumed 4 a second, the rest for 150 head fits (5 folds × 5 seeds × 6 feature sets). Time one fold first. If the total would pass 2.5 GPU hours, stop and ask the lead.
