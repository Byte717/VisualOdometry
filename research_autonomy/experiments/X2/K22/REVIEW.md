# K22, independent review before the score (2026-12-23): ready, no blocking point

## Minor points
- READING 'ALL FOUR VALUES' CONFIRMED. The amendment says 'Every mark on the drop must hold against both' controls and 'Every mark on a share or a drop must hold in both fits, unless a fit is named'. So 'upper end below .20' needs all four values too, for MetricScenes and for PanoInfinigen's block. The code does this. Only 'both parts above 0' is fit 1 alone, because there the text names the fit. No change needed.
- ANSWER TO THE LEAD'S 14:57 QUESTION (map against row, median ln depth). More than .05 apart: 0 photos for MetricAnything and FoundationGeo, 2 for UniDepthV2, 5 for UniK3D. These are 5 different photos, all MetricScenes: ms_074/000109 (.42 UniDepthV2, .58 UniK3D), s4d_6w9a2GjuR74/41775108_f99 (.21), s4d_Eo5PjJS6PSU/228628629_f99 (.09), s4d_yn54v2_AzQs/21755088_f99 (.08 in both), s4d_PUWSienaVco/68468468_f99 (.05). Cause: two depth layers. Only .11 to .22% of the map's pixels lie between the two medians, so the median jumps when the map is made smaller. Map and row belong together: their median errors against the truth differ by at most .0003 on these photos. Nothing has to be redone. The verdict does not use the row; e_ens is made from the maps only.
- One other photo (indoor_00178_r024/v2, UniK3D) has a median error .092 apart between map and row, although the depth medians agree (.001). It touches only e_members, which the score does not read. I did not look further into the cause.
- The self test does not check the fold key: with 'x1:' instead of 'k22:' no assertion about folds fails. I checked the real folds with my own hash code: all 1,258 are right.
- One self-test case is fragile. 'Drop in fit 1 only' also asserts both_parts = False, but the true drop inside each part is 0 there, so the sign is chance. With another random stream the case failed on both_parts, although the verdict (NOT RESOLVED) was right. This does not touch the score.
- `score` would accept an empty or short `learned` list in a head file. I checked all 30 files: each list equals exactly the train and stop places minus the places of its fold.
- Known limit, not a fault of the code: most video places are named by a YouTube id. The same real place under another name cannot be excluded. The amendment fixes the `scene` name as the place, and all heads have the same split. I found no near-equal names among the named places, no source folder with two scene names, and no scored landmark name inside a MegaDepth name or the reverse.
- Report-only counts of removed views (75, 202, 40, 201) are for scored places only, as NOTES.md says. Over all places, gate, stop and MegaDepth included, they are 313, 254, 46, 317. Say which one is meant in the result.
- Before scoring: commit exactly sha1 0b24393d32bdb04a77d2dd6f91b903cbb9d57a68 (the Mac copy still has it at the end of this review; the cluster copy had it when I submitted my job). Compare the cluster copy once more. Add my GPU job 2103322 (.09 GPU hours) to the time in NOTES.md: about 1.45 in all, limit 2.5.

## Numbers of the reviewer
No share, drop, spread, correlation or verdict on real scored places was computed or printed.

PLACES (own code from the raw index files, own roles, own hashes)
- 1,258 places against 1,258: 0 differences in photo, family, part name or fold.
- 0 scored places with a MegaDepth row; 82 MetricScenes places removed for it, as in the amendment. 0 scored places in gate or stop.
- Roles of all 17,584 views equal mine. No photo id twice. PanoInfinigen: 692 places from 692 different houses or worlds, so no house is in two folds.
- Report-only view counts repeated: 992, 4,648, 1,994, 822 views; 75, 202, 40, 201 removed.

HEADS
- 30 files: 0 with a wrong `learned` list, photo order, shape or truth. Five seeds each. No two feature sets give the same predictions.
- The builder did not keep the script version that trained the heads. So I trained 3 of the 30 sets again on the GPU, with my own split and K3's `heads`: DINOv2 fold 4, SigLIP 2 fold 1, V-JEPA 2 fold 3. Largest difference in any prediction .0000, same steps for all 15 seeds.

ENSEMBLE
- Picture and depth of all 1,258 photos equal my own crop from the source frame.
- e_ens computed again with my own code from the four maps: largest difference 0.000000, pixel counts equal, no ensemble pixel without a value.
- Each member has exactly 1,258 rows, all regime U. The settings (U, --maps, --mapsize=384) are those of Block B's own member runs in the job logs. Sign is ln(predicted / true) for both heads and ensemble.
- UniDepthV2: exactly 4 photos have a size with the rounding fault. Aspect ratios run from .65 to 1.87, inside the model's limits .5 to 2.5. I read `get_paddings` in the published code: the repair changes nothing for other sizes.

STATISTICS AND VERDICT (own code: least squares per draw, own bootstrap draws, own verdict rule, made-up data)
- 57 made-up worlds, 114 verdicts. My rule on the script's numbers gives the same verdict in 114 of 114.
- With my own separate draws: the same in 113 of 114. The one other case was KILL against NOT RESOLVED, a borderline case (400 draws).
- Point values of share, drop, sd and ratio: largest difference .00005 (rounding). Interval ends with 2,000 draws each: median difference .002, largest .023.
- Checked by reading and by these runs: a from fit 1 in both fits; one intercept per part; draws over places within a family; the right second control for each trunk (378 px for SigLIP 2, 224 px for V-JEPA 2); the X1.9 table for a K3 that was not read. K3's RESULT.md says NOT READ for the test, so for both trunks.

SELF TEST
- Passes on the Mac (50 s). On the cluster it passes without the slow fold-head part.
- 14 faults put in on purpose (13 caught): MegaDepth from kept rows only, leak through the family name, any instead of all controls, <= for <, no room rule, PanoInfinigen without spread or without room, wrong sign, a from fit 2, one part only, one control only, wrong photo, no `learned` guard. Not caught: the fold key.

JOBS
- Three failed jobs: 2101515 and 2102419 (UniDepthV2's one-pixel map), 2102474 (two old one-pixel maps found by the new shape check). All were redone in 2102822, exit 0. The feature job and the three head jobs ended with exit 0. No log prints a share, drop, spread or correlation.
- The six scripts (x1_trunk, b_panel, predict, train_c1, models, x2_places) had the same sha1 on Mac and cluster. The first five have no uncommitted change.
- No k22.json exists, so the one look is still unused. My folder on the cluster is deleted; my job log x2_k22rev_2103322.log is still in the slurm folder.
