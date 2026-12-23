**Lead, 2026-12-23:** accepted.

K42, amended before any score. Where it differs from X4_ideas.md, this box rules. CPU. A description: no mark, no PASS, no KILL.

RUNS. The 19 published runs made without a camera, MoGe-2 included. metric3d_v2 and metricanything_depthmap are left out: they got the true camera although their names do not say so. All 18 comparisons are listed by family (Depth Pro 1, Depth Pro 2 4, FoundationGeo 1, MetricAnything 1, other MoGe-2 3, MoGe-3 2, UniDepthV2 3, UniK3D 3), also those worse than MoGe-2. Sizes of one family are not separate methods.
PHOTOS. Published rows of the seven sets, locked ETH3D scenes dropped while reading: 4,325. Sites as in c1_score.py; sites equal, sets equal; 95% site bootstrap, 2,000 draws, fitted constants refitted in every draw. No Block B file is opened.
NUMBERS per model, gain in mean |e|: (A) raw against MoGe-2; (B) raw against MoGe-2 plus .0407, C1's stop-site constant; (C) both with their own constant from the other six sets; (D) both with their own constant from the scored photos, labelled "hindsight". MoGe-2 plus each constant is printed against MoGe-2. No "share left", no ranking by B, C or D.
GATE 1 STEP. MoGe-2 and the four members only, labelled "5 of 19 models": each with its constant from all seven sets, on ZEDD, RELLIS-3D and FIORD, no-camera runs, per set.
LIMITS. K42 cannot support or close an idea, change a mark, choose a model or constant, or be cited about C1. It covers size error only, not AbsRel or delta1. "One constant is worth as much as a new method" may not be written from K42. Allowed: "on these seven exposed sets, the constant c, chosen on ..., lowers MoGe-2's size error by x% [interval]; model A lowers it by y% [interval]".
MEANING. B near 0: on these sets the model's lead is no larger than that of one constant; it does not show that the model learned only a constant. B clearly above 0: it beats one constant here, not elsewhere. Claim 2 needs a registered test on data that none of these constants has seen.

## Judge's note

Build it: CPU minutes, first in line by D33. It cannot be read as more than a description. All three attacker amendments accepted, with one addition of mine.

Checked by me:
- 21 folders have no _withK in their name. The published averages of metric3d_v2 (.183 / .739) and metricanything_depthmap (.126 / .846) equal the with-camera figures in our literature notes, so 19 runs and 18 comparisons is right.
- Gate 1 records hold only MoGe-2, the four members and their mixtures: 5 of 19.
- 4,325 photos remain after the locked ETH3D scenes are dropped.
- Raw size errors and set biases of 17 of the 19 runs are already printed in experiments/R1/r10b_attack.json (all but moge2_vitl_normal and moge3_vitg), so column A is not news.

My addition, column B: MoGe-2 plus .0407, the constant C1 fitted on stop sites outside these seven sets. This is the same control C1 failed against, which is what D33 asked for. It also corrects the attacker's reason: he expects a hindsight gain of 7 to 10% to shrink to about 4%, but C1's result shows that this outside constant already gives 7.6% [5.0, 10.4]. So hindsight explains little of the 8.5%. The 7.6% was measured on photos prepared like training views, so K42's figure on the published runs may differ a little.

Not checked: the attacker's K42 simulations (share left .46, range -.5 to 1.0), because the cluster login had expired. Dropping 'share left' does not depend on them: a ratio with a small, noisy denominator is unreadable anyway.
