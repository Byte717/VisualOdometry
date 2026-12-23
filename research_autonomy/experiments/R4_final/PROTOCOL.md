# Final round protocol
Directive: `../../context/driver/R3_directive.md` (verbatim). This file records what it leaves open and any change, each dated before the scoring it affects.

**End rule, fixed 2026-12-23:** if no Block B source passes and Block C gives no passing candidate, the search for a new RGB-only method stops and the final report is a negative and diagnostic study. No fourth round of ideas.

## A1. GPU sweep: `../R3_explore/gpu-sweep/PLAN.md`, `../R3_explore/normal-head/PLAN.md`
## A2. Narrow lens: `A_lens/PLAN.md`

## Power, computed before any Block B source was run (`power.json`)
- Chance that a source sitting exactly on the Stage 1 limits (spread 1.5x, correlation .3, true gain about 6.5%) passes Stage 2 at 98.3%: **.32 with 150 judge sites, .69 with 300, .79 with 450**. With spread 1.2x and correlation .2 it is .84 or more.
- So the directive's 150 judge images would miss a real but modest source about two times in three.
- **Change 1 (more permissive on size, not on the bar):** the Block B panel is enlarged with NYUv2, KITTI and DDAD to about 300 judge sites. Pass thresholds and controls stay as written.
- Confirming a 5% gain on reserved data needs roughly 70 to 500 independent sites, depending on how much a method changes each image. The reserved panels have far fewer (50 and 52 crops; Oxford Spires has a handful of sites). **As they stand they cannot confirm a 5% gain.**

---
# Amendment 1 (2026-12-23, before any Block B source or Block C model was run)

## Block B: common rules
- **Panel** (`code/b_panel.py`): 654 exposed images, ten families, dev and judge halves split by site. Neighbouring NYUv2 and DDAD frames are pooled into one site. **197 judge sites**, short of the 300 hoped for: chance to pass at the exact Stage 1 limits is roughly .45. A miss there is weak evidence; a miss on spread, correlation or coverage is not.
- **Blind:** builders see `data/r4/B/blind` (photo, ensemble log depth, ensemble focal). They do not open `data/r4/B/truth` or `full`. Debugging uses ARKitScenes and TUM images, which are not on the panel.
- **What a source returns** per image: `c`, the log correction it proposes to the ensemble's depth, or "not covered". Source error = ensemble error + c. The ensemble's focal error is inside both, by nature.
- **Stage 1** (100 dev images, 10 per family), on covered images. Stop if: sd of source error > 1.5 x sd of ensemble error; or correlation of the two > .3; or coverage < 50% (30% for B3). Error spread is taken around the source's own mean, since a constant can be fitted on dev.
- **Stage 2** (rest of dev for fitting, then the judge half once): new = ensemble + w (c - m), with one weight w and one offset m fitted on all dev images by mean |e|, families equal. Controls and pass rule as in the directive. Families are weighted equally, sites within families equally, 98.3% site-bootstrap interval.
- A constant shift is a control, so a source must beat ensemble + m alone.

## B1, inserted ruler. *Not novel* (Metric from Human, 2024); kept as an information test
- Editor: Qwen-Image-Edit-2511 with its Lightning LoRA (Apache 2.0). Fallback if it cannot run in the node's memory: FLUX.2 klein 4B (Apache 2.0).
- Two objects, each inserted alone: a standing adult (taken as 1.70 m) and a standard interior door in a frame (2.03 m). No size is given in the prompt, and no mask or box. Four seeds each.
- Input is padded to a size the editor does not stretch. Output is registered to the input before measuring.
- Pixel top and bottom from a detector box plus a segmentation mask. Metric height under the ensemble's geometry at the contact point, H. Correction c = median over valid inserts of ln(true height / H).
- An insert is valid if found, not cut by the image border, and standing on a surface. Covered = at least 3 valid inserts.
- Extra control: the object's height replaced by the panel-wide median fraction of image height.

## B2, comparisons
- Model: Molmo3-4B (Apache 2.0). Second model, reported but not used for the decision: Qwen3.5-9B.
- 24 reference photos from the dev half, log-spaced in true central distance from 0.6 to 60 m, never from the query's family. The builder gets only each reference's distance.
- Question: which photo's centre is farther from the camera. Both image orders. No thinking mode.
- The query's central distance is the value that best fits all votes under a logistic curve in log distance; its slope and lapse rate are fitted on the references against each other. c = ln(that distance) - ln(ensemble's central distance).
- Known weakness: Molmo3 was trained on metric depth that includes NYUv2, DIODE and DDAD. Results are also given without them.
- Baseline to beat: the ordering given by the ensemble itself.

## B3, real ruler (reference method, not a candidate for novelty)
- Qwen3.8-27B at 4 bits (Apache 2.0) lists up to 8 visible objects with a box and a plausible range of real height. SAM 2.1 (Apache 2.0) gives the mask. Same geometry as B1.
- c = median over objects of ln(middle of range / H), weighted by 1/(log width of the range)^2. Covered = at least 2 objects fully in view.

## Block C1: recipe gate
- **Training families (7):** ARKitScenes and Argoverse 2 (have); MetricScenes (real photos, CC BY 4.0); PanoInfinigen indoor and nature (BSD-3); Hypersim (CC BY-SA 3.0); TartanAir V2 (BSD-3 / CC BY 4.0); CARLA varying cameras (CC BY 4.0). Taskonomy is out, because its licence needs the owner's acceptance.
- AGENTS.md calls Hypersim and TartanAir "exposed, diagnostic-only". That limits evaluation claims. They are not scored here, and the directive names them for training. MoGe-2 trained on both, so its errors there look small.
- About 5 frames per site. 10% of sites per family, chosen by hash, are held out for early stopping and the gate. MetricScenes: `Grossmünster_0` dropped; Stereo4D part given half weight, because its authors filtered it to within 0.5 to 2 times MoGe-2's own scale.
- **Recipe follows MAGE:** MoGe-2's encoder is copied; its scale head stays frozen; geometry stays frozen. MAGE's loss (weight floor .32, width .22), AdamW, 95 warm-up steps, constant to step 550, cosine to 2%. 1,700 steps. Colour, JPEG and blur changes; mild crops. At least 75% of views are full frames.
- **Two forced departures:** effective batch 96, not 192; 1,200 tokens, not 3,150 to 3,600. Reason: at 1,200 tokens this card trains 12 images a second, so MAGE's own setting would take about 23 hours a run.
- **Three configurations, fixed now:** (a) learning rate 1.12e-6; (b) 4.5e-6; (c) as (a), with half of all samples from the two families released after MoGe-2 (MetricScenes, PanoInfinigen). One seed each. The winner is chosen on held-out training-family sites only, then gets two more seeds.
- **Projected time:** about 3.8 GPU hours a run, 19 GPU hours in all.
- **Pass:** better than MoGe-2 on held-out sites in at least 6 of 7 families, and at least 8% better on the seven benchmark sets with an interval above 0. The directive said 4 of 5; 6 of 7 is the same share, rounded up.
- **Fail:** no further training this round.

# Amendment 2 (2026-12-23, before any training run or source score)
- **Held-out sites are split in two**, so the gate is not read on the sites used to choose. By hash within each family: first 10% (at least one) "gate", next 6% (at least one) "stop". Early stopping and the choice of configuration use "stop" only.
- **Gate comparison:** full views, sites equal within a family, three seeds of the winner averaged per image error (mean of |e| over seeds, not |mean e|).
- Views: each frame full, plus one mild crop drawn 20% of the time (area factor down to .6, aspect change up to 1.5).
- Input shapes: 12 fixed shapes of about 1,200 tokens, same in training and scoring, which removes the input mismatch found in Block D.
- Views are dropped if frozen MoGe-2's aligned error is .25 or more or its scale error is a factor e or more. Counts are logged.
- B2's 24 reference photos come from dev images outside Stage 1, at most four per family, one per site.
- Block B scoring code (`code/b_score.py`) was tested on made-up sources: it passes an informative one and fails an empty one.

# Amendment 3 (2026-12-23, before any Block B source was scored and before any C1 training run)
Independent checkers found faults in two sources. The repairs used no panel truth, but they were made **after looking at Stage 1 pictures and proposed corrections**, so Stage 1 is not a fresh test of these repairs. Earlier versions are scored beside them and never decide.

- **B1, "standing on a surface":** the measured point must be the object's own base, on the surface found there. (a) Plane share at least .6, angle at most 50 degrees; (b) people: a shoe or foot is detected at the bottom of the mask; (c) doors: straight lower edge (at least .7), width/height below .65, foot point within 4% of the door's height of its own outline; (d) both: camera at least .25 object heights above that surface, and no depth jump above .2 in logs beyond what the surface explains. Height is taken along the ground normal at the foot point. Deciding file `b1_stage1.jsonl`. Reported beside it: `b1_variants/{first,literal,valid_person}.jsonl`.
- **B3, partly hidden objects:** every listed object is shown again to the same model (red box plus enlarged surroundings) with the question "Is any part of this object, especially its bottom, hidden behind something else or cut off by the edge of the photo?" Yes, or no usable answer, means rejected. The wording was chosen on 288 off-panel objects labelled by eye. Fields `c`, `covered`, `n` decide; `c_v1`, `covered_v1` are reported beside them. The weighted median is interpolated; the plain one is `c_step`.
- **B2:** no change. The builder's own zoom control already fails (a centre crop is called nearer in 20 of 20 photos).
- **Training data left out** (reasons were found by the checkers, none from a training result):
  - Hypersim `ai_039_010`, `ai_021_010`: wrong depth behind glass or curtains.
  - TartanAir `OldIndustrialCity` (scale about 1.1 to 1.3 times too large, some assets 2 times) and `SoulCity` (leaves missing from the depth).
  - MetricScenes video: frames with median depth of 10 m or more, and folders whose own frames disagree in scale by more than .2 in logs. Scale noise grows with distance there.
  - MetricScenes photo folders `ms_146`, `ms_042`, `ms_366`, `ms_300`: scale far from another reconstruction of the same place.
- **Known limits accepted:** CARLA has 8 towns, so its gate line rests on **one** town. Hypersim kept 211 of 457 scenes, all at 60 degrees. PanoInfinigen nature is a noisy teacher (error spread .63 against .26 indoors). MoGe-2 trained on ARKitScenes, Argoverse 2, Hypersim and probably TartanAir, so their gate sites are not new to it.

# Amendment 4 (2026-12-23, before any C1 gate-site or benchmark score was read)
Known when this was written: Block B's three stops, and C1's errors on 'stop' sites at step 170 of 1,700. Source: the driver's rulings, `../../context/driver/R4_rulings.md` (verbatim). They stand as written; this section only says how they are carried out.

## C1 gate, final form (`code/c1_score.py`, tested on made-up runs)
All three must hold, for the three seeds of the winner:
1. Lower |e| than MoGe-2 on gate sites in at least **5 of 6** families. CARLA is reported and not counted, because its gate line is one town. This changes the outcome only if CARLA and exactly one other family fail; that case will be disclosed.
2. At least **8%** lower macro |e| on the seven benchmark sets, 95% interval above 0. Unchanged.
3. **New:** lower macro |e| than MoGe-2 plus one constant, interval above 0. The constant is fitted on the stop sites, families equal.

- **Winner:** lowest family-equal |e| on stop sites at each run's own best checkpoint, seed 0 only. Seeds 1 and 2 of configuration (b) were started early on idle GPUs; if (b) loses they are logged and set aside.
- **Reported, not deciding:** every set, the macro without each set ("concentrated" if under 8% without KITTI or without HAMMER), families MoGe-2 trained on against the others, ZEDD, RELLIS-3D and FIORD in the same look, and the ensemble plus MoGe-2 against the ensemble plus C1.
- MoGe-2 is scored at its normal evaluation setting. C1's correction is new minus old branch, both at 1,200 tokens.
- **Label if it passes:** "MAGE-style separate scale branch, reimplemented on open data with a smaller recipe; exposed benchmarks." It is a control and a practical baseline, not a candidate.
- **Correction audit** (`code/c1_audit.py`) runs whatever the verdict. It compares the correction applied with the correction needed, split into a family-average and a within-family part. It cannot lead to a rescaled model.
- **Before scoring:** a check that no training site comes from a benchmark set.

## C2, if C1 passes (replaces the 2x2 as the deciding test)
- **Candidate, named now:** the randomized arm. Same data, steps, learning rate, loss, input shapes and stopping rule as the C1 winner; only the views differ. 3 seeds.
- **Views:** half full frames, half virtual pinhole cameras cut from the same frame. View angle from the frame's minimum up to native, pitch offset up to 15 degrees, roll up to 10, random aim, always inside the photo. 8 per frame. Depth is re-projected and frozen MoGe-2's error recomputed.
- **No pixel is enlarged.** The view angle is at least the one at which the network input has the photo's own resolution. Measured on 300 frames per family, this leaves ARKitScenes, Argoverse 2 and Hypersim able to go from about 47 to 62 degrees down to 27 to 36, MetricScenes photos and most PanoInfinigen views able to narrow, and TartanAir, CARLA and MetricScenes video almost unable to. Frames that cannot narrow stay full frames. TartanAir and CARLA already have varied cameras.
- **Roles** (train, stop, gate) come from the native index, never from the virtual views.
- **Counts if** at least 5% lower macro |e| than the native arm, interval above 0. **Candidate passes if** the ensemble plus this model at equal weight is at least 5% better than the ensemble, interval above 0, and beats both the ensemble plus MoGe-2 and the ensemble plus C1 with paired intervals above 0. One seed is added at a time and |e| averaged over seeds; sites and seeds are both resampled.
- **Sites factor:** secondary, only on idle GPUs, never deciding.

# Amendment 5 (2026-12-23 10:21 EST, before any C1 gate-site or benchmark score was read)
Source: an independent review of the scoring code. It ran the whole pipeline with frozen MoGe-2 weights and with seven kinds of made-up runs, and re-derived every number with its own code. The arithmetic and all seven verdicts agreed. The marks, the winner rule and the verdict rule do not change.
1. **Same photo preparation in training and scoring.** Every training, stop and gate view was shrunk to at most 700 pixels and saved as JPEG 95; the benchmark path fed the original photo. Amendment 2 says this mismatch is removed, so the benchmark photos now go through the same two steps (`code/c1_panel.py`). They need no truth and can be done at use time. On frozen MoGe-2 the mismatch moves the log scale by .017 on average over the seven sets. **This is the deciding input.** The same models are also scored on the original photos (`panel_orig`): reported, never deciding.
2. **The constant in condition 3** is fitted on stop-site errors stored at a reduced setting (.0407). Amendment 4 says MoGe-2 is scored at its normal setting; refitted there it is .0469 (for ARKitScenes and Argoverse 2 estimated from stored views). Condition 3 must now hold for **both** constants, which is stricter.
3. **Refusals.** The evaluation stops if a run has not finished. The scorer stops on a missing or invalid prediction, and on anything but seeds 0, 1 and 2 of one configuration.
4. **Reported only:** C1 against MoGe-2 plus the constant that is best on the benchmarks themselves. A constant alone nearly reaches the 8% bar (+.06 gives 8.5%), so a pass below about 10% is not to be described as more than an offset unless this line and the audit support it.
5. **Limits to state with the result:** KITTI, DDAD and HAMMER use an input shape that is only 1.4% of the training samples. The gate sites leave out the views where MoGe-2 is worst (7 to 11% in three families); the benchmarks do not.

# Amendment 6 (2026-12-23 11:06 EST, before any C1 gate-site or benchmark score was read)
Source: the overlap check asked for in Amendment 4 (`code/c1_overlap.py`; 4,663 benchmark photos against 19,398 training views).
1. **Benchmarks:** no training, stop or gate site shows the same place as a benchmark photo. 13 automatic matches, all looked at, all false. Nothing is excluded. Limits: DDAD publishes no positions; a street seen in the opposite direction and a home seen from another room are found less often.
2. **Two leaks between our own training and gate sites:**
   - ARKitScenes: the scanning team put the same three posters in many homes. They are visible in 24 of 177 gate views (17 of 45 homes) and in training views, so a model could read size from them.
   - Argoverse 2: roles were split by drive, not by street. 23 of 40 gate drives pass within 30 m of a training frame.
3. **The verdict rule does not change.** Reported beside it, never deciding: the gate lines of these two families without those views and drives, and the count of families better on that cleaned set (`gate_clean`, ids in `results/r4_C1/leaks.json`). If condition 1 holds only because of leaked sites, the report must say so in the same sentence as the verdict.
4. The stop sites have the same leaks (21 views, 14 drives). They were used the same way for all configurations.
