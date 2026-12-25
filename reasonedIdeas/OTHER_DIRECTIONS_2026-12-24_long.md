# Other research directions: long version (agents draft, unreviewed)

Copied unchanged on 2026-12-24 from the review's scratch draft. The ranked shortlist is `reasonedIdeas/OTHER_DIRECTIONS_2026-12-24.md`, and where the two differ, that page wins.

Scratch paths below that begin with `/private/tmp/claude-501/s/183973490038/scratchpad/directions/` have durable copies under `reasonedIdeas/other_directions_checks/scratch_unreviewed/` (same subfolder names). The X11 rows in `/private/tmp/claude-501/s/926784174036/` were not copied; their originals are on iLab.

---

# Research directions we should have taken, or could still take

Draft report for the owner. Written 2026-12-24. This is a read-only review of the archive. Nothing was run, downloaded or changed for it.

## How to read this report

**Words and symbols**

- **e**, the size error of one photo: e = ln(predicted depth / true depth), taken as a median over the photo. e above 0 means the model puts things too far away.
- **Mean |e|**: the paper's average of the absolute error. Photos count equally within a place, places equally within a set, and sets equally.
- **Gain in %**: how much a change lowers mean |e|. Positive means better and negative means worse, as in the archive. [a, b] is a 95% interval.
- **K**: the camera's inner numbers, that is, the focal length f in pixels and the image centre. "Camera unknown" means the model guesses them. "True camera" means we give it the listed ones.
- **Lens error**: ln(f_guess / f_true).
- **Place**: one room, drive or scan. **Exposed set**: a set already used for scoring, so it is no longer fresh.
- **The constant**: +.0407 added to MoGe-2's ln depth (experiments/X4/K42/RESULT.md). It is the paper's first control. The true camera is its second.
- **Lines**: the MoGe line and the Uni line (UniDepthV2, UniK3D), as the paper defines them.
- **Four-model average** (also "ensemble"): the average of MetricAnything, FoundationGeo, UniDepthV2 and UniK3D.
- **c and c_place**: how much of their size error two lines share, counted over photos and over places. c = 1 − mean(D²)/(2V). Here D is the difference between the two lines' errors and V is their error variance (experiments/X6_claim1/after_misfit/review_fairness.md, section 2).
- **S**: the place-to-place truth scatter that alone would produce all of c_place (reports/NUMBERS.md N435).
- **Gate 1 sets**: ZEDD, RELLIS-3D and FIORD. They were fresh at R2 Gate 1 and are exposed now.
- **C1**: the team's trained size branch. It failed against MoGe-2 plus the constant.
- **"Direction D18"** means item D18 in the list of 43 directions checked here. A decision record is always written **"DECISIONS D18"** (research_autonomy/DECISIONS.md). The two numbering schemes are unrelated.
- **"Survives"**: the coverage checker found the direction new or only partly done, AND the merit checker rated it strong or plausible.
- **"Scratch"**: a number computed by one agent of this review in a temporary folder. Nobody has reviewed it.

**Paths.** Short paths that begin with experiments/, context/, results/, reports/, code/, literature/ or a file name like DECISIONS.md are under research_autonomy/. Every other path starts at the repository root. Scratch paths are given in full.

---

## 1. Short answer

Yes, but none of them is a large missed accuracy gain. Of 43 directions, 18 survive: 7 "should have", 8 "could still" and 3 scope changes for you. 38 of the 43 were already partly in the archive. The most useful ones fix the yardstick, not the model:
1. **Direction D36:** on the same 40 KITTI photos, two in-house pipelines disagree by about .09 in ln, which is twice the constant. Find the step that causes it.
2. **Direction D18:** bound the truth error with all 44 stored runs, not only the two lines. It takes CPU minutes and may weaken "truth error could explain all of it" on DDAD.
3. **Direction D02:** check HAMMER's camera file the way X15 checked DIODE's. The first step is reading the loader.
4. **Directions D24 and D17:** one fresh test set you capture yourself (your phones, a hand laser, 70+ places). It is the only clean fresh test left.
5. **Direction D10:** answer one yes/no question, with its costs and gains, on using the focal length stored in the photo file.

---

## 2. What the research already covered

The archive is wide and honest about its gaps. 38 of the 43 directions were already partly in it. Only 3 were new (D07, D33, C06), and 2 had been considered and rejected (D29, C04). The merit checkers rated 2 directions strong, 16 plausible, 24 weak and 1 unsound. Across V2 to V6, research_reset, PMCN, R1 to R4 and X1 to X15, the team did all of the following: trained size branches, built ensembles, tried about a dozen single-photo cues, pooled lens guesses, self-calibrated video, built intervals, audited the truth, designed a fresh test and tested multilevel training. The paper now reports a diagnosis, not a method. Each gap below rests on a checker's file search. The gaps are real, but they are narrow.

- **Size training.** C1 failed against MoGe-2 plus the constant: 3.8% [-1.3, 8.4] (experiments/R4_final/C1/RESULT.md). It memorised places. It kept 28% of the error on places it trained on and 69% on new places (experiments/X3/K23).
- **Ensembles.** On the Gate 1 sets, the four-model average beat MetricAnything by 16.5% [5.2, 27.6]. It did not clearly beat UniK3D: 8.1% [-8.2, 21.1] (experiments/R2/GATE1_RESULT.md).
- **Controls.** The constant cuts MoGe-2's error by 7.9% when the camera is unknown. With the true camera it raises the error by 15.3% (reports/PAPER_DRAFT.md abstract; DECISIONS D140).
- **Lens.** Pooling the model's own lens guess over other photos from the same camera gives 7.0% [2.3, 11.5]. Giving the true lens makes the four-model average 2.6% worse [-14.5, 7.3]. On RELLIS-3D it is 166% worse and on HAMMER 31% worse (experiments/X10/K53/RESULT.md).
- **Single-photo cues.** Texture (K6) was killed at .9% [-.9, 3.2] (experiments/X1/K6/RESULT.md). Tile pitch (K18) stopped after step 0 (experiments/X2/K18/STEP0.md). Right angles (physics-2) were killed (experiments/R3_explore/right-angle/RESULT.md). Stop signs (K13) were killed. VLM readers (B2) spread 3.34 times as much as the ensemble (experiments/R4_final/B_sources/RESULT.md).
- **R3 exploration.** 26 ideas were tried and one survived (EXPERIMENT_LEDGER.jsonl, row R3.explore; experiments/R3_explore/RESULTS.md).
- **Self-calibration from video.** Gate 2 did not pass. Only 418 of 800 ARKit frames registered (experiments/R2/G2_RESULT.md).
- **Intervals.** A constant interval at the family level covers at least 73% in every family (experiments/R3_explore/intervals/RESULT.md).
- **Truth checks.** X14's readers could judge 3 of 10 sets; the other 7 "cannot be judged" (experiments/X14_old_truth/RESULT.md). X15 found that DIODE's focal is about 1,321 px, not 887 (experiments/X15_benchmark_check/RESULT.md; DECISIONS D139).
- **Fresh test of claim 1.** It was stopped because the makers' laser and photos were misregistered (DECISIONS D112, D117, D131).
- **Your multilevel idea (X11).** Speed FAILS and grouping is UNCLEAR, with 4.7 of 40 GPU hours used (experiments/X11_multilevel/RESULT.md; DECISIONS D127, D128).
- **Small model (X13).** It is a draft and was never trained (experiments/X13_small_model/PLAN_DRAFT.md; DECISIONS D105).
- **Older lines.** V2 to V6 representations (depthModelMax/), research_reset sessions S1 to S12 and the extended runs E001 to E045 (research_reset/), and PMCN (research_pmcn/PMCN_REPORT.md).

---

## 3. Directions you should have taken

Seven survive. They are ordered by value per cost. Each entry gives the decision point, what was done, the alternative, why the alternative was probably better with what was known then, its cost, and the hindsight caveat. "Now" gives the merit checker's sharper first step.

### 3.1 Direction D36: explain the KITTI and TUM protocol gaps (merit: strong)

- **Decision point.** experiments/R2/A_RESULT.md (line 27) logged a .061 move of MoGe-2 on TUM as a side note. Framing and masking had changed together, so the cause was never separated. Driver-10 was killed as a method without its masking arm (experiments/R3_explore/gpu-sweep/CHECK_A.md: "Not checked: ... masking"). The V5 report concluded that KITTI's under-estimate is not a focal problem (DepthModelMax_Research/campaigns/v5_macos_20261216/INVESTIGATION_REPORT.md line 350). The DIMED records say the opposite. Nobody reconciled the two.
- **What was done.** Each number was used inside its own protocol.
- **Alternative.** Compare the two protocols on the same photos.
- **Why it was better then.** The coverage checker found that all 40 E020 KITTI frames are among DIMED's 652, with the same file names and the same source archive. On those 40 photos, with the camera unknown, E020 gives -.097 and DIMED gives -.189. With the true camera, E020 gives -.080 and DIMED gives +.003. The paired gaps are +.092 and -.083. These are the checker's recount from results/dimed_errors/errors_44runs.npz and research_reset/experiments/E020_camera_consistency/records_moge2_vitl.jsonl. Each gap is about twice the constant. Two statements depend on it. (a) The paper says that with the true camera the constant does harm (reports/PAPER_DRAFT.md line 256). In E020's framing, MoGe-2 with the true camera sits at -.080 on KITTI, where adding +.04 would help. (b) The ideas file reads "KITTI rig bias -0.080 with the true K" as a property of the model (reasonedIdeas/REASONED_IDEAS.md lines 714 and 2098). Under the benchmark protocol it is about 0.
- **A second finding.** The benchmark recentres every photo on the TRUE image centre, even in "camera unknown" runs (experiments/R2/PROTOCOL.md line 27). A grep found no mention of this in reports/PAPER_DRAFT.md.
- **Likely cause.** It is probably not the crop alone. In E020, zooming with the true focal moves MoGe-2 by only -.005, -.006 and +.011 at 1.25x, 1.5x and 2x. In R4 A_lens, a crop to half the view angle moves it from -.045 to +.085 (experiments/R4_final/A_lens/result.json). That leaves four suspects: input size or sharpness, recentring, the output mask, and the scoring rule. E020 scores ln(median prediction) − ln(median truth). The panels score the median of ln(prediction/truth).
- **Cost.** About 1 hour of reading, about 0.1 GPU hour and 2 to 3 agent hours.
- **Now.** Run MoGe-2 once on the same 40 frames. Start from the native frame and change one step at a time: recentre only, then also crop to 3:1, then also downsize to 750 x 250, then the output mask on or off. Do each step with and without the camera, and score both ways. This needs your yes, because the frames are on the cluster.
- **Ends when.** No single step explains at least .04 of either gap. Then report an interaction, add the protocol caveat to the paper, and stop.
- **Hindsight caveat.** The paper already reports results without KITTI, and C1's verdict used a "concentrated" rule (reports/FINAL_REPORT.md line 351). So no verdict was wrong. The loss is in interpretation. The gap was knowable earlier, because R2 already wrote that raw frames fail parity.

### 3.2 Direction D18: a tighter limit on truth error from all stored runs (merit: strong)

- **Decision point.** Paper section 5.3 and code/paper_numbers_3.py truth() bound the truth scatter using only the steadier of the two camera-unknown lines. That gives limits only for iBims-1, KITTI and FIORD, and none for DDAD or NYUv2 (reports/NUMBERS.md N436).
- **What was done.** The paper says that on DDAD and NYUv2 a truth scatter of only .034 and .053 "would give all" of c_place. It also says: "How large the scatter really is on these sets we do not know" (reports/PAPER_DRAFT.md lines 244 to 246).
- **Alternative.** The same rule works for any run whose errors are unrelated to the truth's errors. Write e = g − t, where g is the model's own error and t is the truth's error. If g and t are unrelated, then var(t) ≤ var(e). So the steadiest of all 44 stored runs also gives a limit. The rule for choosing that run must be written down first.
- **Why it was better then.** The stored errors and the bound were both in hand when paper_numbers_3.py was written. A scratch look gives these place-level scatters (/private/tmp/claude-501/s/183973490038/scratchpad/directions/quick/ceiling_out.txt): KITTI .019 to .020, DDAD .025 (UniK3D with the camera) and NYUv2 about .040 to .043. The merit checker did the arithmetic. Truth error alone could then give at most about .13 of KITTI's .69 (paper: .56), about .27 of DDAD's .49 (paper: all of it), and about .51 of NYUv2's .77.
- **Cost.** 1 to 2 agent hours on CPU, including an independent recount. The Gate 1 sets need cluster access.
- **Now.** Fix three things first: the list of excluded runs, the rule for choosing the run, and Table 4's own photo and place files. Report camera-unknown runs as the headline and known-camera runs second. Do KITTI and DDAD first.
- **Ends when.** The pre-registered limit is at least S on both DDAD and NYUv2. Then this adds nothing.
- **Hindsight caveat.** The tightest values come from known-camera runs. Their camera numbers come from the same calibration chain as the truth, so "unrelated" must be argued set by set. Runs trained on DDAD must be excluded: DepthVLM, Metric3D-v2, DA3-metric and MetricAnything (experiments/X6_claim1/depthvlm/RECOUNT.md). Without them, camera-unknown runs come out near or above S on DDAD. Table 4 is computed from experiments/X6_claim1/odds_exposed_errors.json.gz, not the DIMED file, so the photos must match. Using only the two lines may have been a deliberate way to avoid the camera-file caveat. The proposal's second half (flip thresholds for each claim) adds little: X15 already did this for model pairs, and DECISIONS D140 already declines the 10.0% true-camera gain.

### 3.3 Direction D02: check HAMMER's camera file (merit: plausible)

- **Decision point.** X15 checked only DIODE's focal from the photos (DECISIONS D139). HAMMER's listed focal stayed the basis of printed statements: the true lens is 31% worse on HAMMER (experiments/X10/K53/RESULT.md); "near-range error is in size, not in the camera" (context/driver/X3_ideas.md line 193); and the true-camera comparison with Depth Pro 2.
- **What was done.** HAMMER's file was taken as correct. X14 called HAMMER "cannot be judged". X15 gives "no figure" for HAMMER.
- **Alternative.** Once DIODE's file was found wrong, run the free first check on HAMMER as well.
- **Why it was better then.** HAMMER shows the same signature as DIODE. A scratch look found that all 23 known-camera runs on HAMMER are too far, at least +.104 and +.267 on average (/private/tmp/claude-501/s/183973490038/scratchpad/directions/quick/offsets_out.txt). Another scratch look splits MoGe-2's camera-unknown error on HAMMER into e -.012, lens part -.208 and size part +.195 (/private/tmp/claude-501/s/183973490038/scratchpad/directions/check/zf_check.out.txt). That is the pattern a listed focal about 20% too long would give.
- **Why the file is probably right.** The true focal also hurts at close range on TransCG, T-LESS, Middlebury and Booster, which come from other makers (team_lead/COLLECTIVE_KNOWLEDGE.md line 106). On TransCG the error rises from .28242 to .42697 (research_pmcn/continuation/PROGRESS.md line 276). HAMMER runs are too far even without the camera: +.130 on average, with 76% of runs too far. A file error cannot cause that. MoGe-2's lens part on HAMMER (-.208) is similar to KITTI's (-.223) and DIODE's (-.175).
- **Cost.** Minutes of reading. Under 2 cluster CPU hours for the edge test.
- **Now.** (0) Ask the online chat about Jiang et al. Appendix A. It contains a right-angle focal test on HAMMER, but its result is not recorded in the archive (reports/draft_check/EDITS.md point 4). (1) Free and local: read the focal and image size in the benchmark copy and in the loader, and check that both belong to the same sensor and resolution. (2) Only if doubt remains, run radial edge alignment between edges in the rendered depth and edges in the photo, with a 10% fault planted in the rendering. Drop the right-angle test on the rendered truth, because it is circular. Drop the RELLIS-3D lens audit. Motion compensation there changes almost nothing (experiments/X6_claim1/CLAIM2_RULING.md line 242), and the laser lands on trees at both image edges (experiments/R2/GATE1_RESULT.md).
- **Ends when.** The file is within 3% and the edge factor is 1.00 ± .03. Then "size, not camera" stands as one measured sentence.
- **Hindsight caveat.** At Gate 1 the overlays were a reasonable check, and DIODE's fault surfaced only later (DECISIONS D113 to D139). Your rule "Start no new test that can only explain results" (context/driver/OWNER_2026-12-23d.md) applies here. X15 is the precedent for an audit that protects printed numbers. One correction to the proposal: HAMMER is not the set with the largest with-camera bias. RELLIS-3D is larger: +.466 against HAMMER's +.197 and +.236 (experiments/X6_claim1/CLAIM2_RULING.md).

### 3.4 Direction D10: put the lens question to you, with numbers (merit: plausible)

- **Decision point.** In DECISIONS D77 the driver and lead advised against asking you to widen the goal: "the owner is told, but no decision is asked for". X12 then closed E01 with "no sample photos for E01" (experiments/X12_reasoned_ideas/SUMMARY.md lines 18 and 26; DECISIONS D115). The X7 page called the lens "outside our rules" (context/driver/X7_ideas.md line 226).
- **What was done.** Your offer was not taken up. You wrote in Stage D: "I would supply 50 to 200 of my own photos ... If fewer than half have a usable focal length, stop all work that depends on it" (context/driver/OWNER_2026-12-23f.md line 76). The ideas file ranked E01 first of 17 survivors and named your photo sample as the first thing needed from you (experiments/X12_reasoned_ideas/ideas_file_excerpts.md lines 492, 558 and 655).
- **Alternative.** A one-page memo with the measured gains and harms, ending in one yes/no question.
- **Why it was better then.** Your offer and the ranking were both on file, so there is little hindsight in this. The numbers for the page:
  - Gains: with the true lens, MoGe-2 goes from .146 to .094 on seven sets (experiments/X12_reasoned_ideas/LITERATURE.md line 85). Giving the lens cuts the four-model average's error by 18 to 49% on 8 of 10 sets (context/driver/X7_ideas.md line 226).
  - Harms: the four-model average is 2.6% worse over ten sets [-14.5, 7.3], RELLIS-3D 166% worse and HAMMER 31% worse (experiments/X10/K53/RESULT.md). The true focal makes the ensemble 28% worse on the Gate 1 sets (context/driver/X5_ideas.md section 4.2).
- **Cost.** About 2 agent hours and 30 minutes of your time.
- **Now.** Write the memo first, without collecting any data. Ask: may the focal from an original file, after a zoom and crop check, be an optional input with a gate per family? Only on a yes, run the count. Read only FocalLength, FocalLengthIn35mmFormat, DigitalZoomRatio, image size against native size, and make and model, and print counts only. That follows your wording: read only camera and crop fields, never location, names or image content. Ask separately before reading focus-distance or maker-note tags. Never read embedded depth without an explicit yes.
- **Ends when.** You say no: record it and stop citing the lens as a lever. Or you say yes but fewer than half the photos have a usable focal: your own stop rule applies.
- **Hindsight caveat.** You saw the lens numbers on the X7 page and kept the goal. At about 18:10 EST on 2026-12-24 you accepted closing X12 together with the other defaults (context/driver/OWNER_2026-12-24.md). The count will probably pass and say little. 86.4% of fresh phone photos keep the maker or model tag, which the archive calls a "flattering" figure, and iPhones store the zoomed lens (experiments/X12_reasoned_ideas/LITERATURE.md). The real open question is why the lens hurts on fresh sets. Two corrections to the proposal: K33 was never built (DECISIONS D43), and weak-supervision-3's +14.3% came from a curve fitted on the true depth of other families, not from focus readings.

### 3.5 Direction D19: check the place units before trusting the intervals (merit: plausible)

- **Decision point.** X15's RULES.md (section B2) set stand-in places: NYUv2 photo number // 8, DDAD frame // 80, and one photo per place for iBims-1. reports/PAPER_DRAFT.md line 77 says they were "never checked against the real rooms and drives". A recount with the true scene lists was proposed (experiments/X12_reasoned_ideas/ideas_raw_measure.md line 96, "seconds of CPU"). It was later merged into another idea and dropped (IDEAS.md line 109).
- **Alternative.** Recompute the key intervals at 2 and 4 times the block size, at the time.
- **Why it was better then.** X15 itself flagged that the "ranges may be a little too narrow" (experiments/X15_benchmark_check/RESULT.md line 67), and the check is cheap.
- **Cost.** About 1 CPU hour. A small file of NYUv2 scene names would be a download, which needs your yes.
- **Now.** Fix the block lengths first: NYUv2 8, 16 and 32; DDAD 80 and 160; iBims-1 grouped by name prefix as a labelled worst case. Rerun experiments/X15_benchmark_check/gaps.py and the Table 4 c_place redraws. List every label and every "interval above 0" that changes. Do not use a correlation threshold on the common error.
- **Ends when.** No label changes at 2 and 4 times the block size. Then replace the caveat with that sentence.
- **Hindsight caveat.** Little is at stake. The c_place intervals sit far above 0 (NYUv2 .77 [.69, .84], DDAD .49 [.30, .63], reports/PAPER_DRAFT.md Table 4). The scratch correlogram that motivated this direction is not a proper correlation, because it prints KITTI values above 1 (/private/tmp/claude-501/s/183973490038/scratchpad/directions/quick/corr_out.txt). Do not quote its numbers.

### 3.6 Direction D26: answer your coupled-versus-random rule at equal compute (merit: plausible)

- **Decision point.** X11's SPEC.md section 0 (line 11) chose a speed design, which measures the compute needed to reach a target. It set aside the design that compares final accuracy at equal compute. SPEC 9.6 allowed coupled-versus-random comparisons only at a target that both reach. No group run reached it, so your stop rule (DECISIONS D92 point 4) came out UNCLEAR by construction (DECISIONS D127).
- **What was done.** X11 reported random/coupled 0.99, and chance allows anything from 37% less to 56% more. At the lowest target, coupled groups reached it in 4 of 6 settings and random groups in 0 of 7. Group arms level off at 90.3 to 90.4%, against 91.1% for ordinary training (experiments/X11_multilevel/RESULT.md).
- **Alternative.** Use accuracy at equal compute for the grouping question, and keep compute-to-target for the speed question.
- **Why it was better then.** Before Stage 2, STAGE1_MISS.md already warned: "If CP misses the target in Stage 2 in every version, there is no race and the speed question ends as FAILS or UNCLEAR (SPEC 9.6)". AMENDMENT_2.md added no fallback. Your brief asked to compare groups "with the same leader step and total compute" and to report final accuracy (context/driver/OWNER_2026-12-23e.md item 4).
- **Cost.** Seconds of CPU on stored rows. The rows (tune.1.jsonl, edges.1.jsonl) are on iLab. Copies whose hashes match are in a temporary folder on this Mac, /private/tmp/claude-501/s/926784174036/scratchpad/x11res/stage2/. That folder existed on 2026-12-24 but can be cleaned. A 20-seed replication would cost about .4 to 1 GPU hour (tune.1.json: about .009 GPU hour per run, per the merit checker).
- **Now.** Before opening the rows, write down what will be read: coupled minus random development accuracy, paired by seed, at the two matched 4-seed settings, using the best of 3 averaging times, at 25%, 50% and 100% of W = 7,123 compute units. The decision band is ±.15 points. Register the replication only if coupled leads by more than .15 with its interval above 0. Otherwise report "grouping FAILS (equal compute, exploratory)".
- **Ends when.** The lead lies within ±.15. Then grouping fails under your rule, for this implementation.
- **Hindsight caveat.** Your first goal was speed, so SPEC's choice was defensible. Even a coupled win cannot revive speed: exact groups are capped at 1.38 times one GPU (SPEC.md line 72). The proposal's planted-net check is dropped. Its result follows from the algebra, and a new "real-loss join" would be a fourth version, which SPEC section 6 forbids. If you want the join question answered, the already registered CP0 and R0 arms at w = 1 cost under 0.1 GPU hour (SPEC section 7). Any new X11 run needs your yes (context/driver/OWNER_2026-12-24.md).

### 3.7 Direction D23: which kills were real tests? (merit: plausible)

- **Decision point.** DECISIONS D23 set the kill-first order. DECISIONS D22 agreed in advance that K22 would be a second look at K3 with the same tool. At DECISIONS D63, K3 was not read: its control spread was .246 against a limit of .20. K22 was also unreadable, at .349 and .328 against .20 (experiments/X2/K22/RESULT.md). The lead then recommended ending the method search (DECISIONS D88). You instead narrowed it to X11 (DECISIONS D92).
- **What was done.** Many fast tests ran. Many ended not read, in between, or stopped.
- **Alternative.** One table showing, for each kill, the effect it could have detected.
- **Why it was better then.** Pieces exist. X3_ideas.md line 19 says a true 8% gain passes the P2s mark only about 40% of the time, and experiments/STOPPED_2026-12-23.md says "None of these is a negative result". But nobody tabulated detection power across all verdicts, and the R3 ideas had no power analysis at all.
- **Cost.** About 1 hour for the sharper version.
- **Now.** For about 39 data kills, copy each test's bar and the upper end of its 95% interval. Call it an "informative kill" if the upper end is below the bar. Compute a detectable effect only for the borderline cases. Examples visible in experiments/R3_explore/RESULTS.md:
  - Informative: subtracting the smaller sibling, .75% [0.2, 1.2] against a 5% bar; camera-3, 1.7% [1.1, 2.3] against 3%.
  - Borderline: camera-1 test A, 4.8% [-0.6, 9.6] against 5%; driver-11, -0.1% [-7.8, 5.0]; weak-supervision-3, -5.8% [-20.8, 5.1].
- **Ends when.** At least 80% are informative. Then the conclusion stands.
- **Value.** A cleaner negative-results section, plus a reopen list of probably 2 to 4 items. Most of those would need a scope change.
- **Hindsight caveat.** With more than 70 ideas queued, small fast tests were a reasonable way to triage. "Queue empty" (DECISIONS D76, D77) was a judge's view of new ideas, not a count of kills, so this audit cannot overturn it directly. One correction to the proposal: among the 23 exploration rows of the ledger there are two passes (K2, K41) and two partial passes (K23 part A, K1b Q1), not one pass.

---

## 4. Directions you could still take

Eight survive: 6 "could still" and 2 reframes. They are ranked by value per cost; the ranking is the writer's judgement. The first test is the merit checker's sharper version wherever it was better.

### 4.1 Direction C01: cross the paper's own analysis choices (merit: plausible)

- **What.** Recount the sentences the draft says hold "in every count", across all documented analysis choices at once, not one at a time.
- **Why.** The choices change verdicts:
  - Where the constant comes from: with the leave-one-family-out constants (.029, .031), C1 "would have passed its third condition", at 5.2% [.7, 9.5] and 4.9% [.3, 9.3] (reports/draft_check/results.md item 9).
  - Which line a model joins: on KITTI with the true camera, c is .55 [.26, .73] with FoundationGeo in the MoGe line and -.28 [-.55, .00] without it (experiments/X6_claim1/LINES_RESULT.md line 195).
  - What counts as a place: with DIODE's scenes as places, "five of 18 runs become four" (DECISIONS D139).
  
  DECISIONS D139 says that MetricAnything and the largest Depth Pro 2 beat MoGe-2 even with the constant, and that this "stays in every count". Those counts were made one choice at a time.
- **Closest earlier work.** Paper section S5 (one set left out at a time), X15, and X12 Kept 1. X11's recheck already crossed rule readings in 1,400 combinations (experiments/X11_multilevel/recheck/COMPARE.md; DECISIONS D128), but not for the paper's claims.
- **First test.** Cross the choices that are already coded in code/x12/e28_without_diode.py and code/x12/last_checks.py:
  - place countings P, F and T;
  - DIODE as 20 scans, as 6 scenes, or left out;
  - DIODE width share 0 or 1 for true-camera runs;
  - one set left out;
  - the constant at .0407, at .0469, or from the leave-one-family-out cuts.

  Recount three claims. (a) MetricAnything and the largest Depth Pro 2 beat MoGe-2 plus the constant, with the interval above 0. (b) The constant helps when the camera is unknown. (c) No run beats MoGe-2 with the true camera. Drop the 887 px fork, because X15 settled DIODE at 1,321. Keep C1's registered verdict as printed, and report its recount only as description.
- **Cost.** CPU minutes and a few agent hours. No GPU, no download.
- **Needs.** Your yes, because DECISIONS D141 says "No new tests ... unless a reader finds a fault in a claim". Choices based on AbsRel and delta1 would need the public per-photo DIMED files again, which is a download. Leave them out.
- **Ends when.** Every combination holds: add one sentence and stop. If any combination flips a claim, correct the sentence.
- **Risk.** Recounting C1 over many choices could print "C1 passes in X% of combinations". That is a forking path in the favourable direction.

### 4.2 Direction D21: a truth card for benchmarks (reframe; merit: plausible)

- **What.** For each of the 10 exposed sets, one table that records what was checked about the truth, by which witness, with what result, and which number in the draft would move if it were wrong.
- **Why.** The facts exist but are scattered. X14's two readers are "close to one witness": they gave the same verdict on 123 of 130 drawings and both missed the same 8 of 40 planted faults (experiments/X14_old_truth/RESULT.md). DIODE's camera file was wrong (X15). The team itself processed the RELLIS-3D and FIORD truth (DECISIONS D137). X15's doubt table gives KITTI 1%, NYUv2 3.5% and DIODE 4%, and "no figure" for four sets (experiments/X15_benchmark_check/RESULT.md section 3).
- **Closest earlier work and difference.** The E59 rule standardises how model numbers are reported (experiments/X12_reasoned_ideas/SPEC.md section 1), but not the ruler. The paper already has Table 4's truth-scatter column, Table S4 and S6. The card puts the ruler side into one fixed format that others can reuse.
- **First test.** 1 to 2 hours, using only existing files (X14 RESULT, X15 RESULT, DECISIONS D137, code/train_overlap.md). Then decide on one question: does any entry other than DIODE's lens change a number or claim in the draft? If not, it goes in an appendix.
- **Cost.** 1 to 4 agent hours of writing. No compute.
- **Needs.** Your decision on the paper's scope. The axis-or-ray field needs the DIODE files (E28, 2.77 GB), which are on your ask-first list (context/driver/OWNER_2026-12-23f.md).
- **Ends when.** Most fields stay "unknown". Then it becomes an appendix gap list, not a contribution.
- **Limit.** A fault along the viewing ray cannot be detected on a benchmark depth map at all (experiments/X14_old_truth/RESULT.md), so that field must stay "unknown".

### 4.3 Direction D04: people as an independent reader (reframe; merit: plausible)

- **What.** 3 to 5 people estimate, in metres, the distance to one marked point in 100 to 150 exposed photos.
- **Why.** For any reader that sees only the photo, error = the part the photo cannot show + that reader's misreading. The mean product of two readers' errors = (missing part)² + the mean product of their misreadings (context/driver/X6_ideas.md section 4.2). People share no encoder and no training data with the models. The current bound from the two model lines is NYUv2 .067, HAMMER .221 and ZEDD .262 (X6_ideas.md 4.2; in the paper). The coverage checker's search found no human distance reader anywhere in the archive.
- **Limit (must be stated).** This gives an upper bound only. K46's ruling says: "A trained reader's error is a bound from above, like the lines' product. Two such bounds that agree prove nothing" (experiments/X6_claim1/K46/RULING.md). It adds something only if the person-model product falls clearly below the two-line product. That would show the models share misreadings that the photo could resolve, which is the paper's central open question.
- **Closest earlier work.** B2's VLM readers correlated .19 with the ensemble but spread 3.34 and 3.85 times as much (experiments/R4_final/B_sources/RESULT.md). K46 was closed on paper.
- **First test.** A pilot with you on 40 NYUv2 and iBims-1 photos. Judge it on precision. From the pilot, project the standard error of the person-model product at full size. Continue only if it is at most one third of the two-line product (.067², about .0045, per K46/RULING.md). Score the models at the same marked point from stored maps; whether those maps exist was not checked. Add 5 to 10 scaled twins (the same scene at two scales) to check that people give one answer to identical photos.
- **Cost.** Your pilot: 30 minutes. Full run: 3 to 5 people x 45 minutes, plus about 1 agent hour and 1 CPU hour.
- **Needs.** Your yes. A copy of about 120 exposed photos (a few MB) from the cluster to a viewer. The university's rules for human participants before anything is published.
- **Ends when.** The pilot's projected standard error fails the gate. Or the full run's product is not below the two-line product; then report it and close.

### 4.4 Direction C05: a seeded test packet for the outside human reader (merit: plausible)

- **What.** Before the outside reader reads the paper, they read 30 of X14's drawings blind. The answer key is opened only after their answers are stored.
- **Why.** In X14, of 40 planted faults, 27 were found by both agents, 5 by one and 8 by neither (experiments/X14_old_truth/result/table.txt). On KITTI and DDAD, about 6 px of up-or-down misfit would explain most or all of the place part (experiments/X14_old_truth/SPEC.md section 1). There, the smallest planted size was found in only 2 of 4 readings per set (merit checker's match of the answers against experiments/X14_old_truth/result/key.json). The paper says: "No person outside the project has reviewed the results" (reports/PAPER_DRAFT.md section 6).
- **Closest earlier work.** Planted faults were used only for code checks (X11) and for agent readers (X14). No human has read any drawing.
- **First test.** A 30-drawing packet: the 8 faults both agents missed, the 5 found by one, 8 exact made-up pictures, 2 made-up pictures with a fault, and 7 as-filed KITTI and DDAD photos that both agents called right. Use READER.txt unchanged. Fix the readout first. If the person finds 5 or more of the 8 with at most 1 false alarm, the agents were the limit; then offer you a human reading of the KITTI and DDAD drawings, labelled as done after the results. If 2 or fewer, the drawings are the limit; print one sentence and stop. Drop capture-recapture.
- **Cost.** 2 to 3 agent hours, plus 60 to 90 minutes of the person's time.
- **Needs.** A named reader. That is your decision (DECISIONS D142), and CURRENT_STATE.md line 2 says not to ask again before submission is near. The drawings are on the cluster. A human reading is report-only, because DECISIONS D135 forbids repeating the check with more planted faults.
- **Ends when.** The person finds 2 or fewer of the 8.

### 4.5 Direction D08: focal from square tile lattices (merit: plausible)

- **What.** When a photo shows a square lattice (floor tiles, paving, ceiling panels), the positions of its corners fix the focal, assuming the image centre is in the middle, as in checkerboard calibration. Use that focal only on photos that show a lattice. No model is involved.
- **Why.**
  - The lens is 58% of MoGe-2's squared size error (experiments/X12_reasoned_ideas/ideas_raw_attack.md, H2). With the true lens, MoGe-2 goes from .146 to .094 (experiments/X12_reasoned_ideas/LITERATURE.md line 85).
  - K18 marked repeats in 105 of 330 dev photos (.344): 69 tile or paving photos and 14 ceiling-panel photos (experiments/X2/K18/STEP0.md).
  - Within one camera, the members' own focal guesses scatter by .024 to .234 in ln (results/x10/K53/cameras.txt).
  - A synthetic check: with 5x5 corners at 1 px noise, the median |ln f error| is .01 to .015. With 3x3 corners it is .03 to .05, with a long tail (/private/tmp/claude-501/s/183973490038/scratchpad/directions/merit_d08/lattice_sim_out.txt).
- **Closest earlier work and difference.**
  - physics-2 read right angles from depth maps, which is circular. It was killed at -3.1% [-5.6, -1.5] (experiments/R3_explore/right-angle/RESULT.md).
  - The E040 to E042 line solvers had a long tail at 1 px noise (research_reset/extended/RESEARCH_JOURNAL.md).
  - Ceiling grids were "closest to being kept" as test truth (experiments/X12_reasoned_ideas/IDEAS.md line 97).
  - PMCN-1 was specified as a learned model and never built (research_pmcn/PROPOSAL.txt). A geometric solver is not PMCN-1 as specified.
  - K18 used lattices only as a size ruler. Here they are a lens ruler, tested on real photos.
- **First test.** Leave out metres and PMCN-1. Step 0, on the cluster: compare the members' stored focal error on lattice photos with their error on other photos. If it is already .03 or less on lattice photos, stop. Step 1: take photos with 4x4 or more corners, or at least 4 whole lines per direction plus diagonals. Fit lines along whole grout lines and solve for f. Compare with the true f, with the best member's f, and with a constant focal shift. Report the number of independent sites.
- **Cost.** Under 1 CPU hour for step 0 and 4 to 6 agent hours for step 1. No GPU.
- **Needs.** Your yes for reading on the cluster.
- **Ends when.** The median |ln f/f_true| is above .03, or it does not beat the best member on at least 2/3 of sites, or it does not beat a constant shift.
- **Caveats.** The lattice photos come from few sites, perhaps 30 to 50 independent ones. None are in RELLIS-3D or HAMMER, where the lens hurts. Models follow a supplied focal with slopes of only .5 to .73, so only part of the lens error goes away. The method search is narrowed to X11 (DECISIONS D92).

### 4.6 Direction D13: teach focal reading on many cameras (merit: plausible)

- **What.** Train MoGe-2's own focal path on many camera models, with labels that need no depth: EXIF focal from uncropped originals, and focal from pure-rotation video pairs (X15's method). At the same time, build the size target with the true focal (X5.2), so the size branch stops paying for lens errors.
- **Why.**
  - The lens part of MoGe-2's error is .112 and the size part .095 (experiments/X12_reasoned_ideas/ideas_raw_attack.md, H2).
  - The lens error is small on cameras MoGe-2 trained on and large elsewhere. Mean |L| is .043 on ARKitScenes, .019 on Argoverse 2 and .022 on Hypersim, against .165 on MetricScenes and .120 on PanoInfinigen (experiments/X5/K44/gate.json).
  - MetricAnything, which is MoGe-2 plus more metric data, cut its lens part from .114 to .073 (scratch, /private/tmp/claude-501/s/183973490038/scratchpad/directions/learn/sib_out.txt).
- **Evidence against.** Depth Pro 2's dedicated focal head cut the ensemble's focal error by only 18.4% [12.0, 24.1] and gave 4.3% [-1.8, 10.2] in size (experiments/X4/K40/RESULT.md). Even using the truth, halving the focal error is worth 10.3% [6.8, 13.7], and only 5.7% [3.3, 8.5] after a constant (reports/FINAL_REPORT.md, step 2).
- **Closest earlier work and difference.** X2.12/K19 and the R3 focal gate were never run. driver-7 was never run. X5.2 was closed after K44 (b_lens .40 [-.16, .73]). V6's focal estimators were "largely camera-family recognition". What is new here: the labels go into MoGe-2's own focal path, rotation pairs become a label source, and the lens fix is paired with a lens-free size target.
- **First test.** A bound on paper, about 2 CPU hours. (a) Split each camera's focal error into a per-camera bias and a per-photo scatter. This may need the per-photo guesses on iLab (results/r4/B_members); another checker found that the local K53 files hold only spreads. (b) Estimate the |e| gain from a 25% cut in focal error, using the measured response of .5 to .73. Do it two ways: with the current size branch, and with the true-camera run standing in for a lens-free branch. Count it after the constant. If both estimates are under about 3%, stop on paper.
- **Cost.** 2 to 3 CPU hours. If it passes: a 10 to 20 GB download and 15 to 30 GPU hours.
- **Needs.** Your yes, a licence check, reopening the method search (DECISIONS D92), and a rule for EXIF crops and digital zoom (7 to 32% of phone photos are zoomed, per experiments/X12_reasoned_ideas/lit_E01.md).
- **Ends when.** The paper bound is under about 3%. Or the focal gate cuts focal error by less than 25% on unseen camera models. Or, after joint training, the true-camera error rises on any fresh set by more than the camera-unknown error falls.

### 4.7 Direction D15: finish K11, then judge street panoramas as a training supply (merit: plausible)

- **What.** Finish K11's foot score (37 of 60 tracks are done) and add a check for a bias shared by all tracks. If it passes, the Panoramax/IGN panoramas become a metric supply from many contributors.
- **Why.**
  - Supply: 1,782 foot tracks from 108 contributors and 24 camera models, and 21,960 bike tracks from 208 contributors and 32 models (experiments/X2/K11/NOTES.md). Licence: Licence Ouverte 2.0.
  - K11 was stopped, not failed (experiments/STOPPED_2026-12-23.md).
  - Open real eye-level sets hold about 260 to 400 new places (DECISIONS D82). A 5% gain needs 860 to 4,950 (experiments/X3/K24/DESIGN_DRAFT.md section 7).
  - The shared-bias limit was left open: "An error common to both halves is not seen" (experiments/X4/K11b/AMENDMENT_1.md).
- **Closest earlier work and difference.** K11 itself. X5.3/K43 is parked until 25 sources exist (DECISIONS D44). K13 used single objects. This direction adds the shared-bias check and links the supply to the parked source-count question.
- **First test.** Free: check that the ilab2 work folder and the stopped copy still exist. The local copy named in STOPPED_2026-12-23.md is not in the repository. Then finish the foot tracks with the frozen script (md5 b84c6bcd) and score once by K11's AMENDMENT_1. Add one report-only line: for contributors with two or more tracks, the spread of the implied camera height across their tracks. Treat the result as a verdict on the labels only.
- **Cost.** Cluster CPU. Up to 23.8 GB streamed if everything restarts, or about 9 GB if 23 tracks remain (coverage checker's estimate). A later pilot would stream about 80 GB and use 10 to 20 GPU hours, with a separate yes.
- **Needs.** Your yes to resume a test stopped under DECISIONS D92.
- **Ends when.** K11's own kill marks fire: fewer than 30% of tracks usable, a halves gap (MAD) above .08, or an ensemble mean |e| below .06.
- **Caveats.**
  - The label spread of .0165 comes from a simulation with an assumed 3 m GPS noise.
  - 37 of the 60 listed foot tracks come from one camera model.
  - The ceiling is small. Outdoors on foot carries .18 of the error, worth at most 3.6% as a fifth model (context/driver/X5_ideas.md 4.3).
  - The chance of a method was put at about 1% even if K11 and K24 both pass (DECISIONS D80).

### 4.8 Direction D07: count lane dashes, a distance ruler that needs no focal (merit: plausible; the only survivor rated "new" by coverage)

- **What.** On road photos, the ends of a broken lane line repeat at a fixed period L along the road. On a flat, straight stretch, 1/(row of a dash end − row of the horizon) is a straight line in the dash number n. Its zero, n*, marks the camera plane. Dash n then lies (n − n*) x L away. No focal, no camera height and no model is needed.
- **Worked example** (from the proposal). Dash ends lie 120, 60, 40 and 30 px below the horizon for n = 0 to 3. The inverses are .0083, .0167, .0250 and .0333. That line reaches zero at n* = -1. With L = 9 m, the dashes are at 9, 18, 27 and 36 m.
- **Why.** Sideways rulers give only Z/f, so the lens error passes through them (reasonedIdeas/REASONED_IDEAS.md line 1115). This ruler gives Z. Rulers built so far through the ensemble's map repeat its error, with correlations of .63 and .79 (experiments/R4_final/B_sources/RESULT.md).
- **Closest earlier work.** Lane width (E09, eliminated), ground plane plus rig height (E08), ceiling grids and K18. None of them reads distance along the road.
- **First test.** Step 0 is done. In a synthetic check at 1 px marking noise, the spread of the median ln Z is .02 to .035 (/private/tmp/claude-501/s/183973490038/scratchpad/directions/merit_d07/dash_sim_out.txt). Step 1, on the cluster, uses 100 KITTI and 100 DDAD frames. Count the frames with 3 or more dashes on a flat, straight line. Measure each period with LiDAR. Check whether the periods fall within 5% of a short list of national rule periods, written down in advance. Check how often the ensemble's coarse scale picks the right entry from the list.
- **Cost.** About 1 agent day of hand marking on cluster CPU. No GPU and no download.
- **Needs.** Your yes for cluster CPU.
- **Ends when.** Fewer than 20% of road frames qualify, or the periods do not cluster within 5% of the list, or the model picks the wrong entry more than 20% of the time.
- **Caveats.** The crux is knowing L when the ruler is used. Within one country, different road classes may use periods 1.5 to 2 times apart; that is the merit checker's recollection and is unchecked. The prize is narrow: driving holds .20 of the dev error, and a perfect driving-only fifth model adds at most 4.0% (context/driver/X5_ideas.md 4.3). Benchmark rigs know their camera anyway, so the real use is road photos from phones and dash cams. Calibrating traffic cameras from lane marks is probably published already.

---

## 5. Changes of scope only you can decide

### 5.1 Direction D24: one fresh test set you capture yourself (merit: plausible)

- **The decision.** Do you spend about 10 to 12 hours and buy a hand-held laser distance meter, to get a test set at 0.3 to 3 m that no model has seen? The 10-hour figure is marked as guessed in experiments/X6_claim1/after_misfit/review_fairness.md.
- **Why.**
  - No open laser set covers 0.1 to 3 m in 70 or more places (DATASET_CANDIDATES.md line 12; DECISIONS D41 point 4).
  - The planned fresh test died on the makers' misregistration (DECISIONS D112, D117, D131).
  - Your own capture was named early. The topic review proposed it (literature/topic_reviews_raw.md line 187). An adversarial review called it "the only option found that matches the deployment case" (literature/adversarial_reviews.json line 237). review_fairness.md section 6 calls it the "simplest truth of all; for a later test".
- **What one capture could serve.** A fresh close-range test. The E01 count of usable focal tags. A check of the phone's autofocus distance tags (E57). Real lens changes from one fixed spot, instead of E020's crop proxy. Sideways lengths.
- **Should-have angle.** At DECISIONS D41 and D46 the team chose public laser sets. Hindsight caveat: your time had not been offered then, and the misregistration showed up only in the dry run.
- **Weak points (merit checker).**
  - The meter's reference point is not the camera's entrance pupil. A 1 cm miss is about .033 in ln at 0.3 m and .01 at 1 m (the checker's arithmetic).
  - A laser measures range along its beam, while models give depth along the camera axis.
  - Five dots give a different estimate than the dense median used everywhere else.
  - Power is low. Gate 1's 70 sites could not settle ensemble versus UniK3D (8.1% [-8.2, 21.1]), and a 5% gain needs 71 to 502 sites (reports/FINAL_REPORT.md line 606). So 70 places settle only large effects.
  - Phones may quietly use a crop of the wide lens instead of the tele lens at close focus.
  - The PMCN E4 kill rule is unsound. With a known period and a known lens, distance follows from plain geometry, so passing or failing says nothing about PMCN.
- **First test.** A bias pilot. Shoot 3 places from a tripod at about 0.3, 1 and 3 m. After each shot, put the meter's reference point at the lens and read the range to 9 marked dots. Tape the distance from the lens to one dot. Log the EXIF lens field of every shot. Keep a distance band only if the meter-versus-tape difference and the origin-swap difference stay under the kill limit. The fixed-spot multi-lens arm needs no laser: a model's depth at the same dot should not change across lenses.
- **Needs.** Your yes, the purchase, privacy (read camera fields only) and a separate yes for any model run. Wanderland and TruckScenes stay untouched.

### 5.2 Direction D17: a capture program with many phones (merit: plausible)

- **The decision.** Do you recruit 30 or more people with their own phones?
- **What to keep.** Keep the test half and drop the training half. About 15 phones with 5 to 10 places each cannot give a readable curve of gain against the number of sources. K43 was dropped at 13% power (DECISIONS D44).
- **Truth.** Using phone depth as truth is risky. Consumer phone depth is often blended with the colour image by a network, which would raise the shared part c that the paper measures. Use rangefinder points only.
- **First test.** First a CPU step: on stored dense maps, find the number of random points k at which the sparse median matches the dense median within .025 for 90% of photos. Then one phone, 10 indoor places, with the laser dot visible in each photo, two readings per dot and two dots per photo.
- **A cheaper existing pilot.** Pumpire-6k (tape-measured, 100 set-ups, one RealSense camera) is already on the cluster and was never scored (DATASET_CANDIDATES.md line 2456).
- **Needs.** Your yes, privacy rules and possibly an ethics review. This direction overlaps direction D24 and can be run as one programme.

### 5.3 Direction D06: measure what each extra piece of information buys (merit: plausible)

- **The decision.** May labelled photos per deployment, or per place, enter the goal? Until you decide, every rung that uses labels is a diagnostic only, because AGENTS.md section 6 forbids truth-derived scale at use.
- **Already measured.**
  - The constant fitted elsewhere: 7.9% [5.4, 10.7]. Fitted on the other six benchmarks: 4.2% [.6, 8.5] (reports/for_owner/PAPER_DRAFT_6.md).
  - True camera: -2.6% [-14.5, 7.3]. Pooled own lens: 7.0% [2.3, 11.5] (experiments/X10/K53/RESULT.md).
  - Labelled photos from all other places of the same set: four-model average 1.4% [-15.0, 11.1], MoGe-2 6.5% [-1.8, 14.3] (experiments/R3_explore/same-camera/RESULT.md).
  - V5's leave-scene-out estimate gave -13%, meaning the error fell by 13% (DepthModelMax_Research/campaigns/v5_macos_20261216/INVESTIGATION_REPORT.md).
  - A perfect constant per set gives 7.0% on dev and 20.7% on the Gate 1 sets (context/driver/X5_ideas.md 4.2).
- **Missing.** Few-shot steps with n = 1, 3 or 10 labelled photos. Honest constants from other places on the Gate 1 sets. Leave-one-out within a place. All steps on the same photos. Above all, the step "true lens + n labelled photos".
- **A hint.** With the true lens, the four-model average scores .1285 against .1252 with the camera unknown. With each set's own average removed it falls to .0915, and RELLIS-3D falls from .3519 to .0830 (results/x10/K53/score.txt). A scratch run found that the raw median of 5 labelled photos from other places changes MoGe-2's camera-unknown error by anything from +57% (KITTI) to -14% (DDAD, ETH3D), where positive means better. With the true lens, 5 labelled photos made 6 of 7 sets worse (/private/tmp/claude-501/s/183973490038/scratchpad/directions/merit_d06/ladder_out.txt).
- **First test.** Local, about 1 hour, on the DIMED file. Fit step 1 on the other six sets. Use a shrunk few-shot estimate instead of a raw median. Add the step "true lens + n labelled". Build place blocks first. Then, with your yes, repeat on the cluster for Block B and the Gate 1 sets.
- **Ends when.** "True lens + 5 labelled" does not beat "true lens" by at least 5% on RELLIS-3D, ZEDD, FIORD and HAMMER, and the shrunk 5-shot estimate does not beat the constant on the benchmarks.
- **Caveats.** Place counts are small: HAMMER has 7, ETH3D 10 and FIORD 4. Labelled constants on benchmarks also absorb label-convention errors such as DIODE's lens, which makes few-shot look better than it would be in real use.

---

## 6. Checked and dropped

These 25 directions do not survive. Either the archive already did them, or they fail on merit. Where a small remnant is left, it is named, but none of them is recommended as a direction.

| Dir | Title | Coverage / merit | Why dropped | Where |
|---|---|---|---|---|
| D01 | Report sizes (Z/f), not only distances | partly / weak | For MoGe-2 the size part equals the true-camera control (.094 vs .092). The constant must worsen it by arithmetic, so the proposed check cannot fail. It differs only for camera-ray models, where it is not better. Remnant: one mechanism sentence. | experiments/R3_explore/per-pixel-size/RESULT.md, CHECK.md; experiments/R1/r10c_camera_size.json |
| D03 | View-to-view error from up-to-scale phone video | partly / weak | It measures only the view part, not the open place part. Gate 2 registered 418 of 800 ARKit frames, below the proposal's own 60% bar. The view share swings from .11 to .58 by set. | experiments/R2/G2_RESULT.md; context/driver/X6_ideas.md 4.1 |
| D05 | An honest interval as the output | partly / weak | The answer can already be computed, and it fails its own mark: at the judge width, ZEDD covers only about 50 to 57% (merit checker's unreviewed check). Leave-one-family-out coverage on nine families is already done. Remnant: one negative sentence. | experiments/R3_explore/intervals/RESULT.md; experiments/R2/gate1_records |
| D09 | Check that fine texture is resolved first | partly / weak | Texture is a sideways ruler (only Z/f), so the lens error passes through. K6 was killed. PMCN failed on real data (.157 vs .118). Step 0 is arithmetic with a known answer. | experiments/X1/K6/RESULT.md; research_pmcn/PMCN_REPORT.md |
| D11 | Independent witnesses for the truth's metre | partly / weak | A push common to a whole set (door heights) leaves c_place alone. Camera height cannot see the plausible fault, an up-or-down misfit. A KITTI stereo check may be circular. | experiments/X6_claim1/after_misfit/review_fairness.md section 2; experiments/X14_old_truth/CHANGES.md |
| D12 | Train size on differences between views | partly / weak | C1 already follows the view term on 4 of 6 families (.27 to .59). The part that transferred was the family average, which this throws away. The place level is the bigger prize (scratch: 41.0% vs 17.2%). X5.1 was already closed. | context/driver/X5_ideas.md line 381; results/r4_C1/audit.txt |
| D14 | Virtual sources: nuisance or content? | partly / unsound | The planted unit makes the curve close by arithmetic. A null result on planted nuisances says nothing about real cameras. | experiments/R3_explore/gpu-sweep/RESULT.md; DECISIONS D44 |
| D16 | Size ladders in the 44 stored runs | partly / weak | K52 specified exactly this and was dropped (DECISIONS D60). Error falling with model size is already known. A flat shared loading fits every cause. The data axis is confounded. Remnant: one robustness sentence. | context/driver/X9_ideas.md lines 105-113; experiments/R3_explore/ideas_agents.json |
| D20 | Positive control on exact rendered truth | partly / weak | K22 already shows sharing on exact truth (.37 [.30, .43]). The renders' object sizes were chosen by a generator. ZEDD already makes the point. | experiments/X2/K22/RESULT.md; experiments/X2/K18/AMENDMENT_1.md |
| D22 | Answer R1's view question from C1's records | partly / weak | C1 trained on uncentred targets, so it cannot answer H2. Scene ids mix lens and place (DDAD "scenes" are camera pairs). | context/driver/R1_directive.md; results/r4_C1/audit.txt; experiments/R2/A_RESULT.md line 19 |
| D25 | Learning curve over places and families | partly / weak | Explanation only (DECISIONS D83). The family curve was dropped for power (DECISIONS D44). A curve on teacher labels cannot say why C1 failed. | DECISIONS D44, D83; experiments/X13_small_model/PLAN_DRAFT.md |
| D27 | Matched test of the compatibility head | partly / weak | V2's heads take no camera numbers, so the DIODE lens fix is irrelevant. The error is size, not per-pixel form. Soft decoding averages two depths. The stack is old. It is already listed in team_lead files. | depthModelMax/v2/QUERY_TEACHER_PLAN.md section 3; team_lead/knowledge/older_generations.md |
| D28 | Swap MetricAnything's change back onto MoGe-2 | partly / weak | Scale can hide in the point map (S10), so swaps mix two scalings. MetricAnything trained on DDAD and Virtual KITTI. Grafts broke before (K25: -5.3%). | research_reset/architecture_v1/s10/FINAL_REPORT.md lines 79-88; code/train_overlap.md |
| D29 | Your patch-swap training prototype | rejected before / weak | It was re-scoped to explanation only before it was scored (DECISIONS D44, applied in D86). Q2 and Q3 were not passed. The method search is narrowed (DECISIONS D92). | experiments/X4/K1b/RESULT.md |
| D30 | Robot cameras: fix scale with the known mount | partly / weak | The stand-in that fits the plane on the truth passes by construction (T-LESS: aligned error about .057, raw about 1.0). No fresh close-range set exists. It is a scope change. Remnant: a paper caveat that with the true camera, models put things too far at tabletop range. | research_pmcn/continuation/runs/H33-4ed1076766cefb93/per_frame.csv; DATASET_CANDIDATES.md line 12 |
| D31 | Metric scale for visual odometry trajectories | partly / weak | The bias per drive is the trajectory error itself, and pooling cannot remove it. It is out of scope (AGENTS.md section 2), and E10 was eliminated. | reasonedIdeas/REASONED_IDEAS.md lines 2656-2659 |
| D32 | One lens per camera for video and fixed cameras | partly / weak | The pooled own guess already beats the true lens by 9.3% [-0.2, 18.5], so a more accurate lens does not pay. Static cameras give about 0. | results/x10/K53/result.json; reasonedIdeas/REASONED_IDEAS.md line 689; DECISIONS D77 |
| D33 | Telling from error patterns whether a model saw a set | new / weak | A documented trained pair (MetricAnything on DDAD) shows only a weak signal (F .54 to .73). Tight spread is partly a Metric3D trait. DIODE's scans look alike. | code/train_overlap.md; results/dimed_errors/errors_44runs.npz (merit checker's recount) |
| D34 | A biased focal solve in the MoGe line | partly / weak | Regression dilution can explain thousandths, not the tenths seen (aligned error about .03). V5's synthetic test gave a focal that was too long in 2 of 3 scenes. | DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D003_solver/synthetic_solver.csv; experiments/R3_explore/observability/RESULT.md |
| D35 | Camera height as the cause of "too far" | partly / weak | The overshoot appears only when K is given (HAMMER +.005 to +.199). It is graded by readout type, with damage to shape, which points to a K conflict. X12's look 1 killed height indoors. | experiments/X12_reasoned_ideas/ideas_raw_optics.md; experiments/R2/gate1_records |
| D37 | How much of the edge lean belongs to the ruler | partly / weak | Kept 2 already cancels the truth's lean by comparing model minus model. The gaps between models change across sets, so a plain truth offset cannot explain them. R158 was deleted. | experiments/X12_reasoned_ideas/edges_check/MARKS.txt, lean2_arkv.txt, lean2_pano.txt |
| C02 | Rerun the fresh test on half 1 only | partly / weak | The test was stopped by run gates that do not depend on which half is claimed. The mended gate runs a fault-free walking set only .23 of the time. Route A just restates DECISIONS D131. | experiments/X6_claim1/repair_trial/JUDGE.md; DECISIONS D131 |
| C03 | A target card (licence, edges, speed, scene kind) | partly / weak | These decisions are already listed in Round 9 section 4, and the licence decision in DECISIONS D9. The branches it would close are already closed. Remnant: one line in the next message asking whether results must be usable commercially. | reasonedIdeas/REASONED_IDEAS.md lines 2724-2737; DECISIONS D9 |
| C04 | A freeze rule as multilevel training | rejected before / weak | X11's own follow-up dropped freeze-and-cache as published progressive freezing. It is not the only form left; real levels (Design A) remain. | experiments/X11_multilevel/LATER.md, later_against.md |
| C06 | Score the team's own odds | new / weak | Too few forecasts can be scored, and most odds concern events that were never tested. The kill rule cannot fail at the low end. The base rate from the ledger alone: 2 clean passes in 23 exploration rows. | EXPERIMENT_LEDGER.jsonl; context/driver/X3_ideas.md lines 318-345 |

---

## 7. Questions for the separate online chat

The duplicates are merged. The first group belongs to surviving directions and should go first.

**A. For surviving directions**

HAMMER and close range (direction D02):
- ONLINE: What intrinsics did the HAMMER makers publish for each sensor and image size, and are there errata?
- ONLINE: Which intrinsics, image size and crop do the MoGe benchmark's and DIMED's HAMMER copies use, compared with the makers' files?
- ONLINE: What did the right-angle focal test on HAMMER in Appendix A of Jiang et al. (arXiv 2611.20518) find, and was it run on rendered truth or on image lines?
- ONLINE: Do the per-image results of Jiang et al. (2611.20518) include each model's predicted focal or field of view?
- ONLINE: How was HAMMER's ground-truth depth made (which camera's intrinsics, how the walls and tables were placed)? Are its raw d-ToF, i-ToF and stereo depths public, and how large are they?
- ONLINE: Has any paper reported a systematic scale offset in HAMMER's ground truth?
- ONLINE: Is "giving the true focal makes metric depth worse at close range" (HAMMER, TransCG, T-LESS) documented for MoGe-2, UniDepthV2, UniK3D or Depth Pro 2, and with what cause?
- ONLINE: Have RELLIS-3D users or makers reported wrong camera intrinsics, lidar-camera extrinsics or timing?

KITTI protocol (direction D36):
- ONLINE: Which KITTI depth (raw LiDAR or the annotated maps) and which crop does DIMED (2611.20518) use, and does MoGe's evaluation geometry crop KITTI frames?
- ONLINE: Does the MoGe benchmark document that its recentring uses the true principal point even when intrinsics are "unknown"?
- ONLINE: Is MoGe-2's metric scale known to depend on input pixel size or sharpness at a fixed focal?

Truth-error limit and place units (directions D18 and D19):
- ONLINE: Was DA3-metric trained on DDAD, or on other data from the same sensor rig?
- ONLINE: Has bounding label-noise variance by the residual variance of the best independent predictor been used to audit benchmark labels in other fields?
- ONLINE: Have metric-depth benchmarks reported the label error that would flip their rankings or baselines?
- ONLINE: Is there a small public file that maps NYUv2 labelled-set indices (0 to 1448) to scene names?
- ONLINE: Where are the DDAD validation scene boundaries for the frame ids DIMED uses?

Lens tags and your photos (direction D10):
- ONLINE: Do Apple's maker-note autofocus tags (AFMeasuredDepth, focus distance) and the Android equivalents store a metric distance? In what unit, and how accurately?
- ONLINE: Which phones store depth or disparity images in ordinary photos, and do two-view (spatial) photos record the lens spacing?
- ONLINE: Is calibration of a metric-depth offset from autofocus distance tags, without truth, published?

Analysis choices, truth card, human readers (directions C01, D21, D04):
- ONLINE: Has multiverse or specification-curve analysis been applied to claims on vision or depth benchmarks, and how were the choices weighted?
- ONLINE: Do dataset documentation standards (datasheets, data cards) or any depth benchmark publish measured truth uncertainty per place, an independent metric witness, or intrinsics checked from photos?
- ONLINE: Are there published comparisons of human and neural-network absolute distance estimates from single photos, in log-error terms, and do their per-photo errors correlate?
- ONLINE: How large is distance compression in photographs, from picture-perception studies, and how much do people differ?

Lattices, lane dashes, focal training (directions D08, D07, D13):
- ONLINE: What accuracy is published for focal length estimated from one ordinary photo of a regular planar lattice (floor or ceiling tiles, paving)?
- ONLINE: How are floor-tile, paving and ceiling-panel module sizes distributed by country?
- ONLINE: What are the national rules for broken lane-line dash and gap lengths by road class (Germany, US, Japan, Denmark, France), and their tolerances?
- ONLINE: Is metric distance or camera calibration from the period of lane dashes (cross-ratio along the road) published, for traffic cameras, dash cams or single-camera distance?
- ONLINE: Did Depth Pro, UniDepthV2 or MoGe-2 train their focal or field-of-view output on EXIF-only photo collections, and how many camera models did those hold?
- ONLINE: What ln f error do single-image focal estimators reach on camera models not in their training data?
- ONLINE: Which large photo or video collections keep the original EXIF focal and pixel size, allow model training under their licence, and how often are their photos cropped?

Panoramas, captures, few-shot (directions D15, D24, D17, D06):
- ONLINE: Has SfM scaled by GPS from crowd-sourced street panoramas been used as metric depth training labels, and how large was the scale error?
- ONLINE: How accurate are GoPro Max and other consumer 360-camera GPS logs on foot?
- ONLINE: How accurate and repeatable are consumer laser distance meters at 0.1 to 30 m, on dark or slanted surfaces, and where is their reference point?
- ONLINE: How accurate are phone depth APIs (LiDAR, time-of-flight) against a laser rangefinder at 1 to 5 m, per phone model, and which APIs give raw depth rather than depth blended by a network?
- ONLINE: Is there an open, licence-clean set of single photos from many phone models with laser-measured distances?
- ONLINE: Do phones silently use a crop of the wide lens instead of the tele lens at close focus, and does EXIF record it?
- ONLINE: Are few-shot calibration curves published for monocular metric depth (n labelled images per new domain or camera)?

Licence:
- ONLINE: What are the current licence terms of the FoundationGeo-1.1, MetricAnything point-map and Depth Pro 2 weights, and may outputs of non-commercial models train a student that can be used commercially?

**B. From dropped directions (lower priority)**
- ONLINE: Is lateral metric size from point maps (Z/f, close to Metric3D's canonical camera) scored separately from depth for MoGe-type models?
- ONLINE: Do single-photo measurement tools (furniture, food, wounds) evaluate metric depth models on sideways lengths with unknown intrinsics?
- ONLINE: Has cross-model sharing of per-view scale error been measured from up-to-scale reconstructions of unlabelled video, and do VGGT or MASt3R register handheld clips better than pycolmap?
- ONLINE: Are prediction intervals for metric depth (for example family-level conformal) published with coverage on datasets they never saw?
- ONLINE: What spreads of a characteristic texture scale are published for asphalt, grass, carpet and wood grain, and how does phone image processing change fine textures? What are the size and licence of the ETH3D DSLR originals?
- ONLINE: What are the standard interior door heights in the US, Germany and Switzerland, and how much do they vary?
- ONLINE: What camera mount heights and camera-to-table distances do KITTI, DDAD, RELLIS-3D, HAMMER, TransCG, T-LESS and ZEDD state? Which of them ship a calibrated second view or a second LiDAR?
- ONLINE: Was KITTI's annotated depth filtered against SGM stereo, with what threshold, and does that make a stereo audit circular?
- ONLINE: Were the small and base checkpoints of MoGe-2, UniDepthV2, UniK3D and Depth Pro 2 trained on the same data and steps as the large ones, or distilled from them? Does Depth Pro 2 share one focal network across sizes?
- ONLINE: Which encoders and training corpora do DepthVLM, Depth Pro 2 and DA3-metric use?
- ONLINE: Are PanoInfinigen and CARLA renders absent from the training data of UniDepthV2, UniK3D, MetricAnything and FoundationGeo, and are Infinigen object sizes drawn from measured real distributions?
- ONLINE: Has single-image metric scale been trained with a loss on log-scale differences between views of one place, and did that need metric poses?
- ONLINE: Has randomising the image pipeline been shown to help cross-camera transfer of metric scale, or has any study planted per-source capture identities to measure how many domains a model needs?
- ONLINE: Is there a published curve of metric-scale gain against the number of domains, places or camera models, for training on truth or for distilling from teachers?
- ONLINE: Is "distance-conditioned query, then compatibility map, then curve fit" published under another name (ordinal, bins, query decoders), and how does it compare with direct regression at foundation-model scale?
- ONLINE: Which modules, data and loss did MetricAnything's student fine-tune, and has anyone merged MoGe-2 descendants?
- ONLINE: Is copy-paste augmentation with metric-consistent resizing published for monocular depth, and what did it do to depth edges?
- ONLINE: Do HAMMER, T-LESS or TransCG publish camera poses relative to the table or robot base?
- ONLINE: What trajectory-scale error do camera-height methods and depth-anchored monocular visual odometry reach on KITTI odometry?
- ONLINE: Which open video sets give per-camera calibration for many consumer cameras (dash cams, drones, CCTV), and how accurate is focal pooling over many frames without parallax?
- ONLINE: Is DIODE in Metric3D v2's training data, and with which intrinsics? Do any training lists include ZEDD, RELLIS-3D or FIORD under other names?
- ONLINE: Is regression dilution documented in MoGe-style focal recovery from predicted point maps?
- ONLINE: Is the edge offset of laser- or mesh-rendered depth truth relative to the RGB image documented for ARKitScenes, ETH3D or KITTI?
- ONLINE: Has Wanderland v2, or a calibration or time-stamp correction for MAN TruckScenes, been published?
- ONLINE: Is a freezing rule based on how much a block's best value drifts when other blocks move published, and does top-down freezing beat bottom-up freezing in total compute? Is a line search on the real loss known to beat a quadratic model when joining large Adam moves (parallel variable distribution, local-SGD, DiLoCo)?

---

## 8. How this was made, and its limits

- **Pipeline.** 12 reader agents mapped the archive into topic maps. 8 generator agents proposed directions, each from a different angle: reframing, information sources, evaluation truth, learning data, mechanism, scope, a look back at the strategy, and your own lines of thought. A merge step joined overlapping proposals into 37 directions (D01 to D37). A critic added 6 (C01 to C06). For each batch, two checkers ran. A coverage checker searched the archive to see whether the direction had already been done. A merit checker judged whether it was sound and worth doing, and often wrote a sharper first test. This report uses only their outputs, plus a few file-existence checks by the writer.
- **Rule for "survives".** Coverage "new" or "partly covered", AND merit "strong" or "plausible". 18 survive and 25 do not. No verdict was upgraded. Where a checker corrected a proposal (wrong decision numbers, K12 and K33 never built, wrong line numbers), the corrected version is used.
- **No internet, nothing run.** No web search, model run, training, download or remote command was used for this report. Questions about prior work are in section 7.
- **Limits.**
  - The verdicts are agents' readings of the archive. "Not found" rests on grep searches and may miss files in unexpected places.
  - Some numbers come from agents' scratch scripts, which nobody reviewed. They are marked "scratch". One is known to be flawed: the correlogram in /private/tmp/claude-501/s/183973490038/scratchpad/directions/quick/corr_out.txt. Others use place blocks that the agents built themselves, because the stored file has one place per photo for NYUv2, DDAD and iBims-1.
  - Some evidence sits in temporary folders that a reboot or cleanup can clear, for example /private/tmp/claude-501/s/926784174036/scratchpad/pack and /private/tmp/claude-501/s/926784174036/scratchpad/x11res/.
  - The checkers sometimes disagreed, for example on whether X11's rows exist locally. The report gives the more specific finding.
  - All readers, generators, checkers and the writer come from one model family. That is the same one-witness risk the archive found in X14.
  - The ranking in section 4 is the writer's judgement.
