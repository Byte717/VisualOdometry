# Own guesses before reading the maps (2026-12-24)

Written from the top-level files only (CURRENT_STATE, FAILED_HYPOTHESES, NOVELTY_LEDGER, paper abstract, report openings).

1. Calibrated ambiguity. MASTER_RESEARCH_PLAN says: if scale error is not reducible from one image, pursue "calibrated ambiguity". The mission also lists uncertainty calibration. I have not seen a test of a scale *distribution* (or interval) with calibration scored. Possible gap.
2. Human baseline / irreducibility bound. Nobody seems to have measured how well people guess the size of a scene from one photo, or a retrieval "nearest scene" bound. Either would say how much of the error is reducible at all.
3. Focal-length-dependent bias. "Depth too far under narrow lenses when true focal is given, 0 of 5 models" and "constant raises error with the true camera by 15.3%" point to a systematic camera-related bias in all models. Studying that bias (where it comes from in training data) may be a cleaner contribution than another scale cue.
4. Scope: the repo is named VisualOdometry. Multi-frame was out of scope. R2 found views of one scene share the same bias, so more views alone do not help; a metric source (IMU, known baseline) would. That is a scope change.
5. Selective prediction: error is probably heavy-tailed; a model that says when its size is unreliable could be useful even if mean error does not drop.
6. Many kill tests used 700-step prototypes and frozen features; some kills may be about the weak proxy, not the idea.
7. Data scale: Block D (849 sites, 2 cameras) overfit. Size may need far more distinct places than shape. A "how many places are needed" curve was maybe never drawn.

## My own quick checks (grep, before the maps)
- 1 (calibrated ambiguity): DONE in R3 as error-model-3 (`experiments/R3_explore/intervals/RESULT.md`): hierarchical conformal intervals keep coverage on held-out families (about 90%), but member disagreement sigma(x) does not make them narrower (-8.0% width saving, bar 10%); abstention keeps 70% for a 6.8% gain (bar 15%). So: covered, negative on usefulness.
- 2 (human baseline): only a passing mention of "depth scores against human judgement" (2510.19814) in X12 ideas_raw_edges.md; no human study of size. Still looks open.
- 5 (selective prediction): partly covered by the same intervals test (keep-70%).
- 7 (learning curve of places): R1_directive asked for one (Block D); X10_fresh_ideas.md line 187 says "The repo has no clean learning curve". Looks open.

## After reading the twelve maps (before any generator output)
Should-have, my reading:
- R1's decisive question (is the view-level part of size error predictable from one photo on new families?) was dropped after R1.0, which only used published per-image results. Everything after rested on an unanswered premise (core_arc map; R2_directive).
- A curve of size transfer against number of places / camera families was asked for (R1_directive line 77) and never drawn, while V6, Block D, C1, K24 all point to data diversity as the limit.
- A cheap "does the laser lie on the photo" check should be step 0 for every test set, before months of test planning (paper_eval map; D112 came late).
- Each cheap proxy (frozen-feature heads, 700-step prototypes) needed a positive control showing it can see a known real gain; K3/K22 ended "not read".
- V2 -> V3 dropped the compatibility representation without a matched ablation; the owner's original idea never got a fair head-to-head.
- The scope question "one photo plus a few unlabeled photos from the same camera" (K53, 7.0%) and EXIF focal (X7: lens cuts error 18-49% on 8 of 10 sets) was never put to the owner (D76/D77). P(K) never measured.
Could-still, my reading:
- Human size-judgement baseline (none in archive).
- Double-truth benchmark: places measured by two independent sensors, to separate truth error from shared model error (the paper's central unsolved problem).
- Multimodality of the size posterior: never measured; V2 curves could show it.
- Owner's X11: forget-me-not term (PVD) is exactly what the diagnosed failure needs, never designed.
- Side studies never bridged to depth: loops pay on iterative tasks (depth refinement is iterative); compression vs small net (ensemble -> one model).
- Explain anomalies on stored predictions: RELLIS-3D true-focal paradox, narrow-lens too far, recentring .061.
