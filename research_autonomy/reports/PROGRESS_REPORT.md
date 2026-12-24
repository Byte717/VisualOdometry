# Progress report: metric depth from a single photo

**State at about 18:25 EST on 2026-12-23.** This one file collects what has been done in this repository, every research direction we wrote down, what happened to each, and what comes next. It is a summary: the linked files are the evidence, and they win if this text differs from them.

**Contents**

1. [Summary](#1-summary)
2. [What existed before this programme](#2-what-existed-before-this-programme)
3. [How the programme works, and its timeline](#3-how-the-programme-works-and-its-timeline)
4. [The registered search (rounds 1 to 4)](#4-the-registered-search-rounds-1-to-4)
5. [The exploration track, part 1: X1 to X3](#5-the-exploration-track-part-1-directions-x1-to-x3)
6. [The exploration track, part 2: X4 to X10](#6-the-exploration-track-part-2-directions-x4-to-x10)
7. [The main test on fresh data](#7-the-main-test-on-fresh-data)
8. [Multilevel training by groups of coupled weights](#8-multilevel-training-by-groups-of-coupled-weights)
9. [What we know, what is open, what comes next](#9-what-we-know-what-is-open-what-comes-next)
10. [Where everything is](#10-where-everything-is)

---

## 1. Summary

**The goal.** Find a new, general way to estimate distances in metres from one ordinary photo, starting from the public model MoGe-2. Such models mostly get a scene's shape right and its overall size wrong, so the work concentrates on that **size error**.

**Where we stand**

- **No new method has been shown to work.**
- **The strongest result is a known technique confirmed on new data.** A fixed average of four public models had 16.5% [5.2, 27.6] less size error than MetricAnything, one of the four, on photos that were fresh at the time. Its lead over the best single model there, UniK3D, is not established: 8.1% [-8.2, 21.1] ([Gate 1](../experiments/R2/GATE1_RESULT.md)).
- **The registered search is finished and is reported as a negative and diagnostic study.** Of 51 ideas in round 3, 33 were tested and none led to a method. Three new sources of size and a larger retrained size branch also failed their tests ([final report](FINAL_REPORT.md)).
- **The later exploration track gave no method either.** Its results are rejections, explanations and several tests that could not be read or stayed unclear. The open tests were stopped, not finished, when the owner narrowed the search.
- **Two pieces of work are active.** The main test on fresh data is still being prepared: the latest review of its plan said 'not ready', and it is neither registered nor run. The owner's idea, multilevel training by groups of coupled weights, is approved and being built. **It has no result yet.**

**What each direction came to**

| Direction | Question | Outcome | Section |
|---|---|---|---|
| Averaging models | Can part of the size error be removed? | Yes, also on data fresh at the time. Known technique | 4 |
| Labels from many views | Do several views of a scene give better size labels? | Gate not passed | 4 |
| Recombining or rescaling predictions | Can existing outputs be mixed better? | Rejected; closed | 4 |
| Camera and focal length | How much does the lens guess matter? | It matters, unevenly. No single-photo method found | 4, 6 |
| Rulers in the photo | Can people, doors, objects or photo comparisons give metres? | All three stopped at the first check | 4 |
| Retraining the size branch | Can size be learned from open data? | Both attempts failed their gates | 4 |
| X1: object and patch swaps, blur, detail | Where in a photo can a metre come from? | Three tests rejected their idea (K4, K6, K7), one passed narrowly (K2). The others were not valid, not read, unclear or never run | 5 |
| X2: rulers in the world, other encoders | Which outside sources carry a metre? | Stop signs rejected; other encoders not read (K22); two tests stopped, not finished (K11, K18); the rest rejected on paper, closed untested or never run | 5 |
| X3: why training levels off | Too few places, too many repeats, or noise? | The network learned its training places. Cause only partly explained | 5 |
| X4 to X10 | Borrowed lens guesses, object swaps, other model lines | No method; several explanations | 6 |
| X6: main test | Do separately developed models make the same size errors? | **Not run** | 7 |
| X11: multilevel training | Can groups of coupled weights train faster in parallel? | **No result yet** | 8 |

### How to read the numbers

- **Size error, |e|:** the size of ln(predicted / true depth), median over a photo. 0.10 means the scene is about 10% too near or too far. A gain is the cut in average |e| against a named model.
- **[a, b]** is a 95% interval. If it includes zero, the effect is not established.
- **Fresh** data had not been used in the project before the test. **Exposed** data had, so they are good for rejecting an idea and weak for supporting one.
- Unless a line says otherwise, predictions are raw and the model does not know the camera.
- **"Not read", "not resolved", "inconclusive" and "stopped, not finished" are not negative results.**
- AI agents did the work and the checks. "Independent" means a separate agent, not a person outside the project.
- Some linked files of the two active pieces of work were not yet committed when this was written, so their links may not open in a pushed copy: the main test's runbook and newest code, and the multilevel test's build notes and code.

---


## 2. What existed before this programme

The repository began on 2026-06-05 and `research_autonomy/` opened on 2026-12-22 (git history). In between came a small visual-odometry start, several generations of depth model, and several research campaigns. **No earlier RGB-only candidate passed a joint test of metric depth and geometry** ([context note](../context/INITIAL_CONTEXT.md)).

**How to read this section.** The older work reports AbsRel, the average of |predicted − true| / true, rather than the size error |e| used later in this report. "Raw" means the prediction as given. "Aligned" means its overall size was first corrected using the true depth, so it measures shape only. "Unknown camera" means the model saw only the image, without the focal length. Square brackets are 95% intervals. The benchmarks below are now treated as exposed, meaning already looked at, so they serve for diagnosis only.

### 2.1 Work that is not depth research

The root [README](../../README.md) is titled "VisualOdometry" but describes only depth models. It lists the small model, DepthModelMax and V2, and does not cover V3 onward. The odometry code itself is small:

- **Visual odometry** (estimating camera motion from images). [Odometry.py](../../src/Odometry.py) registers cameras, but its `update` step has no body. [transform.py](../../src/Transforms/transform.py) computes a rotation and translation between two sets of 3D points, and [binDist.py](../../src/Dists/binDist.py) computes distance from two cameras.
- **Interest points** (trackable image corners). A [webcam demo](../../interest-points/Depth-Anything-V2/main.py) tracks stable, well-spread points on top of the third-party Depth Anything V2 model.

No accuracy measurement for either was found in the records read. Later project rules set odometry aside unless requested ([AGENTS.md](../../AGENTS.md)).

### 2.2 Summary of the depth generations

| Generation | Dates in git | Outcome | State |
|---|---|---|---|
| Small model and DepthModelMax (V1) | Jul–Nov | Weak baseline | Kept as reference |
| V2, distance queries | Nov | "Modest gains" | Superseded |
| V3, direct depth | Nov | Best internal score 0.2305 | Superseded |
| V4, candidate A1 | Nov–Dec | Large gain on KITTI, large loss on ETH3D | Not general |
| V5 and follow-up | 9–16 Dec | Worse than its starting model on real held-out data | Rejected |
| V6 and V7 | 16–18 Dec | All generalisation gates failed; V7 never built | Discontinued, archived |
| Research reset, sessions 1–12 | 18–22 Dec | No new architecture advanced | Closed |
| Reset, extended campaign | 22 Dec | No candidate passed | Interim report; final data unscored |
| PMCN | Committed 22 Dec | Original idea did not transfer; one road-only gain from the photo alone, and one small gain with the focal length supplied | Queue finished |

### 2.3 The generations one by one

#### Small model and DepthModelMax (V1)

The founding idea was to ask, for each pixel, "how well does distance d match?", then recover depth from the answers at several distances. The answers are compatibility scores, not calibrated probabilities. The small model scored raw AbsRel 0.3630 on the 654-image NYU indoor test ([evaluation](../../reports/v2-baseline-small-refined/eval_small-refined_direct.md)). [DepthModelMax](../../depthModelMax/README.md) enlarged it to 206 million parameters; a comparable benchmark score was not found in the records read.

#### V2: distance queries on a pretrained model

[V2](../../depthModelMax/v2/README.md) kept the idea but built it on DINOv2, a large pretrained image model. Three variants (RayQuery, SpatialQuery, GeoSpatialQuery) gave "modest gains". Outdoor DIODE error stayed near AbsRel 0.5, and further training sometimes hurt ([V3 README](../../depthModelMax/v3/README.md)).

#### V3: predict depth directly

[V3](../../depthModelMax/v3/README.md) dropped distance queries and compared three designs: DirectDepth, ScaleDepth (separate overall size and shape) and GeometryFormer (surface planes). The simplest, DirectDepth, was best on internal validation at 0.2305, against 0.2461 for ScaleDepth ([reconnaissance](../../V5_RECONNAISSANCE.md)). This is an internal score, not a held-out result.

#### V4: correct a strong pretrained model

[V4](../../depthModelMax/v4/README.md) started from MoGe-2, a published depth model, and added small correction parts. The selected candidate, **A1**, learns one size correction per image and leaves shape unchanged. Compared with its own starting model, MoGe-2 ViT-B ([findings](../../DepthModelMax_Research/paper/analysis/FINDINGS.md)):

| Dataset | Change in raw AbsRel |
|---|---|
| KITTI (driving) | −32.7% [−36.2, −28.8] |
| iBims-1 (indoor) | −14.6% [−29.8, +2.3], not resolved |
| ETH3D (mixed scenes) | **+115.1%** [+74.5, +180.5], worse |
| NYU (indoor) | −20.0% [−23.1, −16.4] |
| DIODE indoor | −10.5% [−18.0, −5.6] |
| DIODE outdoor | −1.3% [−10.5, +2.8], not resolved |
| HAMMER (indoor) | −6.6% [−31.3, +17.9], not resolved |
| DDAD (driving) | +5.7%, no interval available |

The NYU and DIODE indoor figures are recorded as native-input results by a later audit, which gives −16.7% and −12.2% with common input ([audit](../../V5_RECONNAISSANCE.md)).

The [archive README](../../DepthModelMax_Research/README.md) still calls A1 the lead candidate, but the later [review](../../research_reset/PREVIOUS_RESEARCH_REVIEW.md) counts it among corrections that did not carry over to unseen camera families.

#### V5: a larger model with separated corrections

[V5](../../depthModelMax/v5/README.md) moved to the larger MoGe-2 ViT-L and separated size corrections from shape corrections.

- **Original V5.** The winner raised raw AbsRel by 58.2% [+31.5, +91.2] against unmodified MoGe-2 ViT-L on the reserved iBims-1 and ETH3D sets. All 17 trained entries with complete coverage were worse than their starting models ([recovery findings](../../reports/v5_recovery/FINDINGS.md)).
- **Follow-up.** After 80.36 GPU-hours, the selected model improved the confirmation set by 4.39% but was 30.52% [+25.40, +35.68] worse on KITTI than unmodified ViT-L. Shape was essentially unchanged ([final report](../../reports/v5_followup_closeout/publication/FINAL_REPORT.md)).
- **Audit.** The [reconnaissance](../../V5_RECONNAISSANCE.md) found that the confirmation set had been used to choose among hundreds of candidates, so it was not an independent test.
- **Laptop investigation, 16 December.** On 200 exposed images, a perfect size correction per image (an oracle, which uses the true depth) would cut average AbsRel from 0.1186 to 0.0417. V5's learned correction was unrelated to the true size error ([investigation](../../DepthModelMax_Research/campaigns/v5_macos_20261216/INVESTIGATION_REPORT.md)).

This made overall size, rather than shape, the central problem.

#### V6 and the V7 proposal

V6 kept published models frozen and tried learned size corrections, camera estimates, known object sizes, retraining parts of the network and multi-view labels. Figures here come from a [later review](../../research_reset/PREVIOUS_RESEARCH_REVIEW.md), because the full evidence was moved to an [archive](../../DepthModelMax_Research/campaigns/v6_development_20261216/README_ARCHIVED.md) that is absent from this checkout.

- Every pre-registered generalisation gate (at least 10% better on dataset families left out of training) failed. The known-object-size route was stopped earlier by its own rule, because only 3.7% of cases had a usable object. Corrections learned the habits of particular datasets and cameras.
- A plain average of two published models, MoGe-2 ViT-L and FoundationGeo-1.1, scored 0.0959, against 0.1009 and 0.1088 alone. This was on exposed data.
- The multi-view label audit was **inconclusive** (21% coverage). Its extension was interrupted and is not a result.
- V6's confirmation and final sets were never evaluated. One locked scene was downloaded by mistake, used only for a geometry check, deleted and disclosed.
- V7, based on physical quantities that do not change with the viewpoint, was a design only and was never built. Its one preparatory analysis found explicit object rulers noisier than the model's own size estimate, even with perfect object locations (spread 0.083–0.127 against 0.050–0.067).

#### Research reset (sessions 1–12)

The [reset](../../research_reset/README.md) returned to basics: reproduce published models, use matched controls, and prepare a possible GPU run. That GPU run was prepared but not carried out.

- **Zoom audit (E020).** Without the focal length, a 1.5× zoom changed predicted depth by 0.10–0.22 in log units in the five models that can run that way. With it, all six models still changed by 0.06–0.12 ([audit](../../research_reset/E020_AUDIT_REPORT.md)). A training rule meant to fix this showed no local accuracy gain ([local experiments](../../research_reset/LOCAL_EXPERIMENT_REPORT.md)).
- **Architecture trials (sessions 5–9).** Combining models, new decoders and dense consensus within one image (many image cells each voting for the overall size) did not beat matched ordinary training or simpler controls ([session record](../../research_reset/CURRENT_STATE.md), [architecture report](../../research_reset/architecture_v1/ARCHITECTURE_REPORT.md)).
- **First architecture screen (session 1).** A module for exchanging global and local information (GLX) was worse than plain fine-tuning by 5.7% [2.4, 10.3] on exposed images ([local experiments](../../research_reset/LOCAL_EXPERIMENT_REPORT.md)).
- **Label cleaning, distance ratios and longer ordinary training (sessions 10 and 11).** Checked distance ratios between far-apart regions improved their own measure on Argoverse 2 but raised raw error on Boreas. Longer ordinary training lowered raw error in point estimates on Middlebury and Boreas, without a reliable gain in shape ([session 10](../../research_reset/architecture_v1/s10/FINAL_REPORT.md), [session 11](../../research_reset/architecture_v1/s11/SESSION11_REPORT.md)).
- **Ordinary training on broader data (session 12).** The chosen model, R158, changed raw AbsRel against untouched MoGe-2 ViT-L from 0.30066 to 0.28157 on SPECTRA (outdoor, two route blocks, no interval given). On Booster's ten confirmation scenes raw error fell from 0.12989 to 0.10113 (−0.02877 [−0.05282, −0.00984]), but this did not repeat on Booster's 14 final scenes, where it was unchanged: +0.00068 [−0.01536, +0.01887], and object edges got worse ([session 12](../../research_reset/architecture_v1/s12/SESSION12_REPORT.md)).

#### Extended reset campaign

This tested edge preservation, surface-based decoders, camera solvers and related ideas, mostly on synthetic or already-used development data. No candidate passed. It set aside 50 confirmation views (RealX3D and ZüriPano) and 52 final crops (Holo360D), which it left **unscored** ([interim report](../../research_reset/extended/FINAL_REPORT.md), [state](../../research_reset/extended/CURRENT_STATE.md)).

#### PMCN: Physical Metric Compatibility Network

PMCN tried to read real-world size from surface texture. The geometry was numerically correct and helped on synthetic surfaces. On real dataset families left out of training, AbsRel was 0.157 with PMCN against 0.118 for unmodified MoGe-2 ([report](../../research_pmcn/PMCN_REPORT.md)). The images were exposed.

A continuation ran 68 stages, H01–H68. Its clearest RGB-only gain (H62) used a smaller model's focal-length estimate inside the larger one. On two previously unused DrivingStereo road routes, raw AbsRel was 0.11833, against 0.18523 for the larger model at its normal resolution, 0.17959 for it at higher resolution, and 0.15184 for the smaller model alone. The same method was worse on TransCG (0.44604 against 0.29369), and DSEC and several indoor sets also regressed ([scoreboard](../../research_pmcn/continuation/MEASURED_STATUS.md), [state](../../research_pmcn/continuation/CURRENT_STATE.md)). Two earlier DrivingStereo routes, already used in the work, moved the same way (0.16226 to 0.10197), and T-LESS improved in point estimate. It remains a road-specific result from one data set, not a general one. With the focal length supplied, a separate frozen camera rule (H14) gave a small confirmed gain on 40 views (0.08870 to 0.08579), driven mostly by Argoverse. It did not hold up independently on TUM and DSEC.

### 2.4 What the new programme inherited

1. Most raw error is one wrong size factor per image.
2. Small learned corrections tended to fit their training datasets and fail elsewhere.
3. Supplying the focal length removes only part of the size error.
4. Different models often make similar size errors. The figure carried over, a correlation of about 0.84, is a median over model pairs on one indoor data set (HAMMER). On DDAD (driving) it was 0.81 without the focal length but 0.36 with it, and MoGe-2 ViT-L against FoundationGeo gave 0.68.
5. Future claims need fresh data, matched controls and rules fixed in advance.

Points 1, 3 and 4 are historical claims carried over in the [context note](../context/INITIAL_CONTEXT.md), not new measurements. Points 2 and 5 come from the [review of earlier work](../../research_reset/PREVIOUS_RESEARCH_REVIEW.md) and the [project rules](../../AGENTS.md).

---

## 3. How the programme works, and its timeline

The programme lives in `research_autonomy/` on the branch `research/autonomy`. Its full mission and rules are in [RULES.md](../RULES.md), and every ruling is in [DECISIONS.md](../DECISIONS.md), numbered D1 to D97 so far.

**Roles.** The owner sets goals and approves licences, costs and anything published. For the main test the owner is told the odds before the run and is asked if a stop rule triggers. A lead agent runs the work and commits it. A separate agent, called "the driver", proposed ideas and ruled on unclear cases. Other agents built, attacked and recounted the tests.

**Rules that shaped the results**

- The question, method and pass marks are written down before a result is seen.
- Since D47, reviewed code is committed before every score (K42 had broken this and led to the rule), and each test is scored once.
- Exposed data can only screen ideas. A claim needs fresh data.
- A second agent recounts the numbers that decide something.
- Reserved and locked data stay closed.
- Failed, unclear and stopped work is recorded with the same care as a success.

**Timeline (EST)**

| When | What happened |
|---|---|
| Before 2026-12-22 | Earlier generations V1 to V6, the reset and PMCN (section 2) |
| 2026-12-22 | Programme starts. Round 1 protocol frozen; averaging cuts the size error on exposed sets |
| 2026-12-22 to 23 | Round 2: ensemble frozen, Gate 1 passed, Gate 2 and Block D not. Round 3: 33 ideas tested |
| 2026-12-23, 03:06 to 12:04 | Round 4: narrow-lens claim rejected (03:06), three size sources stopped (07:58), C1 fails its gate (12:04) and the registered search closes. Meanwhile, at about 09:08, the owner had reopened idea exploration as a separate track |
| 11:02 to 15:50 | Side tests scored one after another (sections 5 and 6): K7, K5, K6 and K42 before 13:00, the others from about 13:50, after the cluster login came back |
| 15:00 | The owner puts the main test first (D83) |
| 15:56 | The owner narrows the method search to multilevel training. K11 and K18 are stopped, not finished (D92) |
| 16:23 | Shared check for bad depth maps merged (D93) |
| 17:21 | Multilevel plan ready after a third review (D95) |
| 17:45 | The owner approves the plan: at most 40 GPU hours (D96) |
| 17:46 | Main test: model settings ruled (D97) |

---


## 4. The registered search (rounds 1 to 4)

This section covers the part of the project that ran under rules written before the scores were seen. It ran on 2026-12-22 and 2026-12-23 and is finished. Its full write-up is the [final report](FINAL_REPORT.md).

**Result in short.** A plain average of four public models has less size error than the comparison model fixed in advance, also on fresh data. Averaging is a known technique. No new method was found that beats this average. The last trained model, C1, failed its test. By a rule fixed beforehand, the registered search then stopped.

**How to read the numbers**

- "Size error", written \|e\|, is the size of ln(predicted depth / true depth), taken as the median over an image. A value of .10 means about 10% too near or too far. Lower is better.
- "Gain" is the cut in average size error, in percent, against a named model. A negative gain means worse.
- [a, b] is a 95% interval, made by redrawing places (scenes, rooms, drives).
- Results are raw (no rescaling to the truth) and with unknown camera (the model gets only the photo), unless a line says otherwise.
- **Fresh** data had not been used in this project before. **Exposed** data had, or are public benchmarks. Exposed data are good for rejecting an idea and weak for proving one.
- **Exploratory** means computed or chosen after seeing results. It is a hint, not a finding.
- "The driver" is the AI agent that wrote the directives and rulings. "Checkers" are other AI agents that repeated the tests.
- "The ensemble" is the fixed average of four models: MetricAnything, FoundationGeo-1.1, UniDepthV2-L and UniK3D-L. It averages the logarithm of depth with equal weights.

### 4.1 How the problem was narrowed to size error

The mission asked for a new, general method that improves metric depth (distance in metres) from one photo, starting from the model MoGe-2 ViT-L. Three observations narrowed this to the size of the whole scene.

- **Published evidence.** A study of 12 models (DIMED) found that 79.3% of the failures it examined were pure size errors ([final report, section 3](FINAL_REPORT.md)).
- **Earlier project evidence.** The [round 1 directive](../context/driver/R1_directive.md) quotes that correcting each image by one true factor took the relative depth error from .118 to .041 on exposed data. The driver noted that several of these older numbers could not be checked, because the archive was missing.
- **An untested assumption.** All earlier size methods assumed that the error can be reduced from one photo. The rival view was that a photo simply does not contain the size. The [research plan](../MASTER_RESEARCH_PLAN.md) made this the first question.

Ideas that had already failed in earlier campaigns were not repeated. They are listed in [FAILED_HYPOTHESES.md](../FAILED_HYPOTHESES.md). Examples are exchanging global and local image features, training for consistency under zoom, dense agreement between models, edge projection, and a line-based camera solver.

### 4.2 The rounds at a glance

| Round | Question | Data | Verdict | Evidence |
|---|---|---|---|---|
| 1, test R1.0 | Can some of the size error be removed using only the photo? | Exposed | **Passed** | [result](../experiments/R1/R1_0_RESULT.md) |
| 2, Block A | Which fixed ensemble do we use, and why does averaging help? | Exposed | Ensemble fixed; a claim about independent origins was dropped | [result](../experiments/R2/A_RESULT.md) |
| 2, Gate 1 | Does the ensemble's gain hold on fresh data? | **Fresh** (now exposed) | **Passed** | [result](../experiments/R2/GATE1_RESULT.md) |
| 2, Gate 2 | Can labels made from many views beat the ensemble? | Exposed | **Not passed** | [result](../experiments/R2/G2_RESULT.md) |
| 2, Block D | Does a small retrained size branch work? | Exposed | **Failed** | [result](../experiments/R2/D_RESULT.md) |
| 3 | Do any of 51 ideas survive a cheap test? | Exposed | 33 tested: 26 rejected, 5 inconclusive, 1 invalid test, 1 passed as a ceiling and was then dropped | [results](../experiments/R3_explore/RESULTS.md) |
| 4, Block A | Do narrow lenses explain the errors with known camera? | Exposed | Claim rejected, 0 of 5 models | [result](../experiments/R4_final/A_lens/RESULT.md) |
| 4, Block B | Do three new sources of size help the ensemble? | Exposed | All three stopped at the first check | [result](../experiments/R4_final/B_sources/RESULT.md) |
| 4, Block C1 | Does a larger retrained size branch work? | Exposed | **Failed**, 2 of 3 conditions held | [result](../experiments/R4_final/C1/RESULT.md) |
| 4, Block C2 | Does training with virtual cameras help? | - | **Not run**, because C1 failed. No result | [notes](../experiments/R4_final/C2_VIEWS.md) |

### 4.3 Round 1: some of the error can be removed

#### R1.0, the averaging test (exposed, registered)

No model was run. The test used public per-image results of DIMED: 4,325 images from seven benchmark sets (NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER). The [protocol](../experiments/R1/PROTOCOL.md) asked for a gain of at least 10% with an interval above 0.

| Predictor | Average \|e\| |
|---|---:|
| MoGe-2 | .146 |
| Best single model of the fixed list, chosen on the other sets | .126 |
| Average of five models, equal weights | **.097** |
| Average of all eight models | .108 |
| Weights learned on the other sets | .103 |

- **Passed.** The five-model average gained 22.7% [17.6, 27.1] over the best single model ([result](../experiments/R1/R1_0_RESULT.md), [data](../experiments/R1/r10_dimed.json)).
- **The interval needs a note.** It keeps the chosen models fixed. If the choice is repeated in every draw, it is [10.1, 33.2] ([final report, section 6.2](FINAL_REPORT.md)).
- **The gain depends on the comparison model.** It is 15.6% [9.6, 20.3] over MetricAnything and 12.8% [2.9, 22.7] over Depth Pro 2 H. Both intervals were computed later ([final report](FINAL_REPORT.md)).
- **What it means.** The average sees only the photo. So the error that it removes was not forced by the photo, at least on these seven sets.
- **Shared mistakes.** The errors of different models correlate at .48 within a set, from .25 (DIODE) to .78 (HAMMER).

The result file first spoke of "five separately built lineages". A later decision (D48) counts them as four lines, because UniDepthV2 and UniK3D come from the same group ([DECISIONS.md](../DECISIONS.md), [final report](FINAL_REPORT.md)).

#### R1.0b and R1.0c, attempts to explain the gain away (exploratory)

- **R1.0b, other explanations.** Averaging several sizes of one model never beat its best member ([data](../experiments/R1/r10b_attack.json)).
- **R1.0c, camera or size?** Much of the gain comes from a better guess of the camera. Against MoGe-2 the average gained 33.0% [27.2, 38.9] with unknown camera. With the true camera given, it gained 10.0% [0.8, 17.4] ([data](../experiments/R1/r10c_camera_size.json)).

#### Parts of round 1 that were not run

The multi-view panel and its two hypotheses, H1 (most of the size error lies between views of one scene) and H2 (that part can be predicted from one photo), were not tested as planned. They remain open ([final report, section 7.3](FINAL_REPORT.md)).

### 4.4 Round 2: does it hold, and can we do better?

The [round 2 protocol](../experiments/R2/PROTOCOL.md) was frozen first and follows the [driver's directive](../context/driver/R2_directive.md).

#### Setup check

Our own runs had to match the published per-image errors on 215 exposed images. All 12 comparisons passed (six models, camera known and unknown). The median difference was .0002 to .0007 ([result](../experiments/R2/A_RESULT.md), [data](../experiments/R2/parity.json)). A first attempt had failed, because raw frames were used where the benchmark recentres the image.

#### Block A, choosing the ensemble (exposed, registered)

- **The ensemble was fixed here** and never changed again. It scored .101 against .115 for MetricAnything, a gain of 12.4% [5.4, 18.1] ([final report](FINAL_REPORT.md)). The result file prints 12.3, the middle of the redrawn values. The members were picked on these same data, so the number is flattering, and no pass mark was set.
- **It does not win everywhere.** It is worse than MetricAnything on ETH3D (.107 against .101) and on DDAD (.088 against .069).
- **It is not one better camera.** MetricAnything's size combined with UniK3D's camera was 8.1% worse than MetricAnything alone (-8.1% [-12.6, -3.4]).
- **A claim was dropped.** We had thought that models must be built independently for averaging to work. Once the correlation of errors was in the calculation, the effect of origin was -1.1 [-3.6, 0.8] points per standard deviation. With another labelling of one model it was -2.3 [-4.5, -0.3]. The answer depends on the labels, so the claim was dropped.
- **Averaging is not magic.** An average of two arbitrary models usually loses to the better of the two: -9.5% on average. The first version said -9.6% and was corrected.

Evidence: [A_RESULT.md](../experiments/R2/A_RESULT.md), [a_dimed.json](../experiments/R2/a_dimed.json).

#### Gate 1, the fresh-data test (fresh, registered): PASSED

This is the only test in the registered rounds that used fresh data. The [panel](../experiments/R2/PANEL.md) and the rules were committed first, and scoring was done once. The rule asked for a gain of at least 8%, an interval above 0, and no data family more than 5% worse.

| Family | Images / sites | MetricAnything \|e\| | Ensemble \|e\| | Gain, % |
|---|---|---:|---:|---:|
| ZEDD | 46 / 46 | .291 | .251 | 13.6 [-2.3, 27.3] |
| RELLIS-3D | 200 / 20 time blocks, one campus | .171 | .136 | 20.5 [9.8, 32.6] |
| FIORD | 92 / 4, one campus | .127 | .105 | 17.7 [-13.5, 51.9] |
| **All, families equal** | 338 / 70 | **.196** | **.164** | **16.5 [5.2, 27.6]** |

- **What it shows.** The ensemble beats MetricAnything, the model fixed in advance, on the three families together. Only RELLIS-3D alone has an interval above 0.
- **What it does not show.** UniK3D turned out to be the best single model on these images. The ensemble's gain over it is 8.1% [-8.2, 21.1], which is not established (exploratory).
- **Errors stay large.** On ZEDD the ensemble's average size error is still .251.
- **Small faults.** FIORD was released without metric units, so its scale was fitted by us to its laser scans ([PANEL.md](../experiments/R2/PANEL.md)).
- These three families are now spent and count as exposed.

**An unexpected side result (exploratory).** Giving the models the true focal length (how strongly the lens magnifies) made the ensemble 28% worse [11, 49] on these families together. The loss comes from RELLIS-3D alone (152% worse). ZEDD (18% better, interval includes 0) and FIORD (23% better) point the other way. The corrected wording is: the true focal length can hurt badly on some data; it does not reverse the result on the exposed sets. Evidence: [GATE1_RESULT.md](../experiments/R2/GATE1_RESULT.md).

#### Gate 2, labels from many views (exposed, registered): NOT PASSED

The hope was to make better training labels from many photos of one scene, without true depth. All views share one size, and a 3D reconstruction from the photos supplies the focal length. The gain is against the ensemble on single images. The bar was 15%, with an interval above 0, in one indoor and one outdoor family.

| Family | Scenes | Ensemble \|e\| | Shared size and measured focal length | Gain, % |
|---|---:|---:|---:|---:|
| ETH3D indoor | 5 | .093 | .064 | 30.8 [0.6, 49.5] |
| ETH3D outdoor | 5 | .136 | .073 | 46.6 [25.8, 58.5] |
| ARKitScenes video | 20 | .109 | .097 | 11.2 [-0.8, 21.7] |
| Argoverse 2 | 20 | .026 | .141 | -439 [-1005, -53] |

- **The ruling.** Read word for word, the two halves of ETH3D would pass. But the protocol had said beforehand that ETH3D is too small to carry the outdoor claim alone. The driver ruled "not passed", and the planned student model was dropped without repair attempts.
- **Why.** Views of one room often share the same error, so pooling them did not help on ARKitScenes. Reconstruction often failed on ordinary video: 418 of 800 ARKitScenes frames and 553 of 799 Argoverse frames were placed. On Argoverse there was little to fix.
- **A change on the way.** The first ARKitScenes frames were too sparse (30 of 391 placed). They were swapped for video frames before any label was scored ([protocol, Amendment 3](../experiments/R2/PROTOCOL.md)).
- A later filter gave 10.1% [3.5, 17.9] on ARKitScenes. It was chosen after seeing results and stays exploratory.

Evidence: [G2_RESULT.md](../experiments/R2/G2_RESULT.md).

#### Block D, a small retrained size branch (exposed, registered): FAILED

This control copies the part of MoGe-2 that sets the size and retrains it, while the shape part stays frozen. The published method MAGE works in this style. Training used 16,540 views from 849 sites, with two camera types and three training runs.

- **Result.** The error on the seven sets rose from .145 to .203: -40.1% [-58.1, -22.6] against MoGe-2.
- **By set.** KITTI (+63.1%) and HAMMER (+29.5%) improved. DDAD (+3.8% [-0.6, 7.7]) did not clearly change. ETH3D (-253.9%), DIODE (-123.4%), iBims-1 (-70.1%) and NYUv2 (-48.5%) got worse.
- **Why.** No bug was found. The branch had learned its training places (overfitting). On new places of its own two training sets it won once and lost once.
- **Limit.** This does not show that MAGE's idea fails. The training data here were much narrower.

Evidence: [D_RESULT.md](../experiments/R2/D_RESULT.md).

### 4.5 Round 3: fifty-one ideas, thirty-three tested

Ten AI agents wrote 33 ideas ([ideas_agents.json](../experiments/R3_explore/ideas_agents.json)) and the driver wrote 18 ([R3_ideas_driver.md](../context/driver/R3_ideas_driver.md)). The [rules](../experiments/R3_explore/README.md) were as follows.

- Only exposed data were used, split by scene into a tuning half and a judging half.
- Each idea came with a reject rule written before its test.
- A second agent repeated every test. The verdicts below are the checker's.
- A pass would only have been a ticket to a proper test, not a result.

| Count | Ideas |
|---|---:|
| Written down | 51 |
| Tested | 33 |
| - rejected | 26 |
| - inconclusive (neither for nor against) | 5 |
| - test invalid | 1 |
| - passed as a ceiling only, then dropped | 1 |
| Not tested in round 3 | 18 |
| - later taken up in round 4, Block B | 2 |
| - never tested in the registered rounds | 16 |

The next tables list all 33 tested ideas. The gain is against the ensemble on the judging half, unless stated. "Bar" is the gain that the idea's own rule asked for. A row marked "part" tested only a part of the idea and says nothing about the rest.

#### Ideas that recombine or correct existing predictions

| Idea | Why it was tried | Outcome | Evidence |
|---|---|---|---|
| shared-bias-1: subtract a smaller version of the same model | Small and large versions may be pulled the same way, so their difference could show the pull | **Rejected.** 0.75% [0.2, 1.2], bar 5% | [capacity](../experiments/R3_explore/capacity/RESULT.md) |
| error-model-1: the same idea from another agent | As above | **Rejected.** One shared test with shared-bias-1, same number | [capacity](../experiments/R3_explore/capacity/RESULT.md) |
| other-fields-3: the same with three model families, borrowed from satellite measurement | Two channels hit by the same disturbance can cancel it | **Rejected.** 0.7% [-0.4, 1.7] against the average of those three models, bar 6% | [capacity](../experiments/R3_explore/capacity/RESULT.md) |
| error-model-2: push the average away from a typical distance, more where models disagree | Unsure models fall back to typical distances | **Rejected.** 0.6% [-3.0, 3.6], bar 5% | [deshrink check](../experiments/R3_explore/deshrink/CHECK.md) |
| contrarian-1: undo the pull toward the training distances, in another form | New data have other distances than the training data | **Rejected** (the form without training). -1.1% [-6.4, 3.2], bar 4% | [deshrink check](../experiments/R3_explore/deshrink/CHECK.md) |
| driver-16: stretch the average outward, per scene type | Averaged forecasts are often too cautious | **Rejected.** -2.7% [-8.7, 1.5], bar 3% | [deshrink check](../experiments/R3_explore/deshrink/CHECK.md) |
| weak-supervision-3: one correction curve for near scenes | Near scenes looked too far in several sets | **Rejected.** It helped ARKitScenes by about 30%, but gave -5.8% [-20.8, 5.1] on six other sets (a later test by the checker, exploratory) | [deshrink check](../experiments/R3_explore/deshrink/CHECK.md) |
| error-model-4: set model weights without truth, from how models differ | The best model changes from set to set | **Rejected.** -1.9% [-4.3, 0.7], bar 4%. Weights fitted with truth would gain 11.4% [6.0, 16.4], so room exists | [local-weights check](../experiments/R3_explore/local-weights/CHECK.md) |
| error-model-3: honest error bars for new data | Even without less error, known uncertainty is useful | **Rejected.** Coverage was fine (90.6%), but the bars were 8% wider than a constant width | [intervals](../experiments/R3_explore/intervals/RESULT.md) |
| other-fields-4: make look-alike image patches agree on size (known camera) | Links between unrelated scenes might cancel different biases | **Rejected.** -0.1% [-2.0, 1.7], bar 5%. Tested with simple hand-made features, not the planned ones | [levelling check](../experiments/R3_explore/levelling/CHECK.md) |
| driver-15: shift predictions slightly to suit the relative depth score | Theory says the best answer for that score is a little nearer | **Rejected.** 0.5% [-1.9, 3.4] in relative depth error, bar 1.5%. This is the checker's corrected form; the first form was wrong | [per-pixel check](../experiments/R3_explore/per-pixel-size/CHECK.md) |

#### Ideas about the camera and its focal length

| Idea | Why it was tried | Outcome | Evidence |
|---|---|---|---|
| camera-2: weight models by how well the photo reveals the focal length | Some photos, such as a flat wall, hide it | **Rejected.** -14.9% [-18.9, -10.9], bar 5% | [observability check](../experiments/R3_explore/observability/CHECK.md) |
| driver-11: a steadier way to solve for the focal length | MoGe-2 is far off on KITTI only when the camera is unknown | **Rejected.** -0.1% [-7.8, 5.0] on MetricAnything, bar 5% | [observability check](../experiments/R3_explore/observability/CHECK.md) |
| camera-3: measure how far depth should move with the focal length | Models may react too much or too little | **Rejected.** 1.7% [1.1, 2.3], bar 3% | [focal-gain check](../experiments/R3_explore/focal-gain/CHECK.md) |
| driver-5: apply only part of a camera correction (known camera) | Size and camera errors partly cancel | **Rejected.** The full correction does better by 1.4% [0.3, 2.5]. Its written rule had not rejected it; the checker overruled the rule | [focal-gain check](../experiments/R3_explore/focal-gain/CHECK.md) |
| camera-1: average the focal length over photos of one camera (part; uses truth) | One camera has one lens | **Rejected** for this half. 4.8% [-0.6, 9.6], bar 5%, so a near miss. The training half was not tested | [same-camera check](../experiments/R3_explore/same-camera/CHECK.md) |
| test-time-1: read the focal length where the shapes of two models agree | A wrong focal length bends the shape | **Rejected** on the tuning half. Focal error .049, limit .04, even with true depth as the second shape | [shift-crossing check](../experiments/R3_explore/shift-crossing/CHECK.md) |
| physics-2: focal length from right angles in the scene | Walls and floors meet at 90 degrees | **Rejected.** -2.5% [-3.6, -1.5] | [right-angle check](../experiments/R3_explore/right-angle/CHECK.md) |
| architecture-2: focal length from predicted surface directions | MoGe-2 can also predict which way surfaces face | **Rejected.** -12.3% [-19.6, -5.4] against MoGe-2 | [normal-head check](../experiments/R3_explore/normal-head/CHECK.md) |
| driver-6: predict metres per pixel instead of depth | Zoom would no longer matter | **Inconclusive.** Its rule was met, but only through ordinary use of a known focal length. From the photo alone no gain is possible by arithmetic. Training on this target was not tested | [per-pixel check](../experiments/R3_explore/per-pixel-size/CHECK.md) |
| contrarian-3: the error is a constant per camera (part) | Seven benchmarks hold only about seven cameras | **Inconclusive.** One constant per set gave 1.4% [-15.0, 11.1]. A real test needs virtual cameras | [same-camera check](../experiments/R3_explore/same-camera/CHECK.md) |
| architecture-1: an extra network part trained with known focal length (part; uses truth) | MoGe-2's focal guess is too short on average | **Inconclusive.** A perfect focal length would gain 19.9% [7.9, 30.3] over MoGe-2, not clearly over the ensemble. The network part was never built | [relief check](../experiments/R3_explore/relief/CHECK.md) |
| architecture-3: stretch depth instead of shifting it when the focal length is known | The usual step can harm the shape | **Test invalid.** The data for its written rule were not at hand. It would mend shape, not size | [focal-gain check](../experiments/R3_explore/focal-gain/CHECK.md) |
| distillation-2: teacher models see the true focal length, the student does not (part; uses truth) | The true focal length helped on the exposed sets | **Passed as a ceiling, then dropped.** 10.3% [6.8, 13.7] if half the focal error vanished; 5.7% [3.3, 8.5] once a constant shift is removed (exploratory). It shows what a better focal length is worth, not that a photo-only model can get it | [privileged-focal check](../experiments/R3_explore/privileged-focal/CHECK.md) |

#### Ideas that use other evidence of size

| Idea | Why it was tried | Outcome | Evidence |
|---|---|---|---|
| physics-1: size from shape alone, with the photo withheld (part) | Built spaces have typical heights | **Rejected.** -8.1% [-14.9, -1.8]. The checker corrected a fault first; the original version gave -3.3% [-6.5, -1.0]. A trained shape network was not tested | [shape-only check](../experiments/R3_explore/shape-only/CHECK.md) |
| distillation-1: the phone's autofocus distance as a label (part, simulated) | It is a real distance, independent of any depth model | **Inconclusive.** 4.2% [-39, 33] and 3.5% [1.2, 5.6] in the two directions, bar 8%. Perfect labels would have failed the rule too. No real photo data were read | [rangefinder check](../experiments/R3_explore/rangefinder/CHECK.md) |
| weak-supervision-1: focus distance as a label (part, simulated; known camera) | Some cameras store this distance in the file | **Inconclusive.** Spread .0796, limit .08. The result flips when the measuring window changes | [rangefinder check](../experiments/R3_explore/rangefinder/CHECK.md) |

#### Ideas that change the photo and look at the response

These six ideas shared one run on a graphics processor, called the GPU sweep. The judging half had 190 images from 24 scenes. The last idea in the table (test-time-3) was judged only on the 140 images from ETH3D and ARKitScenes, 14 scenes.

| Idea | Why it was tried | Outcome |
|---|---|---|
| shared-bias-3: average over eight kinds of image processing | Models may recognise the data set by its processing, not by its content | **Rejected.** -23.5% [-29.7, -17.9], bar 3% |
| driver-9: choose the steadiest zoom | Inconsistent answers may mark unfamiliar cameras | **Rejected.** -8.7% [-18.6, 0.1], bar 5%. It had gained 17.0% [4.5, 27.0] on the tuning half. Over all 50 scenes it is 6.7% [-4.4, 16.6] (exploratory), so the size of the effect is not settled |
| driver-10: average over small crops and a mirror image (part) | Small framing changes had moved MoGe-2 | **Rejected.** 0.7% [-0.7, 2.1], bar 3%. Masking was not tested |
| driver-12: weight models by their own steadiness | Different models fail on different photos | **Rejected.** -18.0% [-43.4, 10.2], bar 4%. One scene causes this; without it 1.3% [-7.7, 11.3] (exploratory) |
| error-model-5: extrapolate over image resolution | Less information should mean more pull to the typical | **Rejected.** MoGe-2 -1.1% [-7.2, 5.1]; MetricAnything -8.9% [-13.1, -5.3], each against itself; bar 5% in both |
| test-time-3: correct by the response to top and bottom crops (known camera) | Such crops are published to move MoGe-2's size by 15.7% | **Rejected.** Against a constant correction: MoGe-2 -4.2% [-6.5, -1.8], UniDepthV2 -6.2% [-9.2, -2.4]; bar 5% in both |

Evidence for all six: [sweep result](../experiments/R3_explore/gpu-sweep/RESULT.md), [check A](../experiments/R3_explore/gpu-sweep/CHECK_A.md), [check B](../experiments/R3_explore/gpu-sweep/CHECK_B.md). Two intervals are printed in the [final report, section 7.2](FINAL_REPORT.md).

#### The 18 ideas that round 3 did not test

None of these is a negative result of round 3. The [round 3 rules](../experiments/R3_explore/README.md) give one general reason: the idea needed a graphics processor, or training or new data. A more specific reason is named where one is recorded.

| Idea | Recorded reason | What happened later |
|---|---|---|
| driver-3: an inserted object as a ruler | Needed a graphics processor | Taken up in round 4 as source B1; stopped |
| driver-13: ask a language model which photo is farther | Needed a graphics processor | Taken up in round 4 as source B2; stopped |
| shared-bias-2: learn the shared bias from videos that move nearer and farther | Needed a graphics processor | Not tested. A later note estimates a ceiling of about 2.5% and suggests closing it on paper ([X10 ideas](../context/driver/X10_fresh_ideas.md)) |
| test-time-2: tune the model per photo against a range of cameras | Needed a graphics processor | Not tested |
| distillation-3: one size for the same product across data sets | Training or new data | Not tested |
| weak-supervision-2: crowds and walking rhythm as rulers in video | Training or new data | Held ([X2 ideas](../context/driver/X2_ideas.md)) |
| physics-3: read size from tiles and bricks | Training or new data | Picked up as test K18, which was **stopped, not finished**; nothing was scored ([note](../experiments/STOPPED_2026-12-23.md)) |
| other-fields-1: take size from frames with evidence, train on frames without | Training or new data | Not tested |
| other-fields-2: train the corrector only on families it has not seen | Training or new data | Not tested |
| contrarian-2: check the size labels of computer-made worlds | Training or new data | Picked up as X2.6 in the exploration track; no test result recorded |
| driver-1: experts that each see one kind of size cue | Training. The driver downgraded it after physics-1 and Block D failed ([directive](../context/driver/R3_directive.md)) | One part, size from sharp pixels, was tested as K6 and rejected ([result](../experiments/X1/K6/RESULT.md)) |
| driver-2: wide captures cut into many virtual cameras | Training | Became Block C2, which did not run |
| driver-4: tabletop scenes rendered at true size | Training. To be done only if C1 passed ([directive](../context/driver/R3_directive.md)) | Not tested; C1 failed |
| driver-7: measured focal lengths as labels, only where reliable | Training or new data | Not tested |
| driver-8: metres from a phone's motion sensors | New data, and probably licence decisions ([directive](../context/driver/R3_directive.md)) | Picked up as X1.12; its test K8 waits for the owner ([DECISIONS.md](../DECISIONS.md), D20) |
| driver-14: many places against many frames per place | Needed a working Block D, which failed ([Block D](../experiments/R2/D_RESULT.md)) | Not tested. A similar question (more places or more photos) was planned later as K24, but its training runs were never made ([note](../experiments/STOPPED_2026-12-23.md)) |
| driver-17: lens blur with a rough idea of the aperture | The natural test set was reserved for Gate 1 | Tested later as K7 with the aperture known, and rejected ([result](../experiments/X1/K7/RESULT.md)) |
| driver-18: an imagined second view | The driver called it probably circular and wanted it rejected on paper unless a suitable model exists ([ideas](../context/driver/R3_ideas_driver.md)) | Not tested |

#### Cautions about round 3

- **Many looks.** The log holds 279 looks at the judging half, 147 of them by checkers. One lone pass there would mean little ([final report, section 7.1](FINAL_REPORT.md)).
- **Plans.** For four tests no plan file was frozen, and for three it was written after the tuning run ([final report, section 7.2](FINAL_REPORT.md)). For the sweep, the checker could not show from file times that the rules came before the tuning numbers ([check A](../experiments/R3_explore/gpu-sweep/CHECK_A.md)).
- **A known fault.** A shared map reader is half a cell off. It makes models look .014 to .016 too far on Argoverse 2 and about .005 on ETH3D. Rows that use our own depth maps were not scored again ([final report, section 10](FINAL_REPORT.md)).
- **Few scenes.** Some data families have only two judging scenes.

### 4.6 Round 4: the final round with an end rule

The [round 4 protocol](../experiments/R4_final/PROTOCOL.md) fixed the end in advance: if no source in Block B passes and Block C gives no passing candidate, the search for a new photo-only method stops.

#### Block A, narrow lenses (exposed, known camera): claim REJECTED

- **Question.** Do models place scenes too far when the lens is narrow, even with the true focal length given? This might have explained RELLIS-3D in Gate 1.
- **Test.** 709 exposed images were cropped to half the view angle. The rule asked for a shift of at least .10, and two further signs, in at least 4 of 5 models.
- **Result.** The shift was only .019 to .075, and 0 of 5 models passed.
- **Correction.** The first version said .018. UniDepthV2 had returned broken maps for 108 crops. They were run again, and the verdict did not change.
- **What stays open.** The large error on RELLIS-3D remains unexplained. The rival explanation was not supported either.

Evidence: [plan](../experiments/R4_final/A_lens/PLAN.md), [result with correction](../experiments/R4_final/A_lens/RESULT.md). The other half of Block A was the GPU sweep, reported in 4.5.

#### Block B, three new sources of size (exposed): all STOPPED at the first check

The question was whether another kind of AI model can read size from the photo with mistakes that differ from the ensemble's. The first check used 100 images from ten data families. A source was stopped if its errors were spread more than 1.5 times as wide as the ensemble's, if they correlated with them above .3, or if it covered too few images.

| Source | Images covered | Spread (limit 1.5) | Correlation (limit .3) | Stopped by |
|---|---:|---:|---:|---|
| B1: a person or door inserted by an image editor | 55% | 1.39 [.98, 1.88] | **.63** [.45, .75] | Correlation |
| B2: a language model compares photos (Molmo3-4B) | 98% | **3.34** [2.55, 4.99] | .19 [-.09, .40] | Spread |
| B2, second model (Qwen3.5-9B, reported only) | 100% | **3.85** | .19 | Spread |
| B3: real objects with known size ranges | 32% | **1.82** [1.50, 2.42] | **.79** [.57, .89] | Both |

- Three checkers tried to overturn the stops and could not.
- B1 and B3 were repaired after their first pictures had been seen, so this was not a fresh test of the repairs. They stopped all the same, as did their earlier versions.
- The second check was never run, so its judging images stay unscored for these sources.
- **Allowed conclusion:** these three sources, as built, do not improve this ensemble. **Not allowed:** "nothing in a photo can".
- B1 is a published idea and was tested for its information only. B3 was a known reference, not one of the 51 ideas.

Evidence: [B_sources/RESULT.md](../experiments/R4_final/B_sources/RESULT.md).

#### Block C1, a larger retrained size branch (exposed): FAILED

C1 repeats the idea of Block D properly: seven data families instead of two, 41,068 views before 2,538 were dropped by a quality rule, a lower learning rate, and stopping by the error on held-out places. Setting (b) won among three on the stopping sites, and the [winner](../experiments/R4_final/C1/WINNER.md) was written down before scoring. It was run with three seeds.

| All three had to hold | Result | Holds? |
|---|---|---|
| Better than MoGe-2 on held-out sites in at least 5 of 6 training families | 5 of 6; Hypersim is worse | Yes |
| At least 8% less error than MoGe-2 on the seven sets, interval above 0 | 11.1% [7.3, 14.9], from .141 to .126 | Yes |
| Better than MoGe-2 plus one constant, interval above 0, for both versions of the constant | 3.8% [-1.3, 8.4] and 3.3% [-2.0, 8.1] | **No** |

"One constant" moves every MoGe-2 prediction farther by the same factor, about 4%. That alone gains 7.6% on the seven sets.

- **The gain is concentrated.** Most of it comes from KITTI (+41.6% [31.9, 51.0]). Without KITTI the gain is 3.4% [-0.9, 7.4]. NYUv2 got worse (-21.7% [-30.9, -12.8]).
- **What it learned.** For single photos, its corrections followed the needed ones on held-out places at home (slope .48; 1 would be right) but hardly on the benchmarks (.11). This audit is an explanation only.
- **A later explanatory test (K23, exploration track)** found that C1 keeps 28% of MoGe-2's error on places it trained on, and 69% on held-out places of the same families ([DECISIONS.md](../DECISIONS.md), D78).
- **The third condition decided the verdict.** It was added in Amendment 4, before any deciding score was read. Under the earlier rule of Amendment 1, C1 would have passed.
- **Leaks.** Some training and held-out places share posters (ARKitScenes) or streets (Argoverse 2). Without them the count is still 5 of 6, but ARKitScenes gains only 1.9% [-11.3, 13.3].
- **Reported only.** The ensemble plus C1 was 3.2% [0.7, 5.8] better than the ensemble. This is a hint on exposed photos, below the 5% mark for a candidate.
- **Checks.** A second agent counted again with its own code and also got FAIL. Two of the three runs were recomputed on 120 photos and matched.
- **Not proven:** that C1 learned nothing. The gain over the constant could still be as large as about 8%.

Evidence: [C1/RESULT.md](../experiments/R4_final/C1/RESULT.md), [final report, section 6.8](FINAL_REPORT.md), [driver's rulings](../context/driver/R4_rulings.md), [driver's written prediction](../experiments/R4_final/C1/PREDICTION_driver.md).

#### Block C2, training with virtual cameras: NOT RUN

C2 would have repeated C1's training with half of the samples cut as if the camera had been turned and zoomed. It was allowed only if C1 passed. No full set of views was made and no C2 model was trained, so there is **no result, neither good nor bad**. The code passes its self test and is kept. The secondary question of many places against many frames, an optional extra to C2, has no recorded result in this round. Evidence: [C2_VIEWS.md](../experiments/R4_final/C2_VIEWS.md).

#### The end rule

No source and no trained model passed, so the registered search stopped as a negative and diagnostic study (decision D33 in [DECISIONS.md](../DECISIONS.md)). The owner had meanwhile reopened the search for ideas as a separate track (D15). That track cannot change any verdict in this section.

### 4.7 What the rounds taught

1. **Part of the size error is not forced by the photo.** Averaging removes some of it, and this held on three fresh families against the model fixed in advance. It is a known technique, and the lead over the best single model there is not established.
2. **Models share mistakes that averaging cannot remove.** More versions of the same photo share them too, and often more views of the same room, though not on ETH3D.
3. **Reshuffling existing predictions looks used up.** For several ideas, even settings fitted on the scored data itself gained only a few percent. One exception shows that room exists: model weights fitted with true depth from the same data set would gain 11.4% [6.0, 16.4]. No way without truth was found.
4. **The focal length is the largest piece that could be named.** On the exposed video and ETH3D sets the true value cuts the ensemble's error by 11 to 25%. Every tested way to read it out of the models' own depth maps failed. On RELLIS-3D the true value hurt, and this is still unexplained.
5. **New sources were too noisy or too similar.** Photo comparisons were too noisy. Rulers measured through the ensemble mostly repeated its mistakes.
6. **Training taught familiar places better than size in general.** Block D fitted its 849 places and lost elsewhere on average. C1 no longer lost on average, but most of what it carried over was a shift for each data set as a whole.
7. **One constant is a strong opponent.** Moving MoGe-2 about 4% farther gave about two thirds of C1's gain. Any trained method should be compared with such a constant.
8. **A good tuning result can vanish.** Choosing the steadiest zoom gained 17.0% on one half of the scenes and lost 8.7% on the other.
9. **Small gains cannot be confirmed with the data that were available.** Confirming a 5% gain needs about 71 to 502 independent sites under assumed spreads. The spreads actually measured would need 300 to 2,983 ([power.json](../experiments/R4_final/power.json)).

The reasoning behind these points is in the [final report, sections 8 to 10](FINAL_REPORT.md). It also names what would overturn them, for example a photo-only source that passes both Block B limits on new sites.

---

## 5. The exploration track, part 1: directions X1 to X3

On 2026-12-23 the owner reopened the search for ideas as a separate track (decision D15 in [DECISIONS.md](../DECISIONS.md)). It ran beside the registered round and could not change that round's rules or verdicts. A "research driver" (a separate planning agent) wrote ideas in numbered batches; the lead decided what was built. This part covers the first three batches: **X1** ([text](../context/driver/X1_ideas.md)), **X2** ([text](../context/driver/X2_ideas.md)) and **X3** ([text](../context/driver/X3_ideas.md)). They hold 54 ideas and the kill tests K1 to K36. Eleven ideas were rejected on paper before any test. All dates below are 2026-12-23.

**How the track works.** Training a depth model costs many GPU hours, so each idea first had to survive a *kill test*: the cheapest experiment that could show the idea is hopeless. Only survivors could get a *prototype* (a short training run), and only a good prototype a full run. Pass and kill marks were written and committed before any score. From D23 on, each test specification was first attacked by an independent agent on made-up data, then amended, built, reviewed and committed. Each test was **read once**: there is no second try with a changed rule.

**What the verdicts mean.** A *PASS* only buys the next stage; it is not a claim about accuracy. A *KILL* closes the idea in the form that was tested. *Not read* means the test could not measure its question, *not resolved* or *between* means the answer fell between the marks, and *stopped, not finished* means nobody looked at a result. None of these last three is a negative result. The data were almost always *exposed*, that is, photos already used earlier in the project, so they serve for screening only. Any claim would need fresh data.

**What came of it.** Eleven readings were taken in this part. One passed, by the smallest possible margin (K2). Five were kills (K4, K6, K7, K13, K25). Two were not read (K3, K22), one ended between its marks (K5), one was a four-part diagnosis (K23) and one was not resolved (K24, part 0). K1 was closed as not valid. **No prototype from X1, X2 or X3 was ever trained.** At 15:56 the owner narrowed the search to one new idea, and the open work was stopped, not finished (D92, [list of stopped work](../experiments/STOPPED_2026-12-23.md)).

**Words used below**

| Term | Meaning |
|---|---|
| e, size error | e = ln(predicted depth / true depth), median per photo. "Error" means the mean of \|e\|, on raw predictions, with the camera unknown to the model, unless said otherwise |
| Scale, or S | The one number that turns a relative depth map into metres |
| MoGe-2 | The public model that most ideas start from |
| The ensemble | The project's fixed average of four public models: MetricAnything, FoundationGeo, UniDepthV2 and UniK3D |
| C1 | The project's own retraining of MoGe-2's size branch, in three runs called b0, b1 and b2. It failed its gate (D33) |
| Dev half | 330 exposed benchmark photos from 198 places in ten data sets, used for screening. The other half, the "judge half", stayed closed |
| Stop sites | Held-out places of C1's own training data sets |
| Family | One data set, or a group of closely related ones |
| Spread | Standard deviation of the errors |
| [a, b] | 95% interval |

**Marks for the later stages.** The prototype mark was tightened before any prototype existed (box in [X3_ideas.md](../context/driver/X3_ideas.md), D26). The new mark, P2s, needs two seeds, a mean gain of at least 5% over the best of MoGe-2, C1 and a short control run, and the same gain after each side is given its own best constant. The reason was a [simulation on made-up data](../experiments/X3_mark_simulation.py): a useless constant shift passed the old mark in 32% of draws and P2s in 0%. The full-run mark, F, needs three seeds and at least 5% lower error than the ensemble when the new model joins it.

### 5.1 X1: patch swapping, new sources of metres, other network designs

**The theme's question.** A photo shows only pixels, and a small near scene can look exactly like a large far one. Where, then, can a metre come from? Batch X1 began with the owner's own idea, *adversarial patch swapping*: put pieces of one measured photo into another, work out how depth should change, and train on the gap. It added sixteen more: things of known size, phone motion sensors, lens blur, and networks that read size in a different way. Source for all entries: [X1_ideas.md](../context/driver/X1_ideas.md).

#### Kill tests of X1

| Test | Plain name | Idea | Outcome |
|---|---|---|---|
| K1 | Do models fail consistently on valid patch swaps? | X1.1, X1.2, X1.3, X1.7 | **Not valid**, not scored |
| K2 | How much do models trust the size of an object? | X1.4, X1.6 | **PASS**, smallest margin allowed |
| K3 | Is the shared error an error of the DINO image encoder? | X1.9 | **Not read** |
| K4 | Can a memory of measured patches tell size? | X1.10 | **KILL** |
| K5 | Can size be learned without the data set's own offset? | X1.11 | **Between**, no support |
| K6 | Do sharp pixels carry size? | X1.14 | **KILL** for stored frames |
| K7 | Does lens blur give scale if all else is known? | X1.15 | **KILL** |
| K8 | Are phone motion-sensor metres good? | X1.12 | Not run; waits for the owner (D20) |
| K9 | The same for robot video | X1.13 | Not run; waits for the owner (D20) |

**K1, valid patch swaps (the owner's idea).** The test needed square tiles whose depth agrees with the host photo along the border while the inside differs by at least 15%. The pilot on 40 host photos and two tile sizes found **0 of 80** cases; 60% were needed. Loosening the border limit once from .05 to .08 did not help. Surfaces are continuous, so if the outline agrees, the inside is almost always the same wall or floor. The lead closed the test before any score. This is *not* a kill of the owner's idea: whether models fail on valid swaps was not answered. It does show that border-matched square tiles are no source of training signal. The follow-up uses whole objects cut along their real edges (tests K41 and K1b, in part 2). Evidence: [result](../experiments/X1/K1/RESULT.md), [ruling 2](../experiments/X1/K1/RULING_2.md).

**K2, trust in object size.** An object of known size was enlarged inside a photo. A model that reads metres from objects should then bring the whole scene nearer. The response was compared with the weight that the object deserves in theory. Data: 256 pasted pairs, and 38 objects enlarged in their own photo, all from training data sets; five models.

- *Firm finding:* an object pasted into another photo moves the scene by only 3 to 10% of the deserved weight, in all five models.
- *Weak finding:* in the object's own photo the models use 17 to 74% of that weight. This arm has only 38 objects, and it subtracts a scrambled control that keeps the object's outline at the wrong size. If the outline counts as size evidence, this arm does not show that size is used too little: without the subtraction the share is .80 to 1.08 in four of the five models (depth divided by predicted focal length).
- *Verdict:* PASS ("size is used too little"). Three of five models were low in all four places, and three were needed. The third, UniDepthV2, was under its limit by .2 standard errors. Three or more models stay low in 62% of redraws.
- *Limits:* the right-sized paste did not lower the error overall. It may not be said that "models ignore object size" or that more use of size would help.

The PASS allowed idea X1.4 to go on, but it was not started, because the owner's decision on the whole search was open (D89), and then it was stopped (D92). Three extra lines, fixed before the score and carrying no mark, left X1.6 open. Evidence: [result](../experiments/X1/K2/RESULT.md), [lead's note](../experiments/X1/K2/LEAD_NOTE.md), [extra lines](../experiments/X1/K2/EXTRA_SLOPE.md).

**K3, is it the DINO encoder?** MoGe-2 and the ensemble's models all start from the DINO family of image encoders. If that causes their common mistakes, an encoder from outside the family should share fewer. The test put the same small readout on frozen encoders and scored it on the dev half. The control on DINOv2 had to have a spread of at most .20 within data sets; it had **.246 [.211, .258]**. So the test is **not read**.

For the record only, the correlation with the ensemble's error fell by .178 [-.012, .298] with SigLIP 2 (learned from captions) and by .127 [-.082, .276] with V-JEPA 2 (learned from video), both against the DINOv2 control. Both intervals include zero. X1.9 was parked, and "use another encoder" stays open. K22 in section 5.2 was the agreed second look. Evidence: [result](../experiments/X1/K3/RESULT.md).

**K4, a memory of measured patches.** Each patch of a dev-half photo was looked up among patches with measured metres, and the closest ones voted on size. The votes spread **2.02 times [1.59, 2.65]** as widely as the ensemble's errors with DINOv2 features, and 2.03 times [1.67, 2.64] with SigLIP 2. The limit was 1.5, so both are a **KILL**. The vote did beat shuffled labels and whole-photo lookup, so patches carry some size, but far too little. X1.10 is closed in this form. K4 has no folder of its own; it is reported with K3. Evidence: [result](../experiments/X1/K3/RESULT.md).

**K5, size without the data set's offset.** Earlier training had learned "photos that look like data set X are this large". K5 asked if a linear readout of frozen MoGe-2 features carries over to an unseen data set better once each data set's average is removed. It used 16,455 training photos, with each of seven families left out in turn. There was **no gain in 7 of 7** families; every use of the features made the error worse than switching them off. The kill also needed C1's audit slope to be .10 or lower. It came out at **.114**, so the registered verdict is **between**, which counts as no support. On the dev half a single constant lowered the error by 8.8% [6.2, 11.4] against MoGe-2, but that is a plain shift, not learned size. The lead gave X1.11 no prototype for now (D38). Evidence: [result](../experiments/X1/K5/RESULT.md).

**K6, sharp pixels.** A small network saw one window of a photo, either sharp or first shrunk to the size our model sees. Sharp pixels cut the spread of its size votes by **.9% [-.9, 3.2]** on 197 dev-half photos. PASS needed 10%, and below 5% was a **KILL**. At home, on held-out training places, the gain was 2.3% [.6, 4.2]. The verdict covers stored frames up to 1,024 pixels only; full-size originals were not tested. X1.14 is closed for stored frames (D37). Evidence: [result](../experiments/X1/K6/RESULT.md).

**K7, lens blur.** Blur grows with the width of the lens opening in millimetres, so it carries metres. The test gave the method every advantage: true lens opening, true focal length and a second, sharp photo. On 23 exposed ZEDD scenes, 18 of them usable, the log scale spread by **.252 [.149, .328]**; the limit was .20, so **KILL**. The interval includes .20, so this is a kill by the fixed rule and not proof. With the laser's shape in place of the ensemble's, the same edges gave .088. Blur does carry scale, and the predicted shape is the weak part. The blur's mean error was no better than the ensemble's on the same scenes (.231 against .201). X1.15 is closed, and the driver marked down other ideas that lean on the predicted shape. Evidence: [result](../experiments/X1/K7/RESULT.md).

#### Every idea of X1

"Parked in batch 5" means the driver rated the chance of passing mark F below 1% and gave the reason shown ([X5_ideas.md](../context/driver/X5_ideas.md), section 6). Everything without a verdict was stopped, not finished, at D92.

| ID | Idea in plain words | Why it might help | Status and reason |
|---|---|---|---|
| X1.1 | Swap tiles between measured photos, matched at the border (owner) | Breaks the link between a data set's look and its scale. Adds no new metres | Neither supported nor killed: K1 not valid. Continued as whole objects, X4.4 (part 2) |
| X1.2 | A learned "swapper", the GAN-like part (owner) | Finds swaps that the model gets wrong | Closed. It needed several passes first; after K1b "the swapper is closed" ([K1b](../experiments/X4/K1b/RESULT.md), D86) |
| X1.3 | Choose swaps by the model's own output (owner) | Would allow unlabelled photos | Closed on pilot evidence, not by a scored test. All 7 border matches it accepted really differed by .16 to .69 at the border ([ruling](../experiments/X1/K1/RULING_2.md)) |
| X1.4 | Many regional votes for size, trained with wrong-size objects (new design) | Makes the model use the sizes it can see | Allowed by K2's PASS, never started; **stopped, not finished** (D89, D92) |
| X1.5 | Swap image tokens inside the network, then swap back | Guards against the photo's overall look | Untested; waited for K1, then parked in batch 5 among the small ideas |
| X1.6 | Paste catalogue products with listed dimensions | Brings metres from outside depth sensors | Untested; needs the owner's yes on the licence (D20). K2's extra lines neither closed nor opened it |
| X1.7 | Paste a tile of known depth at test time as an "internal standard" | Reveals errors caused by the photo's context | Not scored in K1. Later **killed** in K1b: correlation .250 [.077, .395], needed .30 ([K1b](../experiments/X4/K1b/RESULT.md)) |
| X1.8 | Vary a pasted object's size until the model stops moving | - | **Rejected on paper:** it stops exactly at the model's old answer |
| X1.9 | A size branch on an encoder from outside the DINO family (new design) | It might make different mistakes | Open: K3 and K22 both not read; **stopped, not finished** |
| X1.10 | Memory of measured region sizes (new design) | New places could be added without retraining | **Killed** in this form by K4 |
| X1.11 | A throw-away offset per data set during training | Aims at the known failure of learned offsets | K5 between; no prototype (D38). Parked in batch 5: nothing left once offsets are out |
| X1.12 | Metres from phone motion sensors (Objectron videos) | True new metres, many countries, near range | Untested; K8 waits for the owner's licence decision (D20) |
| X1.13 | Metres from robot arms and stereo cameras (DROID) | Two independent rulers per scene | Untested; K9 waits for the owner (D20) |
| X1.14 | A branch that sees unshrunk detail (new design) | Material grain has a physical size | **Killed** for stored frames by K6. Originals of 3,000 pixels or more would be a new test |
| X1.15 | Lens blur with a typical lens opening | The opening is a length in millimetres | **Killed** by K7 |
| X1.16 | Room dimensions from home floor plans | Measured lengths in many homes | Untested; the source needs an application by the owner (D20) |
| X1.17 | Shadow edges or other angles as a ruler | - | **Rejected on paper:** angles carry no metre |

### 5.2 X2: new rulers in the world, and networks that hold scale differently

**The theme's question.** Batch X2 asked two things: which objects or recordings outside our data sets carry a trustworthy metre, and whether a network should compute scale in another way than MoGe-2, whose size head never sees the depth map it multiplies. It also corrected batch X1's tests and added K22. Source: [X2_ideas.md](../context/driver/X2_ideas.md).

#### Kill tests of X2

| Test | Plain name | Idea | Outcome |
|---|---|---|---|
| K10a | Does an unknown constant spoil a data set's value? | X2.1 | **Dropped on paper**, not counted as tested |
| K10b | Stereo phone photos (Holopix50k) | X2.1 | Not built; request to the owner withdrawn (D43) |
| K11 | Do street panoramas with GPS give true size? | X2.2 | **Stopped, not finished**, nothing scored |
| K12 | Survey photos with a scale stick | X2.3 | Not run; no specific reason recorded |
| K13 | Does a stop sign give a photo's size? | X2.4 | **KILL** |
| K14 | Do surface scans with a listed width teach size? | X2.5 | Not run |
| K15 | Are the metres of rendered worlds right? | X2.6 | Not run |
| K16 | Do networks that see their own answer in metres do better? | X2.8, X2.9 | **Closed untested**, not a kill (D74) |
| K17 | Windows cut in metres | X2.10 | Not run; was to follow K6 |
| K18 | Do tiles and bricks give the size? | X2.11 | **Stopped, not finished**, nothing scored |
| K19 | Two separate encoders, for size and focal length | X2.12 | Not run; parked behind K40 |
| K20 | Do swap twins carry a signal? | X2.13 | Never read; it rested on K1, which was not valid |
| K21 | Falling balls | X2.7 | Not run; the driver doubted the supply of video |
| K22 | K3's question again, on more places | X1.9 | **Not read**, for both encoders |

**K10a, one unknown constant.** The question was whether a set recorded with one fixed device helps even when the device's exact length is unknown. The independent judge showed on made-up data that the test could not read its own question: with one choice of baseline it passes by algebra, with the other it came out "not read" in 91% of made-up worlds. K5's verdict took its place. As K5 ended "between", X2.1 stayed open but gained no support, and its later replacements were parked or dropped (D43, part 2). Evidence: [amendment](../experiments/X2/K10a/AMENDMENT_1.md).

**K11, GPS panoramas.** The plan was to rebuild 360-degree street walks in 3D, take the metre from the GPS track, and check how steady and useful it is. The self test passed on made-up tracks. When work stopped, **37 of 60 foot tracks** were labelled and the bike tracks had not begun. No scale was printed and nothing was scored, so there is no verdict. The recorded reason is that K11 could only name a data source, with no prototype to follow without the owner. The script can resume where it stopped. Evidence: [rules](../experiments/X2/K11/AMENDMENT_1.md), [notes](../experiments/X2/K11/NOTES.md), [stopped list](../experiments/STOPPED_2026-12-23.md).

**K13, stop signs as rulers.** A US stop sign has a legal width. If size read from a sign agreed with the laser, freely licensed photos of such objects could serve as training labels. Part A, counting photos on Wikimedia Commons, was not run because that site's robots file forbids the queries (D60). Part B used 71 usable signs in Argoverse 2 training drives, with MoGe-2 given the true focal length.

- The sign's size error scattered by **.136** around the laser's (interval .09 to .18). PASS needed .08 or less, and above .12 was a **KILL**.
- The signs themselves were near their legal size, with 80.3% within the limit. The larger part of the scatter came from the depth map: its scale at one small object differs from its scale over the whole photo by .128.
- MoGe-2's own size error on these photos spreads by .096, so the label would be noisier than the error it should repair.
- The kill line was crossed in 70% of redraws, so the kill is not certain; the pass mark is missed either way.
- The data were exposed: MoGe-2 was trained on Argoverse 2. The result speaks for US stop signs only.

X2.4 is closed (D91). Evidence: [result](../experiments/X2/K13/RESULT.md), [lead's ruling](../experiments/X2/K13/LEAD_RULING.md), [amendment 1](../experiments/X2/K13/AMENDMENT_1.md), [amendment 2](../experiments/X2/K13/AMENDMENT_2.md), [independent check](../experiments/X2/K13/CHECK_AMENDMENT_2.md).

**K16, the metre loop and the unit-typed network.** The test compared small readouts that do and do not see lengths in metres. Its rules were attacked and amended, but it was put on hold behind another prototype, X5.2 (part 2). That prototype was never trained, because its own gate said stop (D64). The later ruling closed K16 "untested, not a KILL" (D74). Evidence: [amendment](../experiments/X2/K16/AMENDMENT_1.md).

**K18, tiles and bricks.** Building materials come in standard sizes, so a repeating pattern could pin down scale to about 2%. Only the first step was done. Two readers looked for repeating patterns in the 330 dev-half photos and found them in a weighted share of **.344**; below .12 the test would have stopped. This says how often patterns are visible, and nothing about whether they give the right size. The script was unfinished and unreviewed when the work stopped, and nothing was scored. Evidence: [step 0](../experiments/X2/K18/STEP0.md), [rules](../experiments/X2/K18/AMENDMENT_1.md), [notes](../experiments/X2/K18/NOTES.md), [stopped list](../experiments/STOPPED_2026-12-23.md).

**K22, other encoders again.** This repeated K3's question on 1,258 places that the small readouts had not seen. The places were new, but the families were ones the readouts trained on. Again the DINOv2 control was too noisy: its spread was **.349** on MetricScenes and **.328** on PanoInfinigen, against a limit of .20. So the result is **not read** for both encoders. For the record, the error shared with the ensemble dropped by .058 to .160 with SigLIP 2 and by -.033 to .072 with V-JEPA 2 on MetricScenes, against DINOv2; a pass needed .20. Had it been readable, neither encoder would have passed and neither would have been killed. The recorded advice is that a third try with small readouts would fail at the same limit. X1.9 stays parked and must be described as "not measured", never as "other encoders do not help". The owner's rule sent an unread result back to them with one recommendation, which was to end the search for accuracy methods (D88). They answered by choosing one new idea instead (D92). Evidence: [result](../experiments/X2/K22/RESULT.md), [rules](../experiments/X2/K22/AMENDMENT_1.md), [review](../experiments/X2/K22/REVIEW.md), [lead's note](../experiments/X2/K22/LEAD_NOTE.md).

#### Every idea of X2

| ID | Idea in plain words | Why it might help | Status and reason |
|---|---|---|---|
| X2.1 | Data from one fixed device: metres up to one unknown constant | Opens many sets that were useless before | Parked, no blind test left (D43) |
| X2.2 | 360-degree street walks with GPS metres | Many new outdoor places | K11 **stopped, not finished**. The driver had already ruled out a prototype in batch 5: gains on street scenes alone cannot reach mark F |
| X2.3 | Building-survey photos with a scale stick, as *test* data | Known size in ordinary photos | Untested; K12 never run, no specific reason recorded |
| X2.4 | Objects with a legal size, in photos that record their focal length | Exact standards, many cameras | **Closed** by K13's KILL (D91) |
| X2.5 | Scanned surfaces with a listed width | Teaches metres across a texture | Untested; parked in batch 5 among the small ideas |
| X2.6 | Check the metre of rendered training worlds | Four of C1's seven families are rendered | Untested; parked in batch 5 among the small ideas |
| X2.7 | Gravity: a flying ball gives metres per pixel | A known physical constant | Untested; supply of suitable video doubted |
| X2.8 | The network sees its own answer in metres and corrects it (new design) | It could notice "this chair is too big" | Closed untested with K16 (D74) |
| X2.9 | A network that treats lengths and unit-free features apart (new design) | Every metre sits in a readable table | Closed untested with K16 (D74) |
| X2.10 | Image windows cut in metres instead of pixels (new design) | A near and a far chair become the same input | Untested; was to follow K6; parked in batch 5 |
| X2.11 | The "vernier": repeated parts give a comb of likely scales (new design) | About 2% precision where it works | K18 **stopped, not finished** |
| X2.12 | One encoder for size, another for focal length (new design) | Focal length can be learned from far more photos | Open. The related test K40 (part 2) did not close it, but the driver found the method already published ([X4_ideas.md](../context/driver/X4_ideas.md)). K19 never run |
| X2.13 | Swap twins: train on the *change* between two pictures of one host | Seams and data set offsets cancel | Untested; lost its free test K20. Parked in batch 5: nothing left once offsets are out |
| X2.14 | Distance from sound delay | - | **Rejected on paper:** helps only far away |
| X2.15 | Haze with weather-station visibility | - | **Rejected on paper:** useful only over kilometres |
| X2.16 | Rain and snow streaks | - | **Rejected on paper:** fall speed varies several-fold |
| X2.17 | Brightness of the camera flash | - | **Rejected on paper:** room light and surface colour are unknown |

### 5.3 X3: why training levels off, close range, and ideas from other fields

**The theme's question.** C1 stopped improving after about 500 training steps. Batch X3 asked why, and proposed cures for each possible cause. It also looked at close range (.1 to 3 m), where errors are largest, and borrowed ideas from astronomy, medicine, economics and map making. Source: [X3_ideas.md](../context/driver/X3_ideas.md).

#### Kill tests of X3

| Test | Plain name | Idea | Outcome |
|---|---|---|---|
| K23 | Autopsy of the plateau, four parts | X3.1 to X3.4 | Part A **reached its mark**; B, C and D **missed** |
| K24 | Do more places help? | X3.1 | Arms **never trained** (D83); free part 0 **not resolved** |
| K25 | Is an average of three training runs better? | X3.2 | **KILL** for both averages |
| K26 | Were hard photos wrongly dropped? | X3.4 | **Withdrawn on paper**, not a tested failure |
| K27 | A close-range family from many homes | X3.5 | Not run |
| K28 | Hands as a ruler | X3.6 | Not run |
| K29 | Near views in rendered rooms | X3.7 | Not run |
| K30 | Object swaps at close range | X3.8 | Not run |
| K31 | Photos with a printed ruler | X3.9 | Not run |
| K32 | House-front widths from open maps | X3.10 | Not run |
| K33 | Depth stored in phone photos | X3.11 | Not run; parked on K7's evidence |
| K34 | Two statistical fits against data set offsets | X3.12, X3.13 | Not run |
| K35 | Size votes from cut-out objects | X3.14 | Not run |
| K36 | A close-range screening panel | X3.15 | Not run |

**K23, why C1 stops improving.** This was a diagnosis on C1's stored runs. It used training places and 147 held-out places of the same training families, and no benchmark photo. Its pass marks were fixed beforehand.

| Part | Question | Mark | Result | Reading |
|---|---|---|---|---|
| A | Is C1 much better on photos it trained on? | R at most .80 | **.405 [.363, .458]** | Reached: too few places *or* repeated photos |
| B | Do chance differences between runs matter? | gain at least 8% | 1.3% [.9, 1.8] | Missed |
| C | Does mixing with the ensemble still help? | gain minus half of B's gain at least 5% | -17.6% [-30.0, -6.8]; the mixing alone gives -17.0% [-29.3, -6.4] | Missed; by its own rule this says nothing about a floor |
| D | Does the last readout step hold it back? | at least 5% | .34% [.08, .60] | Missed: "not shown" |

R compares C1's error relative to MoGe-2 on training places with the same ratio on held-out places. C1 kept 28% of MoGe-2's error on places it trained on and 69% on held-out ones. On 13 clean Hypersim rooms it was worse than MoGe-2 (.072 against .056). The lead summed it up as "C1 learned its training places, not size in general" (D78). Part A opened K24 and nothing else. It cannot show that more places would help, since most training photos were also seen many times. Evidence: [result](../experiments/X3/K23/RESULT.md), [rules](../experiments/X3/K23/AMENDMENT_1.md), [ruling 2](../experiments/X3/K23/RULING_2.md).

**K24, more places or more photos.** The designer estimated 8.9 GPU hours for the training arms and called them an explanation, not a way to a new method: at the pass line, about 4,950 new places would be needed, while the ready open sets held about 260 to 400. The owner decided that the arms would not be trained (D83). Only a free part on stored predictions was read. Its question had to be narrowed from "places or photos" to "video or photo", because most of these places are one video each.

The part covers one family only, the MetricScenes videos (791 photos, 155 places), and says nothing about other families or benchmarks. There, C1's error was **42.4% [30.5, 56.2]** larger on a photo it had not drawn than on the same photo in a run that had drawn it. The share of the whole gap that this explains was .57 [.38, 1.09]. So the verdict is **not resolved**: seeing the very photo matters, but how much of the gap it explains stays open. K24 is closed (D90). Evidence: [result](../experiments/X3/K24/RESULT_part0.md), [final rules](../experiments/X3/K24/PART0.md), [design that was not used](../experiments/X3/K24/DESIGN_DRAFT.md), [lead's note](../experiments/X3/K24/LEAD_NOTE_part0.md), [review](../experiments/X3/K24/REVIEW_part0.md).

**K25, averaged weights.** Averaging the trained weights of several runs sometimes helps on new data. Two averages were scored on the 330 dev-half photos.

| Average | Compared with | Raw gain | After each side's own constant | Needed |
|---|---|---|---|---|
| A: the three C1 runs | mean of the single runs | .4% [-.1, 1.0] | .9% [.4, 1.5] | both at least 3% |
| M: halfway between A and MoGe-2 | mean of the single runs | -5.3% [-9.5, -1.4] | -2.2% [-6.1, 1.6] | all four at least 3% |
| M | MoGe-2 | 9.4% [6.6, 12.3] | 3.0% [-1.1, 6.7] | (same) |

Any gain below 1% was a kill, so both are a **KILL**. The three runs differ too little for averaging to matter in this recipe. The result does not say that C1's training is useless. The test had weak power for M: a true gain of 5 to 6% passed in only 21 of 60 made-up worlds. X3.2 is closed. Evidence: [result](../experiments/X3/K25/RESULT.md), [rules](../experiments/X3/K25/AMENDMENT_1.md).

**K26, dropped hard photos.** Training had dropped photos on which MoGe-2 was extremely wrong. The judge found that K26 would have measured photos that were kept, so it could not answer its question. Giving the dropped rendered photos back would have changed only 1.4% of the training draws. K26 was withdrawn and X3.4 closed on paper: not shown useless, but not testable cheaply (D32). Evidence: [amendment](../experiments/X3/K26/AMENDMENT_1.md).

#### Every idea of X3

| ID | Idea in plain words | Why it might help | Status and reason |
|---|---|---|---|
| X3.1 | Many places, one photo each | Each new place is an independent tie between look and metres | Untested. K24's arms not trained; too few open real places ready ([design draft](../experiments/X3/K24/DESIGN_DRAFT.md)) |
| X3.2 | Average the weights of several runs, or go halfway back to MoGe-2 | Removes what single runs learned by chance | **Killed** by K25 |
| X3.3 | A readout that looks at the whole image (new design) | Size evidence sits in small regions | Not opened: K23 part D missed ("not shown") |
| X3.4 | Give back the hard photos | The largest errors carry most information | Closed on paper with K26 (D32) |
| X3.5 | A close-range training family from many homes | C1's mix has few near places | Untested; parked in batch 5: gains on near scenes alone cannot reach mark F. One source was later rejected (no camera data), the other refuses scripted downloads ([DATASET_CANDIDATES.md](../DATASET_CANDIDATES.md)) |
| X3.6 | The wearer's hands as a ruler, hidden from the student | Hands vary only about 6% between people (driver's figure) | Untested; training video is behind a sign-up; parked in batch 5 |
| X3.7 | Near views in rendered rooms | Exact metres at close range | Untested; parked in batch 5 for the same reason as X3.5 |
| X3.8 | Object swaps at close range (from the owner's idea) | True object sizes in hundreds of rooms | Untested; waited for K1 and K2; parked in batch 5 for the same reason as X3.5 |
| X3.9 | Photos with a printed ruler, ruler removed | Exact metres per pixel | Untested; rated weak (flat close-ups, few places); parked in batch 5 |
| X3.10 | House-front widths from open maps | A surveyed length in one photo | Untested; parked in batch 5: gains on street scenes alone cannot reach mark F |
| X3.11 | Depth maps stored inside phone photos | Each phone model is a fixed device | Parked on K7's evidence, because each photo has an unknown offset ([K10d ruling](../experiments/X4/K10d/AMENDMENT_1.md)) |
| X3.12 | Anchor regression (from economics) | Keeps only evidence that works alike in every data set | Untested; parked in batch 5 after K5: nothing left once offsets are out |
| X3.13 | Matched pairs from different data sets (from medicine) | The shared look cancels | Untested; parked for the same reason as X3.12 |
| X3.14 | A "what is it" stream that judges cut-out objects (new design) | It cannot use the photo's framing | Untested; waited for K2, K6 and a shape check, K13c (part 2) |
| X3.15 | A close-range *screening* panel (WildRGB-D) | Lets us see a 12% change instead of 58% | Untested; K36 never run, no specific reason recorded. Reserved for screening only (D26) |
| X3.16 | Eye height | - | **Rejected on paper:** perfect knowledge of it would cut the error by only 4.9% |
| X3.17 | Colour fringes of the lens | - | **Rejected on paper:** the lens is unknown and phones remove fringes |
| X3.18 | A census of region sizes | - | **Rejected on paper:** scenes look nearly alike at every scale |
| X3.19 | One expert per distance range | - | **Rejected on paper:** each expert would see even fewer places |
| X3.20 | Weight data sets by label noise | - | **Rejected on paper:** exact-label sets have no noise to weigh |

### 5.4 What this part opened, closed and left open

- **Closed by a scored test, in the form tested:** the patch memory (X1.10), sharp pixels in stored frames (X1.14), lens blur (X1.15), regulated-size objects (X2.4) and averaged weights (X3.2).
- **Left open because the measurement failed or never happened:** other image encoders (X1.9), GPS street walks (X2.2), tiles and bricks (X2.11), regional size votes (X1.4), and every idea marked untested above.
- **Waiting for the owner at the time of the stop:** licence or access decisions for Objectron (X1.12), DROID (X1.13), Amazon Berkeley Objects (X1.6) and the Zillow floor plans (X1.16).
- **Lessons used later.** One small object says little about the scale of a whole photo (K13), and the predicted shape is the weak part of a physical cue (K7). C1's gain is much larger on what it trained on than on new places (K23). Small readouts on frozen encoders are too noisy to compare encoders (K3, K22).

**Where the records disagree.** K16 is listed as "on hold" in [CURRENT_STATE.md](../CURRENT_STATE.md) and in D64; this report follows the later ruling D74, "closed untested". Ruling 2 on K1 says that no swap error was computed; the result file corrects this: per-picture errors for the pilot exist in a stored file, but no statistic on the scored arms was reported.

---

## 6. The exploration track, part 2: directions X4 to X10

This section covers the seven later batches of ideas, all written and judged on 2026-12-23. **None of them produced a method that works.** One prototype was specified in detail (X5.2), and its gate stopped it before any training. What the batches did produce is a set of descriptions and explanations on photos that had been seen before, and a list of routes that were closed, parked or stopped, each with its reason. The main test on fresh data (claim 1, folder `X6_claim1`) and multilevel training (X11) are described in other sections.

### 6.0 How to read this section

**Codes.** An "X number" is an idea (X4.3 is the third idea of batch 4). A "K number" is a kill test: a cheap test meant to end a bad idea early. A "D number" is a dated ruling in [DECISIONS.md](../DECISIONS.md). The "driver" proposes ideas, the "lead" rules on them, and "judges" and "reviewers" check them independently.

**Numbers.**
- The size error is e = ln(predicted / true depth), taken as the median over a photo; the tables use its size, |e|. A gain of 7% means a 7% lower mean |e|. Square brackets are 95% intervals unless stated otherwise.
- Predictions are raw (not rescaled with the truth) and the models are not told the camera, unless stated otherwise.
- The "ensemble" is the frozen average of four public models: MetricAnything, FoundationGeo, UniDepthV2-L and UniK3D-L. MoGe-2 is the older public model used as reference. C1 is the project's own retrained size branch, which failed its gate ([C1 result](../experiments/R4_final/C1/RESULT.md)).
- "Mark F" is the pass mark for a full method: at least 5% better when added to the ensemble. "Mark P2s" is the mark for a small prototype.

**Fresh or exposed.** Every number in this section comes from **exposed** data, meaning photos already used, from training data, or from simulations where stated. Such data can reject an idea or describe a pattern. They cannot confirm a claim.

**Status words.** "Not shown", "not read", "not resolved" and "number only" are neither passes nor negative results. "Closed on paper" and "dropped on paper" mean that no test was run. "Parked" means open but not being worked on. "Stopped, not finished" means the owner's narrowing of the search ended the work before a verdict ([list](../experiments/STOPPED_2026-12-23.md), D92).

#### Tests that were run

| Test | Plain name | Verdict | Main number |
|---|---|---|---|
| [K42](../experiments/X4/K42/RESULT.md) | One constant against 18 published runs | Description, no mark | MoGe-2 plus .0407: 7.9% [5.4, 10.8] lower error than MoGe-2 |
| [K40](../experiments/X4/K40/RESULT.md) | Borrowed focal length | **Not shown** | 4.3% [-1.8, 10.2] over the ensemble; 5% needed |
| [K41](../experiments/X4/K41/RESULT.md) | Are there enough places for object swaps? | **Pass** (a count only) | 407 host photos; 240 needed |
| [K1b](../experiments/X4/K1b/RESULT.md) | What happens to a pasted object? | One of five questions passes; explanation only | Added depth-step error .195 [.144, .255] |
| [K44](../experiments/X5/K44/RESULT.md) | Did C1 learn to repair the lens? | **Stop** (gate not met) | .40 [-.16, .73], 90% interval; had to lie above 0 |
| [K50](../experiments/X8/K50/RESULT.md) | Does a very different small network repeat the shared error? | **Number only** | .63 [.25, .97] of the error is repeated |
| [K53](../experiments/X10/K53/RESULT.md) | Lens guess shared over photos of one camera | Shown on exposed photos; explanation only | 7.0% [2.3, 11.5] over the ensemble |

Two further descriptions without a K number, the [count by model lines](../experiments/X6_claim1/LINES_RESULT.md) and the [recount with the true camera](../experiments/X6_claim1/CLAIM2_RULING.md), are in sections 6.3 and 6.4.

#### Tests that were not run

| Test | Belongs to | Recorded status |
|---|---|---|
| K10c | X2.1, fixed camera rig | Ruling accepted, not built; parked (D43) |
| K10d, K11b, K38, K39 | X2.1, X2.2, X4.1, X4.2 | Dropped on paper, never counted as tested (D43) |
| K13c | One-spot rulers | Accepted to run after K2; no run or later ruling recorded |
| K37 | Description of published models | No run under this number recorded |
| K10e | EgoWalk walking videos | Proposed; no ruling or run recorded |
| K43 | X5.3, many small sources | Dropped, its power was too low (D44) |
| K46 | X6.1, room reader | Closed on paper (D56) |
| K47 | X6.2, walk a little | Dropped on paper (D74) |
| K48 | X7.1, excavation photos | Not started; permission is missing (D50, D74) |
| K49 | X1.9, another image encoder | Stopped, not finished (D92) |
| K51 | X8.2, DepthVLM's encoder | Out, on paper (D74) |
| K52 | X9.1, larger trunk | Dropped on paper (D60) |

No test called K45 was found in the records.

#### How many ideas

The running count was 58 after X4, 63 after X5, 65 after X6, 66 after X7, 68 after X8, 70 after X9 and 76 after X10 ([X4](../context/driver/X4_ideas.md), [X5](../context/driver/X5_ideas.md), [X6](../context/driver/X6_ideas.md), [X7](../context/driver/X7_ideas.md), [X8](../context/driver/X8_ideas.md), [X9](../context/driver/X9_ideas.md), D76). These counts include X1 to X3.

### 6.1 X4: raising the odds, and the owner's swap idea repaired

**Question.** A new model only helps the ensemble if its errors differ from the ensemble's. Which design choices make them differ? The batch also repaired the owner's idea of swapping patches between photos, and proposed three possible claims for the paper: shared errors as the main result, one constant as the warning, and failed second opinions as the explanation ([X4 ideas](../context/driver/X4_ideas.md)).

**What prompted it.** The lens-blur test K7 had failed because the models' predicted *shape* was too inaccurate to read a length from. The driver therefore rechecked every idea that reads metres through predicted shape, and lowered the odds of several. It also adopted a rule: a method may skip a photo only by a test shown to predict measured error, never by its own quality of fit (D30).

#### The four new ideas

| Idea | What it is | Status and reason |
|---|---|---|
| **X4.1** Outsider diet | Train the size branch only on places that no ensemble member has seen | **Untested, parked.** Its cheap test K38 was invalid. It shares C1's photos and starting point (D43 to D45) |
| **X4.2** Aim at the miss | Train a fifth model so that the *average of five* becomes right | **Parked.** No valid cheap test; see K39 |
| **X4.3** Borrowed focal length | Let Depth Pro 2's focal network vote on the camera | **Not shown** (K40). No second look is allowed. It is a known method, not a new one |
| **X4.4** Swaps cut along real edges (the owner's idea) | Cut whole objects along their real depth edges and place them in other photos | **Measuring tool only** since D44. K41 passed, K1b gave one pass of five; the training step stays closed (D86) |

A combined recipe called "Full-1" was sketched. It required at least two parts to pass alone, which did not happen, so it was never run.

#### K42: one constant against the published models

- **Why.** C1 had not clearly beaten "MoGe-2 plus one fixed constant". K42 asked how published models look against that same control.
- **What.** 18 published runs, 4,325 photos, seven exposed sets, size error only.
- **Outcome.** Adding .0407 to MoGe-2's log depth, a constant fitted outside these sets, lowers its size error by 7.9% [5.4, 10.8]. Against MoGe-2 *with* that constant, 2 of 18 runs are better, 3 cannot be separated, and 13 are worse.
- **The two clear leads** are Depth Pro 2 giant (+17.1% [8.6, 24.3]) and MetricAnything's point map (+13.8% [8.4, 19.3]).
- **Limits.** This is a description. It may not close an idea or choose a model, and "one constant is worth as much as a new method" may not be written from it. Sizes of one model family are not separate methods.
- **Evidence.** [Result](../experiments/X4/K42/RESULT.md), [ruling](../experiments/X4/K42/AMENDMENT_1.md). The code had been reviewed but was committed only after the score. The lead recorded this as a lapse (D47).

#### K40: borrowed focal length (X4.3)

- **Why.** The lens is the largest nameable part of the size error, and Depth Pro 2 learned focal lengths from a very large photo collection.
- **What.** Its focal estimate gets half of the ensemble's camera vote, on 257 exposed photos from 163 sites in seven sets.

| Arm, against the ensemble | Gain | Three marks |
|---|---:|---|
| Borrowed focal, half weight | 4.3% [-1.8, 10.2] | Fails all three (5% was needed). ETH3D is 27.0% worse and iBims-1 14.5% worse |
| True focal, half weight (diagnostic) | 14.7% [8.3, 22.7] | Fails one: HAMMER is 14.3% worse |

- **Verdict: not shown.** By the fixed order, the true-focal arm's failure already ruled out a pass. A kill needed a gain below 2%, which was not the case either.
- **Consequence.** The vote stays out. The related idea X2.12 (two separate trunks for size and focal length) is **not closed**, because the borrowed vote cut the focal error itself by 18.4% [12.0, 24.1].
- **Evidence.** [Result](../experiments/X4/K40/RESULT.md), [ruling](../experiments/X4/K40/AMENDMENT_1.md).

#### K41: is there room for object swaps? (X4.4)

- **Why.** The first swap test, K1, found no valid square patch in 80 cases and was "not valid" ([K1](../experiments/X1/K1/RESULT.md)).
- **Outcome: pass.** 407 host photos were found (240 needed), and four data families have at least 40 (three needed): Hypersim 120, PanoInfinigen 120, TartanAirV2 82 and ARKitScenes 74.
- **What it means.** Valid places exist in training photos with a visible level floor. It says nothing about any depth model.
- **Consequence.** It opened K1b. The training step "D5" did not open by itself, because six objects cover only 5.8% of the middle host picture, below the 10% named beforehand (D75).
- **Evidence.** [Result](../experiments/X4/K41/RESULT.md), [ruling](../experiments/X4/K41/AMENDMENT_1.md).

#### K1b: does the error travel with the object? (X4.4, X1.1, X1.7)

**What was tested.** 614 pictures with a pasted object, in 368 host photos from four exposed training families. Three models were run: MoGe-2, UniDepthV2 and UniK3D. This was explanation only from the start (D44).

| Question | Number | Mark | Verdict |
|---|---|---|---|
| Q1: does a foreign object add error to the depth step between object and background? | .195 [.144, .255] | .03 | **Pass** |
| Q2: do the models share this error more than for a copy in its own photo? | .059 [-.071, .194] | .10 | No pass (their plain agreement, .731 [.631, .795], reached its mark of .30) |
| Q3: can the error be foreseen from simple facts? | R² -.180 | .10 | No pass |
| Travel: does the object's own error go with it? | .004 [-.535, .943] | .30 | **Not shown**; far too wide to say anything |
| X1.7: the same object patch at a random place in the host, correlation of its error with the host's error | .250 [.077, .395] | .30 | Killed by its rule; a value above .30 is not excluded |

- **In plain words.** MoGe-2's depth step at a foreign object is off by .261 on average, against .049 for a copy in its own photo. Pasted objects come out too near against their background.
- **Limits.** Wrong light may be the cause, and the result may not be called a size error. The effect is uneven: the median is only .041. TartanAirV2 alone does not hold after the fit on the true step. Light and shadow were not matched.
- **Consequence.** Training with swapped objects and the learned swapper both stay closed (D86).
- **Evidence.** [Result](../experiments/X4/K1b/RESULT.md), [lead's note before the score](../experiments/X4/K1b/LEAD_NOTE.md), [review](../experiments/X4/K1b/REVIEW.md).

#### X4 tests that were ruled on but not run

| Test | Why it was wanted | Why it was not run | What it leaves |
|---|---|---|---|
| [K10c](../experiments/X4/K10c/AMENDMENT_1.md) | Is EgoWalk (videos from walks) usable for X2.1, training from one fixed camera rig? | Part of its answer had been seen before it was frozen (D31), so it could only kill. Later parked with X2.1 | Runs only if X2.1 returns |
| [K10d](../experiments/X4/K10d/AMENDMENT_1.md) | Can predicted shape carry a stereo reading with an unknown offset? | It would be a second look at K7's photos, and K7 had in practice ruled out a pass | X2.1, X3.11, K10b and K33 are parked |
| [K11b](../experiments/X4/K11b/AMENDMENT_1.md) | Does GPS give metres on OctoSense drives? | Over drives of several kilometres it would pass by construction | X2.2 rested on K11 alone; K11 was later stopped, not finished |
| [K13c](../experiments/X4/K13c/AMENDMENT_1.md) | Is the predicted shape good enough to read size from one object? | Accepted to run after K2. K2 has been scored, but no K13c run is recorded | Open; not named in the list of stopped work |
| [K38](../experiments/X4/K38/AMENDMENT_1.md) | A cheap test of X4.1 from finished C1 runs | It would have seen only about a quarter of the proposed change | X4.1 is untested; nothing speaks for or against it |
| [K39](../experiments/X4/K39/AMENDMENT_1.md) | A cheap test of X4.2 with frozen features | It would only have tested an output correction, already answered badly twice | X4.2 may return if a test lowers the ensemble's error by at least 3% beyond a constant |
| K37 | Print spread, correlation and fifth-member gain for all published models | No run under this number is recorded | Not recorded |

A second version of K39, using C1's trained features, was also dropped (D44). The driver's own check gave +.1% beyond the ensemble with its own constant, where 3% was needed ([X6 ideas, section 0](../context/driver/X6_ideas.md)).

X4 also proposed changes to older tests: a rendered-rooms arm for K24, a wider K15, a true-shape arm for K16 and shape checks for K18 and K32. K24's training arms were never trained and K18 was stopped, not finished ([list](../experiments/STOPPED_2026-12-23.md)). K16 was closed untested, which is not a kill (D74, 14:20; the [state file](../CURRENT_STATE.md) still says "on hold", and the dated ruling is followed here). No run of K15 or K32 is recorded.

### 6.2 X5: what C1's failure means

**Question.** The driver wrote down, *before* any C1 benchmark score was read, what each possible verdict would mean ([X5 ideas, section 1](../context/driver/X5_ideas.md)). C1 then failed against the constant. In the terms of that table, it had learned family averages rather than size photo by photo. The batch asked what could still be learned from this.

**A side finding.** Added as a fifth member, C1 lowers the ensemble's error by 3.2%, but by only .7% once set averages are made equal. Most of what it adds is therefore a shift per data set (driver's calculation, exposed photos). Since D39 both numbers are always printed.

| Idea | What it is | Status and reason |
|---|---|---|
| **X5.1** Same place, same size | Train only on size *differences* between photos of one place | Closed without a scored test. In C1's records the spread within a place fell on one of six outside sets and grew on five |
| **X5.2** Take the lens error out of the target | Retrain the size branch on targets made with the true focal length | **Not trained.** Its gate K44 said stop |
| **X5.3** Many small sources | 40 or more sources with few places each | **Parked.** 25 open eye-level sources were wanted; 24 cameras from 16 sets were counted (D51) |
| **X5.4** A stereo image generator as ruler | Ask an image model for the view of the other eye | Closed on paper: a published generator of this kind has size errors of .40 to .53, against about .10 for the ensemble |
| **X5.5** Paint more surroundings | Extend the photo, then predict again | Closed on paper: real changes of framing gave .7%, and painted content adds no new fact |

#### K44: did C1 learn to repair the lens? (gate for X5.2)

- **Why.** C1's training targets were made while MoGe-2 guessed the focal length. C1 may therefore have learned to fix lens errors instead of size.
- **What.** 673 photos of 147 held-out sites from five training families; no benchmark photo was used.
- **Outcome: stop.** The lens part of the error is there (.074, where at least .03 was needed). The share of it that C1 removes is .40, with a 90% interval of [-.16, .73], and that interval had to lie above 0.
- **Meaning.** It is not shown that C1 learned lens repair, and not shown that it did not. The stop closes X5.2 only. An earlier plan to close several other ideas with it was withdrawn (D45).
- **Consequence.** About 4 GPU hours were not spent.
- **Evidence.** [Result](../experiments/X5/K44/RESULT.md), [ruling](../experiments/X5/K44/AMENDMENT_1.md), [specification](../experiments/X5/K44/SPEC.md).

#### K43 and K10e

- **K43, does variety of sources help? (X5.3)** Dropped before it was built. Its chance of detecting the effect was 13% with five families and 38% with eight, where 70% was required. The driver also found that its original mark could never have been met ([X6 ideas, section 1](../context/driver/X6_ideas.md), D44).
- **K10e, is EgoWalk's depth or its stated camera height wrong?** Proposed as a new look at X2.1. The driver itself expected that it could not be read with ten groups. No ruling or run is recorded.

**A correction.** X5 stated that one constant per place would remove 46% of the error. That was too high, because the constant was fitted on the photos it was scored on. Taken from *other* photos of the same place, the figure is 28% (D44).

### 6.3 X6: what the paper can claim, and whether a photo holds the missing metres

**Question.** Two questions drove this batch. How should the main test count models that are related to each other? And is the remaining size error missing from the photo, or only overlooked by the models ([X6 ideas](../context/driver/X6_ideas.md))? The first question led to the plan of claim 1, which another section describes.

| Idea | What it is | Status and reason |
|---|---|---|
| **X6.1** The room reader | A small model that sees only object classes, proportions and layout, and guesses the scale | **Closed on paper** (K46), never counted as tested |
| **X6.2** Walk a little | Redraw the photo from nearby viewpoints, predict each time and average | **Dropped on paper** (K47), because averaging crops of one photo had gained only .7% (D74) |

#### K46: the room reader

- **Why.** If even a reader that knows every object and its proportions could not tell the size, the metres might truly be missing from photos.
- **Why it was not built.** The judge showed that no outcome could be used. In a made-up world where nothing was missing, the test still said "missing" in every run. The box labels also state no licence.
- **Consequence.** Several planned sentences were struck from the paper plan. The paper may say neither that the metres are missing nor that they are there. A return needs a new test that meets four written conditions.
- **Evidence.** [Ruling](../experiments/X6_claim1/K46/RULING.md).

#### Averaging counted in model lines (description)

A "line" is a set of models that share weights or a maker. On seven exposed sets (4,325 photos), with no camera given, a relative added as second member lowers the error by 7.4%, and a model from another line by 17.0%. With the true camera, the sixth line still adds 1.7% [1.2, 2.2]; this small value depends on HAMMER, which has seven places. Without a camera, no point was seen where averaging stops helping. Evidence: [result](../experiments/X6_claim1/LINES_RESULT.md).

#### Where the shared error sits (driver's calculation, planning only)

Averaged over eight exposed sets, about .65 of one line's squared error is not shared with the other line. About .24 is shared only in the single view, and .13 (-.01 to .24) is tied to the place ([X6 ideas, section 4.1](../context/driver/X6_ideas.md)).

### 6.4 X7: how much of published progress is lens or constant, and whether to stop

**Question.** Should a second claim be registered beside claim 1? The proposed claim was that size gains over an older model must be compared with "one constant" and with "both models given the true camera". The batch also asked whether the method search should end ([X7 ideas](../context/driver/X7_ideas.md)).

#### Claim 2 and its recount

An independent recount reproduced the driver's numbers, but the claim was **not registered** (D56). Two new data sets would mostly tell us about two cameras, and the effect is about as large as the error of the laser ruler. It stays a table without marks. All values below are gains over plain MoGe-2 on the seven exposed sets.

| Compared with MoGe-2 | No camera | Both with the true camera |
|---|---:|---:|
| MoGe-2 plus .0407 | +7.9% [5.4, 10.7] | -15.3% [-19.7, -11.7] |
| MetricAnything | +20.6% [14.6, 26.8] | -12.0% [-19.7, -6.0] |
| UniK3D | +11.9% [2.4, 21.1] | -2.4% [-18.6, 11.0] |
| FoundationGeo | +11.3% [1.1, 20.2] | -15.0% [-31.8, -1.7] |
| Depth Pro 2, large | +9.1% [1.9, 15.5] | -4.3% [-16.8, 5.2] |
| Depth Pro 2, giant | +23.7% [17.2, 29.4] | +8.8% [-6.0, 21.0] |

- **Correction.** The driver's first sentence, that the published gains "vanish" with the true camera, was too broad. Its table had left out Depth Pro 2 giant, which stays ahead by point value. For UniK3D, FoundationGeo and Depth Pro 2 large, the fall comes from one set, KITTI: without it they show no gain even without a camera, and the change with the camera is unclear. MetricAnything's gain also falls without KITTI (by 20.8 points [12.1, 30.9]), but its loss with the camera leans on NYUv2 (without that set -5.1% [-12.4, .8]).
- **Not new.** That such leads shrink with the true camera had already been published (arXiv 2611.20518).
- **Evidence.** [Claim 2 ruling](../experiments/X6_claim1/CLAIM2_RULING.md).

#### Why two lines seem to share nothing on KITTI

The two model lines do share errors from place to place on KITTI (.69 [.31, .81]), but their set averages point in opposite directions and hide it. For RELLIS-3D the place part is open (.35 [-.13, .83]). This was recounted independently in the same ruling.

#### X7.1 and K48: excavation photos with measuring rods

- **Idea.** Photos from archaeological digs often contain a rod of known length, which gives true metres at many places and from many cameras.
- **Status: not started.** The Dutch archive's rules for automatic access forbid fetching by program, so the owner would have to write to them first (D50). British photos were not downloaded either: by the driver's calculation, a rod tilted by up to 30 degrees reads 4.7% short on average (D74).

#### The advice to stop

The driver recommended ending the method search after X5.2, K3 and K22. It argued that only another maker's model (Depth Pro 2: +5.4% large, +10.0% giant, exposed photos) delivered what a fifth member must, and that this is a licence question rather than a method. Three larger bets were weighed and not proposed: a better lens reader, an own new model line, and more swaps or losses. The lead left the decision to the owner (D74).

### 6.5 X8: an own model line on another image encoder

**Question.** Nearly all the models start from the DINO family of image encoders. Would a model built on a different encoder make different mistakes? X8 planned this for the case that test K3 passed ([X8 ideas](../context/driver/X8_ideas.md)). The underlying idea is X1.9. The whole plan was estimated at about 170 GPU hours, with a chance of about 2 in 100 of reaching mark F after a K3 pass.

**What happened.** K3 was **not read**, because its own control was too noisy ([K3](../experiments/X1/K3/RESULT.md)). Its larger successor K22 was also **not read**, for both encoders ([K22](../experiments/X2/K22/RESULT.md), D88). The question therefore remains open, and the plan did not start.

| Item | What it is | Status and reason |
|---|---|---|
| Staged plan for X1.9 | Seven to 14 sources, then training in stages with early stops | Not started. X1.9 is **stopped, not finished** (D92) |
| **K49** | Does going from 7 to 14 sources help a frozen encoder? | **Stopped, not finished.** It needs a steadier control first |
| **X8.1** (test K50) | Do size errors agree because of the encoder, the training sources or the photo? | Run: number only |
| **X8.2** (test K51) | Start from DepthVLM's encoder, said to have seen photos with metres | Out on paper. The public training script freezes that encoder, so it probably never saw metres (D67, D74) |

#### K50: encoder, sources or photo? (X8.1)

- **What.** Four small networks on frozen encoders: DINOv2 or SigLIP 2, each trained on sources the ensemble members list or on sources none of them lists. They were scored on 330 exposed photos from 198 places in ten sets.
- **Outcome: number only.** The network that shares neither encoder nor listed sources still repeats .63 [.25, .97] of the ensemble's error inside sets. Neither mark was met: "at least half" needed a lower end of .50, and "at most .625" needed an upper end of .625.
- **Meaning.** Part of the error is repeated even so, but it could be a quarter or almost all of it. The test does not show that the photo is the cause, because errors of the ruler count too.
- **Consequence.** At most one prepared sentence for the paper. It will not be repeated (D71).
- **Evidence.** [Result](../experiments/X8/K50/RESULT.md), [ruling](../experiments/X8/K50/AMENDMENT_1.md).

#### DepthVLM as a fifth member (recount)

DepthVLM is a published model whose encoder is not from the DINO family. With the true camera given to all, adding it makes the four-model average 10.6% [4.9, 15.6] worse on seven exposed sets. The whole loss comes from HAMMER. Without that set it helps by 4.8% [2.2, 7.3], a check made afterwards. "It harms the average" may therefore only be written with HAMMER named ([recount](../experiments/X6_claim1/depthvlm/RECOUNT.md), D67).

### 6.6 X9: tests that need no cluster

**Question.** The cluster login had expired. Could anything useful be decided on the laptop alone? The driver's answer was no ([X9 ideas](../context/driver/X9_ideas.md)).

| Item | What it is | Status and reason |
|---|---|---|
| **X9.1** Grow the size trunk | Repeat C1 on a much larger network | **Dropped on paper** (D60). In MoGe-3, the step from large to giant lowers the size error only from .149 to .144. It would not fit the graphics cards in the same way. This is a judgement of cost, not proof |
| **X9.2** One size for several photos of a place | Average the size guesses of a few photos | **Dropped on paper** (D60). It is no longer single-photo depth, and it is common in video work |
| **K52** | Does the shared part of the error shrink as models grow? | **Dropped on paper** (D60). The driver put the chance that it changes a decision below 1% |

Two smaller rulings came from this batch. The driver wanted to close the weight-averaging test K25 without running it; the lead refused, and [K25](../experiments/X3/K25/RESULT.md) later ran and ended as a kill. The driver also found a weak point in its own X8 stop rule, whose wording was changed from "closed" to "not worth the next 170 GPU hours" (D60).

### 6.7 X10: a fresh look by people who had not heard the advice to stop

**Question.** Was the idea queue really empty? Four fresh proposers, each with one angle (physical cues, training data, structure of the error, newest papers), and one judge were asked. They were not told that the driver advised stopping ([X10 record](../context/driver/X10_fresh_ideas.md)). They were AI agents, like the other roles in this track.

**Answer.** Six ideas came in, and the judge found none worth a kill test as a new single-photo method (D76). The training-data angle proposed nothing. The driver agreed and had no new idea either (D77).

| Idea (no X number was given) | Verdict | Recorded reason |
|---|---|---|
| One lens per camera: average the models' lens guesses over other photos of the same camera | Explanation only; run as K53 | Needs several photos, and repeats an earlier idea (camera-1) |
| Teach one photo the camera's average lens guess | Closed on paper | A small reader would have to explain about 44% of the lens scatter on unseen cameras; nothing tried came near that |
| Shadow of the camera's own flash as a ruler | Closed on paper | The cue is new to the project, but it helps only flash photos, and the predicted shape limits it, as in K7 |
| Lens blur as a second vote | Closed on paper; already tested as K7 | The proposed mark could be met merely because two set averages have opposite signs |
| Buyers' photos with the maker's dimensions | Closed on paper | The only new source of metres, but the photo collection states no licence |
| Scan judge: a 3D encoder trained on room scans checks the size | Closed on paper | Even if it met its own marks, it might bring only 2.7% over all photos |

#### K53: one lens guess per camera

- **Why.** Models guess a different lens for each photo, even when the camera is the same. How much of the size error is that jumping?
- **What.** Each ensemble member received the average of its own lens guesses from other places of the same camera. 330 exposed photos, 198 places, 15 cameras, ten sets.

| Arm, against the ensemble without camera | Ten sets | Without the two driving sets (KITTI, DDAD) |
|---|---:|---:|
| **Averaged lens guess** | **7.0% [2.3, 11.5]** | 5.2% [.1, 10.1] |
| The photo's own guess given back (control) | .1% [-.1, .2] | .0% [-.2, .2] |
| True lens | -2.6% [-14.5, 7.3] | -8.3% [-22.7, 3.2] |

- **Meaning.** The effect is shown on exposed photos, as an explanation only. The true lens is worse on average only because of RELLIS-3D (-166%) and HAMMER (-31%); in the other eight sets its point value is better than no camera. It is not a new method, not a single-photo gain and not a result on new cameras. The gain is clear in KITTI, NYUv2, DDAD and ZEDD, and not shown in five other sets.
- **Correction.** An earlier estimate of 13.5% [9.5, 17.2] is withdrawn. It had given each photo its true lens, which is more than pooling can know (D87).
- **Consequence.** Nothing is built. Driver and lead both advised against widening the goal to several photos (D77).
- **Evidence.** [Result](../experiments/X10/K53/RESULT.md), [specification](../experiments/X10/K53/SPEC.md), [review](../experiments/X10/K53/REVIEW.md), [lead's note before the score](../experiments/X10/K53/LEAD_NOTE.md).

### 6.8 Where these directions stand

- **Closed after a test:** X5.2 (by its gate) and X1.7 (killed by its rule). Training on swapped objects stays closed after K1b.
- **Closed or dropped on paper, never tested:** X5.1, X5.4, X5.5, X6.1, X6.2, X8.2, X9.1, X9.2 and four of the six X10 ideas (a fifth, lens blur as a second vote, was closed on paper because its cue had already been tested and killed as K7).
- **Not shown, no second look:** X4.3.
- **Open but parked or stopped:** X4.1, X4.2, X5.3, X7.1 and X1.9 with K49. None of them has a verdict of its own, so they may not be reported as failures. For X4.2, earlier tests with frozen features (S9, K5) are a strong hint against it, but not a proof.
- **The search itself.** After K22 could not be read, the lead recommended ending the search for new accuracy methods (D88). The owner answered by narrowing it to one idea, multilevel training by groups of weights (D92), which is described in its own section.
- **Novelty.** The [novelty ledger](../NOVELTY_LEDGER.md) has no rows for X4 to X10. Remarks on novelty stand only in the idea files, and rest on a few searches each. Treat novelty as unknown.

---

## 7. The main test on fresh data

**State at 18:25 EST on 2026-12-23: planned, reviewed several times, not registered, not run.** The records state that no depth model has seen a fresh photo and that no value of the laser's own error exists ([blockers](../experiments/X6_claim1/BLOCKERS.md), [protocol](../experiments/X6_claim1/PROTOCOL.md)). There is therefore no result to report, neither good nor bad. The owner has ranked this test first (decision D83, repeated in D92; [decisions](../DECISIONS.md)).

In the files the test is called "claim 1" or "X6 claim 1". Numbers such as D66 are entries in [DECISIONS.md](../DECISIONS.md).

### 7.1 What is being tested

A depth model estimates distances in metres from one photo. Often the shape is right but the whole scene comes out too near or too far. This is the size error, e = ln(predicted / true). The test asks whether two separately developed families ("lines") of models make this error at the same places and in the same direction. If they do, averaging them helps less than one would hope.

| Line | Models | Role |
|---|---|---|
| MoGe | MoGe-2, MetricAnything (point map) | In the pass marks |
| Uni | UniDepthV2-L, UniK3D-L | In the pass marks |
| Apart | FoundationGeo-1.1 | Reported only |

A line's error at a place is the mean of its two models' errors. The models get only the photo, with the camera unknown, and nothing is fitted. FoundationGeo counts as its own line because it starts from other weights (D48, confirmed in D56). A sixth model, Depth Pro 2 giant, is left out because its licence has not been accepted ([protocol, sections 2 and 9a](../experiments/X6_claim1/PROTOCOL.md)).

**The claim** has two halves, and both are needed on both data sets:
1. The errors of the two lines rise and fall together from place to place.
2. The error of their average therefore lies less far below the pooled error of both lines than the 29% expected from unrelated errors.

**What it does not claim.** It gives no cause, because all four models start from the same kind of image encoder and share public training data. It also does not say that averaging beats the better line. On the ten data sets seen before, the average beat the better line on one and lost on nine, clearly so on iBims-1 only ([protocol, section 11](../experiments/X6_claim1/PROTOCOL.md); D61).

**Why the claim is about lines.** The first plan compared five models, but these came from few families, so "a fifth model adds little" was nearly built in (D42). A judge then showed that the first pass marks passed falsely in .87 to 1.00 of made-up runs without any place-by-place sharing (D46). The plan was rewritten.

### 7.2 The data, and why they count as fresh

| Set | What it is | Scored | Unit that counts | Minimum |
|---|---|---|---|---:|
| Wanderland | Indoor and outdoor places on foot, New York City and Jersey City; hand-held laser scanner; 3 photos per scene | 166 scenes | 104 groups; scenes recorded less than 60 minutes apart form one group | 60 groups |
| MAN TruckScenes | Roads in southern Germany, not motorway; two front cameras of a truck; 1 photo per camera | 75 places over 1 km apart | 55 map cells of 5 × 5 km | 30 cells |

Sources: [protocol, sections 3 and 4](../experiments/X6_claim1/PROTOCOL.md) and [prepared endings](PAPER_ENDINGS.md). The counts will be taken again after the truth rules, before registration. Motorway places are reported only (D39).

They count as fresh for these reasons:
- By the records, no depth model of this project has been run on them, and the model papers that could be read do not name them. The paper draft says openly that this does not prove that no model ever saw these places ([draft, section 4.1](PAPER_DRAFT.md)).
- Any scored scene whose photo or laser somebody had read left the list (D57). Three truck places and the opened Wanderland scene went this way, as did Wanderland group g008, which may show the same place.
- Two scored and two ruler scenes on foot with the makers' unexplained warning tag `pose_scale` were removed as well (D85).

One limit is stated in the plan: all four models learned, directly or through their starting weights, from A2D2, a driving set from the same region and camera maker as TruckScenes. The single run uses up both sets.

**How a photo is read.** Each photo is cut to a 65° wide centre piece. A grid of 48 × 36 cells is laid over it, and in each cell the nearest laser point is the truth. A photo needs truth in 10% of its cells. The photo's error is the median over cells. The range is 0.5 to 30 m on foot and 2 to 80 m on trucks. People and vehicles are masked on foot by one fixed detector (D84).

### 7.3 Pass marks, refutation and distance bands

Here c is the shared part of the error: 1 means the lines' errors are the same, 0 means they are unrelated. "Lower bound" is the lower end of the 95% interval, from 2,000 redraws of whole groups on foot and whole 5 × 5 km map cells on trucks. τ (tau) is the upper bound for the laser's own error (section 7.4).

| Mark | Plain meaning | Must be at least .15 | Guards against |
|---|---|---|---|
| M1 | The errors go together from place to place | Lower bound of the place part of c, after correction for the laser's error | One common offset for a whole set |
| M2 | This is not due to a few places | Lower bound of the rank correlation | A few bad laser scans |
| M3 | Averaging therefore gains less | Lower bound of c in three versions: corrected for the laser's error, and with all errors moved up and down by it | Lines with opposite averages; a laser that is off by the same amount everywhere |

- **Pass:** all three marks hold in both sets.
- **Refuted:** in either set, the upper bound of c or of its place part, without laser correction, is below .25. Refuted counts even if the marks hold.
- **Not shown:** everything else.
- **Not judged:** over 5% of a set's places lack a prediction from one of the four models. No number of that set is then printed.
- **Extra guard on foot (D85):** 29 of the 104 groups have only quarter-size photos. Every mark on foot must hold twice: as measured, and after the average error of these groups has been set equal to that of the others.

**Distance bands** have their edges at .5, 1, 2, 4, 8, 16 and 30 m on foot and at 2, 5, 10, 20, 40 and 80 m on trucks. A band is cut once, before registration, if the laser's place-to-place error there is above .03 or unreadable, or if fewer than 10 places measure it. The claim then names only the distances left ([protocol, sections 5 to 8](../experiments/X6_claim1/PROTOCOL.md)).

**The odds are low, and this was written down beforehand.** The plan gives a chance of about .20 that both sets pass if τ is .02, .10 at .025 and .03 at .03. At least one set would be refuted in about half of the runs. The later blocker list gives, at .02: both pass .18, at least one passes .69, at least one refutes .53 ([blockers](../experiments/X6_claim1/BLOCKERS.md)). These figures come from redrawn exposed data and are planning help only. They must be computed again because the test has changed since, and the owner is to hear them before the run.

### 7.4 The laser's own error ("ruler error") and the .025 limit

If the laser is wrong at a place, every model looks wrong there in the same direction. That would look exactly like a shared model error. The laser's error is therefore measured first, once, without any depth model, on scenes that are never scored. One exception: part (a) below needs only the laser and is also read from the scored photos. There it can only raise the bound (D84).

| Set | Scenes that measure the ruler | Places | Source |
|---|---:|---:|---|
| Trucks | 125 not on motorways (plus 40 motorway scenes printed beside, in no bound) | 26 | D59 |
| Wanderland | 50 (plus the 2 tagged ones printed beside) | 31 groups | D85 |

The three parts measured are:
- **(a)** how far the depth could move under a stricter filter against points seen through surfaces;
- **(b)** how far it moves when the laser is shifted, turned and timed to fit the edges in the photo;
- **(c)** on trucks only, how far it moves when the roof lasers replace the side laser, up to 40 m.

They are combined into two upper 95% bounds: τ_total, and τ_place for the part that differs from place to place.

**The limit, set before any value is known (D56): if τ_total is above .025 in either set, there is no run and the owner is asked.** Because τ is about 1.3 times the measured value, the measured value must be about .019 or less. In made-up truck worlds the run is allowed in about 95% of cases at a true error of .015, in about 35 to 45% at .02, and almost never at .03 ([protocol, section 11](../experiments/X6_claim1/PROTOCOL.md)). A stop here is thus a real possibility.

**Known gaps, stated in the plan.** On foot nothing can reveal a wrong scale of the scanner itself, because there is no second laser. On trucks no second laser checks the truth beyond 40 m. Of the 75 scored truck places, 31 have no ruler scene within 5 km.

Reasons for the choices are in the [ruling on ruler scenes](../experiments/X6_claim1/RULER_SCENES_RULING.md) (D59), the [ruling on open readings](../experiments/X6_claim1/RULER_READINGS_FINAL.md) (D84) and the [ruling on photo sizes](../experiments/X6_claim1/PHOTO_SIZES_FINAL.md) (D85).

### 7.5 Claim 2 and other questions attached to this test

**Claim 2 was not registered; it became a table without pass marks (D56).** It asked how much of a model's gain over MoGe-2 remains (A) if MoGe-2 also gets one fixed constant (+.0407) and (B) if both models get the true camera. The [ruling](../experiments/X6_claim1/CLAIM2_RULING.md) gives these reasons:
- Two new sets would tell us about two cameras, not about the constant in general.
- The laser may be too inexact for so small an effect: the constant is .04, and the judge assumed that the laser's error is known to .02 at best. It has not been measured yet.
- Most of part B is already published by others (paper 2611.20518).
- A pass could easily be read as a rescue of the trained size network C1, which failed its test.

Neither "claim 2 passed" nor "claim 2 failed" may be said. The table (section 9a of the plan) will be printed with claim 1, whatever it shows.

**Independent recount behind that ruling** (seven exposed benchmark sets, mean |e|, raw size, compared with MoGe-2; description only):

| Change to MoGe-2 or other model | Camera unknown | True camera given |
|---|---:|---:|
| MoGe-2 plus the constant | +7.9% [+5.4, +10.7] | −15.3% [−19.7, −11.7] |
| MetricAnything | +20.6% [+14.6, +26.8] | −12.0% [−19.7, −6.0] |
| Depth Pro 2 giant | +23.7% [+17.2, +29.4] | +8.8% [−6.0, +21.0] |

A plus means a smaller error than MoGe-2. The same constant on the same seven sets gives +7.6% [5.0, 10.4] in the C1 result (section 4) and in the paper draft's abstract. Both are right: C1 used our own run of MoGe-2 on photos prepared like training views, this table uses the published run.

**Averaging counted in lines (X6.LINES).** On 4,325 exposed photos, computed twice, the third and last line still adds 9.5% [7.2, 12.1] with the camera unknown. That count puts FoundationGeo in the MoGe line. With FoundationGeo as its own line, as in section 7.1, there are four lines and the last adds 5.5% [4.4, 6.8]. With the true camera the sixth line adds 1.7% [1.2, 2.2] in the first count, but this depends on HAMMER, a set with 7 places; without it the sixth line adds 2.9% [2.2, 3.6]. It is a description without a mark, and it does not show that averaging stops ([result](../experiments/X6_claim1/LINES_RESULT.md), D48).

**DepthVLM as a fifth member.** Added to the four averaged models on exposed photos with the true camera, it made the average worse: −10.55% [−15.58, −4.88]. One set, HAMMER, alone causes the loss; without it the change is +4.8% [2.2, 7.3], which was looked at afterwards ([recount](../experiments/X6_claim1/depthvlm/RECOUNT.md), D67). Screening only.

**K46, a room reader** (does the photo hold the size, or do the models overlook it?). Closed on paper and not tested, because no outcome could have been used ([ruling](../experiments/X6_claim1/K46/RULING.md), D56).

### 7.6 What was reviewed and corrected so far

| Decision | Subject | What changed |
|---|---|---|
| D56 | Last judge on lines and marks | Lines confirmed; M3 made harder; .025 rule set |
| D57 | Scenes already read | Three truck places dropped |
| D59 | Ruler scenes | A first choice of 60 truck scenes covered only 14 places (D55); now all 125 in 26 places |
| D61, D62 | Paper draft and prepared endings | 36 points and all 32 "must fix" points accepted; no mark moved |
| D66 | Which script measures the ruler | Only `x6_tau.py`. The other command could have let calm motorway scenes lower the bound without a warning |
| D68 | Scoring code | No blocking point left in that version; three more stops against mixed-up files ordered |
| D69 | Uncut photos | The row that checks our own 65° cut stays, and its truth is built |
| D70, D73 | Wanderland photo sizes | Raw photos come in three stored sizes, and one scanner was almost missing from the ruler scenes; sent to a ruling |
| D72 | Ruler code | Two ways to a forbidden run found and repaired; reviewed twice |
| D79 | Fault in UniDepthV2 | The planned photo sizes are not hit; the prediction step must still stop on a wrong map |
| D84 | Open wording on the ruler error | 13 points settled before any value existed. Four easings are named openly in the plan; most other changes are harder |
| D85 | Wanderland photo sizes | Raw photos carry the marks; levelling guard added; 12 ruler scenes added; tagged scenes removed |
| D97 | Model settings | The plan's words "with default settings" are wrong; the code's settings stay and the sentence will be corrected |

The decisions D71, D74 to D78, D80 to D82 and D86 to D92 concern side tests, the driver's advice and the owner's priorities. D94 to D96 concern multilevel training. None of them changes a mark of this test, and other sections cover them. D83 fixes the order of work.

**On D97.** The plan has not been edited yet; it still says "with default settings". The settings matter for small photos: at 380 pixels width the makers' defaults gave nearer depths than ours, by .086 on average for UniK3D and .035 for UniDepthV2 (32 exposed photos). Our settings are those of `models.py`, which the ruling says were used for all runs made through that file, and no fresh result could have influenced the choice ([ruling](../experiments/X6_claim1/LEAD_RULING_settings.md)).

**The latest review is not closed.** At 17:46 EST the independent review of the plan came back "not ready", with 2 blocking and 13 minor points. One blocking point is the settings sentence. The other is a laser point just under 80 m that could be handled wrongly; [the notes](../experiments/X6_claim1/NOTES_truth.md) say this is now repaired. A second review that tries to break the code was still running then ([active jobs](../ACTIVE_JOBS.md)).

**Filed evidence:** reviews of the [scoring code](../experiments/X6_claim1/evidence/review_score_3.md), [ruler code](../experiments/X6_claim1/evidence/review_tau.md) and [truth code](../experiments/X6_claim1/evidence/review_truth_2.md); [facts on photo sizes](../experiments/X6_claim1/evidence/wanderland_photo_facts.md); notes on a [second ruler script](../experiments/X6_claim1/evidence/truth_err_notes.md), which may not be used on these sets (D66). These reviews concern earlier versions of the code, not the present uncommitted one.

### 7.7 The code

All scripts have been tested on made-up data. One part has also run on real photos: by the runbook, the rehearsal command of `x6_predict.py`, which takes exposed DDAD and Argoverse 2 photos, has run on ilab1. For the truth, ruler and score scripts the notes say that no real photo, laser file or mask was opened ([ruler notes](../experiments/X6_claim1/NOTES_tau.md), [truth notes](../experiments/X6_claim1/NOTES_truth.md), [score notes](../experiments/X6_claim1/NOTES_score.md)).

| File in `research_autonomy/code/` | What it does | In Git (18:25 EST) |
|---|---|---|
| `x6_truth.py` | Cuts the photos, makes the laser truth and the change per cell; dry run | Older version committed, large changes not |
| `x6_tau.py` | Computes the ruler error once; cuts distance bands | Older version committed, large changes not |
| `x6_score.py` | The one scoring run, with all marks and result sentences | Older version committed, large changes not |
| `x6_masks.py` | Masks people, vehicles and the truck with the fixed detector | Not committed |
| `x6_lists.py` | Checks the scene lists and lists missing scenes | Not committed |
| `x6_table.py` | Table of scored photos; counts places again | Not committed |
| `x6_predict.py` | Runs the five models; refuses without the registered plan; rehearsal on exposed photos | Not committed |
| `x6_odds.py` | Odds of each outcome from redrawn exposed data | Not committed |
| `x6_chain_test.py` | Runs the whole order on made-up scenes | Not committed |

Also uncommitted: the [runbook](../experiments/X6_claim1/RUNBOOK.md), the current notes, the corrected scene lists in `groups/`, the stored exposed errors for the odds, and the latest changes to the paper draft, the endings and `endings_test.py`. **The code must be committed before any use**, because the plan demands reviewed and committed code.

### 7.8 What is still to do, in order

The order comes from the owner (D83), the [blocker list](../experiments/X6_claim1/BLOCKERS.md) and the [runbook](../experiments/X6_claim1/RUNBOOK.md).

1. Finish the code review and repairs. Correct the plan: the settings sentence, and what happens after a wrong or empty depth map. Check that the stored errors behind the odds were made with the same settings. Commit.
2. Dry run on four scenes that are in no list (nine photos). Two readers, apart, judge whether the laser fits the photo.
3. Make cuts, masks and truth for all photos. Nobody looks at a photo or a value.
4. List missing scenes and commit the checksums of all files.
5. Measure the ruler error **once** and commit it, whatever it says.
6. Take out cut bands and count places, groups and map cells again.
7. Fill the empty slots of the plan: ruler values, bands, counts, model and code checksums.
8. Compute the odds again and tell the owner.
9. Freeze the paper draft and endings, and register the plan in a commit of its own.
10. Rehearse the steps on exposed photos (DDAD, Argoverse 2). The runbook puts this rehearsal at the start, before the dry run; the owner's order and the blocker list put it after registration. This should be settled.
11. Run the five models once on the fresh photos and commit the checksum of the predictions.
12. Score **once** and commit at once, whatever it says.

### 7.9 Stop rules

**There is no run, and the owner is asked, if in either set** ([protocol, section 5](../experiments/X6_claim1/PROTOCOL.md)):
- τ_total is above .025, or a bound cannot be read;
- fewer than 20 places measure the ruler, before or after bands are cut;
- no distance band is left, or on trucks none under 40 m;
- the bands left hold less than half of the scored truth cells;
- too many ruler scenes are missing (more than 1 place, or more than 5% of the scenes);
- fewer than 60 groups on foot or 30 map cells on trucks are left.

**Further stops**
- If a dry-run reader says "wrong" and no fault is found, nothing is measured and the owner is asked.
- If `x6_truth.py` must change after the ruler error is known, there is no run before the owner has been asked.
- A wrong or empty depth map halts the run and nothing is scored. This stands only in the runbook so far.
- There is no second run, no other random seed, and no reason given afterwards for a failed or mixed result.

### 7.10 The paper draft and the prepared endings

- **[PAPER_DRAFT.md](PAPER_DRAFT.md)** is draft 2 and is marked "NOT A RESULT". It currently carries ending B (shown on one set only) as a sample. Unknown values are named slots.
- **[PAPER_ENDINGS.md](PAPER_ENDINGS.md)** is version 3. It holds the wording for every outcome, so that the text cannot follow the result:

| Ending | Outcome |
|---|---|
| A | Holds on both sets |
| B | Holds on one set; not shown or not judged on the other |
| C | Holds on one set, refuted on the other |
| D1 | Holds on neither, refuted on at least one |
| D2 | Holds on neither, refuted on none |
| E | No run |

The stored output of `endings_test.py` says that all 1,089 pairs of outcomes lead to exactly one ending ([output](../code/endings_test.out.txt)). The reviews are [here](PAPER_DRAFT_REVIEW.md) and [here](PAPER_ENDINGS_REVIEW.md). Neither text is frozen; both will be frozen in the registering commit.

### 7.11 Data sets gathered

A separate session searched for data sets and finished at 15:19 EST. Its [full list](../DATASET_CANDIDATES.md) gives these totals:

| Group | Sets | Note |
|---|---:|---|
| Training candidates | 105 | 80 open to download now |
| Fresh test candidates | 71 | 46 open now, with 1,961 counted places |
| Need the owner (form, account or licence) | 46 | Named first: Realsee3D agreement, ZOD access e-mail, SYNS account |
| Rejected | 83 | Reasons given in the list |

A set never moves from training to test, and no depth model is run on a fresh candidate. Of the open laser sets, only TruckScenes and Wanderland clear 70 places without an action by the owner. No open set with laser or scanner depth at 0.1 to 3 m in 70 or more places was found, so claims about close range stay out (D41).

**Downloaded and complete**

| Purpose | Sets |
|---|---|
| Main test | TruckScenes, Wanderland (with raw photos), and the ruler-only scenes of both |
| Fresh, for later | Ropedia Xperience 2 (part), Q-Spatial++, SNAPMe, Pumpire-6k (part), EgoDepth-Bench (part), New England forest scans |
| Fresh, sample or tables only | InSpaceType, GOOSELoc |
| Training | Infinigen2 Flying Indoors (8,000 clips, 4,000 rooms), OctoSense, ORAD-3D, KUCL |
| Training, open question | EgoWalk (size not confirmed), THAB (unit not confirmed) |
| On disk, not to be used now | Real SANPO, which may show the same places as Wanderland (D31) |

The files lie on machine-local cluster storage without a backup, which may be cleared between semesters. The list keeps what is needed to fetch them again.

**Reserved or locked**

| Set | Rule |
|---|---|
| Wanderland, TruckScenes | No depth model before registration; both are used up by the one run |
| Ropedia Xperience 2 | Fresh and kept closed for a later indoor test. By the strict rule it has only 56 separate groups, and its accuracy is not stated (D49) |
| Oxford Spires, RealX3D/ZüriPano, Holo360D | Reserved, never to be opened; judged too small to confirm a 5% gain ([current state](../CURRENT_STATE.md)) |
| ETH3D scenes delivery_area, pipes, terrace | Locked ([brief](../context/DATASET_SESSION_BRIEF.md)) |

One lapse is on record: a checker averaged published results of five models over all ETH3D photos, 81 of them in locked scenes. No photo was opened, no number for a locked scene was shown, and nothing uses the average (D52).

The short table [DATASET_PROVENANCE.md](../DATASET_PROVENANCE.md) is out of date. It still calls ZEDD and RELLIS-3D "fresh until scored" and FIORD "in preparation"; all three have been scored and are exposed ([current state](../CURRENT_STATE.md)). It does not list the main-test sets.

### 7.12 The shared check for bad depth maps

**The fault (D79).** For about 5% of photo sizes, UniDepthV2's own code rounds a number wrongly and returns a depth map one pixel wide. Our scripts stretched such a map without a word, so the error looked normal but was wrong. A crash in the side test K22 brought it to light.

**What was affected.** All UniDepthV2 runs were checked by photo size:

| Run | Affected | Effect |
|---|---|---|
| K22 (small heads on two image encoders at new places) | 4 of 1,258 photos | Repaired before scoring |
| K23, part C | 2 of 402 photos | −17.5% instead of −17.6% without them; same verdict |
| Block A2 (narrow lenses), UniDepthV2 row | All 108 DIODE crops | Run again: crop effect .019 [−.016, .057] instead of .018 [−.019, .055]; still 0 of 5 models pass (D81) |
| Benchmarks, Gate 1 and Gate 2, main-test sizes | None | None |

**The cure (D93, merged at 16:23 EST).** One shared file, `depth_guard.py`, now stops a run if a map has the wrong shape or no usable value, and names the model and the photo. Nothing is stretched to fit. The UniDepthV2 repair sits in the same place. An independent review found nothing blocking.

**Evidence that nothing else moved.** Six models give bit-for-bit the same maps on unaffected sizes. Scoring Gate 1 and Gate 2 again from stored maps left all 17,240 lines unchanged ([output](../results/depth_guard/old_scoring_again.txt)).

**Limits** ([guide](../code/DEPTH_GUARD.md)). MoGe-3 could not be loaded, so it is untested. Three scripts of closed tests still stretch saved maps and must not be reused as they are. One bad map now stops a whole run, so each plan must say beforehand what then happens.

---

## 8. Multilevel training by groups of coupled weights

**Status, 2026-12-23, evening: there is no result yet.** The owner's idea (experiment **X11**) has an approved, frozen plan and a first version of the code. The code passes its own checks on made-up images. No method has been compared with another on real images, so nothing in this section says that the idea works or that it fails. The records used here end at 18:23 EST ([builder's notes](../experiments/X11_multilevel/NOTES_build.md), [GPU hours](../experiments/X11_multilevel/GPU_HOURS.md)).

This is a test on a small image classifier, not on a depth model. The measures are compute, seconds and classification accuracy, not the size error used in the rest of this report. Where a number comes from arithmetic and not from a run, it is marked (calc), as in the plan.

### 8.1 How it came about

| ID | Time (EST) | What was decided |
|---|---|---|
| **D92** | 15:56 | The owner narrowed the search for new methods to this one idea and set the conditions below |
| **D94** | 17:10 | The plan was ready after two reviews with nine blocking points. The record said that all nine were repaired |
| **D95** | 17:21 | This corrects D94: one of the nine was not properly repaired. A third review found five more faults, and all were then repaired |
| **D96** | 17:45 | The owner approved the plan: up to 40 GPU hours and a 31 MB download. The rules were frozen |

Sources: [decision log](../DECISIONS.md); [the owner's messages, word for word](../context/driver/OWNER_2026-12-23e.md).

The owner's conditions were:
- The main test on fresh data comes first. This idea gets only the time and GPUs that the main test does not need.
- Prior work is checked first, and the plan and its pass marks are written and independently reviewed before anything runs.
- The first goal is **faster parallel training at equal accuracy**. Better accuracy would be a separate claim with its own evidence.
- If grouping by coupling does not beat random grouping, the work stops and the owner is told.
- Nothing is applied to the depth models until the small test passes and the owner approves.
- The result is told in plain words: works, fails or unclear. The direction is kept open, because the owner expects much to depend on the implementation.

### 8.2 The idea in plain words

A neural network is a large set of adjustable numbers, called weights, arranged in artificial neurons. Two neurons are **coupled** when changing one changes the best value of the other. The idea is a repeating cycle ([specification, section 5](../experiments/X11_multilevel/SPEC.md)):

1. **Measure the coupling** between neurons from how their gradients move together. (A gradient says in which direction a weight should change to reduce the error.)
2. **Group** strongly coupled neurons.
3. **Train the groups in parallel**, one group per GPU, while each GPU treats the other groups as fixed.
4. **Adjust the leaders together.** A group's leader is the direction in which that group has just moved. A small joint calculation decides how far along its direction each group should go.
5. **Pass the correction down** to every weight, rebuild the full network, and repeat.

The owner also suggested repeating this at higher levels. The first test has one level of leaders only, because four leaders can already be solved together.

> **Illustration only: invented numbers, not a result.** Four weights a, b, c and d start at 0. The error is zero when a + b = 10 and c + d = 6. So a is coupled with b, and c is coupled with d.
>
> - **Coupled groups {a, b} and {c, d}.** The first GPU sets a = 5 and b = 5. The second sets c = 3 and d = 3. Put together, the sums are 10 and 6. One round is enough.
> - **Badly chosen groups {a, c} and {b, d}.** The first GPU sees b = 0 and d = 0, so it sets a = 10 and c = 6. The second GPU does the same job again with b = 10 and d = 6. Put together, the sums are 20 and 12, which is twice too far.
> - **Leaders.** If each group is told to go only half of its way, the sums are 10 and 6 again. The leader step has repaired the bad groups.
>
> The last point matters for the test. Leaders can repair bad groups and so **hide** the benefit of good ones. That is why the test also runs without leaders.

The plan contains one worked case whose theory is exact. It has four hidden clusters of 16 weights, with coupling 0.6 inside a cluster and 0.1 between clusters. The right groups need 4 cycles to cut the error 100 times. Groups that split every cluster evenly need 86 (calc), and a reviewer got 88 to 97 for 25 random splits ([specification, section 8](../experiments/X11_multilevel/SPEC.md); [fairness review](../experiments/X11_multilevel/REVIEW_fairness.md)). If the coupling is equal everywhere, no grouping can win ([theory design](../experiments/X11_multilevel/design_mechanism.md)). The open question is which case a real network resembles.

### 8.3 What exists already, and what would be new

The merged survey is in [PRIOR_WORK.md](../experiments/X11_multilevel/PRIOR_WORK.md). The three searches behind it are on [multilevel training](../experiments/X11_multilevel/prior_multilevel.md), [training parts in parallel](../experiments/X11_multilevel/prior_parts.md) and [coupling](../experiments/X11_multilevel/prior_coupling.md).

| Part of the idea | Already published |
|---|---|
| The cycle: change blocks in parallel, find the best mix of all their moves, repeat | Ferris and Mangasarian, 1994, for general smooth problems, without choosing blocks by coupling |
| Groups by coupling, outside neural networks | Linear models (2012), kernel models (2014, 2016), a power-grid problem (2016) and evolutionary computing (2014). They beat random or arbitrary groups in several tests, not in all |
| Parallel groups in networks | By layer (Lee and others, 2024) and by position (Filippova and others, 2025) |
| Leaders for weights that move together, in networks | Brokman and others, 2024. Training only the leaders failed there |
| Leader neurons chosen by coupling | Calandra and others, 2019, in networks with one hidden layer, without parallel groups |
| Multigrid over the layers (layer-parallel training) | Guenther and others, 2018. It splits the computation, not the weights |
| Independent subnet training | Yuan and others, 2019. Small random sub-networks are trained alone and merged |

**What would be new** is choosing the parallel groups of a neural network by measured coupling, giving those groups leaders in a repeated cycle, and comparing this fairly with random and layer groups at equal compute. The survey calls it "a new combination and a missing comparison, not a new principle". It puts the chance that this is unpublished at about 80%, which is a judgement. Theses, patents, paywalled and non-English work were hardly searched. Papers citing the nearest work were checked by title only. That must be completed before any published claim of novelty.

**Published warnings.** Random groups redrawn every round beat fixed groups in one study of mostly linear models. In small networks, clusters found from gradients held 0.6 of the connection strength, against 0.5 for random ones. One related method took 116 s per pass through the data on 4 GPUs, against about 40 s for ordinary optimisers.

### 8.4 Why it is hard to gain speed

- **The plain form has a low ceiling.** A GPU that trains only one of four groups still has to compute the whole network. Such a step costs 0.727 of an ordinary one, so four GPUs can be at most 1.38 times as fast as one GPU (calc).
- **So a cheaper step is tested too.** In the "cut" step, each GPU stores once what the other groups do and then computes only its own neurons. This costs 0.199 of an ordinary step (calc), plus preparation and leaders.
- **The strongest rival is probably local SGD.** Every GPU trains the whole network on its own images, and the copies are averaged now and then. Per update it needs less work than the cut groups. The groups must therefore reach the target in about 33 to 46% fewer updates, or about 20 to 40% fewer under assumed hardware speeds (calc).
- **When that could happen.** Averaging would have to lose a lot over long rounds while coupled groups hardly disturb each other. The [speed design](../experiments/X11_multilevel/design_speed.md) calls this the one place where the idea could win.
- **Total GPU time will probably be worse.** The cut groups use 1.5 to 1.8 units of work per update of all weights, against 1 for the rivals (calc). Only the clock time can win.

Source: [specification, section 4](../experiments/X11_multilevel/SPEC.md).

### 8.5 How the test is designed

The owner's page is [PLAN.md](../experiments/X11_multilevel/PLAN.md) and the exact rules are in [SPEC.md](../experiments/X11_multilevel/SPEC.md). A change needs a dated amendment before the data it concerns are seen. A change of marks, hour limit or data set needs the owner (D96).

**Data and network.** Fashion-MNIST is a public set of 70,000 small clothing photos in 10 classes, with an MIT licence. Of the 60,000 training photos, 50,000 are for training, 5,000 for tuning ("dev-A") and 5,000 for the target in the final runs ("dev-B"). The 10,000 test photos are scored once, for all final models together. The network has four equal trained layers and 9.86 million weights. There are 4 groups for 4 GPUs.

**What is compared**

| Code | Method | Purpose |
|---|---|---|
| **CP** | Groups by coupling | The owner's idea |
| **R1** | Random groups, redrawn whenever CP measures coupling | Main control |
| **R1b** | Random groups in their own best version, if that differs from the chosen one | Keeps the version choice from favouring CP |
| **R2** | Random groups, redrawn every round | A stronger random rival |
| **LY** | One layer per group | The comparison by layer that the owner asked for |
| **CP0, R0** | CP and R1 without the leader step | Show whether leaders hide the effect of grouping |
| **AN** | Groups that deliberately split the strongest pairs | Worst case, in the mechanism check only |
| **OR** | Ordinary training on one GPU | Baseline |
| **DP** | Data-parallel training: four GPUs share every step | Rival. Same mathematics as OR; only the clock differs |
| **LS** | Local SGD on four GPUs, in three forms | Probably the strongest rival |

All group methods get the same leader step. All methods get the same total compute, and the cost of measuring the coupling is charged to CP.

**Three versions, and no fourth**

| Version | Local step | How coupling is measured | Leader directions per group |
|---|---|---|---|
| **V1**, closest to the owner's wording | Full | Over all weights entering each neuron | 1 |
| **V2**, fast | Cut | As V1 | 1 |
| **V3**, fast and refined | Cut | Along each neuron's last move | 2 (early and late part) |

The version in which CP needs the least work on the development runs goes to the final. V1 costs about 1.8 times as much per update as V2 (calc), so it will probably drop out by cost. Its development ratio is still reported, if its coupling can be measured.

**The stages**

| Stage | Content |
|---|---|
| **0** | Eight checks of the code. A failure here says nothing about the idea |
| **1a** | Made-up problems with known groups, where coupling must win, and problems without groups, where it must not |
| **1b** | Does the mechanism exist in the real network? The answer is PRESENT, ABSENT or not resolved. It never stops the work |
| **1c** | Can the coupling be measured well enough? Groups are found on two separate halves of the images and compared. This runs before 1b |
| **2** | Target, budget and tuning: 45 runs each for CP, R1, LY and LS, and 46 to 49 for OR |
| **3** | Clock check on 4 real GPUs |
| **4** | Final runs from 20 to 40 new random starts, then the single scoring on the test photos |
| **5** | Timed race on 4 GPUs from 20 starts, only if grouping works |

In tuning and in the final runs, one GPU plays the four groups in turn. This is the same mathematics, but its time is never reported as a speed. Final accuracy, clock time, total GPU time and data sent between GPUs are reported for every method, as the owner asked.

### 8.6 The marks, fixed before any run

The **target** is ordinary training's accuracy minus 0.3 points. "Clear of chance" refers to one-sided 95% limits over paired random starts.

| Question | WORKS | FAILS |
|---|---|---|
| **1. Grouping:** compute needed to reach the target | Every kind of random groups needs at least 1.10 times the work of CP, with the lower limit above 1.00. CP's test accuracy is not worse than theirs (upper limit of the gap below 0.3 points). CP misses the target in at most 10% of the runs | Against at least one kind of random groups, the upper limit is below 1.10 |
| **2. Speed:** seconds on 4 GPUs, timed only if question 1 works | The fastest of OR, DP and LS needs at least 1.10 times the seconds of CP, with the lower limit above 1.00 against each of them. Test accuracy is not worse than OR's. CP misses the target in at most 2 of 20 runs | The upper limit is below 1.10 against at least one rival; or accuracy is shown to be more than 0.3 points worse than OR's; or CP already misses the target in tuning, in every version |

- **Extra conditions for FAILS.** The rival concerned must itself reach the target in all but 10% of the runs (2 of 20 in the race). For grouping, the coupling must also have been measured well enough at every measurement due before the target.
- **UNCLEAR** is everything else. If the groups lose or miss the target and the coupling could not be measured well enough, the word is UNCLEAR, not FAILS.
- A test that is cut short is "stopped, not finished", not a failure. If grouping does not work, speed is "not tested".
- One overall word follows from the two answers, and both answers are always printed beside it.
- If CP cannot reach the target, grouping is compared at a target 0.5 or 1.0 points lower, and this is said beside the word.
- Better accuracy is never claimed from this test, whatever the numbers.

**What the test can see.** If random groups truly need 20% more work, WORKS comes out in 99% or 86% of cases, for an assumed spread between runs of 0.15 or 0.25. If they need 10% more, it comes out in only 34% or 30%, so a gain near 10% cannot be settled. With no true gap, FAILS comes out in 95% or 67%. These are paper simulations with guessed spreads ([specification, section 11](../experiments/X11_multilevel/SPEC.md)). Allowing for luck in tuning, a reviewer put the 20% case at about 80 to 93%.

### 8.7 GPU hours

| Work | Planned GPU hours |
|---|---:|
| Stage 0, code checks | 0.5 |
| Stage 1, made-up problems and mechanism | 3.5 |
| Stage 2, tuning | 13.1 |
| Stage 3, clock check | 2.0 |
| Stage 4, final runs | 7.5 |
| **Sum if grouping does not work** | **about 27** |
| Models in their race settings, and the race itself | 3.3 + 4.0 |
| **Sum if grouping works** | **about 34** |
| Extra random starts, if results scatter a lot | 4.2 |
| **Worst case / hard limit** | **38 / 40** |

**Used so far: 0.172 GPU hours**, in eight short jobs. All were for building, on made-up data. Two of them failed because of a fault in the trial script, and they are counted ([GPU hours](../experiments/X11_multilevel/GPU_HOURS.md)).

The planned hours assume 2.5 minutes per run, which was a guess. In a trial on made-up images, five ordinary runs of the largest allowed budget took 45.5 seconds each on one GPU, against the limit of 150 seconds ([builder's notes](../experiments/X11_multilevel/NOTES_build.md)). The formal timing on the real images has not been done, and no new estimate of the hours is recorded.

### 8.8 What the reviews found, and what was repaired

| Review | Blocking points | Main findings |
|---|---:|---|
| [Fairness and statistics](../experiments/X11_multilevel/REVIEW_fairness.md) | 7 | One code check would often fail by chance. Noisy coupling could be mistaken for a bad idea. Random groups' best version could be left out. "Best setting" was not defined. The race was uneven and its clock was not defined. The test photos would have been used twice. Some outcomes had no word, or two |
| [Prior work and claims](../experiments/X11_multilevel/REVIEW_novelty.md) | 2 | The 1994 source of the cycle was missing and the nearest paper was described wrongly. The plan did not fit on one page and did not promise the four numbers the owner asked for |
| [The repaired text](../experiments/X11_multilevel/REVIEW_repair.md) | 5 | The coupling was weighted wrongly. The two halves shared images and so could agree on noise. The limits judged single pairs of neurons. Two lines could still say FAILS because of bad measurement. The owner's page hid the lower target |

The lead first recorded that all nine points of the first two reviews were cured, and then [corrected that](../experiments/X11_multilevel/LEAD_CHECK.md): the noisy-coupling point was not. The lead confirmed the first three findings of the third review with their own [made-up numbers](../experiments/X11_multilevel/lead_toy.txt):

- **Wrong weight.** With the right weight, the estimate correlates .95 and .94 with the exact coupling. As first written, it was .75 and .30.
- **Shared images.** Late in training, halves that share images agree better (.95) than separate halves (.88), so sharing hides noise.
- **Wrong limits.** Groups that were 100% right had halves that correlated by only .41. The old limit of .8 would have ended the test as "not measured".

The reviewer's second look passed the specification. It asked for four sentences in the owner's page, and these were put in. Marks, hours and the limit did not change in this last repair. The [answers to the first two reviews](../experiments/X11_multilevel/ANSWER_TO_REVIEWS.md) list every change and each place where the planner did something other than asked.

### 8.9 What has been built, and how it was checked

The code is in [code/x11](../code/x11/). It covers the training engine for all methods and the checks of Stage 0.

| Files | Job |
|---|---|
| [data.py](../code/x11/data.py), [net.py](../code/x11/net.py) | Data with file check and fixed split; the network |
| [coupling.py](../code/x11/coupling.py), [grouping.py](../code/x11/grouping.py) | Measure the coupling; form equal groups |
| [local.py](../code/x11/local.py), [leaders.py](../code/x11/leaders.py) | Training inside a group; the leader step |
| [team.py](../code/x11/team.py), [cost.py](../code/x11/cost.py) | Four GPUs, real or played in turn; counted work and data sent |
| [engine.py](../code/x11/engine.py) | A whole run of any method |
| [checks.py](../code/x11/checks.py), [faults.py](../code/x11/faults.py) | The code checks; planted faults that the checks must notice |

According to the [builder's notes](../experiments/X11_multilevel/NOTES_build.md):

- **Checks 1 to 7 of Stage 0 pass**, and so do two extra checks. They ran on the processor with made-up images. They cover, among other things, that groups with a single local step equal ordinary training, that the cut step starts with the right gradient, that the coupling estimate agrees with exact values, and that four processes give the same weights as four groups in turn.
- **All 15 planted faults are noticed.** One check first needed an extra limit, because the rule in the specification did not see a missing weight on a tiny network.
- **The work counter** agrees with the operations really done within 0.6%. One coupling measurement costs 17.5 or 15.5 units, against the plan's "about 19" and "about 16". A unit is one ordinary step with 512 images.
- **One fault was found and cured on the way.** Rounding noise could make four processes choose different groups than one process.
- **Nineteen readings of open points** in the specification are written down. They apply to all methods alike unless stated.

**Stage 1 was not built when these notes were written.** The [job list](../ACTIVE_JOBS.md) says that Stages 0 and 1 are being built, followed by two independent code reviews. No outcome of those reviews is recorded yet.

### 8.10 Early warnings from made-up images

These observations come from building, on random made-up images. They are exploratory, and the notes say that they tell nothing about Fashion-MNIST ([builder's notes](../experiments/X11_multilevel/NOTES_build.md)).

1. **Idle neurons collect in one or two groups.** Between 850 and 1,900 of the 6,272 neurons gave no signal in the measurement, and grouping put nearly all of them together. The measure of "clumps" can then look positive although there are none. A corrected number is now reported beside it, without a role in the marks.
2. **The coupling may be hard to measure.** The two halves agreed in 1 of 4 cases at the plain size, and in 3 of 4 after the planned repair step with four times more data. That step raises the cost of a measurement to 67.3 or 59.2 units.
3. **The leader factors sank to 0 to 0.2 late in the run** for the cut versions, for coupling and random groups alike. The groups' moves then overshoot.
4. **Measuring takes noticeable time.** One measurement took about 55 ms of coupling plus 60 to 75 ms of grouping. If the target is reached within a few seconds, that is much more than its share of the counted work.

### 8.11 What is not tested

**Not done yet:**
- the data loader on the real photos, and the real split;
- real communication between GPUs (only four processor processes with a tiny network were tried);
- the formal timing check (check 8), Stage 1 and everything after it;
- the timed race, which is not built.

**Outside this test by design:**
- other kinds of network (convolutional, transformer), other data sets, and depth models;
- 2 or 8 groups, overlapping groups, a single member as leader, and more than one level of leaders;
- groups of unequal size. Every coupling or random group holds exactly 392 neurons of every layer, so coupling groups cannot follow the layers.

A win over data-parallel training here would not carry over to networks that use each weight many times per image. Depth models are of that kind ([specification, sections 15 and 16](../experiments/X11_multilevel/SPEC.md); [speed design](../experiments/X11_multilevel/design_speed.md)).

### 8.12 The forecast

These are judgements written before any run, not results.

| Source | Coupling beats random groups | It also beats the rivals on speed |
|---|---|---|
| [Plan shown to the owner](../experiments/X11_multilevel/PLAN.md) | 1 time in 4 or 5 | Less than 1 in 10 |
| [Theory design](../experiments/X11_multilevel/design_mechanism.md) | About 1 in 5 | About 1 in 20 (against local SGD) |
| [Speed design](../experiments/X11_multilevel/design_speed.md) | About 1 in 4 | Below 1 in 10 |

The reasons given are that difficult directions are often spread over all neurons, that random groups are a strong rival, and that group steps are noisier than local SGD.

### 8.13 What happens next

**Next steps.** Finish and review Stages 0 and 1, commit the code, and run both stages when the main test needs nothing. The lead then reports to the owner after about 4 GPU hours. Tuning follows unless the owner stops it. If even perfect groups save less than 10% on the made-up network at every round length, the lead waits for the owner's answer. The lead also asks first if the timed runs are slower than planned.

| Outcome | What follows |
|---|---|
| **Both work** | Report, and propose a second small test with another kind of network and data set. No depth model without the owner's yes |
| **Grouping works, speed does not** | Both words are reported, and the owner decides |
| **Grouping fails or is unclear** | All runs stop. The owner is told which part broke: no clumps, coupling not measurable, groups still disturbing each other, leaders hiding the effect, or cost |
| **40 GPU hours are used** | "Stopped, not finished" |

A FAILS would speak only for this version, this network and this data set. The direction then stays open on paper, with a list of untried versions. The first lets each GPU also move the other groups along one direction while it trains its own, an idea from the 1994 method. The second gives each group a goal that assumes the others are doing the same job. The third is a set of variations such as overlapping groups and more levels ([specification, section 15](../experiments/X11_multilevel/SPEC.md)).

---

## 9. What we know, what is open, what comes next

### 9.1 What the work supports

1. **Part of the size error is not a limit of the photo.** Averaging models removes some of it, on exposed sets and on data fresh at the time (section 4).
2. **Existing predictions are close to used up.** Mixing, weighting or rescaling them again gave little in round 3 (section 4).
3. **Focal length is the largest part of the error that could be named, but no way to reduce it from one photo was found.** The true lens helps a lot on some sets and hurts on others, and every tested way to read a better one out of the models' own depth maps failed. Sharing one lens guess over photos of the same camera cut the ensemble's size error by 7.0% [2.3, 11.5] on ten exposed sets. That needs other photos of the camera, so it is an explanation and not a single-photo method (section 6, K53).
4. **Retrained size branches learned their training places.** They did much better on photos they had trained on than on held-out ones (section 5, K23).
5. **Objects pasted into a photo barely move the models' size estimate** (section 5, K2). This is a finding about these models. It does not show that using object size more would help.

### 9.2 What is still open

- Whether separately developed models share their size errors on fresh data (section 7).
- Whether grouping weights by coupling beats random grouping (section 8).
- Whether image encoders from outside the DINO family make different mistakes. Two tests could not be read (K3, K22).
- Whether more training places or more photos would help. The deciding runs were never trained (K24).
- Street panoramas with GPS (K11), tiles and bricks (K18) and regional size votes (X1.4). They were stopped or never started, so they have no verdict.

### 9.3 Next steps, in the owner's order

1. **Main test:** finish the reviews, commit the code, dry run, measure the laser's own error once, tell the owner the odds, register, then run and score once. The full list is in section 7.8. If the laser's error is above .025 in either set, there is no run and the owner is asked.
2. **Multilevel training:** finish and review the code, then run the first stages when the main test needs no GPU. The owner gets a report after about 4 GPU hours.
3. **A smaller, faster model that copies the ensemble:** a one-page plan after the main test is registered. No training before the owner has seen it.

A further line of work is prepared but not started: a [research prompt](PROMPT_REASONED_IDEAS.md) for following up the owner's separate file of reasoned ideas.

### 9.4 Decisions only the owner can make

None of these blocks the active work, by the records.

- Licences, forms and accounts for data sets that need them, for example Realsee3D, ZOD and SYNS.
- The licence of Depth Pro 2, the terms of Objectron, DROID, Amazon Berkeley Objects and the Zillow floor plans (D20), and a manual browser download of HOI4D (no form or account needed).
- The author line of the paper.
- Whether to clean the local Git history. Three run-config files committed in b66b176 (12:04) contain the cluster account name in the folder paths they list. It was removed in 9ca7b80 (13:11), but every commit in between still holds it; the current files do not (D52).

### 9.5 Known faults in the records

These were noticed while writing this report and have not been repaired.

- [CURRENT_STATE.md](../CURRENT_STATE.md) and [ACTIVE_JOBS.md](../ACTIVE_JOBS.md) mix old and new entries. For example, the first still calls K16 "on hold", while D74 closed it untested.
- [DATASET_PROVENANCE.md](../DATASET_PROVENANCE.md) still calls data fresh that have since been scored.
- Section 7.5 of [FINAL_REPORT.md](FINAL_REPORT.md) counts the exploration track as of 13:00 and is out of date.
- K13c was accepted to run after K2, but no run, closing or stop is recorded.
- [FAILED_HYPOTHESES.md](../FAILED_HYPOTHESES.md) lacks several later rejections, among them K13 and K25.
- The runbook and the owner's order disagree on when the main test's rehearsal takes place (section 7.8).
- `DepthModelMax_Research/README.md` still calls the V4 candidate A1 the lead candidate, although later reviews say its gains did not carry over.

---

## 10. Where everything is

| What | File or folder |
|---|---|
| Mission and rules | [RULES.md](../RULES.md) |
| Every decision, in order | [DECISIONS.md](../DECISIONS.md) |
| Verdicts, one line per experiment | [EXPERIMENT_LEDGER.jsonl](../EXPERIMENT_LEDGER.jsonl) |
| Closed ideas | [FAILED_HYPOTHESES.md](../FAILED_HYPOTHESES.md) |
| Novelty checks | [NOVELTY_LEDGER.md](../NOVELTY_LEDGER.md) |
| Stopped work and how to resume it | [STOPPED_2026-12-23.md](../experiments/STOPPED_2026-12-23.md) |
| Full text of the ideas | [context/driver/](../context/driver/) |
| Protocols, notes and results | [experiments/](../experiments/) |
| Report on the registered rounds | [FINAL_REPORT.md](FINAL_REPORT.md) |
| Numbers of that report with their sources | [NUMBERS.md](NUMBERS.md) |
| Paper draft and prepared endings | [PAPER_DRAFT.md](PAPER_DRAFT.md), [PAPER_ENDINGS.md](PAPER_ENDINGS.md) |
| Data sets considered | [DATASET_CANDIDATES.md](../DATASET_CANDIDATES.md) |
| Code | [code/](../code/) |
| Handover for a new session | [HANDOFF.md](../HANDOFF.md) |

