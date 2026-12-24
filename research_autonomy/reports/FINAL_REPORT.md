# Metric scale from a single photo: a negative and diagnostic study

Report of 2026-12-23 on the registered rounds, which are finished. AI agents did the work and the checks (section 2). What could not be checked is listed in section 10.

Every number below is listed with its source file in [NUMBERS.md](NUMBERS.md). `python reports/check_numbers.py` checks that list against the files.

---

## 1. Abstract

Models that predict depth from one photo get shapes mostly right and size often wrong: the whole scene comes out too near or too far. We asked whether a new method that sees only the photo can reduce this size error.

- **Part of the error can be removed.** On seven public benchmark sets, averaging five models cut the size error by 22.7% [17.6, 27.1] against the best single model of our fixed list, chosen on the other data sets. That interval keeps the chosen models fixed. If the choice may change in every draw, it is [10.1, 33.2], still above the bar of 10%. Against one fixed model the cut was smaller: 15.6% [9.6, 20.3] over MetricAnything and 12.8% [2.9, 22.7] over Depth Pro 2 H, the best single model in the published results. Both intervals were computed later. So that part of the error is not true ambiguity in the photo.
- **A fixed average of four models held up on fresh data.** On 338 images from 70 sites in three data families it had 16.5% [5.2, 27.6] less size error than MetricAnything, the comparison model we had fixed in advance. Averaging is a known technique. This confirms it on new data. It is not a new method. Its lead over UniK3D, the best single model on those images, is not established: 8.1% [-8.2, 21.1].
- **We did not find a new method that beats this average.** We wrote down 51 ideas and tested 33 of them cheaply. None led to a method. Three further attempts to read real-world size from the photo with other AI models also failed their first check.
- **Two training or labelling routes failed.** Labels made from several views of a scene did not reach our bar outside one data set. A small retrained size branch was 40.1% [22.6, 58.1] worse than the model it started from.
- **A larger size branch, trained on seven data families, failed its test too.** Two of its three conditions held. It cut MoGe-2's size error on the seven exposed sets by 11.1% [7.3, 14.9]. But it does not clearly beat MoGe-2 with every scene simply moved 4% farther: 3.8% [-1.3, 8.4]. Most of the gain comes from KITTI. Without KITTI it is 3.4% [-0.9, 7.4].

By a rule fixed on 2026-12-23, the registered search for a new method that sees only the photo stops here. So this report is a negative and diagnostic study. A separate exploration track goes on by a later instruction of the owner (section 7.5).

---

## 2. Words used in this report

### Who did the work

AI agents (language models) planned the research, wrote the code, ran the tests and wrote this report. Three roles appear below:

- **The reviewer** is an AI agent that wrote the directives and ruled on unclear cases. The files call it "the driver".
- **Checkers** are other AI agents. They ran tests again, mostly with their own code, and tried to overturn the results.
- **The owner** is the person who set the mission.

An "independent" check here means a separate AI agent, not an outside person. Our records show no review of the results by any person outside the project.

### Terms

| Term | Meaning |
|---|---|
| Metric depth | Distance from the camera in metres, for each pixel |
| Size error, written \|e\| | For each pixel take ln(predicted depth / true depth). Take the median over the image, then drop the sign. 0.10 means the scene is about 10% too near or too far. Lower is better |
| Gain | Cut in average \|e\| in percent, against a named model. Negative means worse. It is worked out from the averages over the full sample |
| [a, b] | 95% interval from resampling sites; the data sets stay fixed. Exceptions: in 6.2 each image of NYUv2, DDAD and iBims-1 counts as its own site, and the common-origin values redraw models; and section 6.7 |
| Site | One place or scene. Images of one site are not independent |
| Raw | The prediction is scored as it is |
| Aligned | The prediction is first rescaled to match the truth. This hides size error and leaves shape error |
| AbsRel | Mean of \|predicted - true\| / true |
| Unknown camera | The model gets only the photo |
| Known camera | The model also gets the true focal length |
| Focal length | How strongly the lens magnifies. Models that do not know it must guess it, and a wrong guess moves the whole scene |
| Teacher and student | A student model is trained on the outputs of teacher models |
| Seed | One training run with its own random start. Several seeds show how much luck matters |
| Ceiling | The best a method could reach if it were handed part of the truth. Not a usable result |
| The ensemble | Our fixed average of four models: MetricAnything, FoundationGeo-1.1, UniDepthV2-L and UniK3D-L. At each pixel it takes the average of the log depths, with equal weights |

**Unless a line says otherwise, every result is raw, with unknown camera.**

### How strong is each result?

| Label | Meaning |
|---|---|
| **REGISTERED, FRESH** | The rule was written first. The data had not been used in this project before. Only one test has this label |
| **REGISTERED, EXPOSED** | The rule was written first, but the data are public benchmarks or were used before. Good for rejecting ideas, weak for claiming success |
| **EXPLORATORY** | Chosen or computed after seeing results. A hint, not a finding |

---

## 3. The question

The mission asks for a new, general method that improves metric depth from one photo, starting from MoGe-2 ViT-L. It has to keep the shape of the scene right, work on new kinds of data, and be new.

We narrowed this to size error for one reason. A published study of 12 models found that 79.3% of the failures it examined were pure size errors (DIMED, arXiv 2611.20518).

The questions, in order:

1. Is the size error fixed by the limits of a single photo, or can some of it be removed?
2. If some can be removed, does that hold on fresh data?
3. Can one model, or one new source of information, do better than averaging existing models?

---

## 4. What was already known

We read these papers through a reading tool and summaries, mostly not in full. Their numbers are theirs. We did not reproduce them.

| Work | What it shows | What it leaves open |
|---|---|---|
| DIMED (2611.20518) | 12 models on seven benchmarks. Most failures are size errors. Failures are partly shared: within a scene, the failure flags of different models correlate at about .24 (HAMMER, DIODE), and at least 6 of the 12 models fail on 7.8% of the images, counting data sets equally. These figures are with known camera. On those shared failures, 99.5% (HAMMER) and 82% (DIODE) of the failing models err in the same direction. MoGe-2 has raw AbsRel .157 with unknown camera and .136 with known camera | Not fully open, as an earlier version of this table said: that size errors point the same way is already shown there. What we add is how strongly log size errors move together with **unknown** camera, and what averaging gains |
| MAGE (2612.17342) | A separate size branch plus labels from objects of known size. Its AbsRel falls from 14.70 to 10.88 percent; the step to 12.64 comes from retraining the size branch on existing data alone | No code or weights released. By a checker's reckoning its lead over the best public model is about 8.5% on six shared sets |
| Zsoldos (2612.32398) | Cropping the top instead of the bottom of a photo moves MoGe-2's size by 15.7% although the depth is unchanged | How to correct for it |
| Metric from Human (NeurIPS 2024) | People painted into a photo can serve as a ruler | Objects other than people, measured against true depth |
| UniMetric (2610.16945) | Object sizes from a language model can set the scale of many frames | It drops sharply with a single object |
| ORBIT++ (2608.22039), ViPE | A single-photo model can put a video reconstruction on metric scale | |
| StableDepth, AerialMetric (2606.29716), MetricScenes (2606.02379) | One metric scale per scene can be used as a training label | |
| Distill Any Depth (2502.19204) | For relative depth, choosing among teacher models works better than averaging them | Metric size |

**Not found in our searches.** This is not proof that it does not exist:

- a single-photo student that beats the full average of its own teachers without metric truth;
- the size error of inserted objects that are not people, on photos with true depth;
- turning a language model's votes on "which photo is farther" into metric scale;
- giving the true focal length to the teacher models only.

---

## 5. Data and protocol

### 5.1 Which data are fresh, exposed or locked

| Data | Size used here | Status | Used for |
|---|---|---|---|
| Seven benchmarks: NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER | 4,325 images | Exposed | Most tests |
| Seven training families of the larger size branch (6.8) | 41,068 views before 2,538 were dropped, 2,735 sites | Training data. 440 of the sites were held out | Training, stopping and the family check of section 6.8 |
| ARKitScenes, Argoverse 2 | 800 and 799 video frames, 20 sites each | Exposed; also training data of the models | Multi-view test, idea screening |
| TUM reference set | 215 images | Exposed | Checking our setup against published numbers |
| ZEDD | 46 images, 46 sites | Fresh until 2026-12-23. **Now exposed** | Fresh-data test; reported again in 6.8 |
| RELLIS-3D | 200 images, 20 time blocks, one campus | Fresh until 2026-12-23. **Now exposed** | Fresh-data test; reported again in 6.8 |
| FIORD | 92 images, 4 scenes, one campus | Fresh until 2026-12-23. **Now exposed** | Fresh-data test; reported again in 6.8 |
| Oxford Spires, RealX3D/ZüriPano, Holo360D | Not scored | Reserved, unopened | Nothing: too few sites (section 10) |
| ETH3D scenes delivery_area, pipes, terrace and the other locked groups of an earlier campaign | 81 ETH3D images removed | **Locked, never scored here** (but see fault 9 in section 10) | Nothing |

"Fresh" means not used by us and not named in the training lists that we read for these models. It does not prove that the models never saw the places.

### 5.2 How a score is made

- For each image: the median over valid pixels of ln(predicted / true), then its size without sign.
- Images are averaged within a site, sites within a data set, and data sets equally. So a large set cannot dominate. The two tests of section 6.2 average images within a data set, then data sets equally. The first check of section 6.7 pools its 100 images.
- **Intervals** resample sites:
  - 1,000 draws for the averaging test and for the fixed ensemble on the seven sets (6.2);
  - 2,000 draws for the fresh-data test, the multi-view labels, the small size branch, the narrow-lens check and the ideas of section 7 (4,000 in some of the checks);
  - 2,000 draws of models, not sites, for the question of shared origin at the end of 6.2;
  - in section 6.7, 4,000 draws of single images, not sites. Those intervals are probably too narrow;
  - 10,000 draws for the larger size branch (6.8). There, neighbouring frames of NYUv2 and DDAD are pooled into one site, DIODE is split by scan, and HAMMER by physical scene.
- **MoGe-2's average error on the seven sets is .146, .145 or .141** in sections 6.2, 6.6 and 6.8. The photos are the same. What differs is mainly how they are grouped into sites. Section 6.2 also uses the published predictions, not our own runs.
- **Point values** come from the full sample. For two gains the project's files print the middle of the resampled values instead: 12.3 where this report has 12.4, and 33.0 where it has 33.3.
- True depth is used only for scoring. No method receives a scale taken from the truth, except where a line says "ceiling".
- **Setup check.** Our runs match the published per-image results on 215 images for six models with unknown and known camera. All 12 comparisons passed, with a median difference of .0002 to .0007.

### 5.3 Known overlap with training data

- All four models of the ensemble, and MoGe-2, list both Argoverse 2 and ARKitScenes as training data.
- DDAD is listed training data for MetricAnything. So is a synthetic copy of KITTI. The ensemble's errors on DDAD are therefore not held-out errors, and on KITTI they are doubtful.
- ZEDD, RELLIS-3D and FIORD are not named in the lists we read for these five models. Parts of two of the papers (MetricAnything and UniK3D) were read only through summaries.

---

## 6. Results

### 6.1 Summary

![Main comparisons with intervals](fig_main_results.png)

Row 9 of the table is not in this figure. It has its own in section 6.8.

| # | Test (name in the files) | Result, gain in % | Sample | Label | Verdict |
|---|---|---|---|---|---|
| 1 | Average of five models against the best single model of our fixed list, chosen on the other sets (R1.0) | 22.7 [17.6, 27.1] | 4,325 images, 7 sets | REGISTERED, EXPOSED | Passed |
| 2 | Fixed ensemble against MetricAnything (Block A) | 12.4 [5.4, 18.1] | 4,325 images, 7 sets | REGISTERED, EXPOSED | No bar was set. The four members were picked on these same data, so this number is flattering |
| 3 | Fixed ensemble against MetricAnything (Gate 1) | **16.5 [5.2, 27.6]** | 338 images, 70 sites, 3 families | **REGISTERED, FRESH** | **Passed** |
| 4 | Multi-view labels against the ensemble (Gate 2) | ETH3D 30.8 and 46.6; ARKit 11.2; Argoverse -439 | 1,972 images, 50 scenes | REGISTERED, EXPOSED | Not passed |
| 5 | Small retrained size branch against MoGe-2 (Block D) | -40.1 [-58.1, -22.6] | 7 sets, 3 seeds | REGISTERED, EXPOSED | Failed |
| 6 | 33 cheap ideas (round 3) | See section 7 | 14 to 928 scenes each | REGISTERED, EXPOSED, with exceptions (7.2) | None led to a method |
| 7 | Do narrow lenses explain the errors with known camera? | 0 of 5 models | 709 images | REGISTERED, EXPOSED | Rejected |
| 8 | Three new sources of size (Block B) | All stopped at the first check | 100 images, 10 families | REGISTERED, EXPOSED | Stopped |
| 9 | Larger retrained size branch (Block C1) | 11.1 [7.3, 14.9] over MoGe-2; **3.8 [-1.3, 8.4] over MoGe-2 plus one constant** | 4,325 images, 7 sets; 274 held-out sites of the training families; 3 seeds | REGISTERED, EXPOSED | **Failed**, 2 of 3 conditions held |

### 6.2 Some of the size error can be removed

REGISTERED, EXPOSED. Files: `experiments/R1/r10_dimed.json`, `R1_0_RESULT.md`. No models were run: this uses the per-image results that DIMED published.

| Predictor, unknown camera, raw | Average \|e\| |
|---|---:|
| MoGe-2 | .146 |
| Best single model of the fixed list, chosen on the other sets | .126 |
| Average of five models (MoGe-2, FoundationGeo, Depth Pro 2 L, UniDepthV2-L, UniK3D-L), equal weights | **.097** |
| Average of eight models, equal weights | .108 |
| Weights learned on the other sets | .103 |

- The five-model average gains 22.7% [17.6, 27.1] over the best single model of the fixed list. The bar was 10%. The registered interval keeps the chosen models fixed. A later recount that repeats the choice in every draw gives [10.1, 33.2] (`code/driver_x8/x8_recount.py`). Its lower end is only just above the bar.
- **How that comparison model was chosen.** The list had eight models. For each data set we took the model that did best on the other six. That was MetricAnything for six sets and FoundationGeo for DDAD. The best single model in the published results, Depth Pro 2 H (.112), was left out of the registered list. The list held only its smaller L version.
- **Against one fixed model the gain is smaller:** 15.6% [9.6, 20.3] over MetricAnything (.115) and 12.8% [2.9, 22.7] over Depth Pro 2 H. Both intervals were computed later.
- **The five models are not five separate families.** UniDepthV2 and UniK3D come from the same research group. FoundationGeo starts from other weights (DINOv3), but it uses MoGe's decoder, losses and most of its training data. Counted by shared weights or maker they are four families (`experiments/X6_claim1/LINES_RESULT.md`).
- Equal weights beat learned weights (18.0% [12.1, 22.9]).
- The models' errors are only partly shared: their correlation within a set averages .48, from .25 on DIODE to .78 on HAMMER.
- **What this means.** The average sees only the photo. So the error it removes was not forced by the photo.

EXPLORATORY (`experiments/R1/r10c_camera_size.json`): much of the gain comes from better guesses of the camera. Against MoGe-2 the average gains 33.3% [27.2, 38.9] with unknown camera, but 10.0% [0.8, 17.4] with known camera.

**The fixed ensemble.** From each family of models whose weights we could use, we took the version with the lowest error on these seven sets, and never changed the choice again. One member, MetricAnything, started from MoGe-2's weights, and two members, UniDepthV2 and UniK3D, come from the same research group. On the same sets the ensemble scores .101 against .115 for MetricAnything, a gain of 12.4% [5.4, 18.1]. It is worse than MetricAnything on ETH3D (.107 against .101) and DDAD (.088 against .069). An average of two arbitrary models usually loses to its better member: -9.5% on average over 171 pairs. Averaging helps when the models are about equally good (`experiments/R2/a_dimed.json`).

A claim we had to drop: we thought models must be built independently for averaging to work. The plan asked for two versions of the test, both after accounting for how correlated the errors are. With FoundationGeo as its own family the effect is -1.1 points [-3.6, 0.8]. With FoundationGeo counted as a MoGe model it is -2.3 points [-4.5, -0.3], which excludes 0. With the line table fixed first, computed later, it is -4.2 [-5.6, -2.3]. All three are points of gain per standard deviation of the label, and the intervals redraw models, not sites. The answer depends on the labels, so we dropped the claim (`experiments/R2/a_dimed.json`, `A_RESULT.md`).

### 6.3 The fixed ensemble on fresh data

REGISTERED, FRESH. Files: `experiments/R2/gate1.json`, `GATE1_RESULT.md`, `PANEL.md`. The data and rules were committed first (ebe7df5). Scoring was done once (5fcc649). The rule asked for at least 8%, an interval above 0, and no family more than 5% worse.

| Family | Images / sites | MetricAnything \|e\| | Ensemble \|e\| | Gain, % |
|---|---|---:|---:|---:|
| ZEDD | 46 / 46 | .291 | .251 | 13.6 [-2.3, 27.3] |
| RELLIS-3D | 200 / 20 | .171 | .136 | 20.5 [9.8, 32.6] |
| FIORD | 92 / 4 | .127 | .105 | 17.7 [-13.5, 51.9] |
| **All, families equal** | 338 / 70 | **.196** | **.164** | **16.5 [5.2, 27.6]** |

- Raw AbsRel also falls, from .223 to .190: 15.2% [7.7, 22.5].
- Shape did not get worse. Aligned AbsRel, ensemble against MetricAnything: .051 and .060 on ZEDD, .102 and .125 on RELLIS-3D, .058 and .062 on FIORD.
- Seven side analyses fixed beforehand give gains of 14.8 to 19.3%. Without RELLIS-3D the interval touches zero: 14.8% [-0.7, 29.3].
- **The cause is not just a better camera guess.** MetricAnything given UniK3D's focal length does worse: -19.4% [-32.4, -7.5].

EXPLORATORY, computed after scoring (`experiments/R2/gate1_post.json`):

| Ensemble against | Gain, % |
|---|---:|
| UniK3D, the best single model here (.178) | 8.1 [-8.2, 21.1], **not established** |
| MoGe-2 | 30.3 [17.9, 40.4] |
| FoundationGeo-1.1 | 17.3 [-0.6, 31.9] |
| UniDepthV2 | 27.3 [20.9, 32.9] |

- No single model wins twice. UniDepthV2 is best on ZEDD, FoundationGeo on RELLIS-3D, MoGe-2 on FIORD. Someone who knew this in advance would reach .154, which is better than the ensemble.
- **Errors stay large.** On ZEDD the ensemble's average size error is still .251.

### 6.4 The true focal length usually helps, but not always

EXPLORATORY for the fresh families, since it was computed after scoring. The other rows are side results of the multi-view test.

| Data | Change in the ensemble's \|e\| when given the true focal length, % | Source |
|---|---:|---|
| ETH3D (10 scenes) | 25.3 [9.1, 37.7] better | `gate2_eth3d.json` |
| ARKit video (20) | 21.0 [15.0, 26.3] better | `gate2_arkv.json` |
| Argoverse 2 (20) | 11.2 [4.2, 18.4] better | `gate2_av2.json` |
| FIORD (4) | 22.5 [8.1, 27.3] better | `gate1_post.json` |
| ZEDD (46) | 18.1 [-14.3, 41.8] better, interval includes 0 | `gate1_post.json` |
| RELLIS-3D (20) | **152 [130, 180] worse** | `gate1_post.json` |

- **Over the three fresh families together the true focal length makes the ensemble 28.1% worse [11.4, 49.3].** That loss comes from RELLIS-3D alone: one campus and one camera.
- On RELLIS-3D all five models place the scene too far once they get the true focal length. We first wrote that two errors cancel there, one in the camera and one in the size. That went too far. When the focal length is given, the depth error *is* the size error, so "too large a size" only says the same thing again.
- We tested one explanation, narrow lenses (REGISTERED, EXPOSED, **known camera**, `experiments/R4_final/A_lens/result_repaired.json`). On 709 images, cropping to half the view angle moved predictions by .019 to .075. (Corrected on 2026-12-23 from .018: UniDepthV2 had returned broken maps for one of the seven sets; see `A_lens/RESULT.md`.) The rule asked for at least .10 in at least 4 of 5 models. It also asked that the crop beat a painted-border control and that error grow with narrower lenses across images. 0 of 5 models passed. **The RELLIS-3D error remains unexplained.**

### 6.5 Labels from several views of one scene

REGISTERED, EXPOSED. Files: `experiments/R2/gate2_*.json`, `G2_RESULT.md`. The hope was to make better training labels from many photos of one scene without true depth. Two steps were tried: share one size over all views, then also use the focal length measured by 3D reconstruction from the photos.

| Family | Scenes / images | Ensemble \|e\| | Shared size | Shared size and measured focal | True focal in place of measured | Gain of the third column, % |
|---|---|---:|---:|---:|---:|---:|
| ETH3D indoor | 5 / 161 | .093 | .066 | .064 | .064 | 30.8 [0.6, 49.5] |
| ETH3D outdoor | 5 / 212 | .136 | .108 | .073 | .073 | 46.6 [25.8, 58.5] |
| ARKit video | 20 / 800 | .109 | .111 | .097 | .098 | 11.2 [-0.8, 21.7] |
| Argoverse 2 | 20 / 799 | .026 | .134 | .141 | .134 | -439 [-1005, -53] |

The bar was 15% in one indoor and one outdoor family. Only the two halves of ETH3D reach it, with five scenes each from one source. Read word for word, that would be a pass. But the protocol had said beforehand that ETH3D has too few scenes to carry the outdoor claim alone. The reviewer ruled **not passed**, and the planned student model was dropped.

**Why it failed**

- Views of one room often share the same error. On ARKit sharing the size made it 1.6% larger (gain -1.6% [-10.7, 4.3]), which is not established. On ten ETH3D scenes it helped: 23.8% [12.4, 35.8].
- Reconstruction often fails on ordinary video. It placed 359 of 373 ETH3D frames, but 418 of 800 ARKit and 553 of 799 Argoverse frames.
- On Argoverse there was little to fix (.026). Sharing one size over a scene, taken from reconstructions that often failed, raised the error to .134 by itself: -413.6% [-963.8, -45.4]. With the true focal length it stays at .134: -412.3% [-963.4, -45.7]. The measured focal length added only a little more (.141).

### 6.6 A small retrained size branch

REGISTERED, EXPOSED. Files: `experiments/R2/block_d.json`, `D_RESULT.md`. We copied the part of MoGe-2 that sets size and retrained it, leaving the shape part untouched. This follows the idea of MAGE. Training used 16,540 views from 849 sites, from two data sets with two camera types. Three seeds.

| Benchmark | MoGe-2 \|e\| | Retrained \|e\| | Gain, % |
|---|---:|---:|---:|
| NYUv2 | .059 | .087 | -48.5 [-60.0, -37.7] |
| KITTI | .199 | .073 | 63.1 [56.8, 68.7] |
| ETH3D | .095 | .336 | -253.9 [-386.7, -145.8] |
| iBims-1 | .127 | .216 | -70.1 [-110.0, -34.8] |
| DDAD | .122 | .117 | 3.8 [-0.6, 7.7] |
| DIODE | .195 | .437 | -123.4 [-176.6, -60.7] |
| HAMMER | .216 | .153 | 29.5 [12.4, 42.4] |
| **All seven, equal** | **.145** | **.203** | **-40.1 [-58.1, -22.6]** |

- The three seeds agree: .206, .202 and .200.
- We looked for a bug and found none. The branch learned its training sites.
- **New scenes from its own two training sets** (EXPLORATORY, because the registered scoring named only the benchmarks): -17.8% [-34.3, -4.0] on new ARKit scenes, -40.6% [-61.1, -21.8] on ARKit video frames, and 13.7% [1.1, 23.5] on new Argoverse 2 drives.
- **This does not show that the MAGE idea fails.** Our data were much narrower, and three quarters of the training views were random zooms.

### 6.7 Three new sources of size

REGISTERED, EXPOSED. Files: `results/r4_B/score/*.json`, `experiments/R4_final/B_sources/RESULT.md`. Recombining the same models had stopped paying off. So we asked whether another kind of AI model could read size from the photo with *different* errors.

1. **An inserted ruler.** An image editor adds a person or a door. Their height is roughly known. This is a published idea and was tested only for its information.
2. **Comparing photos.** A language model that can see says which of two photos shows the farther centre. The other photo has a known distance.
3. **Real objects.** A language model names objects in the photo and gives a range for their real height.

The first check used 100 images, 10 from each of ten families. A source had to have errors at most 1.5 times as spread out as the ensemble's, a correlation with the ensemble's errors of at most .3, and enough coverage.

| Source | Images covered | Spread (limit 1.5) | Correlation (limit .3) | Result |
|---|---:|---:|---:|---|
| Inserted person or door | 55% | 1.39 [0.98, 1.88] | **.63** [.45, .75] | Stopped |
| Comparing photos, Molmo3-4B | 98% | **3.34** [2.55, 4.99] | .19 [-.08, .40] | Stopped |
| Comparing photos, Qwen3.5-9B (reported only) | 100% | **3.85** [2.74, 5.88] | .19 [.05, .32] | Stopped |
| Real objects with size ranges | 32% | **1.82** [1.50, 2.42] | **.79** [.56, .89] | Stopped |

![Spread and correlation of the scale sources](fig_scale_sources.png)

- Three checkers (AI agents with their own code) tried to overturn the stops and could not.
- **Earlier versions also stopped.** The protocol asks for them to be shown (spread / correlation). Inserted person or door: first version 1.76 / .23, word-for-word rules 2.07 / .10, people only .95 / .84. Real objects: first version 2.87 / .56.
- The ensemble itself orders photos by distance better than the language models do: 93.8% of 2,138 pairs right, against 88.8% for Molmo and 85.3% for Qwen (EXPLORATORY).
- Real objects: two likely reasons, found afterwards (EXPLORATORY). First, object size is measured with the ensemble's own geometry. When its focal length and depth are wrong together, the object still looks the right size. Second, the language model gave confident wrong sizes, for example .70 to .75 m for standing tables. The first reason is not the whole story: with the true focal length the source still stops (1.31 / .57).
- The second stage was never run. The 197 sites set aside for it were not scored for these sources.
- **Allowed conclusion:** these three sources, as built, do not improve this ensemble. **Not allowed:** "nothing in a photo can".

### 6.8 A larger retrained size branch

REGISTERED, EXPOSED. Files: `results/r4_C1/verdict.json`, `audit.json`, `corr.json`, `leaks.json`, `experiments/R4_final/C1/RESULT.md`. Called C1 below. Scored once, on 2026-12-23.

**C1 failed its test.** Two of the three conditions held. The third did not: C1 does not clearly beat MoGe-2 plus one constant.

| It passes only if all three hold | Result | Holds? |
|---|---|---|
| Lower \|e\| than MoGe-2 on gate sites in at least 5 of 6 families (CARLA is reported, not counted) | 5 of 6. Hypersim is worse | Yes |
| At least 8% lower \|e\| on the seven benchmarks, interval above 0 | 11.1% [7.3, 14.9], from .141 to .126 | Yes |
| Better than MoGe-2 plus one constant correction, interval above 0, for both versions of the constant | 3.8% [-1.3, 8.4] and 3.3% [-2.0, 8.1] | **No** |

"One constant" means that every prediction of MoGe-2 is moved farther by the same factor. The factor was fitted on the stopping sites. It is .0407 in ln units, about 4%. The second version, .0469, was fitted at MoGe-2's normal setting, for two families by an estimate only.

**What it tests.** Whether the size branch of section 6.6 works when it is trained properly: more kinds of data, a lower learning rate (the published one, or four times that in the winning setting), and stopping early by error on sites kept out of training.

**Design, fixed before any gate-site or benchmark score** (`experiments/R4_final/PROTOCOL.md`, Amendments 1 to 6). "Gate sites" are the held-out check sites. Interim errors on the stopping sites were already known when Amendment 4 was written: they had gone from .164 to .116 (`context/driver/R4_rulings.md`).

- MoGe-2 with a separate copy of its image encoder for size. Shape stays frozen.
- 41,068 views from seven data families, before 2,538 were dropped by a quality rule. Split by site: 2,295 for training, 165 for stopping, 275 for the held-out check (`c1_training_data.csv`).
- Three settings, differing in learning rate or data mix. The best one, chosen on the stopping sites only, is run with three seeds.
- **Setting (b) won**, with .1036 on the stopping sites against .1053 for (c), .1059 for (a) and .1641 for MoGe-2. Its own three seeds range from .1020 to .1036. So (b) is the winner by the rule, not a proven best setting.

**Late changes, all made before any gate-site or benchmark score was read:**

1. The family condition went from 4 of 5 (directive) to 6 of 7 (Amendment 1) to 5 of 6 (Amendment 4). CARLA was taken out of the count because its gate line rests on one town. This made no difference: with CARLA, 6 of 7 families are better.
2. The third condition, beating one constant, was added in Amendment 4. It made passing harder, and it decided the verdict: **under the rule of Amendment 1 (6 of 7 families, at least 8% on the benchmarks) C1 would have passed.** Amendment 5 added the second version of the constant.
3. Seeds 1 and 2 of setting (b) were started before the winning setting was chosen, because GPUs were idle. (b) won, so they are the ones used.
4. The benchmark photos were prepared in the same way as the training photos (Amendment 5). The original photos were scored too and are reported below.
5. Two leaks between our own training and gate sites were found and are reported beside the verdict (Amendment 6).

**Each benchmark**

| Benchmark | Sites | MoGe-2 \|e\| | C1 \|e\| | Gain of C1, % | Gain of the constant alone, % |
|---|---:|---:|---:|---:|---:|
| NYUv2 | 157 | .058 | .070 | -21.7 [-30.9, -12.8] | -8.1 |
| KITTI | 28 | .199 | .116 | 41.6 [31.9, 51.0] | 19.7 |
| ETH3D | 10 | .095 | .104 | -9.4 [-34.1, 10.7] | -8.6 |
| iBims-1 | 100 | .127 | .110 | 13.8 [5.6, 21.1] | 12.3 |
| DDAD | 50 | .122 | .115 | 5.6 [-1.4, 12.0] | -0.4 |
| DIODE | 20 | .183 | .155 | 15.4 [8.0, 21.9] | 11.4 |
| HAMMER | 7 | .205 | .209 | -2.0 [-12.4, 5.5] | 6.3 |
| **All seven, equal** | 372 | **.141** | **.126** | **11.1 [7.3, 14.9]** | **7.6** |
| Without KITTI | 344 | .132 | .127 | 3.4 [-0.9, 7.4] | 4.6 |

![Gain on each benchmark set, beside one constant](figures/c1_sets.png)

The intervals of the constant alone are in `reports/figures/c1_sets.json`.

- **The gain is concentrated in KITTI.** Without KITTI, C1 gains 3.4% [-0.9, 7.4], and the constant alone gains 4.6% [1.4, 8.0]. The protocol calls a gain "concentrated" if it falls below 8% without KITTI or without HAMMER. Leaving out any one of the other sets gives 10.1 to 14.5%.
- **Some data got worse.** NYUv2 by 21.7% and ETH3D by 9.4%, and outside the benchmarks FIORD by 18.6% and Hypersim by 41.9%. For ETH3D the interval includes 0. HAMMER did not improve either.
- **One constant alone gives 7.6% [5.0, 10.4].** That is about two thirds of C1's gain, from one fitted number. The best constant in hindsight, .0612, would give 8.5% [4.6, 12.5].
- The three seeds gain 10.4, 10.4 and 12.6%.
- With the original photos the gain is 10.5% [6.4, 14.3], and 3.1% [-3.0, 8.4] over the constant. This also fails.

**Held-out sites of the training families**

| Family | Sites | MoGe-2 \|e\| | C1 \|e\| | Gain, % | Gain without the leaks, % |
|---|---:|---:|---:|---:|---:|
| ARKitScenes | 45 | .083 | .076 | 8.2 [-5.2, 19.3] | 1.9 [-11.3, 13.3] |
| Argoverse 2 | 40 | .076 | .032 | 57.1 [48.2, 64.2] | 56.4 [38.5, 68.4] |
| Hypersim | 21 | .048 | .068 | -41.9 [-75.3, -18.2] | - |
| TartanAir V2 | 6 | .300 | .168 | 43.9 [27.3, 54.4] | - |
| MetricScenes | 78 | .282 | .194 | 31.1 [23.3, 38.2] | - |
| PanoInfinigen | 83 | .268 | .174 | 35.1 [23.4, 44.5] | - |
| CARLA, not counted | 1 | .141 | .086 | 39.1, no interval | - |

- **The leaks.** We know of leaks in two families. In ARKitScenes the scanning team put the same posters in many homes. They can be seen in 24 of 177 gate views (17 of 45 homes), and in training views too. In Argoverse 2, 23 of 40 gate drives pass within 30 m of a training frame. Without these views and drives it is still 5 of 6 families. But ARKitScenes then gains only 1.9% [-11.3, 13.3].
- **So the first condition holds only just.** The interval of ARKitScenes includes 0 in both columns. If that family had come out worse, the count would be 4 of 6 and this condition would fail as well.
- The four families that MoGe-2 trained on (for TartanAir V2 this is probable, not certain) gain 31.9% [21.1, 39.8]. The other three, CARLA included, gain 34.3% [28.9, 39.2].
- No training, stopping or gate site was found to show the same place as a benchmark photo. The search gave 13 automatic matches. All were looked at and all were false. DDAD publishes no positions, so for DDAD the search is weaker.

**Reported only. These lines could not change the verdict.** All photos are exposed by now.

| Comparison | Gain, % |
|---|---:|
| C1 against MoGe-2 on ZEDD | 28.4 [20.8, 35.5] |
| C1 against MoGe-2 on RELLIS-3D | 2.4 [-6.8, 11.3] |
| C1 against MoGe-2 on FIORD | -18.6 [-30.2, -0.7] |
| The ensemble plus C1, against the ensemble | 3.2 [0.7, 5.8] |
| The ensemble plus untouched MoGe-2, against the ensemble | 0.9 [-1.9, 3.7] |
| The ensemble plus C1, against the ensemble plus MoGe-2 | 2.3 [1.2, 3.4] |

The gain of the ensemble plus C1 is below the 5% that the protocol asked of a candidate. Its photos are exposed, and the ensemble's members were picked on them. It is a hint, not a result. C1's errors still move with the ensemble's almost as much as MoGe-2's do: the correlation is .75 against .77.

**Audit: what kind of correction did C1 learn?** It was planned before scoring and could not change the verdict. For each photo it compares the correction that C1 made with the correction that MoGe-2 needed. A slope of 1 would be right, a slope of 0 useless.

| | Seven benchmarks | Gate sites, seven families |
|---|---:|---:|
| Slope between the averages of the sets or families | .40 | .76 |
| Slope inside a set or family | .11 | .48 |
| \|e\| of MoGe-2 | .141 | .171 |
| \|e\| with C1's full correction | .124 | .113 |
| \|e\| with only the average correction of each set or family | .126 | .149 |
| \|e\| with only the rest, photo by photo | .142 | .139 |

(The audit averages the three seeds first. That is why it has .124 where the verdict has .126.)

- **What it means.** On the benchmarks, nearly the whole gain comes from moving each data set as a whole. Inside a set, C1's correction on average hardly follows what the photo needs; the slope runs from -.03 on HAMMER to .30 on DIODE. On held-out places of the training families it does on average, though not clearly in ARKitScenes and Hypersim. So what C1 learned about single photos mostly did not carry over.
- **What it does not mean.** It does not show that C1 learned one constant only. The average correction differs between sets, from -.04 on ETH3D to .09 on KITTI, so C1 does react to the kind of photo. The audit does not say what in the photo it reacts to. The slope between sets rests on seven points. And the averages are worked out on the scored data, so this is an explanation and not a method.

**How firm is the FAIL?**

- **Counted again.** A checker worked out the verdict from the stored errors with its own code and got the same: 5 of 6, 11.1% [7.3, 14.8], and 3.8% [-1.1, 8.2] over the constant. The interval ends differ a little because the draws are random. This check was not fully blind: the checker had seen the verdict in the title of a commit before it started.
- **Other readings.** The checker tried 2,304 combinations of site grouping, weighting and seed averaging. None passed with both constants; 29 passed with the first one only. Three readings outside this grid would give a pass. None is allowed by the written protocol:
  - Every photo counts as its own site: 2.7% [0.8, 4.6] and 2.1% [0.1, 4.0] over the two constants. But photos of one drive or room are not independent.
  - HAMMER is left out after its result is known: 7.1% [1.3, 12.3] and 6.7% [0.7, 12.1].
  - The constant is smaller than about .03, or much larger, above about .11. But the two constants were fixed before scoring.
- **The models and photos.** A second checker found that the winner was written down before scoring, that the three runs differ only in their seed, that no photo is missing, doubled or locked, and that training, stopping and gate share no site by name. With MoGe-2's published results as the baseline the verdict is the same. Later the same day two of the three runs (b0 and b2) were run again on 120 photos and gave the stored errors (section 10, fault 7).
- **"Not shown" is not "shown to be zero".** The gain over the constant could still be as large as 8%.

**Limits that belong to this result**

- KITTI, DDAD and HAMMER use an input shape that is only 1.4% of the training samples.
- The gate sites leave out the views on which MoGe-2 is worst (7 to 11% of the views in three families). The benchmarks leave out none.
- On the gate sites MoGe-2 runs at a reduced setting (1,200 tokens), on the benchmarks at its normal one.
- On the benchmarks MoGe-2's own error comes from the original photo. C1's correction comes from the prepared photo.
- One PanoInfinigen gate site has no full view, so 274 of the 275 gate sites are scored.
- Our recipe is smaller than the published one: 96 images per step, not 192, and 1,200 tokens per image, not 3,150 to 3,600.

**What follows**

- The end rule applies. The registered search for a new method that sees only the photo stops. The next test, C2 (the same training with random virtual cameras), does not run.
- **Allowed conclusion:** this size branch, trained on these open data, is not clearly better than MoGe-2 plus one constant on photos from elsewhere. **Not allowed:** "C1 learned nothing", or "the published method MAGE fails".

---

## 7. All ideas and what happened to them

### 7.1 Counts

| | Count |
|---|---:|
| Ideas written down in round 3 | 51 |
| of these, tested in round 3 | 33 |
| - rejected | 26 |
| - inconclusive | 5 |
| - test invalid | 1 |
| - passed its cheap test, then dropped | 1 |
| Not tested in round 3 | 18 |
| of these, taken up later as sources 1 and 2 of section 6.7, and stopped | 2 |
| of these, never tested in the registered rounds | 16 |

The "real objects" source of section 6.7 was added by the final protocol and is not one of the 51.

These were cheap screening tests on exposed data. Each idea came with a reject rule, written before its test. A checker ran every test again and could overrule the rule. The verdicts below are the checker's, and the cases where they differ from the written rule are listed under the table. A pass only earned a proper test. Sites were split into a half for tuning and a half for judging. The log holds 279 looks at the judging half (147 of them were checks by a second AI agent), so a lone pass there would mean little.

### 7.2 Ideas that were tested

Gains are cuts in raw \|e\| against the ensemble, unknown camera, on the judging half, unless the line says otherwise. They are REGISTERED, EXPOSED screening tests, except where a note says otherwise. Source: `experiments/R3_explore/RESULTS.md`, `gpu-sweep/RESULT.md` and the folder of each idea.

- **† = the verdict or the number does not simply follow the written rule.** See the notes under the table.
- **‡ = only an offline part of the idea was tested.** Such a row says nothing about the rest of the idea.

| Idea (name in the files) | Sites | Result, % | Fate |
|---|---:|---|---|
| Subtract a smaller version of the same model (shared-bias-1, error-model-1: two ideas, one test) | 908 | 0.75 [0.2, 1.2], bar 5 | Rejected |
| The same with three model families, against the average of those three (other-fields-3) | 908 | 0.7 [-0.4, 1.7], bar 6 | Rejected |
| Undo the pull toward a typical distance (error-model-2) | 928 | 0.6 [-3.0, 3.6] | Rejected |
| The same in another form (contrarian-1) | 928 | -1.1 [-6.4, 3.2] | Rejected |
| Push away from the average distance (driver-16) | 928 | -2.7 [-8.7, 1.5] | Rejected |
| Correction curve for near scenes (weak-supervision-3) † | 904 | -5.8 [-20.8, 5.1] on six unseen sets (EXPLORATORY) | Rejected |
| Weight models by how well the photo reveals the focal length (camera-2) | 24 | -14.9 [-18.9, -10.9] | Rejected |
| A steadier way to solve for the focal length (driver-11) †, on MetricAnything | 24 | -0.1 [-7.8, 5.0] | Rejected |
| Measure how far depth should move with focal length (camera-3) | 24 | 1.7 [1.1, 2.3], bar 3 | Rejected |
| Correct the camera only partly (driver-5) †; **known camera** | 908 | Full correction is better by 1.4 [0.3, 2.5] | Rejected |
| Average focal lengths of photos from one camera (camera-1) ‡; ceiling, uses truth | 14 | 4.8 [-0.6, 9.6], bar 5 | Same-camera half rejected. Training half (moving and zooming together) not tested |
| Set the model weights without truth (error-model-4) | 908 | -1.9 [-4.3, 0.7] | Rejected |
| Honest error bars (error-model-3) | 928 | Cover 90.6% of cases, but 8% wider than a constant width | Rejected |
| Read the focal length where two models' shapes agree (test-time-1) | 26, tuning half | Focal error .049, limit .04 | Rejected |
| Size from shape alone, photo withheld (physics-1) † ‡ | 24 | -8.1 [-14.9, -1.8] | Rejected |
| Focal length from right angles (physics-2) | 24 | -2.5 [-3.6, -1.5] | Rejected |
| Make matching image patches agree on size (other-fields-4); **known camera** | 24 | -0.1 [-2.0, 1.7] | Rejected |
| Shift predictions to suit AbsRel (driver-15) † | 24 | 0.5 [-1.9, 3.4] in AbsRel | Rejected |
| Focal length from predicted surface directions (architecture-2), on MoGe-2 | 24 | -12.3 [-19.6, -5.4] | Rejected |
| Average over eight kinds of image processing (shared-bias-3) | 24 | -23.5 [-29.7, -17.9] | Rejected |
| Choose the steadiest zoom (driver-9) | 24 | -8.7 [-18.6, 0.1]. On all 50 scenes 6.7 [-4.4, 16.6] (EXPLORATORY), so the size of the effect is not settled | Rejected |
| Average over small crops and a mirror image (driver-10) ‡ | 24 | 0.7 [-0.7, 2.1], bar 3 | Rejected |
| Weight models by their steadiness (driver-12) | 24 | -18.0 [-43.4, 10.2]. One scene causes this; without it 1.3 [-7.7, 11.3] (EXPLORATORY), bar 4 | Rejected |
| Extrapolate over image resolution (error-model-5) | 24 | MoGe-2 -1.1 [-7.2, 5.1]; MetricAnything -8.9 [-13.1, -5.3] | Rejected |
| Correct by the response to top and bottom crops (test-time-3); **known camera** | 14 | Against a constant correction, not the ensemble: MoGe-2 -4.2 [-6.5, -1.8]; UniDepthV2 -6.2 [-9.2, -2.4] | Rejected |
| Predict metres per pixel (driver-6) † | 908 | No gain possible from the photo alone, by arithmetic | Inconclusive |
| Error is constant per camera (contrarian-3) ‡ | 908 | 1.4 [-15.0, 11.1]; needs virtual cameras | Inconclusive |
| Extra head trained with known focal length (architecture-1) ‡; ceiling, uses truth | 24 | 19.9 [7.9, 30.3] over MoGe-2 only | Inconclusive |
| Autofocus distance as a label (distillation-1) † ‡, simulated | 14 | Even perfect labels miss the bar | Inconclusive |
| Focus distance as a label (weak-supervision-1) † ‡, simulated; **known camera** | ARKit part | Label spread .0796, limit .08 | Inconclusive |
| Stretch depth instead of shifting it (architecture-3) †; **known camera** | 24 | Wrong data for the written rule | Test invalid |
| Teachers get the true focal length (distillation-2) ‡; ceiling, uses truth | 14 | 10.3 [6.8, 13.7] if half the focal error vanished; 5.7 [3.3, 8.5] once a constant shift is removed (EXPLORATORY) | Passed as a ceiling, dropped |

**Notes to †: where the checker overruled the rule, or the test changed**

- **driver-5.** Its written rule did not reject it: it gained 11.8% [7.5, 16.4] over the ensemble. All of that came from the true focal length it was given. It was rejected because applying the full correction does better.
- **distillation-1.** Its rule did reject it. But the rule would have rejected perfect labels too, so the checker called it inconclusive.
- **weak-supervision-1.** It passed its rule by .0004. The result flips when the measuring window moves or changes size, so the checker called it inconclusive.
- **driver-6.** It met its rule. The checker found that this was only the ordinary use of a known focal length.
- **weak-supervision-3.** Its rule rejected it because two fits disagreed on where the curve starts. The checker found that reason weak. The number shown is a later test by the checker.
- **physics-1.** The first test had a fault (it took walls for the ground). The number shown is the checker's corrected version. The first version gives -3.3% [-6.5, -1.0].
- **driver-15.** The tested form was wrong (-9.3% [-34.2, 8.4]). The number shown is the checker's corrected form, chosen after the tuning half had been seen.
- **driver-11.** The first agent tested a stand-in. The checker ran the real method.
- **architecture-3.** The written rule was never scored, because the data for it were not at hand.

**Plans.** Each method was to be frozen in a plan file before the judging half was scored. For physics-1, error-model-4, other-fields-4 and test-time-1 no such file was written. For camera-2, driver-11 and physics-2 it was written after the tuning run. The reject rules themselves came with the ideas.

**One look-alike warning.** "Choose the steadiest zoom" gained 17.0% [4.5, 27.0] on the tuning half (EXPLORATORY) and lost 8.7% on the judging half.

**Why the one survivor was dropped.** It shows what a better focal length would be worth, not that a photo-only model can get it. Its novelty is weak, and section 6.4 shows that the true focal length can also hurt.

### 7.3 Ideas that the registered rounds never tested

| Idea | Name in the files |
|---|---|
| Learn the shared bias from videos that move toward and away from things | shared-bias-2 |
| Tune the model per photo against a range of plausible cameras | test-time-2 |
| Require one size for the same product across data sets | distillation-3 |
| Crowds and walking rhythm as rulers in video | weak-supervision-2 |
| Read size from tiles and bricks | physics-3 |
| Take size from one frame, train on frames that lack the evidence | other-fields-1 |
| Train the corrector only on families it has not seen | other-fields-2 |
| Check the size labels of computer-made training worlds | contrarian-2 |
| Experts that each see one kind of size cue | driver-1 |
| Wide captures cut into many virtual cameras (this is C2. It was to run only if C1 passed, so it did not run) | driver-2 |
| Training on tabletop scenes rendered at true size | driver-4 |
| Measured focal lengths as labels, kept only where reliable | driver-7 |
| Metres from a phone's motion sensors | driver-8 |
| Many sites against many frames per site | driver-14 |
| Lens blur with a prior on aperture | driver-17 |
| An imagined second view | driver-18 |

The exploration track (section 7.5) has since tested one of them, lens blur with the aperture known (driver-17), and a part of another, size from sharp pixels (driver-1). Both tests failed.

Two more parts of the first plan were not run: the multi-view panel of round 1, and its two hypotheses on whether the error left within a scene can be predicted. They remain open.

### 7.4 Failures from earlier campaigns

We did not repeat these. They are listed in `FAILED_HYPOTHESES.md`. Examples: exchanging global and local features (5.7% worse than plain training), and training toward a combined dense prediction (-33.2% [-60.1, -12.0] against a retrained size head, on the SUN data).

### 7.5 The separate exploration track

On 2026-12-23, after the end rule was fixed, the owner reopened the search for ideas as a separate track. It is not part of the registered rounds and cannot change a verdict in this report. Anything it claims will need fresh data. At 13:00 that day it had 65 ideas written down, and three had been tested: two were rejected and one was left open (`EXPERIMENT_LEDGER.jsonl`, `FAILED_HYPOTHESES.md`). This report uses no other result from it.

---

## 8. What failed, and what appears to limit progress

**1. The models have shared errors that they cannot see.** Averaging removes the part of the error that differs between models. The errors of different models still correlate at .48. More versions of the same photo share the bias too, and often more views of the same room (not on ETH3D).

**2. Reshuffling existing predictions is used up.** 26 cheap ideas were rejected. Even settings fitted on the scored data itself gained little (EXPLORATORY):

- One-number corrections with **unknown camera**: 0.4% for subtracting a smaller model, 2.9 to 3.0% for undoing the pull toward a typical distance (`capacity/CHECK.md`, `deshrink/CHECK.md`).
- Four gains, one per model, with **known camera**: 3.7% [-1.2, 8.1] over the plain full correction (`focal-gain/CHECK.md`).

One exception matters: model weights fitted with true depth from the *same* data set would gain 11.4% [6.0, 16.4] (`local-weights/CHECK.md`). So there is room, but no truth-free way we tried finds those weights.

**3. The focal length is the largest piece we could name.** On the exposed sets the true value cuts the ensemble's error by 11 to 25%. Every way we tried to read it out of the models' own depth maps failed. That suggests new information is needed, not more arithmetic.

**4. New sources either err more or err alike.** Comparing photos gave errors 3.34 times as spread out as the ensemble's. Rulers gave errors that moved with the ensemble's.

**5. Training taught the training places more than size in general.** Our small branch learned its 849 places. Elsewhere it was worse on average, with gains on KITTI, HAMMER and new Argoverse 2 drives only. The larger branch saw 2,295 places from seven data families. It no longer lost on average. But inside a data set its corrections followed the needed ones at home (slope .48) and hardly on the benchmarks (.11). Most of what it carried over was a shift for each data set as a whole (section 6.8).

**6. One constant is a strong opponent.** Moving every MoGe-2 prediction 4% farther cuts its size error on the seven sets by 7.6% [5.0, 10.4]. A trained model that is compared with MoGe-2 only can look good for that reason alone.

**What evidence would overturn this?** Any one of:

- a photo-only source that passes the two limits of section 6.7 on new sites;
- a focal length predictor that cuts the ensemble's focal error by at least 25% on cameras it has not seen;
- a trained model that, added to the ensemble, beats it by at least 5% with an interval above 0 on enough fresh sites. C1 reaches 3.2%, on exposed photos.

---

## 9. What may and may not be claimed

| Claim | Allowed? |
|---|---|
| Averaging four public models lowers size error on fresh data, against MetricAnything | Yes, on the three fresh families together. Only RELLIS-3D alone has an interval above 0. Known technique |
| The ensemble beats every single model on fresh data | **No.** Not shown against UniK3D |
| Part of today's size error is not forced by the photo | Yes, for the seven exposed sets |
| We have a new method that works | **No** |
| Separate size branch with frozen shape is our idea | **No.** Published as MAGE |
| The larger size branch is better than MoGe-2 | Only with the rest of the sentence: 11.1% less size error on seven exposed sets, mostly from KITTI, worse on NYUv2, and not clearly better than MoGe-2 plus one constant. It failed its test |
| The larger size branch learned nothing but a constant | **No.** That is not shown either. The interval of its gain over the constant runs from -1.3 to 8.4% |
| Adding the larger size branch improves the ensemble | A hint only: 3.2% [0.7, 5.8], reported only, on exposed photos, below the 5% mark |
| Inserted objects as rulers are our idea | **No.** Published as Metric from Human |
| Nothing in a photo can improve the ensemble | **No.** Only our versions of three sources were tested |
| The true focal length always helps | **No.** It hurt badly on RELLIS-3D |

### Against the mission's success criteria

| Criterion | State |
|---|---|
| Clear gain in raw metric depth | Only for the ensemble, a known technique. The larger size branch does not clearly beat one constant |
| Shape preserved | Aligned AbsRel did not get worse for the ensemble. Object edges and surface directions were not measured |
| Works on new data | Ensemble: yes against MetricAnything, on the three fresh families together. Only RELLIS-3D alone has an interval above 0. The larger size branch was never tested on fresh data |
| Several seeds | Both size branches: three each. The ensemble has no training |
| Explained | Partly: shared bias, focal length, and for the larger size branch the audit in section 6.8 |
| New | **Not met** |
| The gain comes from the mechanism, not from leaks | Exposed sets overlap with training data (section 5.3). Fresh sets are not named in the lists we read for these five models; parts of two papers were read only through summaries. For the larger size branch, two leaks between training and held-out sites are known and reported (section 6.8) |

---

## 10. Limits

- **Only one test used fresh data.** All others used exposed data. They are good for rejecting, weak for proving.
- **The fresh sites are few.** RELLIS-3D and FIORD are one campus each. The RELLIS-3D interval is probably too narrow.
- **The comparison model matters.** MetricAnything was the best on earlier data, not on the fresh data.
- **We cannot confirm small gains.** A 5% gain needs about 71 to 502 independent sites if results vary moderately between sites. That range is an assumption. The spreads we actually measured between the ensemble and single models were larger and would need 300 to 2,983 sites (`experiments/R4_final/power.json`). The unopened data sets have about 50 crops each or a handful of sites, so we did not open them.
- **Some intervals are too narrow.** In parts of the benchmark data (NYUv2, DDAD, iBims-1) each image counts as its own site, although neighbouring frames are alike. Section 6.8 pools such frames.
- **Repairs after looking.** Two of the three size sources were repaired after their first pictures were seen. They still failed.
- **Not measured:** RMSE, sharpness of object edges, and surface directions. No candidate got that far. Raw AbsRel of the ensemble on the seven exposed sets was not measured either.
- **Literature was read mostly through summaries.** "Not found" is not proof.
- **Argoverse 2 scores** are flattering for the ensemble, and a few of its laser points are badly wrong. We do not quote raw AbsRel there.

### Known faults and departures from the plan

1. **A shared map reader is half a cell off.** The function `sample` in `experiments/R3_explore/lib.py` makes every model look .014 to .016 too far on Argoverse and about .005 too far on ETH3D. ARKit is not affected. The code is unchanged and the rows were not scored again. It touches the rows of section 7.2 that use our own depth maps: the 14-site rows, the tuning-half row, the 24-site rows, and the ETH3D and Argoverse parts of the 928-site rows. The six image-change ideas are not affected. The surface-direction test (architecture-2) stores its maps in a similar way and was not checked for this. For architecture-1, the full-size maps give a ceiling of 29.0% [18.6, 38.7] instead of 19.9% (`relief/CHECK.md`, `gpu-sweep/CHECK_A.md`).
2. **FIORD's true scale is ours.** Its authors released it without metric units. We fitted each scene to its laser scan. FIORD is one of only three fresh families (`experiments/R2/PANEL.md`).
3. **ARKit frames were swapped.** The frames first chosen for the multi-view test were too sparse: 3D reconstruction placed only 30 of 391. We changed to raw video before any label was scored (`experiments/R2/PROTOCOL.md`, Amendment 3).
4. **Edge sharpness was dropped.** The directive asked for boundary F1 in the fresh-data test. It was taken out before scoring (same file, Amendment 2).
5. **The fresh-data rule was changed for a moment.** Commit `1955010` changed how unclear cases are read. Commit `ee973a9` put the directive's rule back 13 seconds later, before any scoring.
6. **The size-source test had fewer sites than planned:** 197 judging sites, not the 300 aimed for (`experiments/R4_final/PROTOCOL.md`, Amendment 1). They were never scored, because all sources stopped at the first check.
7. **The larger size branch was recomputed late (closed on 2026-12-23 at 14:01).** The login to the cluster ended at 12:12, before this check could run, so the first version of this report rested on the single scoring run. The check ran when the login was back. **Two of the three runs, b0 and b2, on 120 photos:** on 60 benchmark photos the stored size corrections came out exactly the same, and MoGe-2's own errors differ by at most .0004. On 60 photos of the gate sites the largest difference is .002. In 32-bit computing instead of 16-bit, single benchmark photos move by up to .010, but the mean does not (.0001). The sign is right: a positive error means predicted too far. No picture file and no site is shared between training and the gate or stopping sites (38,530 views). The logs of the three scoring jobs show no error and no missing photo. The stopping-site errors of settings (a) and (c), read from their files, are the ones printed in section 6.8. b1 was not run again. Files: `results/r4_C1/recount/chk_c1.py`, `chk_c1.out.txt` and `chk_c1.json`.
8. **Some files say "before scoring" too strongly.** The choice of setting (b) was committed at 11:26, before any scoring began at 11:28. But the reviewer's written prediction was committed at 11:58, and the plan for the comparison with the ensemble's errors at 11:46. By then score files existed (from 11:32). Both came before the verdict was worked out at 12:04. We have no sign that anyone read the scores earlier, but the files cannot prove it.
9. **Published results on locked photos were averaged once.** To compare baselines, a checker averaged the published ETH3D results of five models over all 454 photos. That includes the 81 photos of the locked scenes. No locked photo was opened, no number for a locked scene was shown, and nothing in this report uses that average. Read strictly, it still breaks our rule.

---

## 11. Licences that matter

This is a list of what we read, not legal advice. Licence tags of the model pages were read on 2026-12-23.

| Item | Licence | What it means here |
|---|---|---|
| MoGe-2 weights | CC BY-NC-SA 4.0 | **Non-commercial** |
| UniDepthV2 weights | CC BY-NC by our notes. The model page has no licence tag | **Non-commercial** |
| UniK3D weights | CC BY-NC-SA by our notes. The model page has no licence tag | **Non-commercial** |
| MetricAnything point-map weights | Tagged Apache 2.0, but started from MoGe-2 | Treat as non-commercial until clarified |
| FoundationGeo-1.1 weights | MIT (tag on the model page) | Open |
| **The ensemble** | Contains UniDepthV2 and UniK3D (both non-commercial), MetricAnything (started from MoGe-2) and FoundationGeo-1.1 | **Non-commercial** |
| Models used for the size sources: Molmo3-4B, Qwen3.5-9B, Qwen3.8-27B, SAM 2.1, the detector grounding-dino-base, Qwen-Image-Edit-2511 and its Lightning add-on | Apache 2.0 (tags on the model pages) | Open |
| Depth Pro 2 weights | Apple research licence | Not downloaded. Published results used |
| RELLIS-3D | CC BY-NC-SA 3.0 | **Non-commercial** |
| Argoverse 2 | CC BY-NC-SA 4.0 and terms | **Non-commercial** |
| ARKitScenes | Terms accepted earlier by the owner | Check before any release |
| ZEDD, FIORD, DIMED results, TUM reference set, MetricScenes, CARLA set | CC BY 4.0 | Credit needed |
| The seven benchmark sets (MoGe evaluation package) | Each has its own terms. We did not collect them | Check before any release |
| Hypersim | CC BY-SA 3.0 | Share alike |
| TartanAir V2 | BSD-3 / CC BY 4.0 | Credit needed |
| PanoInfinigen | BSD-3 | Open |

**For the owner:** any model trained on outputs of the non-commercial models needs a licence decision before release. That includes the C1 models, which start from MoGe-2.

---

## 12. Compute and storage

Paid compute: none. All runs used a shared university cluster. Slurm records read on 2026-12-23 at 08:35, except for the two C1 rows marked * (`compute_jobs.csv`):

| Work | Jobs | GPU hours |
|---|---:|---:|
| Setup checks and benchmark runs | 23 | 0.88 |
| Fresh-data test | 9 | 0.73 |
| Multi-view labels | 49 | 2.35 |
| Small size branch | 14 | 4.26 |
| Image-change ideas | 6 | 3.09 |
| Narrow-lens check | 10 | 1.11 |
| Three size sources | 62 | 9.48 |
| C1 data and tests | 113 | 2.95 |
| Shell tests | 2 | 0.00 |
| **Total without C1 training** | **288** | **24.86** |
| C1 training * | 5 | 16.77 |
| C1 scoring * | 3 | 1.00 |
| **Total with C1** | **296** | **42.63** |

- 55 of the first 288 jobs failed or were cancelled.
- \* Final Slurm time, read when the login was back on 2026-12-23: 60,379 s and 3,609 s. The five C1 runs had been projected at about 14 GPU hours in all (`RESOURCE_LEDGER.md`).
- Jobs started after 08:35 for the review of C1 and for the exploration track are not counted.
- Storage: 47.6 GB of a 100 GB quota, plus 33 GB of training views on one compute node, still growing when read (`storage.csv`).
- Hours for the language-model agents that did the work are not recorded.

---

## 13. What would be worth doing next

In order of how much each would settle. None of this was done in the registered rounds. The exploration track (section 7.5) has begun to collect sites for step 1.

| Step | Why | What it needs |
|---|---|---|
| 1. Collect many independent fresh sites | Without them no small gain can be confirmed | Several hundred sites from many places and cameras (section 10) |
| 2. Train only a focal length predictor | The largest known piece of the error. Halving the focal error would be worth 10.3% [6.8, 13.7]. That is a ceiling that uses the truth, on 14 exposed sites. Once a constant shift is removed it is 5.7% [3.3, 8.5] | Photos with checked camera data. Stop if the ensemble's focal error falls by less than 25% on new cameras |
| 3. Find out why the true focal length hurts on RELLIS-3D | It is large and unexplained | A second outdoor set with a similar camera |
| 4. Compare many sites with many frames, and fixed with varied cameras | Could help explain why so little of the training carried over | A size branch that clearly beats one constant. C1 does not |
| 5. Size from motion sensors or gravity | The only idea on the list whose errors should be truly independent | New recordings or data, and probably licence decisions |
| 6. Tabletop scenes rendered at true size | Exact labels for near scenes | The same |

**Decisions only the owner can make:** accepting the licences of Depth Pro 2, Taskonomy and Mapillary Planet-Scale Depth, and whether a non-commercial result is acceptable at all.

---

## 14. How to reproduce

All paths are relative to `research_autonomy/`. Datasets and weights are not in Git.

**The numbers and figures of this report**, on the Mac:

```sh
source ../.venv/bin/activate
python reports/check_numbers.py      # numbers against their files
python reports/figures.py            # the first two figures
python reports/c1_sets.py            # the figure of section 6.8 and its data
```

**The scoring steps** also run on the Mac, from `research_autonomy/`, on saved per-image records. The last column says where the records are. "Cluster" means the project folder there; copy the named folder first.

| Result | Command | Records |
|---|---|---|
| Averaging (6.2) | `python experiments/R1/r10_dimed.py <DIMED dir> <out.json>`; same for `experiments/R1/r10b_attack.py`, `experiments/R1/r10c_camera_size.py`, `experiments/R2/a_dimed.py` | Public DIMED results (Hugging Face `hljiang/DIMED`, folder `results`) |
| Fresh-data test (6.3) | `python experiments/R2/gates.py gate1 <arms.jsonl ...> <out.json>`; then `python experiments/R2/g1_post.py <dir> <out.json>` | `experiments/R2/gate1_records/`, unpacked to `<dir>/<family>/arms.jsonl` |
| Multi-view labels (6.5) | `python experiments/R2/gates.py gate2 <labels.jsonl> <out.json>`, once per data set | Cluster, `results/g2` |
| Small size branch (6.6) | `python experiments/R2/block_d.py <dir> <out.json>` | Cluster, `results/blockD` |
| Narrow lens (6.4) | `python experiments/R4_final/A_lens/analyse.py <dir> <out.json>` | Cluster, `results/r4/lens`; UniDepthV2 on DIODE from `results/r4/lens_repair`, put in by `code/lens_merge.py` |
| Sites needed (10) | `python experiments/R4_final/power.py <dir> <out.json>` | As for the fresh-data test |
| Image-change ideas (7.2) | `python experiments/R3_explore/gpu-sweep/test.py <dir> judge`. This overwrites `result.json` and adds lines to the look log | Cluster, `results/r3/sweep` |
| Size sources (6.7) | `python code/b_score.py stage1 <truth> <index> <source> <out.json>` | Sources in `results/r4_B`; truth and index on the cluster |
| Larger size branch (6.8) | `python code/c1_score.py <out.json> <b0>,<b1>,<b2> <dir> .0469`; `python code/c1_audit.py <out.json> <b0>,<b1>,<b2>`; `python code/c1_corr.py <out.json> <b0>,<b1>,<b2> <dir>` | `results/r4_C1/runs/b0` to `b2`; `<dir>` is `results/r4_C1/dimed_ensemble.tgz`, unpacked |

We ran the first six rows again on 2026-12-23. All twelve result files came out the same. So did the three files of the last row. The scripts of section 7 read their data from a temporary folder that is set at the top of `experiments/R3_explore/lib.py`. Change that path first.

**The steps before scoring** run on the cluster, inside the project folder, after `. env/bin/activate` and `cd code/ra`. Prefix GPU steps with `sbatch -J <name> gpu.sbatch`. The usage of each script is at the top of its file.

| Result | Commands |
|---|---|
| Fresh-data test (6.3) | `bash g1_predict.sh <panel> <results>` for each family; then `python arms.py gate1 <panel> <results>` |
| Multi-view labels (6.5) | `python sfm.py <panel> <results> <out>`; `python arms.py gate2 <panel> <results> <sfm dir>` |
| Small size branch (6.6) | `python scale_targets.py <out> <views> <index dirs>`; `python train_scale.py <targets> <out> seed=0`; `bash eval_scale.sh <checkpoint> <out>` |
| Image-change ideas (7.2) | `python sweep.py <model> <out> <panel=images per scene> ...` |
| Narrow lens (6.4) | `python lens.py <model> <out> <panels>` |
| Size sources (6.7) | `b_panel.py`, then `b1_ruler.py`, `b2_compare.py`, `b3_objects.py` |
| Larger size branch (6.8) | `bash c1_run.sh <name> key=value` for each run, then `bash c1_eval.sh <name>` for the three runs of the winner |

- **Weights:** repository, exact revision and SHA-256 of every model file are in `weights.csv`.
- **Test data:** hashes of the fresh panels are in `experiments/R2/PANEL.md`.
- **Order of rules and results:** averaging rule e7442b7, result 9d4f3ed. Fixed ensemble rule f98820d. Fresh panel ebe7df5, score 5fcc649. Size-source rules d6fbdd3. Larger size branch: rules 56714a6, d31bb3f, d6fbdd3, 53be4a5, bb77877 and fa5291b, winner e5be818, verdict b66b176.
- **Small size branch:** its three trained copies sit only on the local disk of a second compute node (`train/runs/D_s0` to `D_s2`; the node is named in `RESOURCE_LEDGER.md`). That disk is temporary and no hashes are recorded. Copy and hash them if they matter.
- **Larger size branch:** the best checkpoint of each seed is `results/r4/c1/b0/best.pt` (and `b1`, `b2`) in the project folder on the cluster. SHA-256, equal for the original and the copy: b0 `499f652494acc94397da14f2cc472b2582e93341fdaa3391c1470088f85b9a41`, b1 `3fa1b57f0c05b15cd4e50a4e310efcfc7a3aeecbee71f4d2a0762ab0f224b691`, b2 `46b9904a2801147c59417e419df4d097270eaa5dca33d2ec5c3c3c8ff61da154`.

### Names used in the files

| In this report | In the files |
|---|---|
| Averaging test | R1.0 |
| Fixed ensemble on exposed data | R2 Block A |
| Fresh-data test | Gate 1 |
| Multi-view label test | Gate 2; its four columns are L1 to L4 |
| Small retrained size branch | R2 Block D |
| Cheap idea tests | Round 3 (R3), including the "GPU sweep" and "normal-head" |
| Narrow-lens check | R4 Block A2 |
| Three size sources | R4 Block B: B1, B2, B3 |
| Larger retrained size branch | R4 Block C1 |
| The reviewer (an AI agent) | "the driver" |

---

## 15. Conclusion

Some of the size error of today's single-photo depth models can be removed, because different models make partly different mistakes. A plain average of four public models does this, and it held up on three fresh data families against the comparison model fixed in advance. That is a known technique.

We did not find a new method that does better. Reshuffling existing predictions, sharing size across views, reading size from inserted or real objects, asking language models to compare photos, and retraining a size branch, first on 849 and then on 2,295 sites: none of these gave us a method that passed. One reason that recurs is that part of the leftover error is shared: between models, often between views, and with the rulers measured through them. Other failures had other causes. Photo comparisons were too noisy, the small branch overfitted, and reconstruction often failed on ordinary video.

The largest piece we could name is the unknown focal length. We do not know how to get it from the photo any better than the models already do.

The last test was the larger size branch. It failed. It had less size error than MoGe-2 on held-out sites of five of six data families, and 11.1% less on the seven benchmark sets. But it was not clearly better than moving every MoGe-2 prediction 4% farther (3.8% [-1.3, 8.4]), and most of its gain came from KITTI. That does not prove that training for size cannot work. It shows that this recipe, on these open data, gave no clear gain beyond one constant.

Under the rule fixed on 2026-12-23, the registered search stops here, and this report is a negative and diagnostic study.
