# Literature on E53, E01, E61 and E29, after an independent check (2026-12-23)

Checker's file. The four reports (`lit_E53.md`, `lit_E01.md`, `lit_E61.md`, `lit_E29.md`) were written by others and not edited. **Where this file and a report differ, use this file.**

**Reading rule.** "Reported" = in a paper or on a maker's page. "Measured here" = our stored records, all on exposed photos. "Computed" = my arithmetic on such numbers. "Estimated" = a judgement. "Unclear", "not measured" and "not reopened" are not negative results.
AbsRel = mean of |predicted - true| / true. |ln size error| = our own measure, called "Abs. err." in the DIMED paper. "No camera" = the model must guess the lens. "True lens" = the lens is given. All results are raw metres without alignment unless a row says otherwise.
Status: CONFIRMED = I opened the source and the number or text matches. WRONG = the source says otherwise. NOT CONFIRMED = no source settles it, or I could not open it.

## Summary

| Idea | Plain answer | Does a correction change a decision? |
|---|---|---|
| E53, object sizes as labels | Park it until the MAGE weights are out, then run one scoring test | Same advice. The size of the effect is less clear than reported, because MAGE's base model has an open fault |
| E01, camera data from the photo file | Useful as an optional input for original files; not a method | **Partly.** In our own measure the true lens helps all 8 models on average, and MoGe-2 on all 7 sets, HAMMER too |
| E61, fresh far indoor test | No open set has enough places for a confirmed claim | No. Two overlap statements were wrong |
| E29, Middlebury far rooms | A unit fault (factor 2.835) in the published scale is likely, not proven | No. Keep far rooms out of any claim |

---

## E53. Object sizes as training labels (MAGE)

**Plain answer.** MAGE reports a real drop in error, but it changes photos and labels at the same time, so nobody knows what the ruler labels alone give. No code, data or weights are public. Part of the drop from "retraining alone" may only repair a fault in the released MoGe-3 weights. Park E53. When the weights appear, score them once.

| Claim | Source, place, read? | Protocol | Status after my check |
|---|---|---|---|
| Mean error 14.36 (MoGe-2), 14.70 (MoGe-3), 10.88 (MAGE); NYUv2 6.89 to 8.36, worse | [MAGE 2612.17342](https://arxiv.org/abs/2612.17342) v1, Table 1; full text | 7 sets equal, AbsRel %, no camera | CONFIRMED |
| Old measured data 12.64 (100K) and 12.62 (5.02M); LoRA 10.84 | same, Table S5 | same | CONFIRMED as reported |
| 54% of the drop comes from retraining alone, the new set takes 13.9% more | computed from Table S5 | same | CONFIRMED as arithmetic; for its meaning see correction 1 |
| HAMMER 38% and KITTI 34% of the average gain over MoGe-2 | computed from Table 1 | same | CONFIRMED |
| No run separates labels from photos | Table S5 and appendix | - | CONFIRMED |
| 6.60 against 11.13 on 291 accepted photos of 4,108; all photos 13.93 | Table 2, S1, S3 | rulers used directly on photos | CONFIRMED |
| MAGE leads FoundationGeo by 8.5% (11.67 to 12.75) | MAGE Table 1 and [DIMED 2611.20518](https://arxiv.org/abs/2611.20518) v2, Tables H.1 to H.7; full text | 6 shared sets, two papers combined, no intervals | CONFIRMED as arithmetic. MAGE is also below every model that DIMED gave the true lens (best 12.40, computed) |
| Against FoundationGeo's own table the lead is 18.7% | [2607.11588](https://arxiv.org/abs/2607.11588) v3, Table 2 | 6 sets | CONFIRMED |
| Against MetricAnything's own table MAGE is behind, 11.19 to 9.8 | [2601.22054](https://arxiv.org/abs/2601.22054) v2, Table 5 | 4 sets | CONFIRMED. It rests on KITTI 3.22, where DIMED measured 9.1 |
| WildMoGe: 15.7 to 15.6, delta1 76.8 to 73.4, own set 37.2 to 26.5 | [2606.02379](https://arxiv.org/abs/2606.02379) v2, Table 1 | 7 standard sets | CONFIRMED |
| H-MoGe: .1863 to .1622 at test time; training loss .1353 to .1308 | [2612.03132](https://arxiv.org/abs/2612.03132) v1, Tables 2, 3 | 6 sets with people | CONFIRMED |
| Not released: code, data, weights | project page, arXiv page, GitHub and Hugging Face searches | today | CONFIRMED. The Code button is an empty link marked as "to do" in the page source, so a release may be planned (my reading) |
| SpatialVID needs a login and agreement to terms | its Hugging Face page | - | CONFIRMED (gated, CC BY-NC-SA 4.0). Not accepted, not opened |
| C1 and B3 numbers from our records | `R4_final/C1/RESULT.md`, `R4_final/B_sources/RESULT.md` | measured here | CONFIRMED |
| UniMetric is neutral | 2610.16945 | - | Not reopened by me |

**Corrections and additions**
1. **MAGE's base has an open fault, and the report understates it.** [MoGe issue 173](https://github.com/microsoft/MoGe/issues/173): the public MoGe-3 weights give worse metric size than the paper. The makers say they are investigating; they have not confirmed a cause.
   MoGe-3's own paper ([2607.17967](https://arxiv.org/abs/2607.17967) v2, Table C.1) gives a mean of 14.37 on the six sets; the public weights give 15.58 (DIMED). KITTI: 12.6 against 19.7. Against the published values MAGE leads MoGe-3 by **18.8%, not 25.1%** (computed). Some of "retraining alone" may be the repair of this fault (inference, not shown).
2. **"More old data gave nothing" is too firm in the five lines.** The report's own table marks it NOT CONFIRMED, because the schedule of the control runs is not given. Correct wording: MAGE reports 12.64 and 12.62.
3. **"It could only win through far more varied photos" is too strong.** A third route is open: choosing photos whose size can be read. No run tests it alone.
4. **Evidence for varied data was left out.** MetricAnything's point-map model is MoGe-2 tuned on labels from a teacher that saw about 20M pairs from over 10,000 cameras. In DIMED it is 10.4% below MoGe-2 (15.65 to 14.02, six sets, no camera, computed). It also changes labels and photos together.
5. **"1K new frames equal 5.02M old ones" holds for a random 1K only.** Read off the plots: a random 1K gives about 12.5 (Fig. S7), the 1K frames with the most certain labels about 13.9 (Fig. 6). So label certainty alone does not carry the gain. Fig. 6 also goes 10.9, 11.9, 11.6 for 100K, 300K, 461K. With one seed, this may be noise between runs (my reading).
6. **The labelling cost (20,000 GPU hours, $3.3M) is not an upper estimate.** The 32 s and $1.44 were measured on single test photos, not on video clips. The true cost may be lower or higher.
7. **New, indirect evidence on label quality:** [SAGE 2602.07891](https://arxiv.org/abs/2602.07891), Table 1 and Sec. 4 (relevant parts read). The same kind of internet video helped a multi-view model when sparse reconstructed points were the labels, already with 1K clips. With another model's depth as label it got worse on 2 of 4 sets. It scores 3D shape from 8 views, not metric size, so it is only a hint that labels matter.
8. **Test T0 needs a fairer opponent** (my advice). "MoGe-3 plus one constant" starts from the faulty weights. Add MoGe-2 plus one constant and FoundationGeo.
9. **Side finding for the lead: licences.** The MoGe-2 and MoGe-3 weight pages on Hugging Face now state CC BY-NC-SA 4.0 (see also MoGe issue 183). An older MoGe-2 page said MIT. Which terms cover our stored copy is not settled here.

**Strongest evidence against the answer.** For building it now: MAGE beats all 8 public no-camera models on the six shared sets, even with a faulty base. That does not remove the two blocks (no control for labels, gated photos).

**Unconfirmed:** the effect of the labels alone; the control schedule; spread between seeds; a release date; whether 8.5% is beyond chance.

---

## E01. Camera data from the photo file

**Plain answer.** How often the data is there depends on how the photo arrives: common in original phone files, under half on the open web, gone after the tested chat apps' photo mode. When the lens is right it helps on average, but it can move a whole set too far, and the cause is only partly known. Keep it as an optional input for original files.

| Claim | Source, place, read? | Protocol | Status after my check |
|---|---|---|---|
| 86.4% of phone photos carry maker or model | [Xu et al., RAID 2015](https://www.eecis.udel.edu/%7Ehnw/paper/raid15.pdf), Sec. 3; full text | 612 photos by e-mail; focal length not counted | CONFIRMED, but see correction 5 |
| 41.5% and 40.4% on the open web | same, Sec. 5 | 38,140 and 97,403 photos | CONFIRMED |
| 72% (2007) and 74% (2017) at a print shop | SPIE 2008; [EI 2018](https://library.imaging.org/ei/articles/30/5/art00011) | customer photos | Not rechecked. The 2018 page refused me twice (403); the 2008 paper was not reopened |
| Chat photo mode removes it, document mode keeps it | [Soni 2025](https://www.sciepublish.com/article/pii/567), Table 2 | maker and model only | CONFIRMED for WhatsApp, Telegram, Signal. Focal length not tested |
| 7 to 32% of phone photos are zoomed; iPhones store the zoomed lens (602 of 603), Pixels the unzoomed one (129 of 130) | [2612.32398](https://arxiv.org/abs/2612.32398) v1, Sec. 4.7; full text | 5,000 chosen uploads, 12 phones | CONFIRMED. Not a random sample |
| Common loaders miss the zoom | Depth Pro `utils.py`, COLMAP `bitmap.cc`; read | - | CONFIRMED |
| True lens: Depth Pro .273 to .134, UniDepthV2-L .157 to .159; outdated lens .425 for MoGe-2 | 2612.32398, Sec. 4.4, Table 1 | 60 NYUv2 scenes, 2x zoom, AbsRel | CONFIRMED |
| Share of pixels within 1.25 rises for all 8 models, by .018 to .135; falls in 5 of 56 pairs | DIMED, Tables H.1 to H.7; full text | 7 sets | CONFIRMED |
| Scatter falls in 53 of 56 pairs | same | same | **WRONG: 52 of 56**, one tie |
| Mean shift grows in 17 of 56 pairs | same | same | CONFIRMED |
| True lens worse in 27 of 110 pairs (delta1) and 50 of 110 (AbsRel) | [Depth Pro 2, 2611.26603](https://arxiv.org/abs/2611.26603) v1, Tables 2, 8 | 10 models, 11 sets | CONFIRMED, recounted |
| UniDepth 57.06 to 68.11 and 64.45 to 72.17 | [2403.18913](https://arxiv.org/abs/2403.18913) v1, Tables 5, 9 | camera given in training and test | CONFIRMED. Not a test-time gain |
| K53: true lens 2.6% worse; 16.1% better with each set's shift removed | `results/x10/K53/score.txt` | measured here, four-model average, ten sets | CONFIRMED. The second number uses true depth, so it is a diagnostic only |

**Corrections and additions**
1. **The most important number was missing.** In our own measure, |ln size error|, DIMED's tables show that the true lens helps **all 8 models** on average (computed, 7 sets equal):

   | Model | No camera | True lens |
   |---|---:|---:|
   | MoGe-2 | .146 | **.094** (35% less) |
   | MoGe-3 | .150 | .090 |
   | Depth Pro | .298 | .250 |
   | Depth Pro 2 | .129 | .097 |
   | FoundationGeo | .123 | .107 |
   | MetricAnything, point map | .116 | .106 |
   | UniDepthV2 | .163 | .131 |
   | UniK3D | .127 | .097 |

   It is worse in 5 of 56 pairs: FoundationGeo on KITTI and HAMMER, MetricAnything on NYUv2 and HAMMER, UniK3D on HAMMER.
2. **HAMMER does not harm MoGe-2 in this measure.** .230 to .204, and delta1 .660 to .740. Only AbsRel gets worse (.271 to .308). Our record of harm on HAMMER is about the four-model average. For RELLIS-3D no published test was found.
3. **"It helps on average" depends on the metric.** By AbsRel two models do not follow: FoundationGeo gets slightly worse (.135 to .138), MetricAnything barely better (.138 to .136). AbsRel is worse in 8 of 56 pairs.
4. **The cause is partly described for HAMMER.** DIMED (Sec. 5.2, 6.3) finds the failures mostly on empty tables: 48% of 371 empty-table photos fail, 27% of 404 photos with objects. The authors checked the true depth. This explains nothing for RELLIS-3D.
5. **86.4% is flattering.** The authors first dropped 170 of 782 photos as edited or not fresh.
6. **"None after a chat app's photo mode" covers only the tested apps.** Apple's own Messages was not tested. No app versions are given.
7. **The ideas file's sentence that the archive has no negative result for an accurate lens:** wrong as it stands, because the same paragraph lists Booster 12.9% worse. Whether its authors had the RELLIS-3D and HAMMER records is not in the excerpts.

**Strongest evidence against the answer.** Point 1 speaks for more use of E01 than the report suggests: a third less size error for the base model wherever the lens is known and right. Against it: our own four-model average got 2.6% worse on ten sets [14.5 worse, 7.3 better], and a wrong lens is the worst setting tested. Taking a known lens as input is common practice, so it is no new method.

**For E28 (DIODE):** the mean shift of +.400 for Metric3D v2 with the lens given is CONFIRMED (DIMED, Table H.6). 2612.32398 (Sec. 3) refuses DIODE's stated lens, CONFIRMED. Which focal length DIMED fed in: NOT CONFIRMED.

**Unconfirmed:** the share of today's phone files with a focal tag; the share of photos cropped with the old tag kept; the cause of the shift on RELLIS-3D. Snavely 2008, Murdoch 2004, Giudice 2016, IPTC 2019, 2301.04647 and Pumpire were not reopened by me.

---

## E61. A fresh far indoor test set

**Plain answer.** I agree: no open set has enough separate places. The project's own rule asks for 70 or more (`DECISIONS.md`, D31 and D41). The largest open laser set has 14 sites. A described check on few places is possible, a confirmed claim is not. My own search for a missed set found none that changes this.

| Claim | Source, place, read? | Status after my check |
|---|---|---|
| NAVER LABS: direct links, no login seen, no-derivatives licence with an exception for research | [maker's page](https://www.naverlabs.com/en/storyDetail/211); read | CONFIRMED. The section speaks of a licence **and policy agreement**, so the owner should decide |
| NAVER download works | licence files on its server | NOT CONFIRMED. Timed out for me twice too |
| NAVER: 114 GB; validation photos plus laser about 19 GB | sizes on the page, added up | CONFIRMED (18.7 GB) |
| NAVER: "6 floors of 5,250 to 20,879 m2; over 130k photos" | [2105.08941](https://arxiv.org/abs/2105.08941), Table 1, Sec. 3 | **WRONG in part.** The paper covers five floors at two places. The sixth (COEX mall) is only on the page |
| Rohbau3D: 14 sites, 504 scans, 25 m cut, CC BY 4.0 | [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12378930/), Methods, Table 1; [DOI record](https://doi.org/10.60776/ZWJFI4) | CONFIRMED. 6 of the 14 are mid-rise homes, so far rooms are fewer |
| SpatialArena: 30 scenes, 13 indoor; login gate | [2611.32816](https://arxiv.org/abs/2611.32816) and its Hugging Face page | CONFIRMED. The page states its licence only as "other" |
| Beyond 20 m all ten models are too near, -.18 to -1.03 | same, MonoDepth part, 1,688 images | CONFIRMED. After one scale and shift per image, indoor and outdoor mixed; **not** raw metric error |
| 360Loc: 4 halls, open folder of 26.5 GB, no licence | [2311.17389](https://arxiv.org/abs/2311.17389) v3, Table 2; repository; folder listing | CONFIRMED. New to our lists |
| MuSoHu and SCAND: CC0 | DOI records; MuSoHu file list (384 files, none restricted) | CONFIRMED |
| VBR: CC BY-SA 4.0 with an open "to do" on year and holder | licence file in its repository | CONFIRMED |
| InCUBE CC BY 4.0, IRIS CC BY-NC-ND 4.0, LivingBIM CC BY 4.0 | DOI records; Zenodo pages refused me (403) | CONFIRMED for the licences only |
| No set is a named training set of the eight models | 22 set names searched in eight full texts, plus MoGe-3 and MAGE; no hit | CONFIRMED as a name search. MetricAnything has no full list, FoundationGeo's "Voyager" is not described |
| SCALE3D is not released | [project page](https://ex2333.github.io/scale3d/): code and data "coming soon" | CONFIRMED |

**Corrections and additions**
1. **WRONG: "NCLT may share places with GND".** GND holds 9 campuses near Washington DC; NCLT is one campus in Michigan. Our record names another set (ACME) as the possible overlap with NCLT.
2. **Missed overlap: MuSoHu shares two campuses with GND** (George Mason and Georgetown, `DATASET_CANDIDATES.md`). The report lists it as free of overlap.
3. **"GND, which we train on" is not right today.** Decision D28 marks GND for training, but it is not among C1's seven training families.
4. **"Beyond rank 6, about 200 frames and 1 GB: not in the excerpts" is incomplete.** The same line also asks for about 760 frames if each distance group is to be judged alone.
5. **Watch SCALE3D** ([2612.16161](https://arxiv.org/abs/2612.16161), relevant parts read): 81 floors in 12 buildings, handheld laser, panoramas taken at the same time. It fits the content, not the 70 places. Whether the panoramas will be released, and the licence, are not stated.
6. **Rohbau3D's depth panoramas are drawn from the points along rays.** A test must turn ray length into depth first.

**Strongest evidence against the answer.** None found. If a described check is enough, NAVER plus the one-building sets could be used now, but only after the owner has read the terms.

**Unconfirmed:** the count of 13 to 15 photo sites (the author's estimate, not recounted); the share of pixels beyond 8 m in any set; camera-to-laser calibration of MuSoHu, SCAND, InCUBE. JRDB, SYNS, BS3D, NCLT and Redwood pages were not reopened by me.

---

## E29. Middlebury 2021 far rooms

**Plain answer.** Likely, but not proven: the far rooms are labelled 2.835 times too large, because the makers' 2019 code measured its calibration boards in points (1/72 inch), and the page calls the baseline mm. Until one real length is known, do not use the far rooms for or against any model, and do not rescale the labels.

| Claim | Source, place, read? | Status after my check |
|---|---|---|
| 24 sets, 11 scenes, baseline "in mm", `Z = baseline x f / (d + doffs)`; no word on scale accuracy or a fault | [maker's page](https://vision.middlebury.edu/stereo/data/scenes2021/), 2021-11-22; full | CONFIRMED |
| Marker length is set in points, `[108, 72, 72]`; README: 108 = 1.5 inch, 72 = 1 inch | [calibration repository](https://github.com/tianshengs/Camera_Calibration_MobileLighting2019), settings file and README | CONFIRMED |
| No conversion in the code | same, `calibration.cpp`, lines 508 to 552 and 1486 to 1500; searched for 25.4, 72, inch, mm | CONFIRMED for this code. The script that wrote the published `calib.txt` was not found |
| Board PDF is 1728 x 1512 points, as 8 x 7 markers of 108 need | same, `board_516-613.pdf` | CONFIRMED for the page size |
| Output of 2019-07-17: baseline 221.75, f 1738.74, cx 804.48, cy 538.71. Published octogons: 221.76, 1742.11, 804.90, 541.22 | same, `07.16.2019 Drone Scene/stereo/extrinsics01.yml`; two course scripts | CONFIRMED as numbers. Same scene: inference |
| Published artroom 536.62, ladder 228.38, chess 97.99, pendulum 537.75, curule 88.39 | course scripts, three for the first three, two for the others | CONFIRMED in the scripts (second-hand) |
| The capture app mixed units in 2019 (markers 108, 144; squares 25.4) and used mm names by 2020 | [MobileLighting](https://github.com/tobyweed/MobileLighting), `SettingsManager.swift`, two versions | CONFIRMED |
| Far medians 8.64 to 13.29 m would be 3.05 to 4.69 m | arithmetic, 72 / 25.4 = 2.835 | CONFIRMED as arithmetic; it holds only if the fault is real |
| MoGe-2 with the true lens, prediction / label: .32, .30, .32, .35, .58 far; 1.21, 1.20 near | `s9/results/external_per_image.csv` | measured here, CONFIRMED. With the factor: .91, .84, .92, .99, 1.66 |
| A paper or issue reports this fault | own search | NOT CONFIRMED: none found by me either |

**Corrections and additions.** No number was wrong. Added:
1. **All six stereo results stored in the 2019 repository come from the marker boards, none from the chessboard in mm.** Their baselines are 554, 538, 521, 646, 222 and 238 points, so 184 to 228 mm and 78 to 84 mm (computed). The published baselines of artroom, pendulum, ladder and octogons (537, 538, 228, 222 "mm") lie in the same range as these raw numbers. This supports the fault, but it is not proof.
2. **The near scenes look right in mm.** The page's own example has f 1758.23 and baseline 111.53, which gives depths of about 0.75 to 2.6 m (computed). It shares its focal length with chess and curule. This fits a later calibration in mm.
3. **The app's README gives an example** with the robot a little over 12 feet (3.7 m) from the wall. The report quoted only its "about a foot apart". 3.7 m lies inside the corrected range. It names no scene, so this is weak support.
4. **The model check is weaker than the table suggests.** It uses one model family. Depth Pro with the true lens gives .29, .02, .34, .43, .38 on the same five scenes, so it fails on bandsaw under any unit.

**Strongest evidence against the answer.** Traproom does not fit (1.66 for MoGe-2 after correction). One factor for all five far scenes may therefore be wrong. The chessboard path of the same code works in mm, and it is unknown which path each published scene used.

**Unconfirmed:** the unit of any published far-scene baseline; which scenes the 2019 code calibrated; the baselines of bandsaw, traproom and skates.
**What would settle it:** one known length measured in both small views on the maker's page, with rules fixed first, or an answer from the makers. The second is a message to outsiders, so it needs the owner's yes.

---

## Limits of this check
- I opened every source that carries a decision, and not every source in the reports. The rest is marked "not reopened".
- Values from MAGE's Fig. 6 and S7 are read off plots, so about ±0.2.
- Nothing was downloaded, run or trained. No terms were accepted. No reserved set, main-test set or X11 file was opened.

---

## Correction (2026-12-23, after `FULL_FILE_CHECK.md`)
Added at the end; no status above changes. "l." = line of the owner's ideas file, now read in full.
1. **E01, point 7:** Booster's 12.9% belongs to the retrained model R158, not to MoGe-2 (l.1338). RELLIS-3D is nowhere in the file; HAMMER with the true lens is, for Metric3D (l.2012).
2. **E01, point 1:** the "True lens" column contains DIODE, whose right focal is not settled, so it is conditional. For MoGe-2 the gain stays without DIODE: .134 to .085, against .141 to .092 with it (calculated, `code/x12/e28_without_diode.out.txt`, raw, with another average than the table's .146 to .094). The other seven models are not covered by this remark.
3. **E29, more support, no proof:** the file measured the makers' small pictures and found the far labels at least 1.8, 2.4 and 2.6 to 3.1 times too large in three scenes (l.1568, derived there). This fits 2.835.
