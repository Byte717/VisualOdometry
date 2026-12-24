<!--
PAPER DRAFT 2, 2026-12-23, research driver. NOT A RESULT. It carries ending B of reports/PAPER_ENDINGS.md word for word (blocks between "ending:" comments). For any other result those blocks are exchanged, and the lines of section 10 there. code/endings_test.py checks that both files agree.
{{NAME}} = a slot; Appendix A lists them. Nothing may be guessed into one. The source of each number stands in a comment after it; "N012" is a row of reports/NUMBERS.md, "PN" is code/paper_numbers.out.txt.
WORDS NOT USED, by decision: "same mistakes", "today's best models", "averaging stops", "ceiling", "independent models", "most of the gain is everything a little farther", "before scoring" for the written forecast, "vanish", "lens repair", "recent models" without a list, "the metres are missing/there", "confirmed" for the constant. "Gain" = cut in average |e| against a named model. "Cut" = against the pooled error of two lines.
-->

<!-- ending:Title -->
# How Much Size Error Do Two Lines of Metric Depth Models Share? Shown on {{NAME X}}, {{TITLEWORD Y}} on {{NAME Y}}
<!-- end -->

{{AUTHORS}}

## Abstract

<!-- ending:Abstract, opening -->
Models that predict metric depth from one photo get the shape of a scene mostly right and its size often wrong, and their failures are known to fall partly on the same benchmark photos. We ask how much of the signed *size* error two separately developed lines of models (MoGe: MoGe-2 and MetricAnything; Uni: UniDepthV2-L and UniK3D-L) share from place to place, and what that costs when they are averaged. Both lines start from the same kind of image encoder and share all real training sets of MoGe-2, so we expected some sharing.
<!-- end -->
<!-- ending:Abstract, the test (A to D2) -->
We test it with the camera unknown, on two sets of places with laser depth that the model papers we could read do not name, with a rule that was fixed before we ran any model on these photos. Our claim was that on both sets the lines share part of this error, so that the root mean square error of their average lies less far below their pooled error (both lines taken together) than the 29% expected from unrelated errors with zero mean. The shared part c is 1 for equal errors and about 0 for unrelated ones.
<!-- end -->
<!-- ending:Abstract -->
On {{NAME X}} ({{N X}}) the lines share part of this error, in sign and size (c = {{C X}}), while on {{NAME Y}} this {{OUTCOME Y}}. On {{NAME X}} the root mean square error of the average lies only {{CUT X}} below the pooled error, not 29%. The claim needed both sets, so it is not shown. [F]
<!-- end -->
<!-- ending:Abstract, end -->
On 70 other places from three data sets that were new to us, a fixed average of four public models had 16.5% [5.2, 27.6] less size error than the model we had named in advance [F]; over the best single model there the gain was 8.1% [−8.2, 21.1]. [P] We also suggest a control for reports of progress: on seven benchmarks, with the camera unknown, moving every prediction of MoGe-2 4% farther, a number fitted on other photos, cuts its size error by 7.6% [5.0, 10.4]; with the true camera the same step makes it worse. [E] A size network that we trained failed its test: over that constant it gained only 3.8% [−1.3, 8.4]. [E] We claim no new method.
<!-- end -->
<!-- N043, N051, N227, N228, N223, N225; with the true camera: CLAIM2_RULING.md part 2, table 1 -->

> **Marks.** [F]: photos new to us, rule fixed first, scored once. [P]: rests wholly or partly on photos of an [F] test, computed after its score was known; description only. [E]: photos used before or public benchmarks; it can reject an idea, never establish one. No mark: method, reasoning, or other authors' findings.

---

## 1. Introduction

Models that predict metric depth from one photo now give depth maps of mostly the right shape. The common failure is size: the whole scene comes out too near or too far by one factor. In a study of 12 models on seven benchmarks, 79.3% of the failures it examined were of this kind (a failure is a photo with fewer than half of its pixels within a factor of 1.25 of the truth) [1]. <!-- N001 --> Geometry alone cannot fix this: a small room seen from near and a large room seen from far can give the same picture. A model must read size from what it knows, such as the usual size of doors, cars and people, and the lens that probably took the photo.

If another model gets the size right from the same photo, the photo did not force the error, unless that model was right by luck or knew the place. If all models are wrong in the same direction, the information may be missing, or all of them may misread it alike. It is known that such failures are partly shared: some photos defeat many models, and on two data sets most failing models err in the same direction [1]. Three things are left open for anyone who wants to combine models:

- how strongly the *amount and sign* of the size error agree on ordinary photos, beyond the eight laboratory sequences studied in [1];
- whether they agree at places that the models are not known to have seen;
- what the shared part costs when predictions are averaged.

**What this paper contributes**

<!-- ending:Contribution 1 -->
1. A test, fixed in advance, of how much signed size error two model lines share from place to place, at new places with laser depth. The conditions hold on {{NAME X}}, while on {{NAME Y}} the claim {{OUTCOME Y}}. The claim needed both sets, so it is not shown.
<!-- end -->
2. A check on data that were new to us: a plain average of four public models has 16.5% [5.2, 27.6] less size error than a model named in advance. [F] It is not shown to beat the best single model there (8.1% [−8.2, 21.1]). [P] <!-- N043, N051 --> Averaging is a protection for someone who does not know which model is the better one.
3. Two controls for a claimed gain in size: the older model plus one constant that was fitted elsewhere, and both models with the true camera. The second is common practice; we did not find the first for general depth models. We apply both to our own result. [E, P]

We claim no cause for the shared error, and we cannot tell information that is missing from the photo from information that both lines misread alike.

**How we came to this question.** We were looking for a new method. We wrote down 51 ideas in one round whose reject rules were written before the tests, tested 33 of them cheaply, and found none. <!-- N115 --> A later, unregistered search wrote down {{N_LATER_IDEAS}} more and tested {{N_LATER_TESTED}}. One reason came back: part of the error that is left is shared between models, between views, and with rulers measured through the models. Other failures had other causes, such as noisy comparisons and overfitting (S1). [E]

---

## 2. Related work

**Failures of metric depth models.** Jiang et al. [1] split each photo's error into size and structure. With known camera, at least 6 of their 12 models fail on 7.8% of the photos, and on these photos 99.5% (HAMMER) and 82% (DIODE) of the failing models err in the same direction. On eight laboratory sequences of a flat or zigzag board, the sequence explains 84% of the variation in signed size error, the model 7% and the interaction 10%. <!-- N185, N186; read again on arxiv.org/html/2611.20518 --> Several leads over MoGe-2 in their tables shrink or turn when the true camera is given. <!-- their Table 3, App. F --> Our starting point comes from that study. It does not average predictions. We add the signed errors of two lines, their split into a place part and a set average, and what averaging brings.

**Errors in common.** Eigen et al. [21] found that replacing the average log depth by the true one removed about 20% of the error. Kubota and Fukiage [23] compared the depth errors of 69 models after aligning scale and shift: models group partly by training set, and accurate models lie close together despite different designs. They remove the size error; we study it. In classification, whether models fail on the same inputs is studied as error consistency [22]. Shared training data make outcomes more alike [24], related language models tend to err alike [25], 17 vision-language models vote like about three [4], and many climate models count like fewer [2, 26]. <!-- [2], [26]: full texts not read --> In heart ultrasound, changing the architecture, random start, loss, training data or pretraining left the errors of two networks correlated at .77 or more; only a network that reads the video directly erred differently (about .3), and a weighted average with it was better than either [3]. That averages keep a shared error is textbook knowledge [5].

**Better size from one photo.** MAGE trains a separate size network on objects of known size [6]; our own training follows most of its design. Others take object sizes from a language model [7] or paint people into the photo as a ruler [8]. A digital zoom, which leaves the scene unchanged, moves the depth of several models [9].

**One constant as a control.** Jiang et al. [1] compute, in hindsight, the share that the best constant of each data set would remove. Others move one factor between domains for models without metric size [17], use one as a control in a medical task [18], or show older models with one factor per photo beside a new method [19]. Taking a factor from one retrieved photo of another data set lowered MoGe-2's share of pixels within a factor of 1.25 from 62.6 to 48.7%; with a mixed bank of references it changed little (63.5%) [20].

In a limited search we found no work that averages several metric depth models and measures the size error they share, and none that uses one constant, fitted on other data, as a control for general depth models. That does not prove that neither exists. <!-- constant: about 14 searches, CLAIM2_RULING.md part 3; averaging: X6_ideas.md 2.1. Repeat with a fresh reviewer. -->

---

## 3. Measuring size error

### 3.1 The error of one photo

For every pixel *p* with measured depth, let *d(p)* be the true depth and *d̂(p)* the predicted depth, both in metres. The size error of the photo is

> e = median over p of ln( d̂(p) / d(p) ).

It keeps its sign: e = −.10 means that the scene comes out about 10% too near. No prediction is rescaled to the truth. *Unknown camera* means that the model gets only the photo; *true camera* means that it also gets the true focal length, which says how strongly the lens magnifies. The camera is unknown unless we say otherwise.

A **place** is the smallest unit that we treat as separate: a room, a drive or a scene. Where no location is published we use blocks of time. We call photos **exposed** if we, or probably the model builders, had used them before.

**Gain** is the cut in average |e|, in percent, against a named model. Photos count equally within a place, places within a data set, and data sets equally; exceptions are named. Brackets are 95% intervals from redrawing whole places; in a few comparisons, listed in S7, every photo of NYUv2, iBims-1 and DDAD counts as its own place. The data sets are kept fixed, so an interval says how sure we are about these sets, not about a new one.

### 3.2 Models and lines

A **line** is a set of models that share the weights of a depth model or a maker. We use five public models:

| Line | Members | Why |
|---|---|---|
| MoGe line | MoGe-2 [10], MetricAnything (point-map model) [11] | MetricAnything starts from the weights of MoGe-2 |
| Uni line | UniDepthV2-L [13], UniK3D-L [14] | Same research group |
| Apart, in no condition | FoundationGeo-1.1 [12] | Other starting weights (DINOv3), but decoder, losses and most training sets of the MoGe models. [1] counts it in the MoGe family |

<!-- D48, D56; PROTOCOL.md section 2; LINES_RESULT.md; code/train_overlap.md -->

We do not count a shared image encoder, the part of a network that turns the photo into features. This is a choice: with it, all four models would be one line. On the seven benchmarks, models of different lines with encoders of the same family did not err more alike than others (mean correlation .44 over 12 pairs, against .47 over 11 pairs). [E] <!-- N307, PN part 3 -->

The lines are not unrelated either. All four models start from DINO image encoders. All eight real training sets of MoGe-2 (A2D2, Argoverse 2, ARKitScenes, BlendedMVS, MegaDepth, ScanNet++, Taskonomy, Waymo) are also in the lists of UniDepthV2 and UniK3D. <!-- lists read by the editor of the review, PAPER_DRAFT_REVIEW.md point 12 --> So some shared error is to be expected; the question is how much. It may come from the photo, the shared training data or the shared encoders.

### 3.3 How much two lines share

The error of a line at a place is the mean of its members' errors there. Write *a* and *b* for the errors of the two lines. The shared part is

> c = 2 · mean(a·b) / ( mean(a²) + mean(b²) ),

with means over places. c is 1 only when the errors are equal, and 0 when they are unrelated and at least one line is right on average. A common offset raises c, opposite offsets can push it below 0, and lines of unequal accuracy cannot reach 1. Let R = √((mean(a²) + mean(b²))/2) be the **pooled error** of the two lines. The root mean square error of their average lies below R by

> cut = 1 − √( (1 + c) / 2 ).

With c = 0 the cut is 29%, with c = .15 it is 24%, with c = .50 it is 13%. It is not measured against the better line, and it cannot be compared with the gain of section 3.1. <!-- N308, PN part 5 -->

*Example.* Three places have a = (.10, −.05, .20) and b = (.08, .02, .15). Then mean(ab) = .0123, mean(a²) = .0175 and mean(b²) = .0098, so c = .90 and the cut is 2.4%, from .117 to .114. Line b alone has .099: here averaging is 15% worse than the better line, although the formula shows a cut. <!-- N309, PN part 5 -->

Two lines may share an offset on a whole data set, or they may agree from place to place. So we also report *c_place*, which is c after each line's set average is subtracted, and the rank correlation of a and b, which a few extreme places cannot carry.

### 3.4 The ruler has errors too

If the measured depth is wrong at a place, every model seems wrong there in the same direction, which looks exactly like shared model error. We measure such ruler errors without any depth model, on scenes that are never scored, although many lie at places that are: 40 scenes in 26 capture groups (Wanderland) and 125 scenes in 26 places (trucks). We change one thing at a time and see how far the depth moves: a stricter filter against points seen through surfaces; the laser shifted, turned and timed to fit the edges in the photo; and, on trucks, a second laser up to 40 m. No second laser checks the truth beyond that.

This gives two upper 95% bounds per set: τ_place, after the average of each effect over places is removed ({{TAU_PLACE_W}}, {{TAU_PLACE_T}}), and τ_total ({{TAU_TOTAL_W}}, {{TAU_TOTAL_T}}). S7 says how they enter the test. Distance bands with τ_place above .03 or fewer than 10 places were cut beforehand: {{BANDS}}. Before any bound was known we had decided not to run the test if τ_total was above .025 in either set. <!-- PROTOCOL.md sections 5 to 7, D59. D68: no run above .025, without exception. -->

---

## 4. Data and tests

### 4.1 New places

| | Wanderland [15] | MAN TruckScenes [16], without motorways |
|---|---|---|
| Kind of place | Indoor and outdoor, on foot, New York City and Jersey City | Roads, mostly rural, southern Germany |
| Units | {{N_GROUPS}} capture groups ({{N_SCENES}} scenes) | {{N_TRUCK_PLACES}} places over 1 km apart, in {{N_TRUCK_CELLS}} map cells of 5 × 5 km |
| Photos | Three per scene, cut from the raw fisheye files | Two per place, one per front camera |
| Ruler | Hand-held laser scanner | Laser next to the camera |
| Range used | .5 to 30 m | 2 to 80 m |
| Masked | People and vehicles | The truck's own cabin and trailer |

<!-- today 105, 168, 75, 55: PROTOCOL.md section 3, D57; count again after the truth rules. "mostly rural": OPEN_POINTS.md, D57 -->

A capture group is a set of scenes recorded without a gap of more than 60 minutes; scenes are averaged inside it. Every photo is a centre cut, 65° wide, in 4:3 format, so that an unusual lens does not decide the result. The cuts measure {{PHOTO_SIZES}} pixels. None of the model papers that we could read names either set. That does not prove that no model saw these places; some training lists we read only through summaries. All four models of the two lines learned, directly or through their starting weights, from A2D2, a driving set from the same region of Germany with cameras from the same maker. <!-- PROTOCOL.md section 11 -->

### 4.2 The rule

The rule was fixed on {{REGISTRATION_DATE_AND_COMMIT}}, before we ran any depth model on these photos. The wording for every possible result was fixed in the same commit. In each set, three numbers must have a lower 95% bound of at least .15:

1. the place part c_place, corrected for the ruler;
2. the rank correlation;
3. c, corrected for the ruler, and also with all measured depths moved nearer and farther by τ_total, because a ruler that is off by the same amount everywhere would otherwise pass unnoticed.

The claim passes only if all three conditions hold in both sets. It is **refuted** if, in either set, the upper bound of c_place or of c, without correction, is below .25; this counts even if the three conditions hold. Anything else is "not shown". A set is not judged if over 5% of its places lack a prediction from one of the four models. With fewer than 60 capture groups or 30 map cells the test is not run. If conditions 1 and 2 hold and 3 fails, that is not a pass: we then report how far the average still lies below the pooled error. The test runs once. <!-- PROTOCOL.md sections 3, 6, 7, 8, 10 -->

**What we knew before.** On the ten exposed sets as they are, without ruler correction, the three conditions hold on four (NYUv2, iBims-1, DDAD, ZEDD), and two (KITTI, RELLIS-3D) would refute the claim. [E, P] <!-- N310, PN part 1 --> The bar of .15 is low: it means a cut of 24% instead of 29%. Still, the test was hard to pass. When we redrew exposed sets as if they were the new ones, both sets passed in about 1 of 5 runs at a ruler bound of .02 and in 1 of 10 at .025, and at least one set refuted the claim in about half of the runs. At least one set passed in about 7 of 10 runs at .02, so one passing set alone is weak evidence. [E, P] <!-- N311, N312: code/driver_x8/x8_odds.out.txt, 75 places in 55 cells -->

### 4.3 Photos used before

- **Seven public benchmarks:** NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE and HAMMER, 4,325 photos, with the per-photo results published with [1], and our own runs where we trained a model. <!-- N006 --> Model builders may have chosen their models on them, and MetricAnything lists DDAD as training data. <!-- FINAL_REPORT.md 5.3 -->
- **Three later sets:** ZEDD, RELLIS-3D and FIORD, 338 photos from 70 units (46 scenes, 20 blocks of time on one campus, 4 scenes on another). They were new to us when the average of four models was tested, and count as exposed since then. <!-- N041 -->

---

## 5. Results

### 5.1 On seven benchmarks, part of the size error can be removed

On the seven benchmarks, with photos equal within a set, the size error of MoGe-2 is .146, that of the model that did best on the other six sets (MetricAnything for six sets, FoundationGeo for DDAD) is .126, and that of a plain average of five models (MoGe-2, FoundationGeo, Depth Pro 2 L [27], UniDepthV2-L, UniK3D-L; not the five of section 3.2) is .097. [E] <!-- N007, N008, N009 --> The average gains 22.7% [17.6, 27.1] over the chosen models; if the choice is repeated in every draw, the interval is [10.1, 33.2]. [E] <!-- N012, N296 --> Over one fixed model it is smaller: 15.6% [9.6, 20.3] over MetricAnything and 12.8% [2.9, 22.7] over the largest Depth Pro 2, which was not on our list. The last three intervals were computed later. [E] <!-- N302, N303 -->

We then fixed an average of four models (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L; equal weights on log depth) and MetricAnything as the comparison, and scored both once on three data sets that were new to us.

**Table 1. Fixed average of four models against MetricAnything, unknown camera.** [F]

| Data set | Photos / places | MetricAnything | Average of four | Gain, % |
|---|---|---:|---:|---:|
| ZEDD | 46 / 46 | .291 | .251 | 13.6 [−2.3, 27.3] |
| RELLIS-3D | 200 / 20 | .171 | .136 | 20.5 [9.8, 32.6] |
| FIORD | 92 / 4 | .127 | .105 | 17.7 [−13.5, 51.9] |
| **All, sets equal** | 338 / 70 | .196 | .164 | **16.5 [5.2, 27.6]** |

<!-- N029 to N043: experiments/R2/gate1.json -->

The rule asked for at least 8%, an interval above 0 and no set more than 5% worse, and it was met. [F] <!-- N049 --> In side analyses fixed in advance, the gain runs from 14.8% [−.7, 29.3] without RELLIS-3D to 19.3% [2.8, 36.2] without ZEDD. The shape did not suffer: after rescaling to the truth, the relative depth error of the average was lower on all three sets. [F] <!-- N047, N304, N032, N036, N040 -->

**Our own controls** (section 5.5). Over MetricAnything plus one constant, .0265, fitted on the seven benchmarks, the average gains 15.6% [3.7, 26.5]; with the true camera for both, 22.7% [17.3, 28.5]. Over UniK3D, the best single model on these photos, it gains 8.1% [−8.2, 21.1], so it is not shown to beat every single model. With the true camera UniDepthV2 alone is better than the average (by point value also UniK3D); this comes from RELLIS-3D. [P] <!-- N313 to N315, PN part 2; N051 -->

<!-- ending:Heading -->
### 5.2 Two lines at new places: shown on {{NAME X}}, not on {{NAME Y}}
<!-- end -->

<!-- ending:5.2 -->
With the camera unknown, the two lines share part of their size errors from place to place, in sign and size, on {{NAME X}}, while on {{NAME Y}} this {{OUTCOME Y}}. The claim needed both sets, so it is not shown. [F] (Table 2)

{{FULL X}} [F]

{{FULL Y}} [F]

One passing set is weak evidence: when we redrew exposed sets as if they were the new ones, at least one of the two passed in about 7 of 10 runs at a ruler bound of .02 and in about 6 of 10 at .025. [E, P] So the result stands for {{NAME X}} and its camera only. We do not say that the two lines share size error in general.
<!-- end -->

**Table 2. Two model lines at new places, unknown camera.** [F] {{TABLE_2}}

{{NOTES_2}} <!-- table head, cells and notes: PAPER_ENDINGS.md section 3 -->

**Figure 1.** {{FIG_VIEWS}} <!-- one place where both lines err in the same direction and one where they do not, from exposed photos, picked by a rule; filled before the run or deleted -->

### 5.3 On seven benchmarks, a relative adds less than a new line

**Table 3. Average size error by number of lines, seven benchmarks, unknown camera.** [E]

| Lines | Size error | Gain of the added line, % |
|---:|---|---|
| 1 | .141 [.128, .155] | – |
| 2 | .118 [.105, .131] | 16.8 [14.6, 19.1] |
| 3 | .107 [.095, .120] | 9.0 [7.5, 10.8] |
| 4 | .101 [.089, .114] | 5.5 [4.4, 6.8] |

*Lines: MoGe (MoGe-2, MoGe-3, MetricAnything), Uni (UniDepthV2, UniK3D), FoundationGeo, Depth Pro (Depth Pro, Depth Pro 2). Means over all choices of that many lines; in the same counting MetricAnything alone has .112. Our first count, with FoundationGeo in the MoGe line, is in S3.* [E]

<!-- LINES_RESULT.md, "Tables", 2 and 3, "U corrected"; .112: N316, PN part 4. Two agents computed the tables with separate programs. -->

The fourth line still helps, and we see no end of the gain there. [E] Averaging two models of the same line gains 5.8% [4.9, 7.0] over their mean, two models of different lines 16.1% [14.2, 18.2]; this comparison was added after we had seen the results. [E] <!-- LINES_RESULT.md table 7b --> S3 has more on common origin. A user should look for a second model of similar accuracy whose errors differ: an arbitrary pair is on average about 9.5% worse than its better member. [E] <!-- N023 -->

The shared part differs strongly between data sets (Table 4).

**Table 4. The two lines on the ten exposed sets, unknown camera.** [E, P] *Places in brackets. Last column: cut in root mean square error of the average against the better of the two lines, in %; the better line is known only afterwards.*

| Data set | Average error, MoGe line | Uni line | c | c_place | Against the better line |
|---|---:|---:|---:|---:|---:|
| iBims-1 (100) | −.058 | −.007 | .69 [.45, .81] | .73 [.46, .82] | −27.6 [−38.1, −15.4] |
| DDAD (50) | −.024 | −.045 | .61 [.47, .72] | .49 [.30, .63] | −8.5 [−26.6, 6.5] |
| HAMMER (7) | +.051 | +.228 | .60 [−.35, .88] | .77 [.12, .94] | −16.2 [−50.7, 17.7] |
| FIORD (4) | −.079 | −.082 | .60 [−.51, .73] | .41 [−.85, .98] | −31.5 [−68.0, 41.6] |
| ZEDD (46) | −.295 | −.016 | .55 [.36, .72] | .71 [.56, .86] | −2.0 [−28.9, 13.4] |
| NYUv2 (157) | −.003 | +.076 | .40 [.24, .52] | .77 [.69, .84] | −8.2 [−18.4, 1.5] |
| DIODE (20) | −.113 | −.041 | .30 [−.12, .69] | .14 [−.20, .46] | 13.1 [−7.4, 27.6] |
| ETH3D (10) | −.004 | +.105 | .09 [−.49, .67] | .20 [−.49, .68] | −16.8 [−91.3, 18.4] |
| RELLIS-3D (20) | −.036 | +.151 | −.24 [−.47, −.04] | .35 [−.15, .84] | −25.2 [−101.7, 18.6] |
| KITTI (28) | −.128 | +.047 | −.32 [−.71, −.05] | .69 [.31, .81] | −3.3 [−52.8, 46.3] |
<!-- N321 to N330, PN part 1. The point values agree with CLAIM2_RULING.md part 2, table 4, and with code/lead_x10/avg_vs_lines.out.txt; the interval ends differ by random draws. -->

On KITTI the averages of the two lines have opposite signs, yet their errors rise and fall together from place to place. The average then lies far below the pooled error (42%), but it is not better than the Uni line alone. [E] This is no general rule: on DIODE [E] and RELLIS-3D [P] the place part is open. That models share failures within scenes and differ by an offset per data set was already known [1].

**Averaging protects a user who does not know which line is better.** It beat the better line only on DIODE, and not clearly. Over the ten sets the average has a root mean square error of .131, the MoGe line .145 and the Uni line .163. [E, P] <!-- N317, PN part 1 -->

{{OBJECT_SWAP}} <!-- begins "This is a description on photos seen before and does not show a cause."; filled before the run or deleted -->

### 5.4 On seven benchmarks, one constant is a strong opponent

On photos outside the seven benchmarks we fitted one number, .0407 in ln units, which moves every prediction of MoGe-2 about 4% farther. On the seven benchmarks this alone cuts its size error by 7.6% [5.0, 10.4]; the effect runs from −8.6% on ETH3D to 19.7% on KITTI (Table S6). [E] <!-- N227, N228 -->

So a model that is only compared with MoGe-2 can look better in size for a reason that has little to do with reading photos. We met this ourselves. After a smaller network had failed (S1), we trained a size network on 2,295 places from seven data families, with three random starts: a copy of MoGe-2's encoder that sets only the overall size, while the shape network stays frozen, as in MAGE [6]. <!-- N111, N231 --> It met two of its three conditions: it was better than MoGe-2 at held-out places of 5 of 6 training families, and it had 11.1% [7.3, 14.9] less size error on the seven benchmarks. It did not meet the third: over MoGe-2 plus one constant it gained 3.8% [−1.3, 8.4]. So it failed. [E] <!-- N253, N223, N225 -->

The third condition was added after we had seen errors on the places used for early stopping, but before any score on the check places or the benchmarks was read; under an earlier version of the rule the network would have passed. [E] <!-- FINAL_REPORT.md 6.8, late change 2; N211 --> The constant alone gives about two thirds of its gain, and without KITTI the gain is 3.4% [−.9, 7.4]. [E] <!-- N240 --> Outside the benchmarks it was 28.4% [20.8, 35.5] better than MoGe-2 on ZEDD and 18.6% [.7, 30.2] worse on FIORD. [P] <!-- N263, N265 --> This does not show that it learned only a constant: the interval over the constant reaches 8.4%. The full test, two known leaks and the results per data set are in S5.

Sharing one size over the views of a scene, and three other sources of size, did not pass their tests either; all are in the supplement, with the rules we had set before. [E]

### 5.5 Two controls for a gain in size

Table 5 puts large published models beside MoGe-2: plain, with the constant, and with the true camera for both.

**Table 5. Gain in size error over MoGe-2 on seven benchmarks, %.** [E]

| | Unknown camera, over MoGe-2 | Unknown camera, over MoGe-2 plus one constant | True camera for both, over MoGe-2 |
|---|---:|---:|---:|
| MoGe-2 plus one constant | 7.9 [5.4, 10.7] | – | −15.3 [−19.7, −11.7] |
| Depth Pro 2, largest | 23.7 [17.2, 29.4] | 17.1 [8.8, 24.4] | 8.8 [−6.0, 21.0] |
| MetricAnything | 20.6 [14.6, 26.8] | 13.8 [8.3, 19.2] | −12.0 [−19.7, −6.0] |
| UniK3D-L | 11.9 [2.4, 21.1] | 4.3 [−5.8, 13.6] | −2.4 [−18.6, 11.0] |
| FoundationGeo-1.1 | 11.3 [1.1, 20.2] | 3.7 [−8.5, 13.7] | −15.0 [−31.8, −1.7] |
| Depth Pro 2 L | 9.1 [1.9, 15.5] | 1.3 [−7.1, 8.4] | −4.3 [−16.8, 5.2] |
| UniDepthV2-L | −11.9 [−23.9, −.4] | −21.5 [−34.6, −9.5] | −33.9 [−54.0, −17.6] |

*Left out of 18 published runs: four large ones (another MoGe-2, two sizes of MoGe-3, Depth Pro), none better than MoGe-2 with an interval above 0 in any column, and eight smaller sizes, all worse than MoGe-2 without the camera. MoGe-2's error is .146 when photos count equally within a set (5.1) and .141 when places do (5.4 and here). Section 5.4 uses our own run of MoGe-2, this table the published one, so the same constant gives 7.6% there and 7.9% here.* [E]

<!-- CLAIM2_RULING.md part 2, tables 1 to 3; experiments/X4/K42/result.json. The largest Depth Pro 2 is "H+" in [1]. -->

- **The constant.** Of the 18 runs, five beat plain MoGe-2 with an interval above 0, and two of them, MetricAnything and the largest Depth Pro 2, still beat MoGe-2 plus the constant. The five gains fall from 9 to 24% down to 1 to 17%. Several runs are sizes of one model. [E]
- **The camera.** With the true camera, none of the 18 beats MoGe-2 with an interval above 0. Four of the five leads turn into small or clear losses; the largest Depth Pro 2 keeps 8.8% [−6.0, 21.0], and 16.4% [2.2, 28.1] without KITTI, so a real lead is not ruled out. The averages behind this are published [1]; we add intervals. [E] On our three later sets UniK3D (23.7% [12.8, 35.0]) and UniDepthV2 (37.5% [27.8, 46.5]) are ahead of MoGe-2 with the true camera. This comes from RELLIS-3D, where the true camera raises MoGe-2's own error from .234 to .479; on the other two sets neither is ahead. [P] <!-- N318, N319, PN part 2 -->
- **What the constant does.** With the true camera it raises MoGe-2's error on all ten exposed sets, on seven with an interval that excludes 0. [E, P] This fits [1], where most of MoGe-2's too-near tendency goes away with the true camera. Even without the camera it hurts on NYUv2 (−8.2% [−15.4, −1.1]); on ETH3D this is open (−6.7% [−22.0, 10.0]). [E]

The run on the new places also gives this comparison, for each set and without a condition, for the models of section 3.2 and the constant; the largest Depth Pro 2 {{is / is not}} included. This is no new test of the trained network, and section 5.4 and Table 5, on the same photos with the same constant, are not separate evidence. {{CONTROLS_NEW}} <!-- PROTOCOL.md section 9a -->

**We suggest** showing a gain in size beside both controls. The true camera is common and recommended in [1]; the constant costs one extra row in a table.

---

## 6. Limits

- **Two lines are two lines.** They share training sets and a family of encoders. The test cannot separate these causes, and it says nothing about further lines.
- **Two data sets.** Our claim {{LIMIT}}. Wanderland covers two neighbouring cities and one kind of camera, TruckScenes one vehicle type in one region.
- **The rulers are not checked by others.** The maker of Wanderland's scanner states an accuracy of centimetres, its paper millimetres; the range error of the truck lasers is not stated. <!-- DATASET_CANDIDATES.md, fresh test entries 1 and 2 --> Our bounds miss an error that is common to all filters, fits and lasers.
- **Only Table 1 and the test of section 4.2 use data that were new to us.** Everything marked [E] can reject an idea but cannot establish one. Seven chosen benchmarks are not a random draw of data sets, and Tables 4 and 5 were made after many looks at these photos.
- **Table 1 rests on few places.** RELLIS-3D and FIORD are one campus each, and FIORD was published without metric units: we fitted its scale to its laser scans ourselves. <!-- FINAL_REPORT.md section 10, fault 2 --> The four models had been chosen on the seven benchmarks.
- **What we did not measure.** Edges and surface directions were not scored. Only two of the three runs of the trained network were run a second time, on 120 photos; they gave the stored errors. <!-- FINAL_REPORT.md section 10, fault 7; D65 -->

**Departures from our own rules** (details in S6). Published results of 81 locked ETH3D photos entered one average that we did not use; no locked photo was opened. <!-- N288 --> The conditions of the network's test were changed several times before its score was read. The conditions of both tests were chosen after we had seen exposed photos. Five places and groups left the lists of new places before any model saw them. One choice of ruler scenes was withdrawn before any measurement. One program was committed only after its score.

**How the work was done.** Language-model agents planned the study, wrote the code, ran the tests, checked each other's results and wrote this text, on a mission set by one person. "Checked" in this paper means checked by a separate agent. No person outside the project has reviewed the results. {{HUMAN_REVIEW}}

---

## 7. Conclusion

<!-- ending:Conclusion -->
With the camera unknown, two separately developed lines of metric depth models shared part of their size errors from place to place on {{NAME X}} (c = {{C X}}), while on {{NAME Y}} this {{OUTCOME Y}}. On {{NAME X}} the root mean square error of their average lay only {{CUT X}} below the pooled error of the two lines, not the 29% expected from unrelated errors with zero mean. The claim needed both sets, so it is not shown. [F] One passing set is weak evidence.
<!-- end -->

<!-- ending:Conclusion, end -->
A fixed average of four models had 16.5% [5.2, 27.6] less size error than the model we had named in advance, on photos that were then new to us. [F] It is not shown to beat the best single model there (8.1% [−8.2, 21.1]). [P]

Two suggestions rest on photos seen before. When averaging, look for a second model of similar accuracy whose errors differ; another model of the same line added less over the pair's mean. [E] When reporting progress in size, show the baseline with one constant fitted elsewhere, and both models with the true camera. Of 18 published runs, five had less size error than MoGe-2 with an interval above 0, two still did against MoGe-2 plus the constant, and none did with the true camera. There the largest Depth Pro 2 kept 8.8% [−6.0, 21.0], so a real lead is not ruled out. [E]

We looked for a method that reads size better and did not find one. That is not evidence that none exists.
<!-- end -->

---

## References

<!-- Titles and authors read from arXiv's records by the editor of the review, unless a comment says otherwise. -->

1. H. Jiang, Y. Luo, Z. Song, X. Li, Z. Lou, R. Xu. What the Averages Hide: Monocular Metric Depth Models Still Fail in Everyday Scenes, Mostly on Scale. arXiv 2611.20518.
2. R. Knutti, R. Furrer, C. Tebaldi, J. Cermak, G. A. Meehl. Challenges in combining projections from multiple climate models. Journal of Climate 23(10), 2739–2758, 2010. <!-- full text not read -->
3. E. Iyer, J. V. Stough. Shared errors across segmentation architectures limit the accuracy of automated ejection fraction. arXiv 2612.32263.
4. Z. Bugaud. Hidden Clones: Exposing and Fixing Family Bias in Vision-Language Model Ensembles. arXiv 2603.17111.
5. D. Wood, T. Mu, A. Webb, H. Reeve, M. Luján, G. Brown. A Unified Theory of Diversity in Ensemble Learning. arXiv 2301.03962.
6. G. He, L. Jin, P. P. Srinivasan, H. Averbuch-Elor, W.-C. Ma, G. Kopanas, N. Snavely, A. Holynski, J. T. Barron, P. Henzler, D. Verbin. MAGE: Metric Agentic Geometry Estimation using Accidental Rulers. arXiv 2612.17342.
7. L. Yang, Y. Zhang, Z. Liu, Z. Song, K. Wu, Y. Gao, J. Su, Y. Li. UniMetric: Universal Metric Scale Recovery for Visual Geometry Foundation Models. arXiv 2610.16945.
8. Y. Zhao, H. Bian, K. Chen, P. Ji, L. Qu, S.-Y. Lin, W. Yu, H. Li, H. Chen, J. Shen, B. Raj, M. Xu. Metric from Human: Zero-shot Monocular Metric Depth Estimation via Test-time Adaptation. NeurIPS 2024. <!-- title and authors from a search of the proceedings, 2026-12-23 -->
9. P. Zsoldos. Zoom Breaks Metric Depth: Zero-Shot Depth Models Read Scale from Content, Not from the Camera. arXiv 2612.32398.
10. R. Wang, S. Xu, Y. Dong, Y. Deng, J. Xiang, Z. Lv, G. Sun, X. Tong, J. Yang. MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details. arXiv 2507.02546.
11. B. Ma, J. Yang, D. Di, X. Zhang, J. Cui, H. Li, Y. Xie, W. Chen. MetricAnything: Scaling Metric Depth Pretraining with Noisy Heterogeneous Sources. ECCV 2026, arXiv 2601.22054.
12. M. Liu et al. FoundationGeo: Learning Spatial Pixel-Wise Fields for Monocular Metric Geometry. ECCV 2026, arXiv 2607.11588. <!-- full author list: check -->
13. L. Piccinelli, C. Sakaridis, Y.-H. Yang, M. Segu, S. Li, W. Abbeloos, L. Van Gool. UniDepthV2: Universal Monocular Metric Depth Estimation Made Simpler. arXiv 2502.20110.
14. L. Piccinelli, C. Sakaridis, M. Segu, Y.-H. Yang, S. Li, W. Abbeloos, L. Van Gool. UniK3D: Universal Camera Monocular 3D Estimation. arXiv 2503.16591.
15. X. Liu, J. Li, Y. Deng, R. Chen, Y. Zhang, Y. Ma, L. Guo, Y. Li, J. Zhang, C. Feng. Wanderland: Geometrically Grounded Simulation for Open-World Embodied AI. CVPR 2026, arXiv 2511.20620.
16. F. Fent, F. Kuttenreich, F. Ruch, F. Rizwin, S. Juergens, L. Lechermann, C. Nissler, A. Perl, U. Voll, M. Yan, M. Lienkamp. MAN TruckScenes: A multimodal dataset for autonomous trucking in diverse conditions. NeurIPS 2024 Datasets and Benchmarks, arXiv 2407.07462.
17. A. Dana, N. Carmel, A. Shomer, O. Manela, T. Peleg. Do More With What You Have: Transferring Depth-Scale from Labeled to Unlabeled Domains. arXiv 2303.07662.
18. X. Xiong, A. Dunn Beltran, J. Choi, S. K. McGill, M. Niethammer, R. Sengupta. Understanding Model Behavior in Monocular Polyp Sizing. arXiv 2605.20461.
19. K. Wang, K. Zheng, W. Hu, Y. Shi, C. Guo, J. Wu. H-MoGe: Leveraging Human-Scale Cues for Metric Monocular Geometry. arXiv 2612.03132.
20. Z. Xiao, S. Zhao, Y. Xiu. ContextDepth: Boosting Metric Depth Estimation via Richer Context. arXiv 2612.15290.
21. D. Eigen et al. arXiv 1406.2283. <!-- title and authors: check -->
22. R. Geirhos et al. Error consistency. arXiv 2006.16736. <!-- full title and authors: check -->
23. Kubota, Fukiage. arXiv 2512.08163. <!-- first names and title: check -->
24. R. Bommasani et al. arXiv 2211.13972. <!-- title and authors: check -->
25. Kim et al. arXiv 2506.07962. <!-- title and authors: check -->
26. C. Pennell, T. Reichler. On the Effective Number of Climate Models. Journal of Climate 24(9), 2358–2367, 2011. <!-- full text not read; first names: check -->
27. P. Hu, M. Mihajlovic, L. Duong, L. Lipson, W. Dong, A. Delaunoy, S. R. Richter, V. Koltun. Depth Pro 2: Sharp and Temporally Consistent Metric Monocular Depth. arXiv 2611.26603.
28. Metric3D v2. <!-- check -->
29. Depth Anything 3. <!-- check -->
30. DepthVLM. <!-- check -->

Data sets still to be cited: NYUv2, KITTI, ETH3D, iBims-1, DDAD (arXiv 1905.02693), DIODE (arXiv 1908.00463), HAMMER (arXiv 2205.04565), ZEDD (arXiv 2603.26658), RELLIS-3D (arXiv 2011.12954), FIORD (arXiv 2504.01732), ARKitScenes (arXiv 2111.08897), Argoverse 2 (arXiv 2301.00493).

---

## Supplement

Tables S1 to S3 come from the run: S1 every row that the plan lists as "reported only", S2 and S3 the two controls on each new set. {{TABLES_S1_S2_S3}}

### S1. What we tried and what became of it

| Attempt | Result | Data |
|---|---|---|
| 51 written ideas; the 33 tested ones mostly combine, weight or rescale existing predictions | 26 rejected, 5 unclear, 1 test not valid, 1 passed its first test and was dropped later | [E] |
| Labels from many views of one scene | Needed 15% in one indoor and one outdoor family. Both halves of ETH3D, ten scenes, reached it, a pass by the letter. Ruled not passed, because the plan had called ETH3D too small. Argoverse 2 got several times worse | [E] |
| Sharing one size over all views of a scene | No steady help. On ARKitScenes video the error was 1.6% larger (gain −1.6% [−10.7, 4.3]), on ten ETH3D scenes 23.8% [12.4, 35.8] smaller, on Argoverse 2 about five times as large | [E] |
| Small size network, 849 training places | 40.1% [22.6, 58.1] worse than MoGe-2 (places counted in an older, finer way) | [E] |
| Larger size network, 2,295 training places | Sections 5.4 and S5. Failed one of three conditions | [E] |
| Do narrow lenses explain the errors with known camera? | No: 0 of 5 models | [E] |
| Three other sources of size | Section S2. All stopped at the first check | [E, P] |
| Pasting a tile from another photo that agrees at its border and differs inside | Not scored. No such tile was found in 80 pilot cases, where 60% were needed, because surfaces run on. This says nothing about the idea itself | [E] |
| Later search | {{LATER_TESTS}} | [E] |
| A test meant to tell missing from misread | Not built: on paper no outcome could have been used. Not counted as tested | – |

<!-- N115; N059 to N073, N199, N306, experiments/R2/G2_RESULT.md; N090, N092; experiments/X1/K1/RESULT.md -->

We looked 279 times at the half of the screening photos that was kept for judging; 147 of these looks were checks by a second agent. [E] <!-- N117, N118 --> A written forecast for the larger network, made after the first score files existed but before the verdict was computed, gave the outcome that occurred a chance of 15% and a pass 35%. <!-- experiments/R4_final/C1/RESULT.md -->

### S2. Second opinions that did not help

We asked three other sources for a second opinion on size. Each had to have errors at most 1.5 times as spread out as those of the four-model average, a correlation with its errors of at most .3, and an answer for enough photos (50%, for real objects 30%).

**Table S4. Three other sources of size, 100 photos from ten data sets.** [E, P]

| Source | Photos answered | Spread (limit 1.5) | Correlation (limit .3) |
|---|---:|---:|---:|
| A person or door painted into the photo by an image editor | 55% | 1.39 | **.63** |
| A language model that says which of two photos shows the farther scene | 98% | **3.34** | .19 |
| Real objects in the photo, with sizes from a language model | 32% | **1.82** | **.79** |

<!-- N095 to N106, N203, N206: results/r4_B/score/*.json; three checkers: experiments/R4_final/B_sources/RESULT.md -->
*Bold: limit broken. The first and third source were repaired after we had seen their first pictures. Their first versions failed too (spread / correlation 1.76 / .23 and 2.87 / .56).*

All three failed. In their final versions the rulers made errors that move with those of the depth models, and the comparisons were too noisy. [E, P] A likely reason for the first is that a ruler inside the photo is measured with the depth model's own geometry. This concerns these three sources as we built them, not every cue in a photo.

### S3. More on lines

With FoundationGeo counted in the MoGe line, our first count, there are three lines without the camera, and the second and third add 17.6% [14.7, 20.7] and 9.5% [7.2, 12.1]. With the true camera there are seven lines (also Metric3D v2 [28], Depth Anything 3 [29] and DepthVLM [30], and MetricAnything's depth-map model joins the MoGe line). The seventh adds 1.5% [1.1, 2.0]; without HAMMER, a set with seven places, it adds 2.5% [1.9, 3.2]. [E] <!-- N320; LINES_RESULT.md tables 2, 3, 7a -->

Does common origin still matter once the correlation of two models' errors is known? The effect on the pair's gain, in points per standard deviation of the label, is −1.1 [−3.6, .8] if UniDepthV2, UniK3D and FoundationGeo are three families of their own, −2.3 [−4.5, −.3] if FoundationGeo is counted with MoGe, and −4.2 [−5.6, −2.3] with the line table we had fixed first (this one computed later). We draw no conclusion. [E] <!-- N025, N189, N305 -->

One description, which shows no cause: a small network with another image encoder (SigLIP 2), trained only on sources that none of the four averaged models lists, repeats .63 [.25, .97] of the error of the average of four models inside data sets. Faults of the depth rulers count in this number too. [E] <!-- N331; K50, 330 exposed photos, 198 places, ten sets, unknown camera -->

**Figure S1.** Size error against the number of averaged lines, with the curve expected if only the average error of each data set were shared. [E] <!-- to be drawn from LINES_RESULT.md tables 3 and 5 -->

### S4. The camera, and a bound

On the seven benchmarks the unknown camera accounts for part of the error: with the true camera MoGe-2's size error falls from .141 to .092. [E] On RELLIS-3D it rises, from .234 to .479. [P] <!-- LINES_RESULT.md; PN part 2 -->

**The camera and averaging.** The average of five models of section 5.1 gains 33.3% [27.2, 38.9] over MoGe-2 with unknown camera and 10.0% [.8, 17.4] with known camera (photos equal within a set, as there). [E] <!-- N017, N018 --> Giving the true focal length to the average of four models cuts its size error by 25.3% [9.1, 37.7] on ten ETH3D scenes, 21.0% [15.0, 26.3] on ARKitScenes video and 11.2% [4.2, 18.4] on Argoverse 2. [E] <!-- N075, N076, N077 --> Over the three sets of Table 1 it makes the average 28.1% [11.4, 49.3] worse, and all of that loss comes from RELLIS-3D, one campus seen by one camera. [P] <!-- N198, N058 --> We cannot explain this case.

**An upper bound on what a photo may lack.** If two lines do not misread in opposite ways, the part missing from the photo is at most the mean product of their errors. On the 654 NYUv2 photos its root is .067 without the camera and .056 with it, that is about 7% and 6% in size, counted per photo and after each line's average error on the set is removed. [E] <!-- experiments/X6_claim1/K46/RULING.md --> We cannot tell missing from misread alike.

### S5. The trained network: test and results per data set

**Table S5. Test of the trained size network.** [E]

| Condition, all three needed | Result | Met |
|---|---|---|
| Better than MoGe-2 at held-out places of at least 5 of 6 training families | 5 of 6 | yes |
| At least 8% less size error on the seven benchmarks, interval above 0 | 11.1% [7.3, 14.9] | yes |
| Better than MoGe-2 plus one constant, interval above 0, for two versions of the constant | 3.8% [−1.3, 8.4] and 3.3% [−2.0, 8.1] | **no** |
<!-- N253, N223, N225, N226, N247, N244, N258, N251: results/r4_C1/verdict.json. An earlier version of the rule: 6 of 7 families and 8% on the benchmarks -->

The seventh family, a driving simulator, has one check place and was not counted. The first condition used values without intervals. Under an earlier version of the rule (6 of 7 families and 8% on the benchmarks) the network would have passed. Hypersim got 41.9% [18.2, 75.3] worse, and for ARKitScenes the interval includes 0 (8.2% [−5.2, 19.3]). Two leaks are known: posters shared between homes in ARKitScenes, and 23 of 40 held-out Argoverse 2 drives within 30 m of a training frame. Without them it is still 5 of 6, but ARKitScenes then gains only 1.9% [−11.3, 13.3]. [E]

**Table S6. The trained network beside one constant: gain over MoGe-2 in %, unknown camera.** [E]

| | NYUv2 | KITTI | ETH3D | iBims-1 | DDAD | DIODE | HAMMER | All seven | Without KITTI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Trained network | −21.7 | 41.6 | −9.4 | 13.8 | 5.6 | 15.4 | −2.0 | 11.1 | 3.4 |
| One constant | −8.1 | 19.7 | −8.6 | 12.3 | −.4 | 11.4 | 6.3 | 7.6 | 4.6 |

<!-- N232 to N241. Figure 3 = reports/figures/c1_sets.png -->

- **What it learned about single photos mostly stayed at home.** We compared the correction that the network made with the one that MoGe-2 needed; a slope of 1 is right and 0 is useless. Inside a data set the slope is .48 at held-out places of its own training families and .11 on the benchmarks. [E] <!-- N275, N273 -->
- **The best constant in hindsight** would bring 8.5% [4.6, 12.5]. [E] <!-- N230 -->
- **It did more than move everything farther.** It moved ETH3D nearer and KITTI farther. [E] <!-- N277 -->

### S6. Departures from our own rules

- **Locked photos.** Some ETH3D scenes were locked for later use. In one check of baselines, published results of five models were averaged over all 454 ETH3D photos, 81 of them from locked scenes. No locked photo was opened, no number for a locked scene was shown, and nothing here uses that average. Read strictly, it still breaks our rule. <!-- N288 -->
- **Changed conditions.** Before its score was read, the rule for the trained network changed: the family bar went from 4 of 5 to 6 of 7 to 5 of 6, with one simulated family taken out of the count; the comparison with one constant was added, later with a second version of the constant; and the benchmark photos were prepared like the training photos. Two of the three runs were started before the winning setting had been chosen. <!-- FINAL_REPORT.md 6.8, late changes -->
- **Conditions chosen after seeing exposed photos.** This holds for the test of two lines too (section 4.2).
- **Scenes that left the list before any model saw them.** Three truck places, because a format check had read their laser and compared it with the photo; one Wanderland scene, because we had opened it; and one capture group shot 12.6 minutes after it. Our first choice of 60 truck scenes for the ruler error was withdrawn before any measurement, because 36 of them lay at one spot. The 40 Wanderland ruler scenes are not scored, but they lie in 26 capture groups that also hold scored scenes. <!-- D49, D55, D57 -->
- **Late commit.** The reviewed program that first compared the 18 published runs with one constant was committed only after its score. <!-- D47 -->

### S7. Intervals, ruler bounds, number of places, licences

**Intervals.** Every photo of NYUv2, iBims-1 and DDAD counts as its own place in section 5.1, in Table 3 and the two sentences on pairs under it, and for the average of five models in S4. The intervals on common origin in S3 redraw models. The test of section 4.2 redraws capture groups and map cells.

**Ruler bounds.** The effects are combined, places counting equally. Let σ be the root mean square of the line errors (without set averages for c_place). Condition 1 of section 4.2 uses (√c_place − τ_place/σ)², which is zero if c_place or the bracket is negative. Condition 3 uses c − τ_total²/σ². <!-- PROTOCOL.md sections 6 and 7 -->

**Small gains need many places.** To find a 5% gain in about 80% of tests takes about 71 to 502 separate places if results vary moderately between places (an assumption), and 300 to 2,983 with the spreads that we measured on the photos of Table 1 between our average and two single models, MetricAnything and UniK3D. [P] <!-- N167; experiments/R4_final/power.json -->

**Licences.** The average of four models contains models for non-commercial use only.

<!--
APPENDIX A. SLOTS (not for print). The texts for every ending stand in reports/PAPER_ENDINGS.md and nowhere else.
| Slot | Filled by | When |
|---|---|---|
| AUTHORS, HUMAN_REVIEW | the owner | open |
| REGISTRATION_DATE_AND_COMMIT, "is / is not" (largest Depth Pro 2) | the plan | at registration |
| N_LATER_IDEAS, N_LATER_TESTED, LATER_TESTS (tested, rejected, not readable, open; one line) | EXPERIMENT_LEDGER.jsonl | at registration, again before submission |
| N_GROUPS, N_SCENES, N_TRUCK_PLACES, N_TRUCK_CELLS (today 105, 168, 75, 55) | count after the truth rules | before the run |
| TAU_PLACE_W, TAU_PLACE_T, TAU_TOTAL_W, TAU_TOTAL_T, BANDS (or "none was cut") | ruler error | before the run |
| PHOTO_SIZES (both sets; how many scenes have small photos), and whether "cut from the raw fisheye files" in the table of 4.1 stays | the ruling on D70 | before the run |
| OBJECT_SWAP (K41, K1b), FIG_VIEWS | exposed photos | before the run, or deleted |
| every slot inside an "ending:" block, LIMIT, TABLE_2, NOTES_2, CONTROLS_NEW, TABLES_S1_S2_S3 | the run, by PAPER_ENDINGS.md | after the run |

NOT COUNTED A SECOND TIME: the intervals of the common-origin values in S3; N115, N117, N118 (counts from our log); the printed values of Table S4 (the outcome was checked by three).
BEFORE SUBMISSION: references marked "check"; the full texts of [2] and [26]; [17] to [20] opened by whoever keeps that paragraph; a novelty search by someone who has not written this draft; whether c has a name in older work (perhaps the identity coefficient of Zegers and ten Berge, Psychometrika 50(1), 1985: the formula could not be read, so it is not cited).
-->
