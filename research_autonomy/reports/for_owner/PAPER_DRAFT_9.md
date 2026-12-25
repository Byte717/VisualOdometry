*Reading copy of draft 9, 24 December 2026, made from `reports/PAPER_DRAFT.md` without its working comments. New since draft 8: what makes the difference between the two ways of feeding the photos on KITTI. See "What does it" in section S8 and one sentence under "How the photos are fed" in 5.5. Words in double braces are still open: AUTHORS and HUMAN_REVIEW (you), MAKERS (the data makers were asked on 24 December 2026; filled once they answer, or on the day of submission) and AGENT_VERSIONS (filled before submission).*

# How Much of a Size Gain in Metric Depth Is One Constant? Controls on Seven Benchmarks, and a Test at New Places That We Did Not Run

{{AUTHORS}}

## Abstract

From one photo, metric depth models mostly get a scene's shape right and its size often wrong. We ask what a claimed gain in size is worth, and how much size error two lines of models share. On seven benchmarks, 5 of 18 published runs have less size error than MoGe-2 with an interval above 0. Two still do when MoGe-2 gets one constant fitted elsewhere, and none does when both get the true camera. This constant alone cuts MoGe-2's size error by 7.9% [5.4, 10.7] with unknown camera (4.2% [.6, 8.5] if fitted on the other six benchmarks, which hangs on single sets) and raises it by 15.3% [11.7, 19.7] with the true one (not shown in our older runs on uncut photos of four sets). Our size network failed its test: it did not clearly beat the constant. We suggest showing both controls. As far as we can tell, "unknown camera" photos were cut with the true one too. [E] On 338 photos from 70 places new to us, a fixed average of four models had 16.5% [5.2, 27.6] less size error than the model named in advance [F], but is not shown to beat the best of five models we ran. [P] The two lines (MoGe: MoGe-2, MetricAnything; Uni: UniDepthV2-L, UniK3D-L) share training data and encoder type. Their errors rise and fall together from place to place on five of seven benchmarks (place part .49 to .77, 1 is full agreement) and not clearly on two. [E] Wrong measured depth can look the same. We take it as right. A later check of the depth against the photos could not decide on seven of ten sets and cannot see a wrong distance on any. [E, P] We planned to test the two lines at new places. The plan was never registered and the test never run, so there is no result for or against. In 3 of 4 trial scenes the published laser points lay beside near things in the photos. By our rules a repair counts in full as error, so in made-up trials even a perfect one hardly ever met our limit, and we stopped. We claim no new method.

> **Marks.** [F]: photos new to us, rule fixed first, scored once. [P]: rests wholly or partly on photos of an [F] test, computed after its score was known; description only. [E]: photos used before or public benchmarks; it can reject an idea, never establish one. No mark: method, reasoning, or other authors' findings. The finding in section 5.2 has no mark either: it describes four scenes that we opened for a trial, and it is no evidence for or against our question.

---

## 1. Introduction

Models that predict metric depth from one photo now give depth maps of mostly the right shape. The common failure is size: the whole scene comes out too near or too far by one factor. In a study of 12 models on seven benchmarks, 79.3% of the failures it examined, pooled over 20 runs, 12 with and 8 without the true camera, were of this kind [1]; without DIODE, a set whose depth is in question (section 6), it is 80.3%. (A failure is a photo with fewer than half of its pixels within a factor of 1.25 of the truth. It is of this kind if one factor for the whole photo brings at least 90% of its pixels within that range.) Geometry alone cannot fix this: a small room seen from near and a large room seen from far can give the same picture. A model must read size from what it knows, such as the usual size of doors, cars and people, and the lens that probably took the photo.

If another model gets the size right from the same photo, the photo did not force the error, unless that model was right by luck or knew the place. If all models are wrong in the same direction, the information may be missing, all of them may misread it alike, or the measured depth may be wrong (section 3.4). It is known that such failures are partly shared: with the true camera, some photos defeat many models, and on two data sets most failing models err in the same direction [1]. Three things are left open for anyone who wants to combine models:

- how strongly the *amount and sign* of the size error agree on ordinary photos, beyond the eight laboratory sequences studied in [1];
- whether they agree at places that the models are not known to have seen;
- what the shared part costs when predictions are averaged.

A second question came up on the way: what is a claimed gain in size worth? A model that only moves every scene a little farther can have less size error than an older one without reading size any better from the photo (section 5.4).

**What this paper contributes**

1. Two controls for a claimed gain in size: the older model plus one constant that was fitted elsewhere, and both models with the true camera. Of 18 published runs five beat MoGe-2 with an interval above 0, two still do beside the constant, and none does with the true camera (section 5.5), all of it, as far as we can tell, on photos that had first been cut with the true camera (section 3.2). Neither control is new as such (sections 2 and 5.5). We apply both to our own result. [E, P]
2. A check on data that were new to us: a plain average of four public models has 16.5% [5.2, 27.6] less size error than a model named in advance, on photos cut with the true camera. [F] It is not shown to beat the best of the five models that we ran there (8.1% [−8.2, 21.1]), and with the true camera one of its members alone is better (section 5.1). [P]
3. For two lines of models, how far their size errors agree from place to place on ten sets used before, and how large an error of the measured depth would look the same (section 5.3). [E, P]

4. An observation on the published laser points of two data sets, seen in four scenes (section 5.2). Because of it we gave up a test at new places that we had planned. The plan was never registered and the test never run, so there is no result for or against.

The second of the three open questions, whether the lines agree at places that the models are not known to have seen, therefore stays open. Section 5.3 has only a hint, from the three data sets of contribution 2.

We claim no cause for the shared error, and we cannot tell information that is missing from the photo from information that both lines misread alike.

**How we came to this question.** We were looking for a new method. We wrote down 51 ideas in one round whose reject rules were written before the tests, tested 33 of them cheaply, and none led to a method. A later search, not in the first plan, wrote down 76 more and started 23 tests; all but one, the comparison with the true camera in section 5.5, had their rules fixed first. None led to a method either. One reason came back: part of the error that is left is shared between models, between views, and with things of known size in the photo when these are measured with a depth model's own output. Other failures had other causes, such as noisy comparisons and overfitting (section 5.6). [E, P]

---

## 2. Related work

**Failures of metric depth models.** Jiang et al. [1] split each photo's error into size and structure. With known camera, at least 6 of their 12 models fail on 7.8% of the photos (data sets counted equally); without DIODE (section 6) this is 5.3%, by their Table 5. Merged into six model families, shared failures (at least four families) still hold for 6.4%, and without DIODE for about 5%, by their Appendix G. Of the 408 photos behind the 7.8%, 394 come from HAMMER and DIODE (173 of them from DIODE), where 99.5% and 82% of the failing models err in the same direction. The 82% is DIODE alone, with the true camera; most likely [1] used the focal length that fits the photos (S6). Without the camera, three of their four MoGe-type models still fail often on HAMMER, but in both directions. On eight laboratory sequences of a flat or zigzag board, the sequence explains 84% of the variation in signed size error, the model 7% and the interaction 10% (rounded in [1]). Several leads over MoGe-2 in their tables shrink or turn when the true camera is given. Our starting point comes from that study. It does not average predictions. We add the signed errors of two lines, their split into a place part and a set average, and what averaging brings.

**Errors in common.** Eigen et al. [21] found that replacing the average log depth by the true one removed about 20% of the error. Kubota and Fukiage [23] compared the depth errors of 69 models after aligning scale and shift: models group partly by training set, and accurate models lie close together despite different designs. They remove the size error; we study it. In classification, whether models fail on the same inputs is studied as error consistency [22]. Shared training data make outcomes more alike [24], related language models tend to err alike [25], 17 vision-language models vote like about three [4], and many climate models count like fewer [2, 26]. In heart ultrasound, changing the architecture, random start, loss, training data or pretraining left the errors of two networks correlated at .77 or more; a network that reads the video directly erred differently (about .3 with 16 frames, .54 with 2), and a weighted average with it was better than either [3]. That averages keep a shared error is well known [2, 5].

**Better size from one photo.** MAGE trains a separate size network on objects of known size [6]. Our own training follows its network, loss and schedule, but not its data (we used depth maps: measured, rendered, or computed from other photos and videos) nor its starting model (MoGe-2 instead of MoGe-3), and it had half its batch and about a third of its image tokens. Others find one size factor for a series of photos from object sizes that a vision-language model gives [7], or paint people into the photo as a ruler [8]. A digital zoom, which leaves the scene unchanged, moves the depth of several models [9].

**One constant as a control.** Jiang et al. [1] compute, in hindsight, the share that the best constant of each data set would remove. Others move one factor between domains for models without metric size [17], use one as a control in a medical task [18], or show older models with one factor per photo beside a new method [19]. On narrow cut-outs of photos, with unknown camera, taking a factor from one retrieved photo of another data set lowered MoGe-2's share of pixels within a factor of 1.25 from 62.6 to 48.7%; with a mixed bank of references it changed little (63.5%) [20]. This is a baseline in [20], not its method.

In a limited search we found no work that averages several metric depth models and measures the size error they share. For models without metric size, one constant is a known control: one scale and shift fitted on another data set [31], or one factor from the training photos of the same data set, set beside a new method [54]. For one model that predicts metres from six views, one factor from other sites of the same data set gave about a sixth of what fine-tuning cut from the mean relative error [55]. Between published models that predict metres from one photo, with a constant fitted on other data sets, we did not find this control. That does not prove that neither exists.

---

## 3. Measuring size error

### 3.1 The error of one photo

For every pixel *p* with measured depth, let *d(p)* be the true depth and *d̂(p)* the predicted depth, both in metres. The size error of the photo is

> e = median over p of ln( d̂(p) / d(p) ).

It keeps its sign: e = −.10 means that the scene comes out about 10% too near. No prediction is rescaled to the truth. *Unknown camera* means that the model is told nothing about the camera. But on the ten sets of Table 4 its photo had been prepared with the true camera, so that the optical axis runs through the middle (section 3.2). *True camera* means that the model is also given the true focal length, which says how strongly the lens magnifies. For DIODE our runs, and most likely those of [1], used 1,321 pixels. This fits the photos to about 1%; the value in the camera file does not (S6). The camera is unknown unless we say otherwise.

A **place** is the smallest unit that we treat as separate: a room, a drive or a scene. Where no location is published we use blocks of time: 8 photo numbers on NYUv2, 80 frame numbers on DDAD, never checked against the real rooms and drives. On DIODE a place is one scan; its 20 scans come from 6 scenes (S5). On iBims-1 every photo is its own place. We call photos **exposed** if we, or probably the model builders, had used them before.

**Gain** is the cut in average |e|, in percent, against a named model. Photos count equally within a place, places within a data set, and data sets equally; exceptions are named. Brackets are 95% intervals from redrawing whole places; in a few comparisons, listed in S5, every photo of NYUv2 and DDAD counts as its own place too. The data sets are kept fixed, so an interval says how sure we are about these sets, not about a new one.

### 3.2 Models and lines

A **line** is a set of models that share the weights of a depth model or a maker. We use five public models:

| Line | Members | Why |
|---|---|---|
| MoGe line | MoGe-2 [10], MetricAnything (point-map model) [11] | MetricAnything starts from the weights of MoGe-2 |
| Uni line | UniDepthV2-L [13], UniK3D-L [14] | Same research group |
| In neither line | FoundationGeo-1.1 [12] | Other starting weights (DINOv3), but decoder, losses and most training sets of the MoGe models. [1] counts it in the MoGe family |

We do not count a shared image encoder, the part of a network that turns the photo into features. This is a choice: with it, all four models would be one line. On the seven benchmarks, models of different lines did not err more alike when their encoders were of the same family: among eight published models the mean correlation is .44 over 12 pairs, against .47 over 11 other pairs, and .46 against .51 with the true camera. Four more models that we have only with the true camera turn the order (.47 over 27 pairs, against .43 over 31). With models redrawn, the interval of each of these differences includes 0, so this settles nothing; without DIODE (section 6) it is the same. [E]

The lines are not unrelated either. All four models start from DINO image encoders. All eight real training sets of MoGe-2 (A2D2 [33], Argoverse 2, ARKitScenes, BlendedMVS, MegaDepth, ScanNet++, Taskonomy, Waymo) are also in the lists of UniDepthV2 and UniK3D. So some shared error is to be expected; the question is how much. It may come from the photo, the shared training data or the shared encoders.

**Settings.** In our own runs UniDepthV2 and UniK3D work at their highest resolution level, the other three in full precision and without their own masks. These are not all the makers' defaults, and small photos are sensitive to them (section 6). We also repaired a fault in the public code of UniDepthV2, which returned a depth map one pixel wide for about 5% of photo sizes. No photo of the seven benchmarks or of Table 1 had such a size in our own runs. The published runs of [1], behind most of our numbers on the seven benchmarks, were not checked for it.

**How the photos were cut.** The makers of MoGe-2 publish photos and measured depth of our seven benchmarks (section 4.2) in one package, here called the MoGe benchmark, and a program that prepares each photo for a model, its loader. On the ten sets of Table 4 every photo first went through this loader. It turns the photo by calculation, so that the optical axis of the camera runs through its middle, cuts it to one shape per set and changes its size; only on DIODE this changes nothing. For this it uses the true camera, also in the runs that we call "unknown camera". This step does not tell the model the focal length, but the model can rely on the axis being in the middle, and a user who does not know the camera could not prepare a photo in this way. For the middle photo of a set, the turn is 1.7 degrees or less on eight of the ten sets, 4.3 on iBims-1 and 6.8 on DDAD. The cut leaves 59% of a photo of KITTI, 81% on DDAD and 87% or more elsewhere. The published runs behind our numbers on the seven benchmarks were fed in this way too, as far as we can tell (S8). Our runs on ARKitScenes video, on Argoverse 2 and on the ten ETH3D scenes of sections 5.6 and S2 used photos without this step.

### 3.3 How much two lines share

The error of a line at a place is the mean of its members' errors there. Write *a* and *b* for the errors of the two lines. The shared part is

> c = 2 · mean(a·b) / ( mean(a²) + mean(b²) ),

with means over places. c is 1 only when the errors are equal, and 0 when they are unrelated and at least one line is right on average. A common offset raises c, opposite offsets can push it below 0, and lines of unequal accuracy cannot reach 1. Let R = √((mean(a²) + mean(b²))/2) be the **pooled error** of the two lines. The root mean square error of their average lies below R by

> cut = 1 − √( (1 + c) / 2 ).

Neither formula is new: c is the coefficient of identity of Zegers and ten Berge [32], and the cut is the known law for the average of two correlated errors [2]. With c = 0 the cut is 29%, with c = .15 it is 24%, with c = .50 it is 13%. (This cut in error has nothing to do with the cutting of photos in section 3.2.) It is not measured against the better line, and it cannot be compared with the gain of section 3.1.

*Example.* Three places have a = (.10, −.05, .20) and b = (.08, .02, .15). Then mean(ab) = .0123, mean(a²) = .0175 and mean(b²) = .0098, so c = .90 and the cut is 2.4%, from .117 to .114. Line b alone has .099: here averaging is 15% worse than the better line, although the formula shows a cut.

Two lines may share an offset on a whole data set, or they may agree from place to place. So we also report *c_place*, the **place part**: it is c after each line's set average is subtracted (the coefficient of additivity in [32]). The test that we planned (section 4.1) would also have used the rank correlation of a and b, which a few extreme places cannot carry.

### 3.4 The ruler has errors too

If the measured depth is wrong at a place, every model seems wrong there in the same direction, which looks exactly like shared model error. One line of algebra shows where this enters. Let D = *a* − *b* be the gap between the two lines at a place, and let V = R² be the mean square of their errors. Then

> c = 1 − mean(D²) / (2V).

In words: divide the mean squared gap between the lines by twice their mean squared error, and take the result from 1. A wrong truth moves both lines by the same amount, so it leaves the gap D as it is and acts only through V. (This is exact if one factor sets the truth of the whole photo right, and close to it otherwise.) A truth error that scatters from place to place and has nothing to do with the models makes V larger. It raises c and c_place and makes the cut look smaller. A truth error that is the same everywhere leaves c_place alone and can move c up or down.

For the photos that were used before, we take the measured depth as right; section 5.3 says how large an error could mislead us, and what a later check could see. For the test at new places we planned to measure the ruler errors first, without any depth model, on scenes that would never be scored. We did not get that far (section 5.2).

---

## 4. Data, and the test we planned

### 4.1 The test we planned

On 23 December 2026 we wrote a plan to measure c and c_place, camera unknown, at new places: 104 groups of scenes from Wanderland [15], filmed on foot in New York City and Jersey City, and 75 places from MAN TruckScenes [16], on roads in southern Germany without motorways. The photos were to be cut to a width of 65 degrees with their true camera, which the models are not told. None of the model papers that we could read names either set. That does not prove that no model saw these places; some training lists we read only through summaries.

The claim was that the two lines share part of their size errors from place to place on both sets. It needed, on both, a lower 95% bound of at least .15 for the rank correlation and, after correction for errors of the measured depth, for c and c_place. It counted as refuted if, on either set and without this correction, the upper bound of c or c_place fell below .25, and as not shown otherwise. All errors of the measured depth together were allowed to reach .025.

The plan was never registered. The test was not run. We have shown these photos to no depth model (section 5.2). The plan is published with this paper, but nobody should use it as it stands: on foot its check of the laser cannot see a wrong scale of the scanner, and on our trial photos it did not see that the truck laser lay too low.

### 4.2 Photos used before

- **Seven public benchmarks:** NYUv2 [37], KITTI [38], ETH3D [39], iBims-1 [36], DDAD [41], DIODE [40] and HAMMER [42], 4,325 photos, with the per-photo results published with [1], and our own runs where we trained a model. As far as we can tell, the models saw photos that had been through the loader (section 3.2). Model builders may have chosen their models on them, and MetricAnything lists as training data DDAD and also Virtual KITTI, a synthetic copy of KITTI drives.
- **Three later sets:** ZEDD [43], RELLIS-3D [44] and FIORD [45], 338 photos from 70 units (46 scenes, 20 blocks of time on one campus, 4 scenes on another). They were new to us when the average of four models was tested, and count as exposed since then. We cut them with the same loader; those of FIORD were already views that we had cut from fisheye photos with their calibration.
- **Two more sets,** ARKitScenes video [46] and Argoverse 2 [47]: scored in sections 5.6 and S2, used to train and check our own size network and to fit the constant (5.4, S3), and, for Argoverse 2, behind the note on settings in section 6. All four averaged models list both as training data.
- **One more set,** TUM-Ref, 215 photos of one office, published with [1]: used only to check our runs against the published ones and to see what the cut changes (5.1, S8).

---

## 5. Results

### 5.1 An average of four models on photos new to us

First the seven benchmarks, which were used before. With photos equal within a set, the size error of MoGe-2 is .146, that of the model that did best on the other six sets, chosen from a fixed list of eight (the models named under Table 3; MetricAnything for six sets, FoundationGeo for DDAD), is .126, and that of a plain average of five models (MoGe-2, FoundationGeo, Depth Pro 2 L [27], UniDepthV2-L, UniK3D-L; not the five of section 3.2) is .097. [E] The average gains 22.7% [17.6, 27.1] over the chosen models; if the choice is repeated in every draw, the interval is [10.1, 33.2]. [E] Over one fixed model it is smaller: 15.6% [9.6, 20.3] over MetricAnything and 12.8% [2.9, 22.7] over the largest Depth Pro 2, which was not on that list. The last three intervals were computed later. Without DIODE (section 6) the last of these gains is not shown (11.2% [−1.2, 22.4]), nor is it without KITTI or iBims-1 (S5); those over the chosen models and over MetricAnything stay. [E]

We then fixed an average of four models (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L; equal weights on log depth) and MetricAnything as the comparison, and scored both once on three data sets that were new to us.

**Table 1. Fixed average of four models against MetricAnything, unknown camera.** [F]

| Data set | Photos / places | MetricAnything | Average of four | Gain, % |
|---|---|---:|---:|---:|
| ZEDD | 46 / 46 | .291 | .251 | 13.6 [−2.3, 27.3] |
| RELLIS-3D | 200 / 20 | .171 | .136 | 20.5 [9.8, 32.6] |
| FIORD | 92 / 4 | .127 | .105 | 17.7 [−13.5, 51.9] |
| **All, sets equal** | 338 / 70 | .196 | .164 | **16.5 [5.2, 27.6]** |

The rule asked for at least 8%, an interval above 0 and no set more than 5% worse, and it was met. [F] In side analyses fixed in advance, the gain runs from 14.8% [−.7, 29.3] without RELLIS-3D to 19.3% [2.8, 36.2] without ZEDD. The shape did not suffer: after rescaling to the truth, the relative depth error of the average was lower on all three sets. [F]

**How these photos were cut.** All models got the same photos, prepared with the true camera (section 3.2). The turn is .6 degrees on ZEDD, 1.7 on RELLIS-3D and .1 on FIORD, and 97% or more of each photo is left. We did not run the models on the uncut photos of these sets, so the gain of Table 1 is shown for prepared photos only. On the 215 photos of TUM-Ref, where we have both, the average gains 29.4% on uncut and 25.2% on cut photos (S8). [E, P]

**Our own controls** (section 5.5). Over MetricAnything plus one constant, .0265, fitted on the seven benchmarks, the average gains 15.6% [3.7, 26.5]; with the true camera for both, 22.7% [17.3, 28.5]. Over UniK3D, the best of the five models that we ran on these photos (the four members and MoGe-2; Depth Pro 2 was not run), it gains 8.1% [−8.2, 21.1], so it is not shown to beat every single model. With the true camera the average is 26.7% [16.7, 39.4] worse than UniDepthV2-L alone (by point value also worse than UniK3D-L); this comes from RELLIS-3D. [P]

The 20 blocks of RELLIS-3D come from only 5 drives. Without the camera the average has 23.5% [6.6, 43.7] more error there than its member UniK3D-L and 27.9% [7.8, 50.5] more than its member FoundationGeo-1.1; with whole drives redrawn, the second interval becomes [−8.0, 68.3]. The gain of Table 1 over all three sets keeps an interval above 0 if whole drives are redrawn: 16.5% [4.2, 28.4]. [P]

### 5.2 The test we did not run

A wrong ruler moves all models together and looks like shared error. We therefore planned to measure it first, on scenes that would never be scored. We did not get that far.

We did not run the test. The plan was never registered, and there is no result for or against. In 3 of 4 scenes opened for a trial, the published laser points, drawn into the photos with the published camera places and times, lay beside near things; most far things fitted. We found no fault in our own program that explains this, and no published correction. By the conditions that we had set, the full size of a repair counts as ruler error. So in made-up trials even a perfect repair of our own would hardly ever have met our error limit, and we did not loosen that limit. The person who set our mission then stopped the test, as we had advised (S4). We have shown these photos to no depth model. The full plan is published with this paper.

**Added after the halt: what we saw.**  We drew the published laser points of four scenes on nine of their photos: three photos of one walk (Wanderland) and both front photos of three truck scenes. These scenes were no longer on our lists, because a format check had already opened them; until then the three truck scenes had been places to be scored. Two readers, both agents of the same model family (section 6), did not see each other's answers and gave the same nine: the laser lay beside the things on 7 of the 9 photos, on all three of the walk and on the four of two truck scenes. Near things were off most, and most far things fitted. Two of the seven were close calls: a reader who accepts 6 pixels in a photo 816 pixels wide would have called them right. As far as our records show, no person has checked the drawings.

On the two photos of the third truck scene both readers saw nothing wrong. Measuring later showed the laser too low there as well, with the largest effect of the three scenes (.019). So 7 of 9 says how many drawings looked wrong, not how wrong the depth is. On the trucks the visible sideways shift comes mostly from the late photo, which moves the depth of a place by at most .005. Only after the readers had answered did we measure how much was off (Table 2).

**Table 2. What was off in the published depth of the four scenes of the trial.** *The sizes are fitted to these scenes by agents, and nobody outside the project has checked them. Ranges run over our separate readings and over two measures: the middle value of a photo, and the pull on a model that scatters by 10% inside a photo. On foot a second range comes from the program that our plan names for this. It reads the depth from a small plane through the nearest laser points and gives much more on the photo taken at rest. Depth in ln units, where .02 is about 2%.*

| Set | What is off | How it shows | What it does to the published depth | Cause |
|---|---|---|---|---|
| Wanderland, 1 scene | The lens stood about 6 cm from its published place (5.5 to 6.8 cm), by a shift fixed to the scanner | In the photos and published camera places alone, without the laser, and also in the photos laid on the laser points. The colours that the makers put on their laser points fit the photos at the published place of the lens, not at the shifted one | Too near: by .027 to .037 on average over the three photos (.045 to .058 by the measure of our plan), by .016 to .027 on average over other photos of the walk. Single photos run from .015 too far to .16 too near; the photo taken at rest is the least certain | Not proven. A step between the motion sensor and the laser of the scanner, if it was left out, would explain most of it |
| MAN TruckScenes, 3 scenes | The laser lies about 4 to 5 cm too low in the photo (all readings: 1.9 to 8 cm) | In pairs of points read by eye by an agent, in the paint on the road, and in two photos with the motion of the truck. In one scene the pairs alone say nothing sure. A camera tilted by about .2 degrees fits the pairs as well, and one photo speaks against a height | Too far: by .010 to .019 per scene if the laser lies 4.4 cm too low (.005 to .014 for a model that scatters by 10% inside a photo), by .008 to .015 if the camera is tilted by .2 degrees | Not known |
| MAN TruckScenes, the same 3 scenes | The photo was taken 0, 20 and 30 ms later than its time stamp (−1 to 2, 15 to 23, 29 to 47 ms) | In both front cameras alike, within 9 ms | At most .005 either way for a place | Not known |

*The three truck scenes come from one truck [16]. The walking photos were taken about 10 ms late as well, which hardly changes their depth. One place in the third walking photo stays about 50 pixels off after every correction that we tried.*

The colours show that our program reads the files as the makers do. The makers of Wanderland announced in spring 2026 that their data had known faults and that a repaired version would come. They did not name the faults, the notice is gone, and we do not know whether this is one of them. A version 2, of which a part is out, was planned for the end of 2026; the makers did not call it a repair. The makers of TruckScenes themselves write that laser and photo can be expected to match only in a scene that stands still [16]. To a user who had reported a like misfit in 2025 they answered that a wrong calibration was unlikely, and named the time between laser and photo, motion and the tilting cabin (issue 27 of their repository). {{MAKERS}}

We do not know how many other scenes of the two sets are affected; four scenes cannot tell. Errors of this size may not matter for what the two sets were made for. They matter here because they move all models together, and because our plan allowed .025 for all ruler errors together. Whoever uses these sets to judge depth from single photos should first draw the laser on photos with near things.

**The repair that we did not carry out.** We designed a repair of our own, to be tried on scenes that are never scored, and did not carry it out; so it has neither worked nor failed. The full size of a repair counts as ruler error (above), and the errors in Table 2 are about as large as all that the plan allows. So in made-up trials even a perfect repair let the test run in only about 1.5% of cases (.1 to 8%). This rests partly on guesses, above all on how many places have the fault; the fewer, the higher it is. We had set aside 125 truck scenes and 50 walking scenes for checking the laser and did not use them to count the fault. So we gave up the test on the evidence of four scenes.

If the makers publish a correction, the two sets can still serve for such a test, because we have run no depth model on them. The plan's own check of the laser would have to be mended first (section 4.1). When the test was stopped, we also knew how our rule comes out on old photos; S4 gives these odds.

### 5.3 How much two lines share on photos used before

First, what a further model adds on the seven benchmarks.

**Table 3. Average size error by number of lines, seven benchmarks, unknown camera.** [E]

| Lines | Size error | Gain of the added line, % |
|---:|---|---|
| 1 | .141 [.128, .155] | – |
| 2 | .118 [.105, .131] | 16.8 [14.6, 19.1] |
| 3 | .107 [.095, .120] | 9.0 [7.5, 10.8] |
| 4 | .101 [.089, .114] | 5.5 [4.4, 6.8] |

*Lines: MoGe (MoGe-2, MoGe-3 [34], MetricAnything), Uni (UniDepthV2, UniK3D), FoundationGeo, Depth Pro (Depth Pro [35], Depth Pro 2). Means over all choices of that many lines. In the same counting MetricAnything alone has .112, and the largest Depth Pro 2, which is not in these lines, .108 alone, about as much as three averaged lines. Our first count, with FoundationGeo in the MoGe line, is in S1.* [E]

The fourth line still helps, and we see no end of the gain there. [E] Averaging two models of the same line gains 5.8% [4.9, 7.0] over their mean, two models of different lines 16.1% [14.2, 18.2]; this comparison was added after we had seen the results. [E] S1 has more on common origin. A user should look for a second model of similar accuracy whose errors differ. [E]

The shared part differs strongly between data sets (Table 4).

**Table 4. The two lines on the ten exposed sets, unknown camera.** [E, P] *Places in brackets. Truth scatter: see "What a wrong truth could explain" below; on the three sets with † it is larger than a wrong truth alone can be. Last column: cut in root mean square error of the average against the better of the two lines, in %; the better line is known only afterwards. HAMMER, ETH3D and FIORD have ten places or fewer; their intervals are exact, from all possible draws.*

| Data set | Average error, MoGe line | Uni line | c | c_place | Truth scatter that alone gives c_place | Against the better line |
|---|---:|---:|---:|---:|---:|---:|
| iBims-1 (100) | −.058 | −.007 | .69 [.45, .81] | .73 [.46, .82] | .129† | −27.6 [−38.1, −15.4] |
| DDAD (50) | −.024 | −.045 | .61 [.47, .72] | .49 [.30, .63] | .034 | −8.5 [−26.6, 6.5] |
| HAMMER (7) | +.051 | +.228 | .60 [−.36, .88] | .77 [.04, .94] | .149 | −16.2 [−52.5, 19.5] |
| FIORD (4) | −.079 | −.082 | .60 [−.51, .73] | .41 [−.85, .98] | .076† | −31.5 [−66.4, 41.6] |
| ZEDD (46) | −.295 | −.016 | .55 [.36, .72] | .71 [.56, .86] | .286 | −2.0 [−28.9, 13.4] |
| NYUv2 (157) | −.003 | +.076 | .40 [.24, .52] | .77 [.69, .84] | .053 | −8.2 [−18.4, 1.5] |
| DIODE (20) | −.113 | −.041 | .30 [−.12, .69] | .14 [−.20, .46] | .047 | 13.1 [−7.4, 27.6] |
| ETH3D (10) | −.004 | +.105 | .09 [−.51, .66] | .20 [−.51, .67] | .041 | −16.8 [−97.3, 19.2] |
| RELLIS-3D (20) | −.036 | +.151 | −.24 [−.47, −.04] | .35 [−.15, .84] | .039 | −25.2 [−101.7, 18.6] |
| KITTI (28) | −.128 | +.047 | −.32 [−.71, −.05] | .69 [.31, .81] | .046† | −3.3 [−52.8, 46.3] |

On KITTI the averages of the two lines have opposite signs, yet their errors rise and fall together from place to place. The average then lies far below the pooled error (42%), but it is not better than the Uni line alone. [E] This is no general rule: on four sets, DIODE, ETH3D [E], RELLIS-3D and FIORD [P], the interval of the place part includes 0, and on HAMMER [E] it starts at .04. That models share failures within scenes and differ by an offset per data set was already known [1].

**Sets that no list names.** None of the training lists that we could read names ZEDD, RELLIS-3D or FIORD. There the place part is .71 [.56, .86], .35 [−.15, .84] and .41 [−.85, .98]: clear on one set and open on two. We looked at this after these photos had been scored, and a set that is not listed may still have been seen, so it does not replace the test at new places. [P]

**What a wrong truth could explain.** By the formula of section 3.4 a wrong truth can look like shared error. The column "truth scatter" of Table 4 turns this into a size: if the measured depth were off by this much from place to place (root mean square, ln units), unrelated to the models, it would by itself give the whole place part, even if the two lines shared nothing. There is a limit: such an error is part of the scatter of both lines, so it cannot be larger than the scatter of the steadier line.

Six of the ten sets have a place part whose interval lies above 0, and there the doubt counts. On DDAD and NYUv2 a scatter of only .034 [.022, .043] and .053 [.044, .061] would give all of it, that is an error of about 3 and 5%. On KITTI the largest scatter possible, .041, would give .56 of the .69. On iBims-1 the largest possible, .113, would give .56 of the .73. On HAMMER and ZEDD it would take .149 and .286. On the other four sets, where .039 to .076 would be needed, the place part is not shown in the first place. The three limits (iBims-1, KITTI, and FIORD with .22 of its .41) are not certain either: in 21 to 30% of redraws of the places a wrong truth could give all of it there. How large the scatter really is on these sets we do not know, and published figures do not settle it: we found none for an error of the distance from place to place. For the sensors alone the figures are smaller than would be needed. The makers of KITTI give an accuracy of 2 cm for its laser [38]; for that of DDAD only a precision under 1 cm is given, that is its spread and not an offset [41]. One Kinect, the type of sensor behind NYUv2, matched a laser scanner in scale once it had been calibrated [56]; three others differed from each other, far against near, by about 1.5 to 3% (read by us from the colours of a figure) [57]. But such figures do not cover the calibration of single drives or rooms, nor the depth maps made from the sensors. The published doubts concern the cameras, and none of these papers tests the distances of the laser: two cameras of KITTI were calibrated anew [58], the published angles between its cameras were inconsistent by .12 to .49 degrees in five drives of one day [59], and authors from the group that made DDAD suspect, without a measurement, slightly wrong camera places [60]. This paper takes the measured depth of these sets as right (section 6). [E, P]

**A check made afterwards.** When all results were known, we asked whether the measured depth lies on the things in the photos (S7). The two readers are agents of one model family and answered almost alike. The check cannot see a wrong distance on any set, and we did not test it on a camera placed wrongly along the viewing direction. On seven of the ten sets it could not decide. Two of these are KITTI and DDAD: there a misfit of about 6 pixels up or down, different from place to place, would give most of the place part (KITTI) or all of it (DDAD), and each reader missed one of the two planted faults of about that size in each set. On RELLIS-3D both saw the depth beside the things in 3 of 13 photos, but each found only one of four planted faults. On NYUv2, iBims-1 and DIODE they found all planted faults and saw nothing wrong in 5 photos of each. But there a misfit up or down would matter as much only from 55 pixels on, and DIODE shows no clear place part anyway. So no result gets stronger, and the doubt stays. [E, P]

**What a set shows can hang on one model or on the camera.** On RELLIS-3D [P] c is −.24 with all four models, .90 [.76, .98] without MoGe-2 and −.78 [−.89, −.65] without MetricAnything. There c_place is .35, .35 and .34; it is .42 without UniDepthV2-L and .23 without UniK3D-L, and each of these five intervals includes 0. On DDAD [E] c_place falls from .49 to .29 [−.07, .56] without UniDepthV2-L, so there it hangs on that model. With the true camera the interval of c_place lies above 0 on seven of the ten sets, not on ETH3D and FIORD, and on DIODE it lies below 0. But the averages of the lines then differ more on some sets: c itself is clearly above 0 on only four (iBims-1, HAMMER, ZEDD, RELLIS-3D). [E, P]

Over the ten sets, camera unknown, the average had a lower root mean square error (.131) than either line (MoGe .145, Uni .163). But on six of the ten sets the MoGe line alone was better, and the lead over it, 9.8% [2.0, 18.9], includes 0 if KITTI, ZEDD or iBims-1 is left out. The average beat the better line of a set only on DIODE, and not clearly; without DIODE it did so on none of the nine others. [E, P]

### 5.4 On seven benchmarks, one constant is a strong opponent

We fitted one number, .0407 in ln units, which moves every prediction of MoGe-2 about 4% farther. It comes from 165 places outside the seven benchmarks, the same on which we stopped the training of our own network (below); their photos were cut around the true optical axis too. On the seven benchmarks this alone cuts MoGe-2's size error by 7.6% [5.0, 10.4]; the effect runs from −8.6% on ETH3D to 19.7% on KITTI (Table S2). Fitted on the other six benchmarks instead, a constant brings 4.2% [.6, 8.5] on the published run of MoGe-2, where .0407 brings 7.9%. Without DIODE (section 6), and fitted on the other five, this gain is not shown (2.5% [−1.5, 6.3]), and four other sets carry it in the same way (S5); .0407 still brings 7.1% [4.0, 10.4]. With the true camera .0407 does harm (Table 5). [E]

So a model that is only compared with MoGe-2 can look better in size for a reason that has little to do with reading photos. We met this ourselves. After a smaller network had failed (section 5.6), we trained a size network on 2,295 places from seven data families, with three random starts: a copy of MoGe-2's encoder that sets only the overall size, while the shape network stays frozen, as in MAGE [6], but trained on depth maps instead of objects of known size. So its result is no test of MAGE. Closer to our case is a control in [6]: training the size network on existing metric data instead lowered the mean relative depth error from 14.70% (MoGe-3) to 12.64%. It met two of its three conditions: it was better than MoGe-2 at held-out places of 5 of 6 training families, and it had 11.1% [7.3, 14.9] less size error on the seven benchmarks. It did not meet the third: over MoGe-2 plus one constant it gained 3.8% [−1.3, 8.4]. So it failed. [E]

The third condition was added after we had seen errors on the places used for early stopping, but before any score on the check places or the benchmarks was read; under an earlier version of the rule the network would have passed. [E] The constant alone gives about two thirds of its gain, and without KITTI the gain is 3.4% [−.9, 7.4]. The constant alone then has 4.6%, so by point value the network is behind it (−1.2% [−7.0, 3.8]). [E] On the three later sets the network was clearly better than MoGe-2 on ZEDD (28.4% [20.8, 35.5]) and clearly worse on FIORD (−18.6% [−30.2, −.7]). Against MoGe-2 plus the constant it was clearly better on ZEDD, but clearly worse on RELLIS-3D and FIORD (Table S3). [P] This does not show that it learned only a constant: the interval over the constant reaches 8.4%. The full test, two known leaks and the results per data set are in S3.

Sharing one size over the views of a scene, and three other sources of size, did not pass their tests either (section 5.6). [E, P]

### 5.5 Two controls for a gain in size

Table 5 puts large published models beside MoGe-2: plain, with the constant for MoGe-2, with a constant for every model, and with the true camera for both.

**Table 5. Gain in size error over MoGe-2 on seven benchmarks (last column: six, without DIODE), %.** [E]

| | Unknown camera, over MoGe-2 | Unknown camera, over MoGe-2 plus one constant | Unknown camera, each with its own constant | True camera for both, over MoGe-2 | The same without DIODE |
|---|---:|---:|---:|---:|---:|
| MoGe-2 plus one constant | 7.9 [5.4, 10.7] | – | – | −15.3 [−19.7, −11.7] | −17.2 [−23.0, −12.8] |
| Depth Pro 2, largest | 23.7 [17.2, 29.4] | 17.1 [8.8, 24.4] | 19.6 [10.5, 27.3] | 8.8 [−6.0, 21.0] | 8.9 [−9.7, 23.4] |
| MetricAnything | 20.6 [14.6, 26.8] | 13.8 [8.3, 19.2] | 17.5 [10.9, 24.1] | −12.0 [−19.7, −6.0] | −15.6 [−26.0, −7.4] |
| UniK3D-L | 11.9 [2.4, 21.1] | 4.3 [−5.8, 13.6] | 10.2 [.1, 19.0] | −2.4 [−18.6, 11.0] | −5.3 [−27.2, 11.3] |
| FoundationGeo-1.1 | 11.3 [1.1, 20.2] | 3.7 [−8.5, 13.7] | 5.8 [−6.3, 15.8] | −15.0 [−31.8, −1.7] | −18.3 [−39.4, −2.9] |
| Depth Pro 2 L | 9.1 [1.9, 15.5] | 1.3 [−7.1, 8.4] | 4.4 [−4.4, 11.7] | −4.3 [−16.8, 5.2] | −6.6 [−22.2, 4.5] |
| UniDepthV2-L | −11.9 [−23.9, −.4] | −21.5 [−34.6, −9.5] | −19.9 [−33.6, −8.3] | −33.9 [−54.0, −17.6] | −24.6 [−45.1, −9.5] |

*In all columns the photos had, as far as we can tell, first been cut with the true camera (section 3.2, S8); "true camera" adds the focal length. Own constants are fitted on the other six benchmarks; for UniK3D-L the lower end lies at 0 within the noise of the draws. Left out of 18 published runs: four large ones (another MoGe-2, two sizes of MoGe-3, Depth Pro), none better than MoGe-2 with an interval above 0 in any column, and eight smaller sizes, all worse than MoGe-2 without the camera. MoGe-2's error is .146 when photos count equally within a set (5.1) and .141 when places do (5.4 and here). Section 5.4 uses our own run of MoGe-2 unless it says otherwise, this table the published one, so the same constant gives 7.6% there and 7.9% here.* [E]

*Without DIODE (section 6) four intervals of the first two columns no longer exclude 0. Over MoGe-2, UniK3D-L has 11.5 [−.3, 22.0], Depth Pro 2 L 8.0 [−.4, 15.3] and UniDepthV2-L −1.9 [−14.2, 9.0]; over MoGe-2 plus one constant, UniDepthV2-L has −9.7 [−22.7, 1.3]. The largest other change is FoundationGeo-1.1 with 16.0 [4.6, 25.8] and 9.6 [−3.4, 20.2]. In the third column, with constants from the other five benchmarks, UniK3D-L then leads clearly (16.5 [4.7, 26.0]) and UniDepthV2-L is no longer clearly worse (−3.5 [−16.6, 8.3]). The largest Depth Pro 2 (23.0 [13.4, 31.0]) and MetricAnything (20.2 [11.7, 28.8]) stay ahead, FoundationGeo-1.1 (11.6 [−2.0, 22.2]) and Depth Pro 2 L (4.5 [−5.4, 13.2]) stay open.* [E]

- **The constant.** Of the 18 runs, five beat plain MoGe-2 with an interval above 0, and two of them, MetricAnything and the largest Depth Pro 2, still beat MoGe-2 plus the constant. Without DIODE the five become three, with UniK3D-L right on the border; with DIODE's 6 scenes as places they become four (S5). The two stay in both cases. The five gains fall from 9 to 24% down to 1 to 17%. This compares models without a constant to MoGe-2 with one. If every model gets its own, the same two lead clearly, and UniK3D-L leads by 10.2% [.1, 19.0], on the edge; without DIODE it leads clearly too. Several runs are sizes of one model. [E]
- **The camera.** With the true camera, none of the 18 beats MoGe-2 with an interval above 0, with or without DIODE. Four of the five leads turn into small or clear losses. Three of these four rest on KITTI even without the camera: with KITTI left out, UniK3D-L has −.8% [−12.9, 9.6], FoundationGeo-1.1 −4.3% [−18.0, 7.1] and Depth Pro 2 L −1.4% [−10.5, 6.3]. With the true camera the largest Depth Pro 2 keeps 8.8% [−6.0, 21.0]. This becomes 16.4% [1.8, 28.5] without KITTI and −5.9% [−15.2, 2.8] without HAMMER; without DIODE as well, 18.7% [1.3, 32.4] and −12.1% [−22.3, −2.7], a clear loss. So the lead hangs on HAMMER, a set with seven places, and is neither shown nor ruled out. The averages behind this are published [1]; we add intervals. [E]
- **The camera on our three later sets.** Here UniK3D (23.7% [12.8, 35.0]) and UniDepthV2 (37.5% [27.8, 46.5]) are ahead of MoGe-2 with the true camera. This comes from RELLIS-3D, where the true camera raises MoGe-2's own error from .234 to .479. Over the other two sets together neither is ahead (UniK3D −17.2% [−46.1, 11.0], UniDepthV2 −2.4% [−28.5, 21.2]), and on FIORD both are behind. [P]
- **What the constant does.** With the true camera it raises MoGe-2's error on all ten exposed sets, on seven with an interval that excludes 0; without DIODE on all nine, on six with such an interval. [E, P] This fits [1], where most of MoGe-2's too-near tendency goes away with the true camera. Even without the camera it hurts on NYUv2 (−8.2% [−15.4, −1.1]); on ETH3D this is open (−6.7% [−22.0, 10.0]). Both are from the published run; our own run gives −8.1 and −8.6% (Table S2). [E]

- **How the photos are fed.** Table 5 holds, as far as we can tell, for photos cut by the loader of the MoGe benchmark (section 3.2). For 191 of these photos, from four benchmarks, we also have older runs of ours on the uncut photos, with other settings and a slightly different score (Table S6). The harm of the constant with the true camera, 18.8% [8.6, 30.3] on these cut photos, is not shown on the uncut ones (a gain of 2.5% [−5.4, 10.0]). The difference comes mostly from KITTI, where the cut leaves 59% of the photo: with the true camera MoGe-2 is right on average on the cut photos (−.001) and too near on the uncut ones (−.080). We ran MoGe-2 again on the 40 photos of KITTI, with one step changed at a time and rules fixed first: most of the change in its error comes from the cut (S8). With unknown camera the constant helps in both ways, but the leads of MetricAnything and FoundationGeo-1.1, 17 and 18% on the cut photos, are not shown on the uncut ones (3.8% [−8.1, 14.2] and −6.6% [−25.8, 9.7]). So the plain leads, and what the constant does with the true camera, can depend on how photos are fed. The answers of the two controls stayed the same on these photos: in both ways none of three other models is shown to beat MoGe-2 with the true camera, or MoGe-2 plus the constant with unknown camera (S8). On all photos of Table 5, which are many more, MetricAnything does beat the latter. [E]

**We suggest** showing a gain in size beside both controls. The true camera is common and recommended in [1]; the constant costs one extra row in a table. All rows should use photos cut in the same way, and the text should say how.

### 5.6 What we tried for better size, and what became of it

**Table 6. Our attempts.** *Marks as above; every rule was set before its test unless section 1 or S4 says otherwise.*

| Attempt | Result | Data |
|---|---|---|
| 51 written ideas; the 33 tested ones mostly combine, weight or rescale existing predictions | 26 rejected, 5 unclear, 1 test not valid, 1 passed its first test and was dropped later | [E] |
| Labels from many views of one scene | Needed 15% in one indoor and one outdoor family. Both halves of ETH3D, ten scenes, reached it, a pass by the letter. Ruled not passed, because the plan had called ETH3D too small. Argoverse 2 got several times worse | [E] |
| Sharing one size over all views of a scene | No steady help. On ARKitScenes video the error was 1.6% larger (gain −1.6% [−10.7, 4.3]), on ten ETH3D scenes 23.8% [12.4, 35.8] smaller, on Argoverse 2 about five times as large | [E] |
| Small size network, 849 training places | 40.1% [22.6, 58.1] worse than MoGe-2 (places counted in an older, finer way); 20.2% worse without DIODE, no interval counted | [E] |
| Larger size network, 2,295 training places | Section 5.4 and S3. Failed one of three conditions | [E] |
| Do narrow lenses explain the errors with known camera? | No: 0 of 5 models, also without DIODE | [E] |
| Three other sources of size | All stopped at the first check (Table 7) | [E, P] |
| Pasting a tile from another photo that agrees at its border and differs inside | Not scored. No such tile was found in 80 pilot cases, where 60% were needed, because surfaces run on. This says nothing about the idea itself | [E] |
| Later search, 76 ideas, 23 tests | 5 rejected and 1 stopped at its gate; 3 not shown; 1 missed both its marks and gives only a number (S1); 3 not valid or not readable, among them the pasted tile above; 5 met at least one mark, but two of them missed most of their others, and all five only explain something or opened a further test; 3 describe without a mark; 2 broken off unfinished, which is no result | [E, P] |
| 16 further ideas and a second look at older ones, on stored predictions | 14 dropped, 2 kept as questions, none likely to give a better model. Five corrections of the focal guess, meant to steady MoGe-2 under zoom, made it less steady (calculated, not run) | [E] |

ARKitScenes and Argoverse 2 are training data of all four averaged models (section 4.2). A shared program behind some of the 33 tests of the first row read our depth maps half a cell off, so that every model looks .014 to .016 too far on Argoverse 2 and about .005 on ETH3D. These tests were not scored again. [E] Two further tries that say nothing about depth from photos are in S5.

For the 51 ideas of the first row of Table 6 we had split the photos by scene into a half for tuning and a half for judging. We looked 279 times at the judging half; 147 of these looks were checks by a second agent. [E] A written forecast for the larger network, made after the first score files existed but before the verdict was computed, gave the outcome that occurred a chance of 15% and a pass 35%.

**Second opinions.** We asked three other sources for a second opinion on size. Each had to have errors at most 1.5 times as spread out as those of the four-model average, a correlation with its errors of at most .3, and an answer for enough photos (50%, for real objects 30%).

**Table 7. Three other sources of size, 100 photos from ten data sets.** [E, P]

| Source | Photos answered | Spread (limit 1.5) | Correlation (limit .3) |
|---|---:|---:|---:|
| A person or door painted into the photo by an image editor | 55% | 1.39 | **.63** |
| A language model (Molmo3-4B) that says which of two photos shows the farther scene | 98% | **3.34** | .19 |
| The same question to a second language model (Qwen3.5-9B) | 100% | **3.85** | .19 |
| Real objects in the photo, with sizes from a language model | 32% | **1.82** | **.79** |

*Bold: limit broken. The painted ruler and the real objects were repaired after we had seen their first pictures. Their first versions failed too (spread / correlation 1.76 / .23 and 2.87 / .56).*

All three failed, the comparison of two photos with both language models. In their final versions the rulers made errors that move with those of the depth models, and the comparisons were too noisy. [E, P] A likely reason for the painted ruler is that a ruler inside the photo is measured with the depth model's own geometry. This concerns these three sources as we built them, not every cue in a photo.

---

## 6. Limits

- **The test at new places was not run.** It was to answer whether two lines of models share size error at places that we had not used before. The plan was never registered, and there is no result for or against (section 5.2). What we say about shared error rests on photos used before.
- **Two lines are two lines.** They share training sets and a family of encoders. Our numbers cannot separate these causes, and they say nothing about further lines.
- **DIODE is a doubtful set.** Its camera file gives a focal length of 887 pixels; its photos, as the MoGe benchmark holds them, give about 1,336 in width and 1,321 in height (S6). Our runs, and most likely those of [1], used 1,321 for both. The missing 1% in width changes no verdict on the 18 runs or on the constant; the gain of the average of five models with the true camera is on the edge (S6). But we did not measure whether the depth runs along the axis of the camera or along the ray of each pixel, which differ by 3 to 4% on average, and some gains need this set. We therefore give the main numbers without it too; S6 lists what is then not shown. It stays that with the true camera none of the 18 runs clearly beats MoGe-2 and the constant does harm, and that the trained network fails its test (camera unknown). [E]
- **We take the measured depth of the older data sets as right.** A wrong truth can look like shared error, and on DDAD and NYUv2 an error of about 3 and 5% from place to place would be enough for the whole place part, on KITTI one of 4% for most of it. Published figures for the sensors are smaller (for DDAD only a precision), but do not settle it (section 5.3). A check with planted faults, made after the comparisons, could not decide on seven of the ten sets, and it cannot see a wrong distance on any (S7). [E, P]
- **"Unknown camera" is not a photo from an unknown camera.** On the ten sets of Table 4 the photos were first turned and cut with the true one (section 3.2), so an error in a camera file can reach both settings. On 191 photos of four benchmarks another way of feeding them changed which models are shown to lead, and with the true camera whether the constant is shown to do harm (S8). For Table 1 we did not measure it. [E, P]
- **Settings.** The settings of section 3.2 matter for small photos. At a width of 380 pixels the makers' defaults gave nearer depths than ours on 32 exposed photos, on average by .086 (UniK3D) and .035 (UniDepthV2) in ln depth; at 816 pixels the averages differ by at most .012, at 1516 pixels not at all. We have no intervals for these averages. [E] For the published errors on the seven benchmarks we did not read the settings; our own run of MoGe-2 with unknown camera gives the same errors on four of them (S8).
- **Only Table 1 tests models on data that were new to us.** Everything marked [E] can reject an idea but cannot establish one. Seven chosen benchmarks are not a random draw of data sets, and Tables 4 and 5 were made after many looks at these photos.
- **Table 1 rests on few places.** RELLIS-3D and FIORD are one campus each, and FIORD was published without metric units: we fitted its scale to its laser scans ourselves. When we prepared FIORD, photo and laser scan lay 8 to 10 pixels apart in four of its 92 views. We kept these views; without them the gain of Table 1 is 16.5% [5.3, 27.6]. [F] In the later check both readers saw the depth beside the things in 3 of 13 photos of RELLIS-3D and in two more views of FIORD, which are not among these four (S7). This can raise or lower the gain; we did not work out by how much. The four models had been chosen on the seven benchmarks.
- **What we did not measure.** Edges and surface directions were not scored. Only two of the three runs of the trained network were run a second time, on 120 photos; they gave the stored errors.

**Departures from our own rules** (details in S4). Averages that hold photos of locked ETH3D scenes were seen more than once, in one case with all 81 of them. We did not use them, and as far as our records show no locked photo was opened for this paper. The conditions of the network's test were changed several times before its score was read. The conditions of all our tests were chosen after we had seen exposed photos. The test at new places was stopped before it was registered. Title and abstract, the reason for stopping, all of section 5.2 with Table 2, and in section 5.3 "What a wrong truth could explain" and "A check made afterwards", with S7, were written after that (full list in S4). One program was committed only after its score.

**How the work was done.** Agents built on Claude, a family of language models by Anthropic ({{AGENT_VERSIONS}}), planned the study, wrote the code, ran the tests, checked each other's results and wrote this text, on a mission set by one person. "Checked" in this paper means checked by a separate agent. Checkers of one model family can miss the same fault. No person outside the project has reviewed the results. {{HUMAN_REVIEW}}

---

## 7. Conclusion

We did not test at new places whether two lines of metric depth models share size error. The plan was never registered and the test never run; stopping it was our own choice (section 5.2). There is no result for or against, and the question stays open. On seven benchmarks seen before, the errors of the two lines rise and fall together from place to place on five and not clearly on two. A wrong measured depth can look the same. We take the measured depth as right. A check made afterwards asked only whether it lies on the things in the photos. It could not decide on seven of the ten sets, and it cannot see a wrong distance on any (section 5.3). [E, P]

A fixed average of four models had 16.5% [5.2, 27.6] less size error than the model we had named in advance, on photos that were then new to us. [F] It is not shown to beat the best of the five models that we ran there (8.1% [−8.2, 21.1]). [P]

Two suggestions rest on photos seen before. When averaging, look for a second model of similar accuracy whose errors differ; another model of the same line added less over the pair's mean. [E] But on none of the ten sets did the average of our two lines clearly beat the better line, which is known only afterwards. [E, P] When reporting progress in size, show the baseline with one constant fitted elsewhere, and both models with the true camera. Of 18 published runs, five had less size error than MoGe-2 with an interval above 0, two still did against MoGe-2 plus the constant, and none did with the true camera. As far as we can tell, all gains in this section are for photos that were first cut with the true camera. Another way of feeding the photos changed which models are shown to lead, so a paper should say how it was done (S8). Without DIODE, a set whose depth is in question (S6), the five become three; the two other counts stay. With a constant of its own for every model, the same two stayed clearly ahead. With the true camera the largest Depth Pro 2 kept 8.8% [−6.0, 21.0], so a real lead is not ruled out. That lead hangs on HAMMER: without HAMMER and DIODE the model is clearly worse than MoGe-2 (section 5.5). [E]

We looked for a method that reads size better and did not find one. That is not evidence that none exists.

---

## References

1. H. Jiang, Y. Luo, Z. Song, X. Li, Z. Lou, R. Xu. What the Averages Hide: Monocular Metric Depth Models Still Fail in Everyday Scenes, Mostly on Scale. arXiv 2611.20518.
2. R. Knutti, R. Furrer, C. Tebaldi, J. Cermak, G. A. Meehl. Challenges in combining projections from multiple climate models. Journal of Climate 23(10), 2739–2758, 2010.
3. E. Iyer, J. V. Stough. Shared errors across segmentation architectures limit the accuracy of automated ejection fraction. arXiv 2612.32263.
4. Z. Bugaud. Hidden Clones: Exposing and Fixing Family Bias in Vision-Language Model Ensembles. arXiv 2603.17111.
5. D. Wood, T. Mu, A. Webb, H. Reeve, M. Luján, G. Brown. A Unified Theory of Diversity in Ensemble Learning. JMLR 24(359), 1–49, 2023, arXiv 2301.03962.
6. G. He, L. Jin, P. P. Srinivasan, H. Averbuch-Elor, W.-C. Ma, G. Kopanas, N. Snavely, A. Holynski, J. T. Barron, P. Henzler, D. Verbin. MAGE: Metric Agentic Geometry Estimation using Accidental Rulers. arXiv 2612.17342.
7. L. Yang, Y. Zhang, Z. Liu, Z. Song, K. Wu, Y. Gao, J. Su, Y. Li. UniMetric: Universal Metric Scale Recovery for Visual Geometry Foundation Models. arXiv 2610.16945.
8. Y. Zhao, H. Bian, K. Chen, P. Ji, L. Qu, S.-Y. Lin, W. Yu, H. Li, H. Chen, J. Shen, B. Raj, M. Xu. Metric from Human: Zero-shot Monocular Metric Depth Estimation via Test-time Adaptation. NeurIPS 2024.
9. P. Zsoldos. Zoom Breaks Metric Depth: Zero-Shot Depth Models Read Scale from Content, Not from the Camera. arXiv 2612.32398.
10. R. Wang, S. Xu, Y. Dong, Y. Deng, J. Xiang, Z. Lv, G. Sun, X. Tong, J. Yang. MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details. NeurIPS 2025, arXiv 2507.02546.
11. B. Ma, J. Yang, D. Di, X. Zhang, J. Cui, H. Li, Y. Xie, W. Chen. MetricAnything: Scaling Metric Depth Pretraining with Noisy Heterogeneous Sources. ECCV 2026, arXiv 2601.22054.
12. M. Liu, X. Lyu, T. Ren, P. Dai, X. Wu, Z. Zhang, J. Zhang, J. Lin, S. Shi, X. Qi. FoundationGeo: Learning Spatial Pixel-Wise Fields for Monocular Metric Geometry. ECCV 2026, arXiv 2607.11588.
13. L. Piccinelli, C. Sakaridis, Y.-H. Yang, M. Segu, S. Li, W. Abbeloos, L. Van Gool. UniDepthV2: Universal Monocular Metric Depth Estimation Made Simpler. IEEE TPAMI, 2025, arXiv 2502.20110.
14. L. Piccinelli, C. Sakaridis, M. Segu, Y.-H. Yang, S. Li, W. Abbeloos, L. Van Gool. UniK3D: Universal Camera Monocular 3D Estimation. CVPR 2025, 1028–1039, arXiv 2503.16591.
15. X. Liu, J. Li, Y. Deng, R. Chen, Y. Zhang, Y. Ma, L. Guo, Y. Li, J. Zhang, C. Feng. Wanderland: Geometrically Grounded Simulation for Open-World Embodied AI. CVPR 2026, arXiv 2511.20620.
16. F. Fent, F. Kuttenreich, F. Ruch, F. Rizwin, S. Juergens, L. Lechermann, C. Nissler, A. Perl, U. Voll, M. Yan, M. Lienkamp. MAN TruckScenes: A multimodal dataset for autonomous trucking in diverse conditions. NeurIPS 2024 Datasets and Benchmarks, arXiv 2407.07462.
17. A. Dana, N. Carmel, A. Shomer, O. Manela, T. Peleg. Do More With What You Have: Transferring Depth-Scale from Labeled to Unlabeled Domains. CVPR 2024 Workshops, 4440–4450, arXiv 2303.07662.
18. X. Xiong, A. Dunn Beltran, J. Choi, S. K. McGill, M. Niethammer, R. Sengupta. Understanding Model Behavior in Monocular Polyp Sizing. arXiv 2605.20461.
19. K. Wang, K. Zheng, W. Hu, Y. Shi, C. Guo, J. Wu. H-MoGe: Leveraging Human-Scale Cues for Metric Monocular Geometry. arXiv 2612.03132.
20. Z. Xiao, S. Zhao, Y. Xiu. ContextDepth: Boosting Metric Depth Estimation via Richer Context. arXiv 2612.15290.
21. D. Eigen, C. Puhrsch, R. Fergus. Depth Map Prediction from a Single Image using a Multi-Scale Deep Network. NeurIPS 2014, arXiv 1406.2283.
22. R. Geirhos, K. Meding, F. A. Wichmann. Beyond accuracy: quantifying trial-by-trial behaviour of CNNs and humans by measuring error consistency. NeurIPS 2020, arXiv 2006.16736.
23. Y. Kubota, T. Fukiage. Accuracy Does Not Guarantee Human-Likeness: Cross-Domain Human-Centered Benchmark in Monocular Depth Estimation. arXiv 2512.08163.
24. R. Bommasani, K. A. Creel, A. Kumar, D. Jurafsky, P. Liang. Picking on the Same Person: Does Algorithmic Monoculture lead to Outcome Homogenization? NeurIPS 2022, arXiv 2211.13972.
25. E. Kim, A. Garg, K. Peng, N. Garg. Correlated Errors in Large Language Models. ICML 2025, arXiv 2506.07962.
26. C. Pennell, T. Reichler. On the Effective Number of Climate Models. Journal of Climate 24(9), 2358–2367, 2011.
27. P. Hu, M. Mihajlovic, L. Duong, L. Lipson, W. Dong, A. Delaunoy, S. R. Richter, V. Koltun. Depth Pro 2: Sharp and Temporally Consistent Metric Monocular Depth. arXiv 2611.26603.
28. M. Hu, W. Yin, C. Zhang, Z. Cai, X. Long, K. Wang, H. Chen, G. Yu, C. Shen, S. Shen. Metric3Dv2: A Versatile Monocular Geometric Foundation Model for Zero-shot Metric Depth and Surface Normal Estimation. IEEE TPAMI 46(12), 10579–10596, 2024, arXiv 2404.15506.
29. H. Lin, S. Chen, J. Liew, D. Y. Chen, Z. Li, G. Shi, J. Feng, B. Kang. Depth Anything 3: Recovering the Visual Space from Any Views. arXiv 2511.10647.
30. H. Yu, X. Qu, Y. Wang, J. Zhu, L. Ke. DepthVLM: Unlocking Dense Metric Depth Estimation in VLMs. arXiv 2605.15876.
31. Z. Zeng, Y. Wu, H. Park, D. Wang, F. Yang, S. Soatto, D. Lao, B.-W. Hong, A. Wong. RSA: Resolving Scale Ambiguities in Monocular Depth Estimators through Language Descriptions. NeurIPS 2024, arXiv 2410.02924.
32. F. E. Zegers, J. M. F. ten Berge. Association Measures for Metric Scales. Kwantitatieve Methoden 11, 52–65, 1983.
33. J. Geyer, Y. Kassahun, M. Mahmudi, X. Ricou, R. Durgesh, A. S. Chung, L. Hauswald, V. H. Pham, M. Mühlegg, S. Dorn, T. Fernandez, M. Jänicke, S. Mirashi, C. Savani, M. Sturm, O. Vorobiov, M. Oelker, S. Garreis, P. Schuberth. A2D2: Audi Autonomous Driving Dataset. arXiv 2004.06320.
34. L. Kong, R. Li, R. Wang, S. Xu, C. Yao, J. Xiang, J. Yang. MoGe-3: Fine-Detail Monocular Geometry Estimation with Self-Guided Sparse Volumetric Refinement. arXiv 2607.17967.
35. A. Bochkovskii, A. Delaunoy, H. Germain, M. Santos, Y. Zhou, S. R. Richter, V. Koltun. Depth Pro: Sharp Monocular Metric Depth in Less Than a Second. ICLR 2025, arXiv 2410.02073.
36. T. Koch, L. Liebel, F. Fraundorfer, M. Körner. Evaluation of CNN-based Single-Image Depth Estimation Methods. arXiv 1805.01328.
37. N. Silberman, D. Hoiem, P. Kohli, R. Fergus. Indoor Segmentation and Support Inference from RGBD Images. ECCV 2012, 746–760.
38. A. Geiger, P. Lenz, C. Stiller, R. Urtasun. Vision meets Robotics: The KITTI Dataset. International Journal of Robotics Research 32(11), 1231–1237, 2013.
39. T. Schöps, J. L. Schönberger, S. Galliani, T. Sattler, K. Schindler, M. Pollefeys, A. Geiger. A Multi-View Stereo Benchmark with High-Resolution Images and Multi-Camera Videos. CVPR 2017, 2538–2547.
40. I. Vasiljevic, N. Kolkin, S. Zhang, R. Luo, H. Wang, F. Z. Dai, A. F. Daniele, M. Mostajabi, S. Basart, M. R. Walter, G. Shakhnarovich. DIODE: A Dense Indoor and Outdoor DEpth Dataset. arXiv 1908.00463. Camera file and public check of it: github.com/diode-dataset/diode-devkit, `intrinsics.txt` and issue 20 (July 2024).

41. V. Guizilini, R. Ambrus, S. Pillai, A. Raventos, A. Gaidon. 3D Packing for Self-Supervised Monocular Depth Estimation. CVPR 2020, 2482–2491, arXiv 1905.02693.
42. H. Jung, P. Ruhkamp, G. Zhai, N. Brasch, Y. Li, Y. Verdie, J. Song, Y. Zhou, A. Armagan, S. Ilic, A. Leonardis, B. Busam. Is my Depth Ground-Truth Good Enough? HAMMER – Highly Accurate Multi-Modal Dataset for DEnse 3D Scene Regression. arXiv 2205.04565, 2022. Later version: the same authors with N. Navab before Busam. On the Importance of Accurate Geometry Data for Dense 3D Vision Tasks. CVPR 2023, 780–791, arXiv 2303.14840.
43. Y. Zuo, H. Wen, V. Subramanian, P. Chen, K. Kayan, M. Bijelic, F. Heide, J. Deng. Zero-Shot Depth from Defocus. ECCV 2026, 1–17, arXiv 2603.26658.
44. P. Jiang, P. Osteen, M. Wigness, S. Saripalli. RELLIS-3D Dataset: Data, Benchmarks and Analysis. ICRA 2021, 1110–1116, arXiv 2011.12954.
45. U. Gunes, M. Turkulainen, X. Ren, A. Solin, J. Kannala, E. Rahtu. FIORD: A Fisheye Indoor-Outdoor Dataset with LIDAR Ground Truth for 3D Scene Reconstruction and Benchmarking. SCIA 2025, 3–17, arXiv 2504.01732.
46. G. Baruch, Z. Chen, A. Dehghan, T. Dimry, Y. Feigin, P. Fu, T. Gebauer, B. Joffe, D. Kurz, A. Schwartz, E. Shulman. ARKitScenes: A Diverse Real-World Dataset For 3D Indoor Scene Understanding Using Mobile RGB-D Data. NeurIPS 2021 Datasets and Benchmarks, arXiv 2111.08897.
47. B. Wilson, W. Qi, T. Agarwal, J. Lambert, J. Singh, S. Khandelwal, B. Pan, R. Kumar, A. Hartnett, J. Kaesemodel Pontes, D. Ramanan, P. Carr, J. Hays. Argoverse 2: Next Generation Datasets for Self-Driving Perception and Forecasting. NeurIPS 2021 Datasets and Benchmarks, arXiv 2301.00493.
48. M. Roberts, J. Ramapuram, A. Ranjan, A. Kumar, M. A. Bautista, N. Paczan, R. Webb, J. M. Susskind. Hypersim: A Photorealistic Synthetic Dataset for Holistic Indoor Scene Understanding. ICCV 2021, 10892–10902, arXiv 2011.02523.
49. Y. Xiangli, H. Chen, X. Tsang, N. Snavely. Honey, I Shrunk the Arc de Triomphe! ECCV 2026, 277–294, arXiv 2606.02379.
50. V. Bozic, I. Slavkovic, D. Narnhofer, N. Metzger, D. Rozumny, K. Schindler, N. Kalischek. Unified Panoramic Geometry Estimation via Multi-View Foundation Models. NeurIPS 2026, arXiv 2605.26368.
51. W. Wang, D. Zhu, X. Wang, Y. Hu, Y. Qiu, C. Wang, Y. Hu, A. Kapoor, S. Scherer. TartanAir: A Dataset to Push the Limits of Visual SLAM. IROS 2020, 4909–4916, arXiv 2003.14338; version 2: tartanair.org.
52. A. Dosovitskiy, G. Ros, F. Codevilla, A. Lopez, V. Koltun. CARLA: An Open Urban Driving Simulator. CoRL 2017, PMLR 78, 1–16, arXiv 1711.03938.
53. M. Tschannen, A. Gritsenko, X. Wang, M. F. Naeem, I. Alabdulmohsin, N. Parthasarathy, T. Evans, L. Beyer, Y. Xia, B. Mustafa, O. Hénaff, J. Harmsen, A. Steiner, X. Zhai. SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features. arXiv 2502.14786, 2025.
54. R. McCraith, L. Neumann, A. Vedaldi. Calibrating Self-supervised Monocular Depth Estimation. arXiv 2009.07714, 2020.
55. Y. Gao, D. Wei, X. Lin, S. Cao, X. Guo, Z. Li, Y. Wang. EgoDepth-Bench: Benchmarking Metric Depth for Egocentric Manipulation. arXiv 2611.30734, 2026.
56. K. Khoshelham, S. Oude Elberink. Accuracy and Resolution of Kinect Depth Data for Indoor Mapping Applications. Sensors 12(2), 1437–1454, 2012, PMC3304120.
57. A. Teichman, S. Miller, S. Thrun. Unsupervised Intrinsic Calibration of Depth Sensors via SLAM. RSS 2013, paper 27.
58. I. Cvišić, I. Marković, I. Petrović. Recalibrating the KITTI Dataset Camera Setup for Improved Odometry Accuracy. ECMR 2021, 1–6, arXiv 2109.03462.
59. J. Moravec, R. Šára, A. Sugimoto. TESO: Online Tracking of Essential Matrix by Stochastic Optimization. CVPR 2026, 28634–28642, arXiv 2604.19420.
60. T. Kanai, I. Vasiljevic, V. Guizilini, A. Gaidon, R. Ambrus. Robust Self-Supervised Extrinsic Self-Calibration. IROS 2023, 1932–1939, arXiv 2308.02153.

---

## Supplement

### S1. More on lines

With FoundationGeo counted in the MoGe line, our first count, there are three lines without the camera, and the second and third add 17.6% [14.7, 20.7] and 9.5% [7.2, 12.1]. With the true camera, and with FoundationGeo as its own line as in Table 3, there are seven lines (the four of Table 3, Metric3D v2 [28], Depth Anything 3 [29] and DepthVLM [30]; MetricAnything's depth-map model joins the MoGe line). The seventh adds 1.5% [1.1, 2.0]; without HAMMER, a set with seven places, it adds 2.5% [1.9, 3.2]. Without DIODE (section 6) these two become 1.1% [.7, 1.7] and 2.3% [1.5, 3.2]. [E]

Does common origin still matter once the correlation of two models' errors is known? Here a pair's gain is not that of section 3.1: it is taken against the better member, picked again on every data set. The effect of the label on it, in points per standard deviation of the label, is −1.1 [−3.6, .8] if UniDepthV2, UniK3D and FoundationGeo are three families of their own, −2.3 [−4.5, −.3] if FoundationGeo is counted with MoGe, and −4.2 [−5.6, −2.3] with the line table we had fixed first (this one computed later). We draw no conclusion. [E]

One number, which shows no cause: a small network with another image encoder (SigLIP 2 [53]), trained only on sources that none of the four averaged models lists, repeats .63 [.25, .97] of the error of the average of four models inside data sets. The test was to show that it repeats at least half of the error (lower end at least .50) or at most .625 of it (upper end). It showed neither, so this is no finding. Faults of the depth rulers count in this number too. The network is one of four such networks, both of its training sources had passed a filter made with MoGe-2, and in made-up worlds the interval held the truth only 78 to 90% of the time. [E]

### S2. The camera, and a bound

On the seven benchmarks the unknown camera accounts for part of the error: with the true camera MoGe-2's size error falls from .141 to .092, and without DIODE from .134 to .085. On DIODE itself it falls from .183 to .135. [E] On RELLIS-3D it rises, from .234 to .479. [P]

**The camera and averaging.** The average of five models of section 5.1 gains 33.3% [27.2, 38.9] over MoGe-2 with unknown camera and 10.0% [.6, 17.4] with known camera (photos equal within a set, as there). We do not claim the second gain. It is not shown without DIODE (5.9% [−5.8, 14.7]), nor without ETH3D, iBims-1 or DDAD (S5). The first stays without DIODE (34.4% [27.5, 41.2]) and without any other one set. [E] On photos that were not turned or cut, giving the true camera to the average of four models lowers its size error by 25.3% [9.1, 37.7] on ten ETH3D scenes, 21.0% [15.0, 26.3] on ARKitScenes video and 11.2% [4.2, 18.4] on Argoverse 2; the last two are training data of all four models. [E] Over the three sets of Table 1, on cut photos, it makes the average 28.1% [11.4, 49.3] worse, and all of that loss comes from RELLIS-3D, one campus seen by one camera. [P] We cannot explain this case.

**An upper bound on what a photo may lack.** If two lines do not misread in opposite ways, the part missing from the photo is at most the mean product of their errors. On the 654 NYUv2 photos its root is .067 without the camera and .056 with it, that is about 7% and 6% in size, counted per photo and after each line's average error on the set is removed. [E] We cannot tell missing from misread alike.

### S3. The trained network: test and results per data set

**Table S1. Test of the trained size network.** [E]

| Condition, all three needed | Result | Met |
|---|---|---|
| Better than MoGe-2 at held-out places of at least 5 of 6 training families | 5 of 6 | yes |
| At least 8% less size error on the seven benchmarks, interval above 0 | 11.1% [7.3, 14.9] | yes |
| Better than MoGe-2 plus one constant, interval above 0, for two versions of the constant | 3.8% [−1.3, 8.4] and 3.3% [−2.0, 8.1] | **no** |

The two versions of the constant are .0407 (section 5.4) and .0469. The first was fitted on errors of MoGe-2 that had been stored at a reduced setting, the second at its normal setting, for ARKitScenes and Argoverse 2 by an estimate. The six families are ARKitScenes, Argoverse 2, Hypersim [48], MetricScenes [49], PanoInfinigen [50] and TartanAir V2 [51]. The seventh, the driving simulator CARLA [52], has one check place and was not counted. The first condition used values without intervals. Three limits belong to this test. KITTI, DDAD and HAMMER use an input shape that only 1.4% of the training samples have. In three families the held-out places leave out the views on which MoGe-2 is worst (7 to 11% of the views); the benchmarks leave out none. On the held-out places MoGe-2 ran at a reduced setting, on the benchmarks at its normal one. Under an earlier version of the rule (6 of 7 families and 8% on the benchmarks) the network would have passed. Hypersim got 41.9% [18.2, 75.3] worse, and for ARKitScenes the interval includes 0 (8.2% [−5.2, 19.3]). Two leaks are known: posters shared between homes in ARKitScenes, and 23 of 40 held-out Argoverse 2 drives within 30 m of a training frame. Without them it is still 5 of 6, but ARKitScenes then gains only 1.9% [−11.3, 13.3]. [E]

**Table S2. The trained network beside one constant: gain over MoGe-2 in %, unknown camera.** [E]

| | NYUv2 | KITTI | ETH3D | iBims-1 | DDAD | DIODE | HAMMER | All seven | Without KITTI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Trained network | −21.7 | 41.6 | −9.4 | 13.8 | 5.6 | 15.4 | −2.0 | 11.1 | 3.4 |
| One constant | −8.1 | 19.7 | −8.6 | 12.3 | −.4 | 11.4 | 6.3 | 7.6 | 4.6 |

**Table S3. The trained network on the three later sets: gain in %, unknown camera.** [P]

| | ZEDD | RELLIS-3D | FIORD |
|---|---:|---:|---:|
| Trained network, over MoGe-2 | 28.4 [20.8, 35.5] | 2.4 [−6.8, 11.3] | −18.6 [−30.2, −.7] |
| Trained network, over MoGe-2 plus one constant | 22.1 [13.3, 29.8] | −17.9 [−28.2, −8.0] | −38.5 [−76.1, −.9] |
| One constant alone, over MoGe-2 | 8.1 [6.1, 10.3] | 17.2 [15.6, 19.1] | 14.3 [−12.3, 28.9] |

- **What it learned about single photos mostly stayed at home.** We compared the correction that the network made with the one that MoGe-2 needed; a slope of 1 is right and 0 is useless. Inside a data set the slope is .48 at held-out places of its own training families and .11 on the benchmarks. [E]
- **The best constant in hindsight** would bring 8.5% [4.6, 12.5]. [E]
- **It did more than move everything farther.** It moved ETH3D nearer and KITTI farther. [E]

### S4. Departures from our own rules

- **Locked photos.** Some ETH3D scenes were locked for later use. In one check of baselines, published results of five models were averaged over all 454 ETH3D photos, 81 of them from locked scenes. No number for a locked scene was shown, and nothing here uses that average. Older work of ours, begun before the lock, had scored nine photos of these scenes. Twice we saw averages of those older results that hold them: once in the work behind the last row of Table 6, where we counted again without them, and once in a search of old records. As far as our records show, we opened no locked photo for this paper. Read strictly, all three still break our rule. The shares that we quote from [1] in sections 1 and 2 include these photos too.
- **Changed conditions.** Before its score was read, the rule for the trained network changed: the family bar went from 4 of 5 to 6 of 7 to 5 of 6, with one simulated family taken out of the count; the comparison with one constant was added, later with a second version of the constant; and the benchmark photos were prepared like the training photos. Two of the three runs were started before the winning setting had been chosen.
- **Conditions chosen after seeing exposed photos.** This holds for all our tests: for the four models and the 8% of Table 1, which were fixed after the seven benchmarks had been scored, for the trained network, and for the planned test of two lines (section 4.1).
- **The test at new places was stopped.** Before anything was measured, we drew the laser on nine photos of four scenes that were no longer on our lists. Two readers, both agents of one model family, did not see each other's answers and found it in the wrong place on seven. As the plan says for this case, we then opened the values of these photos to look for the fault. We found none in our own program that explains it (section 5.2). The plan allowed a repair only if the makers' documents or geometry prove it. The manual of the walking scanner's laser gives the size of a step that would explain most of the shift on foot, but no document says that this step was left out, so we did not use it. We advised to stop. The person who set our mission first allowed one trial with a repair measured by us, which changes that rule. We halted the trial before any new scene was opened, because our error limit would hardly ever have let the test run, and advised to stop again. On 24 December 2026 they stopped the test. We never ran a depth model on photos of these two sets. Earlier, three truck places (the trial scenes) and three walking scenes had left the lists, and one choice of scenes for checking the laser had been withdrawn, all before any measurement.
- **What we knew when we stopped.** The page on which we first advised to stop also gave odds: about 1 chance in 8 that the claim would hold on both sets, and about 2 in 3 that it would be refuted on at least one. We knew these odds, and so did the person who decided. They come from redrawing the places of the old sets as if they were the new ones, with a bound on the ruler error of .020 (.13 and .68; at .025 it is .07 and .68). They describe our rule on old photos and are no forecast for the new places. The reason that we gave for stopping was the error in the published data and our limit for it, but a reader should know that the odds were known. [E, P]
- **Words written after the halt.** Before any outcome was known we had written a text for every outcome, also for a test that is not run, with nine possible reasons. The true reason was not among them, so this paper does not carry one of these texts. Written after the halt, partly on the advice of two reviews by other agents: the title, the abstract, the question on the worth of a gain in section 1, the list of contributions, the last paragraph of section 2, the formula in section 3.4, the short form of the plan in section 4.1, all of section 5.2, the column on truth scatter in Table 4, "Sets that no list names", "What a wrong truth could explain" and "A check made afterwards" in section 5.3, the limits on "unknown camera", on the test at new places, on the measured depth, on the photos and scans of FIORD and on DIODE in section 6, the rows on the later search and on the 16 further ideas in Table 6, the first of the two tries in S5, the first paragraph of the conclusion and its sentence on the better line, all that we say on DIODE's focal length, the counts in S5 on DIODE's scenes and on one set left out, and all of S7. The numbers on benchmarks and on the photos of Table 1 were there before, except for those on truth scatter, on whole drives, on DIODE's focal length and scenes, on one set left out and in S7; the gain without four views of FIORD had been worked out before but was not in the text. A table that applied the unused rule to the ten sets used before was taken out; the values behind it are in Table 4 and in the text below it. The older texts are published with the plan.
- **How photos are cut** (sections 3.2 and 5.5, S8) was written about last, after a review by other agents had pointed out that we had not said it. Two fresh agents then checked what we found. The comparisons of old runs in S8 had no rules fixed before; the check of the camera of HAMMER had. Last of all came a new run of MoGe-2 on 40 old photos of KITTI, with rules fixed before, to find which step of the feeding makes the difference there.
- **Two checks came last before that.** The focal length of DIODE (S6) and the measured depth (S7) were checked on 24 December 2026, when all results were known. The rules of both were fixed before photos were opened for them; for DIODE this rests on our own note with time and checksums, because rules and result were stored together. By them this result lets us keep the gain of 10.0% with the true camera (S2), said to rest on DIODE. We do not claim it, because it hangs on three other sets as well (S5). The rule for the missing 1% in width was written when the focal length was known, but before that count, and the count was corrected once (S6). A review then asked for the counts in S5 on DIODE's scenes and on one set left out. By its rules the check of the measured depth could only weaken what we say about shared error, or leave it; we do not count the three sets that fit as support. S7 gives its counts and the slips of the readers.
- **Small changes before scoring.** In the test of Table 1, the rule for unclear cases was changed and put back 13 seconds later, and a score for sharp edges was taken out. In the test with many views of one scene, the first ARKitScenes photos were replaced by video frames, because only 30 of 391 could be placed. All this came before any score of these tests.
- **Late commit.** The reviewed program that first compared the 18 published runs with one constant was committed only after its score.

### S5. Intervals, number of places, licences, two further tries

**Intervals.** Every photo of iBims-1 counts as its own place everywhere. Every photo of NYUv2 and DDAD does so in section 5.1, in Table 3 and the two sentences on pairs under it, in the first paragraph of S1, and for the average of five models in S2, S5 and S6. These intervals are probably too narrow, because photos of one room or drive are related. The intervals on common origin in S1 redraw models.

**DIODE's places.** Its 20 scans, our places, come from only 6 scenes. With scenes as places and the camera unknown, FoundationGeo-1.1 no longer clearly leads MoGe-2 (11.2% [−1.7, 22.1]); UniDepthV2-L (−11.3% [−28.7, 3.6]) and the smaller MoGe-2 ViT-B (−10.3% [−21.3, .1]) no longer clearly trail it. So the five of 18 runs become four. The two that also beat the constant stay, and with the true camera there is still none. [E]

**One benchmark left out.** With the camera unknown, three gains stay whichever set is left out: that of the constant .0407 (at least 4.9% [1.7, 8.3]), and those of the average of five models over MoGe-2 (at least 23.3% [15.8, 30.0]) and over MetricAnything (at least 10.7% [3.6, 16.5]). Three others hang on single sets. A constant fitted on the other benchmarks is not shown to help if KITTI, iBims-1, DDAD, DIODE or HAMMER is left out. The average of five over the largest Depth Pro 2 is not shown without KITTI, iBims-1 or DIODE. With the true camera its gain over MoGe-2 is not shown without ETH3D, iBims-1, DDAD or DIODE. Of the five runs ahead of MoGe-2, two to five stay, and MetricAnything and the largest Depth Pro 2 always do, also over MoGe-2 plus the constant. With the true camera one run comes out ahead without KITTI (the largest Depth Pro 2, section 5.5) and one without HAMMER (a MoGe-2 that also predicts surface normals, 5.0% [.6, 9.1]). [E]

**Small gains need many places.** To find a 5% gain in about 80% of tests takes about 71 to 502 separate places if results vary moderately between places (an assumption), and 300 to 2,983 with the spreads that we measured on the photos of Table 1 between our average and two single models, MetricAnything and UniK3D. [P]

**Licences.** The weights of MoGe-2 are under CC BY-NC-SA 4.0, UniDepthV2 is under CC BY-NC 4.0, and UniK3D is under one of the two: its licence file and its readme differ. MoGe-2 is in the MoGe line, in the constant and at the start of our trained network; the two others are in the Uni line and in the average of four models. So all of these are for non-commercial use only.

**Two tries that say nothing about depth from photos.** (1) Training one small image classifier in groups of its parts, to save time, failed: none of 146 runs with groups (46 with neurons that influence each other, 50 with random neurons, 50 with whole layers) held an accuracy within .3 points of ordinary training. Ordinary training itself held it in 14 of 50 runs, with a smaller budget. (2) A test meant to tell missing from misread was not built, because on paper no outcome could have been used. We do not count it as tested.

### S6. The camera of DIODE

The camera file of DIODE gives a focal length of 886.81 pixels in width and 927.06 in height, for photos of 1,024 by 768 pixels. The one public check that we know [40], a fit by hand that makes the walls square in a few depth maps, by an author of MoGe-2, our baseline, gives about 1,321.

*A check on the photos alone.* All photos of one scan are views from one spot, so two of them differ only by a turn of the camera, and the shift between them shows the focal length. No depth is needed. We formed all 675 pairs that are 20 degrees apart; 607 were usable, from all 20 scans in 6 scenes. The other 68, all indoors, failed a mark that was fixed before, most of them with too few matching points. In every usable pair the best focal length lies within 5% of 1,321, in none within 5% of the camera file. The photos give about 1,336 pixels in width and 1,321 in height; the turn, fitted without the file names, comes out as 20.0 degrees. The rules were fixed before a photo was opened for this check, and a second program, written from them alone, agrees. Both programs are by agents of one model family. [E]

*What this settles.* The runs of ours in this paper used 1,321 for both directions. Those of [1], which take their cameras from the MoGe benchmark, most likely did too; we did not read their code. If so, the numbers with the true camera rest on the right focal length, except that the width is 1.1 to 1.2% too short, by two ways of measuring. How the models answer to this we did not measure. We let every model follow it by some share from 0 to 1, the same on all photos of DIODE (calculated). Then no verdict on the 18 runs or on the constant changes. The gain of the average of five models over MoGe-2 (S2) becomes 9.6 to 10.1%. Its lower end is .13 to .73% with ten runs of draws put together, but −.05 to .96% in single runs. So it is on the edge. Our first count, by a rule fixed before it, had said the same (−.02 to 1.17% in single runs), but it had let MoGe-2 stand still while the average that contains it moved fully, which cannot be. [E]

*What stays open.* We checked the photos as the MoGe benchmark holds them, not whether the makers' own files show the same views, nor whether the depth maps were cut like the photos; on the five photos of S7 the depth lay on the things. We did not measure either whether the depth runs along the axis of the camera or along the ray of each pixel. One hint speaks for the axis. If the fit of [40] took the depth in the makers' files as depth along the axis, and these files held ray lengths, the fit would come out too long: in made-up rooms about 1.4 times for the middle one of all wall pairs, 1.3 to 1.6 times for half of them. Instead it agrees with the photos. All numbers on DIODE, with or without the camera, assume the axis.

*Not shown without DIODE.* True camera: a gain of the average of five models over MoGe-2 (S2). Camera unknown: a gain of this average over the largest Depth Pro 2 (5.1), a gain from a constant fitted on the other benchmarks (5.4), a clear lead of UniK3D-L and Depth Pro 2 L over MoGe-2, and a clear loss of UniDepthV2-L (Table 5); with the true camera that loss stays clear. *Also changed:* with own constants UniK3D-L leads clearly (Table 5), and with the true camera the largest Depth Pro 2 is clearly worse than MoGe-2 if HAMMER is left out too (5.5). Six sets give wider intervals than seven, so "not shown" does not mean "no gain". *Stays:* the sign and the verdict of all else that we counted again; for the small network of section 5.6 only the sign, because its interval was not counted. Section 6 names the main ones. [E] *Not counted again:* the trained network without KITTI (5.4), the odds in S4 and parts of the supplement. For what we quote from [1], sections 1 and 2 give the values without DIODE, by its own tables.

### S7. Does the measured depth lie on the photos? A check made afterwards

**What we did.** When all results of this paper were known, we drew the measured depth onto 80 photos of the ten sets of Table 4, one photo per place, the places in a random order fixed by a rule. Into 40 more photos, four per set (on ETH3D, HAMMER and FIORD from places already among the 80), we planted a fault: the depth moved up or down in the photo, either all of it alike or near things more, by 5.5 to 15.4 pixels (size 1) or by twice that. We planted no faults to the side, because they matter less: at size 1 they would give less than .07 of the place part on every set. Two readers judged each drawing apart from each other: right, wrong (to which side, how far) or "cannot say". Wrong meant that the depth lay beside the things by more than about 2 to 3.5 pixels in at least two places, to one side or all outward or inward from the middle of the photo, or that near things were clearly off to one side while far things fitted. Both readers are agents of one model family; five agents with 26 drawings each make one reader. Ten made-up pictures were mixed in, two of them with a fault; both readers judged all ten rightly. The rules were fixed before we drew or looked at any of these photos (the random order had already set which photos it would be), and the key was opened after the answers had been stored. As far as our records show, no person has looked at the drawings.

**What we had seen before.** We wrote the rules after trial readings of other photos of three of these sets, KITTI, DDAD and RELLIS-3D. In these, readers had found only 2 of 9 faults of size 1 on DDAD. On RELLIS-3D the agent who built the check had found none of 3 planted faults and had called 3 of 5 photos without a planted fault wrong. So we expected "cannot be judged" for RELLIS-3D and most likely for DDAD. On NYUv2 the outlines of the depth lay inside the things on all sides, by about 2.5 pixels, so we told the readers to let this pass. We had also looked at FIORD and RELLIS-3D when we prepared them, before their scores and without planted faults (section 6).

**What the words mean.** Each set has four planted faults, two of size 1 and two of double size. Two readers make this eight readings, four for each size. A fault counts as found if the reader calls the photo wrong and names the right side, within 45 degrees. "Fits" and "does not fit" both need proof from each reader: at least two of the four faults of the set found, and at most two of the eight exact made-up pictures called wrong. "Fits" also needs 3 of the 4 readings at size 1 and 5 of all 8. No photo may be called wrong by both readers. At least 60% of the photos must be called right by both, or right by one and "cannot say" by the other. The program named below can take this word away, never give it. "Does not fit" also needs two photos that both readers call wrong, and in each of them both must name the same side; the side may differ from photo to photo. It says in addition whether such a misfit would give at least a quarter of the place part. All else is "cannot be judged". Missed faults never count as "fine".

**Table S4. Measured depth drawn onto the photos of ten sets.** [E, P] *Photos without a planted fault: called right by both readers / "cannot say" by both / wrong by both / wrong by one, "cannot say" by the other. Planted faults: how often found, out of 4 readings for each size (two photos, two readers). Pixels of the photos as we used them, 640 (NYUv2, iBims-1), 750 (KITTI) or 1,022 to 1,024 wide. Size 1 is given for faults that move all points alike; where near things move more, the nearest quarter moves by 8.9 (KITTI), 7.3 (DDAD) or 12.5 pixels (RELLIS-3D), on the other sets by the same number. Misfit that matters: up or down, different from place to place, that would alone give the truth scatter of Table 4; worked out on 24 other photos per set. On the sets marked † in Table 4 such an error can give only a part of the place part.*

| Set | Photos | No fault planted | Planted, size 1 | Planted, double | Size 1, pixels | Misfit that matters, pixels | Outcome |
|---|---:|---|---:|---:|---:|---:|---|
| NYUv2 | 5 | 5 / 0 / 0 / 0 | 4 | 4 | 9.6 | 55 | fits |
| iBims-1 | 5 | 5 / 0 / 0 / 0 | 4 | 4 | 9.6 | over 96 | fits |
| DIODE | 5 | 5 / 0 / 0 / 0 | 4 | 4 | 15.4 | over 96 | fits |
| KITTI | 13 | 13 / 0 / 0 / 0 | 2 | 4 | 5.9 | 5.9 | cannot be judged |
| DDAD | 13 | 13 / 0 / 0 / 0 | 2 | 3 | 5.5 | 5.5 | cannot be judged |
| RELLIS-3D | 13 | 2 / 6 / 3 / 2 | 0 | 2 | 8.5 | 8.5 | cannot be judged |
| ETH3D | 10 | 10 / 0 / 0 / 0 | 2 | 3 | 15.4 | 36 | cannot be judged |
| HAMMER | 7 | 5 / 2 / 0 / 0 | 2 | 4 | 15.3 | over 96 | cannot be judged |
| ZEDD | 5 | 4 / 1 / 0 / 0 | 2 | 3 | 15.4 | over 96 | cannot be judged |
| FIORD | 4 | 3 / 0 / 1 / 0 | 2 | 4 | 15.4 | 50 | cannot be judged |

**What it says.** On the seven sets that "cannot be judged" the check missed faults that we had planted or gave no clear answer. A truth off by the scatter of Table 4 would alone give the place part there (only a part of it on the sets marked †). On RELLIS-3D both readers saw the depth beside the things in 3 of 13 photos: in two by about 6 and 7 pixels to the left or up and left, in one by about 19 pixels down. There 8.5 pixels up or down would matter. But each found only one of four planted faults. With one more found by each, the outcome would have been "does not fit", by a size that matters. Without the photo with 19 pixels, which is the one with the slip told below, this would hold only just (a share of .31 of the place part, where .25 is the border). On FIORD both did so in one of the four photos without a planted fault, by about 5 pixels to the left, which is too little to matter there. In another photo of the same building we had planted a move up; there both saw a move of about 10 pixels to the left instead, which we had not planted. On these two sets a misfit may come from our own work: we corrected the laser points of RELLIS-3D for the motion of the vehicle, and we fitted the photos of FIORD to its laser scan ourselves.

On NYUv2, iBims-1 and DIODE both readers found all planted faults and saw the measured depth lie on the photo in 5 of 5 places. This speaks against an up-down misfit as the source of the place part, not against a wrong distance, which is as possible there as before, nor against a camera placed wrongly along the viewing direction. Such a camera, off by .16 m (NYUv2), .17 m (DIODE) or .33 m (iBims-1), by a different amount at each place, would give the truth scatter of Table 4. That is the whole place part on NYUv2 and on DIODE, which shows no clear place part anyway, and at most .56 of the .73 on iBims-1 (section 5.3). We planted no such fault, so nobody has shown that the readers would see it.

**How far to trust it.** The check is coarse. With four planted faults per set, one or two missed ones decide the outcome. Before we drew these photos we had tried the rule on made-up answers of careful readers. A set without any misfit got "fits" in only 54% of cases with 13 photos and 70% with 5. A set of 5 photos with a quarter of its places off by double size still got it in 20%. So "cannot be judged" is no sign of a fault, and "fits" is no proof that there is none.

The two readers are not two separate witnesses. They gave the same verdict on 123 of 130 drawings, and of the 40 planted faults both missed the same 8, while 5 were missed by one alone. Of the 20 faults that moved all of the depth alike, one reader found 14 and the other 15; the size that they noted was, in the middle, .98 and 1.00 of the planted size. A program that lays the outlines of the depth on the edges of the photo would move the depth of NYUv2 up by 4 pixels, just under the 4.8 pixels at which "fits" would have been taken away. On other photos of NYUv2 most of such a move came from outlines that lie inside the things on all sides. On the other sets that it can read it found 3 pixels or less.

*Slips.* One agent lost part of its memory while it judged a photo of RELLIS-3D, and its line does not match its notes; another guessed where a photo came from. We settled how to treat both before the key was opened: with both answers taken as "cannot say" the outcome is the same on all ten sets, and RELLIS-3D has 2 photos called wrong by both, not 3. For four drawings agents made cut-outs brighter, and many wrote an answer and opened the next drawing in one step, the answer first; we changed no answer for this. Notes of our project, with titles of our latest changes, were loaded into the agents' sessions, so they could know what the check was for, but not which drawings had a fault.

### S8. How the photos were cut, and the same photos in two ways

The loader of the MoGe benchmark takes the ray through the middle of the stored photo, turns the camera by calculation until its optical axis lies on this ray, cuts the photo to the shape chosen for the set, and changes its size. The turn needs the true camera, and the true depth is turned with the photo. A model that gets such a photo can rely on the axis running through the middle and on square pixels. The step does not tell it the focal length: with made-up pictures whose axis lay in the middle, the loader gave the same photo for another focal length. We had not said this in earlier drafts. We looked at it, and made the comparisons below, on 24 December 2026, when all results were known. No depth model was run for them, except MoGe-2 on the 40 photos of KITTI ("What does it" below).

**Table S5. Turn and cut on the ten sets of Table 4.** *Middle photo of each set. What is left: share of the field of the stored photo, after turn and cut.*

| | NYUv2 | KITTI | ETH3D | iBims-1 | DDAD | DIODE | HAMMER | ZEDD | RELLIS-3D | FIORD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Turn, degrees | 1.6 | 1.4 | .3 | 4.3 | 6.8 | .0 | 1.3 | .6 | 1.7 | .1 |
| What is left, % | 95 | 59 | 99 | 90 | 81 | 100 | 87 | 99 | 97 | 100 |

*On KITTI almost all of the loss comes from the shape of the cut, on DDAD and iBims-1 most of it from the turn. The photos of FIORD were views of 70 degrees that we had first cut from fisheye photos with their calibration. In our own runs the photos of ETH3D, DDAD and HAMMER were 1,022 to 1,024 pixels wide; the settings for the benchmark that we found are 2,048, 1,400 and 1,664.*

*Were the published runs fed like this?* We did not read the code of [1]. But we have runs of MoGe-2 of our own on these cut photos, camera unknown. They give the errors that [1] published to within .001 for the middle photo on NYUv2, KITTI, iBims-1 and DIODE, and to within .014 on the three sets where our photos were smaller. KITTI and iBims-1 can tell, because the loader changes much there; on KITTI the uncut photos of the comparison below lie .087 away. With the true camera our run on the 40 cut photos of KITTI (below) gives the published errors to within .0003 (middle photo). So we take it that MoGe-2 was fed like this. For the other models it is likely: on TUM-Ref, an eighth set published with [1] (215 photos of one office), our runs on the cut photos gave the published errors of all five models of section 3.2 to within .001 for the middle photo, without and with the camera. [E]

*What the cut changes on TUM-Ref.* There we also have our own runs on the uncut photos, camera unknown. Without the cut the errors of the four averaged models move by .009 to .016 (middle photo) and those of MoGe-2 by .070; for the three models outside the Uni line the mask was changed as well. The average of four gains 29.4% over MetricAnything on the uncut photos and 25.2% on the cut ones. This is one room, so we give no interval. [E]

**The same photos in two ways.** For 191 photos of four benchmarks (40 of NYUv2, 40 of KITTI, 31 of ETH3D, 80 of DIODE) we have older runs of our own on the uncut photos. They also differ from the published runs in the size of the input (shorter side 384 pixels, about half the image tokens inside MoGe-2), in the masks (each model's own) and in the score (ln of the ratio of the two medians, where section 3.1 takes the median of ln). On DIODE, 80 of the 191 photos, the loader changes nothing (Table S5), so there only these settings differ. With unknown camera they move the error of MoGe-2 by .04 and that of UniDepthV2-L by .09 (middle photo), so what Table S6 shows for UniDepthV2-L must not be put down to the cut alone. Our runs used the MoGe-2 that also predicts surface normals, so this table sets them beside the published run of that version. Section 5 uses the version without normals.

**Table S6. Gain in size error over MoGe-2 on the same 191 photos, %, and mean signed error of MoGe-2.** [E]

| | Unknown camera, cut (published) | Unknown camera, uncut (ours) | True camera, cut (published) | True camera, uncut (ours) |
|---|---:|---:|---:|---:|
| MoGe-2 plus the constant .0407 | 9.3 [4.5, 13.7] | 12.7 [6.6, 18.5] | −18.8 [−30.3, −8.6] | 2.5 [−5.4, 10.0] |
| MetricAnything | 17.2 [7.1, 26.0] | 3.8 [−8.1, 14.2] | −27.9 [−44.4, −13.9] | −28.8 [−43.6, −16.1] |
| FoundationGeo-1.1 | 18.4 [2.2, 31.9] | −6.6 [−25.8, 9.7] | −30.0 [−51.2, −12.2] | −3.4 [−17.6, 9.1] |
| UniDepthV2-L | −4.0 [−25.2, 12.8] | −58.3 [−81.1, −38.8] | −35.5 [−74.9, −6.6] | −18.1 [−46.7, 3.6] |
| *MoGe-2, mean signed error on KITTI* | −.182 | −.097 | −.001 | −.080 |

*What this shows.* With the true camera the two ways disagree about the constant by 21.3 points [15.0, 29.1]. On KITTI it makes MoGe-2 50.1% [20.4, 88.2] worse on the cut photos and 36.5% [27.9, 44.7] better on the uncut ones; without KITTI the point value is a loss in both ways (−14.1% [−26.1, −3.4] and −9.1% [−20.4, .9]). Set by set, on the uncut photos it is shown to do harm on NYUv2 (−30.5% [−69.9, −.3]), and the point values for ETH3D and DIODE are losses too (−4.2% [−26.5, 14.0] and −6.6% [−19.4, 3.3]). In neither way is one of the three models shown to beat MoGe-2 with the true camera. Nor is one shown to beat MoGe-2 plus the constant with unknown camera: MetricAnything 8.7% [−2.6, 19.0] cut and −10.2% [−25.6, 2.4] uncut, FoundationGeo-1.1 10.0% [−6.3, 23.9] and −22.2% [−44.2, −4.2], UniDepthV2-L −14.7% [−37.9, 4.0] and −81.4% [−109.0, −59.6]. With unknown camera the constant helps in both ways, but the leads of MetricAnything and FoundationGeo-1.1 are shown only on the cut photos, and they come from KITTI.

*What does it.* We tested this on KITTI only, for MoGe-2 (the version with normals): the same 40 photos again, one step of the feeding changed at a time. The rules and programs were fixed, and read by two fresh agents, before the run; the two older results were known. The run gives the errors of our old runs back to within .0001 and the published ones to within .0005 (middle photo), so it holds both ways of feeding. [E]

Most of the difference comes from the cut. Cutting the photo to 2:1 with the same number of image tokens moves the mean signed error of MoGe-2 by −.071 [−.082, −.060] without and by +.083 [.074, .093] with the camera (mean of four comparisons, with and without the turn, at 1,800 and at 3,600 tokens; all measured points, drives counted equally). This is .87 [.75, 1.03] of the whole difference of −.082, and 1.00 [.90, 1.11] of +.083. The other steps are smaller and partly cancel: 3,600 instead of 1,800 tokens give −.028 and −.012, the turn +.016 and −.002. The error of all 40 photos moves in these directions (counted afterwards). In the two comparisons without the turn we can split the effect: on the same measured points the prediction moves by −.079 [−.092, −.068] and +.081 [.071, .092], and the change of the scored points gives +.003 and +.002. The cut photo also gets 1.66 times as many tokens per pixel, which is part of this effect; at equal tokens per pixel the cut moves the error by −.053 [−.066, −.040] and +.091 [.081, .102]. [E]

With the true camera, 3,600 tokens, no turn and the score of section 3.1, the constant helps on these whole photos (38.4% [30.7, 45.1]; the mean size of the error falls from .089 to .055) and does harm on the cut ones (−50.2% [−88.1, −20.6]; it rises from .036 to .055). What follows we looked at afterwards; it is description. Without the camera MoGe-2 takes the lens of the cut photos for too wide (66.5 degrees on the middle photo, true 54.9; whole photos 84.4 and 81.4). A given camera changes the depth of every point of a photo by the same number of metres, on average by +2.09 m on the cut and by +.37 m on the whole photos. So with the camera the cut moves near points most: in ln depth by +.179 [.162, .195] under 8 m and by −.009 [−.022, .004] beyond 30 m. The depth of the cut photos is not right then either: points under 8 m come out too far (+.106), those beyond 30 m too near (−.118), and in the median this cancels. The constant harms points nearer than 12 m, about half of all, and helps on most of the photos beyond 18 m. [E]

What in the cut does it stays open: the missing sides, the shape of the photo, or its larger picture inside the model. A flatter strip of the cut photo (as wide, but only the middle 60% of the height) does not settle it. On the same points its error lies −.132 [−.152, −.110] from that of the whole photo without the camera, and +.008 [−.005, .023] with it; but it also gets more tokens per pixel than either. All this holds for one model, one car and 40 photos that we had used before, 31 of them from one day. [E]

*Shared error and averaging.* On NYUv2 the errors of the MoGe line and of UniDepthV2-L rise and fall together from place to place in both ways (correlation .83 [.58, .92] cut, .77 [.55, .88] uncut; UniK3D-L has no older run). On KITTI, ETH3D and DIODE neither way shows it with these few photos. The average of MetricAnything, FoundationGeo-1.1 and UniDepthV2-L gains 17.5% [3.6, 28.4] over MetricAnything on the cut photos and 10.0% [−1.1, 19.7] on the uncut ones, with the true camera 28.0% [17.0, 36.9] and 30.8% [23.8, 36.9]. [E]

**The camera of HAMMER.** All 23 published runs with the true camera (MoGe-2, the 18 of section 5.5 and four that we have only with the true camera) come out too far on HAMMER (the mean signed error is +.104 at least and +.242 for the middle run), and the camera file of DIODE had been wrong (S6), so we checked this file too. Two photos of one recording and the measured depth of the first show the focal length wherever the camera turns between them. The rules were fixed before a pair was opened; one program error was repaired after 582 pairs, and the run was repeated in full. On ETH3D, our control, all 158 usable pairs from 9 scenes give the focal length of the file within 5%. On HAMMER 342 of 1,463 pairs were usable, from all 7 scenes; the others had too few points or turned too little. 89% of them lie within 5% of the file, and in every scene the middle pair lies within 2%. So by our rule the focal length in the file is right within 5%, and by the middle pairs within about 2%. This is far less than the shift, which has another cause that we do not know. The check uses the measured depth, so it cannot see a wrong distance in it. [E]
