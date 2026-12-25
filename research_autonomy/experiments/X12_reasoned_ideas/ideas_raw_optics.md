# Raw ideas, angle: the camera (lens curve, zoom, crop, rolling shutter, focus, sharpening, phone processing)

Final text, 2026-12-23 21:35 EST. Replaces two drafts of the same evening.

**Answer: I found nothing good here. No idea from this angle is worth a test.** Four leads looked open. I tested each on stored records with a kill rule written down before its numbers, and all four died. The rest are already published, already closed here, or too small on paper.

Reading rule: "measured here" = stored records, exposed photos. "Reported" = in a paper. "Estimated" = my own judgement or arithmetic. Sizes are ln(predicted / true); .05 is about 5%, minus means too near.

---

## 1. The four looks

Not a registered test: exposed data, one look each, my own code, nobody has recounted it. If one of these numbers is to decide something, a second person should redo it.

**Data for looks 1, 2 and 4:** `DepthModelMax_Research/.scratch/research_reset_s7`. Untouched MoGe-2 ViT-L, default tokens, no lens given, with measured depth and true lens. The true values were used to analyse, never as input. MoGe-2 was trained on ARKitScenes and Argoverse 2, so those two are familiar sets.

### Look 1. "The right lens uncovers a default camera height": KILLED
- **Why it looked good (seen after the fact).** With the true lens MoGe-2's average error is within .02 on six sets, but +.20 on HAMMER (table tops), where all eight models of the DIMED tables are +.16 to +.29. The two MoGe-type models average +.47 on RELLIS-3D. Its camera sits about 1.0 m above the ground (estimated from the paper's scaled drawing and the maker's body height of .83 m). ln(1.6 / 1.0) is .47 to .50. That matched a model that assumes eye height.
- **Rule.** Fit e = set constant + b ln(true camera height) + c ln(median depth). A fixed default height gives b = -1. KILL if b > -.15 or its interval holds 0.
- **Result.** b = **-.01 [-.09, +.07]**, c = -.04 [-.11, +.02]; 418 photos with a visible floor (of 789), 218 scenes. ARKitScenes -.02 [-.07, +.04], SUN RGB-D .00 [-.15, +.15].
- **Meaning.** Indoors MoGe-2 follows the true camera height. The RELLIS-3D match is one camera, so one coincidence.
- **Not covered:** outdoor ground without known objects, and runs with the lens given. Only RELLIS-3D could speak to that, and one camera cannot show it. Why the true lens hurts there **stays unexplained**.

### Look 2. "The model has one fixed error curve from the picture's centre to its edge": KILLED
- **Rule.** Fit the curve on two sets, test on the third. KILL if the aligned error falls by under 3% on average, or any set gets more than 1% worse.
- **Result.** **-.9%** on average: ARKitScenes -2.5% [-3.3, -1.8], Argoverse 2 .0%, SUN RGB-D -.2%. From centre to edge the mean error moves by .01 or less (1,365 photos, 438 scenes).

### Look 3. "Phones have few lenses, so snap the lens guess to a list": KILLED on paper
- **Idea.** Main phone lenses cluster near 24 to 28 mm (35 mm equivalent). Use that list as a prior when the file data is gone.
- **Rule.** KILL if the lens error on ARKitScenes, our only tablet camera, falls by under 25%.
- **Result.** It gets **37 to 59% worse** (small sum from stored numbers: true lens 28.8 mm, MoGe-2 off by -.057 with spread .050; the list itself is my estimate). The list helps a 24 or 26 mm lens (33 to 72%) and hurts a 28 mm one (18 to 32% worse).
- **Meaning.** Main lenses differ by .15 to .18 among themselves. The model's own error is already near .06.

### Look 4. "Photos that look down come out too far": KILLED
- **Rule.** Same 418 photos, effect p per 30 degrees of downward tilt. KILL if |p| < .04 or its interval holds 0.
- **Result.** p = **-.028 [-.055, .000]**: too small, and the wrong sign for HAMMER.

---

## 2. What a wrong guess about the camera costs

| Fault | Cost in size | Basis |
|---|---|---|
| Lens guess off by 10% | about 8% with MoGe-2 on ARKitScenes | measured here (response .84, `R3_explore/focal-gain`) |
| Digital zoom 1.5x / 2x, not reported | MoGe-2 moves by .089 / .142 on average | measured here, E020, 80 photos |
| The softness that comes with that zoom, alone | .009 / .016 for MoGe-2; up to .079 for UniDepthV2 at 2x | measured here, E020 |
| JPEG, sharpening, noise, gamma | spread .025 (MoGe-2), .03 (four-model average) | measured here, `gpu-sweep` |
| Keeping only the left half of a 65 degree photo | centre +.05; edges +.07 and -.10 against the centre | estimated, if the model believes the lens looks through the middle |
| Lens curve left in, 5% at the corner | 2 to 5% on average | estimated |
| Rolling shutter, car at 15 m/s, .03 s read-out | 4.5% at 5 m, 1% at 20 m, top and bottom rows only | estimated |
| 35 mm equivalent read by width instead of diagonal (4:3 photo) | 3.3% too near | estimated; matters only for E01 |

Only the lens guess and an unreported zoom are large, and both are already known and worked on.

---

## 3. Dropped without a test

| Idea | Why |
|---|---|
| Find the hidden centre of an off-centre crop | Published in part. [2612.09540](https://arxiv.org/abs/2612.09540): off-centre crops cost two 3D systems 3 to 5 degrees, undoing the crop repairs most of it. [2611.17903](https://arxiv.org/abs/2611.17903): a search summary says its supplement tests MoGe-2's and UniDepthV2's centre; I did not see that part. Benchmark photos are nearly centred (E31), so no gain could show |
| Read the digital zoom from enlarged pixels or halo width | A 2x zoom on a 4,032 px photo leaves 2,016 real pixels. Any copy smaller than that has lost the trace, and those copies are the ones without file data. "Blurry means zoomed" is already named a shortcut in 2611.17903 |
| Blur of a far background gives the subject's distance without needing the model's shape | It gives the distance of the subject only. Scaling the rest needs the shape again, which is what sank K7. In K7's pilot, the two nearest focus settings gave errors of .71, .45, 1.20, .05, .00, .01, .18, .11 (4 scenes). At network size the blur is 2 px at 1 m and .6 px at 3 m (estimated). Close neighbours: [2612.12140](https://arxiv.org/abs/2612.12140), one photo, but it is given the focus distance; 2611.32970, title only, not opened |
| Lens guess depends on the photo's shape (KITTI is 3.3 : 1) | Measured here, E020: on KITTI the mean lens error is -.02 and -.09 for the two MoGe-2 models, +.12 for FoundationGeo and MetricAnything. No common direction |
| Trust the file's lens only when known objects are in view | Rests on RELLIS-3D. On HAMMER the true lens lowers the size error of MoGe-2, MoGe-3, Depth Pro and Depth Pro 2 |
| Vignetting, colour fringes, corner softness as crop or lens signs | Predicting crop position from them is published ([2011.11831](https://arxiv.org/abs/2011.11831)). Phones remove them, and they tell the lens, not metres |
| Rolling shutter, lamp flicker | They give time, not length |

**The common limit.** A photo's optics tell angles. The one length inside the camera that marks every photo is the lens opening, and K7 closed that route. A better lens reader is bounded too: a perfect one changes the four-model average by -2.6% [-14.5, 7.3] on ten sets (K53).

---

## 4. Useful by-product
The pack named in section 1 holds true depth, lens and stored MoGe-2 maps for 1,365 photos on this Mac (571 ARKitScenes, 576 Argoverse 2, 218 SUN RGB-D). An idea about MoGe-2's shape or size error can be rejected there in about 4 seconds on the CPU. Limits: exposed, no lens guess stored, no RGB left.

## 5. Limits of this work
- Floors were found by plane fitting in the true depth; I did not check the fits by eye. A table taken for a floor would weaken look 1. It would not turn a slope of -1 into 0.
- Several papers were read only as abstract pages or search summaries, as marked.
- One file search of mine ran past the 30 second limit before I stopped it.
- No GPU, no model run, no data or weights fetched, no reserved scene opened, no other file changed.
