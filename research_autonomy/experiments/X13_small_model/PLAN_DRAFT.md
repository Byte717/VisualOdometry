# One small model that copies the four-model ensemble
**DRAFT: nothing is trained before the owner's yes.** 2026-12-23. No GPU used, nothing downloaded. You asked for this page after the main test is registered; it is early, and nothing here has to be decided before then. Error table recomputed by the lead (`code/x13_page_recount.py`).

**My advice.** Say yes to step 1 only (0.5 GPU hours: time and memory of every model). The full training does not deserve its GPU time today, unless you need a model faster than one large network. Two choices without training are already close:

| Size error on seven already seen test sets (lower is better, no camera given) | Error | Networks to run |
|---|---:|---|
| The ensemble | .099 | 4 large |
| Average of MetricAnything and UniK3D (picked after seeing these sets) | .100 | 2 large |
| MetricAnything alone, the best single model | .112 | 1 large |
| MoGe-2 large / the same plus one fixed correction | .141 / .135 | 1 large |
| **Start of the small model (MoGe-2 base), untrained** | **.159** | 1 small, about 2.2 times faster than a large one (on the Mac) |

**What.** MoGe-2 ViT-B, 104 million weights, all trained. It already gives metres, 3D points and the lens.
**Why.** Speed only, no better accuracy and no new method. An earlier student meant for accuracy was dropped (D10).
**What is copied.** MetricAnything's depth map, stretched by one number per photo so that its size is the four-model average (teachers at 4.0, 4.4, 5.0, 5.6 m give 4.71 m); the average lens; the 3D points follow from both. The spread between teachers is stored, not copied: it hardly tells which photo is wrong.
**Loss.** L = size error + shape error + ray angle error. Example: 10% too far, shape off by .04, rays off by .012: .10 + .04 + .012 = .152.

| Step | Sum | GPU hours |
|---|---|---:|
| 1. Time and memory of the ensemble, each model and the student on one GPU | | 0.5 |
| 2. **First small test**, photos already on the cluster | teachers 7,000 x 1.34 s = 2.6; 6 runs x 1,500 steps x 32 photos at 20 a second = 4.0; scoring 0.3 | 6.9 |
| 3. Main run, 50,000 photos, 2 repeats | teachers 43,000 x 1.34 s = 16.1; 2 x 16,000 steps x 32 = 14.2; scoring 0.7 | 31.0 |
| 4. Controls, only if step 3 is "useful" | 4 runs x 7.1 = 28.4; scoring 0.6 | 29.0 |
| **All** (hard stop at 80) | jobs of at most 4 hours | **67.4** |

The 1.34 s for four teachers was measured here (K22, one A4500, loading included). The 20 photos a second is a guess until step 1.

**First test and its stop number.** One photo per place. Leave a whole kind out (driving; rendered rooms; off-road and walking), train on the rest, two repeats each. Measure how much of the ensemble's size correction, beyond one fixed correction, the student gives on the kind it never saw (0 = nothing, 1 = perfect copy). **Stop below .35, or if the 95% interval reaches below .15.** Why .35: with ten times the photos and the gain per photo of one published small model (its indoor result; on roads it gained nothing), about .45 would be copied. That means an error near .126, 6% better than MoGe-2 large plus one correction, about the least we can prove. This is a projection, not a measurement.
**Photos.** Step 2: C1's training places, Infinigen2, OctoSense, ORAD-3D, EgoWalk; Hypersim and M3ED stay out (licence). Step 3 adds 43,000 web photos from Open Images, because real homes are missing. No depth labels are used, except in the control without teachers.
**Kept apart.** Split by place before any teacher runs. Shared posters and streets (C1's leak) go out; Infinigen2 and PanoInfinigen count as one source; drives of one area or day count as one place. Photo sets that all four teachers list as training data (Argoverse 2, ARKitScenes) and TartanAir (listed by all, older version) are reported apart. Fresh, locked and reserved photos are never touched.
**Compared on the same photos.** The ensemble; each teacher; the two-model average; MoGe-2 large and the untrained small model, each with and without one correction; a student copying MetricAnything only (2 runs); one random teacher per step (1 run); the same student on measured depth without teachers (1 run).
**Success means** (fixed now). *Useful:* at least 8% better than MoGe-2 large and better than it plus one correction, both intervals above 0, and twice its speed. *Replaces the ensemble:* also at most 10% worse than it (.109), better than MetricAnything, 8 times its speed. A useful student may still be worse than MetricAnything: you would pay accuracy for speed. The seven sets are used up, so a success is a hint, not a claim.
**Odds (my judgement).** First test passes: 25 in 100. Useful: 12 in 100. Replaces the ensemble: 2 in 100. Against it: C1 trained a larger network on true depth and beat MoGe-2 plus one correction by only 3.8% [-1.3, 8.4]; on the seven sets it followed hardly any of the needed correction (.11, where 1 is perfect; .48 at home).

**What you must allow**
1. Step 1 now, 0.5 GPU hours, and fetching the MoGe-2 base weights (0.42 GB, non-commercial licence) if the cluster lacks them. You asked for these numbers in the plan; they do not exist yet.
2. Step 2, 6.9 GPU hours, only if step 1 shows that speed is worth it.
3. Later, only after a pass: steps 3 and 4 (60 GPU hours) and about 13 GB of Open Images to the cluster. Its photos name no place, so some may show New York (closed by D30) or famous test places. You would have to accept that rest.
4. Research use only. Releasing the weights (CC BY-NC-SA 4.0 at most) is a separate decision of yours.

**Order.** The main test is halted; this plan does not need its result, and takes no GPU that it or the multilevel test needs.
**Known flaw of the seven sets.** MetricAnything lists DDAD and a synthetic copy of KITTI as training data (`code/train_overlap.md`), so errors there look too good. The scores are also given without these two sets.
