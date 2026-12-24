# Idea track, batch 8 (X8), job 1: "our own new line". Research driver, 2026-12-23

> **Lead, 2026-12-23 13:41 EST (D60):** stage 0 keeps its limit (share above .80), but its result is worded "not worth the next 170 GPU hours", not "closed". Changed before K3 has a score. Reason: one of the two size series behind the limit used an average with a relative of MoGe-2 in it, the other has a wide interval (`X9_ideas.md`, section 3).

> **Lead, 2026-12-23 13:21 EST:** Section 5 (rooms for K46) has no use any more: K46 is closed by `experiments/X6_claim1/K46/RULING.md`.

Written before K3 has a score. My numbers come from exposed photos and are for planning. None is a claim. [S] = search summary only.
s = error of the new part relative to the average of the four. r = its correlation with that average's error. Gain = lower mean |e| when it joins as fifth member at equal weight (mark F's measure).

**If K3 fails: closed.** (K3 "not read" or "not resolved": K22 decides, as its amendment says.)

**If K3 passes, in short**
1. Start from the trunk that passed. Teach it size on 9 measured sets and the rendered ones. Stop early on the *gain*, not on s and r.
2. The first real stop costs **0 GPU hours**: K3's own file already shows how much of the average's error the trunk shares. The next cost 2.5 and 8.5 GPU hours in all. The whole path costs about 170.
3. Honest chance that it passes F: **about 2 in 100 after a K3 pass**, under 1 in 100 today.
4. The part worth doing in any case is **K50** (.1 GPU hour): do size errors agree because of the trunk, the training sources, or the photo?

---

# 1. What published models tell us first

DepthVLM is the only published model in our files with a trunk outside DINO. Its picture encoder comes from SigLIP 2 ([Qwen3-VL report](https://arxiv.org/abs/2511.21631)), one of K3's two trunks. Seven exposed sets, true camera given to all:

| Fifth member | Trunk | s | r | Gain | Gain if set averages were equal |
|---|---|---:|---:|---:|---:|
| **DepthVLM** | **SigLIP 2 family** | 1.54 | .42 | **−10.6%** | +3.7% |
| Metric3D-v2 giant | DINOv2 | 1.40 | .42 | −1.4% | +6.5% |
| DA3METRIC | DINOv2 | 1.16 | .44 | +7.0% | +4.4% |
| Depth Pro 2 L | DINOv3 | 1.39 | .56 | +5.1% | +2.2% |
| MoGe-2 | DINOv2 | 1.21 | .72 | +2.6% | +.7% |

- **Low correlation does not need another trunk.** Two DINOv2 models have it as well. A K3 pass is therefore weaker news than it looks.
- **The table flatters three models:** DepthVLM, Metric3D-v2 and DA3METRIC trained on DDAD, one of the seven sets.
- **Money.** DepthVLM's 4B model took 80 GPUs for about two days (some 3,800 GPU hours) and 4.4 million photos from **eight** sources ([2605.15876](https://arxiv.org/abs/2605.15876)). It still harms the average, because its set averages wander. Our full run is 120 GPU hours.
- **So sources and set averages are the problem, not hours.** That fits your reading.

**A trap I avoided:** the published run `metric3d_v2` has no "withK" in its name but always gets the true camera. As a fifth member without camera it would seem to bring +13%. Do not use that number.

**Limits on s and r are only a rough guide.** Over 15 published runs with s below 2.2, s and r averaged over sets predict the real gain only to about ±4 points. My X7 table (1.25 with .50) stays a fair middle, but no run should be stopped by it alone. All stops below read the gain.

---

# 2. The plan for the day K3 passes

## 2.1 Which trunk

| K3 says | Start from |
|---|---|
| Only SigLIP 2 passes | SigLIP 2 so400m, 384 px, as tested |
| Only V-JEPA 2 passes | V-JEPA 2 ViT-L, 256 px, as tested. **2.75 times the GPU hours**: 20 against 55 photos a second |
| Both pass | The larger drop in share in K22 (its amendment already says so) |

- **Not DINOv2, DINOv3 or MoGe-2** in any part that sets size. MoGe-2 gives only the *shape* that turns a sparse laser scan into a typical depth, as in K3.
- **No swap to a newer version.** V-JEPA 2.1 exists ([2603.14482](https://arxiv.org/abs/2603.14482) [S]), but K3 did not test it, and I found no licence for its weights.

## 2.2 Which sources (24 cameras, 16 sets, D51)

| Group | Sets | Note |
|---|---|---|
| In use, measured (2) | ARKitScenes, Argoverse 2 | |
| **First wave, measured (7)** | OctoSense (Philadelphia side only), ORAD-3D, KUCL, M3ED, ACME, EventKitchen, Robot@Home2 | Most places per GB: ORAD-3D 1.7 GB, KUCL 4.8, M3ED about .4 a sequence, ACME 2 to 4 per spot, EventKitchen 33, Robot@Home2 14. OctoSense: one sequence per place, about 4 GB each, deleted once the frames are cut |
| Second wave, only if the curve still falls (3) | Helvipad (105 GB, 1 campus), BoatScenes (30 GB, 2 cities), WildCross (50 GB, 2 forests) | Few places for much data |
| Held back (4) | RoboSense, LingBot-Depth (licence texts conflict); Princeton365 (accuracy unknown); SEEmear (extra work) | The first two need a decision |
| Reconstructed (1) | MetricScenes without its MegaDepth frames | |
| Rendered, in use (4) | Hypersim, CARLA, TartanAir V2, PanoInfinigen | |
| Rendered, new (2) | Infinigen2 (about 4,000 scenes), InFlux++ Synth (818 scenes, zoom lenses; first frames only, 10 to 20 GB) | Same generator as PanoInfinigen: **one source with three cameras, not three sources** |

- Honest count for the first wave: 9 measured + 1 reconstructed + 4 rendered = **14 separate sources**, against 7 for C1. DepthVLM had 8.
- Never in here: all closed and fresh sets, New York and Jersey City, HOI4D (refuses scripts).
- OctoSense and M3ED are both in Philadelphia: split by place across both.

## 2.3 How size is learned

- **Target:** ln of the photo's typical depth in metres. Exactly K3's target, so K3's verdict carries over.
- **Second output, reported only:** ln of the metres across the picture (depth × width / focal). It needs no lens knowledge but then needs a focal at use time. It stays "reported" until K40 says whether a borrowed focal helps.
- **New lenses for free:** each photo is also cut to a part of itself (factor 1 to 3). The label is the measured typical depth *inside the cut*, so it stays true. A known trick of the canonical-camera models, not ours.
- **Against learning "this set is large":** sources equal, places equal, and K49 scores photos of sets never trained on.
- **Settings, fixed now:** K3's head as it stands; trunk rate 1e-6, as three published recipes; head 3e-4, warm start from K49; mean absolute error. No search.

## 2.4 Stages, GPU hours and stops

Speeds: SigLIP 2 reads 55 photos a second on one A4500 (measured in the pilot). I assume training takes three times as long, 18 a second. **Measure this in the first ten minutes** and rescale the table. Downloads are not in the hours.

| Stage | What | GPU h | Sum | Time on our cards | **Stop if** |
|---|---|---:|---:|---|---|
| 0 | Read the trunk's share from K3's file | 0 | 0 | at once | share > .80 |
| 1 | K22, already ruled | 1.5 | 1.5 | 1.5 h | K22 says KILL |
| 2 | **K49 + K50:** frozen trunk, more sources | 1 | 2.5 | under 1 h | K49 not passed |
| 3a | Trunk trained, 2 seeds, first 3 of 12 h | 6 | 8.5 | 3 h | **projected gain < 2%** |
| 3b | Rest of both seeds + the same recipe on DINOv2, 2 seeds | 42 | 50.5 | 12 h | gain < 5%, or interval touches 0, or a seed < 3% |
| 4 | Full: 3 seeds of 40 h, judge half once, mark F | 120 | 170.5 | 40 h on 3 cards; about 15 h on 8 if a run splits without loss | mark F |

A 12-hour run sees about 780,000 views, five times C1. A 40-hour run sees 2.6 million.

**Why share > .80 closes it.** Share = how much of the average's error the trunk repeats. In two published size series it fell by 0 to .1 from the small to the large (L) model: MoGe-2 .97 to .98, Depth Pro 2 .88 to .79. Only the giant fell far (.54). So .80 can become about .70 at best, and at .70 the new part needs s below .83 to .98: as good as the average of four itself. K3 gives the share to about ±.1.

**Projected gain** = frozen gain + (gain now − frozen gain) / .80. Reason: C1's three seeds had 71 to 84% of their whole home gain after a fifth of the steps, and 79% or more after 40%.

**K49. Does variety buy it?** (frozen trunk, K3's head, five seeds)
- Train on 7 sources, 10 (three random orders) and 14. Score as fifth member on the dev half, families equal. The same for DINOv2 as control.
- **PASS:** gain ≥ 0% with 14 sources, *and* its own error ≥ 10% lower than with 7, interval above 0.
- **KILL:** gain ≤ −4%, or its error falls by < 3%. **Between:** parked, no prototype.
- **Why 0% is enough here:** training the trunk must then still cut its error by about a third. At home that looks possible: .173 for K3's frozen head on MoGe-2's features (pilot sample) against .103 for the trained C1. Away from home C1 beat MoGe-2 by only 11%. This is where I expect it to die.

## 2.5 When would we know?

**"Correlation stays above .5":** at hour 0, from K3's own file, to about ±.07 in r. Better models did not agree less with the average: from the small to the large model r *rose*, by .13 for MoGe-2 and .07 for Depth Pro 2. So an r well above .5 at the start is final in practice.

**"Error stays too high":** after 3 hours of training, 8.5 GPU hours in all. How good that stop is, simulated with the sampling noise of the dev half (2.2 points on the gain):

| True final gain | Stopped after 3 h (projected < 2%) |
|---:|---:|
| −2% | 94% |
| 0% | 78% |
| +2% | 50% |
| **+5%** | **12%** (lost by mistake) |
| +8% | 1% |

I first had a second stop after 6 hours. It raises the hits at 0% to 91% but loses 25% of true +5% cases. Dropped.

**Looks at the dev half:** K3, K49, 3a, 3b, and K51 if it runs. Five looks at the same photos flatter the result, so the judge half stays shut for this idea until stage 4. A claim needs fresh places after that: Xperience 2 indoors, and an outdoor set still to be found if TruckScenes is spent.

## 2.6 The owner's five points

| | |
|---|---|
| **1. Why true size** | Every label is a measured or rendered distance from 14 sources, twice what C1 had. A trunk trained on captions or video may read size from other things in the photo |
| **2. Cheapest kill** | Share in K3's file, 0 hours. Then K49, 1 hour |
| **3. Pass mark** | F as it stands: +5% as fifth member on the judge half, interval above 0, better than adding MoGe-2 or C1. On the way: the stops above |
| **4. Data** | 7 new measured sets and 2 rendered. A decision on two licence texts is useful, not needed |
| **5. GPU hours** | Kill 2.5 / prototype 48 / full 120 |

## 2.7 Honest chance, given a K3 pass

| Step | Chance |
|---|---:|
| Share ≤ .80 and K22 does not kill | .70 |
| K49 passes | .35 |
| Survives 3 hours | .35 |
| Prototype reaches 5% | .50 |
| F on the judge half | .45 |
| **All** | **about 2%** |

These are my judgements, not calculations. I give K3 itself about 1 in 4. **Is it worth starting?** Yes up to stage 3a: 8.5 GPU hours that nobody else needs, and each stop leaves a sentence for the paper. Stage 4 only on a real pass.

## 2.8 What we write if it fails

| Stopped at | Sentence |
|---|---|
| 0 or 1 | "A trunk without DINO did not make clearly different size errors on new places." |
| K49, gain | "Heads on such a trunk err differently but too much to help the average." |
| K49, sources | "Going from 7 to 14 sources lowered the error by x%." **Useful by itself**: it puts a price on variety |
| 3a, 3b | "Trained for x GPU hours, it stayed at s and r; the published model nearest to it, with far more compute, harms the average too (true camera, exposed sets)." |
| 4 | F's numbers, as a failure |

Never: "another trunk cannot help". We test one or two trunks, one head and 14 sources.

---

# 3. K50 (X8.1): trunk, sources or photo?

**Idea.** Train the same small head four times: on DINOv2 or the outside trunk, and on sources the ensemble's members learned from or on sources they did not. How far the four heads' errors agree shows what makes size errors alike.

|  | Sources A, listed by members: ARKitScenes, Argoverse 2, Hypersim, TartanAir (934 places) | Sources B, not listed: PanoInfinigen, CARLA, MetricScenes without MegaDepth (about 1,280) |
|---|---|---|
| DINOv2 | head 1 | head 2 |
| Outside trunk | head 3 | head 4 |

- **Closest.** For picture *classification*, models trained in more different ways make less similar errors ([2110.12899](https://arxiv.org/abs/2110.12899) [S]). [2512.08163](https://arxiv.org/abs/2512.08163) (abstract read) compares error patterns of 69 depth models with people, scale removed. I found nothing on metric size in one search. **Not a novelty claim.**
- **1. True size.** None directly. It says whether a new line *can* differ, so it judges every "own line" plan at once.
- **2. Kill test.** It is one: K3's cached features, 20 heads, .1 GPU hour, no download. **It can run even if K3 fails.**
- **3. Marks.** Floor = agreement of heads that share neither trunk nor sources, around family averages, with training noise removed by comparing seeds.
  - **"The photo dominates":** lower end ≥ .35.
  - **"Room for a new line":** upper end ≤ .50.
  - Both or neither: in between, only the number is given.
- **4. Data.** Dev half, exposed. One look, logged.
- **5. GPU hours.** .1 / 0 / 0.

| True floor | Found (± sd) | "Photo dominates" | "Room" |
|---:|---:|---:|---:|
| .60 | .59 ± .06 | .98 | 0 |
| .50 | .51 ± .07 | .78 | 0 |
| .30 | .32 ± .08 | .03 | .82 |
| .15 | .16 ± .10 | 0 | 1.00 |

**Weak points.** (a) Small heads share what small heads cannot read, so the floor is too high for strong models. A high floor is a warning, not a closure; a low floor is good evidence. (b) Ruler errors are common to all four and push the floor up. (c) A and B differ in kind of place too: A has streets, B has landmarks. **It belongs in the paper beside claim 1, as exposed-data description.**

# 4. K51 (X8.2): start from DepthVLM's encoder

**Idea.** If SigLIP 2 passes K3, take the encoder of DepthVLM instead of the raw one. It is the same family and has already seen 4.4 million photos with metres, so most of stage 3 may be paid for.
- **1. True size:** learned from eight measured or scanned sets. **2. Kill test:** the same frozen head on both encoders, .3 GPU hour, about 10 GB of weights (my estimate). **3. Marks:** PASS if its error on the dev half is ≥ 15% lower than raw SigLIP 2, interval above 0, and its share is not more than .10 higher. KILL below 5%. Scored **without DDAD**, which it trained on. **4. Data:** none new. The model page says Apache 2.0, no gate. **5. GPU hours:** .3 / replaces 3a / same.
- **Against it:** even with equal set averages the whole model brings only +3.7%. It expects photos scaled to a fixed focal, and a guessed focal brings the shared lens error back. The 4B model uses a smaller SigLIP 2 than K3 tests.
- **Only after a K3 pass for SigLIP 2.** Chance to matter: small.

---

# 5. Your question on K46: how many rooms?

**No new real rooms are needed.** The test has two groups of rooms with different needs:

| Group | Needs | Smallest number | Do we have it? |
|---|---|---|---|
| **Rooms that teach the reader** | Boxes in metres. No photo, no line error | about **250** with 30 free numbers in the reader, 500 with 60 | Any set, *also our training sets*: the reader never sees a pixel. ARKitScenes or Hypersim would do |
| **Rooms that are scored** | Photo, stored line errors, boxes | **about 80 blocks of photos** | NYUv2's 654 test photos are 82 blocks. Enough |

| Scored blocks | Reader's error .06: right answer if true R is 1 / .75 / .25 / 0 | Reader's error .10 |
|---:|---|---|
| 30 | 1.00 / .85 / .65 / .99 | .89 / .43 / .30 / .79 |
| 50 | 1.00 / .97 / .82 / 1.00 | .97 / .50 / .41 / .86 |
| **82** | **1.00 / 1.00 / .93 / 1.00** | **1.00 / .67 / .67 / .99** |
| 150 | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / .92 / .83 / 1.00 |

- **What is really missing: boxes on NYUv2's test photos.** SUN RGB-D has them, without a licence. A way round: NYUv2's own labelled file has object masks beside the measured depth (from memory, please check, also its terms). Mask + depth gives the *visible* width and height of each object. That is even closer to what a model sees. The teaching rooms must then be measured in the same "visible" way: Hypersim has masks and depth.
- **If neither is allowed: park K46.** No other set has scored photos, boxes and no overlap with the models' training.

---

# 6. Order and count

1. K3's score. **K50 right after it, whatever K3 says.**
2. If passed: share, K22, first-wave samples (seven sets, two rendered), K49, then K51 or 3a.
3. K49, K50 and K51 need an attack and a judge first. Please send **K50 first**: it is the only one that runs in every case.

**Count:** 68 proposed (66 + X8.1, X8.2). The plan itself is X1.9, not a new idea. New tests: K49, K50, K51.
**Job 2** (paper draft) comes next.
**Scripts** (scratch): `x8_vlm.py`, `x8_limit.py`, `x8_stop.py`, `x8_sim.py`, `x8_rooms.py`.
