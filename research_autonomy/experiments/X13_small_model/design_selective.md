# X13, "selective copy": copy the ensemble more where its four teachers agree
Plan only, 2026-12-23. No training, no GPU, no download. **Size error** = mean |ln(predicted / true depth)|, photo median, no camera given, raw. **Shape error** = relative depth error after the photo's size is corrected with the truth. **Spread** = standard deviation of the four teachers' ln values. **Dev / judge half** = the project's fixed split of seven exposed benchmark sets.

**Advice: do not run this as a plan of its own.** Add its two extra arms (6 runs, 3.2 GPU hours) and its warning output to the plan you choose. Section 1 says why.

## 1. What our numbers say about agreement
The 2,183 dev photos in thirds by the teachers' spread in size (published per-photo results, added up for this plan: a description, not a test; all sets count the same).

| Third | Small model before training | Ensemble | Ensemble nearer the truth than the small model |
|---|---:|---:|---:|
| teachers agree (spread .037) | .128 | .070 | 73% of photos |
| middle (.067) | .159 | .078 | 75% |
| teachers differ (.159) | .174 | .145 | 57% |

- **For:** where the teachers differ, the ensemble is 2.1 times [1.6, 2.6] as wrong as where they agree, and only 17% [-9, 35] of what the small model can gain sits there.
- **Against:** this tells hard sets from easy sets, not good photos from bad ones. With thirds inside each set the possible gain is even (36, 30, 34%). There, averaging helps most where teachers differ: the ensemble beats MetricAnything by 19.6% [3.7, 30.3], against 0.7% [-5.1, 6.6] where they agree. Round 3 agrees: spread hardly ranks errors inside a set, and teacher weights made from it gave -1.9% [-4.3, .7] (`R3_explore/intervals`, `local-weights`).
- **Against:** in the one published test I found, agreement weights did worse than either teacher alone (ETH3D .228 against .096 and .131). Picking a teacher at random got .054 (arXiv 2502.19204, table 4; two teachers, relative depth).
- **"Where one teacher is known to be better" is closed:** without the truth we cannot tell which one, and in shape the four are close (.046 to .050).
- This is no rescue of the consensus student dropped in D10. That one had to beat the ensemble; this one only has to come close to it.

## 2. The student and what it copies
- **Student:** MoGe-2 ViT-B with its published weights (105 million; the four teachers have 1,352 million), all weights trained, plus one new output. Fetching 0.42 GB needs your yes.
- **Copied from the frozen ensemble:** metric depth, split into size (photo median) and shape (the rest); the lens (mean of the four ln focal lengths, a rule to be frozen first); the point map, which follows from both (X = Z x / f); the spread in size, as a **warning output**.
- **Photos, small test:** 11,956 already on the cluster: Infinigen2 8,000 (4,000 rooms), OctoSense 2,808 (351 recordings), ORAD-3D 1,148 (about 9 days). Copying students never see their measured depth.
- **Photos, main run:** 60,000 more from Open Images (web photos listed as CC BY 2.0, no account, about 18 GB); needs your yes. Reason: two thirds of the small set are synthetic rooms with one lens, and C1 learned its places: it kept 28% of MoGe-2's error there, 69% at new places.
- **Loss:** `L = v |g - g*| + mean over pixels of w |r - r*| + .1 |ln f - ln f*| + .1 |u - ln s|`, with `v = 1 / (1 + (s / .09)^2)`. g = ln size, r = ln depth minus g, f = focal length, s = spread in size, u = warning output, * = ensemble. The .09 gives the thirds above the weights .86, .64 and .24. w is the same formula per pixel, with the spread in shape and .05. Equal copying is v = w = 1.
- **Worked number:** teachers say 4.0, 4.2, 4.4, 5.6 m: copied size 4.51 m, s = .129, v = .33. A student 10% too far (.095) pays .031. If they say 4.3, 4.4, 4.5, 4.6 m: s = .025, v = .93, and it pays .088.

## 3. Tests, stop numbers and GPU hours
1. **Free check, stored maps, no GPU** (1,972 photos of ETH3D, ARKitScenes, Argoverse 2; dev half; the map reader's known half-cell error repaired in a copy). Ratio = the ensemble's shape error on the 30% most disputed points / on the rest. If it is under 1.5, or not at least .2 above the ratio for the 30% steepest points, then w = 1.
2. **Small test.** Arms: **E** equal copying, **S** selective, **R** one random teacher per photo and step (3 seeds each); **O** MetricAnything only, **T** measured depth of the same photos, no teachers (2 seeds each). **Stop number: S must have at least 3% less size error than E on the dev half, interval above 0; otherwise selective copying ends.** Everything ends, before any photo is fetched, if the best arm is above .139 (10% below the untouched .154) or not better than the untouched model plus one constant (its mean gap to the ensemble on the training photos).
3. **Main run,** only after your second yes: the winner (3 seeds), its closest rival (1), one teacher only (1).

| Work (batch 32, input 1,200 patches, learning rate 5e-6 encoder, 5e-5 rest) | Sum | GPU hours |
|---|---|---:|
| Time and memory of every model on one GPU (not measured yet) | allowance | 0.5 |
| Small test: labels | 11,956 photos x 4 teachers x 0.3 s | 4.0 |
| Small test: 13 runs, 4 passes each | 1,500 steps x 32 / 25 photos per s = 0.53 h each | 6.9 |
| Small test: scoring, teachers' maps included | 0.7 + 1.5 | 2.2 |
| **To the first decision** | | **13.6** |
| Main run: labels; 5 runs, 5 passes each; scoring | 60,000 x 4 x 0.3 s = 20.0; 11,250 steps x 32 / 25 = 4.0 h x 5 = 20.0; 1.5 | 41.5 |
| **All** | | **55.1** |

0.3 s is a planning value (our runs took .23 to .78 s, loading included); 25 photos per s is an estimate (C1's larger branch ran at 17.2). No job exceeds about 4 hours. The main test keeps first call on GPUs; nothing here uses its photos or result.

## 4. Pass marks, comparisons, places
- **Compared on the same photos** (dev size error): ensemble .097, MetricAnything .108, UniK3D .121, FoundationGeo .121, UniDepthV2 .155, MoGe-2 ViT-L .138, untouched ViT-B .154, and arms E, R, O, T.
- **Pass, judge half, scored once, all needed:** size error at most 15% above the ensemble's and 5% above MetricAnything's; at least 10% below MoGe-2 ViT-L's, and below MoGe-2 ViT-L plus one constant with the interval above 0 (where C1 failed); shape error at most 10% above the best teacher's; at most 1/8 of the four teachers' time and 1/3 of their memory. **Warning output, judged apart:** the third it flags most has at least 1.5 times the size error of the third it flags least.
- **Places kept apart:** 10% of rooms, 1 km areas and recording days are held out to choose the step. OctoSense runs without its 20 excluded recordings (New York, Jersey City, no position). Web photos: one per photographer, near-copies of benchmark photos searched by image features. No benchmark photo is trained on. The sets are exposed, so a pass compares models; it claims nothing about new data.
- **Needs your ruling:** D30 closes New York and Jersey City for training. Open Images lists photographer and title but no place, so such photos cannot be fully excluded.
- **Licence:** research use only. MoGe-2 ViT-B is CC BY-NC-SA 4.0, UniDepthV2 CC BY-NC 4.0; UniK3D's licence file says BY-NC-SA, its README BY-NC. FoundationGeo is tagged MIT and MetricAnything Apache-2.0, but the latter was tuned from MoGe-2. Any release needs your decision (D9).

## 5. Worth, odds, weakest point
- **Worth:** one model with 13 times fewer weights that also warns when its size may be wrong. Little is new: agreement weights and random teachers (2502.19204) and one network copying an ensemble's spread, depth included (2006.11590), are published. New would be the measured answer for metric size.
- **Forecast:** in four families ViT-B is 12 to 28% worse in size than ViT-L. On top of .097 that gives .109 to .125, about .118: worse than the best teacher, better than MoGe-2 ViT-L.
- **Odds (my estimate):** S beats E by 3%: 1 in 8. Some student passes all marks: 1 in 4. The warning output passes: 1 in 2.
- **Weakest point:** agreement marks easy kinds of scenes, not trustworthy photos, so selective copying may only teach the student less about hard scenes. Equal copying is simpler and probably as good.
