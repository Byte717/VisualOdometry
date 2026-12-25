# E53, object sizes as training labels (MAGE): literature check, 2026-12-23

**Answer in five lines**
1. Reported by MAGE: error 14.70 (MoGe-3), 12.64 after retraining the size branch on old measured data, 10.88 with the new set. So 54% of the drop comes from retraining alone; the new set takes a further 13.9% off 12.64.
2. That second step is **new photos and ruler labels together**. No run puts other labels on the same photos, so what the labels alone give is not known. More old data gave nothing (12.64 to 12.62).
3. Our notes hold: 8.5% over the best public model (FoundationGeo, six shared sets, two papers combined), 24.2% over MoGe-2, NYUv2 21% worse. No code, data or weights are out; the "Code" button is an empty link.
4. E53 would not beat C1 through better labels, because C1 already had measured or synthetic depth. It could only win through far more varied photos, and two results speak against variety alone (table 3).
5. **Advice: park E53 until MAGE's weights appear.** Then one scoring run (about 1 GPU hour, estimated) can kill it. Building it here would cost far more than the ideas file says, mostly for labelling (table 5).

AbsRel = mean of |predicted - true| / true, in percent. Unless noted: raw, no alignment, camera unknown, photos averaged within a set, sets equal.
"Full text" = main paper and appendix read as arXiv HTML. All numbers in tables 1 to 3 are reported in papers, except where "computed" (my arithmetic on them) or "measured here" is written.

## 1. What MAGE reports ([arXiv 2612.17342](https://arxiv.org/abs/2612.17342) v1, 10 Dec 2026, full text)
Seven sets: Bonn 702 photos, NYUv2 654, KITTI 652, ETH3D 454, DIODE 771, iBims-1 100, HAMMER 775.

| Claim | Where | Finding | Status |
|---|---|---|---|
| Only the size branch is trained | Sec. 5.2, A.3 | A copy of MoGe-3's encoder; its size head and all of the shape part stay frozen. Same set-up as C1 | CONFIRMED |
| 24.2% less error | Table 1 | 14.36 (MoGe-2) to 10.88. Over MoGe-3, its own base: 26.0% | CONFIRMED |
| NYUv2 is 21% worse | Table 1 | 6.89 to 8.36 = +21.3% (computed). The other six sets improve | CONFIRMED |
| Where the gain sits | Table 1 | HAMMER 38% and KITTI 34% of the average gain over MoGe-2 (computed) | CONFIRMED |
| Retraining alone helps | Table S5 | 100K old measured frames: 12.64. All 5.02M: 12.62 | CONFIRMED |
| The new set helps beyond that | Table S5 | 10.88 with full training, 10.84 with LoRA (38M weights) | CONFIRMED |
| "The labels" cause that step | Table S5 | Photos change too: 99.2% are SpatialVID internet video. No control with other labels on the same photos | NOT CONFIRMED |
| 50 times more old data is useless | Table S5, A.3 | The main run draws 1,700 x 192 = 326,400 samples, 6.5% of 5.02M (computed). The paper does not give the schedule of the control runs | NOT CONFIRMED |
| Few labels already help | Fig. S7, read off the plot | Random subsets: 1K about 12.5, 3K 12.0, 10K 11.5, 100K 10.88. So 1K new frames equal 5.02M old ones | CONFIRMED, values approximate |
| 100K is the best size | Fig. 6, read off the plot | Chosen on the same seven test sets. The two larger sizes give about 11.9 and 11.6 | CONFIRMED; the 10.88 is therefore somewhat flattering |
| Labels are accurate | Tables 2, S1, S3 | On the 291 of 4,108 photos (7.1%) it accepts: 6.60 against 11.13 for MoGe-2. Accepted per set: Bonn 1, iBims-1 5, KITTI 111. Worse than MoGe-2 on ETH3D (6.60, 5.84) | CONFIRMED, uneven base |
| Rulers used directly on photos | Table 2 | All photos: 13.93 against 14.36, 3% better | CONFIRMED |
| Cost of labels | A.4.1 | 74 Gemini calls and $1.44 a photo; 11 s (median) or 32 s (mean) on an H100 besides | CONFIRMED |
| Yield | Sec. 5.1, 6.1 | 2.3M clips, 461K labelled (20%), 100K kept (4.3%), from 92,137 videos; 3.9 rulers a frame | CONFIRMED |

Missing in the paper: more than one seed, intervals, a test with the true camera, a "one constant" control, and the models MetricAnything and FoundationGeo in Table 1.

## 2. The lead over the best public model
Second source: DIMED, [arXiv 2611.20518](https://arxiv.org/abs/2611.20518) v2, Tables H.1 to H.7, rows without camera; protocol and result tables read, not every appendix. It has the same photo counts on six sets and gives the same MoGe-3 and UniK3D values as MAGE's Table 1 to within .1, so the two can be combined.

| Model | NYUv2 | KITTI | ETH3D | DIODE | iBims-1 | HAMMER | Mean | MAGE lower by (computed) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MAGE | 8.4 | 9.2 | 8.8 | 14.4 | 12.3 | 16.9 | 11.67 | |
| FoundationGeo | 7.8 | 7.2 | 14.5 | 18.6 | 10.3 | 18.1 | 12.75 | **8.5%** |
| MetricAnything (point map) | 8.5 | 9.1 | 10.7 | 16.5 | 14.7 | 24.6 | 14.02 | 16.7% |
| MoGe-3 | 6.9 | 19.7 | 10.0 | 17.0 | 15.1 | 24.8 | 15.58 | 25.1% |

- **8.5%: CONFIRMED** as arithmetic. MAGE wins three sets (ETH3D, DIODE, HAMMER) and loses three. No interval can be given: MAGE publishes no per-photo results.
- It depends on the source. With FoundationGeo's own table ([2607.11588](https://arxiv.org/abs/2607.11588) v3, Table 2, mean 14.36) the lead is 18.7%. With MetricAnything's own table ([2601.22054](https://arxiv.org/abs/2601.22054) v2, Table 5, four sets) MAGE is **behind**, 11.19 to 9.80; that rests on a KITTI value of 3.2, which DIMED did not get (9.1).
- MoGe-3's own paper lists better raw values than its public weights give; DIMED says its authors confirmed this (App. C). MAGE used the public weights.

## 3. Related work on size labels and varied photos
| Source, read | Finding | Bearing on E53 |
|---|---|---|
| FUMET, [2312.04530](https://arxiv.org/abs/2312.04530) v3, Tables 1, 3, 5, main parts | Car sizes, pooled into one camera height, as the only metres in training. KITTI .108 raw, .106 after alignment. The authors call a plain size prior per frame "too brittle" | For: size labels can carry metres. But one camera and one kind of scene |
| H-MoGe, [2612.03132](https://arxiv.org/abs/2612.03132) v1, Tables 2, 3, method parts | Six sets with people. Scaling MoGe-3 by human size **at test time**: .1863 to .1622. Its human size **loss** in training: .1353 without, .1308 with (3%); without both human losses .1289 | Mixed: people are good rulers, the training loss adds little. The loss uses true depth where there is some |
| WildMoGe / MetricScenes, [2606.02379](https://arxiv.org/abs/2606.02379) v2, Table 1, main parts | MoGe-2 tuned on varied real photos with metres from maps and stereo. Seven standard sets: 15.7 to 15.6, delta1 76.8 to 73.4. Its own test set: 37.2 to 26.5 | Against: varied photos with metres did not help the usual sets |
| UniMetric, [2610.16945](https://arxiv.org/abs/2610.16945) v1, searched only | Language-model size ranges over many frames, no training | Neutral: a labeller, not a training result |
| C1, **measured here**, `R4_final/C1/RESULT.md`, `WINNER.md` | Size error 11.1% below MoGe-2, 3.8% [-1.3, 8.4] below MoGe-2 plus a constant. Setting (c), half its samples from two newer families: .1053 against .1059 on held-out places of the training families, one seed | Against variety alone, weakly: (c) was never scored on the benchmarks |
| B3, **measured here**, `R4_final/B_sources/RESULT.md` | Object sizes at test time: 32 of 100 photos, error spread 1.82 times the ensemble's, correlation .79 | Our own labeller is not good enough as it stands |

## 4. Would E53 do better than C1?
- **What C1 repeated.** C1 is close to MAGE's control arm (retraining on measured depth): -14.0% AbsRel there, -11.1% size error here. The measures and base models differ. E53 is the step after that, and C1 did not test it.
- **For E53:** 92,137 videos against seven data families; MAGE's jump with only 1K new frames; labels kept only when several rulers agree; focal length and shape taken from several video frames. B3 failed partly because depth and focal from one photo err together.
- **Against:** MAGE never compares with one constant. In C1 a constant gave about two thirds of the gain. Estimated from DIMED's bias and spread per set (normal curves, constant chosen in hindsight), one constant would cut MoGe-3's size error on the six sets by about 10%. A fast gain from 1K frames also fits a simple shift.
- **My odds (estimated):** a version built here passes C1's three conditions, 25%; it also improves the four-model ensemble by 5%, 10%.

## 5. Smallest tests that could kill it (costs are estimates; each needs the owner's yes)
| Test | Kill mark, to be fixed before the run | Cost |
|---|---|---|
| **T0, when weights are out.** Score MAGE on the seven exposed sets, scenes resampled | Not at least 5% less size error than MoGe-3 plus one constant (fitted elsewhere) with the interval above 0, or less than 5% gain when added to the ensemble | About 1 GPU hour, one download, no training |
| **T1, possible now.** Label check: B3 rebuilt with MAGE's rules (several rulers, agreement, narrow spread) on exposed photos with true depth | Fewer than 5% of photos accepted; or label error not at least 25% below MoGe-2 plus a constant on the same photos; or mean signed error above .05 | 11 to 22 GPU hours for 654 photos at 1 to 2 minutes each. About 46 accepted at MAGE's rate, so only a large effect shows. It would use the judge half that B3 left unscored |
| **T2, only after T1.** The control MAGE lacks: same photos, ruler labels against the ensemble's own size as label, against one constant | Rulers not at least 5% better than both, three seeds | Training about 23 GPU hours. Labels for 3,000 kept frames: 42K to 70K photos, 700 to 1,160 GPU hours at one minute each, or $61K to $100K at MAGE's price |

- T1 can kill our version, not MAGE's idea. T0 tests the idea itself and is the cheapest, but its date is unknown.
- **The file's cost of 209 to 242 GPU hours looks too low** for 100K frames. At MAGE's rates the labelling alone would be about 20,000 H100 hours and $3.3M (2.3M x 32 s, x $1.44; an upper estimate, the paper does not state the cost of its set).
- The photos are a second block: SpatialVID on Hugging Face is gated and asks for a login and agreement to its terms. Not accepted, not opened.

## 6. What stayed unconfirmed
- What the labels give without the new photos; whether the control runs in Table S5 used the same schedule; the spread between seeds. None is in the paper.
- Release date and licence of MAGE's code, weights and RulerDepth-100K. Checked today: project page (placeholder link), arXiv page, GitHub and Hugging Face searches (no hit). The paper promises no release.
- Whether MAGE beats FoundationGeo beyond chance, and how it does with the true camera.
- B3's real running time (not found in its result file) and whether its models are still stored on the cluster (not checked).
- The file's derivation of "-9%, 35% confidence" and of its GPU hours: not in the excerpts.
