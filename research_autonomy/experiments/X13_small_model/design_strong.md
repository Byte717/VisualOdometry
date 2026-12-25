# X13, strong plan: one ViT-B that copies the four-model ensemble (at most 100 GPU hours)
Plan only, 2026-12-23. Nothing was trained, downloaded or run on a GPU; no GPU hour before the owner approves, and the main test goes first. Errors are raw size errors |ln|, no camera given, no alignment, places equal within a set, seven **exposed** sets equal (4,325 photos; ETH3D without its locked scenes), counted today from stored predictions (ensemble = mean of the four size errors).

**In one line:** the copy must stay within about 5% of the ensemble's size on photos it never saw, only to tie with the best single teacher. It starts about 15% away. I give that 8 in 100, and 35 in 100 to a useful small model that beats MoGe-2 ViT-L.

| Model | Error | Distance to the ensemble (ln) |
|---|---:|---:|
| Ensemble, 4 large models (leads MetricAnything by 11.3% [4.2, 16.9]) | .099 | 0 |
| **MetricAnything + UniK3D only, no training** (picked after seeing these sets) | .100 | not counted |
| Best single teacher, MetricAnything (326 M weights) | .112 | .080 |
| UniK3D / FoundationGeo / UniDepthV2 | .124 / .125 / .158 | not counted |
| MoGe-2 ViT-L / plus one constant | .141 / .134 | .113 / .104 |
| **Start: MoGe-2 ViT-B (104 M)** / plus one constant | **.158** / .152 | **.137** / .127 |

**1. Student.** MoGe-2 ViT-B, all weights trained. It already gives metres, a point map and the lens, so the hours go into copying. ViT-S (.182) starts too far away; DINOv2 ViT-B (Apache 2.0) would have to learn its decoder from zero.
**Licences** (details: `allowed_and_known.md`): MoGe-2 CC BY-NC-SA 4.0; UniDepthV2 CC BY-NC; UniK3D BY-NC in its README, BY-NC-SA in its licence file; MetricAnything Apache 2.0, but tuned from MoGe-2; FoundationGeo MIT, but built on DINOv3, whose terms are still to be checked. So: university research only, no release without the owner's decision.

**2. Photos, no labels used: 147,000.** C1 failed because it learned its places: 28% of the error left on places it trained on, 69% on new places of the same families. So this plan buys places, not frames.
- **120,000 web photos from Open Images** (listed as CC BY 2.0; public, no account), one per photographer where possible. **Needs the owner's yes: about 35 GB, of which 3.5 GB for the first test.** Without them, do not run this plan.
- On the cluster already: C1's 16,455 training photos (2,280 sites), Infinigen2 8,000 (4,000 rooms), OctoSense 2,808 (without the 20 excluded recordings).
- Left out: GND (9 campuses), M3ED (about 15 places), PBR-Rooms (same kind of room as Infinigen2). They add frames, hardly places.
- One photo in five is cut to a wide strip before the teachers see it: C1 saw the shape of KITTI, DDAD and HAMMER in 1.4% of its samples.

**3. What is copied.** *Metric depth:* MetricAnything's map times one number per photo that moves its size to the four-model average. This is "output (i)" of `experiments/R2/PROTOCOL.md`; on three other sets it did no worse than the pixel average (20.0% [9.1, 30.8] against 16.5% [5.2, 27.6] over MetricAnything). Averaged shapes are avoided: for relative depth a published test found them a poor target (2502.19204, table 4). *Point map and lens:* that depth along the rays of the mean ln focal length. *Spread between teachers:* stored and reported, not trained on; its rank correlation with the ensemble's true error is .10 (-.28 to .38 over the sets), so it is no honest "how sure" number. The teachers run once, on the clean photo, through the guarded shared code (UniDepthV2 padding repair). All four maps are kept, about 145 GB.

**4. Loss.** d(p) = student's ln depth minus the target's ln depth at pixel p; D = median of d; S = mean |d(p) - D|; A = mean angle between student and target rays, in radians.
**L = |D| + S + A.** Example: 10% too far (D = .10), shape off by .04, rays off by .7 degrees (.012): L = .10 + .04 + .012 = **.152**. Sky and invalid pixels are left out; the sky mask is copied from MetricAnything with weight .1.

**5. Steps and hours.** 50,000 steps x 32 photos = 1.6 M samples (11 passes), 1,200 tokens, AdamW, rate 1e-5 encoder and 1e-4 decoder. **Both speeds are assumptions:** .44 s per photo for the four teachers (4 x .11, from an earlier MoGe-2 job) and 20 photos/s in training (C1's ViT-L encoder made 17.2 on an RTX 4500 Ada).

| Stage | Sum | GPU hours | Total |
|---|---|---:|---:|
| 0. Time and memory of the ensemble, each model and the student, same card | | .5 | .5 |
| 1. **First small test** | 14,000 x .44 s = 1.7; 2 runs x 128,000 / 20 = 3.6; scoring .2 | 5.5 | 6.0 |
| 2. Other labels, main student | 137,000 x .44 s = 16.74; 1.6 M / 20 = 22.22; scoring .4 | 39.4 | 45.4 |
| 3. Two controls, only if stage 2 is "useful" | 2 x 22.2; scoring .4 | 44.8 | 90.2 |
| Reserve for lost jobs | | 9.8 | **100** |

Jobs of 4 hours, state saved every 1,000 steps. If stage 0 measures slower, photos and steps are cut, not hours added: an earlier guess for the four was .96 s, and then the same hours label only 69,000 photos. No second seed fits; C1's three seeds gained 10.4, 10.4 and 12.6%.

**6. First small test and its stop number.** Train on 3,000 and on 12,000 web photos, 4,000 steps each. Measure the distance to the ensemble on two whole sources never trained on: ORAD-3D (145 drives) and EgoWalk (238 walks). No truth is needed. R = that distance divided by the distance of "start plus one constant". Project to 147,000 photos: R(147k) = R(12k) x (R(12k) / R(3k))^1.81, where 1.81 is the number of fourfold steps from 12,000 to 147,000.
**Stop if R(147k) is above .60.** Example: .85 then .72 gives .72 x .847^1.81 = .53, go; .90 then .80 gives .65, stop. Why .60: on the seven sets it means an error of about .130, 8% below MoGe-2 ViT-L; a tie with MetricAnything needs .36 (.50 if the misses keep the start's pattern). The main run stops at half time by the same number.

**7. Compared, all on the same photos:** ensemble; each teacher; the two-model average; MoGe-2 ViT-L and the start, each bare and plus one constant; a student that copies **MetricAnything only** (same shapes, only the size differs); a student of the same cost **without teachers** (true depth of the 27,000 photos that have it).
**Pass marks, set now.** *Useful:* at least 8% below MoGe-2 ViT-L and below MoGe-2 ViT-L plus one constant, both intervals above 0 (C1 failed the second), at least 2 times its speed. *Replaces the ensemble:* also at most 10% worse than the ensemble (.109), better than MetricAnything, at least 8 times the ensemble's speed. *The average was worth copying:* better than the one-teacher student, interval above 0.

**8. Scenes kept apart.** Split by place before any teacher runs: 90% train, 5% stop, 5% judge. Group = photographer (web), room (Infinigen2), 1 km area (OctoSense), C1's own site split. ORAD-3D and EgoWalk stay unseen. The seven exposed sets are scored once per stage and never used to choose; they screen, they prove nothing. Fresh-test, reserved and locked data are never touched.
**If the main test goes badly or never runs:** nothing here waits for it. The four outputs are stored apart, so the target can change to the best teacher without a new teacher pass.

**9. Worth of a success.** One pass of 104 M weights in place of four large ones. On the Mac ViT-B took .35 s and ViT-L .77 s: 2.2 times faster than one large model, about 8.8 times faster than four if all cost the same (stage 0 measures it). Practical use only, no new method: copying teachers is published, and MetricAnything is such a student itself.

**10. Odds, my judgement.** Published ViT-B models are 12, 22 and 28% worse than their own ViT-L (MoGe-2, UniDepthV2, UniK3D). The same loss on the ensemble gives .111 to .127, against .112 for MetricAnything. Stage 1 passes: 50 in 100. Useful: 35. Replaces the ensemble: 8; with the interval against MetricAnything above 0: 3, because that needs a distance near 3%. The average beats one teacher as a target: 15.
**Weakest point:** the free two-model average already gives .100 at half the cost, and MetricAnything .112 at a quarter. The student pays off only if more speed than that is wanted.
**Against it on record:** the driver dropped an accuracy student (D10) under a rule that allowed no rescue; this plan claims speed, not better accuracy, and stands only on the owner's request. A 2026 paper (EUPE, 2603.22387; image features, not depth) found that several teachers copied straight into a small encoder work poorly without a large go-between model; 100 hours do not pay for one. Both papers are quoted from `allowed_and_known.md`; I did not open them.
