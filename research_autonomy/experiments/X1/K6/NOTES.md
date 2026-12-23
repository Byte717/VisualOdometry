# K6: do sharp pixels carry size? Choices written before any score (2026-12-23)
Specification: `context/driver/X1_ideas.md`, section 4, K6. Its marks are fixed (commit 7509483) and not changed here. Code: `code/x1_detail.py`. Work folder: node disk `x1/K6` on ilab1; small files in `results/x1/K6`.
Where the text was open I took the simplest reading. No vote was compared with the truth of the dev half while this was written.

**Symbols.** Z = median measured depth in a window (m). f = focal in pixels of the stored frame. m = 224 Z / f = metres across the window. *Example:* Z = 4 m, f = 1,000 px: m = .90 m. A vote is a prediction of ln m. Vote error = vote - ln m.

## Data
| Point | Choice |
|---|---|
| Training frames | `train_c1.load()` on the full list of eight target folders, view 0, role `train`, C1 filter (al < .25, abs(e) < 1), stored frame with long side >= 1,000 px and short side >= 224 px. The script asserts that no gate or stop site is in the list and that no source frame is missing |
| Result | 6,957 frames, 1,043 sites, **five families**: ARKitScenes 1,513 (381 sites), Argoverse 2 1,965 (332), CARLA 1,486 (**6**), Hypersim 870 (175), MetricScenes photos 1,123 (149). PanoInfinigen, TartanAir and MetricScenes video are stored smaller, so they drop out |
| Scored photos | `dev` half, >= 1,000 px: 197 of 330 photos, 79 sites, **seven families**: ZEDD 23, DDAD 50, DIODE 30, RELLIS-3D 30, ETH3D 20, FIORD 20 (2 sites), HAMMER 24 (4 sites). NYUv2, iBims-1 and KITTI are stored smaller |
| Judge half | rows are dropped as the lists are read; no picture, depth or error of it is used |
| Windows | 16 per photo, uniform over the frame, overlap allowed, seed sha256 of `x1:<id>`. No redraw |
| Truth of a window | needs at least 100 pixels with known depth, C1's own minimum for a view. Other windows are neither fitted nor counted in the vote error |

## Two arms
- **Sharp:** the stored pixels.
- **Control:** the whole frame goes through `train_c1.prep` (the scale branch's own 1,200-token shape and resampling) and is enlarged back (cubic). Then the same windows are cut. A window sees 2 to 4 px of outside context through the filter; ignored.
- **DINOv2 ViT-B/14** (`facebook/dinov2-base`, Apache 2.0, not gated, revision pinned), frozen. One window in, 256 patches. Feature = class token + mean patch token, 1,536 numbers.
- **"No position"** = the head is not told where the window lies, how large the photo is, or its focal. DINOv2's own patch positions inside the window stay.
- **Head:** one hidden layer of 256, squared error on ln m. Families equal, sites equal, windows equal. AdamW, rate 3e-4, decay .05, batch 1,024, at most 10,000 steps. Five seeds, votes averaged. No augmentation. Both arms use the same windows, seeds and batches.
- **When to stop:** the text names only `train` sites, so the stop sites stay closed. A tenth of the train sites per family (by hash) picks the step, for each arm by itself.
- The step limit was raised from 3,000 to 10,000 after a rehearsal on 24 frames a family, because several heads were still improving at 3,000. That used train sites only.

## Statistics
- **Spread of vote error** = standard deviation of the vote error round the arm's own mean, over all scored windows with truth. Weights: mean within a site, sites equal in a family, families equal. A constant offset is free, as in Block B.
- **Detail gain** = 100 (1 - spread sharp / spread control). Interval: 2,000 draws of sites within families, same draw for both arms, 95%.
- **Photo vote:** c = median over all 16 windows of [sharp vote - ln(metres across the window by the ensemble's depth and focal)]. This is K4's formula. No truth is used, so windows of sky vote too.
- **Stage 1 rule:** source error = e_ens + c on the 197 photos. Spread at most 1.5 times the ensemble's, correlation at most .3, coverage at least 50%, point values, same weights as above. Coverage counts photos >= 1,000 px (100% by construction). Over the whole dev half it is 60%, so either reading passes.

## Verdict
| Result | Verdict |
|---|---|
| gain >= 10%, interval above 0, all three Stage 1 limits met | PASS |
| gain < 5% | KILL |
| anything else, including a gain >= 10% that fails Stage 1 | NEITHER: not passed, no second try |

`score` refuses to run if its output file exists.

**Reported only, never deciding:** gain within families, numbers per family, spread of a constant vote and of the ensemble, Stage 1 for the control arm, Stage 1 without windows the ensemble puts beyond 80 m, with photos equal, and on Block B's own Stage 1 photos.

---
# Pilot (2026-12-23, no error on the dev half computed)
Slurm jobs 2100861 and 2100895 on one A4500, about half a GPU hour. 2100881 stopped on a bug (too many open files), since fixed. Files: `results/x1/K6/{pilot.json, noise.json, pilot_train.png, pilot_dev.png, selftest_cpu.log}`.

**Self test (made-up photos in the real file formats)**
| World | Wanted | DINOv2, GPU | Stand-in encoder, CPU |
|---|---|---|---|
| Size written in a 2 to 2.6 px grain | PASS | PASS, 40.4% [36.3, 44.2] | PASS, 38.3% |
| Size written in an 8 to 32 px grain | KILL | KILL, -2.2% [-7.7, 3.2] | KILL, -11.1% |
| No size anywhere | KILL | **NEITHER, 5.3% [2.1, 8.4]** | KILL, 1.3% |

- So DINOv2 can see grain at 2 px, and shrinking hides it from the control.
- **The empty world gave a false 5%** with an interval above 0. The interval draws scored sites again; it does not contain the noise of fitting the heads. That world has only 59 train sites. The self test therefore accepts NEITHER there (changed after seeing this result); the marks for the real test are untouched.
- Six more made-up tables check the marks themselves (gain 20% with and without passing Stage 1, 7%, 0%, worse): all as wanted.
- A first made-up world was dropped: with a plain background the control still read the grain through aliasing.

**Noise at the real size** (`noise`: train sites only, a fifth held out as a stand-in for the scored set, 208 sites, 19,297 windows)
| Comparison without a true effect | "Gain" |
|---|---|
| Control against control, other seeds | -0.7% [-1.5, .1] |
| Control against control, each fitted on half of the train sites | -1.4% [-4.2, 1.3] |
| Both arms with the labels of other photos, four times | -.1 to +.2% |

Fitting noise at the real size is about 1%, well under the 5% and 10% marks.

**Windows** (train: 24 photos a family; dev: all 197)
| Family | Share with truth | Control size / stored size | Brightness variance the control loses |
|---|---|---|---|
| ARKitScenes, Hypersim, MetricScenes, Argoverse 2 | 1.00, 1.00, .81, .80 | .55, .55, .59, .54 | .4, 2.1, 1.5, 2.4% |
| CARLA | 1.00 | **.85** | .4% |
| ZEDD, DIODE, ETH3D, FIORD, RELLIS-3D | .99, .93, .99, 1.00, .78 | .59, .55, .59, .55, .59 | .6, 1.9, .9, 1.0, 1.0% |
| DDAD, HAMMER | .93, 1.00 | **.70** | .3, .3% |

- Every photo has at least one window with truth. All 197 dev photos have an ensemble error on file.
- The ensemble puts 20% of the DDAD windows beyond 80 m (sky, distance), 2% or less elsewhere.
- Speed: .049 s a photo, two arms. All features: 6 minutes, done (`x1/K6/run`, 100,751 train windows, 3,152 dev windows). Left to do: `fit` (about 2 minutes), then `score` once.

**Limits to remember when reading the result**
- The step from control to sharp is 1.7 to 1.8 times for most families but only 1.4 for DDAD and HAMMER (wide frames), and 1.2 for CARLA in training. This makes a gain harder to find there.
- FIORD has 2 sites and HAMMER 4, and each family counts one seventh. The interval is rough.
- NYUv2, iBims-1 and KITTI are not tested at all.
- After a rehearsal on 1,773 train windows both arms had about the same error on 10 inner train sites (.76 to .80 sharp, .74 to .78 control; a constant vote 1.69). Far too small to say anything.

---
# Stage 3 (run), written 2026-12-23 11:58 EST, before `fit` and before any score
- The review found no blocking point. `code/x1_detail.py` is run as reviewed (md5 726133003773e53572707a00f166452c). No choice above is changed. K6 is not on the lead's hold list (K1, K2, K3).
- **Amendment 1 (commit 53f5918, report only) is part of the specification.** It was missing here and in the code. It is now built: `code/x1_detail_extra.py inner` (md5 c38bb169b892daa458858b3ce8eee0b6), the reviewer's add-on plus a check that the saved heads give the error that `fit` logged. It reads only C1 train sites. It is run after `fit` and before `score`. The same tenth also picked the training step, so its errors are slightly flattering for both arms.
- **Reading rule, from the amendment:** if sharp pixels help on the held-out train sites (interval above 0) but not on the dev half, the finding is "does not transfer", not "no size information". The marks do not change.
- `x1_detail_extra.py records` runs after `score` on the same saved votes: per-photo and per-window records, the two decisive numbers computed again in separate code, and the gain per family and with each family left out. Report only.
- Both modes were tested on the three made-up DINOv2 worlds. `inner`: 38.0% (size in fine grain), 1.6% (coarse grain), .4% (no size). `records` gave the same gains as `score` in all three.
- **The noise statement above is too kind.** "About 1%" holds for the training families only. The reviewer held out whole families, with no true effect: +.9 and +1.3% for other seeds, +5.2% [2.3, 7.7] and -1.6% [-3.5, .1] for heads fitted on two halves of the train sites. So a gain near 5 or 10% on the dev half says little.
- **Known difference between training and dev pictures** (reviewer): the finest scale holds .15 to .33 of the reference power in Argoverse 2, Hypersim and MetricScenes, but only .02 to .07 in six of the seven dev families. The sharp arm may lose on the dev half for that reason.
- `score` writes to `results/x1/K6/score.json` and to no other name.

**12:01 EST, `fit` done, `score` not yet run.** Slurm job 2101006, 2 minutes 15 seconds. 89,272 windows fitted, 11,479 held out on 105 train sites. Votes md5 bf418db8..., heads md5 094da115....
- **Amendment 1: detail gain on the held-out train sites 2.3% [.6, 4.2].** Spread .351 sharp, .360 control, 1.422 for a constant vote. By family: ARKitScenes -.7 [-2.6, 1.1], Argoverse 2 .4 [-1.6, 2.4], CARLA 2.3 (one site), Hypersim 3.3 [-.8, 6.8], MetricScenes 2.6 [-.4, 5.5].
