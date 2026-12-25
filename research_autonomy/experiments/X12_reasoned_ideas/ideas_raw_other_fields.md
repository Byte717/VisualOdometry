# Raw ideas, angle: other fields (X12, Stage C), 2026-12-23

STATUS: finished. My numbers have not been recomputed by a second agent. All photos are exposed: good for rejecting, weak for supporting.
"Measured here" = my small sums on stored results. "Reported" = in a paper. "Guess" = mine. No model was run, nothing downloaded or installed.

## Answer
**No field I went through gives a new length for an ordinary photo, so I found no idea that makes a better model.** Two MEASURING rules from other fields are unused in monocular depth. The first gives a clear finding on records we already have. The second is weak.

---

## Idea 1. Read the test sets like medical trials: who wins on the NEXT set?

**Claim.** The average over the usual seven test sets hardly tells which metric depth model will be better on a new set, even where today's test calls the difference decided.

**The rule borrowed.** Medicine treats each trial as one draw from many possible trials. It reports a *prediction interval*: the range to expect in the next trial. Depth papers average over sets and stop there.

**Worked number.** MetricAnything has 19% less size error than MoGe-2 over the seven sets (ln ratio .21). But that ratio changes from set to set by .39 (standard deviation). So MoGe-2 should still win on about 3 of 10 new sets.

### Measured here, part 1: seven sets
Public per-photo results of [2611.20518](https://arxiv.org/abs/2611.20518): 8 large models, 28 pairs, 4,325 photos, 372 places, locked ETH3D scenes left out. Size error = |ln(predicted / true)|, places equal in a set. No marks were fixed first, so this part is a description.

| | Size error, no camera | Size error, true camera | AbsRel, no camera | AbsRel, true camera |
|---|---:|---:|---:|---:|
| Pairs decided if only these seven sets count | 20 | 19 | 23 | 18 |
| **Pairs decided for a new set (95%)** | **0** | **0** | **0** | **0** |
| Same winner on all seven sets | 5 | 1 | 7 | 0 |
| Spread between sets of ln(error ratio), middle pair | .44 | .31 | .36 | .31 |
| Best of six sets is also best on the seventh | 1 of 7 | 3 of 7 | 0 of 7 | 0 of 7 |

- The camera does not explain it: the spread stays .31 with the true camera. One offset per model and set does not explain it either: with every offset removed the spread is still .35 without and .34 with the camera.
- A second route, from the summaries in `experiments/R1/r10_dimed.json`, gives the same picture (.45 and 0 of 28).

### Measured here, part 2: three later sets, mark written first
ZEDD, RELLIS-3D, FIORD (`experiments/R2/gate1_records/`), MoGe-2 and the four members, 10 pairs x 3 sets. Mark, written before I looked: KILL at 27 or more wins of 30 for the seven-set winner, supported at 23 or fewer.

| | The seven-set winner wins |
|---|---:|
| No camera (this one had the mark) | **16 of 30** |
| True camera | 12 of 30 |
| No camera, only the 7 pairs called decided on the seven sets | 12 of 21 |

So the claim survived. The 30 comparisons are not independent (5 models, 3 sets; FIORD has 4 places).

### What it changes for us
- **Wording.** "Better in general" needs sets, not photos. At the middle spread (.44) a 5% gain takes about 580 sets (80% power), 10% about 140, 20% about 31. No one has that many.
- **Compare near relatives.** MoGe-2 against MoGe-3 has a spread of only .07, so 5% takes about 13 sets. A small gain can be shown for a changed MoGe-2 against MoGe-2, not against a stranger.
- **Why averaging is useful.** Nobody can pick the best model in advance. Loss against the best single model of each set, ten sets, no camera:

| | Mean loss | Worst set | Mean loss, three later sets only |
|---|---:|---:|---:|
| **Average of four** | **8%** | 28% | 16% |
| FoundationGeo | 29% | 108% | 20% |
| MetricAnything | 29% | 75% | 40% |
| UniK3D | 33% | 96% | 25% |
| MoGe-2 | 64% | 271% | 54% |
| UniDepthV2 | 66% | 129% | 74% |

  Caution: the four were chosen with the seven sets in view. On the three later sets the lead over FoundationGeo is small.

**Nearest published work.**
- [2611.20518](https://arxiv.org/abs/2611.20518) (abstract read): averages hide failures; the top order cannot be resolved once shared failures are removed. Nothing in the abstract about a new set.
- BenchDepth, [2507.15321](https://arxiv.org/abs/2507.15321) (page read through the fetch tool): ranks depth models on five tasks, no spread between sets.
- [1806.02051](https://arxiv.org/abs/1806.02051): rankings of medical image contests are not robust. [1609.08905](https://arxiv.org/abs/1609.08905): a model over many data sets for comparing two classifiers. So the *method* is known; its use on metric depth was not found in four searches (weak evidence).
- The rule itself: [BMJ Open 2016, e010247](https://pmc.ncbi.nlm.nih.gov/articles/PMC4947751): 72% of 479 significant medical reviews with differing trials had a prediction interval that includes no effect.

**Nearest ideas here.**
- `other-fields-2` (round 3) wanted such an interval as a gate for a trained corrector. Never run. Here nothing is trained.
- `contrarian-3`: "scores rest on about seven cameras", inconclusive. It was about the camera; the effect here stays with the true camera.
- `ideas_raw_measure.md`, idea 2, counts PLACES in the same seven sets. With endless places the new-set question would stay open. Merge the two if one is kept.

**Cheapest test that can still kill it.** Two steps passed (above). Next: published tables. Take every paper table with two or more of the eight models, use only ratios inside one table, reach 20 or more sets. **KILL** if, for pairs whose averages differ by 10% or more, the winner on the other sets wins the left-out set in 80% or more of cases (on our three later sets: 14 of 24, 58%). *About 6 to 8 hours of one agent, no GPU, no download of data.* Trap: some models trained on some sets; note this per table.

**Honest odds [guess].** The finding holds on 20 sets: 65%. A paper on this alone: 8 to 10%. A useful table in a larger paper: 50%. A better model from it: under 1%.

**At best.** A short, checkable warning to the field, a rule for how many sets a claim needs, and the strongest reason for averaging models: it is the safe choice when the best model cannot be known.

---

## Idea 2. Sharper is not truer: how fine is a depth map correct?

**Claim.** Extra sharpness in depth maps is partly detail that does not match the laser, and a ring correlation shows this where edge scores do not.

**The rule borrowed.** Electron microscopy and map making compare two maps separately for each size of detail and ask at which size they stop agreeing. In one study of height maps of New York two global maps stop agreeing with the laser below about 3 km and 1 km ([study](https://core.ac.uk/download/161451784.pdf), search summary only).

**Measured here** (MoGe-2 ViT-L maps stored by session S7, ARKitScenes, 139 photos, 92 scenes, laser truth, 384 px long side; logarithm of depth, best flat plane removed; 1,728 against 3,600 tokens):

| Size of detail | Agreement with laser, 1,728 tokens | Change with 3,600 | Strength of detail, 3,600 / 1,728 | Squared error, 3,600 / 1,728 |
|---|---:|---:|---:|---:|
| 64 px | .987 | -.000 [-.001, .001] | 1.03 | .98 [.87, 1.11] |
| 21 px | .938 | -.004 [-.008, -.001] | 1.02 | 1.07 [1.01, 1.11] |
| 6 px | .718 | -.012 [-.023, .000] | 1.03 | 1.07 [1.02, 1.14] |
| 2.4 px | .655 | -.062 [-.086, -.026] | 1.09 | 1.21 [1.12, 1.26] |

- More tokens make detail stronger and *less* like the laser.
- **Not excluded:** our stored maps were shrunk without smoothing (`antialias=False`, `v2.py` line 207), and the 3,600-token map was shrunk more. That alone could cause the finest row. Laser and photo may also be shifted by a pixel or so. ARKitScenes is training data of MoGe-2.

**Two parts of the idea are already dead (measured here).**
1. *Repair by detail size.* One fixed gain per detail size, fitted on half the scenes, makes the shape error 1 to 2% worse on the other half. The shape needs no such correction.
2. *Score without truth.* The two token counts agree with each other at .96 or more on every detail size, while the laser agrees at only .63 to .72 on the finest ones. Self-agreement says nothing about being right.

**Nearest published work.** [2510.19814](https://arxiv.org/abs/2510.19814) (abstract read): standard depth scores hardly notice bumpy surfaces; it proposes a normal-based score. DCDepth, [2410.14980](https://arxiv.org/abs/2410.14980): predicts depth by frequency, it is a method and not a yardstick. No ring correlation of depth maps found in three searches (weak evidence).

**Nearest ideas here.** E24 and E66 (more tokens raise the edge score, raw error gets worse) and E37 (edge repair). Those tried to gain; this only measures. It would explain them.

**Kill test.** Decode the same photos again at full size with smoothing, about 1 GPU hour, **needs the owner's yes**. KILL if the squared error at the finest details no longer rises by 5% or more with 3,600 tokens. Then two sharp models (Depth Pro, MoGe-2) on fine synthetic truth. KILL if the ring correlation orders them exactly like the edge score.

**Honest odds [guess].** The token effect survives smoothing: 35%. A finding worth a paper: 3 to 4%. **At best:** a yardstick for edges that cannot be won by inventing detail.

---

## Looked at and dropped
| Field and principle | Why not |
|---|---|
| Human vision, cue conflict (how much each cue weighs in the model's metre) | Taken in part: [2611.17903](https://arxiv.org/abs/2611.17903) on apparent size, [1905.07005](https://arxiv.org/abs/1905.07005) on driving, K2 here on objects. The rest needs model runs and explains rather than improves |
| Astronomy, standard candle (a lamp of known output, light level from the file) | about .3 spread in ln distance [guess] against .12 to .15 for models; needs exposure data; the flash form was killed (X2.17) |
| Astronomy, grain below pixel size gives distance | same as texture spectra (PMCN) and K6, both dead |
| Astronomy, compare with a similar object of known distance; weather, similar past days | corrections do not carry to new sets: slope .11 against .48 at home (C1), S9 |
| Astronomy, register pictures before stacking them | for averaged depth maps a per-pixel middle value already keeps steps sharp; covered by the edge and doubt angles |
| Chemistry, known additions to the sample | X1.8, killed on paper |
| Archaeology, a hidden unit of length (sizes in steps of 100 or 600 mm) | needs lengths good to about 3%; model shapes are off by about 4%; same family as X2.11 and K18 |
| Surveying, one product as tie point between photos | `distillation-3`, buyers' photos (X10) |
| Oceanography, error of three instruments without truth | truth-free weights, killed in round 3; model errors move together |
| Medicine, iris of 11.7 mm, body parts | people as rulers (E54); hardly any faces in the test sets |
| Medicine, one fixed enlargement factor instead of a marker | that is "MoGe-2 plus one constant", already measured (K42) |
| Weather, a slightly misplaced step is punished twice, so blur wins | a real effect, but edge repair never moved the raw error here (E37) |
| Forensics, crop and resize traces in the file | only helps a recorded lens (E01), not RGB alone |
| Old painting, tiles and horizon | right-angle focal and shape-only size, both killed in round 3 |

## Limits
- Scripts: `/private/tmp/claude-501/s/926784174036/scratchpad/of_meta.py`, `of_gate.py`, `of_regret.py`, `of_frc2.py`. They are temporary; copy them if the idea is kept.
- The extracted copy of the public per-photo results was emptied by something else while I worked. Part 1 can be repeated after unpacking it again.
- DDAD places are blocks of 20 photos and NYUv2 places blocks of 8 ids: my stand-ins. The new-set numbers hardly depend on them.
- Seven sets are few, so each prediction interval is wide. "0 of 28" means "not decided", not "equal". The outside check is the stronger part.
- The shared Python environment of AGENTS.md is not on this Mac. Idea 1 ran in plain Python. Idea 2 used an environment of another folder, read only.
- A few of my searches named authors of published papers. No private name was sent.
- **A slip of mine:** two text searches over the whole folder also went through `experiments/X6_claim1`, which was off limits. One line of a ruling there showed up; it makes a similar point for one constant. I opened nothing else there, changed nothing, and none of my numbers comes from it.
