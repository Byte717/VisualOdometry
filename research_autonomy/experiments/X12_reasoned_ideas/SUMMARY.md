# What became of the reasoned ideas (X12)
**CLOSED on 2026-12-24 with the owner's yes (D141).** Kept as it was; nothing below is worked on any more. The last part holds what became of DIODE's lens.

2026-12-23, for the owner. Written by one agent, checked by a second (`REVIEW_summary.md`), then shortened by the lead; no number changed.

**In short.** Nothing we tested gave a better depth model, and none of 16 new ideas is likely to. **My advice: close this task.** No depth model was run. We re-used stored predictions on photos that were used many times before: good for rejecting an idea, weak for supporting one.

Numbers are raw, not rescaled with the truth. [a, b] is a 95% range. "Lens" means the focal length.

## What we know now
| Idea | State | Why |
|---|---|---|
| **E12**, steadier depth under zoom | **Failed** in the five forms tested | All five corrections make MoGe-2 ViT-L 2 to 19% *less* steady, and each breaks your 1% limit on plain photos in some data set (calculated). Its lens guess follows a 1.5x zoom by 112% in NYU but 67% in KITTI (measured). One correction cannot suit both |
| **N3**, is the lens guess just pulled towards usual cameras? | **Undecided** for MoGe-2 | The answer depends on DIODE's true lens. For FoundationGeo, a pull towards our mix of cameras does not fit with either lens |
| **E76**, did the retrained model R158 learn size photo by photo? | **Undecided** | Its gain on 24 scenes, about 1.7 points [-0.04, 3.5], is not shown. Cite it neither for nor against |
| **E28**, DIODE's lens | **Open** | The official file says 887 pixels. The one public check says about 1321, on a condition we could not verify. Older runs used 887, newer ones 1321 |
| **E53**, object sizes as training labels | **Park, no GPU** | MAGE reports 10.9% error against 14.7% for its own base, but 54% of that fall comes from retraining alone. Its lead over the best public model is 8.5%; the 24% is over MoGe-2. No code or weights are out |
| **E01**, true lens from the photo file | **Useful input, not a method** | It cuts MoGe-2's size error from .146 to .094 on seven sets. Our average of four models gains nothing from it on ten sets: -2.6% [-14.5, 7.3] |
| **E61, E29**, far rooms | **No open set is big enough** | The largest has 14 places; our rule asks for 70. Middlebury's far-room labels are likely 2.8 times too large (not proven) |
| **E13, E59** | Settled | The +0.405 belongs to DA3, not MoGe-2. The reporting rule is in use |
| **New ideas** | Two of 16 kept | Possible paper findings only: "who wins on the next test set" and "the training error makes near objects too wide" |

**One result matters for the paper.** With the camera known, averaging five models beats MoGe-2 by 10.0% [0.8, 17.4]. Without DIODE it is 5.9% [-5.8, 14.7], so a gain is not shown (calculated).

## Recommendation: close X12
Nothing here deserves more work as a way to better depth: no GPU for E53, no sample photos for E01, no download of DIODE or Middlebury.

**Why not go on with "who wins on the next test set"?** Among seven strong models, a leader by 10% or more won the left-out set in only 43 to 60% of cases, near a coin toss. (With an older model included, 62 to 70%; we had left it out after seeing its numbers.) The next step takes 6 to 8 hours of agent work (estimated) for about 1 chance in 3 of a paper finding (a guess). It gives no better model, and the paper does not need it.

**One small check stays, outside this task: DIODE's lens.**
- **How.** Two photos from one spot, turned by 20 degrees, shift by about 481 pixels if the lens is 1321 and 323 if it is 887. A third case, evenly spaced angles, gives 341 (calculated). It needs no GPU, no download and no true depth.
- **Who.** It is part of the benchmark check of the dataset session, which waits for the two main tests.
- **Odds, all guesses.** A clear answer: 80%. That it is 1321: 50 to 65%. A better model: 0%.
- **What it changes.** Only a clear 1321 lets the 10.0% above stay, and it would still rest on this one data set. If no lens wins clearly, DIODE leaves the paper's known-camera averages and we do not ask for the 2.77 GB. The marks must be fixed before anyone looks.

## Not shown
- That zoom cannot be fixed: only five corrections failed. E45 with a known crop was not tested, and E18 (why a crop hurts) was not run.
- That the undecided ideas are wrong.
- Anything about new photos.

**Not delivered:** a complete list of older numbers that hang on DIODE. It failed its random check again after being made anew (3 of 20 rows wrong, at least 2 missing; one fault is allowed). It stays as a search aid, marked as not passed (`E28_LIST_README.md`). No result above rests on it. The paper's own numbers were counted again without DIODE by a program.

Details: `RESULTS.md`, `LITERATURE.md`, `IDEAS.md` (corrections at the end of each), `FULL_FILE_CHECK.md`, `E28_second_draw.md`, `E28_third_draw.md`.

---
**Added by the lead, 2026-12-24 (D139): DIODE's lens is now known.** The small check named above was run by the dataset session, with the owner's yes, under rules fixed before (`../X15_benchmark_check/`). It used the photos alone: all 607 usable pairs fit 1321 within 5%, none fits 887. The photos give about 1336 in width and 1321 in height.
- **E28, lens:** answered for the photos in MoGe's copy. Still open: depth along the axis or along the ray, and whether the makers' own files show the same views.
- **N3, base model:** by the letter of `SPEC.md` 4.3 a lens counts as settled only if the official source agrees with the check. It does not, so the verdict stays "undecided". The run to read is now the one with 1321, and it says "no disagreement shown". So the change for the reader is small: N3 supports nothing either way.
- **E12 ("Fix B" in RESULTS.md):** it failed with both lens values. Nothing changes.
- **The 10.0% above:** stands on the right lens but for 1% in width, which moves its lower end to between 0.13 and 0.73 with ten seeds together, -0.05 to 0.96 in single seeds, so on the edge (`../../code/x12/last_checks.py`, part A; a first count had allowed a case that cannot happen). It is not shown without ETH3D, iBims-1, DDAD or DIODE, so the paper does not claim it.
- The advice to close X12 stays.
