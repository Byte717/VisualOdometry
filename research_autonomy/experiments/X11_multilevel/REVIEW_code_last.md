# X11 code, second look: was B1 repaired, and did the repair break anything?

2026-12-23. Independent reviewer; I wrote none of the code and changed none of it. Code digest `0107de0ab1de166e`, MD5 of the `md5sum *.py` list d9a2da9d9676a6baa508776c498c2a51, the same in the repository and on the cluster. SPEC.md and PLAN.md are unchanged (sha256 as in D96). Made-up images only: I opened no Fashion-MNIST file and saw no accuracy and no work ratio on it.

## Verdict

**B1 is repaired in the code, as the first reviewer asked. I found nothing that the repair broke. No blocking point is left: the code is ready to be committed.**

One condition stays, and it is the lead's: **`mechanism` may not run before the dated amendment about the arm RI is written.** Better write it before `planted` (see "Before the real runs").

## B1

| Asked for | Found |
|---|---|
| 1. `grouping.same_idle` | There, word for word. By enumeration: all 360 possible arrangements come up, equally often (p = 0.41); no idle unit moves; group sizes stay |
| 2. `rounds.py`: 2 draws, random numbers of their own, RI not in `between`, idle units per group | There. All other arms keep every number (next section) |
| 3. `stage1.py`: RI - R1 beside the word | There, with limits, and CP - RI too. Marked "no mark" |
| 4. RI in the made-up rows of the test | There, with a test of its own (`idle`). Three planted faults in RI and one in the number "without strength" are noticed |

**The word cannot be moved by RI.** I put garbage into all RI rows: every other number and all words stayed the same. The rule for PRESENT, ABSENT and "not resolved" has not changed.

**The new arm shows what B1 is about.** The toy of the first reviewer, run through the delivered code: width 64, a quarter of the units silenced by hand, 10 seeds, one-sided 95% limits.

| | CP - R1 | RI - R1 (not coupling) | CP - RI |
|---|---|---|---|
| exact steps, H 32 | +0.165 [0.097, 0.232] | **+0.091 [0.046, 0.136]** | +0.073 [0.030, 0.117] |
| exact steps, H 8 | +0.061 [0.033, 0.089] | +0.019 [-0.009, 0.046] | +0.042 [0.017, 0.067] |
| cut steps, block coupling, H 8 | +0.074 [0.039, 0.109] | +0.007 [-0.017, 0.032] | +0.067 [0.045, 0.088] |

So B1 was real: at H 32 random partners alone meet both number limits of PRESENT. The printed lines now say so. With no unit silenced, RI - R1 is not clearly different from 0 anywhere, but the limits are wide.

At the real width on a GPU (made-up images, 628 to 1,501 idle units): no idle unit moved, always 392 units per layer and group, and the partners in RI are at chance level (extra share beyond strength 0.00, against 0.48 to 0.74 in CP).

## Did the repair break anything?

- **Old against new, full precision.** I ran all six parts with the version both reviewers read (`60a90a636c7853ca`) and with the delivered one, tiny net. 39,655 numbers are the same to the last digit (times and texts left out). Two differ on purpose: `beyond_strength` in the summary is now counted on the other half, as the clumpiness is (written in the notes).
- **The summary of `mechanism` recomputed** from its rows with code of my own: 348 numbers, largest gap 4e-16; the same words and the same H.
- `cost`, `coupling`, `data`, `local`, `net`, `planted` and `team` are byte for byte the reviewed files. In `engine.py` one number is added to the log.
- **Two jobs of one part**, two real processes on the shared disk, 12 tries: the new code stopped the second job every time and no row was lost or doubled. The old code doubled rows in all 12 tries. 1,500 quick rows by one job: never refused without a reason.
- **After an interruption on the GPU** the same groups come back: 168 of 168 label lists.

## Blocking

None.

## Before the real runs (for the lead)

1. **Decide everything that needs a code change before `planted`.** From there on `gain` accepts only a target, and `mechanism` only a judgement, made with the very same code. A later change means running `planted` or `measure` again.
2. **The 95% rule of `planted` needs a ruling first.** With the delivered code, real width, made-up images, the check **failed**: block coupling at 2% put 94.40% right (limit 95%); with 4 times more draws 96.48%. The other three were 98.5% to 99.2%. After such a miss the part goes on only with changed code, which uses one of the two repairs although nothing in the code is wrong; and switching `MORE_DRAWS_DECIDE` on only after a miss would be a rule changed after the result.
3. **`measure` may end the test.** On the same images it said STOP: both measures failed from 1,000 steps on, also at 4 times the size. How Fashion-MNIST behaves is unknown.
4. **The cut step can run away in long rounds. I confirm it, and it is the formula of SPEC 5.4, not the code.** I wrote that step anew from the text. One random group trained alone, loss of the whole net on held-out images (0.05 to 0.12 before), three seeds:

| H | cut step | cut step without its linear term | exact gradients, same batches |
|---:|---|---|---|
| 8 | 0.12, 0.14, 0.17 | 0.12, 0.12, 0.05 | 0.12, 0.12, 0.06 |
| 32 | 0.20, 0.62, 16.2 | 0.12, 0.12, 0.05 | 0.12, 0.13, 0.05 |
| 128 | 0.54, 21.2, 3,370 | 0.12, 0.12, 0.06 | 0.12, 0.13, 0.07 |

   (Seeds 1 and 2: width 256; seed 3: width 512.) The linear term has no lower bound. The second column is a diagnosis, not a proposal. This concerns V2 and V3, in CP, R1, R2 and AN alike; layer groups do not have that term. A cure would be a new method, so the lead should decide before any real number is seen.

## Minor

1. **PRESENT can still come out with no coupling at work;** only the line beside it tells. That is what was ordered. I suggest one more sentence in the amendment: "If the lower limit of e(CP) - e(RI) is not above 0, the report says next to PRESENT that the gain may come from where the silent units sit."
2. RI copies the place of units with no signal at all, not of weak ones (the repairer says so). CP - RI can still hold a little of the same effect.
3. The final word (R1, R1b, R2) has the same gap as B1. Still open, to be decided before the first freeze.
4. An infinite loss in one round, even in an RI round, would crash the last step of `mechanism` (`limits` in `stage1.py`; the rows are safe). I do not expect it: by my estimate Adam's steps are too small to overflow 32 bits in 128 steps, and the largest loss seen was 1.4 million. If the file is opened anyway: `not math.isfinite(v)` in place of `math.isnan(v)`.

## What I ran

| Run | Result |
|---|---|
| `checks.py all`, `reference.py all`, `stage1_test.py all` (cluster, CPU) | all pass; every number as in the repairer's logs |
| `faults.py` | 59 of 59 noticed |
| Old against new, own summary, garbage in RI, toy of B1, enumeration, two jobs, own cut step | above |
| GPU job 2104352 x11_lastreview, A4500, real width, made-up images, 519 s | no crash. `shuffled` whole (pass, 91 s), `planted` whole (111 s, point 2), `measure` whole (123 s, point 3), `mechanism` 2 of 65 items with an interruption, `gain` 9 of 84 runs (about 15 s each) |

**The ledger row is not written yet.** My order was to edit nothing but this file. Please add to `GPU_HOURS.md`:

`| 12-23, 20:49 | 2104352 x11_lastreview | second look: shuffled, planted, measure, two starts of mechanism and 9 runs of gain with the delivered code at the real width, made-up images | 1 x 0.144 | 0.537 |`

Scripts, rows and logs: `/common/users/$USER/vo/results/x11/review_last/` (2.3 MB; may be deleted).

## Not tested

- Anything on the real images, also the loader on the real files.
- Four GPUs (NCCL); GPU types other than the A4500.
- `mechanism` to its end at the real width (the repairer ran 7 of 65 items, I ran 2; its summary ran only on the tiny net), and most of `gain`.
- Two jobs of one part on two different machines.
- The toy of B1 has silent units made by hand. How much of a gain on Fashion-MNIST RI will explain is unknown.
