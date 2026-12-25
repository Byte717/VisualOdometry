# X11, Amendment 1: review of the text and of the code change

2026-12-23, 23:00 to 23:45 EST. Independent reviewer; I wrote neither the amendment nor the code and changed neither. Code digest `23a39b7a60d1a620`, MD5 of the `md5sum *.py` list 0326052e6324e254194382aac2a75885, the same in the repository and in `code/x11_amend` on the cluster. **Made-up images only:** I opened no Fashion-MNIST file and saw no accuracy and no work ratio on it. In `results/x11/stage1/` there is only `quadratic`, which uses no images.

## Verdict

**NOT READY. Two blocking points, both in the text; the exact words that cure them are below.** The first also needs three small changes in `stage1.py`. The rulings A1 to A4 can stand as they are. The code does what the text says, and nothing changed where nothing was ruled. `SPEC.md` and `PLAN.md` are unchanged (sha256 as in D96).

## Blocking

### B1. A5 lets a measure go on that failed its check, but does not bar the word FAILS

A5 gives as its reason that noise "must bar the word FAILS, not end the test". The text does not do this. It leaves only line 4 of section 12, and that line looks only at the **halves** in the final runs. Stage 1c has a second check, the **exact blocks** (does the drawn coupling agree with the true one?), and nobody looks at it again.

- Tried with the delivered code: halves agree perfectly, exact coupling 0 where the drawn one is 1. Both measures go on. In the final the halves would agree again, no measurement counts as left out, and the word can be FAILS, although our own check said that the coupling was measured wrongly. The old rule never allowed that: it dropped the measure.
- The same holds for the speed question in step 9.6 ("FAILS if the halves agreed at every measurement due").
- It contradicts the page the owner approved (`PLAN.md`): "the coupling could not be measured well enough, that is UNCLEAR, not FAILS".
- In Stage 1b such a version can now get the bare word **ABSENT** (tried: halves 0.30 and 0.12, printed "mechanism ABSENT" with no remark on that line). Before A5 it got no word at all. The owner would read this just when he is asked about up to 23 hours.

**Words that cure it.** In A5, after "Otherwise Stage 1b runs, and Stage 2 waits for the owner's yes.":

> "A version that goes on under this rule can end as WORKS or UNCLEAR, never as FAILS, neither on grouping nor on speed, whatever the halves do later: in step 9.6 and in section 12 its measurements count as left out under Stage 1c. If it gets the word ABSENT in Stage 1b, this stands directly after it: 'We could not measure the coupling well enough.' If the owner says no, the old sentence holds (UNCLEAR)."

In the same point: "but hardly with FAILS" becomes "but not with FAILS"; under Cost, "that can hardly end in FAILS" becomes "that cannot end in FAILS". The condition of the new sentence becomes:

> "If the numbers meet the FAILS rule, but the halves did not agree, or a measurement was left out, or the version went on under this rule: ..."

**Code** (`stage1.py`), tried in my own copy; `words`, `rounds`, `idle`, `broken` and `alike` pass with it:
1. `measure_verdict`: "but hardly with FAILS" -> "but not with FAILS".
2. `mechanism`: hand on `'proven'` beside `'times'` and `'until'`.
3. `mechanism_verdict`: after ABSENT, if `final[kind]` is not proven, add ". We could not measure the coupling well enough."

One made-up case for number 3 belongs into `words`, and one planted fault into `faults.py`.

### B2. A3 says the floor favours coupling groups "a little". At the real width the effect is several times larger, and it goes both ways

The writer measured at width 256. I took his rows (mine agree to the last digit) and repeated the test at the **real width**. CP - R1 after one round at H 32, in % of the progress of random groups with exact steps; 12 seeds; 95% limits:

| Images | floor | exact steps | floor less exact | seeds above 0 |
|---|---:|---:|---:|---:|
| `many` | +8.5 (+3.7 to +13.2) | -5.4 (-9.3 to -1.5) | **+13.9 (+9.0 to +18.8)** | 12 of 12 |
| `blob5` | -14.7 (-24.9 to -4.5) | -6.8 (-12.7 to -0.8) | -7.9 (-16.8 to +1.0) | 2 of 12 |

I saw 5 and 6 seeds first and then added 7 and 6 to reach the writer's 12. The later seeds alone say the same: +11.7 (+3.5 to +19.8) and -13.7 (-31.8 to +4.5).

This is blocking because the amendment orders that "the report puts these numbers beside the word" if a cut version wins. They would be too small.

**It is no reason to change the ruling.**
- It is mostly the cut step itself, not the floor: the third adviser's cure gives nearly the same at the real width (`many`, 5 seeds: +17.4 against +16.9 for the floor).
- The marks have a guard: random groups in **their own best version**, exact steps included, must be beaten too (R1b). The amendment should say so.
- The lead should also know what the text leaves out. At width 256 and H 32 the third adviser's cure is nearer to exact steps: +1.1 (-0.7 to +3.0) where the floor has +2.6 (+0.9 to +4.2), mean of three kinds; random groups keep 99, 93 and 87% of the progress with it, 95, 84 and 77% with the floor. At the real width I see no such advantage (5 and 6 seeds). I would keep the floor: it is published in this form, it is simpler, and all three advisers accept it.

**Words that cure it.** Replace the point "Does it favour coupling groups?" by:

> "**Does it favour coupling groups?** By form no: one step for all arms. In effect the cut step with this floor does move the gap CP - R1, in both directions. Measured on made-up images after the choice was made, and it did not change it: one round from the same start, 12 seeds, in % of the progress of random groups with exact steps, 95% limits. Floor less exact steps at H 32: at the real width **+13.9 (+9.0 to +18.8) on one kind of images and -7.9 (-16.8 to +1.0) on another**; at width 256 +0.1, +3.4 and +4.2 on three kinds. At H 8, width 256: +3.1 (-1.8 to +8.0); against the formula as written +2.0 (+0.9 to +3.1). At H 128, width 256, CP is 0.3 to 6.6 points behind R1. The third adviser's form is nearer to exact steps at width 256 (H 32: +1.1 in place of +2.6), but not at the real width, so this comes mostly from the cut step and not from the floor. What guards the word is SPEC 6 and 12: random groups in their own best version, exact steps included, must be beaten too (R1b). If a cut version wins, the report puts these numbers beside the word, and with them the ratio random / coupling in V1 from the development seeds."

## The five rulings

| | Holds whatever the result? | Makes success easier? | Arms alike? | Code = text? |
|---|---|---|---|---|
| **A1** RI in 1b | yes | no; it can only weaken PRESENT | yes | yes |
| **A2** 95% check at 4 times | yes; one size decides, no second try | no mark; the check gets easier when only the plain size misses, harder in the opposite case | yes | yes, 20,000 random cases |
| **A3** floor | yes | no mark; long rounds become usable for all arms with cut steps | by form yes; in effect see B2 | yes |
| **A4** RI after a win | yes | no | yes; RI pays what CP pays | engine yes; the start after a win is not built yet, as the notes say |
| **A5** 1c does not end the test alone | **not yet, B1** | no mark. WORKS becomes possible where the test would have stopped; the marks guard it | yes | yes, 40,000 random cases, but the text has the gap B1 |

All "Old" passages agree with `SPEC.md`. By its abstract, the paper cited for A3 (Asi and Duchi 2019) says what the amendment says.

## What I tested, with code of my own

| Test | Result |
|---|---|
| **The cut step written anew from the words**, one image at a time; 1 and 4 classifiers; groups of unequal size; 0 to 12 of 30 images stopped | same gradient as `local.py` within 1.4e-15; same as finite differences of the loss within 1.3e-9; every stopped image counted right |
| **Old numbers, whole runs:** 40 runs (all arms but RI; V1 to V3), 32 and 64 bits. The ruled lines and the 64-bit repair taken out again | 40 of 40 equal to the old code **to the last bit**, both times. With the new code only the arms with cut steps differ; V1, LY, OR, DP and LS are equal to the last bit |
| **Old numbers, Stage 1:** the six parts on the tiny net | 64,051 numbers, none different with the ruled lines taken out; with the new code only rows with cut steps differ |
| **Rules of A2 and A5 written anew** | no case with another answer |
| **Damaged nets:** 720 runs, 15 arm and version pairs, 48 kinds of damage, 32 bits | no crash; every run that ended early counts as missed |
| **Seconds of a whole round,** A4500, H 8 / 32 / 128 | old 63 / 232 / 843 ms, new 66 / 243 / 881 ms: +4.4, +5.1, +4.5% |
| Delivered checks on my copy | `checks.py`, `reference.py` and `stage1_test.py` all pass; of the 82 planted faults I ran the 43 that belong to the changed parts, all noticed; for the other 39 I read the writer's logs |

## Minor

1. **A single round of Stage 1b that breaks down stops the program.** The notes say the word is then "not resolved". That is not so: the error is not caught, and a restart would meet it again, so `mechanism` could never finish. With the floor I do not expect it, but a rule made after it happened would come after real numbers. Best done together with B1. Words for A3: *"In a single round of Stage 1b a breakdown gives no number for that arm, save point and H. An H at which random groups have no number cannot be the H that decides; if coupling groups have none there, the word is 'not resolved'."* Code: catch `BrokenDown` around `t.lead()` in `rounds.one_round`, and `math.isfinite` in `stage1.limits`; tried, works. The planted check has the same hole if its own run breaks down.
2. **"The groups show up again" can be silent units alone.** Even coupling with a quarter of the units silent gives 0.27 to 0.33 on the other half, above the limit 0.1, and nothing (-0.01) without what groups of unequal strength give. So the owner should hear that number too. Add to A5, after "on the other half": *"and how much of it is left without what comes from groups of unequal strength (Stage 1b prints it)"*.
3. **A4 adds 20 runs that the owner has not heard of;** stop rule (e) allows nothing beyond the file without him. Last sentence of the page: *"The owner reads about A1, A3, A4 and A5 in plain words in the report after Stage 1."* That is long before A4 can run.
4. **Costs.** My GPU time was 0.257 hours; the sum is 1.486. In A4: *"+ 0.9 already spent on the advice, this change and its review = 39.4 of 40"*. The 38 rest on 150 seconds a run; an ordinary run of 10,000 u took 44. In A3, "about 4.5% longer; H 128 not timed" becomes *"4 to 5% longer at H 8, 32 and 128"*.
5. A1: say *"at the same H"* after "beside the word".
6. A breakdown ends runs with measured coupling more often: in my damaged nets 78 of 144 CP runs and 39 of 144 R1 runs. That can only hurt coupling groups. Report the number per arm beside a FAILS.

## Not tested

- Anything on the real images. Four GPUs. A finished `gain` or `mechanism` at the real width.
- The effect of B2 on whole runs: a single round is not the work to the target.
- The third adviser's cure at the real width beyond 5 and 6 seeds.
- What does not exist yet: Stages 2 to 5, so also the sentences for the final word.

## After the repair

B1 changes `stage1.py`, so there is a new digest: run `checks.py all`, `reference.py all`, `stage1_test.py all` and `faults.py` once more (CPU, about 20 minutes), then commit. B2 needs no code. With the words above taken over I have no further objection.

Scripts, rows and logs: `/common/users/$USER/vo/code/x11_amendreview/` and `/common/users/$USER/vo/results/x11/amend_review/` (may be deleted). GPU jobs 2104496, 2104502, 2104506, 2104509, 2104510 are in `GPU_HOURS.md`.
