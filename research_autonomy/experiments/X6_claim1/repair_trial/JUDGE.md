# The judge's ruling on the repair trial
2026-12-24, one judge, who wrote none of the three studies; nobody has reviewed my checks. Opened: committed files, made-up data, stored results and files of the open scenes. No depth model run, no existing file changed.
**[M]** measured by me, **[Q]** quoted, **[E]** estimated, **[G]** guessed. Sizes are ln depth. "Rest" = parts (a), (b), (c) after a perfect repair.

## 1. Ruling
| | Ruling | How often a perfect repair passes the .025 rule [M] |
|---|---|---|
| Foot | **NO-GO** | about .08; .01 with the mended reading of part (b) |
| Trucks | **NO-GO** | .20 with the height left open; .05 with the height the procedure would really put in; 0 if every place has the fault |
| **The trial** | **NO-GO** | both sets must pass: **about 1.5% (0.1 to 8%)** |

The measuring is not the problem. The gate is: the faults are as large as the whole error the plan allows.

**The one honest chance that the trial ends in a run:** under 1% (0 to 4%) [G]. The owner was told about 1 in 10.

## 2. The deciding numbers, recomputed
I wrote the plan's two bounds anew from its words. The tables of `gate.py` came out the same within .08, mostly .03 [M].

Chance of a run on both sets with a perfect repair [M, 1,200 to 1,500 worlds, two seeds; the unknowns are drawn at random]:

| Assumption | Words as they bind | Easing 1 alone | Easing 2 alone | Both easings |
|---|---|---|---|---|
| **Middle case** | **.015** | .03 | .02 | .74 |
| Part (b) mended | .001 | .003 | .001 | .32 |
| Part (b) as coded today (known to be wrong) | .07 | .11 | .10 | 1.00 |
| Fault in all places | .004 | .01 | .006 | .75 |
| Share of places quite unknown | .08 | .10 | .10 | .76 |
| Truck height 5.1 cm, as paint reads it | .005 | .008 | .007 | .75 |

Easing 1: only the uncertainty of the repair enters tau. Easing 2: .025 is asked of the repaired truth only.

## 3. Condition 3
**The words stand, for both sets:** the full size of the repair is one more part under the root, in tau_total and in tau_place. This is the mildest literal form.
- **Trucks: a sceptical reader would insist on it.** Nothing independent confirms the height. Part (b) and the readers miss it, the two ways of measuring differ by 1.5 cm, and one picture contradicts it.
- **Foot: a sceptical reader could accept the uncertainty instead,** because the laser outlines are a separate check. But then what the marks really let through, about .010 to .015 [E], not the .007 of `gate.md`. That is **easier** than the words.
- **Makers' truth:** it carries marks, so .025 holds for it too. The plan has no words for two truths; I take the stricter reading.

**A run needs both easings.** One alone gives .02 to .03. Only the owner may allow them, and his text of today excludes "skipping or weakening any other check". I advise against asking: they would be chosen because the strict form blocks the run. Even with both, I guess 5% (1 to 15) for a run [G], because marks and readers must still pass.

## 4. Errors found
1. **Gate, foot:** the size .031 comes from one walk where half of the cells lie under 1 m. In made-up rooms, halls, corridors, streets and squares I get .012 to .030 [M]; `size.md` had said so. "Never, if all have it" is too strong: mostly indoors up to about .7 at a rest of .012 and .35 at .015; 0 at .021. The verdict holds, for a weaker reason.
2. **Gate, foot:** the main row uses a rest of .012, from the reading of (b) known to be wrong. Mended it is .021, and then even a set without any fault runs in only .23 [M].
3. **Gate and trucks do not fit together.** The gate counts 4.4 cm. The procedure puts in what paint reads: 5.0 to 5.9 left, 4.3 to 5.5 right (my runs, B and C, two halves of the key frames). At 5.1 cm everywhere the run is allowed in **.00**, not .20 [M].
4. **Gate:** "about 10% if eased" holds only if the trucks keep the full size. With both easings it is .31 to 1.00.
5. **Gate left out the cutting of bands.** I tried it: it mostly lowers the chance and opens no shut gate [M].
6. **Trucks:** "height beats squeeze in 74 of 95" is right only with the tilt held. With a free tilt it is 41 of 95 [M]. So the cause is not surely a height. For the truth this matters little (.004) [Q].
7. **Trucks, mark 6 was widened from 2.5 to 3 cm to reach .95.** The rules forbid that. It goes back to 2.5.
8. 30 of the 31 ruler groups on foot are also scored groups (other scenes, same hour). The owner page does not say so.

Confirmed: 97 of 104 groups repaired; 29 map cells without scored scenes.

## 5. The marks
| Mark | Limit | Right repair passes | Wrong one is caught |
|---|---|---|---|
| tau_total, both truths | .025 | foot .08 (.01 to .20), trucks .20 (.05 to .57) [M] | half left in: if (b) sees it; on foot also by the size [Q] |
| Foot M1, groups agree | 15 / 40 / 15 mm | .99 if the shift varies by 3 mm, .52 at 5, 0 at 8 [M] | one group 30 mm off: sideways or ahead 1.00, down .04 to .19 [M]; a fault common to all: never |
| Foot M2 and M3, laser outlines | 2/3 of 20 photos; .94 | .97 to .99, also on photos not used for the shift [M] | wrong sign 1.00; 30 mm off sideways or ahead .90, up or down .67 [M] |
| Trucks 1 to 5 | `trucks.md` | about .93 together [E] | none: they test the ruler |
| Trucks 6, two photos against paint | 2.5 cm; above 1.5 cm | .92 to 1.00 [Q] | no height fault over .99; true height 2.5 cm .07 to .88 [Q] |
| Readers | 10 of 24; 4 of 12 | .96 and .88 at 20% false "wrong" [M] | fault everywhere over .95; one bad scanner of eight .01 to .12 [M]; truck height never |

**Foot has marks that tell right from wrong. Trucks have one that tells a height from none, but none that tells the right height from a wrong one.**

All marks together if the repair is right: about .7 without tau (.2 to .8) [M, from their rates]; **with tau about 1%**.

## 6. What the owner has not allowed
1. **Other key frames of scored truck scenes,** needed for the time per scene. 30 of 75 places have no unscored scene in their recording.
2. **Seven scored groups left unrepaired,** among them all three of the only scanner on which the fault was seen. Dropping them breaks the limit of 5.
3. **Either easing of section 3.**
4. **Mending part (b):** neither a crash nor a wrong assumption about files, so section 5 of the plan does not cover it. It is stricter.

Within what he allowed: about 10 GB in all [Q].

## 7. For the owner, and for the paper
**Shortest true reason:** the errors in the makers' data are about as large as the total error we allow, and our rules count a repair at its full size. So even a perfect repair would let the test run in about 1 or 2 of 100 cases.

**The paper may say:** "We planned a test at new places and did not run it. On the few scenes we had opened, the published laser depth did not lie on the photos: the camera place was about 6 cm off in one walking scene, and the laser lay about 4 to 5 cm too low on trucks. We designed a repair of our own and did not carry it out: in made-up trials our own error limit would have allowed the test in only about 1 to 2% of cases, even with a perfect repair. No depth model has seen the two sets."

**It may not say:** that a repair was tried and failed; that the claim would have held or fallen; how many scenes are affected; that the truck fault is surely a height.

A documented correction by the makers would let the test go on under its old rules.

## 8. Weak points of this ruling
- My made-up places are boxes. The .015 rests on guesses: how many places are affected ("all" with .5 on foot, .8 on trucks), what kinds of places there are, and a rest from one walk and three truck scenes. Two favourable corners give .07 to .08, over the 5% line; one of them uses the reading known to be wrong.
- Not checked: time marks, falsified heights, mark 7, the car roof in 23160c4b, the made-up rooms of the foot study, download sizes. The marks' errors come from the advisers' stored results.

**Files:** `judge_checks/`; logs on ilab3 `claim1/repair/judge/`.
