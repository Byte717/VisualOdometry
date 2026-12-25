# Repair of stage2.py and marks.py after the two reviews
2026-12-24. R1 to R11 are the points of `REVIEW_stage2_rules.md`, F1 to F8 those of `REVIEW_stage2_code.md`. **All 19 were right; none was judged wrong.** Nothing ran on the real images, no t10k file was opened, no GPU was used. The frozen files still have the digest `487ba6d78afb20ad`.

"World" means the reviewer's own made-up runs, run by me on the old and on the repaired program. These numbers say nothing about coupling. Every repair has a test. All but F6 and the printed reminder of F8 also have a planted fault that a test notices.

| | What was wrong | What was done | Seen before -> after |
|---|---|---|---|
| R1, F7 | Coupling groups (CP) could go without the next H that random groups got | Rates first, they always fit. Then the next H for **all** marked arms that ask (R1, R1b, LS, CP, later R2) **or for none**. Values nobody tried stand beside the final word. The reserve stays at 40: see question 1 | World with a true gain of 20%: ratio 1.043, FAILS -> 1.200, WORKS on grouping |
| R2 | At a lower target R2, R0, CP0 were tuned for it, CP and R1 were not | `more` chooses at the full target for all arms | World with three identical arms: R2 / CP 0.662 -> 1.000 |
| R3, F2 | A measuring point skipped in one long round counted as disagreement | `stage2.agreed` now uses the rule of `marks.measured_well`: one rule, one place | Agreeing halves at points 1, 3, 4: "do not agree" -> "agree". A tiny net with V1, H 512, 4,000 u does skip point 2 |
| R4, F1 | `words` took a changed `marks.py` and a changed freeze file | `words` checks both, also when the test ended in `edges` | Changed limit: exit 0 and another word -> exit 4 |
| R5, F3 | Race models named "CP seed 101" replaced final models | Race models must be called "CP race seed 101", with their own seed; other names are refused | 20 final models replaced in silence, 180 listed in place of 200 -> exit 4, names listed |
| R6 | Ordinary training's next value, if most accurate but slow, got one seed only | It goes on to seeds 2 to 4, as step 1 says | Target 0.897 -> 0.902 |
| R7 | Speed could be FAILS for a version that went on under A5 | UNCLEAR, with the reason in words | FAILS -> UNCLEAR |
| R8 | If all CP runs broke down at one measurement, the two files disagreed | One rule: nobody got to the last point, so nothing was shown there: UNCLEAR. If only some broke down, the others decide | Test with 20 of 20 and 19 of 20 |
| R9 | At a lower target another version can win, in which R1 had next values and CP had not | **Not changed, only named** beside the word. See question 2 | - |
| R10 | Two `score` jobs in one instant both opened the test images | The mark file can be created only once (mode `x`), before the images are read | Two at once: two looks -> one look; the other job is refused |
| R11 | Broken-down runs beside a speed FAILS, and images stopped by the floor, were not printed | Both are printed. CP0 and R0 have no number for the floor: see "Frozen file" | - |
| F4 | 28 of 51 planted faults passed the tests | New tests for all 28. The arms of the pretended training now differ in averaging time, net, H and spread, so a mix-up shows | 28 of 51 passed (the reviewer's count) -> 0 of 51 (mine) |
| F5 | A second job on `final` overwrote the first one's model | The file name holds the hash of its content | Test: two jobs, the first keeps its model, `final` and `models` go on |
| F6 | One condition in `check_rules` was always true | Written out | - |
| F8 | Nothing looks at the 40-hour cap | The hours of unfinished parts now count in the printed sum, and `freeze` prints its projection with the order to add it to `GPU_HOURS.md`. **It stays a check by hand** | - |

## Frozen file, not changed
`engine.group_round` stores the share of images stopped by the floor only when the leader step is on. CP0 and R0 run without it, so they have none, although A3 wants it per arm. It touches no mark. The report says "not recorded for CP0 and R0".

## For the lead, before `ordinary` (then `stage2.py` is locked)
1. **Size of the reserve.** *(a)* 40 runs, as in SPEC 9.5: on images where most arms want H 512, nobody gets it, and the word says so. *(b)* 76 runs: always enough for all arms (calculated: OR 8, six arms with 8 each, R0 and CP0 8, race 12). Cost, calculated from the seconds in the notes at W = 5,000: 36 runs, 0.2 to 0.3 GPU hours at H 512, 0.7 at H 2. **Advice: (b).** SPEC 13 (e) leaves it to the owner. One number, `RESERVE`; tested with both.
2. **R9.** *(a)* CP gets next values in the chosen version only. *(b)* also in R1's best version. (b) needs `RESERVE` 84. Tried in a copy, on the reviewer's world: CP gets the value, 5 more runs. **Advice: (b) if the reserve is raised anyway, else (a).** The handicap is on CP's side, so (a) cannot make a false WORKS, but it can cost a true one.
3. **May the 12 race runs go to the edges** once step 6 has ended the race? The program does not do it. With question 1 (b) it does not matter.
4. S1, S2 and S10 still need your yes.
5. `words` cannot know that the test was stopped, that a check failed or that no 4 GPUs came: written by hand.

## Checks, on the final files
`stage2.py` `288ffc3e75c37946`, `marks.py` `0c94b50ce911bd1e`, `stage2_test.py` `df98b529f12b8269`, `marks_test.py` `7addc105deea1cec` (sha256). Mac, CPU, made-up images.
- `stage2_test.py all`: 5 of 5 checks pass, with the whole chain of real training on a tiny net (4.4 minutes in all). `marks_test.py all`: 10 of 10 pass (45 s). `stage1_test.py all`: 8 of 8 pass (73 s).
- Planted faults: `stage2_test.py faults` 81 of 81 noticed, `marks_test.py faults` 30 of 30. The reviewer's 51: all noticed; five of them I had to write again for the changed lines. The marks builder's 59: 58 noticed. The last one changes nothing that can be seen (FAILS is only given if the halves agree) and was not noticed before either.

## Not checked
GPU, cluster, real images, the true test files, a real race. The reviewer's `collide.py` was not run: it starts from a stored run of the old code. A test of my own takes its place (F5). Changes to `stage2.py` after these runs: none.
