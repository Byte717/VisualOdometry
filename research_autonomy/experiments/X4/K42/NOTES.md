# K42: choices written before any score (2026-12-23)
Rules: `AMENDMENT_1.md`, unchanged. Script: `code/x4_constant.py`. **Nothing has been scored.** K42 is a description: no mark, no PASS, no KILL, and nothing may be chosen from it.
Where the text was open I took the simplest reading, or the one C1's scoring code already uses. All example numbers below are made up.

## Formulas
| Quantity | Formula | Example |
|---|---|---|
| Size error of a photo | e = ln(predicted depth / truth) = -ln(`metric_scale`), as in `r10_dimed.py`. Below 0 = too near | predicted 1.8 m, true 2.0 m: `metric_scale` 1.111, e = -.105 |
| Error of a set | mean \|e\|, photos equal in a site, sites equal in the set | site a: .1 and .3; site b: .2; site c: .6. (.2 + .2 + .6) / 3 = .333 |
| Error of a model | mean over the seven sets, sets equal | six sets at .10, one at .24: .84 / 7 = .12 |
| Gain | 100 x (1 - error of the model / error of the reference). Below 0 = worse | .12 against .15: +20% |
| Fitted constant k | the k with the lowest mean \|e + k\|, same weights. This is the weighted median of -e | three equal photos need +.3, +.1, -.2: k = +.1 |
| Interval | draw the sites of each set with replacement, 2,000 times; the 2.5 and 97.5 percent points of the gain | a set with 10 sites: 10 draws, some sites twice, some never |

**The four numbers, one example.** MoGe-2 has error .150, and .138 with +.0407. Model A has error .135.
- **A** (both raw): 1 - .135 / .150 = +10%.
- **B** (model raw, MoGe-2 plus .0407): 1 - .135 / .138 = +2.2%.
- **C** (both with the constant from the other six sets): if six sets need +.1 and HAMMER needs +.3, all seven are scored with +.1, HAMMER too.
- **D, hindsight** (both with the constant from the scored photos): same as C, but the constant has seen the photos it is scored on.

## Fixed by the amendment and checked by the script
- **Runs:** 19, listed by name in the script. It stops if the folder holds other runs without `_withK`. `metric3d_v2` and `metricanything_depthmap` are left out.
- **Photos:** 4,325, the same in all 19 runs, no missing or invalid value. The script stops at any other number. ETH3D scenes `delivery_area`, `pipes` and `terrace` are dropped while reading.
- **Files opened by `score`:** the published results and three Gate 1 record files. No Block B file.

| Set | Photos | Sites | Site (as in `c1_score.py`) |
|---|---:|---:|---|
| NYUv2 | 654 | 157 | 8 neighbouring frame numbers |
| KITTI | 652 | 28 | drive |
| ETH3D | 373 | 10 | scene |
| iBims-1 | 100 | 100 | photo |
| DDAD | 1,000 | 50 | 80 neighbouring frame numbers |
| DIODE | 771 | 20 | scan |
| HAMMER | 775 | 7 | scene |

## Open points and the reading chosen
| Point | Choice |
|---|---|
| Which run is "MoGe-2" | `moge2`, the ViT-L model without normals. C1, R1 and Gate 1 used the same one |
| Constant in C | Seven constants per model, one per left-out set. MoGe-2 gets its own seven |
| Refitting | C and D: every constant is fitted again in every draw, on the drawn sites. The .0407 stays fixed, because its stop sites are not in these files. So B's interval leaves out the doubt about .0407 itself |
| Pairing | One set of draws (seed 0) for all 19 runs and all four numbers |
| Exact tie in the median | The lower of the two values, as in `c1_score.py` |
| MoGe-2 plus each constant | Three lines against raw MoGe-2: +.0407, constant from the other six sets, hindsight constant. For the second, the range of the seven values is printed |
| Order of the list | Families in the amendment's order, sizes from small to large. Never sorted by a result |
| Per-set values of A to D | Not computed. The amendment asks for one number per model |
| Gate 1 records | Setting `/U` (no camera). For RELLIS-3D the main file `rellis`, not the side check `rellis_nocomp`. ZEDD 46 photos in 46 sites, RELLIS-3D 200 in 20, FIORD 92 in 4. Site = `scene` of the record |
| Gate 1 constant | The model's hindsight constant of the seven sets. The seven-set draws and the Gate 1 draws (seed 1) are separate, and both enter the interval |
| Gate 1 numbers | Per set, no average over the three: (1) the model with its constant against itself raw, (2) raw against raw MoGe-2, (3) both with their constant. (2) is my addition, because (3) cannot be read without it. The .0407 is not used here |
| Several looks | 18 models x 4 numbers. No correction, because nothing is tested |
| One look | `score` refuses to run if the output file exists |

Gate 1 example: the constant is +.05. A photo at e = -.15 goes to -.10, gain +33%. A photo at e = +.10 goes to +.15, gain -50%.

## Self test (made-up data, `python x4_constant.py selftest`, passes)
| Case | Known answer | Found |
|---|---|---|
| Uneven sites; median of three photos | .333; +.1 | same |
| Six sets need +.1, HAMMER +.3 | C-type gain 77.8%; HAMMER's own constant is +.1 whatever its photos say | same |
| Model = MoGe-2 plus .0407 | B, C and D exactly 0; A = gain of the constant | same |
| Model with half of every error | A, C, D exactly 50% | same |
| Model with twice every error | A, C, D exactly -100% | same |
| Gate 1 set that needs +.1, and one that needs -.1, constant +.1 | +100%, -100% | same |
| Constant refitted per draw | none of about 620 other constants does better, 6 of the 2,001 rows checked | holds |
| Against `c1_score.py`, same made-up photos | same constants and same points; intervals from its own 10,000 draws | points equal, interval ends within .1 |

**Dry run on the real file lists with every error replaced by a random number:** all counts hold, a second look is refused, 19 to 24 s, .8 GB.

## Known before scoring
- Column A is not news: size errors of 17 of the 19 runs are in `experiments/R1/r10b_attack.json`. There photos are equal within a set, here sites are equal, so the values will differ a little.
- MoGe-2 plus .0407 gave 7.6% [5.0, 10.4] on photos prepared like training views. A constant of +.06 chosen in hindsight gave 8.5%.
- Gate 1's raw errors and the ensemble's set biases (-.16, +.13, -.06 on ZEDD, RELLIS-3D, FIORD) are printed in `GATE1_RESULT.md`. The biases have different signs, so one constant cannot help on all three.
- While checking the fields I saw the first photo's line of `moge2` on HAMMER and of each Gate 1 file. No average was computed.

## Limits
- **.0407 or .0469.** C1's constant was fitted on errors stored at a reduced setting. Refitted at MoGe-2's normal setting it is .0469 (`experiments/R4_final/PROTOCOL.md`, Amendment 5). The amendment names .0407 only, so only that is scored. If the lead wants .0469 as well, it must be written down before the score.
- HAMMER has 7 sites, ETH3D 10 and FIORD 4. Their intervals are rough and probably too narrow. RELLIS-3D is one campus.
- All seven sets are exposed, and their makers or the model builders may have tuned on them. The three Gate 1 sets are spent.
- Size error only. AbsRel and delta1 are not covered. The sentences that may and may not be written are in the amendment.

## Command for the one look (not run)
```sh
cd /Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy
source ../.venv/bin/activate
python code/x4_constant.py score /private/tmp/claude-501/s/926784174036/scratchpad/dimed experiments/X4/K42/result.json
```
