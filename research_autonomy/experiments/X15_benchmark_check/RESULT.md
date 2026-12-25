# Benchmark check: results
2026-12-24. Approved plan: `../PLAN_benchmark_check.md`. Rules were frozen at 15:55 EST (`FROZEN.txt`), before any DIODE photo or score was opened for this check. No depth model ran, nothing was downloaded, no GPU was used. A second agent wrote its own programs from the rules alone; it agrees on every deciding number.

**In short**
1. **DIODE's true lens is close to 1321, not the makers' 887.** Every usable pair of photos says so.
2. **Gaps between models: no clear yes or no ("in between").** On the average of all seven test sets, no gap under 10% stood out from chance. On KITTI, NYUv2 and DDAD alone, gaps down to 5.4% did. Nine of the 28 pairs of models are solid.
3. **Doubts about the metres that we could put a number on change almost nothing:** one gap flips. For four of the seven sets we have no number and cannot tell.

## 1. The DIODE lens
Two photos of one scan differ only by a turn of the camera, so the shift between them shows the lens. "Miss" is how far a point lands from where a lens says it should. 607 of the 675 pairs were usable, from all 6 scenes. The 68 others had too few matching points; all are indoors.

| | Makers' file: 887 x 927 px | Stored in MoGe's copy: 1321 x 1322 px | Needed |
|---|---:|---:|---:|
| Pairs within 5% of this lens | 0% | **100%** | 90% |
| Miss, sideways pairs | 153 px | 5.3 px | |
| Miss, up-and-down pairs | 138 px | 0.2 px | |

- **Answer by the rules: "1321, within 5%".** It is not "exact", because the sideways miss of 5.3 px is above 3 px.
- **What the photos themselves give:** 1336 px in width (1337 by the second way of measuring) and 1321 px in height. That is a view of about 42 x 32 degrees, not 60 x 45. So the 1321 in our files is right in height and about 1.2% too small in width.
- **The file names can be trusted:** without using them, the turn comes out as 20.0 degrees.
- **Not a lucky scene:** all 6 scenes give the same width and height within 0.2%.
- **A third way of cutting,** even steps of angle, was tested too and fails (0.3% of pairs within 5%).

**What follows for us**
- Our newer runs used the right lens. The published scores behind the paper's 10.0% most likely did too (their code was not read).
- By the rule fixed before, the paper's "average of five beats MoGe-2 by 10.0% [0.8, 17.4] with the camera known" may stay, with the words that it rests on DIODE. Without DIODE it is 5.9% [-5.8, 14.7], so a gain is not shown.
- The remaining 1.2% in width was not put into any score. I expect a small effect, but the 10.0% starts at only 0.8%, so it should be calculated before the number is printed.
- Scores on MoGe's copy made with 887 are wrong. Our older archive and most likely the V2 to V5 training used 887 with the makers' own files. They are wrong too if those files hold the same pictures, which is not checked.

**Not shown:** whether the makers' own files hold the same pictures as MoGe's copy (a public report on them finds nearly the same view, 42.3 x 32.4 degrees, but MoGe's 1321 probably comes from that report, so it is no second witness); whether depth is measured along the ray or the camera axis; whether the depth maps were cut like the photos.

## 2. Which gaps between models are real?
Published size errors of 8 models that saw only the photo; 4,325 photos; whole places redrawn; 28 pairs.

| | All seven sets | KITTI, NYUv2, DDAD only |
|---|---:|---:|
| Smallest gap one could see (middle of the 28 pairs) | 13.7% | 7.3% |
| Pairs where a gap under 5% could be seen (14 needed for "hold") | 0 | 1 |
| Pairs where a gap under 10% could be seen (fewer than 14: "not supported") | 5 | 27 |
| Gaps larger than chance | 19 | 25 |
| Smallest gap that was larger than chance | 10.4% | 5.4% |

With 28 pairs, one or two would look larger than chance by luck alone.

Seven sets alone would say "not supported", the three sets do not. By the rules that is **in between**.

**What we may write** (size error, camera unknown, these photos)
- **Solid, 9 pairs** (larger than chance in both columns, also after allowing for 28 comparisons; gaps of 21% or more on seven sets): MetricAnything is better than MoGe-2 and MoGe-3. All seven others are better than Depth Pro.
- **Likely, 7 pairs** (larger than chance in both columns, no flip within a known doubt, but not safe against 28 comparisons; gaps of 10% or more on seven sets): Depth Pro 2 and FoundationGeo are better than MoGe-2 and MoGe-3; UniK3D is better than MoGe-3; MetricAnything is better than Depth Pro 2 and UniDepthV2.
- **Not shown, 12 pairs:** the two columns do not both support them. This does not mean "equal".
  - Eight are clear on the three sets but not on all seven, for example MetricAnything against FoundationGeo and UniK3D, and MoGe-2 against MoGe-3.
  - Two are clear on seven sets only, one is within chance in both, and one (FoundationGeo over UniDepthV2) is clear in both but flips within NYUv2's doubt.
  - UniDepthV2 changes sides with the choice of sets: seventh on seven sets, third on the three.

All 28 pairs are in `pairs.csv`.

**Seen afterwards, not part of the rules:** HAMMER, DIODE and ETH3D, with 7, 6 and 10 places, cause about 80% of the uncertainty of the seven-set average. More places in these three sets would probably help most (not tested; `after.py`).

## 3. Could wrong metres change the order?
Doubts used: KITTI 1% (our own reading), NYUv2 3.5% (published for other sensors of this type), DIODE 4% (our arithmetic, after the lens result).
- **Seven sets:** none of the 19 gaps flips within these doubts. KITTI's metres would have to be at least 9% wrong.
- **Three sets:** one of 25 flips, FoundationGeo against UniDepthV2. It takes 3.0% on NYUv2.
- **Cannot be judged:** DDAD, iBims-1, ETH3D and HAMMER have no figure. On seven sets, the first likely pair would flip if all four were wrong by 7% in the worst directions, the first solid pair at 23%. On the three sets, the first of these 16 pairs would flip if DDAD were 9% wrong; the pair already set aside would flip at 2.4%.

## How far to trust this
- These scores had been used before, so this is weak evidence for new data. It covers size error only, not the score most papers print.
- iBims-1, NYUv2 and DDAD places are stand-ins, because true rooms and clips are not in the files. The ranges may be a little too narrow.
- **Changed before the freeze:** four readers found real faults in my first rules and programs (`REVIEW.md`). The plan's marks stayed; the additions only make a clear answer harder.
- **Changed after the run:** no rule, program or number. The words "solid", "likely" and "not shown" were chosen afterwards.
- **A slip:** my first test on the shared machine ilab3 opened too many threads. I stopped it after about a minute. No other job of ours was running there.

Files: `RULES.md`, `REVIEW.md`, `FROZEN.txt`, `lens.py`, `gaps.py`, `lens_result.json`, `gaps_result.json`, `gaps_result.txt`, `pairs.csv`; recount: `recount/`, `recount_lens.json`, `recount_gaps.json`, `compare.py`; `after.py` (after the fact).
