# K1b notes, written before any score (2026-12-23)

Rules: `AMENDMENT_1.md` (fixed). Decision D75: K1's pilot hosts stay out of every main number. Script: `code/x4_travel.py`.
**Status: built, self-tested, pictures made, all predictions done. Nothing is scored.** No error, gap, correlation, travel slope or mark was computed on real pictures. The only number read from predictions is arm 1's shift, which the text calls a code check.

## Hosts, printed before any prediction existed

| Family | All | Same photo as a pilot host | Same site | **Left** | Pictures left |
|---|---|---|---|---|---|
| ARKitScenes | 74 | 3 | 4 | **70** | 78 |
| Hypersim | 120 | 6 | 7 | **113** | 222 |
| PanoInfinigen | 120 | 6 | 7 | **113** | 202 |
| TartanAirV2 | 82 | 2 | 10 | **72** | 112 |
| MetricScenes photos | 11 | 0 | 0 | 11, does not count | 18 |

**368 hosts and 614 pictures in four families enter the marks.** From K1's pilot files only family, site and photo name of the 40 hosts were read (`results/x4/K1b/pilot_hosts.jsonl`).

## Commands

`W=/freespace/local/$USER/x4/K1b`, all in `/common/users/$USER/vo/code/ra` on ilab1, environment on. Steps 1 to 5 are done.

```
1  python x4_travel.py selftest $W/self 16
2  python x4_travel.py hosts /freespace/local/$USER/x4/K41/full ../../results/x4/K1b/pilot_hosts.jsonl
3  python x4_travel.py build /freespace/local/$USER/x4/K41/full ../../results/x4/K1b/pilot_hosts.jsonl $W/full 16 ; python x4_travel.py look $W/full 16
4  sbatch -w ilab1 --mem=40G -t 00:40:00 -J x4_k1b gpu.sbatch python x4_travel.py run $W/full <moge2 | unidepth_v2 | unik3d>
5  python x4_travel.py check $W/full 16
6  python x4_travel.py score $W/full ../../results/x4/K1b/result.json reviewed 16          <- THE ONE LOOK, after review and commit
```

| Step | Time | Memory, largest process |
|---|---|---|
| 1 | 2.6 min with the real trees (Mac, one process, no scikit-learn: 50 s) | .9 GB |
| 2, 3 | 7 s | .7 GB |
| 4 | **.20 GPU hours in all three jobs** (712 s): .117, .114, .116 s a picture | fits a 20 GB card |
| 5 | 3 s | .7 GB |
| 6 | 10 s (timed in a rehearsal with made-up predictions on the real pictures) | .95 GB |

- Pictures: 636 untouched, 293 of arm 1, 293 of arm 2, 677 of arm 5, 407 of arm 8; 2,306 for MoGe-2, 1,606 for each Uni model.
- Built twice, same files to the last bit (checksum of all checksums, pictures `58a2eeee...`, predictions `063fc092...`).
- `check`: no prediction missing, none empty, fewest samples in any set 30. **Arm 1, median |shift| of *out*: .0013 (limit .003)**; 90% .0046, largest .0126, 293 objects.

## Choices the text leaves open

"Harder" and "easier" are about reaching a PASS or a YES.

**Hosts and pictures**
1. A host is a pilot host if its photo **or** its site is one of K1's 40. Six remaining pictures take their *object* from a pilot site, none from a pilot photo; they stay, because D75 speaks of hosts. *Neutral.*
2. Both objects of a host are used, each in its own picture. Arm 8 uses the first only. *Easier than one a host: smaller intervals.*
3. The role of every host and donor site is derived again from the C1 lists. One wrong site stops the build.
4. 40 hosts = 40 different host photos after the pilot is out. Families under 40 enter nothing, also not the step fit.
5. *Random place of arm 8*: arm 5's patch moved by whole pixels; all places that keep it fully inside the picture are equally likely (2 px margin). It may cover nearer things, as "painted in front" says. Drawn again if fewer than 30 samples remain.
6. Predictions as in K1 (`x1_swap.Net`): no focal, every second pixel.

**Measures**
7. G is the difference of two medians. Each needs 30 samples.
8. *True step* = median ln truth of the near set minus median ln truth of the band (K1's definition). For G0 the near set is *foot*. K41's own `step` is not used, because G is not measured across it. *Harder, if anything: the fit removes more.*
9. *Cubic fit*: plain least squares over all counted families, one line a picture, so an object used three times counts three times. Fitted once, not again in each draw (as K1).
10. Arms 0 and 2 of an object enter once for each picture that uses it.
11. *Draws*: a picture's weight is multiplied by how often its host site is drawn (within host family) and how often its donor place is drawn (within donor family). **In made-up data these intervals are about 1.4 times wider than the true spread.** *Harder for PASS and YES, and also for KILL and NO.*

**Not read**
12. Arm 1: per object the absolute difference of r *out* with and without the paste, then the median. *Stricter than a signed median.*
13. mean|G2| - mean|Gd| is read as a point value, on MoGe-2 only. For the Uni models it can be worked out from the printed sizes in the result file.
14. If either rule fails, every verdict reads "not read". The numbers stay in the file.

**Q1**
15. "Each of 3 families" = at least three counted families, PanoInfinigen among them, where X and X_R both reach .03 with intervals above 0.
16. *Look gap*: mean colour of the whole donor photo against the whole host photo. "Smaller half" = at or under the median over the counted pictures. Point value only; the fit is not done again.
17. *KILL*: averages over families first, then the larger control, in every draw. *Label*: point value of X_R in ARKitScenes.

**Q2**
18. Rank correlation inside a family with sites equal; equal values share a rank. K1 gave every picture the same weight. *Neutral.*
19. "All intervals above 0" includes the two differences R5 - R2 and R5 - R0. *Harder.*
20. The pair inside the Uni line is printed apart (D44). It stays in the mean, as the text says.

**Q3**
21. *Five folds by donor place.* A picture trains only if neither of its two places occurs in the tested fold, as host or as donor. That leaves 263 to 359 of 614 pictures for training. Folds by host place would leave 165 to 246. Chosen from these counts, with no model number. *Easier than folds by host place, harder than K1's plain five folds.*
22. Height in pixels = height of the outline in the host picture. Row = foot point / picture height. Relief = 10 to 90% range of ln truth inside the object. Focal ratio = ln(host canvas focal / donor photo focal). Host depth = median of the whole host. Trees, weights and R² as in K1; "true step alone" = the same trees on that one number.

**Travel, X1.7, what opens**
23. r out of the untouched host is read at arm 5's *out* pixels. "Constants per host and donor family" = one a host family and one a donor family. One a host photo would leave a_B undefined.
24. X1.7: ordinary correlation as in K1, sites equal, *out* counted from arm 8's patch. Point value under .30 = killed.
25. If Travel is YES, D5 prints "the lead decides first", because six objects cover 5.8% (K41).

**Reviewer's points left from K1.** *Errors that vary over the picture in the self test*: done (floor, far wall and object each get their own). *The object's mask for the inside median*: done, the shrunken mask. *Seam probe* and *arm 2 near its limit*: do not apply, K1b has neither.

## Self test
Passed on the Mac (quadratic fit in place of the trees) and on ilab1 (real trees).

| Made-up case | Must give | Gives |
|---|---|---|
| Added spread .20 | Q1 PASS | PASS, X .116 |
| Nothing added | KILL | KILL |
| Added spread .04 | not KILL (upper end over .03) | not shown |
| Far wall off by 15%, three seeds | no PASS | KILL, X between -.002 and .004. With the old control the same data give PASS, X .08 to .09 |
| The same in pictures | \|G5\| never above \|G0\| | right |
| Error goes with the object / stays with the photo | Travel YES / NO | YES, a_A .99 / NO, a_A .00 |
| Noise so large that the point says YES or NO but the interval does not | not shown | not shown |
| Error shared / private / steps flattened alike / host's or object's own error shared | Q2 PASS / no / no / no | same |
| Error that follows the look gap / that nothing foresees | Q3 PASS / no | same |
| Arm 1 off by .004; copy much worse than the original | all "not read" | same |
| 39 / 40 ARKitScenes hosts | does not count, label / counts | same |
| No effect in PanoInfinigen; in ARKitScenes; in the half with the smaller look gap | not shown; PASS with label; not shown | same |
| Prediction missing, gate site in the list, object from its own place, second run, word "reviewed" missing | stop, nothing written | same |
| Whole path on K41's made-up rooms, errors laid down by colour, not by the pixel sets | same errors back | within .00001 |

**Would it notice a fault?** 33 faults were put into a copy, one at a time (a control left out, 39 hosts enough, KILL by the point value, foot read in the wrong picture, pilot hosts kept, places on both sides of a fold, donor places not drawn, and so on). The first version missed 7 of 30. I added tests for them and three more faults. Now all 33 are caught.

Script md5 `359f6ff11a96c78748195def55fd47f6`, with `x4_supply.py` 4f26c3ea... and `x1_size.py` 7b1e1ceb... The pictures were built with an earlier version of the script (4d447fbf...); a second build with the present one gives the same files. `score` stops if `x4_supply.py` or `x1_size.py` has changed since the build. `x1_swap.py` on the cluster was still the old one and was replaced by the repo's version (md5 06206475...), as K1's notes ask.

## The 16 pictures seen (`results/x4/K1b/look.jpg`, even steps through the lists, before any prediction)
- Arm 2 (6), arm 5 (5), arm 8 (5). Outline, size, depth and pixel sets are right in all of them. The original object is left out of the copy's band.
- Arm 8 floats in the air or sticks through furniture, as meant.
- Light is not matched: a pale chair in a dark night scene, a grey bench in deep shade. One lamp stands on a bed head. In one picture the *foot* zone lies to one side of the object, because the ground slopes there. All of this is allowed by the text.

## What made-up data says about the fixed marks (known before the score, nothing changed)
Thirty made-up experiments a case, 300 draws, on K41's numbers of hosts. "Own error" = spread of the step error that the object has in its own photo, and the same for the host. The true values are not known to us.

| Own error of each | KILL, nothing added | Travel YES, nothing added (mean a_A) | PASS at added .10 / .12 / .15 |
|---|---|---|---|
| .05 | 100% | 0% (.20) | 100 / 100 / 100% |
| .08 | **0%** | **97%** (.40) | 20 / 83 / 100% |
| .12 | **0%** | **100%** (.60) | 0 / 13 / 67% |

- **KILL is out of reach once the own errors are about .08 or more.** The two own errors add up in arm 5, so the KILL number is above 0 even with no effect. Then "not shown" is the normal outcome of no effect. The judge's KILL rates hold only for small own errors.
- **Travel YES can come from the object's own step error alone.** That part goes with the object by nature. YES then does not show that the *photo's* size error goes along. The result text should say so; the mean |Gd| printed beside it helps to judge.
