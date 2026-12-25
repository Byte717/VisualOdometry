# E28: second draw from the repaired list `E28_DEPENDENT.csv`
Written 2026-12-23 by an agent who wrote neither the list nor its repair. Checked file: sha256 8a44dc96..., 165 rows. No new score, no depth map, no GPU. Only this file was written.

## Verdict: NOT PASSED
`SPEC.md` 4.4 allows one wrong or missing row in all. I found **5 wrong rows of 20** (3 plain, 2 by the strictness of the first review) and **at least 3 missing rows**. The three plain ones alone fail the list. By ruling D113 it is made again from the start.
The quoted numbers themselves are right in all 20 rows. The faults are in marks, weights, models, conclusions and coverage.

Words: U / K = camera unknown / given. F = hangs on the focal, D = on axis or ray, C = a mean that contains such a number.

## The draw
`random.Random(1223).sample` over the 145 row ids left after taking out the 20 of the first draw, in file order: G12 H12 H01 D10 F07 E08 E09 G24 D03 A09 I03 D12 E02 D13 G06 B04 A07 A29 F26 A01.

## Wrong rows
| Row | Cell | What the source says |
|---|---|---|
| **B04** | numbers, marks, weight | The row says "true camera on seven sets", F, D, C, 1/7. **N143 and N164 hold no DIODE at all.** N143 (-0.1 [-2.0, 1.7]) was scored on 24 scenes of ETH3D, ARKitScenes and Argoverse 2 (`judge_log.jsonl:188`). N164 (3.7 [-1.2, 8.1]) belongs to camera-3, scored on the same three sources (`focal-gain/check.py`, `camera3`). N207 (1.31; .57) is on 100 photos of ten sets, so 1/10 (`B_sources/RESULT.md:3,18`) |
| **F07** | conclusion | "V5 collapses with the camera" does not rest on this file. It rests on the scores of D.vitb.s0, E.vitb.s0 and B.vitb.s0 (`V5_RECONNAISSANCE.md:435,554`; row F13). None of these three has a DIODE row here. The 132 rows are pairs of run and photo: 34 different photos, 8 runs. "DIODE photos left out: 116 of 132" reads as 132 photos. 16 rows are U, so F is not needed for them |
| **G24** | weight, mark C, value without DIODE | "80 of 200", C. The file holds **no pooled number**: every value stands for one set and one model, or comes from formulas without photos. So weight 1 for the DIODE keys, mark D, no C. As it stands, the NYU, KITTI and ETH3D values look conditional; they are not |
| **D10** | models | "4 models". The sentence compares large with small versions of three lines: MoGe-2, UniDepthV2, UniK3D (`capacity/check.py`, `THREE`, part 5). MoGe-2 is not in the average of four; MetricAnything and FoundationGeo are not in the comparison. Same kind of fault as G13 in the first draw |
| **H12** | marks, value without DIODE | "C; F where K", "not computed". All arms but B0 were **trained** on photos of this cohort, DIODE among them, with the true depth and the true camera in the loss (`screen.py:147-148`). By 4.4 that is mark D; the U scores of these arms can also hang on F. DIODE cannot be taken out by leaving it out of the mean; the list says so for F26. Sister rows with the same marks: H06, H11 |

## Right rows (15), with small remarks that I do not count
- **A01, A07, A09, E02, E09, D03, D12, D13, F26, G12, H01, I03:** every cell I could test agrees with the source. The values without DIODE of A01 and A29 come out again from `code/x12/e28_without_diode.py`: -17.2 [-23.0, -12.8]; 10.1, 6.8, 3.6.
- **A29:** 3.3 [-2.0, 8.1] stands in supplement S5 (line 421 of commit f257998), not in section 5.4.
- **G06:** -.0061 / -.0223 are MoGe-2 ViT-L only; the other four models have other values (V4-A1: +.117 / +.057). The conclusion in quotation marks is a paraphrase of `INVESTIGATION_REPORT.md`, not a quote.
- **E08:** right for K3. The same file holds K4, see below.

## Two folders searched afresh (not the reviewer's): `depthModelMax/` and `research_reset/`
Searched in tracked files for DIODE, geo5, composite, five-domain, 191. Per-image files were only searched for names, never shown.
1. **`depthModelMax/`, V2: missing altogether.** The list has rows for the choice of V3, V4 and V5, none for V2.
   - `v2/QUERY_TEACHER_PLAN.md:165`: DIODE indoor .173, outdoor .489 (AbsRel, U, raw, own validation part): D.
   - `v2/README_EXPERIMENTS.md:30` and `v2/README.md:263`: V2 chose its model by the mean error over the validation sets; "selection mostly followed DIODE outdoor": D, C.
   - `v2/README_EXPERIMENTS.md:25` and `v3/README.md:37`: a **conclusion that hangs on the focal**. DIODE has 443 px at training size against 738 px in Virtual KITTI 2, a factor of 1.66, named there as the most likely contributor to the error on DIODE outdoor. With 1321.38 px it would be 660 px and 1.12 (calculated).
2. **`research_reset/LITERATURE_REVIEW.md:23,95`: missing.** Quoted from the FoundationGeo paper: DIODE delta1 55.2 to 69.7 with photos of many focal lengths, average AbsRel 15.0 to 14.8 (camera not stated there); DIODE counted among the sets with a long focal (about 1,000 to 1,373 px). D, C; the second claim is F, because 886.81 px lies outside that range. Quotes from papers are rows elsewhere in the list (A03 to A05, B12, B13).
3. **`research_reset/results.csv`: missing.** Master table with 54 five-set means that contain DIODE at 2/5 (E001, E010, E012), 16 of them K. The values are copies of H10 to H12, so nothing new hangs on it, but the same table of the Mac campaign has its own row (G18).

**Seen by the way, outside the two folders:**
- `X1/K3/result.json`, key `k4`, and `X1/K3/RESULT.md`: K4 was **killed** on 330 photos, 30 of them DIODE (U, raw; spread 2.02 and 2.03 times the average's). No row names K4, and E08 says of this file that no conclusion rests on it.
- D02 (not drawn) has the fault of B04: "17 to 19" is camera-3, without DIODE.

## What this means
- By my reading no number of the paper draft and no verdict of Stage A changes by these faults.
- Three faults go the safe way (B04, G24, D02: marked as conditional though they are not). H12 and the missing rows go the unsafe way: a reader would think these numbers are free of the question.
- The repair looked at models, camera and lines in groups F and G, and at B04 only against the text of `NUMBERS.md`. The faults found now sit in what it left out: marks, weights, conclusions, the sets behind a number. *My guess:* B05, which bundles 97 ids, needs a look at each id. I did not check it.
- For the new list I would write one id per row in group B, take the sets from the score record instead of the text, and give "trained on DIODE" a mark of its own.

## Not checked, and slips
- Not checked: the other 125 rows; the real DIODE focal; which depth file the public runs of [1] used ("most likely" stays).
- Slip: I printed stored averages of the Mac campaign (tables of G06 and G12, the file of G24) and of `research_reset`. The Mac averages over ETH3D include 9 photos of the three closed scenes. To test F07 I opened its source, which has one line per photo without scores; one ETH3D line was shown (scene kicker, not closed). None of this is used beyond the counts above.
- X6 and X11 were not opened. My scripts lie in the scratch folder `x12_second_draw`.
