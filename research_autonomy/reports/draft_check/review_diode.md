# Review of the DIODE edits (D113) in the paper draft
2026-12-23, one agent who wrote none of it. Checked: `git diff f84f606` of `PAPER_DRAFT.md`, `PAPER_ENDINGS.md`, `NUMBERS.md`, `EDITS.md`; then the whole draft and all endings. Draft and endings were not changed. The main test has not run.

**Verdict: not ready. Six blocking points, all small.** The numbers that the editor put in are right. The trouble is in what was called "not counted": I counted it, and three results change. Also one sentence makes the evidence for 1,321 look stronger than the record does.

Terms: U = camera unknown, K = true camera. Raw size error, gain in %, exposed photos [E], published runs of [1]. "Mine" = my own code on `errors_44runs.npz`, own random draws, whole places redrawn, 4,000 or 10,000 draws. It first gives the printed values with DIODE. Ends of intervals move by up to about .5 with the draws.

## Blocking

### 1. Section 5.5, line 293: without HAMMER *and* DIODE the largest Depth Pro 2 is clearly worse (K)
| Largest Depth Pro 2 over MoGe-2, K | with DIODE | without DIODE |
|---|---|---|
| all | 8.8 [−6.0, 21.0] | 8.9 [−9.7, 23.4] |
| without KITTI | 16.4 [1.8, 28.5] | 18.7 [1.3, 32.4] |
| without HAMMER | −5.9 [−15.2, 2.8] | **−12.1 [−21.9, −2.7]** (mine) |

The interval excluded 0 in all four further seeds, and also with photos counted equally. Appendix A names the friendly value (18.7) and calls the unfriendly one "not counted". That hides a bad result.
- **Old:** "This becomes 16.4% [1.8, 28.5] without KITTI and −5.9% [−15.2, 2.8] without HAMMER, so a real lead is neither shown nor ruled out."
- **New:** "This becomes 16.4% [1.8, 28.5] without KITTI and −5.9% [−15.2, 2.8] without HAMMER; without DIODE as well, 18.7% [1.3, 32.4] and −12.1% [−21.9, −2.7], a clear loss. So the lead hangs on HAMMER, a set with seven places, and is neither shown nor ruled out."
- Appendix A, "OPEN, CAMERA OF DIODE": take out "the largest Depth Pro 2 without HAMMER in 5.5".

### 2. Section 5.4, line 262: the constant fitted on the other benchmarks is not shown without DIODE (U)
Mine: 4.2 [.6, 8.6] with DIODE; **2.5 [−1.6, 6.4]** without it, fitted on the other five. The draft gives no warning at this sentence, and "one constant fitted elsewhere" is one of its two suggestions.
- **Old:** "Fitted on the other six benchmarks instead, a constant brings 4.2% [.6, 8.5] on the published run of MoGe-2, where .0407 brings 7.9%."
- **New:** the same sentence, then: "Without DIODE (section 6), and fitted on the other five, this gain is not shown (2.5% [−1.6, 6.4]); .0407 still brings 7.1% [4.0, 10.4]."

### 3. Table 5, third column (own constants, U): two verdicts change
| Over MoGe-2, each with its own constant | printed | without DIODE (mine) |
|---|---|---|
| UniK3D-L | 10.2 [.1, 19.0] | **16.5 [5.4, 26.4]**, clear |
| UniDepthV2-L | −19.9 [−33.6, −8.3] | **−3.5 [−16.7, 8.4]**, no longer clearly worse |
| largest Depth Pro 2; MetricAnything | 19.6; 17.5 | 23.0 [13.5, 31.2]; 20.2 [11.9, 28.5], stay |
| FoundationGeo-1.1; Depth Pro 2 L | 5.8; 4.4 | 11.6 [−1.8, 22.2]; 4.5 [−5.7, 13.0], stay open |

- **Old (line 288):** "The third column was not counted without DIODE."
- **New:** "In the third column, with constants from the other five benchmarks, UniK3D-L then leads clearly (16.5 [5.4, 26.4]) and UniDepthV2-L is no longer clearly worse (−3.5 [−16.7, 8.4]); the two leaders stay ahead."
- **Old (line 292):** "and UniK3D-L leads by 10.2% [.1, 19.0], on the edge."
- **New:** "and UniK3D-L leads by 10.2% [.1, 19.0], on the edge; without DIODE it leads clearly too."
- **Old ("Conclusion, end", draft line 329 and endings line 113, both alike):** "the same two stayed clearly ahead and UniK3D-L was on the edge."
- **New:** "the same two stayed clearly ahead and UniK3D-L was on the edge, without DIODE clearly ahead."

### 4. Section 6, line 306: one witness is counted as two, and a condition is missing
"The published errors of [1] point to about 1,321" reads as evidence that 1,321 is right. The record says only that [1] most likely **used** it (LIKELY in `E28_trace.md`). [1] says so itself: it takes "the intrinsics of the MoGe benchmark" (its Appendix A; I read it). By `E28_trace.md` the public check was written by an author of MoGe, and MoGe-2 is our baseline. The reader should know this; confirm the author on the issue page before it is printed. Also, `RESULTS.md`, "Correction", point 2 (added this evening, after the edit): the check gives 1,321 only if the files store depth along the axis. So the two open questions hang together.
- **Old:** "Its official file gives a focal length of 886.81 pixels; a public check of a few of its depth maps [40] and the published errors of [1] point to about 1,321, the value that our own runs used. It is not settled either whether the stored depth runs along the axis of the camera or along the ray of each pixel."
- **New:** "Its official file gives a focal length of 886.81 pixels. One public check of a few of its depth maps [40], by an author of MoGe, gives about 1,321, but only if the stored depth runs along the axis of the camera. Whether it does, or runs along the ray of each pixel, is not settled either. Our own runs used about 1,321, and those of [1], which take their cameras from the MoGe benchmark, most likely did too; that does not show that it is right."

### 5. Section 2, line 59, and section 6: 7.8% and 6.4% also hang on DIODE, and one can be counted
Only the 82% carries a warning. `E28_trace.md` ("Corrections", draft line 59) names 7.8% **and** 82% as not safe. DIODE has 22.4% shared failures, HAMMER 28.5%, the other five sets at most 1.5% each ([1], Table 5; I read it). Without DIODE the 7.8% becomes **5.3%**: (.5 + 0 + 1.5 + 1.0 + .3 + 28.5) / 6. So "we cannot count it again" is not true for this one.
- **Old:** "With known camera, at least 6 of their 12 models fail on 7.8% of the photos (data sets counted equally). Merged into six model families, shared failures (at least four families) still hold for 6.4%."
- **New:** "With known camera, at least 6 of their 12 models fail on 7.8% of the photos (data sets counted equally); without DIODE, whose camera is disputed (section 6), this is 5.3%, by their Table 5. Merged into six model families, shared failures (at least four families) still hold for 6.4%, DIODE included."
- **Old (section 6):** "What we quote from [1] in sections 1 and 2 includes DIODE, and we cannot count it again."
- **New:** "What we quote from [1] in sections 1 and 2 includes DIODE; only the 7.8% could be counted without it."

### 6. Section 6: the list of changes loses its camera, and then contradicts Table 5
"A clear loss of UniDepthV2-L (Table 5)" stands under "Not shown without DIODE", with no camera. With the true camera the loss stays clear without DIODE: −24.6 [−45.1, −9.5], last column of the same table.
- **Old:** "*Not shown without DIODE:* a gain of the average of five models over MoGe-2 with the true camera (S4) and, with the camera unknown, over the largest Depth Pro 2 (5.1); a clear lead of UniK3D-L and Depth Pro 2 L over MoGe-2, and a clear loss of UniDepthV2-L (Table 5)."
- **New:** "*Not shown without DIODE.* True camera: a gain of the average of five models over MoGe-2 (S4). Camera unknown: a gain of this average over the largest Depth Pro 2 (5.1), a gain from a constant fitted on the other benchmarks (5.4), a clear lead of UniK3D-L and Depth Pro 2 L over MoGe-2, and a clear loss of UniDepthV2-L (Table 5); with the true camera that loss stays clear. *Also changed:* with own constants UniK3D-L leads clearly (Table 5), and with the true camera the largest Depth Pro 2 is clearly worse if HAMMER is left out too (5.5). Six sets give wider intervals than seven, so 'not shown' does not mean 'no gain'."
- **Old:** "*Not counted again:* above all the own constants in Table 5 and the correlations of 3.2 with the true camera, and parts of 5.1, 5.4, 5.5 and the supplement."
- **New:** "*Not counted again:* the trained network without KITTI (5.4) and parts of the supplement." Appendix A then needs the same cut.

**Before 1 to 3 are printed:** my numbers come from a scratch program. They need a stored program with stored output and rows in `NUMBERS.md`. `code/paper_numbers_2.py` (parts B4, B5, B11) already does this for seven sets.

## Counted by me, and nothing changes
These can leave the "not counted" list too, once stored (without DIODE):
- 3.2, true camera: .52 against .54 (8 models), .51 against .44 (12 models). The order stays.
- 5.1, choice repeated in every draw: 28.5 [10.4, 34.6]; printed 22.7, [10.1, 33.2].
- Note of Table 3: MetricAnything .104, largest Depth Pro 2 .100, three lines .099. "About as much" stays.
- 5.5, U, without KITTI: UniK3D-L −5.1 [−20.4, 7.9], FoundationGeo-1.1 −2.8 [−19.5, 11.0], Depth Pro 2 L −6.1 [−17.6, 3.2].
- S3, first count of lines: 17.0 [13.8, 20.7] and 9.2 [6.6, 12.4].
- 5.3, lead over the MoGe line: 9.4 [1.0, 19.5]. This stands already in `code/paper_numbers_2.out.txt`, part B6.
- 5.5, "too near goes away with the true camera": mean signed error −.065 to +.036; without DIODE −.052 to +.039.

## Minor
1. **Abstract, "raises it by 15.3% with the true one":** holds DIODE, no warning. The direction is safe (−17.2 without it). "By 15 to 17%" costs four characters.
2. **S4, ".141 to .092":** add "(.134 to .085 without DIODE)". On DIODE this effect turns round with the focal (MoGe-2 ViT-L, `E28_trace.md`).
3. **Section 1, 79.3%:** 12 of the 20 runs had the true camera, DIODE among the sets. Section 6 covers it; four words here would help.
4. **3.2, unknown camera:** the script prints .49 and .51 without DIODE for .44 and .47. This stands in no row of `NUMBERS.md`.
5. **S1, small network:** "20.2% worse, no interval" is honest. But section 6 says the "verdict" of all that was counted stays; without an interval, "clearly worse" is not known. ETH3D alone is −253.9.
6. **[38]:** `NUMBERS.md` and the text do not say which KITTI truth [1] used. The comment does. Name the depth paper if that is found out.
7. `FINAL_REPORT.md`, line 186: same 10.0% with the true camera, no warning (outside the task; the editor said so).

## What I checked and found right
- **Numbers (a).** All values without DIODE in Table 5, its note, 5.1, 5.5, S4 and section 6: point values equal, interval ends within .5. UniK3D-L 11.5 [−.2, 22.0]: "right on the border" is fair. 0 of 18 (K), three and two of 18 (U), nine of nine and six (K, seven benchmarks mine, the three later sets from the script's output). The stored output equals a new run of the script; the script is unchanged.
- **Nothing left the text (c).** No number, limit, mark, slot or bad result was removed. Old values stand beside the new ones.
- **Endings.** One sentence changed, the same in both files. No other ending has a number with the true camera and DIODE, apart from the common abstract (minor 1). Ending E, "three of the seven", is U and right.
- **References (e).** [37] author order as in the bib file of the data set's page; [38] and [39] as on their own pages; [40] as in arXiv's record. The camera file says 886.81 and 927.06; issue 20 is of July 2024, open, no answer. Crossref, which holds the publishers' own records, agrees and gives the missing pages: [37] 746–760; [38] 32(11), 1231–1237; [39] 2538–2547.
- **Tests.** `endings_test.py`: ok, output equal to the stored one. `check_numbers.py`: 416 rows, 0 wrong. Forbidden words: only in the draft's own list.

## Not checked
Which focal length is right. The trained network without KITTI and DIODE, S5, Table S4, common origin and the other small network in S3, seventh line and narrow lenses with own code (only the script run again). AGENT_VERSIONS (no session log seen). Who wrote issue 20 (taken from `E28_trace.md`).
