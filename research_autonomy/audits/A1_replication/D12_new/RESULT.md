# D12 RESULT: the numbers new or changed in draft 12 (6842043) agree

2026-12-25. Asked by the main lead; one blind agent, as agreed (lean). The list was frozen at 69b3761 before any recomputation.
- **Scope:** the 37 visible lines that changed since 251858a. A number is listed when its surrounding text is new: 108 numbers, 91 of them results or counts. Table 2 and section 5.2 are out of scope (2 rows, closed data).
- **Positive control: 3 of 3.** Three values were planted in a sealed copy of the list (P319.6 point, P310.4 lower end, P669.2 point), and each was flagged on its own field. On those fields the true recomputation agrees with the printed value.
- **Result: AGREES 90, DIFFERS 0, CANNOT 1.** The CANNOT row, P723.3, is not a quantity: its "10" is the cross-reference "see row 10".
- **The rows not yet recounted by a second program all agree:**
  - the three Table S7 rows of the largest Depth Pro 2 without the camera (P675.*, P680.*);
  - 6.0 [4.4, 7.5] and 6.6 [3.7, 9.9];
  - .2 without KITTI and HAMMER (recomputed .18);
  - Table S8 row 11 over sets, −1.9 [−49.2, 30.5] (recomputed −1.87 [−49.2, 30.5]).
- **Readings fixed before comparing**, as the replicator recorded them:
  - whole minus cut uses paired draws;
  - the constant is .0407, added to e;
  - places are the section 3.1 blocks;
  - the 1,200-token DIODE runs use cam K;
  - P16.10 uses rellis (with rellis_nocomp: 16.25).
- **Blindness:** the replicator read raw records only (npz, x22, x36, x25, x17, gate1) and A1's own twin programs. It did not read NUMBERS, code, *.out.txt, RESULT, judge, the X36 folder or recount files.

## Sentences that claim more than their numbers (advisory; no number is wrong)
1. **Lines 16 and 38, "and on all seven":** the constant's harm with the true camera on cut photos is positive on all seven sets by point value. Its per-set interval includes 0 on ETH3D (11.3 [−3.1, 23.2]) and iBims-1 (2.6 [−6.8, 12.2]). Suggest "on all seven by point value".
2. **Line 310, "on whole photos it is shown (below)":** this holds over places on these seven sets only. It is not shown without KITTI (13.1 [−2.0, 25.8]) or over sets (18.6 [−25.6, 47.3]). Suggest "shown on these seven sets, though it hangs on KITTI (below)".
3. **Line 320, "and there mostly from MoGe-2 itself":** true for the four models run first. For the largest Depth Pro 2 both models move about equally: MoGe-2 by +.052 and Depth Pro 2 by −.046. The next sentence says so, but the first sentence reads as general.
4. **Line 658, "which is unlikely, because they are close to MoGe-2":** a judgement, not a measurement. Under the same counterfactual, MoGe-2 with normals would lead by 10.8 [5.0, 16.7] and MoGe-3 by 10.1 [4.6, 15.4]. For the largest Depth Pro 2 the counterfactual gave 14.4 and the measured lead is 19.5. Suggest "we expect not, because they are close to MoGe-2, but did not run them".

## Files

| File | What it holds |
|---|---|
| `LIST_D12.json`, `LIST_D12.md` | The frozen list. |
| `recompute/` | The blind programs and `recomputed.json`. |
| `returns/D12/` | The recomputed rows, as compared. |
| `COMPARE.json` | The comparison. |
| `control/` | The plant key, the planted copy and its comparison. |
