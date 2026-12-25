# D11 RESULT: draft 11 (0c1aa34, with D189) checked in full: the twin for the old rows, a blind pass for the new numbers

2026-12-25. Approved by the team lead. Rules as in A1 (`../LIST.md`), §10 to §12 of the team lead's rules. Table 2 and section 5.2 are left out (closed data, D131).

## In short
- **One correction to a printed value:**
  - Line 147 says "one photo of DDAD is in the set twice". **Two** photos are: val/000148 = val/001879 and val/001705 = val/002506, all CAMERA_05, each pair with two different depth files.
  - An md5 scan of all 1,000 images on iLab shows this; the A1 lead re-ran the scan himself. The source (place_units, N811) found only the first pair.
- **No other printed value is shown wrong.**
- **Three counts in draft 11 sit on chance draws**, as in A1. The wording should say so. Details in the next section.

## A1's 1,305 rows of draft 10, re-derived by the twin and bound to draft 11
- **Binding:** 1,240 rows bound. 921 were bound by text anchors and 319 by exact quotes from a cheap-model binder; a 10% spot-check agreed on 36 of 38. 64 rows are no longer in draft 11, and 1 is unclear.
- **Classes on draft 11:** AGREES 1,078, DIFFERS 58, CANNOT 104.
- **All 13 corrections from A1 now agree:** Table S5, Table S4, the S6 row, S3 "4 to 8", line 99 and others.
- **The 9 rows that agreed on draft 10 but differ on draft 11 are all explained:**
  - 5 are binding errors on rewritten text, not paper errors.
  - 4 are choices draft 11 has now stated:
    - S1 names the size of Metric3D v2, so it prints 1.2 (D189);
    - L647 states the refit in every draw;
    - L651 counts all 25 true-camera runs (two rows).
- **The 49 still differing** are draft-10 rows whose method A1 found ambiguous. The twin keeps its other reading by design.

## The 1,058 numbers new in draft 11 (frozen list 6286a56: 558 to recompute)
- **Method:** 8 blind replicators on the default model. Positive control 3/3: three planted values, each flagged on its field. The blindness scan was clean.
- **Classes:** AGREES 439, DIFFERS 46, CANNOT 73. The CANNOT rows are mostly process facts and literature values.
- **Causes of the 46 differences:**

  | Cause | Rows |
  |---|---:|
  | Ambiguous text | 20 |
  | Redraw noise | 17 |
  | List error (a bound or "about" compared as a point) | 3 |
  | Source method differs from text | 2 |
  | Replicator error | 2 |
  | Data differs | 1 |
  | Source error (line 147) | 1 |

- **Counts that sit on a chance draw:**
  - Line 570, "76 of 101 runs": a low draw. The long-run rate is 83%.
  - "6 of 20 seeds": high. The long-run rate is about 16%.
  - X25's "3 of 17 verdicts change": 4 with most other draws.
  - "4 on cut photos": 3 with most other draws.
  - UniDepthV2-L's own-constant harm, [−5.9, .0]: on the edge.
- **Method sentences to add:**
  - The prediction interval at line 251 is on the Fisher-z scale. The raw-scale reading gives [−.17, 1.25].
  - Lines 309 and 733: the pair list fixed in advance has 13 pairs and leaves out the largest Depth Pro 2. By the paper's own words there are 16 pairs, giving 13 of 16.
- **Full table:** `DIFFERS_TABLE.md`, with the row, value, NUMBERS row and correction. The commands are in `diagnose/*/diagnosis.json`.

## Rerun after the front matter changes
- `I2_twin/rebind.py` and `I2_twin/bind2.py` with the stored quote bindings (`I2_twin/bind_d11/`) rebind the old rows in two minutes. Quotes that no longer match are listed.
- For a changed front, only those quotes and the front's new numbers need a new pass.
