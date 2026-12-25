# A1-I1 RESULT: load-bearing method fields. PASS

2026-12-25. Rules were frozen at 50cfe07 before adjudication. The program is `i1.py`; its output is `i1_result.json`.

- **Verdict: PASS. Ten method fields carry every admissible reading that matters; free text is needed for 1 of 367.**
  - Of 765 alternative readings (762 recorded plus 3 planted), plus 160 percentile variants, 587 were judged admissible by one blind adjudicator.
  - 367 of them change a printed digit or a verdict, on 231 rows. Only 1 needs a free-text field (0.3%; the limit was 10%).
  - 42 of the 43 diagnosed method rows map to a field (98%; the limit was 95%).
- **Controls: all pass.**
  - All 3 planted readings were ruled inadmissible, and so was `rellis_nocomp`.
  - The known cases were each flagged in their field: aggregation (L257) in F2, refit (L287) in F8, share rule (L536) in F9.
  - No percentile-definition variant flips a verdict.
  - Recount of 10%: 89% agreement on admissibility and 84% on field (76 readings); 3 of 4 diagnosed rows agree. Reliable (the bar was 80%).
  - The blindness check of both transcripts found no forbidden file opened.
- **Verdict words that flip under an admissible reading** (19 readings, 6 clusters). Each is closed by one method sentence (CARD.md):
  - **(1) Table S7 "whole minus cut" and line 298:** the paper does not say the draws are paired. Unpaired draws open all 10 intervals.
  - **(2) Line 647:** the camera is not named. Under the unknown camera, the "harm at .02 and .06" and FoundationGeo's change flip sign.
  - **(3) Own-constant criterion:** with a mean instead of the weighted median, UniK3D-L's 10.2 [.1, 19.0] includes 0.
  - **(4) Line 257:** aggregation over sets.
  - **(5) S1 common origin:** the covariates.
  - **(6) Table 4 HAMMER c_place .77 [.04, .94]:** "all possible draws" read as unweighted multisets opens the interval, and the abstract's "five of seven" would become four. With multinomial weights (all nⁿ equally likely redraws) it holds.
- **Digit changes are widespread:** 367 readings on 231 rows. The paper's method section needs the 10 sentences of CARD.md. With them, every recorded admissible reading is fixed.

Files:

| File | What it holds |
|---|---|
| `RULES.md` | The frozen rules. |
| `i1_extract.py`, `items_blind.json`, `diag_blind.json`, `values.json`, `plant_key.json` | Inputs to the adjudication; the plant key was sealed until the program ran. |
| `adjudication*.jsonl`, `recount*.jsonl` | The adjudicator's and the recount's judgements. |
| `i1.py`, `i1_result.json` | The load-bearing test and its output. |
| `CARD.md` | The method card. |
