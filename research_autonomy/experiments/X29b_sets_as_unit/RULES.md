# X29b rules: the set is the unit (fixed before any X29b number is computed)

Version 2, 2026-12-25, by X29's session (version 1 read by one fresh reviewer, `REVIEW_1.md`; every point answered in R§11). Brief: `BRIEF.md` (approved idea ML-1, team lead's triage, D163). Program: `code/x29b_sets.py`. A recount, not a test: **no pass and no kill**. Every set is exposed: numbers are tagged [E, P_cut] or [E, P_whole]. No model is run and no depth map or photo is opened. Token-efficient (PROJECT_CONTEXT/RULES §10): one fresh reviewer, one blind recount (the triage asks for it).

## 1. Question
Table 5 and the ledger of X29 redraw places *inside* seven fixed sets. Which of the paper's leads still stand if the seven sets themselves are treated as a sample of sets, and how wide is the range for a new set? Citable framing (lookups chat, Q-ML1): datasets as the sample, Demšar 2006 (JMLR 7, sec. 3); a paired t over J − 1 = 6 degrees of freedom, Boulesteix et al. 2015 (The American Statistician 69(3)); in vision, Kornblith et al. CVPR 2019. No metric-depth paper found gives an interval or test over datasets. The objection is named too: benchmark sets are no random sample of anything (Drummond 2006).

## 2. Data and reading (all committed; X29's reviewed and recounted readers, imported read-only)
- P_cut: `results/dimed_errors/errors_44runs.npz` and P_whole: `results/x22/records.jsonl.gz` (frame W, U and K, five re-run models; DIODE keeps its published errors), read by `experiments/X29_verdict_ledger/code/x29_ledger.py` (`read_cut`, `read_whole`; places = Table 5's blocks, checked against X6's partition; the premise trap is avoided there). The records are read from a byte-identical copy placed alone in a scratch folder.
- X25 (token part only): `results/x25/records.jsonl.gz` (sha256 78971d7f…64e1, `results/x25/SHA256.txt`), from a byte-identical copy alone in a scratch folder. Level "low" for every photo: frame L (cut) on the six re-run sets, frame W (whole) on all seven; on DIODE frame W stands for both feedings (the loader changes nothing there). Level "top" for every photo is the published cut error (P_cut) and X22's whole error (P_whole) (the main lead's note). A value is missing if e is None or not finite or n < .99 n_truth; missing photos are left out of that cell and counted; more than 1% of a set missing stops the token part.
- Photos are joined to npz rows by (set, id); places are always Table 5's blocks.

## 3. Comparisons (frozen list, 106)
Score of a column in a set: mean |x| with photos equal in a place, places equal in the set (Table 5). Columns: |e| of a run; "+c" = |e_MoGe-2 + .0407|; "own" = |e + k_s| with k_s the constant fitted on the other six sets (weighted lower median of −e, places equal, sets equal; `best_const` of `e28_without_diode.py`; in the usual interval fitted again in every draw, as Table 5); "avg4" = |mean of e| over MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L (Table 1's four, l.142); "avg5" = |mean of e| over MoGe-2, FoundationGeo-1.1, Depth Pro 2 L, UniDepthV2-L, UniK3D-L (section 5.1's five, l.140), **scored with photos equal within a set as section 5.1 prints it** (places are still what is redrawn; the paper's ends for these rows used npz places, the premise trap, so only their points are checked); "avg5run" = |mean of e| over the five models run on whole photos (S8, l.607).
- **Cut [E, P_cut] (83):** each of the 18 published runs of Table 5 over MoGe-2 with U, over +c with U, with own constants over MoGe-2 with own constant (U), and over MoGe-2 with K (72); .0407 over MoGe-2 with U and with K, and MoGe-2's own constant over MoGe-2 (U) (3); avg4 over MoGe-2 (U, K) and over MetricAnything (U); avg5 over MoGe-2 (U, K), over MetricAnything (U) and over the largest Depth Pro 2 (U); avg5run over MetricAnything (U) (8).
- **Whole [E, P_whole] (23):** the four re-run models with the same four columns (16); the three constant comparisons (3); avg4 over MoGe-2 (U, K) and over MetricAnything (U); avg5run over MetricAnything (U) (4).
- Each comparison carries its X29 row or paper place in `sets.csv` (column "where"), so the qualifier list maps to sentences. Not re-read: section 5.1's average over "the chosen models" (22.7%, a choice made per set), Table 3, and everything outside Table 5, 5.1 and S8.

## 4. Statistics for each comparison
- **Usual interval** (as Table 5 and X29): gain = 100 (1 − mean over sets of A / mean over sets of B), 2.5 and 97.5 percentiles over 10,000 redraws of places with X22's draws (`default_rng([20261223, j])`, j = the set's index). Class: ahead / behind / not shown.
- **Over sets** (the set as the unit): d_s = ln(A_s / B_s) per set at the data (no redraw); d̄ and the sample sd over the 7 sets; **95% t interval of the mean**, d̄ ± t(.975, 6) · sd / √7; reported as a gain 100 (1 − exp(·)) (the typical per-set ratio, a geometric mean: a different estimand from Table 5's ratio of averages; both are printed). Class over sets: ahead if the interval of d lies below 0, behind if above, else not shown.
- **New set** (description): the 95% prediction interval d̄ ± t(.975, 6) · sd · √(1 + 1/7), and its class.
- Also printed (description; additions beyond ML-1): the sets on which A is better (of 7); the exact two-sided Wilcoxon signed-rank p over the 7 sets (by enumeration of the 128 sign patterns; with 7 sets it cannot go below .0156, Q-ML1); the over-sets interval on the six sets without DIODE (t(.975, 5); own constants refitted on the other five, as Table 5's last column); a "contradicts" flag where the usual and the over-sets classes are decided in opposite directions (possible because the estimands differ).
- **The rule fixed first (ML-1):** a verdict whose usual class is ahead or behind and whose over-sets class is "not shown" gets the words **"on these seven sets"**. The program lists them. Over-sets classes are never used to strengthen a verdict.
- **Counts as the paper prints them:** of 18 runs, ahead of MoGe-2 with U ("5"), over +c ("2"), with K ("0"), with own constants ("the same two"), under the usual interval and over sets; on whole photos, the re-run leads (MetricAnything, UniK3D-L, FoundationGeo-1.1) and the K count of the four.

## 5. Positive control (printed beside the result; ML-1)
Thirteen pairs of a larger and a smaller size of one model, where the larger is expected ahead: MoGe-2 L/B/S (3 pairs), UniDepthV2-L/B/S (3), UniK3D-L/B/S (3), Depth Pro 2 L/B/S (3), MoGe-3 G/L (1); cut photos, U and K. Reported: how many are decided in the expected direction over sets (t interval of the mean), with the usual interval, and with the prediction interval. **Reading:** if over sets decides at least 7 of the 13 with U, the over-sets column can see real gaps and "not shown" there is read as a limit of seven sets, not as equality; if fewer than 7, the column is called underpowered and the words "on these seven sets" are proposed with that note. Description beside it: the same for the 28 pairs of the eight large models (Table 2's fixed list, `FIXED8`), and for the largest Depth Pro 2 against the three smaller Depth Pro 2 sizes.

## 6. Descriptions (no rule attached)
- **Leader on six wins the seventh:** for every pair of models in a pool and every held-out set, does the model with the lower mean error over the other six sets (sets equal) also have the lower error on the seventh? Share of the pairs x 7 cases, U and K, cut photos; pools: the eight large models (`FIXED8`, which holds the older Depth Pro), and the same without the older Depth Pro; the 13 size pairs beside it.
- **The set's own offset and the spread around it** (a diagnostic: it uses the truth): for a place p of set s, the offset is the places-equal mean of the signed e over the set's *other* places; the place's spread value is the mean over its photos of |e − offset|; a set's spread is the places-equal mean. Spread gain of each of the 18 runs over MoGe-2, U and K, cut (36 cells): usual interval (places redrawn, spread values fixed at the data) and over sets. The paper's candidate sentence (largest Depth Pro 2 with K, desk 20.2% [6.7, 31.6]) is checked.
- Also printed: per run, camera and set, the signed offset (places-equal mean of e) and the spread score (description; ML-1's "the set's own offset and the spread around it"). "Checked" for the desk sentence means: reproduced to .1, else the difference is printed.
- **Token part (ML-1's one blind part):** for each of the five re-run models, U and K, cut and whole (20 cells): the change between the low token level and the top level of each set's mean |e| and spread (X22's draws), and **D = the mean over the seven sets of (|change of |e|_s| − |change of spread_s|)**, draw by draw (formed set by set, so that shifts of opposite sign in different sets do not cancel; review point F3). A cell "spread moves less" if D's interval lies above 0, "more" if below, else not shown. D formed after averaging over sets is printed beside it. A pure per-set shift of e leaves the spread unchanged, so "less" follows by algebra for a pure shift; the part asks whether the token effect is close to one. An absent X25 record stops the part; a lost map (e None, not finite, or n < .99 n_truth) leaves the photo out of its cell, both levels, unless a place loses all its photos (then the part stops, because the draws would change).

## 7. Check before any number is read (Gate S; must hold, else stop)
- The usual intervals of the 88 comparisons that have an X29 base value (L04 to L07, L12, L16, L21; the 18 members of L01, L02, L03 and L13; L08's three, L11's four and L22's three) equal X29's committed `ledger.csv` (base) to 1e-4.
- The averages printed with X22's draws (`experiments/X22_table5_uncut/shared.out.txt`, S8): avg4 over MoGe-2, U, cut 29.7 [22.7, 36.4] and whole 24.4 [16.8, 31.5]; with K 7.3 [−3.1, 15.8] and 11.4 [2.4, 18.9]; avg4 over MetricAnything 11.5 [4.7, 17.5] and 11.2 [3.9, 17.5]; avg5run over MetricAnything 12.4 [7.4, 16.9] and 13.4 [8.2, 18.2]: point and ends to .1. Section 5.1's photos-equal points: avg5 over MoGe-2 33.3 (U) and 10.0 (K), over MetricAnything 15.6, over the largest Depth Pro 2 12.8: to .1.
- The own constants of each set (best_const on the other six) equal `Ctx.refit`'s constants exactly, and the mean of the per-set scores equals its row 0 to 1e-12 (all 19 runs).

## 8. Forecast (written before the run; **not blind** for the main table: ML-1's desk numbers and X12's pair counts are known; **blind** for the token part: X25's results are unread)
- Gate S holds: 95%.
- With U over MoGe-2, none of the five leads (DPH, MA, UK, FG, DP) holds over sets (desk: MA −.21 ± .36, DPH −.22 ± .38): 80%; at least four get "on these seven sets": 90%. The constant with U gets them (desk −.06 ± .10): 85%. avg4 over MoGe-2 (desk −.30 ± .42) gets them: 75%.
- Over +c, MetricAnything and the largest Depth Pro 2 get them: 85%.
- With K, the constant's harm holds over sets (it hurts on all seven sets): 60%; MetricAnything's and UniDepthV2-L's losses with K hold: 50%.
- Positive control: over sets decides 9 to 12 of 13 with U (desk 11) and 5 to 9 with K (desk 7): 80%. Large pairs: at most 2 of 28 decided.
- Leader on six wins the seventh: 55 to 70% for the large pools; above 85% for the size pairs.
- Spread: the largest Depth Pro 2 with K is ahead in the usual interval (desk) and not over sets: 75%; at most 3 of 36 cells ahead in the usual interval.
- **Token part (blind; with D formed set by set):** in at least 15 of 20 cells the spread moves less than |e| (the token effect is mostly a per-set shift): 60%; at least one cell "more": 25%.
- Averages: avg4 (Table 1's four) over MoGe-2 with U gets "on these seven sets": 70%; avg5 over MoGe-2 with U (33.3, photos equal) holds over sets: 55%.

## 9. What it cannot show
Seven benchmarks are not a random draw of sets (Drummond 2006); the over-sets interval assumes they are and is a statement about "sets like these seven". Seven sets give little power (positive control). For own-constant rows the seven d_s are not independent (each set's constant is fitted on the other six), which strains the t interval further. The three later sets are not used. Rows of other sections are not re-read. Nothing here is a method claim.

## 10. Run, records, budget
- Modes: `selftest` (made-up numbers), `dryrun <x22 folder> <x25 folder> <out folder outside X29b>` (reads the real records for their structure, replaces every error by made-up numbers before use, prints no real value), `run <x22 records folder> <x25 records folder>`. `run` stops unless this file, the program, X29's program and the two e28 programs it uses are committed and unchanged; it prints their sha256s, X29's `ledger.csv` and X25's checksum file, and git HEAD. Outputs written once: `sets.out.txt`, `sets.csv` (one line per comparison: where, photos equal, usual and over-sets values and classes, new-set interval, Wilcoxon p, sets better, six-set interval, the qualifier, contradicts, d per set).
- One run; repeated only for a program error (a CPU stop is one), named in RESULT.md. CPU at most .25 h (the program stops itself at 15 min); 0 GPU; 0 downloads.
- Blind recount by a fresh agent from this file and the raw files: the same class in every over-sets and usual cell, the same qualifier list and counts, the same control counts and token cells.

## 11. Review points and answers
One fresh reviewer read version 1 and the program (no numbers on real data; `REVIEW_1.md`, verbatim). All 14 points are taken over:
- F1 (blocker) avg4 held MoGe-2 instead of FoundationGeo-1.1: corrected to Table 1's four; S8's printed values gated (R§3, R§7).
- F2 avg5 printed photos equal: scored photos equal; its four printed points gated (R§3, R§7).
- F3 token D formed after averaging over sets could cancel opposite shifts: D is formed set by set; the pooled D printed beside (R§6). Changed before any token number exists.
- F4 per-set constants checked only through their mean: checked one by one against `Ctx.refit`'s constants (R§7).
- F5 only 16 comparisons gated: 88 now (R§7).
- F6 six-set interval of own-constant rows reused seven-set fits: refitted on the other five (R§4).
- F7 opposite decisions unflagged: "contradicts" flag and list (R§4).
- F8 absent records and draw changes: absent records stop the part; a place emptied stops it (R§6).
- F9 CPU limit and dependencies: own 15-minute stop writing to the output; all imported programs checked committed and printed (R§10).
- F10 dry run not in the rules; argument check: named (R§10); fixed.
- F11 offsets and spreads per set; "checked" undefined: printed per set; tolerance .1 (R§6).
- F12 mapping to sentences; averages left out silently: "where" column; avg5run over MetricAnything added; not re-read items named (R§3).
- F13 dependence of own-constant d_s; additions beyond ML-1 unmarked: both named (R§4, R§9).
- F14 self test coverage: per-set refit against `Ctx.refit`, and a pure per-set shift giving D above 0 with an unchanged spread, added.
