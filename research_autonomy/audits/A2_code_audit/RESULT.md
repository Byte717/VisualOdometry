# A2 RESULT: correctness audit of the code behind paper draft 10

Audit of `reports/PAPER_DRAFT.md` (draft 10) and the code that produced its numbers, 2026-12-24 about 23:15 EST to 2026-12-25 about 01:45 EST.
- Report only; no code outside this folder was changed.
- CPU only, stored data only, no download.
- Method: README.md. Map: MAP.md.
- Every value below comes from a reproduction script in `repro/`. Each script reproduces the printed value with the original logic first and then applies the fix. Its saved output is the `.out.txt` next to it.

STATUS (final, 2026-12-25): 14 confirmed defects, after a two-skeptic panel on each claim-changing item and three finder rounds.
- **Three change a verdict or a stated claim: B01, B14, B03.**
- 11 change a printed number only. B15 bundles four rule-reading defects of one audit.
- Two earlier "confirmed" items fell to the skeptics:
  - B02 is a false alarm;
  - B04 is an edge that holds in the exact limit.
- B06 is contested and kept as a note.
- The finder loop stopped after its planned cap of 3 rounds. Round 3b still found two minor count items, so the tail is not proven dry. See "Skeptic panel and further rounds".

## 0. What holds
- **Reproducibility of the main scripts.** Rerun from the stored data, these five scripts give byte-identical output:
  - `code/paper_numbers.py`, `paper_numbers_2.py`, `paper_numbers_3.py`;
  - `code/x12/e28_without_diode.py`, `e28_without_diode_2.py`.
  The out-of-repo `recount.py` behind CLAIM2_RULING.md (Table 5 columns 1, 2 and 4; the abstract's 7.9 and −15.3) is now preserved in `preserved/`. It too reruns byte-identically.
- **check_numbers.py:** 656 rows, 0 wrong.
- **Transcription.** The map checked 699 rows over every printed number of the paper. Only one printed value differs from its cited source at the printed precision: NYUv2 −8.2 [−15.4, −1.1] against N620 [−15.4, −1.2]. The paper's value matches CLAIM2_RULING, and the verdict is unchanged.
- **The headline numbers were recomputed independently by own code.**
  - The constant, cut: 7.9% (U) and −15.3% (K) (`repro/coordinator/const_check.py`).
  - All point values of Table 4 (C01 finder).
  - Table 1 with the two controls (C01).
  - The Gate 1 [F] numbers (C08).
  - The X22 verdicts on whole photos (L09).
  None of these changed.
- **No leak found in the unknown-camera arms of the whole-photo pipeline.** The L07 finder checked 18 code paths in x22/run.py, x17/steps.py and x16 and found no use of the true camera in U, apart from the documented loader cut.
- **No sign or log-convention error found** (L03: 22 paths checked). No leakage of the scored set into a constant fitted "on the other sets" (L04, L10).

## 1. Confirmed bugs, ranked by impact

### 1a. A verdict or a stated claim changes

**B01. "All published runs with the true camera come out too far on HAMMER" is false: 24 of 25.**
- `code/x16/same_photos.py:43` (also `code/x16/beside_constant.py:35`) picks the runs with the true camera by the `_withK` suffix.
- That misses `metric3d_v2` and `metricanything_depthmap`. DIMED has these two only with the true camera, without the suffix (`code/x4_constant.py` HAD_CAMERA; section 3.2 counts them as such).
- Printed:
  - S8 "The camera of HAMMER": "All 23 ... come out too far (+.104 at least, +.242 middle)" (N558, N566).
  - 5.5, bullet "The constant with the true camera": "HAMMER, ... where all runs with the true camera come out too far".
- Corrected: 25 runs, 24 too far. `metricanything_depthmap` comes out too NEAR on all 7 scenes (−.027 to −.235); the smallest value is −.144 instead of +.104. The middle, +.242, is unchanged.
- S8's "four that we have only with the true camera" becomes six. That also removes its clash with section 3.2's four.
- The HAMMER focal check (N555–N557) is unaffected.
- Found independently by two lenses (L05, L03). Repro: `repro/L05_index_names_1.py`, `repro/L03_log_sign_masks_1.py`.
- Bearing: X28 (HAMMER ruler) and the paper's "we do not know why" all K runs are too far on HAMMER.

**B14. S6 "Stays: the sign and the verdict of all else that we counted again" is false for X16 (Table S6 and S8), which was counted again without DIODE.**
- Source: `code/x16/same_photos.py:41,48-50`. Its committed output, `experiments/X16_benchmark_cutouts/same_photos.out.txt:21-26` and `:66`, prints the arm without DIODE. The paper's S6 lists (PAPER_DRAFT.md:540) name no S8 or Table S6 change. The HTML comment enumerates only E28 rows.
- **Verdicts that change without DIODE** (camera unknown, 3 sets, 191 photos, same seed):
  - Constant .0407 over MoGe-2, cut: printed 9.3 [4.5, 13.7], shown (N545). Without DIODE: 6.6 [−.4, 12.8], **not shown**. Many-draw limit [−.48, 12.89]; 0 of 101 seeds exclude 0.
  - The S8 sentence that with unknown camera the constant "helps in both ways" is therefore not shown in the cut way without DIODE.
  - Average of three over MetricAnything, uncut: printed 10.0 [−1.1, 19.7], open (N550, S8:617). Without DIODE: 21.3 [9.0, 31.7], **shown**. Limit [9.13, 31.83]; 101 of 101 seeds.
- **Printed signs that flip:**
  - Table S6, MetricAnything uncut U: 3.8 becomes −1.4.
  - Table S6, UniDepthV2-L cut U: −4.0 becomes 9.8.
- **Computed only by the repro (not counted again by the repo):** without DIODE, FoundationGeo cut beats MoGe-2 plus the constant, 23.8 [5.2, 39.2], 101 of 101 seeds. MetricAnything cut does so on the edge, 14.9 [.6, 27.3], with 76 of 101 seeds. This bears on S8's "Nor is one shown to beat MoGe-2 plus the constant with unknown camera".
- **Fix:** list these under S6's "Not shown without DIODE" and "Also changed", or limit "counted again" to the E28 rows.
- X16 is after the fact with no marks (D144), so no frozen seed or bar applies.
- The coordinator checked the values against the committed out file. Repro: `repro/T00_edge_register_1.py` (40 s).

**B03. S8: "the constant is shown to do harm on NYUv2 (uncut, true camera)" rests on one seed.**
- Source: `code/x16/beside_constant.py:21`, 10,000 draws.
- Printed: −30.5% [−69.9, −.3] (N563).
- Corrected: with 2,000,000 draws of the same 40 places, −30.5% [−69.2, .3]. 2.644% ± .011% of the draws are ≥ 0, 12.7 s.e. above the 2.5% line. The upper end is below 0 in only 6 of 20 other seeds.
- The verdict becomes "not shown (on the border)". X16 was analysed after the fact with no frozen rule (D144), so no registered seed protects it.
- Repro: `repro/L08_intervals_seeds_1.py`.

### 1b. A printed number changes, no verdict

**B05. S8 "What the averages hang on": the constants fitted on whole photos of the other sets are fitted once, then held fixed in every draw.**
- Source: `code/x22/after.py:31-34`, part 4.
- Every other "fitted on the other benchmarks" interval refits inside the draw: PN2 B4/B5, e28_2 own_constant, x4_constant K42.
- Printed: 17.6% [13.0, 22.7] (N627; also X22 RESULT.md:32).
- Corrected: refit in each of the same 10,000 draws gives 17.6% [11.5, 26.3]. The harm is still shown.
- Found by three lenses (L01, L04, L10). Repro: `repro/L01_resample_units_2.py`, `repro/L04_leakage_1.py`, `repro/L10_constants_fit_1.py`.

**B13. The constant is .04074357 in e28 and X16, but .0407 in the paper, the protocol and the other producers.**
- Sources: `code/x12/e28_without_diode.py:20` (CONST read from verdict.json); `code/x16/same_photos.py:38`, `beside_constant.py:28,31`.
- Table 5's first row therefore mixes .0407 (columns 1–4, from recount.py) with .040744 (last column).
- With .0407, same seeds:
  - Table 5, last column (N381): −17.2 [−23.0, −12.8] becomes [−22.9, −12.7].
  - Table S6 (N545, N546): [6.6, 18.5] becomes [6.6, 18.4], and [−30.3, −8.6] becomes [−30.2, −8.6].
  - S8: 50.1 [20.4, 88.2] becomes 50.0 [20.4, 88.0]; 36.5 [27.9, 44.7] becomes [27.9, 44.6]; NYUv2 [−69.9, −.3] becomes [−69.8, −.2]; ETH3D [−26.5, 14.0] becomes [−26.5, 13.9]; DIODE [−19.4, 3.3] becomes [−19.3, 3.3]; FG 10.0 [−6.3, 23.9] becomes [−6.3, 24.0], and −22.2 [−44.2, −4.2] becomes [−44.2, −4.1].
- No verdict changes.
- X22 and X17 use .0407 as frozen, so their numbers stand.
- Repro: `repro/L09_whole_photo_x22_1.py`.

**B07. Table S5 "What is left" and section 3.2 ("81% on DDAD"): the share divides an area on the turned camera's plane by an area on the original plane.**
- Source: `code/x16/cutouts.py:26`.
- Any single-plane measure (pixels, turned plane, or solid angle) gives iBims-1 91 instead of 90. DDAD becomes about 84 instead of 81, the authors' own real-loader median .8397 (X16 CHECKS.md:182).
- KITTI 59 and every other set are unchanged; "87% or more" still holds.
- Repro: `repro/C10_x16_x17_1.py`.

**B08. Table S6, last row (MoGe-2 mean signed error on KITTI) counts the 40 photos equally, not the 28 drives as section 3.1 says.**
- Source: `code/x16/same_photos.py:27`.
- Printed: −.182 | −.097 | −.001 | −.080 (N543, N544).
- Corrected: −.179 | −.097 | +.005 | −.079. The implied gaps then equal S8's X17 values (−.082, +.083); as printed they are −.085 and +.079.
- The true-camera cut value changes sign, but no claim rests on that sign.
- Found by two lenses (L02, C10). Repro: `repro/L02_weighting_2.py`.

**B09. S1, the seventh line without DIODE: `code/x12/e28_without_diode.py:107` uses `metric3d_v2`, while LINES (with DIODE) uses `metric3d_v2_vitg_withK`.**
- With one run throughout: 1.1% [.7, 1.7] becomes 1.2% [.8, 1.7], and 2.3% [1.5, 3.2] becomes 2.3% [1.6, 3.3] (N403).
- LINES' own `extra_leave.json` already holds 1.2 [.8, 1.7]. No verdict changes.
- Repro: `repro/L02_weighting_1.py`.

**B10. S1 common origin: `experiments/R2/a_dimed.py:14-16` counts Depth Pro and Depth Pro 2 as two families, but the paper's line table (and its wording in S1) makes them one line.**
- Merged: N025 −1.1 [−3.6, .8] becomes −1.5 [−3.6, .5], and N189 −2.3 [−4.5, −.3] becomes −2.5 [−4.5, −.8].
- No verdict changes. An alternative fix is to state the split.
- Repro: `repro/C08_r1_r2_gate1_1.py`.

**B11. 5.3, "FIORD with .22 of its .41": `code/paper_numbers_3.py:37-38` draws the closed form 2r²/(var a + var b) by Monte Carlo, and the seeded draw rounds the wrong way.**
- Exact value: .2254, which prints as .23 (N436 ".56, .22, .56").
- Repro: `repro/C04_pn3_truth_1.py`.

**B12. Table 2, Wanderland: "Single photos run ... to .16 too near" should read .17 (N438).**
- `code/paper_numbers_3.py:52-54` leaves out stable.md's 10%-scatter reading of photo 1 (−.14 to −.17). The 10%-scatter readings of the other notes are included.
- Repro: `repro/C04_pn3_truth_2.py`.

**B15. Section 5.6, the power audit: "43 tests ... 31 ... That is 72% ... 17 of these 31 ... 14 of the 43" (N637–N639, N650, N651).**
Four defects in how the audit (`reasonedIdeas/other_directions_checks/power_audit/`) applied its own frozen RULES.md. Each is shown alone, with the audit's own `unit_class`:
- (a) `units.json:4` merges the separately ruled R3 ideas shared-bias-1 and error-model-1 into one unit, against RULES item 1. Effect: 44 tests, 32 informative, 72.7%, 15 against the idea.
- (b) The four gate stops (R4.B1–B3, K44) are counted as kills, though no frozen selection step picks them: their records say "stopped", not killed or failed. `classify_out.txt` has its own n = 39 block. Effect: 39 tests, 28 informative, 71.8%, 11 against the idea.
- (c) R2.D is scored against a bar of 0 that no rule registered; the blind recount said "unreadable". Effect: 30 informative, 69.8%, 16 stand-ins.
- (d) R3.sweep.1: `classify.py:27-34` ORs the two halves of one AND kill clause. Effect: 30 informative, 69.8%.
- All four together (coordinator's arithmetic, since the units are disjoint; not run as one script): about 27 of 40, 68%.
- No verdict changes. Every reading stays under the 80% mark, so "the count of rejections does not stand" holds.
- Repros: `repro/T01_power_audit_extraction_{1,2,3,7}.py`.

**B16. Table 6, row 1 (N115): "26 rejected, 5 unclear, 1 test not valid, 1 passed its first test".**
- These are the checkers' final verdicts (R3_explore/RESULTS.md:2, "Verdicts are the checker's"). In four records they overrule the written kill rules, which the frozen R3 rules made binding.
- Checking against the written rules:
  - driver-6 met its rule;
  - weak-supervision-1 survived its kill at sd > .08 with .0796;
  - distillation-1's rule does fire;
  - driver-5's written kill did not trigger.
- By the written rules: 26 rejected, 3 unclear, 1 not valid, 3 passed (distillation-2, driver-6, weak-supervision-1). Strictly: 26 / 2 / 1 / 4.
- Even if every checker overrule on test design is allowed, weak-supervision-1 alone makes at least 2 passed.
- Row 2 of Table 6 discloses its overrule; row 1 does not. FINAL_REPORT section 7.2 discloses it.
- No verdict changes. Overlaps A3 F075 at the claims level.
- Repro: `repro/T05_table6_tallies_vs_records_3.py`.

**B17. Section 5.6: "We looked 279 times at the judging half; 147 of these looks were checks by a second agent" (N117, N118).**
- 279 and 147 are line counts of `judge_log.jsonl`.
- The records themselves name at least 5 judge-half reads made outside the log:
  - weak-supervision-1's deciding score;
  - the deshrink slopes;
  - relief's rerun;
  - the second check of intervals;
  - privileged-focal's reads.
- Corrected: at least 284 looks and at least 150 checks; the exact count cannot be recovered. FINAL_REPORT says "the log holds 279 looks"; the paper turned that into "we looked 279 times".
- No verdict changes; the caveat about many looks only gets stronger.
- Repro: `repro/T05_table6_tallies_vs_records_4.py`.

## 2. Edges: verdicts that sit within Monte Carlo noise (not flipped, or protected by a frozen rule)
| Number | Printed | Many-draw limit | Status |
|---|---|---|---|
| 5.5 / S8: UniK3D-L over MoGe-2, whole, U (X22) | 9.5 [−.0, 18.1], "not shown" | [.1, 18.0] (8M draws; 2.387% ≤ 0) | Seed frozen by X22 SPEC.md:26. The paper already says "only just ... 18 of 20 repeats", so the abstract's "1 of 3 rerun leads is clear" hangs on this seed. The map flagged that the abstract and section 1 do not say so. |
| S5: MoGe-2 ViT-B, U, DIODE scenes as places, "no longer clearly trail" | −10.25 [−21.27, .09] | [−21.47, −.00]; 2.497% ± .006% | A true knife edge; neither confirmed nor refuted |
| Table 5 note: UniK3D-L own constants | 10.2 [.1, 19.0] | B5 with 4,000 draws gives [−.0, …] | Already disclosed ("within the noise of the draws") |
| Table 5 note: UniK3D-L over MoGe-2, without DIODE | 11.5 [−.3, 22.0] | seeds vary around 0 | Repo documents the seed spread (E28_trace.md); no caveat in the note |
| S5 comment, unprinted: MoGe-2 ViT-B, K, DIODE scenes | −11.86 [−25.70, .02] "open" | upper end −.051 (2M) | The comment's "clearly behind to open" is wrong; nothing printed |
| S5: average of five over the largest Depth Pro 2, U, without ETH3D (was B04) | 11.9 [.2, 22.8], counted as shown | Exact limit (full enumeration and FFT; 2.49960% ≤ 0): 11.86 [+.0004, 22.8]. A second skeptic's 260M conditional draws: 2.5007% ± .0007%, lower end −.0008 ± .0008. 17 of 40 single seeds give "shown". | "Shown" holds in the exact limit by .0004 points. Not a bug: both skeptics refuted the flip. The paper should say "ETH3D: on the edge". Repro: `repro/skeptic/B04_s5_eth3d_leaveout_seed_{0,1}/`. |
| Table 5 note: "eight smaller sizes, all worse than MoGe-2 without the camera" (UniK3D ViT-B) | no interval printed; recount −12.6 [−26.3, −.3], PN2 B5 −12.6 [−26.0, .4] | [−26.45, −.04] (2M draws; 97.54% ≤ 0) | Holds. The note attaches the interval condition only to "better". Repro: `repro/T00_edge_register_2.py`. |
| Table 6 last row: five focal corrections make MoGe-2 "less steady" (stage_a_a, A(.25)) | upper end −.00013 | holds in the limit | Holds. SPEC rule 9 (5% of width) does not reach this sentence. |
| S8 (unprinted): MetricAnything cut over MoGe-2 plus the constant, U, without DIODE | not printed | 14.9 [.6, 27.3]; pooled [.18, 27.47]; 76 of 101 seeds | Context for B14 only. |
Recommendation: for every verdict-bearing interval whose end lies within about 3 Monte Carlo s.e. of 0 or of its bar, report the pooled-seed or exact value, or call it "on the edge". The round-3 edge register swept PN, PN2, PN3, ND, ND2, last_checks, X16, X17, X22, the recount and the JSON gate sources. Every edge it found is in this table or in B14.

## 3. Real but no printed change (text and provenance fixes)
- **RELLIS-3D places are 20 time blocks inside 5 drives** (paper_numbers.py:41). Section 3.1's rule would make them drives. The unit was fixed before scoring (R2 PANEL.md, with a warning), and 4.2 and Table 1 say "20 blocks". But with drives as the unit, the Table 4 RELLIS-3D c_place verdicts move: U [.04, .93] (shown) under one counting, K no longer above 0 under another. Say in 3.1 and in Table 4 that RELLIS-3D places are time blocks.
- **Round-3 idea tests split NYUv2 and DDAD photo by photo into tuning and judging halves** and redraw single photos (R3_explore/lib.py:84, 129-131), while 5.6 says the photos were split "by scene". Rebuilt with blocks, no Table 6 count and no power-audit count moves. The sentence in 5.6 and the list in S5 are wrong.
- **ray_axis_made_up (S6) counts only the 499 of 562 wall pairs that give an answer**, while the paper says "of all wall pairs". With every pair that has an answer, the median and quartiles are unchanged.
- **Narrow-lens check without DIODE** (e28:149) uses photos-equal counting, while the stored check counts places. .076 against .074; not printed differently.
- **Citation gaps:** about 100 values with a missing or wrong source tag (`data/map_mismatches.md`). Among them: RELLIS-3D .234 to .479 is cited to PN part 2, which does not print it; the CLAIM2 DDAD c_place is shown as +.50 against the paper's .49 (exact .4945).
- **Verdict-bearing counts that no NUMBERS row checks:** "5 of 18" on seven sets; "seven of ten" and "four" with K in 5.3.
- **Provenance outside the repo** (MAP.md):
  - CLAIM2_RULING (Table 5) and lines_A (Table 3) scripts lived only in another session's /private/tmp. They are now preserved here, but should move to `code/`.
  - `odds_exposed_errors.json.gz` (the truth-scatter input of Table 4) has no writer script.
  - .0469 (S3) has no derivation in the repo.
  - N443 needs pickles kept outside the repo.
- **B06 (contested; kept as a note).** S3: "The best constant in hindsight would bring 8.5% [4.6, 12.5]" holds the hindsight constant (.0612) fixed in every draw.
  - Source: `code/c1_score.py:75`.
  - Refit in each draw, as K42's hindsight column does: 8.5% [5.1, 12.9]. The constant itself varies from .045 to .077 across draws.
  - One verifier (L10) called this a false alarm. Its argument: the sentence reads as what this in-sample constant brings, and the code documents "reported only".
  - No verdict changes. Repro: `repro/L01_resample_units_4.py`.
  - Skeptic panel: split 1 to 1. The fixed-constant reading is the documented one (Amendment 5.4; FINAL_REPORT names .0612; the code says "reported only"). Suggested: say that the interval holds the constant fixed, or print [5.1, 12.9].
- **Repair-trial odds, 5.2 "about 1.5% of cases (.1 to 8%)" (N443).**
  - The 1.5% is the mean of two seeds of `judge_checks/chance.py` (JUDGE.md:23). The many-draw limit of the same code is 1.7% (pooled seeds 1–8: .0170; per seed .0137 to .0209). The ends .1% and 8% are unchanged.
  - Also, foot-fault hits are drawn per ruler group (`chance.py:13`), while the paper calls it a shift fixed to the scanner. Drawn per lens set: 1.9% (ends .2%, 8%).
  - "About 1.5%" against 1.7 or 1.9 is within the paper's "about". Repros: `repro/T02_repair_trial_odds_{1,3}.py`.
- **Table 6 row 9: "all five only explain something or opened a further test".** It leaves out that X4.K1b also killed X1.7 by its registered rule and closed the swapper (K1b AMENDMENT_1.md:39, RESULT.md:14,34). The counts are unchanged. Repro: `repro/T05_table6_tallies_vs_records_2.py`.

## 4. Plausible but unconfirmed (stored data cannot decide)
- **"Average of N models" on the seven benchmarks** is the mean of the members' per-photo signed errors e, not the e of the averaged log-depth map (r10_dimed.py:118; e28). The median is not linear, so the two differ. On Gate 1, where both exist, they differ by .01 points (U) and .6 points (K). The DIMED per-pixel maps needed for the seven sets are not on this Mac. The paper does not say which is meant.
- **Table 2 walk, ".045 to .058 by the measure of our plan":** this rests on ways.md only. stable.md's plane reader could raise the upper end to between .065 and about .087. Not determinable from the rounded notes.
- **Table 2 truck time, "at most .005 either way":** stable.md's per-photo lateness readings (−.001 to −.032) are per photo, not per place. Unresolved.
- **80.3% (Table F.1 of [1] without DIODE)** comes from shares rounded to .1. The exact value lies between 80.228 and 80.282, so 80.2 or 80.3. Needs the counts of [1].
- **.0469 (S3 and Table S1, the refitted constant)** has no derivation in the repo. FAIL holds either way.
- **"7 to 11% of the views" (S3)** cannot be checked. The stored all-view shares are 8.0 to 10.9%, on a different denominator.
- **Gate 1 arms are scored from saved maps of at most 1024 px** (float16, nearest; g1_predict.sh:4), not at full resolution as Amendment 2 says. Expected below the printed precision.

- **Repair trial, trucks, makers' truth arm.** `chance.py` scores part (b) as if it found the whole height fault. JUDGE.md section 3, gate.md:53 and N452 say that (b), as coded today, misses it. The row "(b) as coded today" would read .086 instead of .07, but that row is not printed. The 12 filed lines reproduce byte for byte.
- **X14 "misfit that matters" (S7, Table S4, 5.3; N477–N499).** It is sized from the spread of single photos (`size.py`, as the frozen SPEC says). The Table 4 truth scatter it is compared with is a spread of place means. The direction is known: the printed px are lower limits. Not determinable without per-place truth errors.
- **X14 sparse reader.** Moved laser points that land outside laser coverage are dropped, so up-moves on road sets may be understated. The printed px change only if the understatement is at least .0024 to .010. The only evidence is synthetic.

## 5. False alarms (checked and cleared)
- ETH3D hash split in paper_numbers.published(): it drops exactly the three locked scenes.
- X22 judge: places for NYUv2 and DDAD are blocks (via e28 read_public), not photos.
- DIODE c_place with K "lies below 0" (scans as places): this is the documented unit; S5 gives the scene recount.
- Weighting behind .0407 (7 stop families equal; CARLA's one stop place carries 1/7): this is the default counting of 3.1.
- UniK3D 9.5 [−.0, 18.1]: the seed was frozen before the run, and the paper discloses the edge (see section 2).
- X22/X17 use the rounded .0407: frozen in their SPECs. The defect is the other way round (B13).
- 5.4 ".0407 still brings 7.1%" on the published run: the passage says so.
- FIORD A8 exact quantile rule: standard inverse-CDF, as documented.
- B9 RELLIS-3D unit: fixed before scoring (see section 3).
- Table 2 trucks "1.9 to 8 cm": the 1.9 is a different reading than the finder thought.
- UniK3D without DIODE seed spread: documented in the repo (see section 2).
- 7.6 (own run) against 7.9 (published run): stated in the Table 5 note.
- "22.7% with the true camera for both": the two controls are separate, as written throughout.
- DIODE width shares not applied to the S5 K verdicts: documented in S6 (everything with K at 1,321 px).
- last_checks part A uses only the free-fit width: defined before the run (N508).
- X14 count.py share of the mean notes: agrees with the SPEC where it matters; the words are unchanged.
- Table S5 "DDAD: most of the loss from the turn": computed in CHECKS.md B(b).
- Table S5 ETH3D turn ".3": the 3-decimal recount gives .255.

- **B02 (withdrawn after the skeptics): Table 6 row 2, "Both halves of ETH3D ... reached it, a pass by the letter".** Both skeptics refuted it.
  - The registered bar (R2_directive.md:68: neither L2 nor L3 cuts |e| by 15% or more in at least one indoor and one outdoor family) also accepts arm L2. L2 passes ETH3D-indoor clearly, at 28.9 [15.4, 44.2]. The seed-fragile L3 interval (30.8 [.6, 49.5]; exact [−3.0, 49.5]) therefore does not decide the sentence.
  - The 2,000-draw seed was committed in `gates.py` before scoring.
  - Repro and votes: `repro/L01_resample_units_6.py`, `repro/skeptic/B02_*`.
- **Power audit, three candidates (round 3):** K25 kept as one unit (one test ID, both arms killed: consistent with RULES item 1); K23.D counted as a kill (RULES' own mixed-row example names it); the R3.sweep.6 proxy flag (a unit-level flag, allowed by RULES:40); the driver-5 kill (its added reading was frozen in PLAN before the judge run).
- **Repair trial, "share quite unknown" drawn from Beta(2,1).** The code does what its comment says; the label means dropping the point mass at "all".
- **ETH3D relief and relief_2 as one place (round 3b, four candidates).** The paper defines a place as a published scene (PAPER_DRAFT.md:77). Places smaller than one location are a stated choice (DIODE scans, time blocks), and X18S1 RULES.md:130 records this as a known limit. No mismatch between code and text.
- **Table 6 row 9, X10.K53 counted as "met a mark".** Its SPEC had a registered threshold (gain ≥ 5%, interval above 0), and the result met it.
- **Table 6 last row, stage_a_a "less steady".** It holds in the limit (see section 2).

## 6. Coverage
- **Map:** 699 rows, 8 agents.
- **Round 1:** 10 concept lenses, 21 candidates (22 verdicts; one was split in two); 11 CONFIRMED, 4 real with no printed change, 1 UNCONFIRMED, 6 false alarms; 205 cleared checks.
- **Round 2:** 10 script groups, 29 candidates; 6 CONFIRMED (3 of them repeats of round-1 bugs), 5 real with no printed change, 7 UNCONFIRMED, 11 false alarms; 178 cleared checks.
- **Round 3a** (critic targets: power audit, repair-trial odds, X14 size units; plus one edge-register sweep): 16 candidates; 5 CONFIRMED, 3 real with no printed change, 3 UNCONFIRMED, 5 false alarms; 54 cleared checks.
- **Round 3b** (critic targets: ETH3D relief as one place, Table 6 tallies against the records, stage_a_a): 9 candidates; 2 CONFIRMED, 1 real with no printed change, 6 false alarms; 37 cleared checks.
- The cleared-check lists (what each finder read and found right) are in `data/round1_workflow.json`, `data/round2_workflow.json` and `data/round3_workflow.json`, field `checked_ok` (round 3: `rounds[i].res[j].found.checked_ok`).

## Skeptic panel and further rounds
**Skeptic panel.** Two independent skeptics per claim-changing bug, each told to refute it. They used fresh code in `repro/skeptic/`. Under the owner's token pacing of 2026-12-25, the panel was limited to bugs that change a claim.

| Bug | Votes (refuted) | Outcome |
|---|---|---|
| B01 HAMMER "all too far" | 0 of 2 | upheld |
| B02 Table 6 ETH3D "pass by the letter" | 2 of 2 | withdrawn: false alarm (the bar's L2 arm; seed committed) |
| B03 S8 NYUv2 "shown to do harm" | 0 of 2 | upheld; 10M draws give [−69.2, .4] |
| B04 S5 without ETH3D | 2 of 2 | withdrawn: an edge, "shown" in the exact limit by .0004 |
| B05 X22 constants held fixed | 0 of 2 | upheld |
| B06 S3 hindsight constant | 1 of 2 | contested; kept as a note |
| B08 Table S6 KITTI photos equal | 0 of 1 | upheld (the second vote was cut by the pacing change) |

B14 changes a claim, but it was checked by the coordinator rather than by a panel. Its numbers are printed in the repo's own committed `same_photos.out.txt`, and its many-draw limits are decisive (0 of 101 and 101 of 101 seeds). The other number-only bugs (B07, B09–B13, B15–B17) had one verifier each, per the pacing rule.

**Rounds.**
- Workflow runs: `wf_24a27596-c88` (stopped at the pacing change; finished skeptic results kept in `data/skeptics_partial_run1.json`) and `wf_b13e3b94-070` (lean).
- The finder loop was capped at 2 rounds after the panel. Round 3b still returned two CONFIRMED items, both minor counts (B16, B17), so the loop did not reach a dry round.
- Areas no finder has read in full, as the critic picked them: the remaining R3 idea records against their own rules (only Table 6 rows 1 and 9 were checked), the X14 size scripts beyond the two unconfirmed points, and FINAL_REPORT-only numbers that the paper does not print.

## Addendum: round 4 (final, 2026-12-25)
The team lead approved one last lean round on the unread areas named above.
- **Setup:** workflow `wf_52a2cd69-0b0`; data in `data/round4_workflow.json`.
  - Three finders on a cheaper model, covering: Table 6 rows 2–8 and 10 plus Table 7, checked against each test's own record; the X14 scripts (table.py, size.py, count.py); the printed numbers whose source is a hand-kept record.
  - One skeptic for each claim-changing candidate.
- **Result: no new defect. The round is dry, and the audit stops here.**
  - Table 6 and Table 7: 0 candidates; 10 cleared checks. Each row matches its record and its frozen rule.
  - X14: 0 candidates; 13 cleared checks. Units, counts, outcome words and odds agree with result/table.txt, units.json and the SPEC.
  - Hand-kept numbers: 2 candidates; 14 cleared checks.
    - Locked-photo disclosure, S4 (PAPER_DRAFT.md:505, :359): it says three cases, one with all 81 photos; the records show four cases, two with all 81. The skeptic upheld it. It is not new: the lead already filed it as D182, from audit A1.
    - S4's list of numbers written after the halt (PAPER_DRAFT.md:510) does not name the 43-test audit paragraph of 5.6. The skeptic refuted this as a claim change: the next S4 bullet already discloses the whole-photo and S8 numbers. What is left is a nit.
- Final count stays at 14 confirmed defects (B01, B14 and B03 change a claim), plus one nit.
