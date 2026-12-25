# X18 review 1 of 2 (fresh agent, code against rules), returned 2026-12-24, before anything was scored

Saved word for word from the reviewer's report. Answers: RULES.md §11.

---

# X18 review 1 of 2: RULES.md and code/x18_ladder.py, before anything is scored

**Summary.** I found no BLOCKER in the code as written. Every rung, sign, weight, index trick and mark that I traced matches RULES.md (list at the end). The problems are in three places:
- **The P_whole reader** does not use X22's own rule for which photos count.
- **Program and rules disagree** on one drop rule.
- **Wording an independent recount would read differently**, plus two design points in the controls and intervals that could change a verdict.

I added up no real error value. I ran only `selftest` (exit 0) and `dryrun` (twice, output in `/private/tmp/x18_review1_dry.txt` and `/private/tmp/x18_review1_dry2.txt`). I also ran throwaway tests on made-up numbers in `/private/tmp/x18r1/` (`t1.py` to `t5.py`; structure-only checks in `struct*.py`).

## Findings

**1. MAJOR: `read_whole` does not apply X22's rule for lost photos (R§2.3, code lines 98-110).**
- **What is wrong.** X22's SPEC C4 says a photo is lost if a model "covers less than 99% of the measured points". `code/x22/judge.py::value()` returns None when `r['n'] < .99*r['n_truth']`, and X22 leaves such photos out of every arm. `read_whole` keeps any finite `e`, so X18's P_whole photo set differs from X22's.
- **Failure shown (`/private/tmp/x18r1/t4.py`).** A made-up KITTI record with `n=900, n_truth=1000` is kept by X18; judge.py would drop the photo for all arms. With up to 1% of a set lost, Gate W can still pass within ±0.1 while X18 scores a different photo set than the one X22 defines.
- **Fix.** In `read_whole` treat `e` as missing when `e is None or n < .99*n_truth`, with fields `n` / `n_truth` as run.py writes them. Write this into R§2.3. Also say what happens when more than 1% of a set is lost: X22 counts that as a control failure (C4). I suggest "no P_whole result for that set" or a stop.

**2. MAJOR: whole mode neither hashes the X22 inputs nor checks that X22's RESULT.md is committed (`header`, `main`).**
- **What is wrong.** `header()` hashes only the npz, the place file and the four Gate 1 files. The brief asks for "the sha256 of each input", and R§8 says the same. The X22 `*.jsonl` files are inputs in whole mode. R§2.3 also says X22 records are read only after RESULT.md is committed, but nothing checks it.
- **Fix.** In whole mode, print the sha256 of every `*.jsonl` read. Print the git status and sha256 of `experiments/X22_table5_uncut/RESULT.md`, and stop if it is not committed.

**3. MAJOR: R§4.6's drop rule contradicts the code and the rules' own examples (R§4.6 vs `arms_b`).**
- **What is wrong.** R§4.6 says "A set with n or fewer places besides p cannot give n labels and drops out". Read literally, FIORD (3 other places) drops at n = 3. The code drops only when `S.P-1 < n`, so FIORD is kept at n = 3 (the dry run prints "R5(3 …) sets ZEDD, RELLIS-3D, FIORD"). R§4.6's own examples and R§5.4.4 ("FIORD drops out at n = 5 and 10") agree with the code. The brief also says "where n exceeds the places left".
- **Effect.** A recount from R§4.6's sentence gives different later-set R5(3) lines.
- **Fix: wording.** "A set with fewer than n places besides p (P − 1 < n) drops out of R5(n) and of every arm compared with it. FIORD (4 places) stays in at n = 3, where every draw uses all three other places."
- **Fix: printed note.** The ladder note "(fewer than {n + 1} places elsewhere)" (line 381) is wrong. Make it "(fewer than {n} other places)".

**4. MAJOR, ambiguity: does "without HAMMER" / "without RELLIS-3D" also drop that set from the pools? (R§5.4.4; `secondary_b` lines 356, 360.)**
- **What the code does.** HAMMER stays in the pools that give c0, s2 and k for the other six sets. RELLIS-3D stays in the nine-set pools of ZEDD and FIORD. Only the average over sets changes.
- **Why a recount would differ.** The paper's precedent ("without DIODE … fitted on the other five", Table 5 footnote) drops the set from the fit too. R5(shrunk) and R4c lines would then differ.
- **Fix: wording.** "Leaving a set out changes only the average over sets; c0, s2 and k of the remaining sets keep their pools (the other six DIMED sets; the other nine)." Or the opposite, but say which.

**5. MAJOR, ambiguity: how the bootstrap is drawn when only some places are kept, and in which place order (R§3).**
- **What the code does.** `boot` draws afresh: `default_rng([20261223, j]).multinomial(P_kept, 1/P_kept, 10000)` over the kept places in sorted index order.
- **The other reading.** "The kept places are redrawn, with the same generator" can also be read as restricting the 28-drive draws to the 19 kept drives.
- **Why it matters.** Test A's marks (G lower end > 0, negative-control lower end > 0) and Test B's marks depend on interval ends. R§8 requires identical verdicts in the recount, so a reading difference near 0 breaks the recount.
- **Fix: wording.** "Places of a set are indexed in sorted order of their label. Weights W = rows of `default_rng([20261223, j]).multinomial(P, [1/P]*P, size=10000)`, with row 0 all ones. When a comparison keeps P' < P places, W is drawn afresh with P' in place of P, over the kept places in sorted label order. It is not a restriction of the P-place draws."

**6. MAJOR, design: the intervals for R5 (and R4c-LODO) are understated, yet "only a KILL is decisive" (R§3, R§4, R§5.4.2).**
- **What is wrong.** R§3 holds each photo's expected R5 error fixed in the redraws. The label pool is not redrawn and the constants are not refitted. For HAMMER (7 places) and ETH3D (10), a place's R5 value is driven by the other 6 to 9 places, so most of the uncertainty is left out. R§3 says so ("somewhat narrow"). But a narrow interval makes KILL (upper end < 5) easier as well as PASS, and the rules call a KILL decisive.
- **Failure scenario.** A true gain near 3 ± 4 with the pool variation included, shown as 3 [1, 4.8] without it, gives a "decisive" KILL.
- **Fix.** Either recompute R5 inside the redraws, drawing labels from the redrawn places; fewer label draws (for example 200) and fewer redraws would keep this affordable. Or state in R§5.4.2 and R§4 that a Test B KILL holds only with the label pool held fixed and is not decisive by itself. The same point, smaller, applies to R4c-LODO's k being fitted once.

**7. MAJOR, deviation of substance: Test A's positive control cannot fail (R§5.3.3, `test_a` lines 293-300).**
- **What is wrong.** Under the rules' reading (share not carried = 1 − Σcarried/Σadded), a per-drive plant cancels exactly in same-drive anchors. The dry run prints "carried +0.0e+00 (largest 0.0e+00); share not carried 1.000". So Test A has no positive control of power: "no verdict" can only come from the negative control.
- **The other reading.** The brief's "R6(3) must remove at least 80% of the added error" is, as a positive control, most naturally the power reading, (R4c planted − R6 planted)/added. That reading can fail when anchor noise is large. The rules print it, and the power share, only as description.
- **A further change.** The brief's "on average" (mean of per-plant ratios) became a ratio of sums. The rules do not say so; it is sensible, because the dry run had a plant with added error −0.0029.
- **Fix.** The team lead should approve this reading explicitly. Write in R§5.3.3: "This control cannot fail for correct code; Test A has no control of power." Alternatively make the power reading the deciding control. Name the "ratio of sums" change.

**8. MINOR: the "lower weighted median" is not always the lower one at exact ties (R§3, `wmed` line 148).**
- **Demonstrated on made-up numbers (`t2.py`, `t3.py`).** With P equal weights 1/P, `wmed` returns the upper median for P = 20, 50 and 100 (index 10, 25, 50 instead of 9, 24, 49); with integer weights it returns the lower one. Two equal-weight sets split exactly at half (`k_pool` of a set at 0 and a set at −1) return 1.0, the upper value.
- **Where it could matter.** In iBims-1 (100 × 1 photo) and ZEDD (46 × 1), the per-set oracle hits exact ties; those scores are not affected, because mean |e − c| is flat between the two medians. A constant fitted on other sets and then used elsewhere would be affected (R4c, c0, R2, LODO) if a pool ever ties exactly; that is improbable but untested.
- **Fix.** Compute the cumulative weights in exact integer or rational form, or compare with a relative tolerance (`q >= q[-1]/2*(1-1e-12)`). Or write in R§3: "ties exactly at half fall where floating point puts them, as in best_const".

**9. MINOR: FIORD's place order differs from Table 5's code, although R§3 claims Table 5's order (R§3; `Set`, `read_gate1`).**
- **What is wrong.** Table 5's `read_three` orders places as they first appear in the file. For FIORD that is not sorted order (structure check: zedd and rellis are sorted, fiord is not). X18 sorts.
- **Effect.** FIORD intervals differ from what the "Table 5 order" would give. They are secondary lines only.
- **Fix.** Say "sorted label order for all ten sets", per finding 5.

**10. MINOR: seed collisions.**
- `other_day` uses `default_rng([20261224, 2, a])`, the same stream as ETH3D's label generator `[20261224, 2, p]` for a = p in 0..9.
- The Test A plants use `[20261224, 3, t]`, the same stream as iBims-1's label generator `[20261224, 3, p]` for t = p in 0..99.
- **Effect.** Harmless: the streams feed different tests.
- **Fix.** Give R6, other-day and plant draws their own first key, for example `[20261224, 100+k, …]`, and update R§3 and R§4.

**11. MINOR: printed output is missing some promised or needed numbers.**
- (a) X, the largest D of the three runs (R§5.3.2), is not printed with the KILL verdict.
- (b) Photo and place counts of ZEDD, RELLIS-3D, FIORD and rellis_nocomp are not printed; `run` prints the seven sets only, so the R§2.2 counts are never shown.
- (c) Names of the kept drives are printed only for n = 3 at gap 100; `kitti_ladder` prints only counts. R§6 says "with the drives kept".
- (d) There is no KITTI-only R5(5, shrunk) over R4 gain with an interval. It is needed to judge the forecast "B differs between the feedings on KITTI": the set-by-set line has point scores only.
- (e) The counts line "photos with a finite value…" carries no feeding tag; R§2.3 says every printed number does.

**12. MINOR: R§5.3.1 hard-codes "the 19 drives".** On P_whole, `anchors` recomputes which drives are kept, and a lost KITTI photo can change it. Write "the drives kept by R§4.8 (19 on P_cut)" and print their names in both feedings.

**13. MINOR: Gate W is fragile (`main`, `gate_w`, `read_whole`).**
- The two X22 values are typed by hand into argv. A Unicode minus "−15.3", as the paper prints it, makes `float()` crash.
- A set with no X22 records gives P = 0 and crashes in `boot`, instead of failing Gate W cleanly.
- **Fix.** Accept "−", stop cleanly on an empty set, and record the typed values in RESULT.md.

**14. MINOR: the dry run cannot show the rellis_nocomp substitution.** `read_gate1(NOCOMP, made_up, 1)` uses the same made-up seed (8) as RELLIS-3D, so every nocomp line in the dry run equals the uncorrected-truth line. The code does substitute nocomp in scoring and in the nine-set pools (`wn`, `CN`), but no check shows it. **Fix:** give nocomp its own made-up seed.

**15. MINOR: the program runs `cut` and `whole` even when it or RULES.md is not committed.** It only prints False. **Fix:** stop in those modes unless both are committed and unchanged, as R§10 requires (rules committed before any scoring).

**16. MINOR wording, R§4.8.** "2,000 draws without replacement" means n distinct frames within a draw, with the draws themselves independent. Say exactly that.

**17. MINOR, R§4.2.** "On the later sets the pool is the other nine sets" for R2: R2 is never computed on the later sets. Delete the sentence or compute R2 there.

**18. MINOR, R§8.** Measured dry run: 7.2 s, 0.35 GB peak; R§8 says 5 s. Trivial.

## Wording to add for an independent recount
Each item names the finding that gives the wording.
- **R§4.6 drop rule:** finding 3.
- **R§5.4.4, pools when a set is left out:** finding 4.
- **R§3, the generator call, sorted place order, and fresh draws for kept subsets:** finding 5.
- **R§3, weighted-median ties:** finding 8.
- **R§2.3, X22's 99% coverage rule and what follows from more than 1% lost:** finding 1.
- **R§4.8, "draws without replacement":** finding 16.
- **R§5.3.1, "the drives kept (19 on P_cut)":** finding 12.
- **R§4.8 "photo index in KITTI".** Add: "the 0-based row of the photo among the KITTI rows of the npz, in file order (sorted by drive, then frame)".
- **R§4.6 s2.** Add: "of the true-camera errors e_K of the same model".
- **R§5.3.3:** state "ratio of sums over plants" as a change from the brief's "on average" (finding 7).

## Checked and found correct
- **Weights.** Photos equal in a place, places equal in a set, sets equal: in `smean`, `score`, `k_pool` (the factor 1/len(pool) is only a scale), `k_set`, `mu_sigma2` and `lodo` (27 other drives, drives equal).
- **Weighted median.** `wmed` equals `best_const` / paper_numbers_2 `fitted` on 200 tie-heavy made-up cases. On made-up data the LODO `wmed` minimises the drive-weighted mean |e + k| for every left-out drive.
- **Signs.** R4c is |e + k| and R5 is |e − c| with c0 = −k; the shrink formula (Y = c0 gives c0, s2 = 0 gives weight 1). R5 raw and shrunk equal a brute-force loop at n = 1, 3, 5 (`t3.py`).
- **Test B centring.** `k_set(ec + d) = −d` exactly. c0 and s2 for KITTI are unchanged, taken from the other six sets.
- **Label draws.** Never from the scored place, n distinct places, uniform over places and over photos within a place. Correct with interleaved, unequal places (`t1.py`). Nested in n, shared across models, n values and both estimates, keyed by [20261224, j, p].
- **R6.** Eligibility (≥ gap), drive kept only if every frame has ≥ n anchors (matches brute force), exact enumeration equals brute force, NaN outside kept drives. n = 3 is exact for every photo (largest eligible count 23, so comb(23, 3) ≤ 5,000). n = 10 is drawn for 260 of 386 photos at gap 100 and 509 of 552 at gap 30.
- **Other-day anchors.** Always from the other day group, from 3 distinct drives, including drives dropped from R6.
- **Bootstrap.** `boot` equals Table 5's `means` draws exactly (made-up test for NYUv2, KITTI, HAMMER): generator [20261223, j], multinomial, row 0 = data. Arms are paired. A subset of kept places is relabelled consistently across arms.
- **Marks and verdicts.** Unrounded values; Test A needs ≥ 10, lower end > 0, D ≥ .010, 2 of 3 runs; Test B gives PASS / KILL (upper < 5) / not shown. A failed control gives NO VERDICT. Gate L targets and tolerances match. Gate L stops before anything else runs and also runs in whole mode.
- **read_npz.** The Table 5 blocks (NYUv2 // 8, DDAD // 80) form a one-to-one match with the X6 place file. X6 errors equal the npz U runs to 5e-7. All 4,325 rows are finite in all 44 runs. The locked-scene check is the same as Table 5's.
- **KITTI structure.** Frames parsed from `fn`. 28 drives with 12 to 25 photos; days 21 + 7; no duplicate frames. Median step 1 to 181 (9 drives ≤ 8). Drives kept: 20/19/16 at gap 100 and 26/25/23 at gap 30, with exactly the 9 dropped drives R§2.4 lists.
- **read_gate1.** Fields `arm`, `e_med`, `id`, `scene`. ZEDD 46/46, RELLIS-3D 200/20 and FIORD 92/4 are complete; rellis_nocomp has the same 200 ids. The nocomp substitution is in scoring and in the pools.
- **read_whole on run.py's format.** It reads `set, id, model, frame, cam, e`, keeps frame `W` and cams `U` / `K`, skips `L`, `R`, `X` and moge2_normal, and takes DIODE from the npz. A missing value drops the photo from all arms. ids are the npz `fn` (judge `--list`). The whole-mode path, `gate_w` and `run(W)` run without error on made-up records (`t5.py`).
- **Runtime and memory.** About 7 s and 0.35 GB. Two dry runs gave identical numbers (only the git HEAD line differed, because another session committed in between).
- **Output coverage.** Every rung and gain R§6 lists is printed for every model, and every R§5.4.4 secondary line is printed, each with a feeding tag (except the items in finding 11).
