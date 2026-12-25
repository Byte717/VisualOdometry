# X29 rules: one frozen verdict ledger for paper draft 10 (fixed before any ledger cell is computed)

Version 3, 2026-12-25 (version 1 was read by two fresh reviewers, `REVIEW_1.md` and `REVIEW_2.md`; every point is answered in R§13; version 2 was approved by the team lead, who asked for the EDGE reading of R§7.5, added in version 3 before the commit, R§14). Written by X29, a session started by the team lead. Brief: `BRIEF.md` in this folder (binding). Program: `code/x29_ledger.py` ("the program"). "R§n" = a section of this file. Every set here is exposed: each number is tagged [E, P_cut] (cut rows), [E, P_whole] (whole rows) or [E, P_whole − P_cut] (change rows and R§8). No model is run and no depth map, photo or laser file is opened; stored per-photo size errors only (DEPTH_GUARD does not apply).

## 1. Question
Draft 10 (`reports/for_owner/PAPER_DRAFT_10.md`, commit 8089f15) carries about 46 scattered "hangs on" caveats. Which of its headline verdicts keep their class (ahead / not shown / behind) when one thing about the count changes: the feeding (cut vs whole photos), one benchmark left out, DIODE in or out, photos-equal vs places-equal weighting, or the bootstrap seed? The answer is one table (the ledger) and marks read on the abstract's verdicts.

## 2. Already known (cited, not recomputed as findings)
- X22 (`experiments/X22_table5_uncut/`): `RESULT.md`, `judge.out.txt` (seven-set verdicts on both feedings, changes in points, mean signed errors), `after.out.txt` (single sets left out for every comparison, cut and whole; the 20-seed check of UniK3D-L: lower end above 0 in 18 of 20 seeds of another generator), `shared_after.out.txt`. Decisions D152, D153, D155.
- Neither count of leads on whole photos is firm: with unknown camera it hangs on ETH3D, with the true camera on HAMMER. MetricAnything's lead over plain MoGe-2 holds without any one set.
- Draft 10, S5 "One benchmark left out" (l.484) and S2 (l.430).
- Feeding moves (signed means, places equal, cut → whole): KITTI with K, all five nearer by .062 to .090 (MoGe-2 −.086, MetricAnything −.062, UniK3D-L −.067, FoundationGeo −.071, UniDepthV2-L −.090; judge.out.txt); NYUv2 U nearer by .018 to .033 (after.out.txt §6; the brief's .034 comes from differencing judge.out.txt's rounded values); DDAD U farther by .028 to .105; KITTI U mixed.
- Only MetricAnything, UniK3D-L, FoundationGeo-1.1 and UniDepthV2-L of the 18 published runs were re-run on whole photos, plus MoGe-2; DIODE was not re-run (its loader changes nothing). 14 runs, both Depth Pro 2 among them, have no whole-photo errors.

## 3. Data (read-only, committed files only)
- **P_cut:** `results/dimed_errors/errors_44runs.npz` (sha256 3a4c1fb5…ce04e, committed, checked in full). E is 4,325 photos x 44 runs, e = median over a photo of ln(pred/truth). Runs used: MoGe-2 and the 18 published runs of Table 5 (`code/x12/e28_without_diode.py`, `OTHER`), each without (U) and with (K) the true camera. All 38 columns must be finite on all 4,325 photos (else stop).
- **Places:** Table 5's blocks (`code/x12/e28_without_diode.py::read_public`): NYUv2 photo number // 8, DDAD clip // 80, otherwise the npz place. The program checks that this partition equals the place partition of `experiments/X6_claim1/odds_exposed_errors.json.gz` on every set and that the five models stored there agree with the npz within 5e-7 (as X18's `read_npz`). **Premise trap:** the npz field `pl` makes every NYUv2 and DDAD photo its own place; it is never used as the place on those two sets. Places: NYUv2 157, KITTI 28 (drives), ETH3D 10, iBims-1 100 (each photo its own place), DDAD 50, DIODE 20 (scans), HAMMER 7. Labels are sorted as `np.unique` sorts them, so the draws are X22's.
- **P_whole:** `results/x22/records.jsonl.gz` (frame W, cameras U and K, the five re-run models), read from a byte-identical copy placed alone in a fresh scratch folder (as X18). Its sha256 must equal the line in `results/x22/SHA256.txt` (ea51f211…f090). The uncommitted `*.jsonl` files beside it are never read. A value counts as missing if e is None or not finite or n < .99 n_truth (X22's rule C4); any missing value, a duplicate, or a W record that matches no npz photo stops the run. Photos are joined to the npz rows by (set, id) as `code/x22/judge.py` does. DIODE keeps its published (cut) errors in P_whole (X22). The reader is the program's own (`read_whole`), written to these rules; it does what X18's reviewed `read_whole` does for these fields, without X18's `Set` objects.
- Nothing on the three later sets (ZEDD, RELLIS-3D, FIORD) and nothing of our own MoGe-2 run (`results/r4_C1`) is read (R§4.3).

## 4. Rows (frozen)
### 4.1 The row rule
A row is one verdict that the abstract (l.9), contribution 1 (l.29), the 5.5 bullets (l.267-278) or the conclusion (l.338-346) state by an interval, a class word ("ahead", "not shown", "clearly", "smaller", "no change is shown") or a count sentence ("5 of 18 … with an interval above 0", "only MetricAnything is shown ahead", "none"), **at the level of an average over a group of sets** (the seven benchmarks, or the three later sets), and whose interval is printed somewhere in draft 10. One comparison stated in several places is one row; its source lines are listed. **Abstract-level (AL)** rows are those stated in the abstract. Rows outside the seven benchmarks or on our own MoGe-2 run are listed and **not computed** (R§4.3): they are not in P_cut or P_whole.
- An **interval row** has a class: ahead (lower end above 0), behind (upper end below 0), not shown. For a change row (whole minus cut, in points) "ahead" means the change is above 0.
- A **claim row** (a count sentence) holds or fails as computed at base: its class is the set of runs in each class that the sentence asserts. It changes class when that set differs.
- A printed interval that is a set or DIODE left out of a row, the other feeding of a row, or a pair of sets left out, is **not a row**: it is a cell of its row; those printed with X22's draws are checked in Gate P (P2b, P2c).
- Statements about **one set** (NYUv2, DDAD, ETH3D, KITTI) are not rows (scope decision, R§12 item 9).

### 4.2 Computed rows
U = camera unknown, K = true camera for both; cut = the published runs (P_cut), whole = X22 (P_whole); "+c" = MoGe-2 plus .0407 ln. MA = metricanything_pointmap, UK = unik3d (UniK3D-L), FG = foundationgeo (FoundationGeo-1.1), UD = unidepth_v2 (UniDepthV2-L), DPH = depthpro2_h (largest Depth Pro 2), DP = depthpro2 (Depth Pro 2 L). "Own constant" = for every set, the constant with the lowest mean |e + k| on the other sets of the count (places equal, sets equal), fitted again in every draw (`code/x12/e28_without_diode_2.py::own_constant`; `code/paper_numbers_2.py` B4/B5). "Same as": the same comparison on the same feeding as another row's member (the csv carries it; R§7 counts each once where stated).

| Row | AL | What (seven sets) | Feeding | As printed (source line) | Printed class |
|---|---|---|---|---|---|
| L01 | yes | 18 runs over MoGe-2, U: ahead = {DPH, MA, UK, FG, DP} ("5 of 18") | cut | abstract l.9; C1 l.29; 5.5 l.267; concl. l.344 | holds |
| L02 | yes | 18 runs over +c, U: ahead = {DPH, MA} ("two still do") | cut | l.9, l.29, l.267, l.344 | holds |
| L03 | yes | 18 runs over MoGe-2, K: ahead = {} ("none") | cut | l.9, l.29, l.268, l.344 | holds |
| L04 | yes | .0407 over MoGe-2, U | cut | 7.9 [5.4, 10.7] (l.9) | ahead |
| L05 | yes | own constant of MoGe-2 over MoGe-2, U ("fitted on the other six") | cut | 4.2 [.6, 8.5] (l.9) | ahead |
| L06 | yes | .0407 over MoGe-2, K | cut | −15.3 [−19.7, −11.7] (l.9: "raises it by 15.3% [11.7, 19.7]") | behind |
| L07 | yes | .0407 over MoGe-2, K | whole | −6.7 [−9.7, −4.0] (l.9; l.273) | behind |
| L08 | yes | the three re-run U leads {MA, UK, FG} over MoGe-2, U: ahead = {MA} ("uncropped, 1 of 3 rerun leads is clear"); members same as L15, L19, L17 | whole | l.9; l.29; l.344 | holds |
| L11 | | the four re-run models over MoGe-2, K: ahead = {} (l.275 "none of the four"; l.29 and l.344 speak of the three leads: the same claim unless UniDepthV2-L turned ahead) | whole | l.29; l.275; l.344 | holds |
| L12 | | UK with own constant over MoGe-2 with own constant, U | cut | 10.2 [.1, 19.0] (l.267, "on the edge") | ahead |
| L13 | | 18 runs with own constants, U: DPH and MA ahead, and no run other than DPH, MA, UK ahead ("the same two lead clearly"); its UK member is L12 | cut | l.267; l.344 | holds |
| L14 | | DPH over MoGe-2, K (L03's DPH member) | cut | 8.8 [−6.0, 21.0] (l.268; l.344) | not shown |
| L15 | | MA over MoGe-2, U | whole | 14.9 [9.5, 20.2] (l.274) | ahead |
| L16 | | MA over +c, U | whole | 7.7 [2.9, 12.4] (l.274) | ahead |
| L17 | | FG over MoGe-2, U | whole | 4.2 [−6.8, 13.7] (l.274) | not shown |
| L18 | | FG over MoGe-2, U: change whole − cut, points | change | −7.1 [−9.6, −4.8] (l.274; l.344 "smaller") | behind |
| L19 | | UK over MoGe-2, U | whole | 9.5 [−.0, 18.1] (l.274) | not shown |
| L20 | | UK over MoGe-2, U: change, points | change | −2.3 [−5.0, .2] (l.274; l.344 "no change is shown") | not shown |
| L21 | | UD over MoGe-2, U | whole | −19.6 [−32.6, −8.1] (l.274) | behind |
| L22 | | over +c, U: UD behind, UK not ahead, FG not ahead | whole | l.274 (Table S7: −29.6 [−44.2, −17.4], 1.9 [−8.6, 10.8], −3.9 [−16.6, 6.8]) | holds |
| L23 | | .0407 over MoGe-2, K: change, points | change | 8.5 [6.7, 10.8] (Table S7; l.273 "6.7% … instead of 15.3%"; KITTI-out cell .5 [−.3, 1.4] at l.276) | ahead |
| L24 | | UD over MoGe-2, U: change, points | change | −7.7 [−10.5, −4.9] (Table S7; l.276 "−7.7 points"; KITTI-out cell −4.1 [−7.1, −.8]) | behind |
| L25 | | MA over MoGe-2, U: change, points | change | −5.6 [−6.9, −4.4] (Table S7; l.344 "its lead … smaller than on cut photos") | behind |

### 4.3 Listed rows, not computed (all axes "not run"; they enter no count and no mark)
| Row | AL | What | As printed | Why not computed |
|---|---|---|---|---|
| L09 | yes | [F] average of four over MetricAnything, three later sets | 16.5 [5.2, 27.6] (l.9; l.342; also contribution 2, l.30) | three later sets: not in P_cut or P_whole |
| L10 | yes | [P] average of four over UniK3D-L (best of five), three later sets | 8.1 [−8.2, 21.1] (l.342; l.9 without interval) | three later sets |
| L26 | yes | our size network over MoGe-2 plus .0407 ("did not clearly beat the constant") | 3.8 [−1.3, 8.4] (l.9; interval l.241) | our own MoGe-2 run (`results/r4_C1`), not in P_cut or P_whole; no whole-photo counterpart |
| L27 | yes | the place part of the two lines shown on five of seven sets, "cropped or not" | .46 to .78, five of seven (l.9; l.340) | a per-set count, not a gain; axes (b) and (c) do not apply; X22's shared count already gave the same five on both feedings (S8) |
| L28 | | [P] UniK3D over MoGe-2, K, three later sets | 23.7 [12.8, 35.0] (l.269) | three later sets |
| L29 | | [P] UniDepthV2 over MoGe-2, K, three later sets | 37.5 [27.8, 46.5] (l.269) | three later sets |
| L30 | | another model of the same line adds less over the pair's mean (l.344) | 5.8 [4.9, 7.0] vs 16.1 [14.2, 18.2] (Table 3) | a pair statistic compared across two intervals, counted with every NYUv2 and DDAD photo as a place |
| L31 | | on none of the ten sets does the average of the two lines clearly beat the better line (l.344) | none of ten | per set, ten sets, three of them later |

Also not rows: the single-set intervals of l.270 and l.278 (the constant on NYUv2 −8.2 [−15.4, −1.1] cut and 11.4 [5.0, 17.2] whole, DDAD −10.8 [−13.9, −7.7] whole, ETH3D −6.7 [−22.0, 10.0], KITTI with K −38.8 [−59.2, −20.3] cut and 38.1 [34.0, 42.4] whole; R§12 item 9); the cells of L28/L29 (−17.2 [−46.1, 11.0], −2.4 [−28.5, 21.2]); "Four of the five leads turn into small or clear losses" (l.268: point signs of unnamed runs); the ten-set count of the constant's harm with K (l.270: includes later sets); pairs of sets left out (l.268, l.344) and DIODE's six scenes as places (l.267): not among the five axes.

## 5. Counting and axes
- **Score** of a column in a set: the mean of |x| with photos equal within a place and places equal within the set (base), or photos equal within the set (axis d). x = e, or e + .0407 for "+c" (the constant is **.0407**, as X22 and Table S7; the stored shift .040744 is not used).
- **Seven-set score**: mean of the set scores over the sets of the count (sets equal). Gain of A over B = 100 (1 − score A / score B). Change = gain on whole − gain on cut, draw by draw.
- **Intervals**: 2.5 and 97.5 percentiles (numpy default) over 10,000 redraws of places within each set (drives on KITTI), sets fixed. Draws of set j (its index in NYUv2, KITTI, ETH3D, iBims-1, DDAD, DIODE, HAMMER): `default_rng([seed, j]).multinomial(P_j, 1/P_j, 10000)`, row 0 = the data. **Base seed: 20261223, X22's.** The same draws of a set serve every count that contains the set (a set left out does not renumber the others; as `after.py`, not as `judge.py`'s six-set lines). Both feedings use the same draws. Axis (d) keeps Table 5's blocks as the places that are redrawn (unlike section 5.1's counting F, which redrew npz places).
- **Own constants**: fitted on the other sets *of the count* and again in every draw with the draw's weights, and in axis (d) with photos-equal weights. The implementation generalises `own_constant` of `code/x12/e28_without_diode_2.py`; the program checks it against the imported function exactly (R§9). The "own constants" lines of `judge.out.txt` are fitted once, not in every draw, and are not references.
- **Axes**, each alone, every other choice at base:
  - (a) **Feeding**: the row's comparison on the other feeding, where both exist (the five re-run models and the constants). Rows on the 18 runs (L01, L02, L03, L13, L14): "not run". Change rows: "n/a". L06 and L07 are each other's feeding.
  - (b) **One set left out**: cut rows, each of the seven sets (7 values; leaving out DIODE equals axis c, as the brief's "7 sets cut" asks); whole and change rows, each of the six re-run sets (6 values).
  - (c) **DIODE out**: the six sets.
  - (d) **Photos equal within a set** instead of places equal (sets still equal; draws unchanged).
  - (e) **20 seeds** in place of 20261223: 1000, 1001, …, 1019 (the integers of X22's 20-seed check; there they keyed another generator).
- A row **changes class** under an axis value when its class differs from its base class (interval rows) or its claim differs from the claim computed at base (claim rows). Under (b) a row "changes" if it changes for at least one left-out set; the program also prints the count per set. Under (e) a row is **unstable** if its class differs from base in at least 5 of the 20 seeds, **on the border** if in 1 to 4. A fourth class, **EDGE** (fewer than 19 of the 20 seeds give the class, i.e. 2 or more differ), is used by the second reading of R§7.5.

## 6. Gate P (base column; must hold, else stop and report; no axis is computed)
- **P1, points.** Every printed point of every computed row and member (the value at row 0, which does not depend on the draws) within ±.1 point; MoGe-2's own size error, U, cut: .146 (photos equal, point only: its printed ends .132, .161 were drawn over npz places, the premise trap) and .141 (places equal), within ±.001.
- **P2a, ends printed from X22's draws**, both ends within ±.1 (the program's `REF_SAME`): L04 7.9 [5.2, 10.7]; L05 4.2 [.6, 8.5]; L06 −15.3 [−19.6, −11.7]; L07 −6.7 [−9.7, −4.0]; L14 8.8 [−5.9, 21.2]; L15 to L25 and every member of L08, L11 and L22 as in Table S7 / `judge.out.txt`; the six named members of L01 to L03 as in `e28_without_diode.out.txt` ("computed here"); MoGe-2's error .141 [.127, .157]. L02's DPH and DP references used .040744 (`e28_without_diode.py`): .000044 moves those gains by at most .03 points, inside ±.1.
- **P2b, printed cells from X22's draws** (they test the axes' machinery), within ±.1 (the program's `CELLS`): L07 without HAMMER −1.9 [−5.4, 1.7]; L06 without HAMMER −13.4 [−17.7, −9.3]; L16 without DDAD 1.5 [−4.5, 7.0] and without KITTI 5.0 [−.1, 9.9]; L17 without ETH3D 12.6 [3.2, 20.9]; L19 without ETH3D 17.1 [7.2, 26.2]; L21 without DIODE −10.6 [−23.8, 1.1]; L11's UK without HAMMER 17.7 [11.0, 23.8]; L23 without KITTI .5 [−.3, 1.4]; L24 without KITTI −4.1 [−7.1, −.8]; L05 without DIODE 2.5 [−1.5, 6.3]; L01's UK, FG and DP without KITTI −.8 [−12.9, 9.7], −4.3 [−17.8, 7.3], −1.4 [−10.5, 6.2]; L14 without KITTI 16.4 [2.3, 28.3] and without HAMMER −5.9 [−15.1, 2.8]; the claims without DIODE: L01 {DPH, MA, FG}, L02 {DPH, MA}, L03 {}.
- **P2c, own constants on the first 4,000 of X22's draws** (`e28_without_diode_2.out.txt` part 3, which used `own_constant` on the same generators): L13's six named members, seven sets and without DIODE, both ends within ±.1 (DPH 19.6 [10.8, 27.1] and 23.0 [13.4, 31.0]; MA 17.5 [10.6, 24.2], 20.2 [11.7, 28.8]; UK 10.2 [−.3, 19.0], 16.5 [4.7, 26.0]; FG 5.8 [−6.7, 15.4], 11.6 [−2.0, 22.2]; DP 4.4 [−4.5, 11.9], 4.5 [−5.4, 13.2]; UD −19.9 [−33.6, −8.5], −3.5 [−16.6, 8.3]). The ledger itself uses all 10,000 draws.
- **P3, ends printed from other draws** (Table 5 from X6's count; `paper_numbers_2`'s draws): L04 [5.4, 10.7], L06 [−19.7, −11.7], L12 [.1, 19.0], L14 [−6.0, 21.0], L13's members in Table 5's third column. Printed with their differences, not gated. A printed class that differs from the base class is reported as "border at base"; the row keeps its base class.
- **P4, claims.** L01, L02, L03, L08, L11 and L22 hold at base as printed. L13: its first two elements (DPH and MA ahead) are gated; its third (no other run ahead) is reported, and if it differs the row keeps its computed base claim ("border at base"), because the 12 unnamed runs were never counted with own constants on X22's draws.
- **Why P is split (R§12 item 2):** the brief asks for every printed interval within ±.1, but its own two examples come from two draw schemes: 7.9 [5.4, 10.7] is Table 5's (X6), whose X22-draw value is 7.9 [5.2, 10.7]; −15.3 [−19.6, −11.7] is X22's, Table 5 prints [−19.7, −11.7]. All points, all X22-draw ends and all claims stay gated.

## 7. Controls and marks
### 7.1 Positive control (protects the marks), through the ledger's own code path
- PC-b and the brief's version run through the same function that classes every ledger cell (`axis_eval`, with `evaluate` and `axis_values`).
- **The brief's version, computed and printed, cannot work by construction:** planting on HAMMER never changes a HAMMER-left-out value. On cut photos L06 without HAMMER is −13.4 [−17.7, −9.3] (after.out.txt), behind like the base, and +.05 on MoGe-2's K errors on HAMMER, which are too far (signed +.192, absolute .196), moves both the plain and the "+c" column by .05, so the base stays behind: no flag can appear. On whole photos the flag exists in the real data (−1.9 [−5.4, 1.7] vs −6.7), so it passes whether the program works or not.
- **PC-b (protects the marks):** in a copy, add **+.20 ln** to MoGe-2's K errors on HAMMER **in the plain MoGe-2 column only**; the "+c" column keeps the unplanted e + .0407. Expected by arithmetic from printed values: about +11.7% on cut and +16.6% on whole (ahead), against −13.4 (behind) and −1.9 (not shown) without HAMMER. **Pass** if, on both feedings, (i) L06 and L07 in the copy change class under (b) at "without HAMMER", and (ii) their without-HAMMER draws in the copy equal the unplanted ones to 1e-12. A dose series (+.05, +.10, +.15, +.20) is printed as description: the plant is a wiring test, about five times the real HAMMER dependence of L07 (−6.7 → −1.9). If PC-b fails: no mark, only a description.
- **Consistency C-a:** L06 under (a) equals L07 at base and L07 under (a) equals L06 at base, value by value. A failure is a program error (R§9): the run stops before the controls and the marks.

### 7.2 Null control (protects the marks), as the brief wrote it
The seed axis alone may make **at most 1 of the 23 computed rows unstable**. If more: "ledger too near the borders", no mark. Printed as description beside it: the unstable abstract-level rows, and the number of distinct comparisons that are unstable over all members (a comparison seen in two rows, such as L08's UK and L19, counts once there).

### 7.3 Marks: two units, one rule, fixed denominators
The rule is read on two units of the abstract's verdicts, and the mark stands only if both give it:
- **U1, claim rows:** the 8 computed AL rows L01 to L08.
- **U2, single comparisons:** each comparison that the abstract's sentences class, on the feeding it states: for the six runs that Table 5 names (DPH, MA, UK, FG, DP, UD), over MoGe-2 with U, over +c with U and over MoGe-2 with K, cut (18); L08's three members, whole (3); L04, L05, L06 (cut) and L07 (whole) (4). 25 units. (a) is run for every unit with both feedings, so the re-run members of L01 to L03 enter F here.
For each unit:
- **F** = the number of comparisons whose class differs between the two feedings, each comparison counted once (L06/L07 are one comparison; in U2, L01's MA, UK, FG and L08's are the same comparisons).
- **B** = the number of units that change under at least one value of (b) (all set drops of the axis, as the brief's "set-drops"; the largest single-drop count is printed beside it).
- **s(v)** for each single axis value v: the feeding (F), each of the six re-run sets left out, DIODE out ((b)'s DIODE value on cut rows and (c) are the same intervention and are merged), photos equal; seeds are not axis values here (they are the null). s(v) = changed units / **all** units of the reading (8 or 25), units not run under v counted as unchanged.
- **REFRAME:** max s(v) ≥ 1/3 (integer comparison: 3 × changed ≥ n), and F ≥ 2. **KEEP FRAME:** F ≤ 1, and B > F. **MIDDLE:** otherwise ("the abstract leads with the three controls: one constant, the true camera, the feeding; the title stays").
- **The mark** = the rule's answer when U1 and U2 give the same answer; MIDDLE when they differ. It is reported only if PC-b and the null control hold; otherwise "NO MARK" with every failed control named, and the rule's answer beside it.

### 7.4 Seed robustness of the mark (description, no protection)
For each of the 20 seeds, the whole rule of R§7.3 (both units, axes a to d keyed by that seed) is evaluated, and the number of seeds that give the base mark is printed.

### 7.5 The EDGE reading (D163; added at the team lead's request after X29's forecast, before the commit)
- **Source.** D163 (main lead, 2026-12-24 23:47, a paper-wide rule for draft 11, set independently of X29): "a verdict is 'on the edge' if fewer than 19 of 20 seeds at the paper's own number of draws give it". The team lead asked X29 to add it before the commit, knowing X29's forecast (R§10), which is why it is a second reading and the original wording is reported first.
- **EDGE.** A comparison (one gain or change, on one feeding, set list and weighting) is EDGE when 2 or more of the 20 seeds of (e), at 10,000 draws, give another class than seed 20261223. A claim row is EDGE at base when its claim differs in 2 or more seeds. EDGE rows are listed on their own line, with their base class.
- **Counting.** A change of a row (or a U2 unit) at an axis value counts only when it is non-EDGE on both sides: the row is non-EDGE at base, and at the axis value every comparison that makes the change is non-EDGE. For an interval row or a U2 unit that is the row's comparison at that value; for a claim row, the members whose asserted status changes there (ahead or not; for L22's UniDepthV2-L, behind or not; L13's UniK3D-L is not part of its claim). Reading claim rows through their changing members keeps the cost bounded (L13 has 18 refitted members).
- **Cost bound.** The seed classes are computed only for the comparisons that change at some axis value, seed by seed; a comparison is no longer evaluated once 2 seeds differ (it is EDGE), or once every row that needs it is EDGE at base (then no change of it can count; it is reported "not evaluated").
- **Reported in this reading:** the EDGE rows; the counted changes per axis (abstract-level and all rows); both units' rule of R§7.3 with counted changes (F, B, s(v) as there, comparisons counted once); the mark (both units must agree, otherwise MIDDLE; PC-b must hold). The null control in this reading counts unstable rows among the non-EDGE rows; it holds by construction (a row unstable in 5 or more seeds is EDGE), so it is printed but is no test here.
- **Order.** `ledger.out.txt` gives the mark under the original wording (R§7.3, with the null control of R§7.2) first, then the mark under the EDGE reading. `ledger.csv` carries one "edge" line per row (base) and per changing cell (the status of each comparison that makes the change, and whether the change counts).

## 8. Description: how the feeding moves the five re-run models (no mark)
- For each set s of the six re-run sets, camera c ∈ {U, K}, model m of the five: **delta(s, c, m)** = mean signed e on whole minus on cut, same photos, photos equal in a place, places equal (DIODE is not in it: its delta is 0 by construction).
- **a(s, c)** = mean of the five deltas; **r(s, c, m)** = delta − a. Redraws: places (drives on KITTI), 10,000, X22's seed.
- Reported: the share of the sum of squares of delta that a explains, Σ 5a² / Σ delta², over the 12 cells and over the 10 cells without KITTI, with intervals; the KITTI-K range (max − min of the five deltas) with its interval; the five KITTI-K deltas with intervals; a table of all 12 cells (a, the five deltas and r, the cell's share).
- Controls (identities: they check the wiring of sets and models; a failure voids only this description): **SO1** +.05 on the whole-photo e of all five models on NYUv2 (U and K): a(NYUv2, ·) moves by .050 ± 1e-9 (inside the brief's .045 to .055) and every r by 0 ± 1e-9. **SO2** +.05 on MoGe-2 only: a moves by .010 ± 1e-9 (the brief's "|a| at most .01", read as the change of a, which on one model of five is exactly .05/5) and r by +.040 (MoGe-2) and −.010 (others) ± 1e-9. In both, no other cell moves (1e-12).
- **D3 (description only; not in the ledger, the counts or the marks; needs the lead's OK, R§12 item 6): the 14 runs not re-run, if their errors had not moved.** For each, the gain of its cut errors over MoGe-2's measured whole-photo errors (U, over +c from whole MoGe-2, K), seven sets, with intervals, and how many of the 14 have the lower end above 0. For DPH and DP, the smallest uniform move t (added to the run's errors on the six re-run sets, DIODE unchanged; steps of .005 up to ±.30) at which that class would change; set beside the measured a(s, c) of the table. Numbers only, no class claim on the 14 runs. It feeds the memo's line on whether Depth Pro 2's count could change the frame.

## 9. Program, checks and the run
- `code/x29_ledger.py`, modes: `selftest` (made-up numbers only; opens no error or record file), `dryrun` (real structure, every error replaced by seeded made-up numbers before use; prints no real value; 2 of the 20 seeds; refuses to write into this folder), `run <folder with records.jsonl.gz alone>` (the one run). `run` stops unless this file and the program are committed and unchanged, checks every input before opening an output file, prints the sha256 of every input, of the program, of RULES.md and of the imported `e28_without_diode.py` and `e28_without_diode_2.py`, and the git HEAD.
- Checks inside `run` before Gate P: the refit equals the imported `own_constant` (MoGe-2, U, cut, seven sets, first 2,000 draws) exactly; the place partition and the X6 agreement (R§3).
- Outputs, written once (the program refuses to overwrite): `ledger.out.txt` and `ledger.csv` (one line per row x axis value, and per member: class or claim, point, ends, changed, same as), both flushed row by row as each row is done; `shared_offset.out.txt`. Then by hand: `RESULT.md`, `LEDGER.md`, `OPTIONS_MEMO.md`.
- Budget: 0 GPU h, ≤ 1 CPU h on this Mac (`OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B`), 0 bytes downloaded, outputs < 10 MB. Expected about 30 to 40 CPU minutes (about 730 refits of 1.5 to 2.3 s each, timed on made-up data of the real size, plus the EDGE reading's refits of L12's and L13's changing cells; the dry runs' times are in RESULT.md) and about 1 GB of memory (each seed's caches are freed after its pass). The program stops itself at 55 CPU minutes.
- One run. A stop at the CPU limit, a C-a failure or any other exception is a program error: one repeat is allowed, after the cause is named; the partial outputs are kept (renamed `*.partial`), recorded in RESULT.md with the diff, and never read as a mark.
- Blind recount: a fresh agent gets this file, the data paths and nothing of the output, writes its own program, and must give the same class in every cell of `ledger.csv` (with the draws of R§5 the ends must agree to ±.1).

## 10. Forecast (written before the run; **not blind**: Table 5, Table S7, `judge.out.txt`, `after.out.txt` and `e28_without_diode*.out.txt` are known)
- Gate P holds: 85% (risk: the joining of P_whole; L13's third element is reported, not gated).
- PC-b holds: 95%. The brief's version: flagged on whole, not on cut (95%).
- **Null control (all 23 computed rows): fails, 80%.** Known border comparisons: UniK3D-L over MoGe-2, U, whole (lower end −.0; above 0 in 18 of 20 other seeds of X22's check) makes L08 and L19 unstable; UniK3D-L with own constants (−.3 on the first 4,000 X22 draws) makes L12 unstable; L20 (upper end .2) and L05 (lower end .6) may be on the border. Distinct unstable comparisons: 2 or 3.
- U1: F = 1 (L08: 1 of 3 on whole, 3 of 3 on cut), 80%. B ≥ 6 is known: L01 (KITTI, iBims-1, DIODE, HAMMER), L02 (ETH3D: FoundationGeo-1.1 over +c, cut, 11.8 [0.9, 20.5]), L03 (KITTI: DPH 16.4; HAMMER: MoGe-2 with normals 5.0), L05 (KITTI, iBims-1, DDAD, DIODE, HAMMER), L07 (HAMMER), L08 (NYUv2, ETH3D, DDAD, HAMMER). KITTI left out changes L01, L03, L05: 3 of 8. **U1's rule: KEEP FRAME (80%).**
- U2: F = 3 is known (UniK3D-L U, FoundationGeo-1.1 U, FoundationGeo-1.1 K change class between feedings), 4 if L05 does. Largest s(v) about 5 of 25 (KITTI out). **U2's rule: MIDDLE (85%).**
- **Mark: the units differ, so the rule gives MIDDLE (75%); reported as NO MARK because the null control fails (80%).** Overall: "NO MARK (null), the rule gives MIDDLE" 60%; "MIDDLE" 15%; "NO MARK (null), the rule gives KEEP FRAME" 10%; other 15%.
- Seed robustness: the rule gives MIDDLE under at least 15 of 20 seeds (70%).
- EDGE reading (written after the team lead asked for it, still before any real number): EDGE rows L08, L12, L19 (90%), L20 (40%), L05 (20%). U1 then has F = 0 (L08 is EDGE), and B ≥ 4 counted (L01, L02, L03, L07): KEEP FRAME (75%). U2: F = 2 counted (FoundationGeo-1.1 with U and with K; UniK3D-L's U change sits on the EDGE side on whole photos): MIDDLE (80%). Mark in the EDGE reading: MIDDLE (65%).
- Description: on KITTI with K the five deltas lie close (−.062 to −.090; range .028, mean −.075), so a carries that cell; DDAD U spreads (.028 to .105). Share explained by a over the 12 cells between .4 and .7 (55%); without KITTI lower than with it (65%).
- D3: with no move, DPH stays ahead with U over whole MoGe-2 (85%), and with K its point value rises above 8.8 because MoGe-2 with K is worse on whole photos (.092 → .098); its lower end above 0 with K: 35%.

## 11. What this ledger cannot show
- Whether a verdict is true: all sets are exposed [E]; a stable class is a robust description of these photos, never evidence for a method.
- Truth errors: a wrong ruler on one set (HAMMER, X28) moves a row the same way as a model would. Rows that hang on HAMMER are fragile; whether they are real waits on X28.
- The 14 runs not re-run on whole photos, both Depth Pro 2 among them (only the no-move numbers of R§8 D3).
- Two axes at once (for example DIODE and HAMMER out), DIODE's six scenes as places, other constants, other models, the three later sets (L09, L10, L28, L29), our own MoGe-2 run (L26).
- Caveats outside the four parts (5.4, S2, S5, S8) are not covered, and single-set statements are not rows.
- L08's base class at X22's seed is the minority outcome of the seed axis (UniK3D-L's lower end is above 0 in most seeds); its changes under (b) partly reflect that.

## 12. Changes from the brief (for the team lead's explicit OK before commit)
1. **Row unit and a neutral mark.** Count sentences are one row each (claim rows, U1), as "every sentence with an interval" and "12 to 16 rows" suggest; single comparisons (U2) fit the brief's per-interval classes. The forecast shows that the unit decides the rule's answer (U1 KEEP FRAME, U2 MIDDLE), and that U1 keeps L01 to L03 out of F while their members enter B. So the mark stands only where both units agree; otherwise MIDDLE (R§7.3).
2. **Gate P split** into P1 to P4 (R§6): every point, every X22-draw end and every claim is gated; ends printed from other draws are reported. L13's third element is reported, not gated.
3. **Positive control repaired** (R§7.1): the brief's +.05 cannot flag the cut row by construction and passes vacuously on whole; PC-b plants +.20 on the plain MoGe-2 column only, through the ledger's own code path. The brief's version is still printed.
4. **Null control: the brief's wording is kept** (all computed rows). Version 1 had narrowed it to the abstract-level rows; review 1 showed that the narrowing was chosen knowing the brief's version is forecast to fail, and it is reverted.
5. **Seeds are not a "single axis value" for REFRAME** (they are the null); **fixed denominators** (8 and 25), and (b)'s DIODE value merged with (c) in s(v).
6. **D3** (R§8) is description of the 14 runs not re-run with no imputation and no class claim; it is printed in `shared_offset.out.txt` only. Without the lead's OK it is deleted from the program before the commit.
7. Places are Table 5's blocks (X22's draws need their labels), checked equal to X6's partition; the whole-photo reader is the program's own.
8. B is the union over set drops (the brief's "set-drops"); the largest single drop is printed beside it. SO2 reads "|a| at most .01" as the change of a (R§8).
9. **Single-set statements are not rows** (scope decision): the paper's clearest feeding flips (NYUv2 U, KITTI K) are single-set descriptions; the shared-offset description (R§8) and S8 cover them. Rows on the three later sets and on our own run are listed, not computed.
10. L23 to L25 are rows because the four parts class them in words and Table S7 prints their intervals (the rule of R§4.1 admits intervals printed anywhere in draft 10).
11. **The EDGE reading** (R§7.5), added at the team lead's request (D163) before the commit; reported second, after the original wording.

## 13. Review points and answers
Two fresh reviewers read version 1 and the program (no results), and a fresh verifier checked each finding against the files: all 33 were confirmed real (6 of them downgraded to minor). `REVIEW_1.md` (lens A: design and fidelity, findings A1-A18) and `REVIEW_2.md` (lens B: program, M1-M7, m8-m15) hold them verbatim. Answers:

| Finding | Answer (where) |
|---|---|
| A1, M7 second reading misstated; unit bias toward KEEP FRAME | Taken over: U2 runs (a) for the re-run members and counts each comparison once (F = 3 known, not 2); the mark needs both units to agree (R§7.3, §10, §12.1). |
| A2, m10 row rule inconsistent; size-network verdict missing | Taken over: one rule (interval printed anywhere in draft 10, class stated in the four parts, R§4.1); L26 (size network) and L27 (place part) listed as AL, not computed; L30, L31 listed (R§4.3). |
| A3 null narrowed knowing the forecast | Taken over: the brief's wording is restored (R§7.2, §12.4); AL-only and distinct comparisons printed as description; the mark's seed robustness is printed (R§7.4). |
| A4, M1, M2 per-value denominators; DIODE counted twice | Taken over: fixed denominators 8 and 25, integer comparison, (b)-DIODE merged with (c) in s(v) (R§7.3). |
| A5, M4 PC-b bypasses the ledger machinery | Taken over: PC-b and the brief's version go through `axis_eval`, the ledger's path; the +c column is taken from an unplanted key; dose series printed (R§7.1). |
| A6, M3 P4 can stop the run on L13's unnamed runs | Taken over: L13's first two elements gated, the third reported (R§6 P4). |
| A7 D3 imputes an (a) for rows the brief marks "not run" | Taken over: D3 replaced by no-move numbers and tipping moves, no imputation, no class words, outside the ledger and marks, and only with the lead's OK (R§8, §12.6). |
| A8 forecast: L02 changes without ETH3D | Corrected (R§10: B ≥ 6 known). |
| A9, M6 .146's ends are npz-place ends | Corrected: .146 is gated as a point only (R§6 P1). |
| A10, m9 CELLS and RULES lists differ; L12/L13 ends could be gated | Taken over: R§6 P2b lists every cell of the program, plus DP without KITTI, DPH (K) without HAMMER and the three claims without DIODE; new P2c gates L13's six members on the first 4,000 X22 draws. |
| A11 B as a union | Kept as the brief's "set-drops", listed in R§12.8; the largest single drop is printed. |
| A12 SO2 bound at the threshold | Taken over: SO1 and SO2 stated as identities with 1e-9 (R§8, §12.8). |
| A13, m8 C-a folded into the positive control | Taken over: C-a failure is a program error that stops before the marks; the final line names every failed control (R§7.1, §7.3). |
| A14 wrong lines; place-part reason | Corrected (R§4.1 l.267-278; L09/L10 sources; L27's reason). |
| A15 single-set exclusions are a scope decision; caveats outside the four parts | Listed in R§12.9 and R§11; the l.269 cells are named in R§4.3. |
| A16 duplicate comparisons; L11 over four | "Same as" in the csv and R§4.2; counts of distinct comparisons in the null's description; L11's note (R§4.2). |
| A17, m14 CPU and memory; partial outputs | Per-seed caches freed; expected time and memory stated; a CPU stop is a program error with partial outputs kept (R§9). |
| A18 .034 vs .033; tags; L08 minority seed outcome; judge's own constants | Corrected (R§2, header tags, R§11, R§5). |
| M5 nothing saved if the stop fires inside the ledger | Taken over: rows written and flushed as each is done (R§9). |
| m11 output file opened before inputs are checked; dry run into X29 | Taken over (R§9). |
| m12 photos-equal refit tested at row 0 only | Taken over: the self test checks draws 0, 7 and 4,321 against plain loops. |
| m13 .040744 in two references | Stated in R§6 P2a. |
| m15 "opens no data file" | Reworded. |

## 14. The team lead's approval (cross-session message, 2026-12-25 ~00:15 EST, verbatim in part)
"OK to all six changes, and to commit your folder and run once." On D3: "KEEP it, labelled description only, outside the ledger and the marks. It's exactly what decides whether the Depth Pro 2 licence question goes to the owner." Addition before the commit: "Add EDGE as a fourth class beside ahead, not shown and behind. Count a row's class change on an axis only when the row is non-EDGE on both sides of that axis. Report the EDGE rows on their own line. … print the null control under BOTH readings: your original wording (all 23 rows, edge rows counted) and the EDGE reading. Label the EDGE reading as adopted after your forecast, but taken from a paper-wide rule set independently of X29. The mark is then given under both, with the original-wording mark first." Implemented as R§7.5; the dry runs on made-up numbers (2 seeds, 10,000 and 1,000 draws) ran the whole program.
