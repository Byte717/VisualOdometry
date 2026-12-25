# X29 idea inbox (lens: statistics and evaluation methodology)

## Cycle 1, Fri 2026-12-25 00:31 EST
Three thinkers (resampling units; power, multiplicity and equivalence; robustness reporting) gave candidates; one adversarial filter merged or killed the rest. Free time only, while X29's one run was computing; no agent opened X29's run outputs. Desk numbers below are unreviewed. Nothing runs without the team lead's yes.

### X29-I1. Does "5 of 18" survive one joint band over 18 comparisons?
- **Question:** how many of the 18 runs lead MoGe-2 (U, +c, K, own constants) when one max-T band covers each count?
- **Why new:** X15 corrected for its 28 pairs (RULES.md:80). Table 5 never corrects for its 18 runs. Desk z (unreviewed): DPH 7.6, MA 6.6, DP 2.62, UK 2.49, FG 2.32, against a family value of about 2.8.
- **Decision it would change:** L01, L02 and L13 would likely read "2 of 18 jointly (5 singly)". The constant would then remove no joint lead and shrink two leads by about 7 points.
- **Cheapest decisive test:** P_cut with X22's draws, familywise 5% fixed first. Pass: L01's joint count is below 5 and non-EDGE. Kill: all 5 stay, and the paper adds "holds for 18 comparisons". Positive control: 400 null families (per-place sign flips, one mask for all runs) must give false leads in 2–8%, else no mark. A planted MA must be found in at least 95 of 100.
- **Cost:** ≤.2 CPU h, 0 GPU h, 0 GB, about 2.5 agent h with a blind recount.
- **Odds:** 85% that L01 drops and 95% that the other counts hold; high EV.

### X29-I2. Seven HAMMER places dominate the near-edge intervals: do they cover 95%?
- **Question:** how often do the 95% place-redraw intervals of the abstract-level rows actually cover, and which classes change once calibrated?
- **Why new:** X15 gave variance shares but not coverage. TB1 called HAMMER "too few places to read". PU1 covers units, A2-I1 seed noise and ML-1 the estimand. Desk (unreviewed): HAMMER carries 42–74% of the near-edge variance; coverage L04 .89, DP .92.
- **Decision it would change:** L05 (4.2 [.6, 8.5], abstract) may lose "ahead". Section 6 gets one measured sentence.
- **Cheapest decisive test:** double bootstrap (1,000 × 2,000), own constants refitted in every draw. Pass: every abstract-level row covers at least .93. Kill: any row covers less; print calibrated ends. Positive control: synthetic seven-place sets must estimate .88 ± .03 and the calibrated intervals must cover .95 ± .02, else no mark. NYUv2 alone must cover .95.
- **Cost:** ≤2 CPU h, 0 GPU h, 0 GB, about 2 agent h; uses X29-I1's program.
- **Odds:** 70% recalibrate, 45% that L05 loses "ahead"; medium EV, since it puts a number on the few-places objection.

### X29-I3. "Not shown" or "within 5%"? Equivalence tests (TOST) for the null verdicts
- **Question:** which "not shown" verdicts have a 90% interval inside ±5%, and which are unsettled?
- **Why new:** PA1 classed only its own 43 kills. S5 (l.502) says "not shown" does not mean "no gain" but classes no verdict. X29 has no equivalence class.
- **Decision it would change:**
  - L20 "no change is shown" becomes "under 5 points" (desk [−4.5, −.1]).
  - The constant with K and without HAMMER becomes "within ±5%".
  - The K sentence ("none") adds "and none shown within 5%".
- **Cheapest decisive test:** 5% margin from X15's and R3's bars, X22's draws, C1 left out (it is on PA1's list). Pass: an abstract or 5.5 verdict changes its word class, non-EDGE. Kill: no cell lies within ±5%. Positive control at L20's noise: a planted +6 is called "within" in at most 5% of 200 plants, and a planted 0 in at least 80%. Labelled post hoc.
- **Cost:** ≤.1 CPU h, 0 GPU h, 0 GB, about 1.5 agent h; uses X29-I1's program.
- **Odds:** 90% that a verdict word changes (3 cells on the desk); medium EV, and the only idea here that can strengthen wording.

### Killed or merged (one line each)
- **UD-1** (one band for the 18 runs): merged into X29-I1, keeping its rule "keep the sentence if both counts agree, else print both".
- **PM-1** (max-T for "5 of 18"): merged into X29-I1. Its point that BH keeps all five is why the error rate is fixed first.
- **RR-1** (joint intervals for the counts): merged into X29-I1. Its paired sign-flip null, with one mask for all 18 runs, is the positive control there.
- **UD-3** (coarse-unit recount): merged into PU1 (place_units, approved) as a labelled description row after PU1's frozen run. At the desk no interval end moves by more than .3, and PU1 already uses iBims-1 as its negative control.
- **PM-3** (interaction and homogeneity null for "hangs on set X"): merged into X29b (ML-1) as a description column. ML-1 computes set-level gains, and its "on these seven sets" wording covers most single-set caveats. The "blind to X29" premise no longer holds, because X29's outputs already exist.
- **RR-2** (score and weight forks): killed. For |e| ≲ .2, mean |exp(e) − 1| is close to mean |e|. Pooled place weights mostly repeat X29's HAMMER-out axes (b and c), and within-set weights are its axis d. Four post hoc forks add forking paths with no rule for which score the paper should use.
- **RR-3** (fewest places that flip a verdict): killed. At z ≈ 2.1 (L05), dropping one or two influential places flips the class almost by arithmetic. L07's HAMMER harm is close to uniform (signed +.192 against absolute .196), so it gives X28 no new target.
- **Two-stage bootstrap** (place, then photo): killed at the desk, and I agree: with places weighted equally it counts the within-place variance twice.
- **KITTI calibration days as the unit:** killed at the desk, and I agree: there are only 5 days, one of them holds 75% of the photos, and no clustering shows.
- **DDAD's four cameras as a crossed unit:** killed at the desk, and I agree: DDAD carries 0 to 3% of the seven-set variance.

---
**Team lead triage (2026-12-25 01:10 EST):** The order is the memo, then I1, then X29b, then I3.
- **X29-I1: APPROVED.** It changes the abstract, and multiplicity is the stats reviewer's first objection.
- **X29-I3: APPROVED** (TOST; cheap; separates "no difference" from "unsettled").
- **X29-I2: DEFERRED** behind PU1, which already measures per-unit coverage; rerank after it.
All three are rules-first, one reviewer, CPU only.
**Update (2026-12-25 01:56 EST):** X29-I2 is now APPROVED. X29c's null error was 17.2% against 5%, and PU1 found that no unit covers. The study recounts the 17.2% first, then fixes the calibration rules, then produces a calibrated-interval table (post hoc label), within ≤ 2 CPU h.
