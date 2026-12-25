# X29e brief: calibrate the place-redraw intervals (approved idea X29-I2, as a calibration study)

## The team lead's approval (cross-session message, 2026-12-25, verbatim)
Team lead: X29c (no reading) and X29d are both accepted. X29c's failed null is the most important finding of the night for the paper's statistics, and it agrees with PU1 (cc44a8d), which found that no available place unit covers on NYUv2 or DDAD.

**X29-I2: APPROVED now**, as the calibration study:
1. **First, a blind recount of X29c's 17.2%** (under a CPU minute), since every interval's credibility now rests on it.
2. **Rules before any class is read:**
   - the calibration method (e.g. a per-set or pooled widening factor from the swap-null or double bootstrap, until the null error is 5% ± 2);
   - its own control, a planted known-coverage case;
   - and that it is applied to all Table 5 and ledger rows alike.
   - Name PU1's caveat: calibration at the paper's units can't fix relatedness beyond them, so a calibrated interval is still a lower bound on width.
3. **Output:** a calibrated-interval table beside the printed one, listing which verdict words change. Label it post hoc (the classes are partly known). Which intervals the paper prints is the main lead's choice.

≤ 2 CPU h, one reviewer, blind recount of verdict-changing cells only. No reply needed until the result.

## The original idea (team_lead/inbox/ideas/IDEAS_x29.md, X29-I2), verbatim
### X29-I2. Seven HAMMER places dominate the near-edge intervals: do they cover 95%?
- **Question:** how often do the 95% place-redraw intervals of the abstract-level rows actually cover, and which classes change once calibrated?
- **Why new:** X15 gave variance shares but not coverage. TB1 called HAMMER "too few places to read". PU1 covers units, A2-I1 seed noise and ML-1 the estimand. Desk (unreviewed): HAMMER carries 42–74% of the near-edge variance; coverage L04 .89, DP .92.
- **Decision it would change:** L05 (4.2 [.6, 8.5], abstract) may lose "ahead". Section 6 gets one measured sentence.
- **Cheapest decisive test:** double bootstrap (1,000 × 2,000), own constants refitted in every draw. Pass: every abstract-level row covers at least .93. Kill: any row covers less; print calibrated ends. Positive control: synthetic seven-place sets must estimate .88 ± .03 and the calibrated intervals must cover .95 ± .02, else no mark. NYUv2 alone must cover .95.
- **Cost:** ≤2 CPU h, 0 GPU h, 0 GB, about 2 agent h; uses X29-I1's program.
- **Odds:** 70% recalibrate, 45% that L05 loses "ahead"; medium EV, since it puts a number on the few-places objection.

## Token rule (PROJECT_CONTEXT/RULES.md §10)
Token-efficient: one reviewer by default; cheap model for mechanical steps; read digests and targeted lines; short return values.
