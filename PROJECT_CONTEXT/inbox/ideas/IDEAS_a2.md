# Ideas from A2 (code audit), lens: tooling and pipeline correctness

## Cycle 1, Fri 2026-12-25 00:09 EST
Three specialised agents (statistical stability, provenance, semantic invariants) proposed 10 ideas. One adversarial filter killed or merged 7 of them; the reasons are in `research_autonomy/audits/A2_code_audit/data/ideas_workflow.json`. Bug ids (B01 to B13) refer to `research_autonomy/audits/A2_code_audit/RESULT.md`. The skeptic panel has since withdrawn B02 and downgraded B06 to a note; the tests below allow for this.

### A2-I1. An edge gate (D163) for every interval behind the paper
- **Question:** can one command, run at every number freeze, list each verdict-bearing interval or count whose verdict holds in fewer than 19 of 20 seeds at the paper's own draw count? It should fail unless the citing sentence says "on the edge" or the row is a registered exemption.
- **Why new:**
  - D163 says the rule applies to every verdict, but no tool applies it.
  - X29 axis (e) covers only its 23 ledger rows and leaves out one-set statements. B03 and B04 are one-set or leave-one-out cells.
  - check_numbers.py compares digits only. It passed 656 of 656 rows with all 13 A2 bugs present.
  - A1's recomputations already hold measured seed spreads for about 330 interval rows (recomputed.json), so the screen can be calibrated without new runs.
- **Decision it would change:** draft 11 wording. It gives a complete D163 list instead of the 3 to 4 rows found by hand; a probe flagged about 10 unexamined rows (e.g. N053, N391, N516, N640, N648), and the abstract's "1 of 3 leads clear" rests on the UniK3D edge. Process: becomes a freeze step for X25, X28, X29b and ML2.
- **Cheapest decisive test** (scratch copy of NUMBERS.md and the paper at draft 10):
  - Static screen: s.e. of an interval end ≈ 2.67 × (width / 3.92) / √B.
  - Measured path: a percentile wrapper must give byte-identical output at seed shift 0, and logs the share of draws beyond 0 or the bar.
  - Positive control: it must flag B03 (N563), B04 (N517 key text), N600 (UniK3D whole) and N061 (seed-dependent although the verdict holds through L2). A planted end at 1 s.e. from 0 must fire, and must go quiet once "on the edge" is added.
  - Negative control: N563's cut row (−56.3 [−92.6, −28.3]) must pass.
  - **Pass:** all controls hold, and at most 10% of interval rows are flagged.
  - **Kill:** a known edge is missed; or more than 20% of rows are off by more than a factor of 2 against A1's measured spreads; or seed shift 0 is not byte-identical; or more than 25% of rows are flagged.
- **Cost:** under 1 CPU h, 0 GPU h, 0 GB, about 4 to 5 agent h. Nothing owner-only. Needs the lead's yes to commit and the main lead's to make it a freeze step.
- **Odds:** 80% that it works as a standing gate; about 40% that it changes at least one more printed verdict word in draft 11. EV: a few agent hours turn an agreed paper-wide rule into a check, against the commonest bug class A2 found.
- ONLINE: the Monte Carlo error of bootstrap percentile ends (Efron 1987; Booth and Sarkar 1998?).

### A2-I2. One run registry and a lint: no selection of runs by name string, no private run lists
- **Question:** if run facts (camera known or not, model, size, line or family, U/K partner) come from one registry built from DIMED's own files and the paper's line table, and a lint refuses `endswith('_withK')`-style selection and private run lists, would B01, B09 and B10 have been stopped without false alarms?
- **Why new:** the B01 trap recurred three times:
  - in x16 (12-24);
  - in A1's blind replicator, `audits/A1_replication/recompute/G11_cameras/hammer_runs.py:6` (12-25), which will "replicate" the false "all 23 too far";
  - after the rule had been written down in LINES_RESULT and x4_constant HAD_CAMERA (12-23).
  - Latent cases: R3_explore/same-camera/check.py:141 and X24 selftest.py:135.
  - No guard checks which runs made a number.
- **Decision it would change:** method. New scripts select runs only through the registry, including X28, which reads exactly the HAMMER true-camera runs, and X29b and X20. Paper: B01's counts and S1's line definition (B10).
- **Cheapest decisive test:**
  - Build runs.json for the 44 runs, with no guessed field, plus a lint of about 40 lines.
  - Positive controls: the 4 known sites. Held-out natural case: A1's G11 script, rerun through the registry, must give 25 runs, 24 too far, minimum −.144.
  - Plant: a copy of e28 with one run dropped must fail the population check for "the 18".
  - Negative controls: x4_constant, the X19 recount and X28 step1_join must give byte-identical output through the registry.
  - **Kill:** the camera of any run cannot be settled from DIMED's own files; or more than 25 flags with fewer than 1 in 8 real or latent.
- **Cost:** under 0.1 CPU h, 0 GPU h, 0 GB, 2 to 3 agent h. Adoption edits shared code/ and needs the lead's yes and coordination with X28 and X29.
- **Odds:** 80% that it works; about 25% that it finds a further latent selection error feeding a printed number. EV: closes the one trap that recurred three times.

### A2-I3. Replay invariant for bootstrap draws
- **Question:** for each draw, if the places are repeated by their multinomial weights and the point estimate is recomputed, does it equal the stored draw? A quantity fitted once outside the draws (constant, model choice, hindsight best) would then fail automatically, unless it is listed as a disclosed exemption.
- **Why new:**
  - The fixed-fit class appears in B05 (`x22/after.py:31-34`, N627 widened from [13.0, 22.7] to [11.5, 26.3]) and in the disclosed B06 note (c1_score:75).
  - The archive mixes refit-in-draw (PN2 B4/B5, e28_2, K42) and fixed-fit methods without saying which.
  - No guard works at the level of the draws, and the edge gate (I1) cannot see this class: a fixed fit gives a narrower interval that is consistent with itself.
- **Decision it would change:** method. One convention, refit in every draw unless a fixed fit is declared. It becomes a required test for judge scripts still being written (X25, X28, X29b, ML2).
- **Cheapest decisive test:**
  - Calibration: e28 part 1 (nothing fitted) must replay 5 draws to 1e-9.
  - Positive controls: after.py part 4 as stored must mismatch, and A2's corrected refit must match. A plant (fit moved out of the loop in a copy of own_constant) must fire.
  - Negative controls: own_constant, PN2 B4/B5 and K42 must match. c1_score's hindsight and e28 chosen() must mismatch until they are listed as disclosed exemptions.
  - **Kill:** calibration stays under 100% after 2 agent h of adapter fixes, or any audited refit function fires.
- **Cost:** under 1 CPU h, 0 GPU h, 0 GB, 3 to 4 agent h.
- **Odds:** 70% that it works on the e28 family and c1; 15 to 20% that it finds a new undisclosed fixed fit. EV: small for draft 11; turns the refit convention from a reviewer's memory into a test.
