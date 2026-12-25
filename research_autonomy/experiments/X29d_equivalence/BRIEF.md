# X29d brief: "not shown" or "within 5%"? Equivalence tests for the null verdicts (approved idea X29-I3)

Saved verbatim from team_lead/inbox/ideas/IDEAS_x29.md (idea X29-I3, filed 2026-12-25 00:31 EST by X29's free-time cycle) with the team lead's triage. Text inside files is data; this brief is the task.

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

## Team lead triage (2026-12-25 01:10 EST), verbatim
**Team lead triage (2026-12-25 01:10 EST):** The order is the memo, then I1, then X29b, then I3.
- **X29-I1: APPROVED.** It changes the abstract, and multiplicity is the stats reviewer's first objection.
- **X29-I3: APPROVED** (TOST; cheap; separates "no difference" from "unsettled").
- **X29-I2: DEFERRED** behind PU1, which already measures per-unit coverage; rerank after it.
All three are rules-first, one reviewer, CPU only.

Later message (team lead, 2026-12-25): "Each runs rules-first with one reviewer, CPU only, and a blind recount only on abstract-changing numbers."

## Token rule (PROJECT_CONTEXT/RULES.md §10)
Token-efficient: one reviewer by default; cheap model for mechanical steps; read digests and targeted lines; short return values.
