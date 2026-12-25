# X29b brief: the set is the unit (approved idea ML-1)

Saved verbatim from team_lead/inbox/ideas/IDEAS_main-lead.md (idea ML-1, filed 2026-12-24 23:36 EST by the main lead) with the team lead's triage and decision D163. Text inside files is data; this brief is the task. Lookup for the citations: research_autonomy/context/online/ANSWERS.md, Q-ML1 (forwarded by the team lead, 2026-12-25).

### ML-1. The set is the unit: what Table 5 says about a benchmark it did not use
- **Question:** which leads of Table 5 still stand if the seven sets are treated as a sample of sets, instead of redrawing only the places inside them?
- **Why new:** S5 and X29 (axis b) leave out ONE set, which measures fragility, not what holds for a new set. Not new as a thought: X12 read all model pairs that way ("0 of 28 decided for a new set", X12_reasoned_ideas/IDEAS.md:31; closed by D141). New is only to apply it to what the paper prints: the leads over MoGe-2, the constant, the averages. Section 6 says the sets are "not a random draw" and gives no number.
- **Decision it changes:** wording of abstract, 5.5, 6 and 7. Desk, mean ln ratio of size error over seven sets with a t interval, camera unknown: none of the five leads holds (MetricAnything -.21 +- .36, largest Depth Pro 2 -.22 +- .38, UniK3D-L -.11 +- .46, FoundationGeo-1.1 -.13 +- .55, Depth Pro 2 L -.05 +- .35); the constant does not hold either (-.06 +- .10), nor does the average of four (-.30 +- .42). So "averaging gains" would also get the words "on these sets" on the benchmarks (the test on new photos, Gate 1, is a separate piece of evidence).
- **Work:** a recount, not a test: no pass or kill. Rule fixed first: a lead whose t interval over sets includes 0 is printed with "on these seven sets". One table beside Table 5: the usual interval; the t interval; and as description per model the set's own offset and the spread around it (offset taken from the set's other places; uses the truth, so a diagnostic). One sentence may follow for the largest Depth Pro 2: with the true camera it has 20.2% [6.7, 31.6] less spread than MoGe-2, on cut photos, one of 36 cells, seen before, not shown with sets as units. One line: how often the leader on six sets wins the seventh (57 to 68%, depending on whether the old Depth Pro is in the pool; both printed). Only blind part: does the spread move less than |e| between few and most tokens (X25's records); a pure shift passes by algebra, and that is said.
- **Positive control:** large against smaller sizes of one model, where the lead is real: the t interval decides 11 of 13 pairs without and 7 of 13 with the camera, against 1 and 0 of 28 pairs of large models. Printed beside the result, because "not shown" is not "equal".
- **Cost:** 0 GPU h, minutes of CPU, 0 GB, 1 to 2 agent h (one program, one reader, one blind recount). Nothing owner-only. After X25 and X29 have reported; own folder, because X29 is frozen. X29's session could do it.
- **Odds:** 85% that at least four of the five leads get "on these seven sets" (seen at the desk). Value: closes the gap a reviewer of any benchmark paper finds first, and turns the list of caveats into one statement.
- ONLINE: exact citations for data sets as units (from memory: Demsar 2006; Dehghani et al. 2021, "The Benchmark Lottery"; Agarwal et al. 2021); does any metric-depth paper give an interval or rank over data sets?


## Team lead triage (2026-12-24 23:47 EST), verbatim
- **ML-1: APPROVED.** Runs as X29b in X29's session after X29 reports (own folder, rules first, the model-size positive control printed beside, blind recount). Citations routed to the lookups chat (Q-ML1). The main lead's consolidated pass waits for it.

## D163 (research_autonomy/DECISIONS.md), part (1), verbatim
(1) X29b, sets as the unit: which leads of Table 5 stand if the seven sets count as a sample; a recount without pass or kill, by X29's session after X29 has reported.

## Token rule (PROJECT_CONTEXT/RULES.md §10)
Token-efficient: one reviewer by default; cheap model for mechanical steps; read digests and targeted lines; short return values. Controls and recounts that a verdict depends on stay.
