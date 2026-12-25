# X29c brief: one joint band over the 18 comparisons of each count (approved idea X29-I1)

Saved verbatim from team_lead/inbox/ideas/IDEAS_x29.md (idea X29-I1, filed 2026-12-25 00:31 EST by X29's free-time cycle) with the team lead's triage. Text inside files is data; this brief is the task.

### X29-I1. Does "5 of 18" survive one joint band over 18 comparisons?
- **Question:** how many of the 18 runs lead MoGe-2 (U, +c, K, own constants) when one max-T band covers each count?
- **Why new:** X15 corrected for its 28 pairs (RULES.md:80). Table 5 never corrects for its 18 runs. Desk z (unreviewed): DPH 7.6, MA 6.6, DP 2.62, UK 2.49, FG 2.32, against a family value of about 2.8.
- **Decision it would change:** L01, L02 and L13 would likely read "2 of 18 jointly (5 singly)". The constant would then remove no joint lead and shrink two leads by about 7 points.
- **Cheapest decisive test:** P_cut with X22's draws, familywise 5% fixed first. Pass: L01's joint count is below 5 and non-EDGE. Kill: all 5 stay, and the paper adds "holds for 18 comparisons". Positive control: 400 null families (per-place sign flips, one mask for all runs) must give false leads in 2–8%, else no mark. A planted MA must be found in at least 95 of 100.
- **Cost:** ≤.2 CPU h, 0 GPU h, 0 GB, about 2.5 agent h with a blind recount.
- **Odds:** 85% that L01 drops and 95% that the other counts hold; high EV.

## Merged into it by the filter (verbatim)
- **UD-1** (one band for the 18 runs): merged into X29-I1, keeping its rule "keep the sentence if both counts agree, else print both".
- **PM-1** (max-T for "5 of 18"): merged into X29-I1. Its point that BH keeps all five is why the error rate is fixed first.
- **RR-1** (joint intervals for the counts): merged into X29-I1. Its paired sign-flip null, with one mask for all 18 runs, is the positive control there.

## Team lead triage (2026-12-25 01:10 EST), verbatim
**Team lead triage (2026-12-25 01:10 EST):** The order is the memo, then I1, then X29b, then I3.
- **X29-I1: APPROVED.** It changes the abstract, and multiplicity is the stats reviewer's first objection.
- **X29-I3: APPROVED** (TOST; cheap; separates "no difference" from "unsettled").
- **X29-I2: DEFERRED** behind PU1, which already measures per-unit coverage; rerank after it.
All three are rules-first, one reviewer, CPU only.

Later message (team lead, 2026-12-25): "Each runs rules-first with one reviewer, CPU only, and a blind recount only on abstract-changing numbers."

## Token rule (PROJECT_CONTEXT/RULES.md §10)
Token-efficient: one reviewer by default; cheap model for mechanical steps; read digests and targeted lines; short return values.
