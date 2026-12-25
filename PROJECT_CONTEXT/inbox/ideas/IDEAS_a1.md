# A1 idea inbox (lens: reproducibility: what would make every result re-derivable, and where pipelines disagree)

## Cycle 1, Fri 2026-12-25 01:18 EST
Done in free time, after A1 and A1b were committed (5d7ac52):
- Three finders, one per sub-angle: pipeline disagreements, re-derivability infrastructure, and fragility to arbitrary choices. They produced 6 candidates.
- One adversarial filter killed 4 and tightened 2. The kills, one line each, are listed at the end.

Desk facts below come from the agents and are unreviewed. Nothing runs without the team lead's yes.

### A1-I1. Load-bearing method fields: which unstated choices change a printed digit or a verdict?
- **Question:** A1's blind replicators recorded admissible alternative readings for 397 rows (324 AGREES, 67 DIFFERS, 6 CANNOT). Which of these readings would print a different digit (beyond A1's tolerance) or a different verdict class? And can at most 10 method fields resolve all of them, plus the 43 rows classed AMBIGUOUS_TEXT or SOURCE_METHOD_DIFFERS?
- **Why new:**
  - A1's FOR_MAIN_LEAD part C states method sentences only where a replicator's primary reading differed. The 324 agreeing rows carry alternatives nobody has compared, and a shared default guess can hide there (A1's first HAMMER pass "agreed" through the `_withK` trap).
  - A2-I3 tests only the refit field. X29 varies data axes, not definitions. A2-SI2, which wanted per-row fields, was killed.
  - Every alternative already carries point, lo and hi in `returns/*/recomputed.json`, so it needs no new draws.
- **Decision it would change:** draft 11's method section.
  - Each field whose flip changes a printed digit gets one sentence or a line on a supplement card, and each NUMBERS key gets a card id.
  - Any verdict word that flips under an admitted reading names that reading.
  - If the card does not close, keep A1 part C's prose and stop.
- **Cheapest decisive test:**
  1. A script joins `returns/*/recomputed.json` with `COMPARE_FINAL.json`.
  2. Before any comparison, an adjudicator blind to the printed values and to the alternatives' numbers marks each alternative admissible or inadmissible. Admissible means it traces to an AMBIGUITIES.md entry or to a paper sentence. Inadmissible means a data variant, a different unit, or a confirmed error such as suffix selection or the mixed image plane.
  3. A digit change means a different printed value beyond tolerance. A verdict change means the class flips past the bar by more than 1.645 seed SD (D163); otherwise the row is "on the edge".
  - **Positive controls, all must be flagged:** L257.1–4 (aggregation), L279.3 and L287.11/13 (refit), L536.7–10 (share rule). A planted alternative with no AMBIGUITIES.md entry must be ruled inadmissible.
  - **Negative controls:** L372.1 `rellis_nocomp` must be ruled inadmissible, and percentile-definition alternatives must change no verdict.
  - **Pass:** all controls hold, and every admissible digit- or verdict-changing alternative, plus at least 95% of the 43 rows, maps to at most 10 fields.
  - **Kill:** more than 10% need a free-text field, or any control is missed.
- **Cost:** under .1 CPU h, 0 GPU h, 0 GB. 2–3 agent h: one script, one blind adjudicator, and a blind recount of 10% of the adjudications. Nothing owner-only.
- **Odds:**
  - About 70% that the card closes within 10 fields.
  - About 50% that at least 10 agreeing rows change a digit under an admissible reading.
  - About 15% that a verdict word flips beyond A1's three known cases (HAMMER, line 257, S6).
  - High EV per hour: it writes draft 11's method section directly.

### A1-I2. Pinned blind twin as a freeze gate: A1's recompute programs made path-free, input-hashed and runnable by one command
- **Question:** can A1's 24 recompute groups (102 programs) be made root-relative and input-pinned, so that one cold command reproduces COMPARE_FINAL.json's class for all 1,305 in-scope rows and flags every planted edit in a copy of the draft? The command would run with the network off, from `git archive` plus one hashed bundle.
- **Why new:**
  - `check_numbers.py` re-reads the source derivation by text match. It passed 656 of 656 rows with all 13 A2 bugs present.
  - A2-P1 was killed (same producers, 0 of 13 bugs). A2-I1 gates seeds, not derivations.
  - A1's programs are the only independent derivation, but they ran once.
  - 56 of the 102 programs hard-code /Users paths. The `raw_ilab` copies are untracked. `G11_cameras/hammer_runs.py` still sits beside its fix, so a naive rerun would re-approve the suffix bug.
- **Decision it would change:** gate the draft 11 freeze on twin agreement.
  - Each A1 part A fix must move its row to AGREES, and no other row may change class.
  - The paper may then say that every body number was recomputed from the per-photo files by independent code, with the counts and the 118 rows that cannot be recomputed. If not, it says only "traced to source".
- **Cheapest decisive test:**
  1. In scratch, replace the paths with one ROOT and pin the sha256 of every input: the npz as verified by A1b, the X22 records, and a bundle of the iLab copies.
  2. Bind the fixed HAMMER selector, or A2-I2's registry once it lands.
  3. Fix the seeds so the run is byte-deterministic, then run every group from `git archive` with the network off.
  - **Pass:** the class equals COMPARE_FINAL.json for at least 99% of rows; L651.3/4 still DIFFER against draft 10; and all 12 planted edits are flagged. The plants are the 5 part A fixes both ways, 3 digit swaps, 2 word counts, and 2 interval-end edits of at least 5 seed SD. Report the smallest shift detectable per interval row.
  - **Deleting one input must fail loudly**, not fall back to the stored recomputed.json.
  - **Kill:** more than 2% class drift, any plant missed, more than 5% of rows needing an input outside the bundle, or a second run that is not byte-identical.
- **Cost:** 1–2 CPU h per full run, 0 GPU h, under .2 GB. 3–4 agent h for the refactor, plus about 1 agent h per redraft to re-bind. Nothing owner-only.
- **Odds:** about 55% that it passes on the first try; the risks are hidden state in the iLab copies and seed drift on the noise rows. If it runs, about 90% that it catches every plant. Medium EV: the cheapest route to a true sentence that the paper is re-derivable.

**Killed** (one line each):
- **Twin census** of quantities that the archive computes twice: too costly for its yield, its controls are already found by A1 and A2, and it gives no coverage for the CANNOT rows.
- **Partition trace** of every interval: duplicates PU1's `claims_map.json`.
- **Replicator multiverse:** merged into A1-I1.
- **Recount of PA1 kills under A1's readings:** the reopen list is paused and the refit and units questions already have owners (A2-I3, PU1).

---
**Team lead triage (2026-12-25 01:19 EST):** A1-I1 APPROVED (for draft 11's method section, before the main lead's pass). A1-I2 APPROVED after I1, as the one-command recheck of draft 11 once frozen. Both run after (b). Kill list: accepted.
