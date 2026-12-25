# PA1: power audit of the kills: rules (committed before any test is classified)

**Written:** 2026-12-24, 21:00 EST. Repository HEAD 3b294c3.
**Approval:** the team lead, delegated by the owner (D146), in a message to this session about 20:58 EST, "YES to task 1", with conditions 1 to 6. Those conditions are written into these rules.
**Scope:** CPU reading only, at most 1 CPU hour and 3 agent hours. No model, GPU or download. Writing only in `reasonedIdeas/other_directions_checks/power_audit/`.

**What I knew beforehand.** I have not read any test's bar or interval for this audit. From earlier work I know a few examples, quoted in direction D23 of `../../OTHER_DIRECTIONS_2026-12-24_long.md` (camera-1 test A, driver-11, weak-supervision-3, subtracting the smaller sibling, camera-3), and the result of TB1, which I ran. So the audit is not blind for those six.

## Question

For each test that the archive calls a kill or a fail, could it have seen the effect it was built to detect? That is: does its own 95% interval lie wholly on the failing side of its own bar?

## Which tests (procedure, run after this file is committed)

1. **The ledger.** Every row of `research_autonomy/EXPERIMENT_LEDGER.jsonl` whose `status` contains one of: kill, KILL, killed, KILLED, fail, FAIL, fails, FAILS, failed, rejected, "missed".
   - A row that bundles several tests counts each test as one unit, with that test's own verdict, as listed in the source the row names. Examples: the R3 exploration (26 ideas, `experiments/R3_explore/RESULTS.md`) and "all six ideas KILLED".
   - In a row with mixed parts (for example "part A passed, B, C, D missed"), only the parts that missed are kill units.
2. **The result files.** Every `RESULT.md` under `research_autonomy/experiments/` whose verdict (title or first paragraph) says KILL, killed, FAIL, FAILS or fails, for a test not already found in step 1. This includes the K tests (K1 to K53), the R4 blocks (A_lens, B_sources, C1, C2), X11 and X12.
   - X11 (`experiments/X11_multilevel/RESULT.md`) and X12 stage A (`experiments/X12_reasoned_ideas/RESULTS.md`, including E12): every hypothesis or idea marked FAILS or KILL is a unit.
3. **DECISIONS.md.** Every entry in `research_autonomy/DECISIONS.md` that declares a test killed or failed which steps 1 and 2 did not find.
4. **TB1:** `reasonedIdeas/other_directions_checks/truth_bound/RESULT.md` (KILL), one unit.
5. **Not kills.** Units whose verdict is one of the following go to their own columns, outside the kill denominator, as the lead's condition 1 requires:
   - "stopped, not finished" (D92);
   - "NOT READ" or "not read";
   - "explanation only";
   - **"closed on paper"**: dropped or closed before any data were scored, for example for power. This column is added by me.

   Passes, "between", "not shown", "OPEN" and "described" are not kills either, and are left out entirely.
6. **One unit per test ID.** Duplicates across sources count once, under the most specific source: a test's own RESULT.md before the ledger, and the ledger before DECISIONS.

## What is taken from each unit

All of it comes from the archive, with file and line cited:
- **The idea**, in one line.
- **The verdict** as written.
- **Each condition that failed.** For each one:
  - its bar: the threshold number in that test's own pre-registered pass or kill rule, in the units of the rule;
  - which side is failing;
  - the estimate and its 95% interval, from that test's own files, with the line cited. If the ledger row lacks the interval, it is taken from the test's RESULT.md.
- **Proxy flags.** The archive's own statement, where one exists, that the proxy was weaker than the idea. Examples: frozen-feature heads, a 1,024 px cap, no positive control, a 700-step prototype, small heads, a stand-in model. Each flag needs a citation; none is inferred.
- **A retest**, for units that end up borderline, unreadable or flagged: the cheapest fair retest and its cost, preferably as the archive itself estimated it.

**Which bar.** The bar is the number in the condition that failed:
- If the condition is on the point ("gain ≥ 5%"), the bar is 5%.
- If it is on an interval end ("lower end ≥ .05", "upper end < .20"), the bar is that number.
- If a test has an explicit KILL mark ("KILL if the upper end < X"), the bar is X.
- Where several conditions failed, each is recorded.

## Classes (computed by a program from the extracted numbers, not by hand)

For each failed condition:
- **Informative:** the whole 95% interval lies on the failing side of the bar. For example, a gain bar of 5% with an interval of [.2, 1.2].
- **Borderline:** the interval contains the bar.
- **Unreadable:** there is no interval (a point only, or no number).

For each unit:
- **Informative** if at least one failed condition is informative, since that condition alone settles the kill.
- Otherwise **borderline** if at least one is borderline.
- Otherwise **unreadable**.
- If the whole interval lies on the *passing* side of the bar for every failed condition, the unit is "inconsistent". It is checked by hand against the source and reported.

**Proxy-limited** is a flag on informative and borderline units, not a class.

## Marks

- **PASS** (the paper's count of kills stands, with one sentence): informative kills are 80% or more of the kill denominator.
- **KILL** (the paper must name which kills could not see their own bar): under 80%.
- **Reported as description,** besides the verdict: the share that is both informative and not proxy-limited.

## Positive control

- Three made-up tests are planted among one extraction agent's units. Their result files sit in a scratch folder and are written in the archive's style. Each has a pre-registered bar, an estimate and its interval (or none), and a kill verdict.
  - One is built to be informative: a bar of 5% and an interval of [.4, 2.1].
  - One borderline: a bar of 3% and an interval of [-1.8, 6.0].
  - One unreadable: a bar of .20, a point only.
- The agent is not told that any unit is planted.
- **The control passes** if the program classifies all three correctly (3 of 3). If it does not, the extraction is redone with a sharper brief before any count is read.

## Blind recount

When the table is done, a fresh agent gets only these rules and the list of units with their source paths. It extracts the bars and intervals again, and the same program classifies them. Its class counts are compared with mine. Every unit where the class differs is settled by reading the source, and listed.

## Report

To the lead:
- counts per class, and the non-kill columns;
- the PASS or KILL;
- the share both informative and not proxy-limited;
- the reopen list: idea, why its kill cannot see its own bar, and the cheapest fair retest with its cost. This is input for the lead to rank, not a plan;
- at most two sentences for paper section 5.6.

Results go in `RESULT.md` in this folder, with the table as `units.csv`.
