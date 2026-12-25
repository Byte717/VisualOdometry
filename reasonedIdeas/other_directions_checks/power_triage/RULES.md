# PT1: power triage of PA1's reopen items. Rules, written before any power is computed

**Written:** 2026-12-25, about 02:20 EST. Frozen when committed (`HASHES.txt`).

**Approval:** the team lead, delegated by the owner (D146), "Task 2 ... APPROVED to run after task 1".
- Conditions: the same discipline as PU1; a positive control that reproduces X26's 43% at .20; at most 1 CPU h on the Mac, cluster CPU only for readouts that live there; no reopen is run.
- Owner's token rule: one reviewer, lean.

**Question.** For each of the 12 items on PA1's reopen list (`../power_audit/RESULT.md`), could a test see the effect it was built for? Answered for the test as it was run, and for the cheapest re-powered design that the archive's data could support.

**Not blind.** I know PA1's bars and intervals, and X26's control (43% at .20).

## Method: analytic, from each test's own interval

- **Inputs:** PA1's committed extraction (`../power_audit/extraction.json`): each failed condition's bar, failing side, estimate, interval and level, with the file:line it came from.
- **Noise:** SE = (half-width on the side that decides) / z, where z is the normal quantile of the interval's level (95% two-sided gives 1.96; 90% gives 1.645).
- **Power at a true effect θ:** the probability that the test's **own rule** passes, with the estimate ~ Normal(θ, SE²), and the interval rebuilt as estimate ± z·SE. For example:
  - "point ≥ bar and lower end > 0" passes when est ≥ bar and est − z·SE > 0;
  - "spread ≤ limit" passes when est ≤ limit;
  - a rule with several conditions passes only when all of them hold, each taken from its own extracted interval and treated as independent. That is an approximation, stated per item.
- **Power at the bar itself is at most about 50%** for any rule whose point must clear the bar. So "power ≥ 80% at its bar" (the lead's wording) is read as power ≥ 80% at a true effect **25% beyond the bar, toward passing**: 1.25 × bar for "≥ bar" rules, 0.75 × limit for "≤ limit" rules.
  - For rules whose bar is 0 ("interval above 0"), the margin is the **design effect** that the test's own rules or plan name. If none is named, it is 5% for gains in %, and it is marked as a default.
- **MDE80:** the true effect at which the rule passes with probability .80, reported per item.

## Positive controls (they must pass, or nothing is read)

- **P1, X26:** the method applied to X26's home rule (rise ≥ .10 and 90% lower end > 0). SE comes from the median 90% width of X26's planted trials at c = .20 (`research_autonomy/experiments/X26_k44_retest/records/controls.json`). The power at .20 must fall within **43% ± 10 points** of X26's simulated 43%.
- **P2, an informative kill:** PA1's R3.cam3, camera-3, 1.7% [1.1, 2.3] against a bar of 3. The method must give power ≥ 80% at 1.25 × 3 = 3.75, since a narrow interval can see that.

## Per item: the class and the re-powered design

1. **readable as run:** power ≥ 80% at the margin. Then the kill could see its bar after all, and PA1's class is revisited.
2. **reopenable:** not readable as run, but a re-powered design reaches 80% at the margin within what the archive's data supply.
   - The data needed: n_needed = n × (SE / SE_needed)², in the test's own unit (scenes, sites, signs, seeds).
   - **Within supply:** n_needed ≤ the number of independent units the archive can provide for that test, read from its files with a citation. Examples: unused judge scenes, sets already on disk, more seeds of an existing recipe.
   - The design names those units and its cost.
3. **not readable, stays closed:** no design within supply reaches 80%.
4. **not triageable:** there is no interval to estimate noise from (R3.ws3, R3.tt1, X11.speed in PA1). It stays closed unless a recount supplies an SE, and the cheapest way to get one is named.

**TB1** (a one-sided bound, not a gain) is reported as "not applicable". PU1 and X20 have since taken its question.

## Fixes after the single review (before the freeze)

1. **Rule types are not inferred from wording.** `rule_types.json` fixes, per condition, whether it is a point or an interval rule and which conditions form one quantity.
   - R4.C1's two near-duplicate "interval above 0" conditions are one quantity, at the worse of the two.
   - R3.sweep.4's two conditions are independent quantities.
2. **Reopenable needs the same question within limits.** The supply records, with citations, whether it keeps the test's estimand (`same_estimand`) and stays within limits (`within_limits`).
   - **reopenable** needs n_needed ≤ supply with both flags true.
   - **reopenable only as a new test** has n_needed ≤ supply, but the supply changes the estimand or is not allowed.
   - K7's supply is 18, the usable scenes already used: nothing is added within limits.
   - Where the estimator weights sets, families or cameras equally (R4.C1, K44, R3.cam1A, R3.d15), scaling n by sites is **optimistic**, and it is flagged.
3. **One criterion for "readable" and for n_needed.** Joint power over the independent quantities (their product) must reach .80. The unit factor k is solved for that same joint power. The power if the quantities were fully dependent (the minimum) is also reported.
4. **K44:** K44 names no design effect, and .5 was a self-test plant. So K44 is recorded as closed by X26 (not readable at its own bar), with a sensitivity at design effects .2, .4 and .5. The 5% default design effect applies only to bar-0 rules in %, and is flagged as a default.
5. **TB1** reads "not applicable", not "not triageable".
6. **P2** uses only camera-3's consensus condition (1.7 [1.1, 2.3] against 3).
7. **P1** takes SE from the median lower half-width of X26's 60 planted trials at c = .20, and evaluates power at their mean planted rise. It must fall within 43% ± 10 points.
8. **For spread rules (K7, K13)** the power with the other half of the interval is also reported, because a bootstrap interval of a spread is asymmetric. R3.sweep.4's gain SE is driven by one outlier scene, which is noted.

**Frozen files:** RULES.md, pt_run.py, rule_types.json and supply.json (`HASHES.txt`). The output `result.json` refuses to be overwritten.

## Process

1. Rules, then the program `pt_run.py`. Before the freeze it is tested on made-up items only (`selftest` passes).
2. One fresh reviewer, whose findings are all taken in above; then a commit by path.
3. One run, which takes seconds; then a blind recount of every class that would reopen an item or revise a PA1 class.

**Output:** `RESULT.md`, with one row per item: class, MDE80, power at the margin, n_needed against supply, and the cheapest re-powered design for any reopenable item.
