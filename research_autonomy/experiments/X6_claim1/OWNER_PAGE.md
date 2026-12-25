# The main test after the misfit: what you have to decide
2026-12-23, by the lead. Nothing was measured on the scored photos. No depth model has seen any photo of the two new sets.

**My advice: stop this test here and finish the paper without it.** Both sets stay unseen, so they can still be used if the makers correct them.

## What is wrong
The laser depth that we would use as the truth does not lie exactly on the photos. The fault is in the makers' data, not in our program. Sizes below are measured on the few scenes we had already opened.

| Set | Fault | What it does to the true distance | Our limit for all such errors together |
|---|---|---|---|
| Walking (Wanderland) | camera place filed about 6 cm off, seen in 1 scene | about 2 to 3.5% too near, always the same way | 2.5% |
| Trucks (MAN TruckScenes) | laser about 4.4 cm too low, seen in 6 photos of 3 scenes | about 1 to 2% too far, always the same way | 2.5% |
| Trucks | photo up to 30 ms late, differs per scene | under 1%, no fixed direction | 2.5% |

How many other scenes are affected is not known.

## Why it matters
The test asks whether two families of models make the same size mistakes. A wrong truth makes *every* model look wrong in the same way, which looks just like a shared mistake. In made-up trials, a claim that is just barely false passed on the walking set in 4 to 30% of runs with this fault, and in 1% or less with a right truth.

## What we tried to find
- **Keep only the parts of a photo where the fault does not matter:** too little is left (at most 98 cells per photo; 173 are needed).
- **Accept the fault as measuring error:** on foot it is about as large as the whole limit.
- **Other sets:** none is open, large enough and proven to fit. The choice of places would also nearly decide the result.
- **Repair the data with our own measurement:** possible, but it means fitting the truth to the photos, which your plan does not allow.

## The choice
| | A. Stop here (my advice) | B. One repair trial |
|---|---|---|
| What happens | The paper says openly that the planned test did not run, and why | We measure the fault on scenes that are never scored, repair it, and ask two new readers. One failed mark ends it for good |
| Needs from you | your yes | a rule change: a repair that we measured ourselves |
| Work | about 3 agent hours for the texts, plus the check below (estimated) | 20 to 25 agent hours and a 5 to 15 GB download (estimated) |
| Chance that the test then runs | none | about 1 in 10 (a guess; 1 in 30 to 1 in 4) |
| Chance that it supports the claim on both sets | none | 1 to 2 in 100 |
| What the paper loses | the answer to its main question at new places | nothing more than with A if it fails |

Even without the fault, the test had only about 1 chance in 8 to support the claim on both sets, and 2 in 3 to refute it on at least one (corrected odds, limit .020).

**If you choose B,** the claim would have to hold with the makers' truth *and* with the repaired one, so that our repair can never help it.

## What A includes
1. The paper keeps its other results, among them the one on new photos: the average of four models had 16.5% [5.2, 27.6] less size error than the model named in advance.
2. The finding itself is printed. It is useful to others who use these two sets.
3. **The same doubt about our older sets is checked.** On the road sets, a truth that is off by 3 to 5% from place to place would alone explain the agreement between the two families. We found no text that says anybody has looked. Two readers will judge the laser on a fixed random sample of old photos. This can only weaken our case, and the paper needs it.
4. Two short questions to the makers are drafted. Nothing is sent without your yes. If a documented correction comes, the test can go on with its old rules.

Details: `after_misfit/` (four advisers, two reviewers), `fault_hunt/`, `ruler_check/ODDS.md`, `code/x6_height_lead_check.py`.
