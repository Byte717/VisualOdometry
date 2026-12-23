# Training a network in coupled groups on several GPUs: plan for the first small test

**2026-12-23. Only a plan: nothing has run.** Checked by three independent reviewers; exact rules in `SPEC.md`.

**Your idea.** Neurons share a group when changing one changes the best value of the other. We measure this from how their gradients move together. Each GPU trains one group. Each group's leader is the direction the group just moved. The leaders are adjusted together, the change is passed down to every weight, and the cycle repeats. One level of leaders for now.

**Already known:** changing blocks in parallel and then finding the best mix of their moves (Ferris and Mangasarian, 1994); groups by coupling outside neural networks; and, in networks, parallel groups by layer or by position (2024, 2025). **New would be:** choosing a network's groups by measured coupling, tested fairly against random groups. A new combination, not a new principle. We are about 80% sure this is unpublished; theses and patents were hardly searched.

**The hard part.** A GPU that trains one group but computes the whole network can gain at most 1.4 times over one GPU. So we also test a cheaper step. The strongest rival is probably local SGD: every GPU trains the whole network, and they average now and then.

## The test
- Fashion-MNIST (small clothing photos), 4 equal layers, 9.9 million weights, 4 groups.
- **Groups** by coupling, at random and by layer, with the same leader step and the same total compute. The cost of measuring the coupling counts.
- **Baselines:** ordinary training on one GPU; on four GPUs local SGD and data-parallel training (all GPUs share every step).
- **Bad idea or bad implementation?** Made-up problems where coupling must win, a check that the coupling is measured well enough, and runs without leaders.
- Three versions with equal tuning. The best one is repeated 20 to 40 times from new random starts. The version closest to your wording costs 1.8 times as much per step and will probably drop out; its practice result is reported if its coupling can be measured.
- **Reported for every method:** final accuracy, wall-clock time, total GPU time, data sent between GPUs. In tuning and in the final runs one GPU trains the four groups in turn, which is the same mathematics (this is checked). Real parallel times come only from the runs on 4 GPUs.

## What counts, fixed now
| | WORKS | FAILS |
|---|---|---|
| **1. Grouping** (compute needed) | Every kind of random groups needs at least 10% more, clear of chance, at equal accuracy | A 10% advantage over at least one kind of random groups is ruled out |
| **2. Speed** (seconds on 4 GPUs, timed only if 1 works) | The fastest rival needs at least 10% more, clear of chance, at equal accuracy | A 10% advantage over at least one rival is ruled out, accuracy is shown to be more than 0.3 points worse, or the groups miss the target already in tuning |

- **UNCLEAR:** anything else. If the groups lose to random groups or miss the target, and the coupling could not be measured well enough, that is UNCLEAR, not FAILS.
- Target: ordinary training's accuracy minus 0.3 points. "Equal" means at most 0.3 points worse. If the groups cannot reach the target, I compare them at a target 0.5 or 1 point lower and say so beside the word.
- You get a word for each question and one overall: "stopped, not finished" if the test is cut short, otherwise the worse word.
- A 20% advantage would show in 8 or 9 of 10 cases, a 10% one often ends UNCLEAR. Better accuracy is not claimed.

## GPU hours (estimates; nothing has been timed)
| Work | Hours |
|---|---:|
| Checks, made-up problems, does coupling matter in a real network | 4 |
| Tuning, equal for all methods | 13 |
| Final runs and a timing check on 4 GPUs | 10 |
| Only if grouping works: timed runs against the rivals | 7 more |
| Only if results scatter a lot: more repeats | 4 more |

**About 27 hours, at most 38, hard stop at 40.** It runs only when the main test needs nothing. **I report after the first 4 hours,** then go on unless you stop me. If even perfect groups save under 10% on the made-up network, I wait for your answer.

## Afterwards
- **Works:** I propose a second small test. No depth model without your yes. **Only grouping works:** you decide.
- **Grouping fails or is unclear:** everything stops and I tell you which part broke. "Fails" means this version on this test; the idea stays open, with a list of versions to try.
- **My forecast (a judgement):** coupling beats random groups 1 time in 4 or 5; it also beats the rivals less than 1 in 10.

**Needed from you:** a yes to the plan, the 40-hour limit and a 31 MB download (Fashion-MNIST, MIT licence).
