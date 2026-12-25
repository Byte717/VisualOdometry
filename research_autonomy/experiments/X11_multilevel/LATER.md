# What to try after the first test (a proposal, nothing runs without the owner's yes)

> **2026-12-25: Design A ("real levels") has been tested since, as X30, with groups of 32 on a fair bed: FAILS (D167, `../X30_x11_fair_bed/RESULT.md`).** Groups of 4 stay untested.

2026-12-23. Paper only: nothing was run, trained or downloaded for this page. It draws on the seven designs in `later_*.md` and the check of them in `later_check.md`. The first test (`PLAN.md`, `SPEC.md`) is unchanged and runs first. GPU hours below are estimates, not timed.

## The plain answer first
- **Most forms of the idea cannot be faster than ordinary parallel training on this kind of net, whatever the groups are.** If a GPU trains one group but still computes the whole network, each update costs the same or more. The design can then win only by needing far fewer updates. Against local SGD on 4 GPUs the sums (in `later_check.md`) say: K-FAC-type blocks would need at most 0.17 of local SGD's updates, head blocks 0.14, activity groups 0.79, and shards trained at the same time 0.77 to 0.86. None of the published work we read shows cuts that large for groups of one network.
- **Only two forms skip real work:** (1) a narrow copy of the network trained in "levels", and (2) freezing settled bottom layers and caching their outputs. The second is mostly published (progressive freezing), and the owner's part in it is only the rule for when to freeze.
- So at most **two** designs deserve more work, and both are small. If both are killed, I would say plainly that nothing in this direction deserves more GPU time on dense nets.

## Design A: real levels (a narrow copy of the network, V-cycles), from `later_levels.md`
- **Group:** 4 neurons of one layer, found by pairing on the measured coupling. Each group becomes one neuron of a narrow copy (1,568 to 392 per layer). The narrow neuron is the group's leader. Controls are random groups and groups of similar weights.
- **Cycle:** go down to the narrow net, train it 32 steps, add the change back to every member weight, then take 4 ordinary steps that repair the differences inside groups. Repeat all through training. This is the owner's "leaders trained together, corrections passed down, repeat", and the narrow net is a real smaller network (0.097 of a step's work).
- **What decides it:** e = how many ordinary steps one narrow step is worth. Work is saved if e > 0.11. Seconds on one GPU need e > 0.26. Beating local SGD on 4 GPUs on this net needs e > 0.62.
- **Kill test, about 0.5 GPU hours (cap 1):** on the X11 net, from save points at 20% and 50% of ordinary training. It is dead if e < 0.11 at both points (median of 3 seeds); only the published "start small, grow once" would be left. The owner's coupling part is dead if e(coupling) < 1.1 x e(random). The bed is void if the 392-wide net alone reaches the target.
- **If it passes:** a race to target with 10 paired seeds against ordinary training, the narrow net alone and "grow once", about 4 GPU hours (cap 8).
- **Odds (judgement):** saves 10% of work over the better of ordinary training and "grow once": 1 in 6. Coupling groups 10% better than random: 1 in 6 (a 2024 paper found the choice of merged neurons hardly mattered). Faster than local SGD on 4 GPUs: below 1 in 20.

## Design B: a cheap check of coupling inside a layer, from `later_curvature.md` (diagnostic, not a speed claim)
- **What it is:** the curvature factors that K-FAC keeps anyway give a much less noisy measure of how hidden units of one layer are coupled than X11's 1,024 draws.
- **Test K0, about 0.2 GPU hours, on X11's save points, with no new training:** count the preconditioned steps needed with whole-layer blocks, coupling blocks and 10 random groupings. Kill if, at every save point, random needs less than 1.05 times the steps of coupling, or whole layers less than 1.10 times random, or the coupling inside groups is under 1.25 times random.
- **Use:** it tells cheaply whether there is any structure for any grouping to use. It should **not** go on to a speed race: the check found it would need about 6 times fewer updates than local SGD (odds below 1 in 30), and the curvature factors cost about 1 step per step if refreshed every step, not 0.06.

## What to do after each outcome of the first test
| First test says | Do next | GPU hours |
|---|---|---|
| **Grouping WORKS** (speed works or not) | Design A with coupling groups, because it turns a good grouping into skipped work. Then the second net that `SPEC.md` already plans (a small convolutional or transformer net). | 0.5, then up to 8 |
| **FAILS, coupling well measured** (too even, or groups no better than random) | All grouping-based designs are very likely dead on this net. Only Design A is left, because it asks a different question ("which neurons can share one move"). Run its kill test only if the owner wants the direction kept alive. | 0.5 or nothing |
| **UNCLEAR, the coupling could not be measured** | Design B first (K0). If it finds structure, the idea is reopened with this lower-noise measure. If not, treat it as FAILS. | 0.2 |
| **UNCLEAR for another reason** (measuring ate the saving, or the cut step broke) | Design A, which needs no per-step measuring and no cut step. | 0.5 |

## Dropped for now, and why
- **Activity groups, shards trained at the same time, K-FAC blocks for speed, head blocks:** each must cut updates far below local SGD (above). Activity groups also only change the price of finding groups, not of training them.
- **Freeze and cache** (`later_against.md`): likely to save time (1 in 2), but it is published progressive freezing; the owner's rule beats simple rules by 10% only about 1 in 7. Kept on the list for an ordinary speed-up, not as a test of the idea.
- **Fine-tuning by algebra:** needs about 370 MB of new downloads and rests on guessed step counts.

## Total
Kill tests: at most 0.7 GPU hours (A 0.5, B 0.2). Only after a pass: up to 8 more for A. All on GPUs the main fresh-data test does not need, after the first test ends and after the owner's yes.
