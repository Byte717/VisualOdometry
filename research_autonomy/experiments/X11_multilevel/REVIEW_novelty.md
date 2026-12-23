# X11 review: prior work and claims

2026-12-23. Independent reviewer; I did not write the plan. Reading only: nothing run, trained or timed, no data or weights downloaded. I did not read the other reviews.
Marks: [S] = I opened the paper or its abstract page. [O] = search result only.

## Verdict

**Not ready to send to the owner yet. Two text fixes are needed; neither changes the experiment.**

- I found **no paper that does the whole idea for neural networks** (groups by measured coupling, trained in parallel, leaders solved together, passed down, compared with random groups). "About 80% sure" is a fair number for that sentence.
- But the plan **misses the closest older work** and **describes its nearest paper wrongly**. Outside networks, both halves of the idea are published: the leader cycle in 1994, and grouping by the Hessian for a non-convex problem in 2016.

## Blocking

### B1. "What exists" is wrong about the cycle (PLAN.md; PRIOR_WORK.md, "What is new" and row 1)

The plan says the full cycle exists with groups of neighbouring layers (Lee and others 2024), right after describing a cycle where the change goes down to **every weight**. That is not what Lee does. I read the method section [S]:
- The joint step trains only the **first layer of each group**. All other weights are held fixed, and the result is written back into those first layers only. The other members do not follow.
- The joint step comes **first**, then the parallel groups, then a global step.

The cycle that SPEC 5.4 to 5.7 really runs is much older, and none of the files mentions it:

| Paper | What it does | Missing against the idea |
|---|---|---|
| **Ferris, Mangasarian. Parallel Variable Distribution. SIAM J. Optim. 4(4), 815-832, 1994.** https://doi.org/10.1137/0804047 [S, abstract through Crossref; the publisher's page refused my reader]. Algorithm checked in Solodov, New Inexact Parallel Variable Distribution Algorithms, 1997, https://pages.cs.wisc.edu/~solodov/mvs97upvd.pdf [S] | Each processor changes its own block in parallel. Then the best point is searched in the affine hull of all the points found, and the cycle repeats. With blocks that do not overlap this is the same search as SPEC 5.6: theta0 + sum of alpha_g D_g, all alpha found together | The parts I read do not choose blocks by coupling. General smooth problems, not mini-batch network training. Among the 107 papers that cite it, no title is about training a network in coupled groups |
| **Guo, Hug, Tonguz. Impact of Power System Partitioning on the Efficiency of Distributed Multi-Step Optimization. 2016.** https://arxiv.org/abs/1606.00031 [S]; also https://arxiv.org/abs/1605.09785 [S] | Closeness of two units = sum of \|H_ij\| over their variables (plus a grid term), then spectral clustering, then blocks solved in parallel. This is the owner's space, on a power-grid problem that the second paper calls non-convex. 14-bus grid, shortest horizon: 65 iterations on average, against 124 for an arbitrary split | Not a network. No leaders. The rival is one hand-picked split, not random draws |
| **Omidvar, Li, Mei, Yao. Cooperative Co-evolution with Differential Grouping. 2014.** https://homepages.ecs.vuw.ac.nz/~yimei/papers/TEVC13_OmidvarLiMeiYao.pdf [S] | Groups by measured interaction, compared directly with random grouping on test functions; the authors report the better result overall | No gradients, no leaders, not networks. PRIOR_WORK row 33 says "no page opened"; this link works |

Why this blocks: the owner asked for prior work on block coordinate descent and "what would be new". The page names the wrong source for the cycle and does not say that the leader step is 30 years old.

**Change.** Add the three papers to PRIOR_WORK, correct row 1, cite the 1994 paper at SPEC 5.6, and replace the two paragraphs in PLAN with, for example:

> **What exists.** The cycle is old: blocks changed in parallel, then the best mix of all the blocks' moves found together, then repeat (Ferris and Mangasarian 1994). Outside networks, groups by coupling have beaten random or arbitrary groups in several tests (2012 to 2016), not in all. For networks there are layer groups with a joint step on one layer per group (Lee and others 2024), neuron groups picked by position on separate GPUs (Filippova and others 2025), and leaders for weights that move together (Brokman and others 2024).
> **What would be new:** doing this for a neural network with groups chosen by measured coupling, and testing that fairly against random groups. A new combination and a missing comparison, not a new principle. I am about 80% sure it is unpublished; theses and patents were hardly searched.

### B2. The page is not one page, and one of the owner's points is missing from it (PLAN.md)

- Printed at 11 pt it takes **two pages**, with about a quarter of the text on the second. At 9.5 pt with narrow margins it still runs over. The owner asked for one page.
- The owner named four numbers to report: **final accuracy, wall-clock time, total GPU time, communication between GPUs**. SPEC 14 has all four. PLAN never says they will be reported.

**Change.** Add one line: "For every method I report final accuracy, wall-clock time, total GPU time and data sent between GPUs." Make room: shorten "Know this first" to two sentences, fold the GPU table into three rows (checks and tuning, final seeds, 4-GPU work), and shorten the download paragraph.

## Minor

1. **Own rule not kept.** PRIOR_WORK says that reading who cites papers 1 to 5 "must be done before any claim of novelty". PLAN makes the claim without saying this was not done. I did a first pass by **titles only** (Semantic Scholar): Lee 11, Filippova 1, CMD 8, Calandra 8, Scherrer 74, DC-SVM 178, Trotti 3. No title points to the whole idea. Another index (OpenAlex) counts a few more for Lee (15) and Calandra (12), so some were not seen. Write this down as done in part.
2. **PRIOR_WORK row 1, numbers.** "2.9 to 7.3 times" is credited to the coarse level. In the paper the rival also lacks the overlap and the synchronisation, so the gain belongs to all three together. It holds for the physics-informed nets; for the operator nets it is 0.64 to 1.7. The range "0.64 to 7.3" is not in the paper. (`prior_parts.md` row 2 has the same slip.)
3. **SPEC 7, "layer groups are known to be unstable".** Too strong. Filippova could not find a stable setting for one language model and says more tuning might work. Papers 1, 7 and 16 train with layer groups. Write "one paper could not make them train".
4. **How coupling is measured** is not on the page, although the owner gave an example (how gradients move together). One sentence is enough. Also say that there are **no higher levels** in this test and that a leader is a direction, not a member.
5. **"A true 20% saving."** The marks count how much more the random groups need. "Random needs 20% more" is a 17% saving. Use one wording. "Very likely" rests on a guessed spread (SPEC 11); say so.
6. **"20 new seeds"**: SPEC 11 allows 20 to 40. Say "20, up to 40".
7. **One-word answer.** If grouping works and speed does not, the word is FAILS, although the owner's own stop question was passed. Always print both words, so that he does not read it as "coupling does not matter".
8. **Layer-parallel and independent subnet training** were named by the owner. PRIOR_WORK covers them (13, 27); if there is room, say in half a line that neither chooses groups by coupling.
9. **A variant worth listing first under "untried" (SPEC 15).** In the 1994 method each processor may also move every *other* block along one direction while it trains its own. Solodov's paper treats this as the main reason the method works well. It is the owner's leader idea used inside the local training, and it targets the exact problem that frozen groups have. It fits his wish to keep the direction open, since he expects the result to depend on the implementation.
10. **Small corrections in PRIOR_WORK.** Row 8: the arXiv title is "Multilevel-in-*Layer* Training"; the text and the journal use "in-width". Row 26: the paper does define \|H_ij\|/sqrt(H_ii H_jj), but it finds its blocks from squared gradients. Row 2: the training times in that paper are simulated, not measured. Worth adding: Zhang and others 2025, https://arxiv.org/abs/2505.18107 [S, abstract], which extends CMD (leader weights) to image compression.

## What I checked

- **Links: all real.** All 50 arXiv numbers in PRIOR_WORK lead to the paper named, with fitting titles and years; the first authors fit where one is given. The DOI and the SEDONA page open. Fashion-MNIST: sizes, MD5 sums and MIT licence match the project page.
- **Nearest papers, read in their own text:**

| Paper | Does it do what the plan says? |
|---|---|
| Lee 2024 | Parallel layer groups: yes. "Full cycle": **no**, see B1 |
| Filippova 2025 | Yes: slices by index, 32 nodes, 15% fewer operations at matched quality, by-layer variant diverged |
| Brokman 2024 (CMD) | Yes: 92.43 against 90.91; averaging 92.22 and 92.28; leaders alone failed |
| Scherrer 2012 | Yes: clusters win for weak regularisation, lose on the clock for the two stronger settings |
| Hsieh 2014 and 2016 | Yes: clusters beat random groups; 32 machines in 2016 |
| Calandra 2019 | Yes: leader neurons picked by algebraic multigrid, about 2 times fewer operations on average |
| Angino 2026 | Yes: 115.88 s per epoch against about 40 s |
| Trotti 2023 | Yes: random groups of weight tensors |
| Golechha 2025 | Yes: 0.6 against 0.5 for random at 2 clusters |

- **New searches,** other words than the reports: parallel variable distribution; Hessian graph or spectral partition in distributed optimisation; community detection to place neurons on devices; differential grouping for network weights; cross-curvature partitions; hierarchical optimisers with parameter clusters; co-activation clusters over workers; joint search over block directions; theses; patents.
- **Looked close, are not the idea:** two-level AdaGrad for graph networks (https://arxiv.org/abs/2608.22575 [S, abstract]) splits the data graph, not the weights. Recursive AdaGrad (https://arxiv.org/abs/2507.11513 [S]) uses layer groups. Two-level Gauss-Newton (https://arxiv.org/abs/2612.06876 [S, abstract]) splits the physical domain. Mode Dynamics (https://arxiv.org/abs/2610.40143 [S, abstract]) analyses training and does not speed it up.
- **Limits.** Citing papers by title only. Paywalled papers, theses and patents only through web search. I did not re-check the numbers in the other PRIOR_WORK rows.

## Against the owner's message

| Point | In PLAN? |
|---|---|
| Space, groups, parallel training, leaders, pass down, repeat | Yes; how coupling is measured and "no higher levels" are not said (minor 4) |
| Main test first, only spare GPUs | Yes |
| Prior work, what is new | Yes, but needs B1 |
| Pass marks fixed before running, independent review | Yes |
| Small net, public data; coupling, random, layer; same leader step and compute; ordinary training; several seeds | Yes |
| Accuracy, clock time, GPU time, communication | Only in SPEC (B2) |
| Stop if coupling does not beat random | Yes |
| Speed first; better accuracy is a separate claim; no depth models without a yes | Yes |
| One page with GPU hours | Hours yes; two pages (B2) |
| Works, fails or unclear in plain words; direction stays open | Yes (minor 7 and 9) |
