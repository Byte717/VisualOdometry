# Check of the 7 "later" designs: arithmetic, novelty, attacks (2026-12-23)

**Answer first.** The arithmetic in all 7 files is right to within 4% on their own assumptions. Four costs were left out or understated, and one baseline is inconsistent:
- **curvature:** the true-Fisher factors cost about 1.0 u per step if taken every step, not 0.06 u.
- **curvature and heads:** on 4 GPUs they send 59 MB on every step, so their real rival is local SGD, not data-parallel training. Against local SGD they need about 6 to 7 times fewer updates.
- **heads:** the 3.5% Gram cost holds only for block-only Grams refreshed every 4 steps; full Grams on every step cost 42% of a step.
- **finetune:** the 300 LoRA steps of the saving sum do not match the "published 100-pass" LoRA of its own kill test (about 1,560 steps).

On one GPU and on one fast node, **none of the 6 designs that fit the owner's idea can beat ordinary training or local SGD unless it needs at least 20 to 85% fewer updates.**
- The only design whose saving rests on skipped work rather than on fewer steps is "against" (freeze and cache). It is mostly published progressive freezing.
- Of the rest, only "levels" saves work per step, and only while a narrow step is worth more than 0.11 big steps.

Novelty: every claimed difference survived one targeted search each (no paper found that does exactly that). Every design is a new combination, not a new principle. One cited paper (NG-LoRA, 2612.31559) does exist; it was checked.

Nothing was run except arithmetic: one script under 1 s with the system Python, because the shared environment is missing. No GPU and no download. Nothing else in X11_multilevel or code/x11 was touched.

## Common cost model (applied to all 7)
- **Network:** the X11 net, with 4 trained layers of 1,568 x 1,568 and P = 9.86 M weights.
- **Work:** per layer and image, the forward pass costs 1 and the backward pass 2 (1 for the signal, 1 for the weight gradient). The lowest trained layer sends no signal.
- **The unit u:** one ordinary step on 512 images is 11 layer-units, which is X11's u = 2.75 x 512 x P = 13.9 G multiply-adds.
- **Time (SPEC's assumptions):** 2.77 ms per u, plus 0.5 ms fixed per step.
- **Exchange:** 10 GB/s. A ring all-reduce sends 59.1 MB per GPU; an all-gather receives 29.6 MB.
- **Finding groups, joining and repair** are charged where they occur. No overlap of compute and exchange is assumed.

Reference points:

| Method | ms per update of 512 images |
|---|---:|
| Ordinary training, 1 GPU | 3.27 |
| Data-parallel, 4 x 128 images | 7.10 |
| Local SGD, H = 32 | 1.38 |

"Break-even" is the largest share of the rival's updates that a design may need and still tie in seconds.

| Design | Group / found by / cost | What is saved (common model) | 1 GPU: break-even vs ordinary | 4 GPUs: ms per update, break-even vs local SGD H=32 | Arithmetic check | Difference searched | Verdict and odds (mine) |
|---|---|---|---|---|---|---|---|
| **curvature** (K-FAC blocks chosen by coupling, low-rank leaders) | 392 units per layer, clustered on K-FAC factors; 0.2 u per regroup | Only second-order work; no forward or backward work is saved | 1.75 u = 5.35 ms, so it may need at most **0.61** of the updates (0.57 in work) | 8.35 ms, so at most **0.165** of local SGD's updates (0.85 of data-parallel's) | The per-step sums are right (solve 4 x 2 x 1568^3 = 2.2 u). **The factors are understated**: an extra backward pass with sampled labels (0.27 u) plus 8 outer products (0.72 u) cost about 1.0 u per step if taken every step. 0.06 u implies an update every about 16 steps or a subsample, which is not stated. Its 4-GPU sums use 4 x 512 images and data-parallel training as the rival; local SGD is the real rival. | No paper chooses preconditioner blocks by measured coupling (1 search). Shampoo blocks by index or by layer; mini-block Fisher by layer structure. Survives. | Correct, but in seconds it is a data-parallel second-order method. It beats local SGD only if K-FAC cuts updates 6 times. **Below 1 in 30** to be faster than local SGD; 1 in 8 that its grouping beats random blocks. K0 (0.2 GPU hours) is a good cheap test. |
| **activity** (co-firing x outgoing alignment) | 392 units, from activations the pool pass already stores; 2.3 u against X11's 17.5 | Only the cost of finding groups (0.15% of a run); training is X11's cut step | 1.66 u = 6.64 ms, so at most **0.49** of the updates; no win on one GPU, as stated | 1.75 ms (the design says 1.71), so at most **0.79** of local SGD's updates, or 0.70 with 6 regroups at 75 ms (matches) | Right within 2%. The forward-only derivation is an approximation: the Frobenius norm of the sum of a a' over images is not the |a|^2-weighted cosine, so q is a heuristic proxy, not an equality. | Co-activation clustering is found only for interpretation (MoEfication, modularity work). Local learning with neuron groups (2301.07635) trains groups of a layer in parallel with local losses, groups of equal size, not by activity. **Add 2301.07635 to its prior work.** Survives. | A cheaper measure of the same thing. Its value depends entirely on X11's grouping result. **1 in 6** to beat random by 10%; below 1 in 20 for speed. |
| **levels** (width V-cycles, narrow 392-wide copy, tau term) | 4 neurons merged into 1 by matching on q; at most 76 u per run | Real work per step: a narrow step is 0.097 u (checked: 2.63 / 27.1 layer-units) | Cycle 7.56 u, 38.7 to 40.3 ms = 11.8 to 12.3 big steps. It saves seconds only if **e > 0.26** (e = what one narrow step is worth in big steps), and saves work if e > 0.11 | It beats local SGD only if **e > 0.62**; the narrow phase does not spread over GPUs | **Exact.** Every break-even and worked number was checked (e = 0.25 / 0.5 / 1.0 rows, 945 u, 5.0 s vs 8.2 s). The narrow steps are bound by the fixed cost (0.27 ms of compute against 0.5 ms fixed); a larger narrow batch would help. | 2211.06515 exists (also published 2023 as multilevel-in-width); the V-cycles in width are confirmed. 2404.07999 exists: about 20% saving for BERT/GPT base and 51.6% for BERT-Large (abstract). A random-group control and repeated cycles raced against growing once: none found. Survives as a missing comparison, not as a method. | The only design that saves work per step. Best placed for "fewer GPU-hours on one GPU". **1 in 6.** Its weakest point is that the slow directions lie inside groups, which the narrow net cannot see. |
| **parallel / T** (shards at once, brake from outside coupling, adaptive H) | X11 shards; 19 u per measurement | The cut step (backward work of the frozen rest skipped) plus half the bytes of local SGD | 1.5 u, so at most **0.49** of the updates; no win on one GPU, as stated | 1.6 to 1.8 ms, so at most **0.77 to 0.86** of local SGD's updates; it wins at equal H only below 1.8 GB/s (H = 32) or 0.5 to 0.6 GB/s (H = 128) | Right (the 0.1 GB/s example: 5.8 / 3.9 / 2.7 / 2.35 s checked). **The round-length model is optimistic:** 0.75/(1-s) holds if the ratio of error to progress is held fixed. If the error itself is bounded, H grows only like 1/sqrt(1-s): 1.22 times, not 1.5, at s = 0.5. | Partial Parameter Updates (2509.22418) confirmed: each node trains a fixed subset, with 15 to 21% fewer FLOPs at 1.3B on 32 nodes; nothing on how the subsets are chosen. A brake set from coupling: none found. Survives. | Wins only on slow links, and only if coupled shards allow rounds longer than local SGD's H = 512. **1 in 20** on an emulated slow link. |
| **finetune** (rank-8 algebra per sublayer, leaders solved together) | 24 sublayers of ViT-B/16 (by structure, free); coupling 387F per round | Fewer passes than LoRA, if few rounds suffice | Checked in its own units (F = one forward pass of one image), not on the X11 net: 10 rounds = 13,600F vs 300 LoRA steps = 39,400F (2.9x); at 20 rounds no gain | Not a parallel design; data-parallel gives about 2.3x | Sums right. **Baseline mismatch:** 300 LoRA steps x 64 images = 19 passes. The kill test's "published 100-pass" schedule is about 1,560 steps = 200,000F, so the ratio is 2.9 or 14.7 depending on which LoRA. The ratio rests wholly on guessed counts. Coupling at 1.44x per round: break-even at 31% fewer rounds (checked). | **NG-LoRA 2612.31559 exists** (18 Dec 2026, abstract read): K-FAC from one pass, rank-r curvature projection, per-layer trust-region rescaling, layer-wise factors. Its closed form is an initialisation followed by training. Joint solving across layers is not in the abstract, so it survives; it is close to K-FAC's own joint step size and to subspace methods (PVD / sequential subspace optimisation). | It needs a pretrained net and a download; it is not the owner's parallel idea. **1 in 5** that the coupling pays. |
| **heads / HLS** (head and slice blocks, one-sided least squares) | Whole heads or slices of 128 neurons; canonical correlations every 500 steps (0.01%) | Fewer steps only; 6% overhead per step | ≈1.06 u, so at most **0.94** of the steps (the design: 1,415 of 1,500, checked) | On the X11-net analogue: 10.1 ms, so at most **0.136** of local SGD's updates (0.70 of data-parallel's). Without its avoidable all-gather: 7.1 ms. | Sums right (29.4 M weights, 24.7 T per step, 0.65 / 0.69 s). **The Gram share is conditional:** full Grams with the 2048-wide MLP input on every step cost 42% of a step; 3.5% needs block-only Grams every 4 steps. **The 29 MB all-gather can be dropped:** the solves cost 0.1%, so every GPU can repeat them. | One-sided K-FAC per layer (FOOF, 2201.12250) and Adam-mini's per-head blocks confirmed as near. Blocks of heads by input canonical correlation: none found. Survives narrowly. | It is a preconditioner, raced against SOAP and Muon. **Below 1 in 20** for the full claim. The CPU planted-model check and Stage A are sensible. |
| **against** (freeze settled bottom blocks, cache their outputs, coupling-drift rule) | Bottom runs of layers; drift checks at 2 u each, 40 u per run | **Real skipped work:** with k of 4 layers frozen, a step costs (11-3k)/11 = 1, 0.727, 0.455, 0.182 (checked) | 2.14 ms per step on average, so it may need up to **1.53x** the updates (1.6x in work; checked: 1,619 / 1,767 / 2,062 u) | 1.02 ms (frozen weights are not exchanged), so up to **1.34x** local SGD's updates | **Exact**, including the cache cost (3 x 98 batches x 1/11 u = 26.7 u) and the block-Jacobi divergence at kappa ≥ 1/3 (the spectral radius is (G-1)kappa). PipeTransformer: its ICML 2021 version reports **up to 2.83x**, not 2.4x (search summary; the arXiv v2 abstract was not opened). "116 s vs 40 s per epoch" was not checked. | FisherAdapTune (2606.10196) confirmed: within-layer Fisher drift, not cross-layer. **New prior work:** 2508.15033 caches frozen feature maps *with augmentation* (it caches the channels most sensitive to augmentation, and compresses them). That weakens the "at most 27% with augmentation" limit and narrows the novelty to the freeze rule alone. | The only design likely to save at all (**1 in 2**, but that saving is published). The owner's part, the coupling rule, beats simple rules by 10%: **1 in 7**. |

## Attacks that apply to several designs
1. **Wrong rival.**
   - curvature and heads are data-parallel methods. On one node at 10 GB/s the 59 MB exchange on every step makes them 6 to 7 times slower per update than local SGD at H = 32.
   - Their sums compare them with data-parallel Adam only. Either race them against local SGD, or combine them with it (then the result is a better local optimiser, not grouping).
2. **"Fewer steps" is the only lever in 5 of 7 designs**, and the required cuts are large:
   - curvature: 39% fewer steps than ordinary on one GPU;
   - activity and T: 21 to 23% fewer updates than local SGD;
   - heads: 6% fewer steps on one GPU against AdamW, but SOAP and Muon are the real bar.
   - Prior evidence for a step cut that large from block structure alone is weak: two-level K-FAC was re-tested without a speed-up (2303.18083), and Shampoo gained 1.28x on AlgoPerf.
3. **The leader step is itself known.** Solving for one factor per block's move on fresh data is Parallel Variable Distribution and sequential subspace optimisation. K-FAC's two-number rule is its two-direction case. No design should claim the join as new.
4. **The random-group control decides everything.** Re-drawn random partitions can themselves speed things up (2006.13591, cited by T). Every kill test should include a re-drawn random arm, as T's does.

## Order I would run them in (if X11 leaves the idea open), with the kill number first
1. **curvature K0** (0.2 GPU hours, no training).
   - It kills if N(random)/N(coupling) < 1.05, where N = preconditioned steps needed to cut the model gap 10 times.
   - It also answers cheaply whether within-layer coupling has any structure at all, which activity, T and heads depend on.
2. **levels kill test** (0.5 GPU hours). It kills if e < 0.11 at the 20% and 50% checkpoints.
3. **against** (0.7 GPU hours). It kills if the best freezing arm needs at least 0.90 of ordinary's work. Expected to pass in its published part only.
4. activity Stage A (0.3 h) only if X11 is UNCLEAR because the coupling was noisy.
5. T only if clumpiness ≥ 1.6.
6. heads and finetune only with the owner's yes to downloads.

## Sources opened or searched today
- 2612.31559 (abstract), 2508.15033 (abstract), 2404.07999 (abstract), 2301.07635 (abstract).
- Searches: 2509.22418, 2211.06515, 2606.10196, 2202.04124, 2309.06497, 2507.09029.
- Everything else is taken from the 7 design files and was not re-opened.
