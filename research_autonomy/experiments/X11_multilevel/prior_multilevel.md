# X11 prior work: multigrid and multilevel training of networks

Date: 2026-12-23. Reading only. Nothing was run, timed or trained, and no data or weights were downloaded.

Marks: [S] = I opened the paper or its abstract page. [O] = I only saw it in a search result.
"Text" = I checked the figures in the paper's own text. "Reader" = the figures come from a page reader's summary and were not checked line by line.

## Short answer

- **The cycle is not new.** Groups trained in parallel, one leader per group trained together, the change passed down, repeat: this exists (paper 1). Its groups are runs of layers.
- **Coarsening neurons by coupling is not new.** Paper 2 picks leader neurons from the Gauss-Newton matrix; paper 3 pairs neurons by weight similarity. Neither trains the groups in parallel.
- **What I did not find:** groups of neurons or blocks formed by *measured coupling*, used as the *parallel* pieces, with a leader step on the same groups, tested against random and layer groups at equal compute.
- **So this is a new combination and a missing comparison, not a new principle.**
- **Main warning:** the one close method with published multi-GPU times was about 3 times slower per epoch than plain Adam or SGD (paper 5). The most careful test of leaders across layers found no gain (paper 8).

## Papers, nearest first

| # | Paper | Mark | What it does; coarse level | Several devices timed? Baseline? | Difference from the idea |
|---|---|---|---|---|---|
| 1 | Lee, Kopanicakova, Karniadakis. Two-level overlapping additive Schwarz preconditioner for training scientific ML applications. 2024. arxiv.org/abs/2406.10997 | [S] part text, numbers reader | Splits weights into overlapping runs of layers. Trains the runs from the same start point (parallel by design), adds the changes, then a global L-BFGS step. Coarse level = the first layer of each run, trained together: a "leader" that is one member. | No GPU count or wall time given. Against L-BFGS and the one-level version. Gradient-evaluation gain over one level 0.64 to 7.3 times. | Groups by layer order, not coupling. Only the leader layer moves in the coarse step; its group does not follow. No mini-batch noise. Physics problems only. |
| 2 | Calandra, Gratton, Riccietti, Vasseur. PDE solution by networks trained with a multilevel Levenberg-Marquardt method. 2019. arxiv.org/abs/1904.04685 | [S] part text | Builds a neuron-by-neuron matrix from J^T J (summed over input weight, bias, output weight), then uses classical algebraic multigrid (Ruge-Stueben) to choose coarse neurons and interpolate the rest. Coarse level = algebraic coupling. | No. Against one-level Levenberg-Marquardt. About 2 times fewer operations on average. | Closest use of real coupling. One hidden layer, tiny problems, full batch. No parallel groups, no random control. |
| 3 | Ponce, Li, Mao, Vassilevski. Multilevel-in-layer (in-width) training for DNN regression. 2022. arxiv.org/abs/2211.06515 | [S] text | Pairs neurons or channels by the cosine of their weight rows, averages each pair, trains the narrower net with a correction term, passes the change back. V-cycles, 2 to 5 levels, pairs redone every 10 to 50 cycles. Coarse level = width. | No, one V100. Against SGD in "work units". Loss equal or better. | Similarity of weights, not coupling of the loss. All levels run one after another. The claim is better generalisation, not speed. No random-pair control. |
| 4 | Brokman and others. Enhancing neural training via a correlated dynamics model (CMD). ICLR 2024. arxiv.org/abs/2312.13247 | [S] reader | Clusters single weights whose values move together over epochs. Each cluster has a reference weight; the others follow as a*w_ref + b. | No, no measured time saving. Against SGD and others. Federated test: 48% of the traffic at equal accuracy (preliminary). | Has the "move together" space and the leader. Clusters are not trained in parallel. Training only the leaders after warm-up **failed**. |
| 5 | Angino, Capriqi, Likaj, Trotti, Krause. Non-monotone preconditioned trust-region method (NAPTS). 2026. arxiv.org/abs/2605.14860 | [S] text | Blocks of layers trained in parallel with a few local Adam steps on stored activations and gradients, changes added, a trust-region test accepts or shrinks the sum. "Coarse-space" here means this summed step; there is no leader level. | **Yes, 4 A100.** CIFAR-10, 1.2M weights: 115.9 s per epoch, against 169.1 s for the older version and **about 40 s for Adam/SGD**. | Groups by layer. No leaders. Slower than ordinary training. |
| 6 | Cruz Alegria, Capriqi, Likaj, Trotti, Krause. Additively preconditioned trust-region strategy for ML (IAPTS). 2025. arxiv.org/abs/2512.14286 | [S] text | Same family. 2, 4 or 6 groups, one GPU each, MNIST and CIFAR-10. | Runs on several GPUs but plots by epoch. Authors put one step at about 3 times an Adam/SGD step and say it is not meant to beat tuned Adam or SGD. | No coupling groups, no leader level. |
| 7 | Trotti, Cruz Alegria, Kopanicakova, Krause. Parallel trust-region approaches in neural network training. 2023. arxiv.org/abs/2312.13677 | [S] part text | Gives each parallel copy a **random** set of parameter tensors to train, rest frozen; adds the changes; then a global step. MNIST and CIFAR-10. | No wall time. Against tuned SGD, Adam, L-BFGS, by epoch. Accuracy similar. | Random grouping is already a published choice that works. Not compared with other groupings. |
| 8 | Koroko and others. Analysis and comparison of two-level KFAC methods. 2023. arxiv.org/abs/2303.18083 | [S] text | Layer blocks plus a leader step: one or two directions per layer, solved together (all-ones, slowest mode, the block's own step, and more). | One device type (A100). Against KFAC, Adam, SGD. | **Negative.** On autoencoders and CNNs the curves with and without leaders lie on top of each other, although each step was closer to the exact one. Small gain only on deep linear nets. |
| 9 | Tselepidis, Kohler, Orvieto. Two-level K-FAC preconditioning. 2020. arxiv.org/abs/2011.00573 | [S] text | First version of 8. One weight per layer as coarse level. | One GPU. Clear gain on a 64-layer linear net, much smaller on ResNet110. | Groups = layers. Optimiser step only; no separate training of groups. |
| 10 | Wolinski. Gathering and exploiting higher-order information when training large structured models. 2023, v4 2025 (ECML PKDD). arxiv.org/abs/2312.03885 | [S] text | One step size per group along that group's own direction, found from a small S x S Newton system. This is the "one direction per group" leader step. | Same machine, wall time: VGG 4613 s against 1696 s for Adam. | No parallel groups. **Compares groupings:** neighbouring layers against interleaved layers (4 blocks: training loss 0.015 against 0.054; 2 blocks: 0.59 against 0.57). |
| 11 | Kopanicakova, Kothari, Karniadakis, Krause. Enhancing training of PINNs with domain-decomposition preconditioning. 2023. arxiv.org/abs/2306.17648 | [S] text | Layer groups trained in parallel (additive) or in turn (multiplicative), then a global L-BFGS step. No coarse level. | **Yes, up to 8 P100, minutes measured.** Burgers: L-BFGS 558.5, in turn on one GPU 40.7, parallel on 8 GPUs 14.4. | Physics nets, full batch. Every GPU holds a full copy. No coupling, no leaders. |
| 12 | Scott, Mjolsness. Multilevel artificial neural network training for spatially correlated learning. 2018. arxiv.org/abs/1806.05703 | [S] part text | V- and W-cycles; coarse weights through maps that follow the layout of the input grid. | No. Cost counted in weights, against training the fine net. | **Has a shuffled control:** the same map in random order starts equally well, then falls behind, at times below ordinary training. Not parallel. |
| 13 | Gu, Zhang, Liu, Cai. Decomposition and composition of deep CNNs. 2022. doi.org/10.1553/etna_vol56s157 | [S] text | Cuts the net by channels into narrow nets, trains them alone in parallel, joins them once, trains on. | **Yes, 4 V100, against data-parallel training on the same 4 GPUs.** Saves about 1/4 of the time on CIFAR ResNets. | Uniform cut, once, no leaders, no cycle. Best measured time result for groups by width. |
| 14 | Gratton, Mercier, Riccietti, Toint. Block-coordinate approach of multi-level optimization. 2023. arxiv.org/abs/2305.14477 | [S] text | Shows that multilevel methods are a kind of block coordinate descent and proves a cost bound. Coarse level = a smaller sub-network. | No. Cost units, physics nets. | Gives the theory link. Blocks run in turn and are not chosen by coupling. |
| 15 | Benedek, Koren, Fried. Gefen: optimized stochastic optimizer. 2026. arxiv.org/abs/2606.13894 | [S] text | Uses the same measure, \|H_ij\| / sqrt(H_ii H_jj). Proves that strongly coupled weights in a layer have similar curvature-scaled squared gradients, and finds blocks from squared gradients alone. | Memory and throughput, not this question. | Coupling measure and a cheap stand-in exist. Used only to save optimiser memory. |
| 16 | Park, Xu, Xu. Neuron-wise subspace correction method. 2022 (J. Comp. Math. 2025). arxiv.org/abs/2211.12031 | [S] text | Trains every neuron alone, in parallel, after an exact solve of the output layer. A damping step size is needed. | Runs under MPI; I saw no speed-up table in the parts I read. Against GD, Adam and a least-squares hybrid. | One hidden layer. One neuron = one group. No leaders. |
| 17 | Kopanicakova, Krause. Globally convergent multilevel training of deep residual networks. 2021. arxiv.org/abs/2107.07572 | [S] text | Coarse level = fewer residual blocks. | One device, seconds measured: 72 s against 144 s (SGD) and 156 s (Adam), CIFAR-10. | Best measured time for a true multilevel cycle that I found. Uses depth; nothing is grouped or parallel. |
| 18 | Zou, Zhang, Deng. A multi-level framework for accelerating training transformer models. ICLR 2024. arxiv.org/abs/2404.07999 | [S] part text | One V-cycle: merge neighbouring neurons and layers, train the small model, expand, blend with the old weights. | Counted in operations: 20% less for BERT/GPT base, 51.6% less for BERT-Large. | Neighbours, not coupling. Not parallel. |
| 19 | Guenther, Ruthotto, Schroder, Cyr, Gauger. Layer-parallel training of deep residual networks. 2018. arxiv.org/abs/1812.04352 | [S] text | Multigrid over depth to run forward and backward in parallel. Coarse level = fewer layers. | Yes, CPU cores. MNIST: 8.5 times faster on 128 cores (about 7% efficiency), against layer-by-layer training. Gain starts near 16 cores. | Splits the *computation*, not the choice of weights. No groups. |
| 20 | Jiang, Salvado-Benasco, Cyr, Kopanicakova, Krause, Schroder. Layer-parallel training for transformers. 2026. arxiv.org/abs/2601.09026 | [S] text | The same for BERT, GPT and ViT on GPUs. | Yes, up to 64 GPUs, against serial and data-parallel. Speed-ups in figures. | Inexact gradients made long runs diverge or stall. Fix: switch back to exact training. Two GPUs can be slower than one on small problems. |

Also read, less close:
- Kirby and others 2020, arxiv.org/abs/2007.07336 [S]: layer-parallel on GPUs. 10.2 times on 64 GPUs, but against a net spread over GPUs and run serially.
- Lee, Lee, Park 2021, arxiv.org/abs/2103.08802 [S]: "parareal" nets. VGG-16 on 4 GPUs saved 1.5%, while their data-parallel run saved 25.3%. ResNet-1001 on 6 GPUs saved 48.1%. The table that splits up one pass leaves out communication time.
- Southworth, Actor, Harper, Cyr 2026, arxiv.org/abs/2603.04827 [S]: multilevel training helps spline networks a lot; on the equivalent ordinary network it gave almost nothing beyond the coarse model.
- Dong, Zhang, Yao, Sun 2025, arxiv.org/abs/2505.02809 [S]: coupling between hidden neurons gets weak as the number of classes grows (theory for one hidden layer).
- Tsipinakis, Tigas, Parpas, TMLR 2026, arxiv.org/abs/2305.08742 [S]: random subset of weights as coarse level. 600 to 1,100 s per epoch against 18 s for Adam.
- Depth or sample hierarchies: Gaedke-Merzhaeuser 2020 (2004.06196) [S], von Planta 2021 (2108.04052) [S], Gratton 2023 (2302.07049) [S], Braglia 2020 (2006.15602) [S], Marini 2024 (2412.11630) [S], Cyr 2019 (1912.08974) [S, abstract].
- Cruz Alegria and others 2025, 2502.05133 [S]: the groups are data, not weights.
- Singh and others 2025, 2507.09029 [S]: overlapping sub-networks on different GPUs, chosen for balance, not coupling. No multigrid leader step.
- Kunstner, Balles, Hennig 2019, 1905.12558 [S, abstract]: see warning 5.
- Kim and others, SplitNet, ICML 2017 [O]: learns to split a net into independent groups, mainly for faster use after training.
- Yin and others 2023, 2310.07885 [S, abstract]: "leader-follower" networks, trained with local error signals. Not a multilevel method.

## Closest work

1. **Lee, Kopanicakova, Karniadakis (paper 1)** already has the whole cycle: groups trained separately, one member of each group trained together as the coarse level, change passed back, repeat. Missing: coupling groups, mini-batches, measured parallel time.
2. **Calandra and others (paper 2)** already has the coupling space: a neuron matrix from J^T J, and leader neurons picked from it. Missing: parallel groups, deep nets, mini-batches, a random control.

Put 1 and 2 together and most of the idea is there. I found no paper that does so.

## What seems new, and how sure I am

| Claim | Status | How sure |
|---|---|---|
| Groups by measured coupling (Hessian or gradients) used as the parallel training pieces | Not found | Fairly sure |
| The same groups also define the leaders and the correction | Not found | Fairly sure |
| Coupling against random against layer groups, same leader step, equal compute | Not found. Partial: papers 10 and 12 | Fairly sure |
| Real multi-GPU time of such a method, beating tuned ordinary training on classification | Not found. Paper 13 is the nearest win (no leaders, one join); paper 5 is a loss | Moderately sure |
| The cycle, the leader step, the coupling measure, algebraic coarsening of neurons | **Not new** | Sure |

I searched the open web only. I did not search patents, theses or non-English work, so a missed paper is possible.

## Notes on the lead's formulas (my own reasoning, not from a paper)

- d theta_j*/d theta_i = -H_ij / H_jj is right to first order for single weights when H_jj > 0. For whole units use -H_jj^-1 H_ji (blocks). A fair size is the norm of H_jj^-1/2 H_ji H_ii^-1/2.
- **The sign matters.** Example: f = a1 + a2, loss = (a1 + a2 - 1)^2 / 2, start at 0. The two weights have coupling 1. In separate groups each moves to 1, the sum is 2, and the loss is as bad as before. With K such weights in K groups the error is multiplied by (1 - K): -3 for K = 4, so it diverges.
- **This is why coupling groups should help:** both weights in one group solve it at once.
- **It is also why they may not:** one step size per group, solved jointly, also fixes the example (half a step each). A strong leader step can repair a poor grouping and hide the difference from random. Test with the leader step on and off.
- **Leader direction:** in this example "all move the same way" is the steep direction and "opposite ways" is the flat one. An equal move of all members is therefore not always the slow direction that a coarse level should fix. The group's own last change is a safer leader (as in paper 10).

## Warnings a design must respect

1. **Cost of "the rest frozen".** A group of neurons spread over layers still needs the full forward pass and most of the backward pass (my reasoning). Paper 11 keeps a full copy on every GPU. With K groups, expect close to K times the compute per local step. Papers 5 and 6 avoid this with stored activations, but only for whole-layer blocks, and those gradients go stale. Count compute the same way for all groupings.
2. **Slower is the normal result.** About 40 s against 116 s per epoch (paper 5); about 3 times per step (paper 6); 1696 s against 4613 s (paper 10).
3. **The baseline must be tuned Adam or SGD, plus data-parallel training on the same number of GPUs.** Many large speed-ups are against weak baselines: serial layers spread over GPUs (Kirby), L-BFGS on physics nets (1, 11), untimed work units (3, 12, 18).
4. **Leaders alone fail.** Training only reference weights did not work (paper 4). Leaders across layers gave no gain on real nets (paper 8). But paper 10 found that dropping the cross-layer terms made its method worse or unstable. The evidence is split.
5. **Gradient covariance is not the Hessian.** The empirical Fisher does not in general carry curvature (Kunstner and others). Check the cheap measure against Hessian-vector products on the small net first.
6. **Coupling groups may just rebuild neurons or layers.** Between-neuron coupling can be weak (Dong and others). Measure how far the coupling groups differ from layer groups and from random before reading any result.
7. **Random is a serious rival.** Paper 7 used it with success. In paper 12 a shuffled map was as good early and fell behind only later, so compare at the end, not early. Match group sizes and the count per layer.
8. **Noise.** Paper 3 needed smaller coarse step sizes, damped corrections and the same mini-batches on both levels to stay stable. In von Planta 2021 a line search removed bad coarse corrections. In paper 1 too many coarse steps hurt.
9. **Adding parallel changes needs damping or an acceptance test** (papers 1, 5, 6, 7, 11, 16).
10. **Regrouping can be rare.** Paper 3 regrouped every 10 to 50 cycles and was not sensitive to the rate. Count its cost.
11. **Report real wall time with communication.** Some published times leave it out (parareal nets).
12. **More GPUs, less efficiency.** From paper 11's table (my division), the parallel version beat the one-GPU version by 2.8 times on 8 GPUs, and by 4.0 and 1.5 times on 6.

## Searches made (2026-12-23)

1. multilevel training, algebraic multigrid coarsening, Levenberg-Marquardt, Calandra and others
2. additively preconditioned trust region, weight subdomains, coarse level (APTS)
3. two-level overlapping additive Schwarz, layer-wise, Kopanicakova
4. multilevel block coordinate descent, physics-informed nets, Gratton and others
5. layer-parallel training, multigrid-reduction-in-time, GPUs, transformers, 2025-2026
6. multilevel SGD, MG/OPT, coarse width, neuron aggregation, 2024-2026
7. Ponce and others, multilevel-in-layer training
8. multi-level framework for transformers, V-cycle
9. parallel subspace correction, neuron-wise, coarse space
10. multilevel stochastic regularized first-order method
11. group neurons by Hessian or gradient correlation, parallel devices, coarse correction, block Jacobi
12. two-level domain decomposition in parameter space, multi-GPU, transformers, 2025-2026
13. recursive multilevel trust region for residual networks
14. correlated dynamics, correlation mode decomposition
15. weight clusters by correlated dynamics, representative weights, distributed training
16. graph partition of neurons by Hessian coupling, block coordinate descent, parallel
17. multigrid training 2026, algebraic coarsening, LLM (extended search)
18. domain-decomposition preconditioning for PINNs, additive and multiplicative
19. multilevel low-rank Newton, random coarse model
20. parareal neural networks
21. decomposition of CNNs into sub-networks, transfer learning (two searches)
22. multilevel distributed LLM training, coarse correction, pseudo-gradients
23. Hessian-based strength of connection between neurons, gradient covariance, adaptive algebraic multigrid
24. block Jacobi or simultaneous updates, damping, off-diagonal Hessian
25. multilevel initialisation for layer-parallel training, TorchBraid
26. SplitNet
27. neurons grouped by gradient similarity or co-activation against random partition (extended search)
28. cross-layer Hessian coupling, block-diagonal approximation
29. new multilevel or multigrid optimiser preprints 2025-2026 (extended search)
30. leader neurons or weight clusters, change passed to members
31. per-group step sizes from a small Newton solve, merging block updates
32. coupling clusters against random grouping, block coordinate or Schwarz
33. additive Schwarz with neuron subdomains inside layers, random partition comparison
