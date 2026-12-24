# Prior work: grouping by coupling, and leaders

Literature only. Nothing was run, trained, timed or downloaded except the papers' own pages. Date: 2026-12-23.

How to read the marks:
- [S] = I opened the paper or its abstract page. Most long papers were read through a page reader that summarises the full text; the end of some long papers was cut off.
- [S*] = I also checked the key numbers or sentences in the paper's own extracted text.
- [O] = I only saw a search result.
- "My reasoning" = not from a paper.

## 1. Short answer

- **I found no paper that does the whole idea for neural networks**: groups of weights chosen by measured coupling, trained in parallel, one leader per group trained together, correction passed down, repeat.
- **For kernel SVMs most of it exists since 2014 to 2016** (DC-SVM and PBM below): cluster the variables by coupling, solve the clusters separately, combine, repeat over levels. There, clustering beat random grouping. Those problems are convex and the coupling matrix is known in advance and never changes. Neither is true for a network.
- **For networks each part exists alone**: leaders from co-moving weights (CMD), parallel groups with a global step (APTS, by layer or random), coarse networks made by pairing similar neurons (Ponce et al., Calandra et al.).
- **The main danger is the owner's own stop rule.** Three results say random grouping is hard to beat: re-drawn random groups beat fixed groups (Mendler-Duenner and Lucchi; Tu et al.), correlation clusters sometimes lost to random because of uneven load (Scherrer et al.), and gradient-based clusters in small networks were only slightly better separated than random ones (Golechha et al.).

## 2. Check of the formulas

1. For two single weights, d theta_j*/d theta_i = -H_ij / H_jj is right, but only for the local quadratic model and only if H_jj > 0. For units with many weights it is the matrix -H_jj^(-1) H_ji.
2. |H_ij| / sqrt(H_ii H_jj) is the geometric mean of the two one-way effects |H_ij/H_jj| and |H_ij/H_ii|. So it is a fair two-way version of the owner's wording. It drops the sign and the direction.
3. The covariance of per-batch gradients is **not** the Hessian. It is close to the centred "empirical Fisher". Kunstner et al. 2019 [S] warn that this matrix does not capture curvature in general. A cheap repair (my reasoning): when measuring coupling, draw the labels from the model's own predictions. That gives the true Fisher, which equals the Gauss-Newton matrix for softmax with cross-entropy.
4. Cosine between the gradients of two neurons is only defined if they have equally many weights. Across layers use a block norm, for example ||C_ij|| / sqrt(||C_ii|| ||C_jj||) (my reasoning).
5. **Grouping does nothing if every group takes one plain gradient step per round.** With the same batch and a per-weight optimizer (SGD, Adam), one step in parallel on all groups is exactly ordinary training, whatever the groups are. Groups can only matter through two or more local steps between exchanges, or through the leader step (my reasoning).

Worked example (my arithmetic, 4 units, H_ii = 1, two groups of 2, each group solved exactly, then added):

| Coupling | Grouping | Error left per cycle (worst direction) | Cycles to cut error 100 times |
|---|---|---:|---:|
| strong pairs 0.8, all others 0.1 | strong pairs kept together | 0.11 | 3 |
| strong pairs 0.8, all others 0.1 | strong pairs split | 0.82 | 23 |
| all pairs equal 0.3 | any grouping | 0.46 | 6 |

So the idea can win a lot if coupling is clumpy, and cannot win at all if coupling is even. This is the thing to measure first.

## 3. Papers, nearest first

| # | Paper | Seen | What it does | Difference from the idea |
|---|---|---|---|---|
| 1 | A Divide-and-Conquer Solver for Kernel Support Vector Machines (DC-SVM). Hsieh, Si, Dhillon. ICML 2014. https://arxiv.org/abs/1311.0914 | [S] | Clusters the variables with kernel k-means so that coupling between clusters is small, solves each cluster alone, joins the answers as the start of the full solve, over several levels (1 to 256 clusters). Proves that the error is bounded by the coupling cut between clusters. Random groups left a much larger gap. | Convex problem, fixed known coupling matrix. Levels are made by merging clusters, no leaders. Runs were on one CPU, not parallel. Not a neural network. |
| 2 | Communication-Efficient Parallel Block Minimization for Kernel Machines (PBM). Hsieh, Si, Dhillon. 2016. https://arxiv.org/abs/1608.02010 | [S*] | Same idea on 32 machines: k-means groups, block-diagonal Hessian, parallel solves, then one shared line search; repeat. k-means groups converged much faster than random groups (figure, no numbers in the text). | One shared step size instead of one leader per group. Convex. Groups found once. |
| 3 | Enhancing Neural Training via a Correlated Dynamics Model (CMD). Brokman, Betser, Turjeman, Berkov, Cohen, Gilboa. ICLR 2024. https://arxiv.org/abs/2312.13247 | [S] | **Nearest for leaders.** Clusters weights by the correlation of their training paths (about 10 groups). Each group has one reference weight; every member is a_i * reference + b_i. Slowly replaces weights by this model during training. ResNet18, CIFAR-10: 92.43% against 90.91% for SGD. In a small federated test it sent 48% of the data at equal accuracy. | Groups are **not** trained separately or in parallel. No solve over the leaders and no pass-down cycle. No random-group control seen. Training **only** the reference weights gave 89.49%, below plain SGD. |
| 4 | A Non-Monotone Preconditioned Trust-Region Method for Neural Network Training (NAPTS). Angino, Capriqi, Likaj, Trotti, Krause. 2026. https://arxiv.org/abs/2605.14860 | [S*] | **Nearest for parallel groups.** Splits the weights into blocks, several local Adam steps per block with stored boundary values and no communication, adds the steps, then a global step that may reject them. CIFAR-10, 1.2 M weights, 4 A100 GPUs. | Blocks are runs of layers. The coarse part is not clearly defined. No test of coupling or random groups. **Slower: 116 s per epoch against about 40 s for Adam or SGD.** |
| 5 | Parallel Trust-Region Approaches in Neural Network Training: Beyond Traditional Methods (APTS). Trotti, Cruz Alegria, Kopanicakova, Krause. 2023. https://arxiv.org/abs/2312.13677 | [S] | Same family. Weight tensors are given to 2 to 60 subdomains **at random** (one passage also says by layer). MNIST and CIFAR-10. More subdomains were slightly better per epoch. | Random groups are already used. No coupling groups, no wall-clock times. |
| 6 | Feature Clustering for Accelerating Parallel Coordinate Descent. Scherrer, Tewari, Halappanavar, Haglin. NIPS 2012. https://arxiv.org/abs/1212.4174 | [S*] | The owner's closeness rule for linear models: put correlated features in the same block, one block per thread. Theory: speed depends on the largest correlation **between** blocks. Direct test against random blocks. | Linear model. No leaders. **Mixed result**: clustering won only for weak regularisation. |
| 7 | Randomized Block-Diagonal Preconditioning for Parallel Learning. Mendler-Duenner, Lucchi. ICML 2020. https://arxiv.org/abs/2006.13591 | [S] | Re-draws the groups at random every round. Beats fixed groups, and the gain grows with correlation. Good fixed groups are hard to find, so they randomise. | Generalised linear models. No clustering arm. This is the control our test must include. |
| 8 | Multilevel-in-Width Training for Deep Neural Network Regression. Ponce, Li, Mao, Vassilevski. 2022, later in Numer. Linear Algebra Appl. https://arxiv.org/abs/2211.06515 | [S*] | Pairs similar neurons (cosine of their weight rows, called strength of connection), trains the smaller network, copies the change back, repeats; pairs re-made every 10 or 50 cycles. Reached lower validation error on PDE regression. | Pairs neurons that look alike, not neurons that affect each other. Groups are not trained in parallel. The 4-level version was unstable early. Its main claim is better generalisation. |
| 9 | On the approximation of the solution of partial differential equations by artificial neural networks trained by a multilevel Levenberg-Marquardt method. Calandra, Gratton, Riccietti, Vasseur. 2019. https://arxiv.org/abs/1904.04685 | [S] | True algebraic multigrid on the curvature matrix J^T J: strength of connection picks which hidden neurons stay on the coarse level. About 2 times fewer operations on average. | One hidden layer only, two levels, no parallel groups. Coarse level is a subset of neurons. |
| 10 | Two-Level K-FAC Preconditioning for Deep Learning. Tselepidis, Kohler, Orvieto. 2020. https://arxiv.org/abs/2011.00573 | [S] | Layers solved apart, plus **one coarse unknown per layer** solved together. This is "one leader direction per group". Clear gain on a deep linear network, small gain on ResNet110. | Groups are layers. Used inside each step, not over many local steps. No wall-clock times. |
| 11 | Analysis and Comparison of Two-Level KFAC Methods for Training Deep Neural Networks. Koroko, Anciaux-Sedrakian, Ben Gharbia, Gares, Haddou, Tran. 2023. https://arxiv.org/abs/2303.18083 | [S*] | Re-tests paper 10 with several coarse spaces on auto-encoders and CNNs. | **Negative result**: the coarse part made the step more exact but training no faster. |
| 12 | Predicting Block-Coordinate Performance via Cross-Curvature. Zhu, Zeng, Kou, Tong, Liu. 2026. https://arxiv.org/abs/2609.33489 | [S] | Shows that g_i^T H_ij g_j between blocks decides whether all-at-once or one-by-one block updates do better. Tested on an MLP, ResNet-18 and T5. | Uses the coupling to predict, **not** to choose groups. Blocks are fixed (layers). Full batch, 8 to 256 examples. |
| 13 | Studying Cross-cluster Modularity in Neural Networks. Golechha, Chaudhary, Velja, Abate, Schoots. 2025. https://arxiv.org/abs/2502.02470 | [S*] | Clusters neurons by gradient similarity or by weights. With 2 clusters on CIFAR-10, 0.6 of the connection strength is inside clusters; random gives 0.5. | For interpretability, not speed. Their score uses weights between neighbouring layers, not the Hessian. **They then used arbitrary groups because the gain did not last.** |
| 14 | Structure-Aware Dynamic Scheduler for Parallel Machine Learning (STRADS). Lee, Kim, Ho, Gibson, Xing. 2013. https://arxiv.org/abs/1312.5766 | [S*] | Never updates two correlated variables at the same time on two machines; re-plans during the run. Fixed correlation groups beat random only at 240 cores. | Lasso and matrix factorisation. Keeps correlated variables apart in time. No leaders. |
| 15 | Breaking Locality Accelerates Block Gauss-Seidel. Tu, Venkataraman, Wilson, Gittens, Jordan, Recht. ICML 2017. https://arxiv.org/abs/1701.03863 | [S] | Freshly drawn random blocks can be arbitrarily faster than **any** fixed grouping when all variables are evenly coupled. | Linear systems, one block at a time. |
| 16 | A neuron-wise subspace correction method for the finite neuron method (NPSC). Park, Xu, Xu. 2022, J. Comput. Math. 2025. https://arxiv.org/abs/2211.12031 | [S] | Every neuron is its own group, solved in parallel with the rest frozen, then a damped sum. Beat Adam on small function-fitting tasks. | One hidden layer. No clustering, no leaders, no mini-batches, no timing. |
| 17 | Block-Diagonal Hessian-Free Optimization. Zhang, Xiong, Bradbury, Socher. 2017. https://arxiv.org/abs/1712.07296 | [S] | Says blocks should hold weights whose gradients are strongly correlated and be of similar size. Block solves can run in parallel. | Blocks are picked by hand (layers). No test of the grouping, no parallel timing, no leaders. |
| 18 | Reducing the Training Time of Neural Networks by Partitioning. Miranda, Von Zuben. 2015. https://arxiv.org/abs/1511.02954 | [S] | Cuts the network into separate small networks, trains them in parallel, merges, fine-tunes. CIFAR-10, 2 parts: 3.24 times faster in parallel. | Neurons are not grouped by coupling. One merge, no leaders. The rest is **removed**, not frozen, which is why it is cheap. |
| 19 | Does SGD really happen in tiny subspaces? Song, Ahn, Yun. ICLR 2025. https://arxiv.org/abs/2405.16002 | [S] | Training only in the few steepest directions stops making progress; training without them works about as well as SGD. | A warning for leaders, not a method. |
| 20 | Improving Neural Network Training in Low Dimensional Random Bases. Gressmann, Eaton-Rosen, Luschi. NeurIPS 2020. https://arxiv.org/abs/2011.04720 | [S] | A few random directions per group of weights, re-drawn every step, spread over workers. ResNet-8, CIFAR-10: 70.3% with 10 times fewer directions, against 83.8% for SGD. | Random directions, groups by layer or even size, no fine step. |

Also looked at, used in the warnings:
- Lange, Rolnick, Kording 2022, Clustering units in neural networks, https://arxiv.org/abs/2203.11815 [S]. Clusters neurons on MNIST with eight measures, one of them a Hessian. Input-side and output-side measures give different clusters.
- Dong, Zhang, Yao, Sun 2025, Towards Quantifying the Hessian Structure of Neural Networks, https://arxiv.org/abs/2505.02809 [S]. Coupling between blocks shrinks as the number of classes grows. Theory for shallow networks.
- Hong, Eschenhagen, Mlodozeniec, Turner 2025, Better Hessians Matter, https://arxiv.org/abs/2509.23437 [S]. Coupling between layers grows with depth.
- Amari, Karakida, Oizumi 2018, https://arxiv.org/abs/1808.07172 [S, abstract]. In random wide networks the Fisher matrix is nearly one block per neuron.
- Zhang et al. 2024, Adam-mini, https://arxiv.org/abs/2406.16793 [S]; Benedek, Koren, Fried 2026, Gefen, https://arxiv.org/abs/2606.13894 [S]. Group weights by Hessian blocks or by squared-gradient patterns, but only to save optimizer memory.
- Patel, Eickenberg, Belilovsky 2023, Local Learning with Neuron Groups, https://arxiv.org/abs/2301.07635 [S]. Neuron groups in parallel, each with its own loss. Groups learn the same things; accuracy falls with more groups (92.25% to 88.91% with 10 groups).
- Calafiore 2015, Parallel Block Coordinate Minimization, https://optimization-online.org/2015/03/4818/ [S*]. Parallel block solves need a combining step size.
- Hong, Yavneh, Zibulevsky 2018, Merging Multigrid Optimization with SESOP, https://arxiv.org/abs/1812.06896 [S]. Puts the coarse direction and the latest steps in one tiny joint solve. A good recipe for the leader step.
- Richtarik, Takac 2013, Hydra, https://arxiv.org/abs/1310.2059 [S]. For its cautious coordinate method, a bad grouping at most doubles the number of rounds.
- Lee, Kopanicakova, Karniadakis 2024, Two-level overlapping additive Schwarz preconditioner, https://arxiv.org/abs/2406.10997 [S, abstract]. Overlapping groups plus a coarse training step, for physics networks.
- Treister, Turek, Yavneh 2016, https://arxiv.org/abs/1607.00315 [S]. Multilevel sparse logistic regression; coarse level keeps the active variables.
- Omidvar, Li, Mei, Yao 2014, Differential Grouping [O], and Chandra's work on splitting network weights for evolutionary training [O]. Grouping by measured interaction is standard there. **Not opened; a possible blind spot.**

## 4. Closest work

1. **DC-SVM and PBM (Hsieh, Si, Dhillon).** Coupling clusters, separate solves, combination, repeat, levels. This is the idea's grouping half, already shown to beat random, for a convex problem with a fixed coupling matrix.
2. **CMD (Brokman et al.).** Weights grouped by how they move together, with one leader weight per group, in real networks. This is the idea's leader half, without parallel training of groups.

NAPTS/APTS is the closest parallel machinery for networks, but by layer or at random.

## 5. What seems new

- **The combination, for neural networks**: groups from measured coupling + several local steps in parallel + one joint solve over leaders + pass-down + re-grouping. Not found. About 80% sure.
- **The comparison**: coupling against random against layer groups at equal compute, for parallel group training of a network. Not found. About 80% sure. This is worth having even if the answer is no.
- **Not new**: grouping by correlation, block-parallel training, one direction per group, multigrid on neurons, strength of connection on neurons. The plan should not claim these.
- Weak spots of my search: evolutionary computing papers, theses, patents and paywalled papers were hardly covered.

## 6. Warnings a design must respect

1. **Compute trap (my reasoning).** If the other groups are only frozen, each GPU still runs the forward pass and most of the backward pass of the whole network. K local steps then give every weight K updates for the price of G full trainings side by side. One GPU with ordinary training also gives every weight K updates in K steps. So there is no free speed-up. Gains must come from fewer exchanges, from the leader step, or from storing the frozen part. NAPTS stores it and still needed about 3 times the time of Adam or SGD. The baselines must be ordinary training on one GPU **and** on the same number of GPUs with split batches.
2. **Use two or more local steps**, or all groupings are the same method (section 2, point 5).
3. **Include random groups that are re-drawn every cycle**, not only fixed ones (papers 7 and 15). If coupling groups are re-made during training and random groups are not, the comparison is unfair.
4. **Include a worst case**: groups that split the strongest pairs on purpose. If that is as good as coupling groups, grouping does not matter in this network.
5. **Measure clumpiness first**: the share of total coupling that falls inside groups, for coupling, layer and random groups (random gives about 1/G). Golechha et al. saw 0.6 against 0.5. If ours is that close, expect a tie.
6. **Balance the groups.** In Scherrer et al. on Reuters, clustered blocks ran 12.9 rounds per second against 153 for random, and random won on the clock for two of three settings.
7. **Damp the sum of the groups' steps.** Adding G exact block solves can overshoot; for a convex quadratic a step of 1/G is always safe (my reasoning; Calafiore uses the same bound and finds larger steps by line search). The leader step can do this job: one step size per group, solved together.
8. **Leaders cannot replace the fine steps.** Reference weights alone: 89.49% against 90.91% for SGD (CMD; the first number looks like a single run). Few directions alone: stalled (Song et al.) or 13 points worse (Gressmann et al.).
9. **The leader step may add nothing in real networks.** Koroko et al. found no gain from layer-level coarse steps. Test with and without leaders, so that the grouping and the leaders are judged apart.
10. **Leaders need a sign and a size per member.** Coupled weights may move in opposite ways. CMD uses a_i and b_i per weight for this. The simplest leader is the group's own last total step.
11. **Coupling changes during training**, so it must be measured again, and that cost must be counted in the total compute. With few batches the correlations are noise: about 1/sqrt(number of batches) for unrelated pairs (my reasoning).
12. **The dataset changes the answer.** Theory says coupling between blocks shrinks with many classes (Dong et al.), and measurements say coupling between layers grows with depth (Hong et al.). A 10-class shallow test does not settle deep or many-class cases, or depth regression.
13. **Same as layer or neuron groups?** The Fisher matrix of wide random networks is nearly one block per neuron (Amari et al.). Coupling groups may just rediscover the layout, so the layer arm is a real rival, not a formality.

## 7. Searches made (web search, 2026-12-23)

1. feature clustering, parallel coordinate descent, correlated features, blocks
2. algebraic multigrid, strength of connection, network training, coarsening weights, Hessian
3. clustering neurons by gradient correlation, parallel block training, multilevel
4. partition network parameters by Hessian coupling, block coordinate descent, interaction graph
5. correlated dynamics, cluster parameters into modes, reference weight
6. two-level KFAC, coarse correction
7. STRADS, structure-aware scheduler, correlated parameters
8. divide-and-conquer kernel SVM, clustering dual variables, multilevel
9. differential grouping, variable interaction, cooperative co-evolution, network weights (and two follow-ups on neuron, layer and random grouping)
10. tiny subspace, dominant subspace, SGD
11. breaking locality, random against fixed partition
12. block coordinate descent, block partitioning, fixed against variable blocks
13. multilevel training, neuron aggregation, matching similar neurons
14. additive Schwarz, parameter decomposition, coarse space, trust region (three wordings)
15. spectral clustering of parameters, gradient covariance, block-diagonal, independent training
16. unit-wise block-diagonal Fisher information
17. multilevel-in-width training, heavy edge matching
18. SESOP, SEBOOST, multigrid, subspace steps (two searches)
19. cross-layer Hessian blocks, size of the coupling
20. low-dimensional training, one direction per group, random bases
21. interdependent weights trained on separate devices, then merged; co-adapted neurons
22. assigning neurons to devices, graph partitioning, random baseline
23. parallel block minimization, kernel machines, clustering against random
24. distributed block coordinate descent, feature partitioning, random against clustering; Hydra partition quality
25. parameter clusters from gradient correlations, representative per cluster, others follow
26. domain decomposition of weights, strength of connection, neuron graph clustering
27. block Jacobi, simultaneous layer updates, interference; cross-curvature
28. learned or Hessian-based block partition
29. each worker updates only its own block, several local steps, full model replicated
30. curvature-aware or coupling-aware parameter grouping, 2026
31. multigrid-inspired optimizer, cluster scales, prolongation to weights
32. Hessian community structure, modules, spectral clustering (two wordings)
33. patents: groups of parameters by gradient correlation on different processors
34. embedding parameters in a space by gradient co-movement, groups on several GPUs, two-level correction
35. neuron groups with the rest frozen, parallel subspace correction
36. correlation-based against random subnetwork partition
37. leader neuron per cluster, train representatives, then refine members
38. re-clustering, coupling, asynchronous local training
39. multilevel SVM with algebraic multigrid; multilevel sparse logistic regression; limits of the empirical Fisher
