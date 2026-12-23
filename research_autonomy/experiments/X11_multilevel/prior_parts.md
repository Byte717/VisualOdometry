# Prior work: training PARTS of a network in parallel

Written 2026-12-23. Reading only: no experiment, no training, no timing, no data or weights downloaded.

**Marks.** [S] = I opened the paper or its abstract page. [O] = I only saw a search result.
(v) = I checked this number or statement in the page text. Other numbers from [S] papers came through a page-reading tool that summarises, so check them before quoting.

## 1. Short answer

- Almost every piece of the idea exists already. What I did not find is a neural-network method that chooses the parallel groups by measured coupling, compares that with random groups, and adds a leader step.
- The rule "put strongly coupled variables in the same block, then update blocks in parallel" is from 2012 for linear models. It was tested against random blocks. It won per iteration in most settings and lost on the clock in several, because the blocks were uneven.
- "Group weights that move together, with one leader weight per group" was published at ICLR 2024 (CMD). It is not a parallel training method. Training only the leaders failed there.
- "Parallel parameter groups plus a coarse (leader) step" was published in 2024, with groups made of neighbouring layers.
- The main cost problem: if the rest is frozen but still used, a device saves at most about one third of a training step. Splitting weights over GPUs is therefore not a speed-up by itself. The strong competitor is local SGD / DiLoCo.

## 2. Papers, nearest first

| # | Paper | What it does | Full pass on each device? | Accuracy and speed | Sent between devices | Difference from the idea |
|---|---|---|---|---|---|---|
| 1 | **Partial Parameter Updates for Efficient Distributed Training.** Filippova, Katharopoulos, Grangier, Collobert, 2025. https://arxiv.org/abs/2509.22418 [S] | Each node trains a fixed slice of every layer (MLP rows, attention heads) with the rest frozen, for 100 local steps on its own data, then differences are averaged. The authors call it distributed block coordinate descent (v). | Forward: full (v). Backward: the signal still goes through everything; only the weight gradients of frozen parts are skipped. | 1.3B model, 32 GPUs. Perplexity 12.75 for Streaming DiLoCo, 12.72 with 1/4 of the MLPs, 14.21 with 1/16 at equal tokens (v). 15% fewer FLOPs at matched quality, up to 47% less memory (v). Splitting by layers diverged (v). | Slice differences every 100 steps | Slices fixed by index. No coupling, no random-against-chosen test, no leader. |
| 2 | **Two-level overlapping additive Schwarz preconditioner for training scientific machine learning applications.** Lee, Kopaničáková, Karniadakis, 2024 (revised 2025). https://arxiv.org/abs/2406.10997 [S] | Parameter groups are trained in parallel with the rest frozen. A coarse step then trains the first layer of every group together (v), then a global L-BFGS step. | The page reader says yes | 1.5 to 1,099 times fewer gradient evaluations than L-BFGS on small physics networks; 2.9 to 7.3 times fewer than the same method without the coarse level (v). No wall-clock test found; mini-batch training is left as future work (v). | Not measured | Groups are neighbouring layers. No coupling or random grouping. Small networks, full batch. |
| 3 | **Enhancing Neural Training via a Correlated Dynamics Model (CMD).** Brokman, Betser, Turjeman, Berkov, Cohen, Gilboa, ICLR 2024. https://arxiv.org/abs/2312.13247 [S] First version: Turjeman et al. 2022, https://arxiv.org/abs/2212.09040 [S] | Clusters weights whose paths over training are correlated. Each cluster has a reference weight, and the others follow it as a*w_ref + b. | Yes, normal SGD. Groups are not trained on separate devices. | ResNet-18 on CIFAR-10: SGD 90.91, CMD 92.43, but plain weight averaging gives 92.22 (EMA) and 92.28 (SWA) (v). | Federated test: 48% of the traffic at 91.7 against 91.4 (v) | Has the space, the groups and the leader. No parallel group training, no random-group control found. **Training only the leaders after warm-up failed (v).** |
| 4 | **Feature Clustering for Accelerating Parallel Coordinate Descent.** Scherrer, Tewari, Halappanavar, Haglin, NIPS 2012. https://arxiv.org/abs/1212.4174 [S] | Linear models. Correlated features go in the same block, blocks are updated in parallel. Proves a rate that depends on the coupling between blocks. | Not a network | Reuters, small penalty, objective at 10K iterations: 0.141 clustered, 0.472 random. Large penalty: 6 of 32 blocks active, about 12 times fewer iterations per second, and random wins on the clock. | Shared memory | Same grouping rule and same control, but convex linear models and no leader. |
| 5 | **A Non-Monotone Preconditioned Trust-Region Method for Neural Network Training (NAPTS).** Angino, Çapriqi, Likaj, Trotti, Krause, 2026. https://arxiv.org/abs/2605.14860 [S] Earlier: Cruz Alegría et al. 2025, https://arxiv.org/abs/2512.14286 [S]; Trotti et al. 2023, https://arxiv.org/abs/2312.13677 [O] | One full pass stores activations and downstream gradients. Each GPU then trains its block of layers from the stored values. The steps are added and checked globally. | One full pass per round, then only its own part (v) | CNN with 1.2M weights, CIFAR-10, 4 A100s: 115.88 s per epoch against about 40 s for Adam/SGD (v). The 2025 version costs about 3 times an Adam step (v). | Stored activations and gradients, then steps | Groups are neighbouring layers. The text says "coarse space" but I found no leader construction. |
| 6 | **Distributed Learning of Deep Neural Networks using Independent Subnet Training (IST).** Yuan, Wolfe, Dun, Tang, Kyrillidis, Jermaine, 2019 (PVLDB 2022). https://arxiv.org/abs/1910.02120 [S] | Random split of hidden neurons into subnets. Weights between subnets are dropped for the round. New random split every round. | No, only its own small net. This is a real saving. | Final accuracy, IST / data-parallel: CIFAR-10 0.9102 / 0.9128, speech 0.8153 / 0.7938 (v). CIFAR-10 to 0.90 on 8 nodes: 13,425 s, but local SGD 12,157 s (v). | Subnet weights every few steps | Random groups, cross-group weights ignored, no leader. The words "correlation" and "coupling" do not appear in it (v). |
| 7 | **ResIST: Layer-Wise Decomposition of ResNets for Distributed Training.** Dun, Wolfe, Jermaine, Kyrillidis, 2021 (UAI 2022). https://arxiv.org/abs/2107.00961 [S] | Random split of residual blocks into shallow ResNets | No | ImageNet, 2 machines: 71.60 against 73.32 for local SGD, 1.32 times faster (v). | 1.29 times less than local SGD (v) | Random groups. **An even split of all blocks gave under 70% on CIFAR-10; sharing sensitive layers and rescaling activations improved this by "over 25%" in the paper's words (v).** So the choice of split can matter a lot. |
| 8 | **Model Parallelism With Subnetwork Data Parallelism (SDP).** Singh, Khalid, Oyallon, Belilovsky, 2025. https://arxiv.org/abs/2507.09029 [S] | Fixed, overlapping subnetworks. Either drop the rest (forward masking), or keep the full forward pass and mask only the backward pass. | Both kinds tested | ResNet-18, CIFAR-10, full training 92.45. Neurons dropped: 91.47 with 4/8 kept, 22.56 with 3/8. Blocks frozen but used: 88.80 with 4/8, 87.91 with 3/8 (v). Swin-T on ImageNet: 79.30 against 81.01 (v). | About the kept share, every step | Groups not chosen by coupling (no mention of clustering or correlation (v)). No leader. |
| 9 | **Towards a Better Theoretical Understanding of Independent Subnetwork Training.** Shulgin, Richtárik, 2023. https://arxiv.org/abs/2306.16484 [S] | Exact theory on quadratic losses for training disjoint parts in parallel | Theory | When the rest is dropped, the method stops in a neighbourhood that does not vanish with smaller steps ("irreducible bias" (v)). | Analysed | Shows why the rest should be frozen and used, not dropped. |
| 10 | **Local Learning with Neuron Groups (GN-DGL).** Patel, Eickenberg, Belilovsky, 2023. https://arxiv.org/abs/2301.07635 [S] | Splits each layer into neuron groups with their own local loss | No full backward pass | CIFAR-10: 92.25 without groups, 91.63 with 2, 88.91 with 10 (v). The authors blame groups learning the same features (v). | Activations forward only | No coupling-based choice described, no leader. |
| 11 | **Decoupled Greedy Learning of CNNs (DGL).** Belilovsky et al., 2021. https://arxiv.org/abs/2106.06401 [S] | Layer blocks with local losses, no signal from later blocks | No | ImageNet: ResNet-152 74.5 against 74.4 (2 blocks); VGG-13 67.8 with 4 blocks, 64.4 with 10, full training 66.6 (v). | Activations every step | Groups are layers. |
| 12 | **SEDONA.** Pyeon, Moon, Hahn, Kim, ICLR 2021. https://mlanthology.org/iclr/2021/pyeon2021iclr-sedona [S, abstract] | Learns by search how to cut the layers into blocks for local training | No | The abstract claims better results than full backpropagation; a later paper disputes this for deeper nets [O]. | Activations | The nearest "choose the groups from data" for networks, but only cuts between layers. |
| 13 | **Streaming DiLoCo.** Douillard et al., 2025. https://arxiv.org/abs/2501.18512 [S] Scaling study: Charles et al. 2025, https://arxiv.org/abs/2503.09799 [S, abstract] | The strong competitor. Every device trains the whole model on its own data and syncs rarely. | Yes, but each device handles other data, so nothing is wasted | 1B model: loss 2.45 against 2.45 at 250B tokens, 2 replicas | 400 times fewer bits than data-parallel (v) | No parameter groups needed. |
| 14 | **Trade-offs of Local SGD at Scale.** Gonzalez Ortiz, Frankle, Rabbat, Morcos, Ballas, 2021. https://arxiv.org/abs/2110.08133 [S] | Measures the price of rare syncing on ImageNet | Yes | Accuracy falls as workers or local steps grow (v). About 1.75 to 2 times faster with 32 or 64 workers. | Every 4 to 8 steps | Baseline and warning. |
| 15 | **Why Go Full? Elevating Federated Learning Through Partial Network Updates (FedPart).** Wang et al., 2024. https://arxiv.org/abs/2410.11559 [S] | All clients train the same one layer per round | Forward: full. Backward: stops at the trained layer. | ResNet-18: 27% less compute, 85% less traffic (v). | Only that layer | One group at a time, not different groups in parallel. |
| 16 | **FedRolex.** Alam, Liu, Yan, Zhang, NeurIPS 2022. https://arxiv.org/abs/2212.01548 [S] | Clients train sub-models taken from a rolling window | No | CIFAR-100, low mix: rolling 58.73, random 46.40 (v), full model 62.51. | The sub-model | How parts are picked changes accuracy by 12 points here. Not by coupling. |
| 17 | **FedSPU.** Niu, Dong, Qin, 2024 (AAAI 2025). https://arxiv.org/abs/2403.11464 [S] | Freezes random neurons but keeps using them | Forward: full | Beats dropping the neurons by 4.45 points on average, with no clear gain in training time. | Active part only | Random groups. |
| 18 | **Layer-wise asynchronous updates (LAYUP / PD-ASGD).** Fokam et al., 2024. https://arxiv.org/abs/2410.05985 [S] | Layers are updated as soon as their gradient is ready | Yes | 3 GPUs, ResNet-18, CIFAR-10: 248.7 s to target against 337.7 s for data-parallel (v). | Not stated | Shows stale layer updates can work. |
| 19 | **Shotgun.** Bradley, Kyrola, Bickson, Guestrin, ICML 2011. https://arxiv.org/abs/1105.5379 [S] and **STRADS primitives.** Lee et al. 2014, https://arxiv.org/abs/1406.4580 [S] | Linear models and the like: how many coupled variables may be updated at once, and how to schedule only weakly coupled ones together | Not networks | The guarantee holds up to about d/rho updates at once (rho = largest eigenvalue); beyond it the method soon diverges in their tests, though the limit is not strict in practice. | Not relevant | The theory behind "coupled things must not be updated separately". |
| 20 | **A neuron-wise subspace correction method for the finite neuron method.** Park, Xu, Xu, 2022. https://arxiv.org/abs/2211.12031 [S] | Shallow ReLU nets for equations: every neuron is its own block, solved in parallel, corrections added | Not checked | The abstract reports better results than other gradient methods. | Not measured | One neuron per block; no grouping and no coarse level (v). |

Also seen:
- **PETRA**, Rivaud et al., ICLR 2025, https://arxiv.org/abs/2406.02052 [S]: layer stages in parallel with delayed gradients. ImageNet: reversible ResNet-50 74.8 against 75.4 with backpropagation (v).
- **Exploiting Block Coordinate Descent for Cost-Effective LLM Model Training**, Liu et al. 2025, https://arxiv.org/abs/2506.12037 [S]: blocks one after another; needs 1.39 times the epochs on average, 2.89 at worst (v).
- **Training Neural Networks Without Gradients: A Scalable ADMM Approach**, Taylor et al., ICML 2016, https://arxiv.org/abs/1605.02026 [S]: splits layers and data over up to 7,200 CPU cores, full batch, small nets, "proof of concept" only.
- **Global Convergence of Block Coordinate Descent in Deep Learning**, Zeng, Lau, Lin, Yao, ICML 2019, https://arxiv.org/abs/1803.00225 [S, abstract]: converges to a critical point at rate 1/k. No parallel speed claim in the abstract.
- **Distributed Newton Methods for Deep Neural Networks**, Wang et al. 2018, https://arxiv.org/abs/1802.00130 [S, part read]: neuron sub-groups as blocks of the curvature matrix, solved separately.
- **Efficiently Identifying Task Groupings for Multi-Task Learning (TAG)**, Fifty et al. 2021, https://arxiv.org/abs/2109.04617 [S, abstract]: the same kind of measure (how one step changes the other's loss), used to group tasks, not weights.

## 3. The three questions

**What does a device save?** (my own count for a plain weight layer: forward 1, passing the signal back 1, own weight gradients 1; paper 1 counts the same three parts)

| Way of working | Work per step on one device, 4 equal groups | Comment |
|---|---:|---|
| Rest frozen but used, group spread over all layers | (2 + 1/4)/3 = 75% | Can never go below 67% |
| Same, all 4 GPUs on the same batch | 75% each, so 3 times the GPU time of one ordinary step | At most 1.5 times faster per step, for any number of GPUs |
| Rest frozen, group = neighbouring layers, stored activations and gradients | Own layers only, after one full pass | The stored values grow stale. NAPTS was still about 3 times slower per epoch than Adam. |
| Rest dropped (IST) | Own small net only: between 1/16 and 1/4 of the hidden weights | Real saving, but biased and collapses when too much is dropped |
| Data-parallel or local SGD | 25% of the batch each | Total GPU time stays about 1 times |

So each group's GPU should work on its **own data**, as in paper 1. Then the method is local SGD in which each GPU may change only its own group.

**What accuracy is lost?** Little at 2 to 4 parts in several papers (rows 1, 6, 8, 11). It grows quickly with more parts: rows 1, 8, 10 and 11 all show it. On ImageNet, rows 7 and 8 lose 1.7 points or more.

**What is sent?** With groups that do not overlap, each GPU sends its share and receives the rest. By my count that is about half of what local SGD sends in a standard ring average at the same sync interval. So the communication gain over local SGD is at most about 2 times, before counting the leader step and the coupling measurement.

## 4. Closest work

1. **Paper 1 (Partial Parameter Updates)** is the parallel part: same freezing, own data, periodic merge, slices across the width. Replace "slice by index" with "slice by coupling" and add a leader step, and you have the owner's idea.
2. **Paper 2 (two-level Schwarz)** is the closest full cycle: parallel groups, a leader step trained jointly, changes passed back, repeat. Its leader is the first layer of each group.

CMD (paper 3) is the closest for the space and the leader. Feature clustering (paper 4) is the closest for the test itself, coupled against random blocks.

## 5. What seems not done

I found no paper that does all of these for a neural network:
(a) measures coupling between neurons or blocks, (b) builds the parallel groups from it, across layers if needed, (c) compares with random groups of equal size and with layer groups at equal compute, (d) adds a leader step on those groups.

- **(b) with (c) for networks:** fairly sure it is not published in a well-known place. This is the clean new question.
- **(a) to (d) together:** fairly sure as well.
- **Parallel groups plus a leader step alone:** NOT new (paper 2).
- **Clusters of co-moving weights with a leader alone:** NOT new (paper 3).
- **"Coupled variables belong in one block" alone:** NOT new (paper 4, 2012).

Limits: 38 web searches. Not searched: non-English work, theses, patents in depth, citation lists of papers 1 to 4. A last check of who cites papers 1, 2 and 3 is worth doing before any claim of novelty. The multigrid field is covered by another reader.

## 6. Notes on the formulas

- d theta_j*/d theta_i = -H_ij/H_jj is right for single weights near a minimum. For groups it is -(H_jj)^-1 H_ji, a matrix.
- What decides whether parallel group steps are safe is the coupling **between** groups, taken all together. Many weak links can add up. Average pairwise coupling is not enough.
- Adding all group steps at full size can overshoot. Dividing by the number of groups is safe for convex losses, but Shotgun's authors found it impractical because the steps become tiny (v).
- Gradient covariance stands in for H only under conditions (a likelihood-type loss, near a good fit, per-sample gradients). With K batches its rank is at most K, so a few batches give a noisy map of many neurons.
- Weights that move together (CMD) are not the same as weights that change each other's best value. Both can simply follow one common signal. The plan should say which one it measures.

## 7. Warnings the design must respect

1. **Count the full passes.** With the rest frozen, a GPU does at least 67% of a normal step. Report total GPU time, not only steps.
2. **Use local SGD as a second baseline**, with the same number of GPUs, the same sync interval and the same data per GPU. Ordinary training alone is too weak a rival for a speed claim. (Papers 13, 14; IST lost to local SGD in one of its own CIFAR-10 cells.)
3. **Keep group sizes equal, per layer too.** Clustering gave uneven blocks in paper 4 and lost its gain on the clock. Random groups must have the same count per layer as the coupling groups, or the test compares sizes and not coupling.
4. **Do not drop the rest.** Freeze it and use it (papers 9, 17). SDP's dropped version fell from 91.47 to 22.56 between 4/8 and 3/8.
5. **Groups by layer can diverge.** Paper 1 could not make it train. So "by layer" may lose for reasons unrelated to coupling, and beating it proves little. The random control is the one that counts.
6. **Groups that cross layers lose the stored-activation trick.** CMD found that co-moving groups contain weights from every layer (v), so coupling groups probably need the full pass each step. This is a direct conflict between good grouping and cheap steps.
7. **Leaders alone are not enough.** CMD's leader-only training failed. Paper 2 warns that too many coarse steps can hurt.
8. **The leader step may act like weight averaging.** In CMD's own table, EMA and SWA gave most of the gain. The leader step must be the same in all groupings, and a run without it is needed.
9. **Changing groups moves optimizer state.** Paper 1 avoids regrouping because Adam's state must be copied or sent (v). Count this and the cost of measuring coupling.
10. **Few parts first.** 2 to 4 groups is where others kept accuracy. The harm of coupling, and so any gain from grouping, should grow with more groups and longer local training. Testing two sync intervals would show this.
11. **Small-network speed results do not carry over by themselves.** On AWS, IST's communication was so slow that smaller clusters were always faster (v).

## 8. Searches made

Independent subnet training; block coordinate descent with coupling or gradient correlation; domain decomposition and trust region for networks; partial training in federated learning (FedRolex); DiLoCo and streaming; neurons grouped by gradient similarity or coupling with the rest frozen; STRADS and dependency-aware scheduling; feature clustering for parallel coordinate descent; local learning with neuron groups; subnetwork data parallelism; federated dropout with clustered neurons; theory of subnetwork training; freezing random neurons (FedSPU); weakly interacting parameter groups from the Hessian; clustering of weights by training path (CMD); decoupled greedy learning; ADMM and block coordinate descent; task affinity grouping used for modules; graph partitioning of neurons; disjoint blocks per worker for transformers 2025-2026; SEDONA; Shotgun; PETRA; local SGD at scale; subnet partition strategies; clusterability of neurons with parallel module training; two-level additive Schwarz; ResIST; greedy block choice; Hessian coupling inside and across layers; data-driven parameter partition; activation-guided sub-models; asynchronous layer-wise updates; DiLoCo scaling laws; correlated weight groups on separate GPUs with a representative; coupling-aware partition 2026; subspace correction with neuron groups; neuron-wise subspace correction.
