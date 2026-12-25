# Theory notes: partition-and-merge (idea 1) and gradient-guided compression (idea 2)

Written 2026-12-23 by the lead while the experiments ran. **No internet was used in this session.**
Every reference to prior work is from memory and marked *(mem)*: titles, years and authors may be
slightly wrong, and none was re-read. Facts measured here are in the `RESULT_*.md` files, not here.

## 0. Symbols
- Data: N training pairs (x_i, y_i). Model output f_theta(x); parameters theta, P numbers.
- Per-example loss l_i(theta); training loss L(theta) = (1/N) sum_i l_i(theta).
- Shards D_1..D_K with sizes N_j; shard loss L_j = (1/N_j) sum_{i in D_j} l_i, so L = sum_j (N_j/N) L_j.
- gbar_j = gradient of L_j at the base theta_0. Learning rate eta, steps T.
- For one linear layer z = W h (W is m x n): h = its input, delta = dl/dz = gradient at its output.
  S_h = mean of h h^T (n x n, from the forward pass); S_g = mean of delta delta^T (m x m, from backprop).

---------------------------------------------------------------------------------------------------
## 1. Idea 1: probe, cut, train in parallel, merge

### 1.1 What a merge is, to first order
Node j starts at theta_0 and runs T small steps on its shard: Delta_j ~ -eta T gbar_j.
A merge is theta_m = theta_0 + sum_j lambda_j Delta_j (average: lambda_j = N_j/N; sum: lambda_j = 1).
Data-parallel training (dp) for the same T steps gives Delta_dp ~ -eta T sum_j (N_j/N) gbar_j.

**So to first order, averaging is data-parallel training, and summing is data-parallel with a K-times
larger learning rate.** A merge cannot be better than joint training *to first order*; every difference
comes from second-order effects: curvature along each node's own path ("client drift" in federated
learning), and how well each node can go further on its own sub-problem than a joint step could.

Worked example (2 equal shards, 2 parameters): gbar_1 = (1, 0.2), gbar_2 = (0.2, 1).
Full gradient gbar = (0.6, 0.6). Predicted first-order loss change per unit eta*T:
dp -|gbar|^2 = -0.72; average: the same -0.72; sum: step (1.2, 1.2), change -1.44 (= dp with 2x rate).
The cross-alignment c = sum_{j!=k} gbar_j.gbar_k / sum_j |gbar_j|^2 = 2(0.4)/(2(1.04)) = 0.385.
Two extremes: c = 1 (IID shards, all gbar_j equal) means averaging is right and summing overshoots by K;
c = 0 (orthogonal shards) means summing is right and averaging divides each useful step by K.

### 1.2 When a merge is exact
**Quadratic losses (least squares).** Shard optimum w_j = (X_j^T X_j)^-1 X_j^T y_j, so
(X_j^T X_j) w_j = X_j^T y_j. Summing over shards: (sum_j G_j) w = sum_j G_j w_j with G_j = X_j^T X_j
gives exactly the full-data solution. **Gram-weighted averaging is exact for any partition.**
Worked example (1-D): shard A = two points (x=1, y=2): w_A = 2, G_A = 2. Shard B = (x=3, y=3):
w_B = 1, G_B = 9. Full least squares: (2+2+9)/(1+1+9) = 13/11 = 1.182. Plain average: 1.5 (wrong).
Gram-weighted: (2*2 + 9*1)/(2+9) = 13/11 (exact). This is "RegMean" *(mem: Jin et al. 2023)* and, for
general smooth losses, the idea behind Fisher merging *(mem: Matena & Raffel 2022)* and one-shot
divide-and-conquer estimators *(mem: Zhang, Duchi & Wainwright ~2013)*. E0a checks it numerically.

**Separable problems.** If shard j's loss depends only on a parameter block P_j that no other shard
uses, each node solves its own sub-problem and the sum-merge is exact, even for nonlinear losses.

Real networks sit between these. The question for idea 1 is therefore not "can merging work" (it can,
exactly, in the two cases above) but "**how close can a cut make a network to one of the two cases?**"

### 1.3 The kernel that matters is the network's own gradient kernel
Linearise the model around theta_0: f(x) ~ f_0(x) + J(x)(theta - theta_0), J(x) = df/dtheta (1 x P).
The neural tangent kernel is K(x, x') = J(x) J(x')^T. One gradient step on shard j changes the output at
any x by -eta (1/N_j) sum_{i in D_j} K(x, x_i) r_i, where r_i = dl_i/df is the residual.
So node j disturbs shard k exactly through the cross-block K(D_k, D_j), weighted by residuals.
**Cutting the data so that the gradient kernel is close to block-diagonal is what makes a sum-merge
first-order exact.** Spectral clustering of a kernel minimises the normalised cut (the cross-block
mass), so "use the kernel trick to divide the space into unique chunks" has a precise best version:
spectral clustering of K, not of a generic RBF kernel on inputs. E1's `ntk` partition is that.

Prediction recorded before the E1 results: with *loss* gradients (r_i included), examples of the two
classes have residuals of opposite sign, so cosine similarities across classes are negative and
max(cos, 0) affinities will tend to cut **by label**. Label-pure shards would teach each node "always
say 1" or "always say 0", which is bad for merging. The output-gradient kernel J J^T (no r_i) avoids
this. If E1 finds label-imbalanced `ntk` shards, this is why.

### 1.4 Cutting weights and data together, and the link to the owner's X11 idea
The per-example Jacobian matrix J (N x P: examples by parameters) carries both views:
- J J^T (N x N) is the gradient kernel above: its block structure says which **data** can be trained apart.
- J^T J (P x P) is the Gauss-Newton matrix: its block structure says which **parameters** are coupled.
  The owner's multilevel idea (`research_autonomy/experiments/X11_multilevel/`) groups parameters by
  this coupling.
If rows and columns of |J| can be permuted into blocks, both are block-diagonal at once: data shard j
moves only parameter block j, and nothing needs averaging. **Co-clustering the Jacobian** is the natural
bridge between idea 1 and X11. E1's `coclust` (sample x layer-1-neuron activations, with `disjoint`
merging) is a cheap proxy for it; the full version is not tested here.
Why it is only approximate: every example shares the output bias and, in a dense net, every hidden unit
fires on a good share of the inputs. The common component of K is large, so perfect blocks do not exist;
the measured c (E1, H1.4) says how far from block-diagonal a cut gets.

### 1.5 What the small probe (SVM, decision tree) can and cannot buy
The probe sees the same x (or the same hidden features) as the network, so it adds no new information.
It can still help in three ways: (a) **define shards** for parallel work; (b) **route** at test time,
which turns K specialists into a mixture of experts with K times the parameters at the same compute per
example; (c) be fed in as a **hint** (an extra input), which can ease optimisation but not add
information. Keeping the specialists apart (b) is the only one of the three that can raise the ceiling of
what one model of fixed size can represent; merging back into one model of the original size cannot
exceed what joint training of that size could reach, only reach it with less communication.
Prior work in this family *(mem)*: adaptive mixtures of local experts (Jacobs, Jordan, Nowlan & Hinton
1991), hierarchical mixtures of experts with tree-shaped gates (Jordan & Jacobs 1994), local learning
algorithms (Bottou & Vapnik 1992), Branch-Train-Merge and its clustered version c-BTM (2022-2023:
k-means on embeddings, one expert per cluster, no communication while training, routing at test time),
Branch-Train-MiX (2024: experts merged back into one MoE model), model soups and task arithmetic
(2022-2023), TIES and DARE merging (2023-2024), local SGD / FedAvg and the "client drift" of non-IID
shards with SCAFFOLD's correction (2017-2020), weight-graph clusterability (Filan et al. ~2021),
spectral co-clustering (Dhillon 2001), decision-tree probes on network features, slice discovery.
**The owner's version is closest to c-BTM plus FedAvg on non-IID shards.** The parts that, as far as I
remember, are not standard: choosing the cut by the network's own gradient kernel or by Jacobian
co-clustering, and the explicit choice between averaging and summing by the measured alignment c.

### 1.6 Idea 1.2: four readings of "put weights / intermediate results back in as inputs"
1. **Hint inputs**: append the probe's region id or the base model's own out-of-fold logit to x
   (stacking, *mem: Wolpert 1992*). Tested in E2a and E2b.
2. **Feedback of outputs or hidden state**: run the network again with its own previous output as an
   extra input (iterative error feedback for pose, *mem: Carreira et al. 2016*; self-conditioning in
   diffusion, *mem: Chen et al. 2022*; deep equilibrium models and looped / universal transformers).
   Tested in E2c.
3. **Input-conditioned weights**: theta(x) = theta_0 + sum_j a_j(x) Delta_j, the specialists' weight
   changes mixed per input (hypernetworks, *mem: Ha et al. 2016*; CondConv / dynamic convolution
   2019-2020). For a single linear layer, mixing weights equals mixing outputs; through nonlinearities
   it does not. Tested in E1 as `softmix`.
4. **Weights as data for another model** (weight-space learning: predicting a network's accuracy from its
   weights, *mem: Unterthiner et al. 2020*; equivariant weight-space networks 2023). Not tested here;
   a cheap version is in section 4 (N8).

---------------------------------------------------------------------------------------------------
## 2. Idea 2: record gradients, find the useful layers, compress

### 2.1 Who did the learning: loss-change allocation
Along a training path, L(theta_T) - L(theta_0) = sum_t integral_0^1 grad L(theta_t + s dtheta_t) . dtheta_t ds
= sum_l A_l, with A_l the part from layer l's coordinates. This is exact and splits the loss decrease
among layers *(mem: "LCA: Loss Change Allocation", Lan, Liu, Zhou & Yosinski 2019, which reported that
only slightly more than half of the parameters help at a typical step and that some whole layers move
against the loss)*. Measured with a **validation** gradient it says which layer's moves pushed toward
better generalisation: this is the owner's "pushes the model most in the right direction" (E3 `lca_va`).

Worked example (two "layers", one weight each): f = a b x, data x = 1, y = 1, loss (f - y)^2 / 2.
Start a = 1.0, b = 0.25 (f = 0.25, loss 0.28125). One step with eta = 0.4: gradients (f - y) b = -0.1875
and (f - y) a = -0.75, so a -> 1.075, b -> 0.55, f = 0.59125, loss 0.083538: total change -0.197712.
Simpson's rule along the step (exact here, since the integrand is cubic): layer a gets -0.016854,
layer b gets -0.180858; they sum to -0.197712. **Layer b did 91.5% of the learning** although both
started from the same loss; the plain first-order product g . dtheta at the start would have said
-0.0141 and -0.2250 (sum -0.2391, 21% too much), which is why E3 records the change every step.

### 2.2 Three different things called "compression"
- **Representation** compression: a layer maps its input to a lower-dimensional or lower-entropy code
  (information bottleneck, *mem: Tishby et al. 2015-2017*; the "compression phase" was disputed and
  shown to depend on the nonlinearity, *mem: Saxe et al. 2018*; late-layer "neural collapse",
  *mem: Papyan, Han & Donoho 2020*).
- **Parameter** compression: storing fewer numbers (low rank, pruning, quantisation).
- **Update** compression: the change Delta W = W_T - W_0 that training wrote is low rank or sparse
  (the reason LoRA works, *mem: Hu et al. 2021*; intrinsic dimension, *mem: Li et al. 2018*).
They are linked but not the same. The owner's idea uses the first as the reason and the second as the goal.

### 2.3 Which layers are compressible depends on what you compress, and can flip the sign
A layer's weight is W = W_0 + Delta W. W_0 is random: its singular values are spread out (a flat
spectrum), so truncating it loses a lot. Delta W is a sum of minibatch gradients, each of rank at most the
batch size (a linear layer's batch gradient is (1/B) sum_i delta_i h_i^T), and these sums concentrate in
few directions; so Delta W is close to low rank.
Worked example (n x n, with W_0 = I_n standing in for a flat random spectrum). A layer that learned a
lot: Delta W = 3 e1 e1^T, so W = diag(4, 1, ..., 1). Rank-1 SVD of W keeps diag(4, 0, ..., 0): squared
error n - 1 (the "random" part is lost), 2n stored numbers. Storing the seed of W_0 plus the rank-1
Delta W: error 0 with the same 2n numbers. A layer that learned nothing: W = I_n. Rank-1 SVD: error
n - 1 (all but 1/n of its energy). Seed + Delta W: error 0 with nothing stored.
**So under plain SVD of W, the layers that learned most are the most compressible relative to their size;
under "seed + compressed update", the layers that learned least are free and the ones that learned most
need the most rank.** Whether "useful-gradient layers are the compressible ones" (the owner's guess) is
true depends on the compression family. E3 measures it for SVD and pruning of W; E6a tests the
seed + update form.
*Added after the results:* the first half of this paragraph (that plain SVD might favour the owner's
direction) did not hold: in E3 the layers with the most useful gradient were the LEAST compressible under
both plain SVD and pruning of W in 6 of 8 cells. The second half agrees with E6a (more gradient, higher-rank
update), but there gradient energy is almost a function of depth, so that is not a separate test.

### 2.4 The right metric uses exactly the gradients the owner wants to record
Replacing W by W' changes the loss at one example by about delta^T (W - W') h. Under the usual
Kronecker approximation (independence of delta and h, the basis of K-FAC, *mem: Martens & Grosse 2015*)
its expected square is ||S_g^{1/2} (W - W') S_h^{1/2}||_F^2. So the best rank-r W' in that metric is
B^-1 [B W A]_r A^-1 with A = S_h^{1/2}, B = S_g^{1/2}. S_g is the recorded backprop gradient statistic.
Worked example (input side only): W = diag(1, 5), inputs almost always along e1: S_h = diag(1, 0.01).
Plain rank-1 SVD keeps the 5 (the direction the data hardly uses): expected squared output error
1 x 1 = 1. In the data metric, W A = diag(1, 0.5), rank-1 keeps the 1: error 25 x 0.01 = 0.25, four
times smaller at the same storage. Prior work in this direction *(mem)*: Optimal Brain Damage / Surgeon
(1990/1993), EigenDamage (pruning in the Kronecker-factored eigenbasis, 2019), Fisher-weighted SVD for
language models (~2022), activation-aware SVD for LLMs (2023-2024), HAWQ (per-layer bit allocation by
Hessian trace, 2019), first-order Taylor pruning (Molchanov et al. 2017/2019), SNIP / GraSP / SynFlow
(2019-2020), movement pruning (scores from accumulated -w.g during fine-tuning, Sanh et al. 2020),
GaLore (low-rank projection of gradients, 2024). **The owner's idea 2 is well-trodden ground in this
form**; the tests here check which version of it pays in a small setting, not whether it is new.

### 2.5 Using it while training
- Layer-wise rates and freezing: LARS / LAMB (2017-2019), FreezeOut (2017), AutoFreeze (2021) *(mem)*.
- Growing where the gradient says: Net2Net (2016), splitting steepest descent / Firefly (2019-2020),
  GradMax (2022: new neurons initialised to maximise the gradient norm), RigL (2020: regrow connections
  with the largest gradient) *(mem)*.
- "Useful" gradients as agreement across examples: coherent gradients (2020), gradient signal-to-noise
  ratio and generalisation (2020), gradient surgery / PCGrad (2020) *(mem)*.
E5 tests three cheap forms (gated layer rates, moving neurons between layers, freezing).

---------------------------------------------------------------------------------------------------
## 3. The shared core of both ideas

| Object (per layer) | Recorded in | Idea 1 uses it for | Idea 2 uses it for |
|---|---|---|---|
| S_h, input second moment | forward pass | RegMean merge; activation co-clustering | activation-aware low rank (E6c `act`) |
| S_g, output-gradient second moment | backward pass | Fisher merge (E1 `fisher`) | gradient-aware low rank (E6c `grad`, `kfac`); layer budgets |
| J, per-example Jacobian | forward + backward | gradient-kernel cut (E1 `ntk`, J J^T) | Gauss-Newton coupling (J^T J), as in X11 |
| Delta W, accumulated update | training | task vectors, merges | seed + low-rank update (E6a) |

Both ideas are about the same two matrices. Merging K copies of a layer and compressing one copy are
the same least-squares problem in the metric S_g (x) S_h.

## 4. New ideas from this analysis (status)
- **N1 Jacobian co-clustering** to cut data and parameters together (bridge between idea 1 and X11).
  Proxy only (E1 `coclust` + `disjoint`).
- **N2 Compress the update, not the weights**: seed of W_0 + low-rank Delta W. Tested: E6a.
- **N3 Compress in the metric of the recorded gradients** (K-FAC metric). Tested: E6c.
- **N4 Split the capacity along with the data**: K experts of 1/K width with a tree router, equal
  parameters. Tested: E6b.
- **N5 Curvature-weighted one-shot merging** to cut communication in parallel training (RegMean /
  Fisher). Tested: E0a/E0b exactly, E1 `fisher` in a network.
- **N6 Average or sum by measured alignment c**. Tested: E1 H1.4.
- **N7 Closed-form per-layer merge weights**: choose lambda_{j,l} by minimising a quadratic model of the
  validation loss built from S_g and S_h. Not tested.
- **N8 A weight-space reader**: a tiny model that takes per-layer statistics of each specialist's
  Delta_j (norms, alignments c, spectra) and predicts whether a merge will help, before paying for it.
  Not tested.

---------------------------------------------------------------------------------------------------
## 5. Corrections from the literature check (added 2026-12-24)
The text above is left as written on 2026-12-23. `LITERATURE_CHECK.md` (a separate chat with web access)
checked every *(mem)* citation and the two "new ideas" against the sources. What changes:
- **N2 (seed + low-rank update) and N3 (truncation in the K-FAC metric) are previously published.**
  N2: Schuessler et al., NeurIPS 2020, Sec. 4 and Fig. 5(b), made E6a's exact comparison (keep W_0,
  truncate Delta W, versus truncate W) on RNNs and an LSTM; ERE (Ryu et al. 2023) stores fine-tuned models
  as base + low-rank residual with rank allocated across layers; Li et al. 2018 (Sec. 3.1) states that
  the seeded start costs nothing to store. N3: the closed form B^-1 [B W A]_r A^-1 is GFWSVD (Chekalina
  et al. 2025, Thm 1) and KFAC-SVD (Thoma et al., ICML 2026, Eq. 3-4, with E6c's own per-example K-FAC
  estimator in Eq. 8-9). Greedy rank allocation across layers of the same shape as E6d's: Zhang et al.,
  TPAMI 2016 (Sec. 3.4). Only the combination (two-sided truncation of a delta, seed as the base) was not
  found, and it is KFAC-SVD with W replaced by Delta W, so any value it has is empirical.
- Sec. 1.2: Zhang, Duchi & Wainwright (2013) average plainly (AVGM); they are not a source for
  curvature-weighted merging. RegMean shrinks off-diagonal Gram entries (alpha 0.9) in practice; Fisher
  merging is NeurIPS 2022 and uses the diagonal Fisher.
- Sec. 1.5: c-BTM clusters tf-idf vectors (not neural embeddings) and ensembles the top-k experts at test
  time; the original BTM uses metadata domains. Branch-Train-MiX averages the non-FFN weights.
- Sec. 2.1: LCA integrates on the training set (Runge-Kutta); the validation version used in E3/E5 is
  this project's extension.
- Sec. 2.2: LoRA *hypothesises* a low intrinsic rank of the update; "the reason LoRA works" overstates it.
  The information bottleneck method is Tishby, Pereira & Bialek (2000).
- Sec. 2.4: "Fisher-weighted SVD (~2022)" (FWSVD, Hsu et al., ICLR 2022) is one-sided and diagonal, not the
  Kronecker metric; HAWQ (ICCV 2019) uses the top Hessian eigenvalue, the trace is HAWQ-V2 (NeurIPS 2020).
- Sec. 2.5: Firefly is Wu, Liu, Stone & Liu (NeurIPS 2020); splitting steepest descent is Liu, Wu & Wang
  (NeurIPS 2019); GradMax keeps the function unchanged at insertion; RigL regrows by dense-gradient
  magnitude with new weights at zero.
- Venues, years and links for all 36 items: `LITERATURE_CHECK.md` section 6 and Appendix A.
