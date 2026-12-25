# Later way: groups from curvature, each solved with a second-order step

2026-12-23. **Paper design only: nothing was run, trained, timed or downloaded.** (calc) = my arithmetic; (assumed) = a guess. Not part of the frozen X11 test; it touches none of its files or code. u = one ordinary step on 512 images = 13.9 billion multiply-adds on the X11 net (SPEC section 1).

## Answer first
- **Design.** A K-FAC-type second-order optimizer whose blocks are groups of hidden units chosen by measured Gauss-Newton (GN) coupling, not by layer and not by index. GPU g owns group g of every layer and inverts and applies only its own blocks. A small shared part solved jointly acts as the leaders: the top 8 directions of every curvature factor, and one step size and one momentum per group. Its correction is passed down to every unit. Forward and backward passes stay ordinary data-parallel.
- **What it saves:** second-order work only. Blocks of 392 units cost 1/4 of the per-step solve and 1/16 of the inversions of a whole 1,568-unit layer, and the work is split over the GPUs (calc). **No step can be cheaper than an Adam step**: 1.75 u against 1.00 u on one GPU, and 1.24 u against 1.00 u per GPU on four (calc). So it beats data-parallel Adam on 4 GPUs only if it needs at most 81% of Adam's steps, and on one GPU only at 57% or less. **If second-order steps do not cut Adam's step count by about 20% on the chosen net, no grouping can make this design beat ordinary training.**
- **Where grouping can matter:** coupling groups and random groups cost the same per step, so the only gain is fewer steps. The ceiling is the "room": how many more steps random blocks need than whole-layer blocks. If the room is under 10%, coupling cannot win 10%.
- **Nearest published:** Distributed Shampoo (2023) cuts big layers into blocks by index and spreads them over GPUs; in an MLP the index order of hidden units is random, so that is our random arm. K-FAC (2015) uses whole-layer blocks and picks step size and momentum from the exact quadratic model. **New would be** blocks chosen by measured coupling (a permutation of units, which leaves the network's function unchanged) with a low-rank shared part as the coarse level. That is a new combination, not a new principle.
- **Kill test: about 0.2 GPU hours, no new training.** On saved checkpoints, measure the room and the gain of coupling blocks over random blocks on the exact GN model. Kill if the room is under 10% or the gain under 5% at every checkpoint. Only then run a test of about 2 GPU hours: steps to target with 10 seeds. Kill if random blocks need less than 1.10 times the steps of coupling blocks (upper 95% limit).
- **Odds (judgement):** passes the cheap test about 1 in 5; grouping saves at least 10% of steps about 1 in 8; also faster than data-parallel Adam on 4 GPUs about 1 in 20. A published finding says block size matters little in Shampoo (section 6), and that points to little room.

## 1. What a group is, how it is found, what that costs
- A unit = one hidden neuron (incoming weights and bias). In K-FAC form, the GN block of layer l is A ⊗ S. A = second moment of the layer's inputs. S = second moment of the backward signal, with labels drawn from the model, which gives the true Fisher (= GN for softmax with cross-entropy).
- Under this form, X11's coupling q_ij = ||F_ij||² / (||F_ii|| ||F_jj||) of two units in one layer is exactly **S_ij² / (S_ii S_jj)**: the squared correlation of their signals. As inputs to the next layer the same units couple through A: A_ij² / (A_ii A_jj). The grouping of layer l's units sets both the rows of W_l and the columns of W_(l+1), so it uses w_ij = (S-term) + (A-term).
- **First remove the shared part.** ReLU outputs are positive, so A has a large mean part that couples all units evenly, and no grouping can keep it. Centre A and take out the top k = 8 eigen-directions of each factor (Lanczos). These become the leaders (section 3). Group only what is left.
- Grouping: X11's balanced spectral clustering (SPEC 5.3) per layer, G = 4 groups of 392, renewed every 200 steps. The factors are kept by the optimizer anyway, so there are no extra draws. Clustering costs about 0.2 u for all 4 layers (calc), or 0.001 u per step; X11's measurement costs 15.5 to 17.5 u. The factors average thousands of images, which is much less noisy than X11's 1,024 draws. **But they only see coupling inside a layer**; K-FAC drops coupling between layers.

## 2. What is held still, and how it is reused
- Nothing in the network is frozen: each step is a full forward and backward pass. Held still: the curvature between groups (set to zero, never computed or inverted, apart from the leaders); the inverses of the blocks (refreshed every T = 20 steps, reused in between); the groups (renewed every 200 steps).
- Time is saved because one layer's solve drops from 2n³ to 2n³/G multiply-adds, and the inversions of its two factors from about 9n³ to 9n³/G². Each GPU does only its own quarter.
- Contrast with X11: no local steps, so the compute trap of X11 (each GPU still runs the whole net for a quarter of the weights) does not arise. There is also no linear correction term that can run away (NOTES_build). The price: gradients are exchanged at every step, as in data-parallel training.

## 3. How groups are joined, how errors made apart are repaired
- **Join:** a reduce-scatter of the gradient gives GPU g the summed gradient of its rows. It applies its blocks. An all-gather then returns the steps. Bytes per GPU: 59 MB per step, the same as a data-parallel all-reduce, plus factor sums of about 6 MB per step.
- **Repair 1, leaders at every step (two-level).** The top-8 shared directions U are inverted exactly together with the blocks B, by (B + UΛUᵀ)⁻¹ = B⁻¹ − B⁻¹U(Λ⁻¹ + UᵀB⁻¹U)⁻¹UᵀB⁻¹. Each GPU adds its share of UᵀB⁻¹U and UᵀB⁻¹G (about 50 KB, all-reduce). The 8×8 system is solved, and the correction is passed down to every unit.
- **Repair 2, every 10 steps:** one step size and one momentum per group and layer (32 numbers) come from the exact GN quadratic model on the batch, using the stored factors. This is K-FAC's two-number rule extended to groups. It is X11's leader step, but on the linear model: 0.73 u per solve on one GPU (calc).
- **What is left:** wrong directions inside a group are fixed by later steps (block-Jacobi), and regrouping moves units between groups.
- **More levels:** nest the groups (392 inside 784 inside 1,568) and keep a low-rank part of each off-diagonal pair of blocks (a hierarchical matrix). Coupling between layers would need an iterative solve; it is not in the first test.

## 4. Arithmetic (calc; counted work, not seconds: an eigendecomposition on a GPU is slower than its flops suggest, and small blocks may not save seconds)
| per step | Adam | K-FAC, whole layers | blocks (coupling or random), G = 4, k = 8 |
|---|---:|---:|---:|
| 1 GPU, batch 512 | 1.00 u | 3.8 u (solve 2.2, inversions 0.5 at T = 20, factors 0.06) | 1.75 u (solve 0.58, inversions 0.04, factors 0.06, leaders 0.07) |
| 4 GPUs, per GPU, batch 4 x 512 | 1.00 u, 59 MB | 1.74 u, 65 MB (one layer per GPU) | 1.24 u, 65 MB |
| break-even: steps / Adam's steps | 1 | 0.57 (4 GPUs), 0.26 (1 GPU) | **0.81 (4 GPUs), 0.57 (1 GPU)** |
- **Worked number (step counts assumed):** Adam needs 1,000 steps, whole-layer K-FAC 500, coupling blocks 600, random blocks 700. On 4 GPUs that is 1,000 / 872 / 741 / 865 u per GPU: coupling blocks would be 1.35 times faster than Adam, 1.18 times faster than K-FAC and 1.17 times faster than random blocks. If coupling blocks also need 700 steps, grouping saves nothing. On one GPU: 1,000 / 1,890 / 1,050 / 1,230 u, so no win over Adam.

## 5. Where it would show first, and why
- **The X11 net on Fashion-MNIST**, with X11's split, target and budget:
  - the data is approved;
  - X11 leaves checkpoints and a coupling measure to cross-check against;
  - the order of the hidden units is arbitrary, so blocks by index (what blocked optimizers do) are exactly random blocks;
  - at width 1,568 a whole-layer solve costs 2.2 ordinary steps, so blocks are really needed.
- Only after a win: a small transformer, whose MLP matrices blocked second-order optimizers already cut by index.

## 6. Nearest published work (looked up 2026-12-23; [S] = abstract page opened, [R] = only a page-reader summary of the full text)
| Work | What it does | What is truly different here |
|---|---|---|
| K-FAC, 2015, arxiv.org/abs/1503.05671 [S, R] | Kronecker blocks per layer; block-diagonal or block-tridiagonal inverse; step size and momentum from the exact quadratic model (a 2 x 2 system) | Blocks inside a layer chosen by coupling; step size and momentum per group |
| Distributed Shampoo, 2023, arxiv.org/abs/2309.06497 [S, R] | Cuts tensors into b x b blocks by index (max_preconditioner_dim), spreads the work over workers, all-gathers the steps. In its appendix the block size mattered much less than the update frequency [R] | Same machinery; blocks by coupling, not by index. **Its finding is the main warning: little room** |
| SINGD, 2023, arxiv.org/abs/2312.05705 [R] | Kronecker factors with imposed structure: block-diagonal, low-rank, hierarchical, Toeplitz | Our factor shape is of this kind; the summary mentions no clustering or permutation of units |
| Mini-block Fisher, 2022, arxiv.org/abs/2202.04124 [S] | Each layer's block is many small blocks | How the blocks are chosen was not visible to me; no sign of measured coupling |
| Two-level K-FAC, 2020 (arXiv 2011.00573) and re-test 2023 (2303.18083), from PRIOR_WORK | One coarse direction per layer, solved jointly | Coarse part = shared top directions plus per-group factors. The re-test found no faster training: the same risk applies |
| AdaFisher, 2024, arxiv.org/abs/2405.16397 [R] | Reports that the energy of the Kronecker factors lies mostly on the diagonal | Second warning: little off-diagonal mass to group |
- No paper that chooses the blocks of a Kronecker preconditioner by measured coupling turned up in 4 searches. I am about 70% sure there is none; I read abstracts and summaries only. Old elsewhere: block-Jacobi with a coarse space, and coarse neurons picked by strength of connection (2019, arXiv 1904.04685).

## 7. Kill tests and GPU hours
- **K0, room and gain, about 0.2 GPU hours, no training.** Use X11's Stage 1b save points if they exist, else ordinary runs of 5,000 steps with 3 seeds (about 1 GPU minute). Build the factors with drawn labels on 8,192 training images. On 4,096 other images, with exact GN products, count N = the preconditioned steps (optimal step each time) needed to cut the gap of the damped GN model 10 times, for: whole-layer blocks, coupling blocks, and 10 random groupings. Also record the share of the off-diagonal mass inside the groups (random: 0.25).
  - **Kill if, at every save point:** N(random) / N(whole) < 1.10 (no room), or N(random) / N(coupling) < 1.05, or the inside share is under 1.25 times random.
- **K1, steps to target, about 2 GPU hours, cap 3.** Arms: Adam, whole-layer K-FAC, random blocks, coupling blocks. Use 3 rates x 2 dampings on seed 1, then 10 seeds, with a budget of 4,000 u.
  - **Kill (grouping):** the upper 95% limit of steps(random) / steps(coupling) is below 1.10.
  - **Kill (speed claim only):** coupling blocks need more than 0.81 times Adam's steps at batch 2,048.
- Only if K1 passes: a 4-GPU clock check (0.5 GPU hours), using X11's clock rule.

## 8. Weakest point, and link to the X11 outcomes
- **Weakest point:** within a layer the Fisher of a wide net is close to one block per unit (2018, arXiv 1808.07172). The factors' energy is mostly diagonal (AdaFisher), and Shampoo barely cares about block size. So the room may be near zero, and the shared part (the leaders) may soak up whatever coupling there is. Second-order steps must also beat Adam by about 20%, which well-tuned Adam often prevents.
- **If X11 says coupling is ABSENT,** K0 will probably fail too, but it costs 0.2 GPU hours, so confirm it. **If X11 cannot measure the coupling** (Stage 1c), this way's within-layer measure is far less noisy and is worth K0. **If X11's grouping WORKS,** this gives a second route with no compute trap.
