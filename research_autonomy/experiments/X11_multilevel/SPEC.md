# X11 SPEC: exact specification of the first small test

Date 2026-12-23, third version, repaired after three independent reviews (`REVIEW_fairness.md`, `REVIEW_novelty.md`, answers in `ANSWER_TO_REVIEWS.md`; then `REVIEW_repair.md`, points R1 to R5 and minor 1 to 9, carried out by the lead). For the builder. `PLAN.md` is the owner's page; if the two differ, stop and ask.
**Status: nothing has been run, timed, trained or downloaded.** See `LEAD_CHECK.md`. Numbers marked (calc) are arithmetic; numbers marked (assumed) are guesses.
Sources: `design_mechanism.md` (called M), `design_speed.md` (called S), the three `prior_*.md` files. Where they differ from this file, this file counts.

## 0. Where the two designs disagreed, and what is used

| Point | M (theory side) | S (speed side) | Used here, and why |
|---|---|---|---|
| Main measure for grouping | Final test accuracy at equal compute, margin 0.15 points | Compute needed to reach a target accuracy, margin 10% | **S.** It asks the speed question directly, and accuracy on this data set flattens out, so a 20% saving could be only a fraction of a point (my judgement). Final accuracy at equal compute is a guard and is always reported |
| Final seeds | 20 | 10 | **M.** With no true gap, 10 seeds give a clear FAILS in about 75% of cases, 20 seeds in 95% (calc, spread 0.15) |
| Network | 784 - 4 x 1,024 - 10, 3.96 M weights | fixed random map, then 4 x 1,568, 9.86 M weights | **S.** Four equal layers make layer groups the same size; a narrower net is ruled by fixed overhead, so its clock says little |
| Optimiser | SGD with momentum, cosine rate | Adam, constant rate, averaged weights | **S.** Time to a target needs a rate that does not depend on the budget; averaging the weights in all arms keeps "leaders" from winning only by averaging |
| Local step | rest computed (V1, V2) or stored (V3) | exact, or "cut" with a correction term | Both kinds. S's cut step is used **with one repair** (section 5.4): as written there, the output weights would get no gradient at the start of a round |
| Layer groups in the cheap step | store only the input of their layer, stay exact | same cut step, middle layers see a linear loss | **M.** S's form would cripple this rival for a reason that has nothing to do with grouping |
| Coupling | along each unit's last move | whole weight block of each unit | Both, in different versions. S's is the owner's wording; M's is the term that enters the interference |
| Leaders | two directions per group (early, late), pooled statistics | one direction; V3 adds last round's change | One in V1 and V2; M's early and late pair in V3. Pooling (M) everywhere |
| How often coupling is measured | 9 times | 3 times | 4 times, with a cheaper estimate (about 16 to 19 u instead of 92 u, calc) |
| Warm-up | 5%, data-parallel | 2%, local SGD | **S**, it is cheaper on the clock and the same for all group arms |
| Meaning of WORKS | grouping and speed judged apart | WORKS only if both hold | Two answers, each with its own word, both always printed; the one-word answer follows from them (section 12) |
| Must both kinds of random groups be beaten? | yes | the better one on development seeds | **M**, it leaves no choice to make |
| Can the mechanism test stop the work? | no | no, but failed planted checks do | Same: only failed checks stop the work (code, or a coupling that cannot be measured); see section 8 for one question to the owner |
| Clock measurement if grouping fails | always, at the end | always, at the end | **Before** the final seeds if 4 GPUs are free, else after them (section 10) |
| Hard cap | 30 GPU hours | 40 GPU hours | 40, because no probe has been run; the estimate is 27 to 34, worst case 38 |

## 1. Notation

theta = all weights; L = 4 trained hidden layers of width W = 1,568; unit i = one hidden neuron with its incoming weights and bias (last hidden layer: also its outgoing weights to the 10 outputs); N = 6,272 units; P = 9.86 M weights (39.4 MB); G = 4 groups on 4 GPUs; H = local steps per round; B = 512 images per GPU and step; a_l(x) = activations of layer l; d_i(x) = derivative of the loss at the input of unit i; o = outputs (logits); p = softmax(o); C(x) = diag(p) - p p^T; D_g = change of group g in a round.
**u** = counted work of one ordinary step with 512 images = 2.75 * 512 * P = 13.9 billion multiply-adds: forward 1, backward signal 3/4 (the lowest trained layer needs none below it), weight gradients 1.

**Corrections to the lead's formulas.** (1) d theta_j*/d theta_i = -H_ij/H_jj holds for two single weights, locally, with H_jj > 0. For whole units it is the matrix -H_jj^-1 H_ji. (2) |H_ij|/sqrt(H_ii H_jj) drops the sign; that is right for grouping, because units that cancel each other also belong together. (3) The covariance of per-batch gradients is not the Hessian. With labels drawn from the model's own predictions it becomes the true Fisher matrix, which equals the Gauss-Newton matrix for softmax with cross-entropy. (4) With H = 1, the same batch and plain adding, every grouping is exactly ordinary training, so H must be larger.

## 2. Data

- **Fashion-MNIST**, github.com/zalandoresearch/fashion-mnist, MIT licence (page opened 2026-12-23). Four files:

| File | Size as listed | MD5 as listed |
|---|---:|---|
| train-images-idx3-ubyte.gz | 26 MB | 8d4fb7e6c68d591d4c3dfef9ec88bf0d |
| train-labels-idx1-ubyte.gz | 29 KB | 25c81989df183df01b3e8a0aad5dffbe |
| t10k-images-idx3-ubyte.gz | 4.3 MB | bef4ecab320f06d8554ea6380940ec79 |
| t10k-labels-idx1-ubyte.gz | 5.1 KB | bb300cfdad3c16e7a12a480ee83cd310 |

- About 31 MB, unpacked about 55 MB (calc: 70,000 x 784 bytes). No copy was found on the cluster (three searches, limited in depth and time). **Download only after the owner's yes.** Check the MD5 sums, record them, stop if one differs.
- **Split** of the 60,000, balanced by class, fixed once with split seed 0 and saved as index lists: 50,000 train; 5,000 dev-A (tuning, choice of version, choice of the saved model); 5,000 dev-B (target on final seeds and in the race). No augmentation. Pixels scaled by the training mean and standard deviation.
- **Test:** the 10,000 test images are scored once, by one script, for all final models **and all race-setting models** together, after the list of models and their hashes is written down (order in section 11). The race uses dev-B only.

## 3. Network, optimiser, scoring (the same for every arm)

- Input 784 -> fixed random map (Gaussian, variance 1/784, then ReLU, drawn from the run seed, never trained, applied once to all images and stored) -> 1,568 -> four trained ReLU layers 1,568 x 1,568 with biases -> 10 outputs. He initialisation. No batch or layer norm (it ties units together and breaks the cut step). The 10 output biases train only in the start phase.
- Cross-entropy. Adam (0.9, 0.999, 1e-8), no weight decay, rate rises linearly over the first 100 updates, then constant. 32-bit floats; code checks in 64-bit.
- **Averaged weights:** exponential averages with time constants tau = 30, 100 and 300 u of counted work (weight of a new entry = 1 - exp(-work since the last entry / tau)), updated at every merge (groups, local SGD) or every 32 u (ordinary). Development runs keep and score all three; each arm uses the one chosen with its setting (section 9). One fixed tau would be uneven: at 100 u the newest entry gets 85% of the weight for groups at H = 128, 41% at H = 32 and 27% for ordinary training (calc). Every score uses averaged weights.
- **Scoring** on dev-A and dev-B at the first merge after each 0.5% of W (every 25 u in step 9.1, before W is known). Not charged, same schedule for all. Work to target = first crossing at two scorings in a row, linearly interpolated.
- Seeds: development 1 to 5; planted problems 201 to 205; final 101 to 140, used in this order. One seed fixes start weights, random map and image order. All arms share them (paired).

## 4. Compute and bytes

"Same total compute" = the same budget W of counted multiply-adds **summed over all GPUs**, in u. Charged: start phase, coupling, grouping, pool passes, leader step, local steps. Not charged, for any arm: scoring, weight averaging, Adam's own arithmetic. In multiply-adds these are small, but Adam's part is **not alike on the clock**: in local SGD every GPU updates all weights at each step, in groups only a quarter (about 0.5 ms against 0.1 ms, a reviewer's estimate). That favours the groups, and the measured seconds include it.

| Item (calc) | Cost |
|---|---|
| Exact step, one GPU | (1 + 3/4 + 1/G)/2.75 = 0.727 u |
| Cut step, one GPU | (1/G + (3/4)/G^2 + 1/G)/2.75 = 0.199 u |
| Pool pass, per 512 images | 1.75/2.75 = 0.636 u, spread over 4 uses = 0.159 u per step |
| Leader step, per GPU, m images, k directions per group | (1 + G k) (m/512)/2.75 u; at m = 512: 1.8 u (k = 1), 3.3 u (k = 2) |
| One coupling measurement plus grouping, all GPUs | about 19 u (block), 16 u (move); about 70 u for either after the repair step of Stage 1c. The symmetric product is computed in 8 row blocks, upper part only, so 36/64 of it is really done and charged; the full product would make it about 29 and 22 u |
| Cut groups with everything, all GPUs, per update of every weight | 1.5 to 1.8 u, against 1 u for ordinary, data-parallel and local SGD |
| Exact groups with leaders, the same | 3.0 to 3.3 u |
| Layer groups, cheap form, by layer 1 to 4 | 0.73, 0.55, 0.36, 0.18 u per step plus their pool pass; the clock is set by the slowest |

- **What this says about speed.** Exact groups can be at most 1.38 times faster than one GPU. Cut groups do 0.37 to 0.46 u per GPU and update; local SGD does 0.25 u at the same gradient noise (4 x 128 images). So cut groups must reach the target in about 33 to 46% fewer updates than local SGD, or about 20 to 40% fewer if a step has a fixed cost of 0.5 ms, 5 trillion multiply-adds per second and 10 GB/s between GPUs (all assumed). That can only happen if averaging loses a lot in long rounds while coupled groups hardly disturb each other.
- **Bytes** (counted at every send, per GPU): groups 29.6 MB per round (59.1 MB with two leader directions), local SGD 59.1 MB per round, data-parallel 59.1 MB per step; Adam's two averages for every unit that changes its GPU: 12.6 KB per unit; leader statistics under 100 numbers.
- Random and layer arms do not pay for coupling measurements.

## 5. The method, step by step

**5.1 Start.** 2% of W with local SGD (128 images per GPU, H = 8, rate 1e-3), the same weights for all group arms. Then average the weights and Adam's two running averages once.

**5.2 Coupling**, at 2%, 10%, 25% and 50% of W. Labels are drawn from the model's own predictions.
- *Draws that carry gradient.* Late in training most images give almost no gradient, and plain random pairs would then be mostly noise. So: one forward pass over a pool of 4,096 random training images; then each draw picks an image x and a label c together, with probability in proportion to p_c(x) |e_c - p(x)|^2 (e_c = the one-hot label), independently and with replacement. The weight of a draw is w = 1/|e_c - p(x)|^2 (model probability divided by draw probability; constant factors cancel in q). It is applied **once**: scale the output error p - e_c of each draw to length 1 before the backward signal. Then K_i K_j carries w(x) w(x') and S_i S_j carries w(x), and their expected values keep their proportions.
- *Block coupling (V1, V2).* 1,024 draws; R = 8,192 random pairs (x, x') of different images. Per unit (incoming weights only): K_i(x,x') = d_i(x) d_i(x') <a_(l-1)(x), a_(l-1)(x')> (+1 inside the brackets for the bias), reweighted. q_ij = max(0, <K_i, K_j>) / (|K_i| |K_j|). In expectation q_ij = ||F_ij||^2 / (||F_ii|| ||F_jj||) for the Fisher blocks F. Each neuron is a point K_i, and closeness is coupling: the owner's space.
- *Move coupling (V3).* 4,096 draws. Delta_i = the unit's move in the last round. S_i(x) = d_i(x) (a_(l-1)(x) . Delta_i + Delta b_i), in the last layer plus (p - y) . (Delta V_i a_i(x)), y = the drawn label. Subtract from every S_i its projection on t = sum_i S_i (any grouping's leaders can fix that shared part). q_ij = (S_i . S_j)^2 / (|S_i|^2 |S_j|^2). S_i . S_j estimates Delta_i^T H_ij Delta_j, the term by which two groups disturb each other.
- *Two halves.* The pool **images** are split at random into halves A and B with no image in common; each half makes its own draws and pairs. (Halves that share images can agree on noise: `REVIEW_repair.md`, R2.) This gives q_A, q_B and their mean q, at no extra cost. Stage 1c and every later measurement report how well the halves agree.
- *Repair step* (Stage 1c, only if needed): 4 times more pool images (16,384), draws and pairs (V1, V2: 4,096 draws, 32,768 pairs; V3: 16,384 draws).
- *Dead units.* A ReLU unit that never fires has K_i = 0. Then q_ij = 0 for all j; it fills up a group at random, and dead units are counted per group.

**5.3 Groups.** 16 leading eigenvectors of the degree-scaled q, k-means into 4 groups with **exactly 392 units of every layer in every group**, then swaps of two units of one layer while the total q inside groups grows, at most 10 sweeps. All of this runs on the GPU. Move Adam's averages of units that changed GPU. Time on the clock and work are both charged.
Random groups: a random split with the same 392 per layer. Layer groups: group g = layer g (the last one also owns the output weights).

**5.4 Local training.** GPU g starts from the shared theta0, uses its own images, changes only its own units, H Adam steps.
- *Exact step:* full forward pass and signal, weight gradients of group g only, new images every step.
- *Cut step:* a pool of H*B/4 new images. One full pass stores the activations a0, the outputs o0 and r_l = sum over units j outside g in layer l+1 of W[j,g]^T d_j, for l = 1, 2, 3. Then 4 passes over the pool. Own units see a0 for everyone else.
  - Outputs: **o = o0 + V_g a_g - V0_g a0_g** (V_g = output weights of g's last-layer units, now; V0_g = at the start of the round). *Repair:* S writes o0 + V_g (a_g - a0_g), whose gradient for V_g is zero at the start of the round. That is wrong.
  - Loss: cross-entropy(o, y) + sum_(l=1..3) < r_l, a_(g,l) - a0_(g,l) >. At the start of a round its gradient for all of g's weights equals the full gradient. This correction term is standard in multigrid; no claim that it is new.
- *Layer groups in the cut versions:* store only the input of their layer for the same pool, then exact forward from there up and signal back down, 4 passes.

**5.5 Merge.** All-gather the changes D_g. With two leader directions: E_g = move in the first H/4 steps, F_g = the rest; both are sent.

**5.6 Leaders, trained together** (the same step for coupling, random and layer groups). This is not a new step: searching the span of all blocks' moves after a parallel phase is the synchronisation step of Parallel Variable Distribution (Ferris and Mangasarian 1994, https://doi.org/10.1137/0804047). Here a small quadratic model on fresh images replaces the exact search. The 1994 method also lets each processor move the other blocks along one direction while it trains its own; our versions leave that out (section 15). Each GPU takes m = min(512, 16 H) new training images with their true labels. For every direction v (D_g, or E_g and F_g): J_v(x) = change of the outputs. For D_g and E_g it is o(theta0 + v) - o(theta0); for F_g it is o(theta0 + E_g + F_g) - o(theta0 + E_g).
A_vw = mean J_v^T C J_w; b_v = mean J_v^T (y - p), with C and p at theta0, summed over GPUs. Pool A and b over rounds with exponential weights worth about 8,192 images. When groups change, replace A and b by their average over all renamings of the groups.
Solve alpha = (A + rho I)^-1 (b + rho/G), rho = 0.05 x mean diagonal of A, clip to [0, 1.25]. rho and the clip are not tuned.

**5.7 Pass down.** theta = theta0 + sum_v alpha_v v. All GPUs hold the full model. Update the averaged weights. Repeat from 5.4 (or 5.2).

**Leaders off:** the same with one fixed factor w for all groups instead of 5.6; no leader cost charged. **Higher levels:** none; four leaders are already solved together.

## 6. The three versions (fixed list, no fourth)

| | Local step | Coupling | Leader directions per group |
|---|---|---|---|
| **V1** plain, the owner's wording | exact | block | 1 (whole move) |
| **V2** fast | cut | block | 1 (whole move) |
| **V3** fast, refined | cut | along the move, shared part removed | 2 (early, late) |

**Choice:** the version whose best setting (rule in section 9) gives the coupling arm the lowest mean log work to target on dev-A over development seeds 1 to 4. All group arms then use this version, each with its own best setting.
- **Random's own best version always counts.** If R1's best version is not the chosen one, R1 in that version joins the final as **R1b**. It must be beaten too and gets the same number of seeds as R1.
- V1 costs about 1.8 times as much per update as V2 (section 4) and the choice is by work, so V1 will probably drop out by cost. The ratio random / coupling on the development seeds is reported for all three versions.
- If V1 is chosen, a speed win is very unlikely by section 4. It is raced all the same, because no mark is ever given by calculation.

## 7. Arms

| Arm | Development | Final |
|---|---|---|
| **CP** coupling groups | yes | yes |
| **R1** random, redrawn when CP measures coupling | yes | yes |
| **R1b** R1 in its own best version, only if that is not the chosen one | (from R1's runs) | yes |
| **R2** random, redrawn every round | chosen version only | yes |
| **LY** layer groups | yes | yes |
| **OR** ordinary training, batch 128, 512, 2,048 or 8,192. Data-parallel on 4 GPUs is the same mathematics, so OR's runs also serve **DP**; only the clock differs | yes | yes |
| **LS** local SGD on 4 GPUs: 128 per GPU with averaging; 128 with outer momentum (DiLoCo form, outer rate 0.7, momentum 0.9); 512 with averaging | yes | yes |
| **CP0, R0** coupling and R1 with leaders off, w in {1/4, 1/2, 1} | chosen version only | yes |
| **AN** worst case: groups that split the strongest pairs | mechanism test only | no |

Beating LY proves little: one paper could not make layer groups train in a language model (Filippova and others 2025; they say more tuning might help), while others do train with them (PRIOR_WORK 1, 7, 16). Random is the control that counts.

## 8. Stage 0 and 1: bad implementation or bad idea?

**Stage 0, code checks** (64-bit, tiny copies of the net). A failure means the code is wrong and says nothing about the idea.
1. Exact step, H = 1, same batch, w = 1: equals ordinary Adam for CP, R1 and LY, relative error under 1e-5.
2. Cut gradient = full gradient at the start of a round, for all weights of g **including the output weights**, under 1e-5.
3. Leader system: A and b agree with exact Jacobian products for a small move; the quadratic model predicts the loss change of a small step.
4. Coupling estimate against exact Hessian (Gauss-Newton) blocks for 64 units: rank correlation at least 0.9. Use so many draws that their noise is small: this tests the code. Pairs of an image with itself are left out on both sides. (Repeated on the real net in Stage 1c.)
5. Counted work and bytes match section 4 within 1%.
6. Pure noise in place of d_i: groups found on one half of the images show no extra coupling on the other half.
7. Four processes on the CPU give the same weights as the four groups run in turn, under 1e-5.
8. Time 5 full runs on one GPU. If they are slower than 2.5 minutes each on average, ask the owner before Stage 2.

**Stage 1a, planted problems.**
- *Must win (theory is exact):* quadratic loss, 4 hidden clusters of 16 weights, H_ii = 1, coupling 0.6 inside and 0.1 between, exact block solves. Right groups: condition number 1.76, 4 cycles to cut the error 100 times. Clusters split evenly: 37 and 86 cycles (calc, best damping; a reviewer got 88 to 97 cycles for 25 random splits). The code must match, and our grouping must find the clusters.
- *Must not win, exact checks:* (i) the same with even coupling 0.3: all groupings must have the same spectrum. (ii) The real net with a coupling matrix whose units were shuffled inside each layer: same group sizes, same counted cost and same bytes as R1 apart from the measuring cost and the units that change GPU, and the share of the *true* coupling inside the groups must lie within 5 spreads of the mean of 200 random splits (a chance failure is practically excluded). **No work ratio is computed for this check.**
- *Planted network:* four separate nets of width 392 in one net of width 1,568 (own image, own random map 784 -> 392, own 10 outputs, losses added, links between them fixed at zero), neurons shuffled. For the coupling all four labels are drawn together, with probability in proportion to (product of the four p) x (sum of the four |e - p|^2) and weight 1/sum; a signal in one net only would make this check pass by construction. Accuracy = mean over the four nets. Both coupling measures must put at least 95% of the **live** units in the right group, at 2% and at the end of the budget (code check).
  Then CP against R1 in V1 and V2, H in {8, 32, 128}. Fixed now: OR with batch 512 and rates 3e-4, 1e-3, 3e-3 on seed 201, best rate on seeds 202 to 205, 2,500 u per run. Target = OR's best mean dev-A accuracy minus 0.3 points; budget = 5 x OR's median work to it, not below 2,500 u, not above 5,000 u. CP and R1: the same three rates on seed 201, then each arm's fastest rate per version and H on seeds 202 to 205. 91 runs, about 1 hour, at most 1.9. If an arm misses the target in more than half its runs, both are also compared at 1.0 point below OR's best.
  This second part is **evidence, not a code check**: it shows the most that perfect groups can save in a net. If even perfect groups need less than 10% less work than random ones at every H, the lead tells the owner before Stage 2 and asks whether to go on.
- A failed check is repaired at most twice. If it still fails: stop, the word is UNCLEAR, "our implementation did not pass its own checks".

**Stage 1b, does the mechanism exist in the real net?** Development seeds 1 to 5; ordinary training (batch 512, rate 1e-3) saved after 200, 1,000, 2,500 and 5,000 steps. From each point one round, same images for all: CP (both coupling measures), R1 (5 draws), LY, AN; H in {8, 32, 128}; exact and cut. Loss on 8,192 training images not used in the round.
- *Retained progress* e = loss drop of all groups together after the leader step / loss drop of H ordinary steps. *Togetherness* = loss drop with all changes added / sum of the drops of each group alone (1 = no disturbance, below 0 = overshoot). Per seed, add the drops over the four points first, then divide.
- *Clumpiness* = share of q inside groups x 4 (random = 1), groups found on one half of the images and counted on the other; and how much is left at the next save point. Overlap with layers. Agreement of q with exact cross terms D_g^T H D_g'.
- **PRESENT:** e(CP) - e(R1) at least 0.05 at the H that is best for R1, lower 95% limit above 0 (paired over seeds), and AN < R1 < CP. **ABSENT:** upper limit below 0.05. Else **not resolved**. This never stops the work. The lead writes down a forecast for the final from it before Stage 4.

**Stage 1c, is the coupling measured well enough?** (run before 1b, so that 1b already uses the final form of the measure; real net, the four save points of 1b, development seeds 1 to 3; the limits are my judgement, fixed before any data)
- *Halves agree:* make groups from half A alone and from half B alone. Extra share = 4 x share of the coupling inside the groups - 1, on the values before max(0, .) (V3: minus the chance level 1/draws). Own = mean extra share on the half the groups came from; other = mean on the other half. **Agree** if own is at least 0.1 and other at least 0.8 x own (the same clumps twice), or if own is below 0.1 (measured, and flat). Single pairs of units are not judged: grouping averages over thousands of pairs, and a rule on single pairs rejects groups that are 100% right (`lead_toy.txt`).
- *Exact blocks:* 64 live units, 16 from each found group, against the exact Gauss-Newton blocks (V3: exact Delta_i^T H_ij Delta_j) on 4,096 **other** images, all pairs of different images, all 10 classes. Extra share of the exact coupling at least 0.8 x that of q, or both below 0.1.
- *Ladder:* a measure that fails at any point is repeated with 4 times more pairs, and keeps that size, charged (about 70 u each time). If it still fails only at a late point, its versions skip every measurement at or after that many u and keep their last groups; such a skipped measurement counts as **left out** (section 12). If it still fails at 200 or 1,000 steps, its versions are dropped. If no version is left: stop, grouping is UNCLEAR, "we could not measure the coupling well enough".
- The same agreement of halves is recorded at every measurement in the final CP runs and enters the marks (section 12).

## 9. Stage 2: target, budget, tuning

**One rule for every arm.** Settings are ranked by **lowest mean log work to the target**, never by accuracy; a run that misses counts with work W; ties go to the higher dev-A accuracy. The averaging time (30, 100 or 300 u) is chosen with the setting, by the same rule and without extra runs.
1. **OR first:** 4 batch sizes x 7 rates (1.25e-4 to 8e-3, factor 2) on seed 1, 40 epochs (3,900 u), ranked by work to a provisional target (best seed-1 dev-A accuracy of OR minus 0.3 points). The best 6, at least one per batch size, go on to seeds 2, 3, 4; so does the most accurate setting if it is not among them (it is needed for the target).
2. **Target** T = mean over seeds 1 to 4 of the best accuracy of the setting with the **highest mean dev-A accuracy**, minus 0.3 points; computed apart for dev-A (T_A) and dev-B (T_B). **W_OR** = median work to T_A of the setting with the **least work**. **Budget W = 5 x W_OR**, not below 4,000 u, not above 10,000 u. The fastest setting of each batch size is kept for the race, because data-parallel needs the large batches.
3. **CP, R1, LY:** 3 versions x 3 rates (3e-4, 1e-3, 3e-3) x H in {8, 32, 128} = 27 settings on seed 1; the best 2 of each version on seeds 2, 3, 4. **LS:** 3 forms x 3 rates x H in {8, 32, 128}, the same scheme, best 6 (at least one per form).
4. **R2, CP0, R0** in the chosen version: 9 settings on seed 1 (CP0, R0: 3 w x 3 rates, H of the leader-on arm), best 2 on seeds 2, 3, 4.
5. **Same effort:** 45 runs for each of CP, R1, LY, LS (OR 46 to 49); 15 per arm inside the chosen version. If a best rate, H (next values 2 and 512) or batch size lies at the edge of its grid, add the next value once, for any arm. Reserve of 40 runs for this and for step 8.
6. **If CP misses T** on two or more of seeds 1 to 4 in every version: there is no race. The speed question is answered FAILS ("did not reach the target within the budget") if the halves agreed at every measurement due in those runs and none was left out under Stage 1c; else UNCLEAR ("did not reach the target, and the coupling was not measured well enough"). The grouping question is then asked at the highest of T - 0.5 and T - 1.0 points that both CP and R1 reach on all four seeds within 70% of W. If there is none, grouping is UNCLEAR. At such a lower target the shared start pushes every ratio towards 1, so the ratio without the start phase is reported beside the marked one. All rankings (settings, averaging time, version, R1b, R2, CP0, R0) are redone at that lower target from the same runs, before the first freeze. The lower target is named beside the word.
7. **First freeze:** version, settings, averaging times, T, W, number of final seeds, code digest. Commit before the first final run. Also reported from the development seeds: random / coupling for all three versions, and at coupling's own rate and H where both were run.
8. **Race settings (second freeze, always before the test images are scored).** For **every** arm the setting with the fewest **seconds** to T_A = development updates to target x measured seconds per update (Stage 3), for CP plus the seconds of the coupling and grouping steps that fall before the target. Candidates: the settings with four development seeds (OR, DP, LS: 6; CP and R1: chosen version only, so two more settings each, fastest by seed 1, get seeds 2, 3, 4 = 12 runs from the reserve).

## 10. Stage 3: clock check on 4 real GPUs (30 minutes)

Four equal GPUs in one node, arms in turn inside one job: CP, R1, LY, LS, DP, and OR on one GPU at the start and at the end (drift). Seconds per update for every race candidate, seconds per part of the cycle (coupling and grouping on their own line), busy and idle GPU time, bytes. After one round the weights must agree with the groups-in-turn run on one GPU (relative error under 1e-4), and dev-A accuracy after 10% of W within 0.1 points; at most two repairs. Times for slower links may be calculated from the bytes; labelled "calculated", never used for a mark.

**Clock rule, the same for all arms, here and in the race.** Images and random-map outputs are on the GPUs before the start. Untimed warm-up: 100 steps of every kind the arm uses, on throw-away weights, with one merge, leader step, coupling and grouping where the arm has them; then reset and wait for all GPUs. **On the clock:** everything from the first step of the start phase, except scoring: local steps, pool passes, coupling, grouping, moving Adam's averages, leaders, merging, weight averaging. **Clock stopped,** all GPUs in step, during scoring. The coupling product, eigenvectors, k-means and swaps run on the GPU, not the CPU. Time to target is interpolated as in section 3.

**Order.** Stage 3 normally comes before Stage 4. If no node has 4 free GPUs, the training of Stage 4 goes first, because the grouping answer does not need them. If grouping then does not work, we stop as the owner asked, and the report says "seconds on 4 GPUs: not measured".

## 11. Stage 4: final seeds, then one scoring on the test images

- Arms CP, R1, (R1b), R2, LY, OR, LS, CP0, R0 on n final seeds, groups run in turn on one GPU, full budget W.
- n = (1.73 x s / 0.06)^2 rounded up, at least 20, at most 40, fixed in step 9.7. s = sqrt(2) x the pooled spread between seeds of ln(work to target) over the settings with four development seeds (cautious: it ignores the pairing). Settings with a missed run are left out, because a miss is cut off at W and hides spread; if none is left, n = 40. Above 20, only CP, R1, R1b, R2 and OR get the extra seeds.
- **The test images are scored once,** in this order: (1) train the final seeds; (2) work to T_B on dev-B; (3) if CP meets the work part of WORKS (section 12), fix the race settings (Stage 3 first, if still open) and train CP, OR, DP and LS in their race settings, where these differ from Stage 4, on seeds 101 to 120, in turn on one GPU (at most 80 runs); (4) write down all models and hashes, then score all of them together. If CP does not meet the work part, or in case 9.6, step 3 is skipped. If no 4 GPUs come free within 14 days of the end of tuning, step 3 is skipped and there is no race. The race itself uses dev-B only.
- Model kept per run: averaged weights with the best dev-A accuracy within W.

**Statistics.** y_s = ln(work of rival / work of CP) on seed s. Limits: mean +- t(0.95, n-1) x spread/sqrt(n), one-sided 95% (n = 20: t = 1.729). Ratios are exp(mean). Accuracy guard: d_s = test accuracy of rival minus CP; "not worse" = upper 95% limit of d below 0.3 points. A Wilcoxon signed-rank test is reported beside it, without a role in the marks. All statements speak for these 10,000 test images only.
Also reported, no mark: the ratio with the cost of measuring and grouping left out (it shows whether that cost alone eats a gain), and the ratio for LY.

**What can be seen** (simulated on paper from the rule below, all random arms with the same true gap, 4,000 draws, n = 20; **the spreads are guesses**):

| Random needs this much more work | WORKS, spread 0.15 | FAILS, spread 0.15 | WORKS, spread 0.25 | FAILS, spread 0.25 |
|---|---:|---:|---:|---:|
| 1.00 (none) | 0% | 95% | 1% | 67% |
| 1.10 (saves 9%) | 34% | 9% | 30% | 9% |
| 1.20 (saves 17%) | 99% | 0% | 86% | 0% |
| 1.30 (saves 23%) | 100% | 0% | 100% | 0% |

With R1b as a third random arm, 1.20 gives WORKS in 98% and 82%. With luck in tuning, a reviewer's simulation gives about 80 to 93% at 1.20 and FAILS in 1 to 7%. A true gain near 10% cannot be settled by this test.

## 12. Stage 5 and the marks

**Stage 5, race, only if grouping WORKS at the full target T** (both words and the one word are defined below)**:** 20 final seeds (101 to 120), measured seconds to T_B on 4 real GPUs: CP, R1 (for information), LS, DP; OR on one GPU of the same type. Clock rule of section 10. Arms mixed inside each job; a run stops once the target is reached, or after W; then it counts with its full time. OR repeated at start and end; drift above 5% = repeat the job once. The accuracy guard uses the models of section 11 in their race settings.

**The rules**

| Question | WORKS rule | FAILS rule |
|---|---|---|
| **1. Grouping:** work to target, random / CP, against R1, R2 **and** R1b if present | against each: ratio at least 1.10, lower limit above 1.00, test accuracy not worse than that arm; CP misses the target in at most 10% of the seeds, rounded down | against at least one: upper limit below 1.10, and that arm misses the target in at most 10% of the seeds, rounded down |
| **2. Speed:** seconds to target, rival / CP | ratio at least 1.10 against the fastest of OR, DP, LS; lower limit above 1.00 against each; test accuracy not worse than OR; CP misses the target in at most 2 of the 20 runs | upper limit below 1.10 against at least one of them, and that rival misses the target in at most 2 of the 20 runs; or test accuracy **shown to be worse** than OR's by more than 0.3 points (lower limit of the gap above 0.3) |

**Every outcome gets one word; the first line that fits decides.**

*Grouping*
1. Stopped before its end (cap, owner, or no access) -> "stopped, not finished"; counts as UNCLEAR.
2. A check still fails after two repairs, or the parallel run disagrees with the groups in turn after two repairs, or no version's coupling is measured well enough (Stage 1c), or no lower target exists (step 9.6) -> UNCLEAR.
3. WORKS rule -> WORKS.
4. FAILS rule, and in the final CP runs the halves agreed (Stage 1c rule, mean over seeds) at every measurement **due** before the target, **and none was left out under Stage 1c** -> FAILS.
5. Anything else -> UNCLEAR.

*Speed*
1. CP misses T in every version (step 9.6) -> no race. FAILS, "did not reach the target within the budget", if the halves agreed at every measurement due in those runs and none was left out; else UNCLEAR, "did not reach the target, and the coupling was not measured well enough".
2. Grouping is not WORKS -> "not tested".
3. Stopped before its end -> "stopped, not finished". No node with 4 free GPUs within 14 days of the end of tuning, disagreement after two repairs, or drift above 5% twice -> UNCLEAR.
4. WORKS rule -> WORKS.
5. FAILS rule -> FAILS.
6. Anything else, including accuracy *not shown to be equal* -> UNCLEAR.

*The one word:* "stopped, not finished" if either question was stopped; else FAILS if either is FAILS; else UNCLEAR if either is UNCLEAR; else WORKS. "Not tested" is passed over. **Both words are always printed beside it**, so that "grouping WORKS, speed FAILS" is never hidden behind one FAILS.

**Sentences fixed now**
- WORKS, both: "On this small network, groups by coupling trained faster than random groups and faster than the best ordinary way on the same 4 GPUs, at equal accuracy." If layer groups needed less work than coupling groups, add: "Groups by layer did better still, so coupling was not the best choice of groups here."
- Grouping FAILS: "This version of coupling groups did not beat random groups by a useful amount with this network on Fashion-MNIST. It does not show that the idea is wrong elsewhere." Add what applies:
  - mechanism ABSENT or clumpiness below 1.1, **and only if the halves agreed**: "The coupling found here was too even for any grouping to matter."
  - mechanism PRESENT: "The groups did disturb each other less, but this did not save compute."
  - ratio without the measuring cost meets the WORKS rule: "Coupling groups did save training work, but measuring the coupling used it up."
  - another version had a ratio of at least 1.10 on the development seeds: name it and its number, "not tested on new seeds".
  - the planted net showed a gain: its size.
- Halves did not agree: "We could not measure the coupling well enough." Never "too even".
- A version dropped under Stage 1c: "Version ... was not tested, because its coupling could not be measured." V1 (the owner's wording) and V2 share one measure and would drop out together.
- Grouping WORKS, speed FAILS: "Coupling groups were better than random groups, but not a faster way to train than ordinary parallel training." If the clock shows that coupling and grouping code alone made the difference, say so.
- UNCLEAR: "The test could not decide, because ..."
- **Leaders** (no mark, reported): the ratio CP0 / CP and R0 / R1 with limits. If CP beats random only with leaders off, say that the leaders repaired the random groups.
- **Better accuracy** is never claimed from this test, whatever the numbers. A lead over OR is "a hint that needs its own test".

## 13. GPU hours, stop rules, cluster

No probe has been run. Time per run 2.5 minutes = 3 x a calculated 50 seconds, from an assumed 5 trillion multiply-adds per second and 0.5 ms fixed cost per step.

| Stage | Runs | GPU hours |
|---|---:|---:|
| 0 Code checks, 5 timed runs | - | 0.5 |
| 1 Planted 1.7, mechanism 1.5, coupling check 0.3 | 91 short runs, about 1,100 single rounds | 3.5 |
| 2 Target, budget, tuning | 274 + 40 reserve | 13.1 |
| 3 Clock check, 4 GPUs for 30 minutes | - | 2.0 |
| 4 Final seeds, with R1b | 9 arms x 20 = 180 | 7.5 |
| **Sum if grouping does not work** | | **about 27** |
| 4 Race settings, only if the work part of WORKS is met | at most 4 arms x 20 = 80 | 3.3 |
| 5 Race on 4 GPUs, only if grouping WORKS | 20 seeds x 5 arms, at most 36 seconds each with start-up | 4.0 |
| **Sum if grouping works** | | **about 34** |
| Possible extra: 40 seeds for CP, R1, R1b, R2, OR | 100 | 4.2 |
| **Worst case / hard cap** | | **38 / 40** |

The cap is tight: about 5% above the worst case.

**Stop rules.** (a) A check fails after two repairs, or no version's coupling can be measured well enough. (b) Grouping is not WORKS: nothing more runs, tell the owner. (c) 40 GPU hours are used: stop, "stopped, not finished". (d) The timed runs of Stage 0 are slower than 2.5 minutes, or a later projection passes the cap: pause and ask. (e) No extra seeds, versions, data sets or settings beyond this file without the owner. (f) **After Stage 1 (about 4 GPU hours) the lead reports to the owner** in plain words: checks passed or not, what perfect groups can save, whether the mechanism is PRESENT, ABSENT or not resolved, the measured time per run and the new estimate of the hours. Stage 2 then starts unless the owner says otherwise, or a rule above asks first.

**Cluster (read-only look, 2026-12-23).** Nodes with 3 to 8 GPUs (A4500, 4500 Ada, 5000 Blackwell, A100, A4000, A5000, A6000). At that moment no node had 4 free GPUs (at most 3), so Stages 3 and 5 may wait; waiting is fine. The account may hold 8 GPUs, 768 GB and **one node at a time over all its jobs**, so an X11 job on another node would block the main test. Rules:
- Submit only when the main test has no job running, waiting or planned within the next hour. Cancel X11 at once when the main test needs the node.
- One GPU per job, at most two jobs at a time; four GPUs only in Stages 3 and 5; every job at most 1 hour and able to resume.
- Software: the campaign's existing environment on the cluster (torch 2.11 according to S); no new installs. The code gets its own folder and is committed before Stage 1.
- The shared Python environment named in the project rules is missing on the Mac today, so plots and scoring run on the cluster unless it comes back.
- All timing on one GPU type. Slurm only, thread caps as in `HANDOFF.md`, no login name in any file.

## 14. What is reported

For every method: **final test accuracy** (mean, spread, all seeds), **wall-clock seconds, total GPU time (busy and idle), bytes between GPUs**; also work to target, updates to target, runs that missed, coupling and grouping cost (work and seconds), clumpiness, agreement of halves, dead units per group, leader factors alpha over time.
- **Measured on 4 real GPUs:** seconds, GPU time, bytes (Stages 3 and 5).
- **Simulated on one GPU, groups in turn:** work to target, accuracy (Stages 1, 2, 4). Same mathematics, checked in Stages 0 and 3; its time is never given as a speed.
- **Calculated:** slower links. Always labelled.
- Files: configs, code digest, seeds, split lists, per-run CSV, JSONL events, all failed runs. Negative results stay.

## 15. After each outcome

- **WORKS twice:** report. Proposal to the owner: a small convolutional or transformer net on a second data set, where each weight is used many times per image and data-parallel training is strong (a win over data-parallel here does not carry over). No depth model without the owner's yes.
- **Grouping WORKS, speed not:** report both words; the owner decides.
- **Grouping FAILS or UNCLEAR:** stop all runs, tell the owner which part broke (no clumps, coupling not measurable, groups disturb each other anyway, leaders hide it, cost). The direction stays open **on paper**. Untried, in the order I would try them:
  1. *Leaders inside the local training.* While a GPU trains its own group it may also move every other group along one direction, one number per group (the "forget-me-not" term of Ferris and Mangasarian 1994). Solodov 1997 calls this term the key to that method's success. Our versions leave it out; it aims at the exact weakness of frozen groups.
  2. Local goals that assume the other groups do the same job (as in CoCoA+).
  3. Overlapping groups; 2 or 8 groups; group batch sizes other than 512; convolutional nets; a member as leader; an accept-or-reject test for each merge; more levels.

## 16. Weak points I know of

1. The spread of 0.15 to 0.25, the time per run and the speeds are guesses. Stages 0, 2 and 3 replace them.
2. Exactly 392 units per layer in every group makes the arms equal but forbids coupling groups that follow layers. LY covers only the extreme case.
3. Reusing a pool 4 times and the stored activations may hurt at H = 128, in CP and random alike.
4. The leader step may repair random groups. CP0 and R0 are there to show it, but they carry no mark.
5. The version is picked by the coupling arm's result on development seeds. New final seeds, equal tuning and R1b are there to make that fair.
6. **Known handicaps of the groups:** their batch size is fixed at 512 while the rivals tune theirs; in the race CP has 4 candidate settings, the rivals 6; up to the target the coupling may be measured two or three times, about 40 to 60 u (calc), which is 4 to 6% of the work if the target takes 1,000 u (assumed). After the repair step of Stage 1c it would be 140 to 210 u, enough to eat a 10% gain alone; hence the extra ratio without that cost.
7. The random first map is unusual. It is there to make four equal layers.
8. The limits in Stage 1c (0.1 and 0.8) are judgement.
9. A 10-class net with 4 dense layers does not settle deep, convolutional or depth models.
