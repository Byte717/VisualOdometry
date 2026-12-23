# X11 design from the theory side: do coupling groups plus leaders reduce interference, and does it carry over?

Status: DRAFT plan, 2026-12-23. Nothing was run, timed, trained or downloaded. Numbers marked (calc) are my arithmetic from the formulas here. Prior work: the three `prior_*.md` files. [S] = I opened the paper or its abstract page.

## 1. What the theory says (quadratic loss, error e = theta - theta*, K groups, D = the diagonal blocks of H)

**1a. One cycle.** All groups solve alone from the same start, the changes are added with factor w: e <- (I - w D^-1 H) e. The eigenvalues mu of D^-1 H lie between 0 and K. mu = 1 means no interference. mu near K means all K groups do the same job (adding overshoots K times). mu near 0 means a slow direction was cut apart. Adding (w = 1) is stable only if mu_max < 2; w = 1/K is always safe but slow. The same number is known as the "difficulty of the partition" in CoCoA+ (Ma, Smith, Jaggi, Jordan, Richtarik, Takac 2015, arxiv.org/abs/1502.03508 [S]; convex problems, not in the readers' lists).

**1b. When coupling groups beat random.** Take K true clusters of m units, coupling a inside, b < a between, H_ii = 1. Compare the true clusters with groups that split every cluster evenly. The condition number, and so (for slow cases) the number of cycles, is smaller by exactly **1 + m(a-b)/(1-a)**. Example K=4, m=16, a=0.6, b=0.1 (calc):
| Groups | mu range | plain adding | best damping: error left per cycle | cycles to cut the error 100 times |
|---|---|---|---:|---:|
| clusters kept together | 0.84 to 1.48 | stable | 0.28 | 4 |
| clusters split evenly | 0.10 to 3.70 | diverges | 0.95 | 86 |
- If a = b (even coupling) the factor is 1: no grouping can win. This is the no-structure control. The split case has condition number 37, the same as plain gradient descent on H: bad groups waste all local work. Real random groups are not split perfectly, so the true gap is smaller than in the table.

**1c. Three reasons why it can vanish in a network.**
1. *One local step:* with the same batch, one step of SGD or momentum in every group, added, IS ordinary training, for any grouping. The first difference is, for plain SGD, h(h-1)/2 * lr^2 * (H-D)g, so it needs many local steps h.
2. *Very many local steps:* a network has spare weights, so each group alone can remove the same errors. Then all output changes are equal and every grouping is equally bad. **So a gap can only show at middle h.** Stage 1 scans h.
3. *Steep directions spread over all units:* no grouping can keep them inside one group. Groups help only against steep directions that sit in few units.

**1d. When leaders help.** Let u_k(x) be the change of the network's outputs caused by group k alone, r the mean cosine between the u_k (in the curvature norm), x = (K-1) r. If each group stops at its own best point and the groups are alike, then compared with the sum of the gains alone:
**adding keeps 1 - x; one shared leader solve keeps 1/(1+x); the leader's profit is x^2/(1+x).**
| r (K=4, calc) | 0 | 0.1 | 0.2 | 0.33 | 0.6 | 1 |
|---|---:|---:|---:|---:|---:|---:|
| plain adding | 1.00 | 0.70 | 0.40 | 0.00 | -0.80 | -2.00 |
| leaders | 1.00 | 0.77 | 0.63 | 0.50 | 0.36 | 0.25 |
| averaging (1/K) | 0.44 | 0.42 | 0.40 | 0.38 | 0.33 | 0.25 |
- Leaders repair bad groups in part, so they can **hide** the grouping effect. Hence leader on and leader off.
- Leaders can only fix what lies along the K group moves. With good groups the leftover interference is of that kind; with split clusters most of it is not (K(K-1) slow directions, K leaders). So theory predicts that coupling groups and leaders **help each other**. The planted test must show this.
- *One number per group is not enough.* Steep directions shared by all groups want 1/K, slow ones want 1. One number then allows at most 2/K of the slow progress. Repair: two leader directions per group, the early quarter of its move (steep part settles first) and the rest. That can keep about 0.81 of the slow progress at K=4 (calc, ideal case).
- *Noise.* A leader number fitted on M examples has error about 1/sqrt(M*A), A = its curvature. With A = 0.004 (assumed) and M = 512 this is 0.7, useless; pooled over 5,000 examples 0.2. So the leader statistics must be pooled over cycles. With the leader's 14% cost, leaders beat plain adding only if r is above about 0.18 (calc). Fitting step sizes on a short view also tends to shrink them too much (Wu, Ren, Liao, Grosse 2018, arxiv.org/abs/1803.02021 [S, abstract]).
**1e. Correction to the lead's formula.** -H_ij/H_jj is right for single weights. For a unit with many weights, use the coupling **along the way the unit really moves**: Delta_i^T H_ij Delta_j. It is what enters the interference (the loss of the sum minus the sum of the losses is exactly the sum of these terms over pairs in different groups), and it costs one pass for all pairs (section 3, step 1).

## 2. The speed ledger: where a speedup can come from at all

Network of section 4, K = 4, same batch b per GPU; cost in full passes per example, counted in multiply-adds (calc).
| Way | Cost per example per GPU | Noise variance of a step | Received per GPU | Best speedup against one GPU at batch b |
|---|---:|---:|---|---|
| Ordinary, 1 GPU | 1 | 1 | 0 | 1 |
| Data-parallel | 1 | 1/4 | 23.8 MB **every step** | up to 4 where noise is the limit, 1 where curvature is |
| Local SGD | 1 | 1/4 after averaging | 23.8 MB per h steps | the same |
| Groups, rest frozen but computed | 0.73 (0.83 with leaders) | **1** | 11.9 MB per h steps | **1.2 (1.4 without leaders), never more**; 3.3 times the GPU time |
| Groups, frozen signals stored, each example used 4 times | 0.36 (0.46 with leaders) | 1 or more | 11.9 MB per h steps | 2.2 where curvature is the limit; 1.8 times the GPU time |
- With no interference at all, group training only *equals* ordinary training step for step. Its speed can only come from cheaper steps. With the plain form a real speed win is therefore excluded on paper. **Only the stored form has a route**, and only where bigger batches no longer help (McCandlish and others 2018, arxiv.org/abs/1812.06162 [S, abstract]: the gradient noise scale predicts the largest useful batch). Stage 1 measures it.
- The stored form drops the paths active -> frozen -> active. That error is coupling across groups, so good groups should matter most there. This is the best chance of the owner's idea.
- An MLP uses each weight only once per example, so data-parallel is slowed by traffic. Beating data-parallel alone proves nothing here; **local SGD is the rival that counts.**

## 3. The method, exact steps

Units: the hidden neurons (incoming weights and bias; last hidden layer also its outgoing weights). K = 4. SGD with momentum 0.9, cosine learning rate lr. The 10 output biases move only in the warm-up.
0. **Warm-up**, 5% of the budget, data-parallel, the same for all group arms.
1. **Coupling** (at 5%, 15%, ..., 85% of the budget, 9 times). 4,096 training images, labels drawn from the model's own predictions (gives the true Fisher, not the "empirical" one). For unit i with last move Delta_i: S[x,i] = delta_i(x) * (a(x) . Delta_i), the pull of the unit's move on example x (delta_i = backward signal at its input, a = its inputs; add the outgoing part in the last layer). One matrix, 1.0 pass per image. c_ij = S_i.S_j / (|S_i||S_j|).
2. **Groups.** Affinity c_ij^2 (sign dropped: units that cancel each other also belong together). Top 16 eigenvectors of the scaled affinity, balanced k-means with exactly 256 units per layer in each group, then at most 5 rounds of pair swaps. Momentum of moved units is sent and counted.
3. **Local phase.** GPU k starts from the shared theta, takes h steps on its own batches of b = 64, changes only its units: v <- 0.9 v + grad_k, theta_k <- theta_k - lr v. Keep the early move E_k (first h/4 steps) and the late move F_k (rest).
4. **Leaders, trained together.** Shared batch of M = h*b/8 new training images. GPU k sends only output changes: u_k1 = f(theta+E_k) - f(theta), u_k2 = f(theta+E_k+F_k) - f(theta+E_k). With p = softmax f(theta), Lam = diag(p) - p p^T: A_jl = mean u_j^T Lam u_l, B_j = mean u_j^T (y - p). Pool A and B over about the last 5,000 images. Solve alpha = (A + rho I)^-1 (B + rho/K), rho = 0.05 * mean diagonal of A, clip to [0, 1.25].
5. **Pass down.** theta_k <- theta_k + alpha_k1 E_k + alpha_k2 F_k. Send, rebuild the full model, repeat from 3.
Leader off: the same with one fixed number w for all groups, tuned from {1/4, 1/2, 1}. No higher levels in this test (4 leaders need none).
**Fixed list of versions (three, no others):**
- **V1 plain** (the owner's wording): c as measured; one leader direction per group (its whole move).
- **V2 theory:** before grouping, remove from every S_i its part along the total move sum_i S_i, because any grouping's leaders can fix that part; two leader directions per group.
- **V3 fast:** V2, but the frozen neurons' activations and backward signals are computed once per phase and stored; each stored example is used 4 times. (Layer groups store only the input of their layer; their pass stays exact.)

## 4. Test bed, arms, compute

- **Fashion-MNIST**, github.com/zalandoresearch/fashion-mnist [S]: MIT licence; 26 MB, 29 KB, 4.3 MB, 5.1 KB; md5 sums on the page. Not found in our project folder on the cluster; a download of about 31 MB is needed after approval. Split of the 60,000: 50,000 training, 10,000 development (fixed list). The 10,000 test images are scored once, for all final models together.
- **Network:** 784 - 4 x 1,024 ReLU - 10. 3.96 M weights, 15.9 MB. By layer = one hidden layer per GPU, so every group has 1,024 units in all arms.
- **Group arms (same leader step):** coupling; random, redrawn when coupling regroups; random, redrawn every cycle; by layer. Random groups have the same 256 units per layer. **Rivals:** ordinary training (1 GPU); data-parallel (the batch of ordinary training split over 4 GPUs: same mathematics, so only its clock is measured); local SGD. **Controls:** coupling and random with leaders off.
- **Same total compute** = the same number P of full-pass equivalents summed over all GPUs (1 = 11.07 M multiply-adds). Warm-up, coupling, leaders and repeated uses are charged; random does not pay for coupling and gets those passes as training. Layer groups are charged their true cost (0.59 on average, 0.72 for the slowest GPU). Grouping time on the CPU goes into the clock.
- **P** = the smallest of 5, 10, 20, 40 epochs at which tuned ordinary training is within 0.3 points of its 40-epoch accuracy on development seeds, fixed before any group arm runs. More slack would hide differences.
- **Tuning, the same for each arm:** 18 settings on 1 development seed, the best 4 on 3 more (30 runs). Coupling, random, layer: 3 versions x 3 learning rates x h in {16, 64}. Ordinary: 6 rates x 3 batch sizes. Local SGD: 3 rates x 2 h x 3 batches. Leaders off: 3 w x 3 rates x 2 h.
- **One version goes on:** the one with the best development accuracy of the coupling arm. All group arms use it, each with its own best rate and h. If random did better in another version than coupling in its best, that random arm is added and must be beaten too.

## 5. Stages and controls

**Stage 0: is the code right?** (If it fails, repair the code; this says nothing about the idea.)
- h = 1, same batch, plain adding: equal to ordinary training, relative error under 1e-5, for every grouping.
- Planted quadratic of 1b: the measured rates match the formulas. Even coupling (a = b): the same spectrum for all groupings.
- **Planted network:** four separate small networks hidden in one by shuffling neurons, each with its own image quarter and its own 10 outputs. Coupling across is exactly 0. The method must find at least 95% of the units' true groups, equal ordinary training with plain adding, and beat random groups.
- Pure noise in place of S: groups found on one half of the images must show no extra coupling on the other half.

**Stage 1: does the mechanism exist here?** 5 development seeds, ordinary training stopped at 5, 25, 50 and 90% of P. One phase from each point, same batches for all, h in {4, 16, 64, 256}; coupling V1 and V2, random (10 draws), layer, and **anti-coupling** (groups that split the strongest pairs). Gains are measured on development images.
- Main number: **retained progress e = gain of all groups together after the leader step / gain of ordinary training with the same h steps.** Also: gain together against the sum of the gains alone; r; the same for adding, averaging, one or two leader directions; exact against stored form.
- Structure: share of c^2 inside the groups, found on one image half and counted on the other; how much is left 10% of the budget later; overlap with layers; agreement of c with exact Hessian products for 64 units; the gradient noise scale.
- PRESENT: e(coupling) - e(random) is at least 0.05 at the best h for random, lower 95% limit above 0 (paired over seeds), and the order is anti < random < coupling. ABSENT: upper limit below 0.05. Else not resolved. Stages 2 and 3 run in every case. They are cheap, and a wrong reading here must not end the idea. The forecast from Stage 1 is written down before Stage 3.

**Stage 2** is the budget P and the tuning of section 4. **Stage 3: final.** 20 fresh seeds, the same start weights and seed for all arms (paired). If the spread of paired differences on development seeds is above 0.25 points, take n = (2.6 * spread / 0.15)^2 seeds, at most 40, fixed before the first final run. All learning runs are simulated on one GPU (groups one after another; same mathematics).
**Stage 4: clock.** Four equal GPUs on one node, 3 repeats, arms mixed in one job: ordinary (1 GPU), data-parallel, local SGD, coupling, random, layer. Measured: clock, GPU time, bytes. The weights must match the simulation.

## 6. Marks (fixed now; one-sided 95% limits from paired t tests over seeds)

With 20 seeds and spread 0.25 points (assumed; unknown until Stage 2) the limit is +-0.10 (calc). A true gap of 0.15 is told apart from 0 in 80% of cases but earns WORKS only in half; a true gap of 0.20 earns it in 81%. 0.15 points are 15 of the 10,000 test images.
**A. Grouping.** d = test accuracy of coupling minus random, for **both** kinds of random groups.
- **WORKS:** d is at least 0.15 points and its lower limit is above 0, against both. (With no true gap this happens in 0.4% of cases, with 0.25 in 96%; for one random arm, calc.)
- **FAILS:** against at least one kind of random groups the upper limit of d is below 0.15 points.
- **UNCLEAR:** anything else. No extra seeds without the owner.
- Words for FAILS: "This version of coupling groups did not beat random groups by a useful amount with this network on Fashion-MNIST. It does not show that the idea is wrong elsewhere." If Stage 1 said ABSENT, add: "The coupling found here was too even for any grouping to matter." If PRESENT: "Groups reduced interference, but this did not reach the final accuracy."
**B. Leaders.** The same rule for coupling with leaders on minus off. If both coupling arms beat random but leaders add nothing, say: groups work, leaders do not.
**C. Speed.** Equal accuracy = upper limit of (rival minus coupling) below 0.3 points. FASTER THAN ONE GPU: equal to ordinary training and less clock time. **FASTER PARALLEL TRAINING: equal to local SGD and data-parallel too, and at least 10% less clock time than the faster of them.** Only the second meets the owner's first goal. A alone does not.
**D. Better accuracy** is not claimed from this test, whatever the numbers. A lead over ordinary training is called a hint that needs its own test.

## 7. GPU hours (no probe was run)

One run is about 1 M full passes = 22 T operations, seconds of arithmetic. Small steps are ruled by fixed overhead: about 17,000 to 31,000 simulated group steps at an assumed 2 ms, plus scoring, gives about 1 minute. I assume 2.5 minutes.
| Stage | Runs | GPU hours |
|---|---|---:|
| 0 code checks | short | 0.5 |
| 1 mechanism | about 2,000 phases, seconds each | 1.5 |
| 2 budget P and tuning | 8 arms x 30, plus 20 | 11 |
| 3 final | 8 arms x 20 seeds (13 h if 40 seeds) | 7 |
| 4 clock | 4 GPUs, 45 minutes | 3 |
| **Sum** | | **23** |
**Hard cap 30 GPU hours.** At the cap the work stops and is reported as "stopped, not finished". If 5 timed runs in Stage 0 show that the sum will pass the cap, stop and ask first.
**Cluster (read-only look, 2026-12-23 afternoon):** the account may hold 8 GPUs on **one node** at a time. An X11 job on another node would therefore block the main test. So: X11 is submitted only when the main test has no job running or waiting, jobs last at most 30 minutes, one GPU (Stage 4: four), and they are cancelled when the main test needs the node. No node had 4 free GPUs at that moment, so Stage 4 may wait.

## 8. After the result

- **A WORKS, C faster parallel training:** report. Next proposal: a small convolutional network on a second dataset. Depth models only with the owner's approval.
- **A WORKS, C not:** "coupling groups are better than random groups, but not a faster way to train than local SGD." The owner decides.
- **A FAILS or UNCLEAR:** stop, tell the owner. The direction stays open on paper. Not tried here, in the order I would try them: careful local goals as in CoCoA+ (each group assumes the others do the same job); overlapping groups; block coupling instead of coupling along the move; a member as leader; K = 2 or 8; Adam; convolutional networks; more levels.
- **My forecast (judgement, not a result):** A WORKS about 1 in 5; faster than local SGD about 1 in 20. Reasons: steep directions are often spread over all units, random groups are a strong rival, and group steps have 4 times the noise variance of local SGD.
