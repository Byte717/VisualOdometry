# X11 design from the speed side: can coupled groups train faster on several GPUs?

Date 2026-12-23. A proposal, not a result. Nothing was trained, timed or downloaded. All times below are **calculated from assumed speeds**.

## 1. Short answer
- **With the rest frozen but fully computed, the idea cannot be a real speed-up.** Each GPU still does 73% of a normal step with 4 groups, so the ceiling is 1.38 times one GPU (1.57 with endless GPUs). Four GPUs sharing the data have a ceiling of 4.
- **It needs a cheaper local step.** Each GPU stores what the other groups put out once per round, then computes only its own neurons. That costs 20% of a normal step. I call it the **cut** step (section 3).
- **The rival to beat is local SGD** (every GPU trains the whole net on its own data, then they average). At equal gradient noise it costs 25% of a normal step per GPU; the cut step costs 31 to 41% once its preparation and the leader step are counted. So the groups must reach the target in **about 20 to 40% fewer updates** than local SGD (9 to 23% if my assumed fixed cost per step is right). That can only happen if averaging loses a lot in long rounds while coupled groups hardly disturb each other. This is the one place where the idea could win.
- **My guess of the odds** (a judgement, not a measurement): coupling beats random about 1 in 4; a real speed win over local SGD as well, below 1 in 10.

## 2. Test bed
- **Data:** Fashion-MNIST, MIT licence, 60,000 training and 10,000 test images of 28x28, 10 classes; four files, 26 MB + 29 KB + 4.3 MB + 5.1 KB, MD5 sums listed at github.com/zalandoresearch/fashion-mnist [S]. I found no copy in our folders or the shared folder on the cluster (search limited in depth and time). The 30 MB download needs the owner's yes with the plan.
- **Split,** fixed by one seed, balanced by class: 50,000 train, 5,000 dev-A (tuning and choices), 5,000 dev-B (time to target on final seeds). The 10,000 test images are scored once, at the end.
- **Net:** a fixed random map 784 -> 1568 (not trained), four trained ReLU layers 1568 x 1568, then 10 outputs. 9.86 M weights (39.4 MB). Four equal layers make layer groups exactly as big as the others. No batch or layer norm: it would tie units together and break the cut step.
- **Unit** = one hidden neuron with its incoming weights and bias (last layer: also its outgoing weights). 6,272 units. **G = 4 groups**, 392 neurons per layer in each coupling or random group, so work and bytes are the same.
- **Every arm** uses Adam, a constant learning rate after a short warm-up, and is scored on a running average of its weights. So plain averaging cannot pass as a leader effect.

## 3. The cycle
Start: 2% of the budget with local SGD, the same for all group arms. Then repeat rounds until the budget is spent.
1. **Coupling** (at 2%, 20% and 50% of the budget). Take S = 256 images, draw labels from the net's own predictions. For neuron i in layer l: K_i(x,x') = d_i(x) d_i(x') <a_(l-1)(x), a_(l-1)(x')>, x != x', where d_i is the loss gradient at the neuron's input and a_(l-1) the layer's input (incoming weights only). Then coupling^2(i,j) = <K_i, K_j> / (|K_i| |K_j|). This equals ||F_ij||^2 / (||F_ii|| ||F_jj||) for the Fisher blocks F, which match the Gauss-Newton curvature here. So each neuron is a point K_i, and closeness is coupling: the owner's space, literally.
2. **Groups:** spectral start on that matrix, then swaps of two neurons of one layer (at most 10 sweeps) to raise the coupling inside groups. Sizes stay equal.
3. **Local training,** GPU g, own data, H steps of batch B = 512, only group g changes:
   - *Exact step:* full forward pass, backward signal, weight gradients of g only.
   - *Cut step:* first one pass over a pool of H*B/4 images, storing activations a0, logits o0 and the constant r_l = sum over neurons j outside g in layer l+1 of W[j,g]^T d_j. Then 4 passes over the pool: own neurons see a0 of the others; logits = o0 + V_g (a_g - a0_g); loss = cross-entropy + sum_l <r_l, a_g,l - a0_g,l>. At the start of a round its gradient equals the full gradient exactly. This is multigrid's first-order (tau) correction (known, not new; for example arxiv.org/abs/2302.04077 [O]).
4. **Merge:** all-gather the changes D_g.
5. **Leaders:** group g's leader is the direction D_g. On 512 fresh images per GPU compute J_g = change of the logits along D_g, then solve (sum J^T C J + lambda I) s = -J^T e for all G leaders together (C = softmax curvature, e = p - y, lambda fixed on dev seeds), s clipped to [0, 1.5]. Only 20 numbers are sent.
6. **Pass down:** theta = theta0 + sum_g s_g D_g. All GPUs now hold the full model.

With H = 1 and plain gradient steps every grouping is ordinary training, so H must be at least 2. A second level (groups of groups) makes no sense with 4 groups; leave it out.

## 4. Cost on paper
u = work of one ordinary step at B = 512 = 2.75*B*P = 13.9 billion multiply-adds (forward 1, signal 3/4, weight gradients 1; the lowest layer needs no signal below it). Exact step = (1 + 3/4 + 1/G)/2.75. Cut step = (1/G + (3/4)/G^2 + 1/G)/2.75. Ring all-reduce sends 2(G-1)/G * 4P bytes per GPU, all-gather half of that.

| 4 GPUs, H = 32 | Work per GPU per update | Sent per GPU per update | Total GPU work per update |
|---|---:|---:|---:|
| Ordinary, one GPU | 1 u | 0 | 1 u |
| Data-parallel, 512 in total | 0.25 u | 59.1 MB | 1 u |
| Local SGD, 128 per GPU | 0.25 u | 1.85 MB | 1 u |
| Groups, exact step + leader | 0.78 u | 0.92 MB | 3.1 u |
| Groups, cut step + pool pass + leader | 0.41 u | 0.92 MB | 1.7 u |

- **Extra:** one coupling measurement = 92 u in total (23 u per GPU), three per run, about 3% of a run. Moving Adam's state when groups change: about 15 MB per GPU. Leader step 1.8 u per GPU per round.
- **Memory per GPU:** ordinary about 160 MB; groups about 150 MB plus a store of about 150 MB for 4,096 images. No limit here.
- **Total GPU time: the groups lose by design** (1.7 times ordinary per update). Only wall-clock time can win.

Milliseconds per update of every weight, **assuming** 5 trillion multiply-adds/s, 0.5 ms fixed cost per step, 10 GB/s between GPUs (none measured), H = 32:

| Samples behind each weight's update | One GPU | Data-parallel | Local SGD | Exact groups | Cut groups |
|---|---:|---:|---:|---:|---:|
| 128 | 1.19 | 6.6 | 0.86 | 1.29 | 1.05 |
| 512 | 3.28 | 7.2 | 1.38 | 2.80 | 1.79 (H = 64, 8 passes: 1.42 against 1.29) |
| 2048 | 11.6 | 9.2 | 3.46 | 8.86 | 4.77 |

What this says:
- **Beating one GPU or data-parallel here would prove little.** Data-parallel only pays when the total batch exceeds 8*speed/(2.75*link) = about 1,450 images, for this kind of net of any size, because each weight is used once per image. In a net that uses each weight r times per image (convolutions, transformers; the depth models) the limit is r times lower. A win over data-parallel here would therefore **not carry over**.
- **Below about 100 images per step the fixed cost dominates** and cheaper steps gain nothing. Batch 512 on a 1568-wide net is about 85% real work. A smaller net would hide any gain.
- **The window:** slow link, long rounds, number of updates (not noise) limits progress, coupling in clumps. A largest useful batch exists and grows during training (McCandlish and others 2018, arxiv.org/abs/1812.06162 [S, abstract]).

## 5. Arms
| Arm | Settings tuned on dev-A, 9 settings x 3 seeds each |
|---|---|
| Coupling groups; random groups (re-drawn whenever coupling is measured); layer groups | 3 learning rates x H in {8, 32, 128}, same cycle, same leader step |
| Ordinary, one GPU | 3 learning rates x batch {128, 512, 2048} |
| Data-parallel, 4 GPUs | 3 learning rates x total batch {512, 2048, 8192} |
| Local SGD, 4 GPUs, 128 per GPU, with outer momentum as in DiLoCo (arxiv.org/abs/2311.08105 [S, abstract]) | 3 learning rates x H in {8, 32, 128} |

- **Controls:** coupling and random without leaders (one fixed damping factor instead, tuned over 4 values); random re-drawn every round; worst case that splits the strongest pairs. The better random arm on dev seeds becomes *the* random arm.
- **Same total compute:** all counted multiply-adds on all GPUs, including coupling, grouping, pool passes, leaders and warm-up. Budget about 10,000 u per run (four times what ordinary training needs on dev seeds). Random and layer groups get the cost of the coupling measurement back as extra rounds. Scoring is on the same schedule for all and not counted.
- **Layer groups** use the same code. In the cut version a middle layer then only sees a linear loss, so it may do badly for that reason. Beating it proves little; random is the control that counts.
- **Three versions at most,** all tuned for coupling, random and layer: V1 exact step; V2 cut step; V3 cut step with two leaders per group (this round's and last round's change). One version, chosen on dev-A by coupling's work to target, goes to the final seeds.

## 6. Bad implementation or bad idea?
1. **Code checks:** cut gradient equals full gradient at the start of a round (error < 1e-5 in double precision); H = 1 without leaders equals ordinary training for all groupings; four groups run in turn on one GPU give the same numbers as on four GPUs.
2. **Planted groups, must win.** (a) Quadratic loss, 4 clusters of 16, coupling 0.6 inside and 0.02 outside. By hand: 2 cycles to cut the error 100 times with the right groups, about 58 with random ones at the best damping. (b) A net made of 4 small nets for 4 images side by side, weakly linked, neurons shuffled. Coupling must put at least 90% of the neurons in the right group and need at most 2/3 of random's work.
3. **No structure, must not win.** Equal coupling everywhere, and the real net with a shuffled coupling matrix: coupling / random within 0.95 to 1.05.
4. **Mechanism on the real net,** at 4 checkpoints of ordinary training: togetherness = (loss drop with all changes together) / (sum of drops of each group alone), for each grouping and H. 1 = no disturbance, below 0 = overshoot. Also clumpiness = share of squared coupling inside groups times 4 (random = 1), and whether coupling predicts the cross terms D_g^T H D_g' from exact Hessian products.
5. If check 1, 2 or 3 fails, repair at most twice. If it still fails, the word is UNCLEAR (our implementation), not FAILS.

## 7. Seeds and marks (fixed before the first run)
- **Target** = ordinary training's mean best dev-B accuracy on the 3 dev seeds minus 0.3 points. **Final seeds:** 10 new ones, paired (same start weights, data order and split). A run that misses the target counts with its full budget.
- **What can be seen:** the one-sided 95% half-width is 0.58 times the spread of the paired differences. If the log work ratio has a spread of 0.15 (a guess), a true 20% gain is seen about 19 times in 20, a true 10% gain only about half the time. If the dev seeds show more spread, use up to 16 seeds.
- **Equal accuracy:** the lower 95% bound of (method minus ordinary) on the test images is above -0.3 points. This speaks for these 10,000 images only.
- **Q1, does coupling matter?** Work to target, random / coupling. *Yes:* mean at least 1.10, lower bound above 1.00, equal accuracy. *No:* upper bound below 1.10. Otherwise open.
- **Q2, is it faster?** Measured seconds to target on 4 real GPUs, fastest rival / coupling (rival = one GPU, data-parallel or local SGD, chosen on dev seeds). Same rule.

| Word | When | Sentence for the owner |
|---|---|---|
| WORKS | Q1 yes and Q2 yes | "On this small network, groups by coupling trained faster than random groups and faster than the best ordinary way on the same 4 GPUs, at equal accuracy." |
| FAILS | Q1 no; or Q1 yes and Q2 no | "This version failed on this test bed: groups by coupling were not better than random groups" / "were better than random groups, but not faster than ordinary parallel training. This does not show that the idea fails everywhere." |
| UNCLEAR | anything else, a planted check failed, more than 2 of 10 coupling runs miss the target, or timing drifts over 5% | "The test could not decide, because ..." |

If clumpiness is below 1.1, add: "this network had hardly any groups to find". Higher accuracy is noted, never claimed; it would need its own plan and a second data set.

## 8. Measured and calculated
- **Measured on 4 real GPUs of one type in one node:** seconds to target, seconds per part of the cycle, busy and idle GPU time, bytes counted at every send. Arms run in turn inside one job; the one-GPU run is repeated at the start and end to show drift.
- **Run in turn on one GPU:** tuning, controls, work to target, final accuracy. The maths is the same as in parallel; its time is never given as a speed.
- **Calculated only, labelled so:** times for slower links (1 and 0.1 GB/s) from measured work and counted bytes. They do not count for the marks.

## 9. GPU hours (no probe was run; time per run = 3 times the calculated 50 seconds)
| Stage | Runs | GPU hours |
|---|---:|---:|
| 0 Code checks | - | 0.5 |
| 1 Planted problems | about 40 short | 1.5 |
| 2a Tuning, 3 versions x 3 groupings | 243 | 10.1 |
| 2b Tuning, 3 rivals | 81 | 3.4 |
| 2c Controls; 2d mechanism | 48; - | 2.0 + 1.0 |
| 3 Final seeds: 3 groupings, 3 rivals, 2 without leaders | 80 | 3.3 |
| 4a Short timing on 4 GPUs, always done | half an hour | 2.0 |
| 4b Race on 4 GPUs, only if Q1 is yes | 60 | 4.0 |
| **Sum / hard cap** | | **28 / 40** |

At 40 GPU hours the work stops, whatever is open. Stop points: after stage 1 if the planted checks fail; after stage 3 if Q1 is not yes (4a still runs so that real seconds can be reported). If no version of coupling beats random in 2a, stage 3 shrinks to coupling, random and ordinary (1.3 h).
**Cluster, looked at read-only:** nodes with 3 to 8 GPUs (A4500, 4500 Ada, 5000 Blackwell, A100, A4000, A5000, A6000), nearly all taken today. Our account may use 8 GPUs and 768 GB on **one node at a time over all jobs**. So a small X11 job on another node could block the main test. Rules: jobs of at most 1 hour, 1 GPU (4 only in stage 4), sent only when no main-test job is waiting or planned within that hour, cancelled at once if one appears.

## 10. What happens next
- **WORKS:** tell the owner. Next step to propose: a small convolutional or transformer net, where data-parallel training is strong. No depth model without the owner's yes.
- **FAILS or UNCLEAR:** stop, tell the owner which part broke (no clumps, groups disturb each other, leader adds nothing, or cost), keep the files. More seeds or another version only if the owner asks.

## 11. Main risks
1. The net has no clumps, so coupling equals random. 2. The leader step repairs random groups and hides the difference; hence the runs without leaders. 3. Reused pools and old activations hurt in long rounds. 4. Other people's jobs disturb timing. 5. The assumed speeds are wrong; stage 4a measures them. 6. Ten classes and dense layers say little about deep nets or depth. 7. I ran one search on the cut step and found only layer-wise relatives with stale gradients (for example arxiv.org/abs/1804.10574 [O]); no claim that it is new.
