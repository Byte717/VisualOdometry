# X11, later: real levels (width multigrid), one way to build the owner's idea after the first test

2026-12-23. A design only: nothing was run, timed, trained or downloaded. (calc) = arithmetic with X11's assumed speeds (5 trillion multiply-adds/s, 0.5 ms fixed cost per step, 10 GB/s between GPUs); u = one ordinary step of 512 images on the X11 net = 13.9 billion multiply-adds. Papers are cited by number, list in section 6.

## Answer
- **Build.** A narrow copy of the network: each of its neurons stands for a group of 4 neurons of one layer of the big one (1,568 -> 392 per layer). Train the narrow copy, add its change to the big network, give the big network only 4 ordinary steps ("smoothing"), repeat. These V-cycles run all through training, not only at the start.
- **Why time can be saved where X11 cannot.** The narrow copy is a real smaller network (1.08 M trained weights against 9.86 M; one step 0.097 u, calc), not the big network with three quarters frozen but still computed (X11's ceiling: 1.38 times one GPU).
- **One GPU.** A cycle (4 big steps, 32 narrow steps, joining) costs 7.6 u and the time of 12.3 big steps (calc). Let e = what one narrow step is worth in big steps; only measurement can tell. Work is saved if e > 0.11, seconds if e > 0.26 (0.15 if the fixed cost per step were 0.1 ms).
- **Four GPUs, plainly: on the X11 network this design cannot beat local SGD unless e > 0.62** (calc). The narrow copy is too small to use four GPUs; its steps are mostly fixed cost. Seconds can only be won on a net whose narrow copy still fills a GPU (big step at least 7.4 times the X11 step, calc).
- **Kill test, about 0.5 GPU hours (cap 1):** measure e from checkpoints of ordinary training. The design is dead if e < 0.11 at 20% and at 50% of training; its coupling part is dead if coupling groups reach less than 1.1 times the e of random groups.
- **Odds (judgement):** at least 10% less work than the better of ordinary training and "start small, grow once": 1 in 6. Coupling groups at least 10% better than random groups: 1 in 6 (in [3] the choice of merged neurons hardly mattered). Faster than local SGD on 4 GPUs on the X11 bed: below 1 in 20. "Grow once" alone beating ordinary training in work is likely (about 1 in 2), but that is published [3, 4], not the owner's idea.
- **Nothing in the cycle is new** ([1] already runs width V-cycles with a correction term and regrouping). What would be new: groups by coupling against random groups, and repeated cycles raced against "grow once", in work and seconds.

## 1. What a group is, how it is found, what it costs
- Group = 4 neurons of the same hidden layer; it becomes one neuron of the narrow net (a narrow neuron must sit in one layer). A third level (392 -> 98) is allowed but saves no seconds on this bed: both narrow levels are bound by fixed cost (calc).
- Found per layer by pairing twice, as in aggregation multigrid: pair each neuron with its most strongly coupled free partner, then pair the pairs. Coupling = X11's block coupling q_ij (SPEC 5.2), same-layer pairs only. Cost: at most X11's 16 to 19 u per measurement; 4 measurements per run, at most 76 u = 3% of an ordinary run of about 2,500 u (assumed from X11's budget note). Groups change only at those 4 points.
- Controls with the same matching: random groups (free) and similar-weight groups as in [1] (cosine of incoming row plus outgoing column, 1.95 u, calc).

## 2. What is held still, and how the frozen part is reused
- While the narrow net trains, the whole big network is held still. What the narrow net cannot see, how each neuron differs from its group (d = theta - P R theta), is kept exactly and comes back at the join. Nothing of the big network is computed in that phase: that is where the time is saved.
- Reused for free: the big network's last smoothing gradient (for the coherence term below); the narrow net's Adam state, kept from cycle to cycle while the groups stay the same; the big network's Adam state.

## 3. Joining, and repairing errors made apart
- Down (R): narrow weight from group b to group a = mean over receivers i in a of the sum over senders j in b of W[i,j]; biases averaged; output weights summed over senders. Up (P): a narrow change dZ[a,b] is added to every W[i,j] with i in a, j in b, divided by 4. Then R P = identity, and when the 4 members are identical the narrow net computes exactly what the big one computes (checked by hand).
- Coherence term (MG/OPT [5]): the narrow net minimises L_c(z) - gamma <tau, z>, tau = grad L_c(z0) - P^T grad L_f(theta). With gamma = 1 its first gradient equals the big gradient restricted to group moves: the narrow net starts out going where the big one wants to go. With mini-batches [1] needed gamma = 0.125 to stay stable: 0.125 in the kill test, tuned on {0, 0.125, 1} in the full test.
- Join: theta <- theta + alpha P (z - z0); alpha in {0, 1} chosen on 512 fresh images (one extra forward pass, 0.36 u, counted). In the 4-GPU additive form alpha comes from X11's leader solve. Then 4 ordinary steps repair what the narrow net cannot see (differences inside groups).
- A third level does the same one level down, inside the narrow phase.

## 4. Arithmetic (calc; X11 net; assumed speeds)
| e = worth of one narrow step in big steps | work saved, 1 GPU | seconds saved, 1 GPU | seconds saved against local SGD, 4 GPUs |
|---|---:|---:|---:|
| 1.0 (as good as a big step) | 79% | 66% | 34% |
| 0.5 | 62% | 38% | -19% (loses) |
| 0.25 | 37% | -3% | -98% |
| 0.10 | -5% | -71% | worse |
- Worked number: ordinary training needs about 2,500 u (assumed). At e = 0.5 a cycle is worth 4 + 32 x 0.5 = 20 big steps for 7.56 u: 125 cycles, 945 u (62% less work), 5.0 s against 8.2 s on one GPU.
- 4 GPUs: big steps as local SGD (128 images per GPU), the big net averaged at every join (59 MB per GPU, 5.9 ms), the narrow net as local SGD too. A cycle takes 32.8 ms = 23.8 updates of the rival (X11's 1.38 ms each); the narrow phase is 65% of it and does not shrink with more GPUs. Total GPU time = 4 x wall-clock, idle time included.

## 5. Where it would show first, and why there
- First in counted work on one GPU, on the X11 bed (Fashion-MNIST, fixed random map, 4 x 1,568 ReLU, Adam). No norm layers, so merging and splitting are exact for identical members; X11's tuned baselines and checkpoints can be reused; same 31 MB data, no new download (the owner's yes for this new use is still needed).
- Precondition: the narrow net alone (392 wide) must miss the target (ordinary minus 0.3 points). If it reaches it, the bed is void for this design: just train the small net.
- Seconds: only where the narrow copy still fills a GPU. Second stage: CIFAR-10 with a small vision transformer or MLP-Mixer, only the hidden MLP widths coarsened (needs the owner's yes for a 163 MB download).

## 6. Nearest published work (first sources) and what is truly different
- [1] Multilevel-in-layer (in-width) training for DNN regression, 2022, arxiv.org/abs/2211.06515 (HTML text opened): repeated V-cycles in width; neurons paired by heavy-edge matching on the cosine of weight rows, pairs averaged; a damped stochastic tau term (gamma = 0.125); pairs redone every 10 to 50 cycles; PDE regression, counted in work units against SGD only; claims better generalisation, not speed; no random-pair control. **Nearest: it already is real levels in width.**
- [2] Multilevel Levenberg-Marquardt for PDE networks, 2019, arxiv.org/abs/1904.04685: coarse neurons chosen by algebraic multigrid on the J^T J neuron matrix (coupling); one hidden layer, full batch.
- [3] A multi-level framework for accelerating training transformer models, ICLR 2024, arxiv.org/abs/2404.07999 (HTML text opened): merges neuron i with neuron i+6, not by similarity; one V-cycle only (down, train small for half the big model's steps, up, blend); about 20% less compute for BERT/GPT base, up to 51.6% for BERT-Large. **The choice of which neurons to merge changed the saving by under 0.3%.**
- [4] Grow once: Net2Net, arxiv.org/abs/1511.05641; LiGO, arxiv.org/abs/2303.00980 (44.7% fewer FLOPs for BERT-Base).
- [5] MG/OPT, the multigrid approach to discretised optimisation, Optimization Methods and Software 14, 2000: the tau term.
- [6] Warning, arxiv.org/abs/2603.04827 (2026, HTML text opened): spline networks gain a lot from levels, but their ordinary-network (multichannel ReLU) form showed "effectively zero improvement over just the coarse model". No test there on a plain MLP.
- **Different here:** (a) groups by measured coupling, against random and cosine groups (no random control in [1]); (b) repeated V-cycles [1] raced against "grow once" [3, 4] as a required control, so the value of going down again is measured by itself; (c) classification with Adam, work and seconds on 1 and 4 GPUs against tuned Adam and local SGD. Nothing in the cycle itself is new ([1] has width V-cycles, tau and regrouping; [2] has coupling-chosen coarse neurons). A new combination and a missing comparison, not a new principle.

## 7. Smallest test that could kill it
- X11 bed, 3 seeds of ordinary Adam to the target, checkpoints at 5%, 20% and 50% of its work. From each, at equal counted work (300 u): ordinary steps; cycles with coupling groups; with random groups; with similar-weight groups (3 narrow learning rates each). Then 200 common ordinary steps. e = (ordinary steps needed to reach the same dev-A loss - 4 per cycle) / narrow steps.
- **Kills:** e < 0.11 at the 20% and the 50% checkpoints (median of 3 seeds): no work is saved after the start, only "grow once" is left, and it is published. e(coupling) < 1.1 x e(random): coupling adds nothing here. e < 0.26: no seconds on one GPU at these speeds.
- 61,500 u = 2.8 minutes of pure work (calc), times 10 for overheads: **0.5 GPU hours, cap 1.** If it passes: race to the target, 10 paired seeds, arms ordinary, narrow alone, grow once, V-cycles x 3 groupings, X11's 10% marks: about 4 GPU hours, cap 8 (estimate).

## 8. Ready whichever way X11 ends
- Grouping works, speed fails: coupling is real but masked groups cost too much. Keep coupling, remove the cost with a real narrow net.
- Grouping fails: X11 asks which neurons can be trained apart; this design asks which neurons can share one move. Still open; lead with similar-weight groups.
- Unclear (coupling too noisy): lead with similar-weight groups (no sampling noise), coupling as a variant. Smoother: X11's winner if any, else ordinary or local SGD.

## 9. Weakest point
- Merged neurons can only move together. For similar neurons that feed the outputs alike, moving together is a steep direction that Adam already settles in a few steps; the slow directions are the differences inside groups, which the narrow net cannot see. So after the early phase e may be small. The published savings come from starting small [3, 4], and the closest test on ordinary-form networks [6] saw no gain beyond the coarse model. Second: [3] found that which neurons are merged barely matters, which threatens the coupling part. Third: small steps are bound by fixed cost on a GPU, and the narrow phase does not spread over 4 GPUs.
- A sign-aware fix (merge neurons whose recent moves cancel, so that moving together is the flat direction, as in algebraic multigrid) would need each member to move along its own direction: then the narrow model is no longer a real smaller network and the saving per step is lost. Not proposed.
