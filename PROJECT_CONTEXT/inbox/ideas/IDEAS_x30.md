# Ideas of ex-X19/X27/X30 (lens: training dynamics and optimization, incl. the owner's multilevel idea)

## Cycle 1, filed 2026-12-25 00:30 EST
- **Method.** Five specialists, one sub-angle each: multilevel, optimizer and schedule, data efficiency, adaptation of depth models, and measurement science. They proposed 14 ideas. One adversarial filter merged 3 and killed 10, leaving 1.
- **Checks.** Nothing has run. The filter read X30's committed rows, read-only, for one figure: the planted e divided by the keep rate is .89 to 1.05.

### X30-I1. Width-level ceiling on X30's bed: exact tied moves (no surrogate), a known-e dial on the real net, and a forced join
- **Question.** First calibrate the yardstick at a known e on the real net. Then: is a 32-step move confined to the group subspace range(P_G), trained on the big net's own loss (no narrow surrogate, no accept test), worth at least the break-even e of a join-free cycle (about .11 at G = 4, about .05 at G = 32) at 20% or 50% of training? And does X30's real-net FAILS survive with the join forced open?
- **Why new.** (1) Every verdict so far covers one build and one G: the α rule, γ = .125, Adam state carried across levels, 32 narrow steps (X27 RESULT.md:70-71; X30 RULES.md:166-172; X30 RESULT.md §5). Groups of 4 (later_levels.md:6, LATER.md:11) and nested levels are untested. X30 RESULT §5 itself says a real e up to about .11/.39 'could hide behind the line'.
(2) No archive item bounds e independently of the surrogate. The tied arm is the exact restriction of the big loss (Galerkin coarse model, τ = 0). later_levels.md:25's γ-damped MG/OPT narrow net approximates it. Every narrow build, join and V-cycle nested inside G moves only in range(P_G), so the tied arm is a heuristic ceiling, not a theorem.
(3) later_levels.md:64 ('moving together is a steep direction that Adam already settles') was named the weakest point and never tested; X30 RESULT §4 only says the result 'supports' it.
(4) Every e control sits at e = 0 (X30 RULES.md:92-97, :184; power.out.txt:25, :74) or on the planted copy. DIRECTIONS.md:9 pauses PA1 reopens until a positive control passes on the real bed; the dial (from TDM-1) is that control.
(5) This filter recomputed X30 judge.json (read-only, unreviewed). On the planted copy at the matched move 2.5e-4, the join kept .37-.41 of 166 cycles, and e divided by the keep rate is .89-1.05. So κ = .39 is the all-or-nothing join's acceptance rate; TD-1's step 0 is already answered. On the real net, every arm that kept moves read e ≤ 0 at 20% (−.022 to −.002), and the best cells (.000) kept none. X27 shows the same pattern (0-2 of 151 kept, RESULT.md:54).
(6) PA1 class: X11.speed is unreadable (power_audit/RESULT.md:65). X27 (VOID) and X30 (FAILS, this build) are its approved reopen. This test extends the FAILS from one build to the width-level form, with an interval at 20%.
- **Decision it would change.** Scope of the owner's multilevel direction (LATER.md; driver note 'depends on the implementation'). KILL closes width levels on X11's net for any surrogate, join or nesting inside groups of 4; only the published 'grow once' is left. GO names the narrow surrogate as the one repair target (γ = 1, τ-consistent narrow net), before any fair G = 4 bed. The forced join decides X30's wording: whether its real FAILS holds with the join forced open, and that κ is the join's acceptance rate. Paper: at most one sentence in S5 (PAPER_DRAFT_10.md:490), the main lead's call.
- **Cheapest decisive test.** Step 0 (CPU, before any GPU job): (a) Register the e/keep reading on X30 and X27 rows as 'described'. (b) Recompute and register the break-even of a join-free cycle with power.py's cost formula. Filter's arithmetic from power.out.txt:16, :19 minus the counted join pass (later_levels.md:26): G = 4 ≈ (1.982 − .09 − 1)/8 = .112; G = 32 ≈ (1.782 − .36 − 1)/8 = .053. (c) Run a power check on X30's paired duplicates (sd .013 at 20%, .080 at 50%).

Step 1 (one job on X30's x30.py path and bed): save points are remade and sha256-checked. C = 166, X30's windows, common random numbers, paired reading against the move-0 arm. X30's references and duplicates are reused, not rerun. Arms run in the order (a), (b), (c); the job stops if (a) fails.
(a) DIAL, the positive control on the real bed: the narrow phase is replaced by k ordinary Adam steps on the side stream, with the big net's own Adam state and α ≡ 1. k = 4 and 7 (e_true = .125 and .219). Real seeds 1-6, both points. PASS: at 20% the 6-seed medians lie in [.085, .165] for k = 4 and [.16, .28] for k = 7; at 50% the k = 7 median is ≥ .11. A failure means NOT READABLE, and no tied mark is read.
(b) TIED, the main arm: 32 Adam steps on Z through θ0 + P_G(Z − z0) on the big loss (γ = 0), α ≡ 1, then 4 ordinary steps. G = 4 is primary (similar and coupling groupings, from the first two rounds of X30's pairing). G = 32 uses similar groups (X30's). Moves are 6.25e-5, 2.5e-4 and 1e-3 per big weight, in X30's convention; edges are flagged, and one rate is added if the best sits at an edge. Real seeds 1-6, both points.
(c) FORCED JOIN: X30's narrow build with only α ≡ 1 changed. G = 32, similar and coupling groupings, moves 6.25e-5 and 2.5e-4; real seeds 1-6 and planted seeds 201-204, both points.

Controls: a rate-0 tied arm equals the reference to 1e-9. The planted forced join at 2.5e-4 must read a median ≥ .7 at both points (predicted .9-1.0 from e/keep). Planted tied must equal planted forced join within 2 × .723 × the duplicate sd. Noise gate and bias test as in X30 RULES §9.

Marks (best cell = the largest 6-seed median over groupings × moves):
- KILL at G: at 20%, best median + 2 × 1.25 × duplicate sd/√6 < break-even(G); at 50%, best median < break-even(G) (X30's rule). It is worded with the largest e excluded at each point. A KILL at G = 4 kills the width-level form on this net.
- GO: at G = 4, best median ≥ .26 at 20% (LATER.md:13). A WORKS cannot be read at 50% while the duplicate sd is .080 > .075.
- JOIN ARTEFACT: the real forced-join best median is ≥ .098 at a point with the gates passed. Then X30's FAILS is re-worded 'for the α rule', and a re-read is owed.
- Otherwise UNCLEAR.
Reported free, with no mark: the share of an ordinary 32-step move's squared norm that lies in range(P), against chance.
- **Cost.** GPU: about 1.2 h, cap 1.5, on two idle RTX 4060 iLab desktops (about 40 min wall-clock). Filter's arithmetic from X30's measured times (reference 25.6-26.1 s, narrow arm 6.6-7.9 s): 116 tied arms at about 27 s, 24 dial arms at about 9 s, 80 forced-join arms at about 7 s, and 20 save points remade.
CPU: ≤ .5 h (step 0, judge, recount). Data: 0 GB (Fashion-MNIST is on iLab).
Agent: about 5 h (rules, two fresh reviews, blind recount).
Approval: the team lead's yes is enough (D146; LATER.md: any new run of the idea needs a yes). Owner-only: the iLab login, if it lapses.
- **Odds.** Dial passes: about 5 in 6 (planted e/keep near 1 already points to full credit). KILL at G = 4: about 2 in 5. GO: about 1 in 6. UNCLEAR: about 2 in 5, mostly from the noisy 50% point. Join artefact: about 1 in 20, because real moves that were kept already read e ≤ 0.
EV: for about 1.2 GPU h, 'kills this build' becomes either a clean works/fails/unclear for width levels on this net (the form the owner asked for) or one named repair target. Every later e-test also gets a validated positive control on the real bed.
- ONLINE: Is exact subspace-restricted (Galerkin) training of tied or merged neurons used as an upper bound for coarse corrections in multilevel NN training (multilevel-in-width, arXiv 2211.06515; the multi-level framework for transformers, 2404.07999; RMTR / multilevel trust-region of Kopaničáková and Krause)? How do these methods accept a coarse correction (fixed step, line search, trust-region ratio), and do they report acceptance rates under minibatch noise?

### Killed or merged this cycle (one line each)
- TD-O2: Infeasible in its window, and the decision is not ours.
- TD-O3: Not decision-relevant now.
- TD-1 (data angle: C1 view-level transfer): No decision consumes it, and the statistic is confounded.
- TD-2 (data angle: example-axis V-cycles): Not the owner's idea, low odds, and high cost.
- TD-3 (data angle: reducible-loss sampling on cached features): Expected value too low for its chain of odds.
- ADAPT-1: Mostly answered already, near-duplicate, and outside this lens.
- ADAPT-2: Conditional on ADAPT-1, which is killed, and too costly for its value.
- ADAPT-3: Conditional on ADAPT-2's bed, which is killed. PASS is about 10% by its own estimate. V6 S4's family-centred variant already equalled a constant (−3.9 against −
- TDM-2: Its trigger cannot fire. X30 read FAILS (best paired e* .000 at 20% and .030 at 50%; RESULT.md §1, recount PASS), so there is no WORKS to confirm and no race to
- TDM-3: Not decision-relevant, with a selection risk.
- merged: TD-1 (multilevel: join audit and e = 1 calibration) merged into TD-2. Its step 0 is already answered on stored rows (planted e/keep .89-1.05 at 2.5e-4, so κ is 
- merged: TDM-1 (known-exchange-rate dial) merged into TD-2 as arm (a), the positive control on the real bed that DIRECTIONS.md:9 requires. It duplicates TD-1's calibrati
- merged: TD-O1 (narrow-phase cooldown or tail average to raise κ) merged into TD-2 arm (c). Its premise (κ ≈ keep rate) is confirmed on X30's rows. The cooldown and tail
