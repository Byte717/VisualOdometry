# X32c result: NEITHER (the effect is not shown)

**Mark (primary, AbsRel_K after distillation with recipe v4): NEITHER.** By the frozen rule (RULES §5), "the write-up then says the effect is not shown". Fisher-guided allocation (A) met conditions 1 and 2. It beat uniform C by 31 %, the inverse D was clearly worse than C, and A was below the mean of the random seeds. It missed condition 3, because one random seed (E2, 0.1181) was below A (0.1222). KILL does not hold either, since the interval of A − mean(E) lies below 0.

Frozen at dc109d5 (RULES.md sha256 39668591…b189; x32c.py f7debd8c…) before any X32c number existed. Main run: Slurm 2112113, ilab3, RTX 4500 Ada, 53:14 elapsed. The job's `sha256sum -c` of the frozen code passed. Program exit 0, analyze exit 0. GPU used by X32c: 1.57 min (smoke) + 53.2 min (main) = 54.8 of the 60 allowed.

## Gates (all pass)
- G0–G2 and G1b passed. G1, G1u and G1b were all 0.0.
- **F**, the full model trained 50 steps with v4: probe 0 → 0.0000126 (limit 1e-3). **Passes.**
- **Arms:** each passed its gate (probe at step 50 ≤ step 0) and ran all 1300 steps, with no skipped or non-finite step:

| arm | probe step 0 | step 50 | after 1300 steps |
|---|---|---|---|
| C | 1.697 | 0.894 | 0.047 |
| A | 2.770 | 0.293 | 0.027 |
| D | 2.789 | 2.109 | 0.307 |
| E0 | 3.089 | 0.819 | 0.022 |
| E1 | 1.952 | 1.222 | 0.039 |
| E2 | 0.809 | 0.170 | 0.019 |

- **Gradients:** only the 240 small tensors received any, in every arm. That is v4.

## Recount (blind)

A separate agent wrote its own code (`recount/recount.py`, output `recount/recount.out.txt`). It read only RULES.md, records.jsonl and plan.json, and none of analyze.py's output. Every value below agrees with analyze.py.
- **Gate:** all seven pass. Every stored boolean agrees. τ = 1e-3 in plan.json. (X32c's RULES cite the limit only through the diagnosis; it is X32b's τ.)
- **Completeness:** full model and the six after-stages, 200 photos each with the same IDs. 1300 of 1300 steps each; none skipped, none non-finite.
- **Floor:** full 0.089824. C 0.177002 (1.97×), A 0.122196 (1.36×), D 0.376333 (4.19×), E0 0.131104, E1 0.155281, E2 0.118070. C's bad K pixels: 0 of 10,324,967. Informative.
- **Condition 1:** 0.3096, interval 0.2457 to 0.3705. Holds.
- **Condition 2:** D − C = 0.19933, interval 0.16973 to 0.23246. Holds.
- **Condition 3:** fails, because A (0.12220) is not below E2 (0.11807). A − mean(E) = −0.01262, interval −0.02104 to −0.00308, below 0, so not KILL.
- **A_iii:** not run; it is in the plan but not in the trained arms, and has no records.
- **Mark: NEITHER.**

## Numbers (200 held-out KITTI photos, 21 drives of 2011-09-26; MoGe benchmark cut 750×375; 3600 tokens; fp32; raw metric depth, no alignment; K = intrinsics given, U = unknown)

| arm, stage | AbsRel K | × full (95 % interval) | recovery K | AbsRel U | × full U |
|---|---|---|---|---|---|
| full model | 0.0898 | 1 | | 0.1868 | 1 |
| **A (Fisher), after** | **0.1222** | 1.36 (1.18–1.58) | 0.92 (0.87–0.95) | 0.2085 | 1.12 |
| C (uniform), after | 0.1770 | 1.97 (1.71–2.30) | 0.83 (0.79–0.86) | 0.2228 | 1.19 |
| D (inverse), after | 0.3763 | 4.19 (3.46–5.05) | 0.52 (0.43–0.59) | 0.3330 | 1.78 |
| E0 (random), after | 0.1311 | 1.46 (1.27–1.70) | | 0.2130 | 1.14 |
| E1 (random), after | 0.1553 | 1.73 (1.46–2.09) | | 0.2031 | 1.09 |
| E2 (random), after | 0.1181 | 1.31 (1.18–1.49) | | 0.1966 | 1.05 |
| C, before (untrained) | 0.6096 | 6.79 | | 0.4964 | |
| A, before | 0.4773 | 5.31 | | 0.5046 | |
| D, before | 0.6866 | 7.64 | | 0.7149 | |

- **Recovery** = (before − after)/(before − full). E0–E2 have no before numbers (see "Not run").
- **Bad pixels:** none, in any arm or stage.
- **Reference rows (description; X34, no training, same photos and protocol):**
  - W-F width pruning at −24.8 % of the backbone: **0.0881**;
  - MoGe-2 ViT-B as released (104.7 M parameters): 0.1425.

**Conditions on AbsRel K after distillation (paired, drive-clustered, 10,000 redraws):**

| | value | 95 % interval | holds |
|---|---|---|---|
| floor: C ≥ 3 × full, or A and all E ≥ 3 × full | C 1.97 ×; A 1.36 × | | informative |
| 1. 1 − A/C ≥ 0.10, interval above 0 | +0.310 | 0.246 to 0.371 | **yes** |
| 2. D − C, interval above 0 | +0.199 | 0.170 to 0.233 | **yes** |
| 3. A below every E seed, and A − mean(E) interval below 0 | A 0.1222 against E 0.1311, 0.1553, **0.1181**; A − mean(E) −0.0126 | −0.021 to −0.003 | **no** (E2 < A) |
| KILL: A − mean(E) interval includes 0 or lies above | | below 0 | no |

- **D − mean(E):** +0.241 (0.213 to 0.275).
- **Owner-literal pair** (by means): "A beats C by ≥ 10 %" holds; "D worse than C" holds.

**U, intrinsics unknown (description only, never the mark):**
- 1 − A/C = +0.064 (−0.044 to 0.166);
- D − C = +0.110 (0.075 to 0.147);
- A − mean(E) = +0.004 (−0.012 to 0.021).
- The same rules applied to U would give KILL.

## Not run (hard stop) and why
- **Not run:** the untrained evaluations of E0, E1 and E2, and the post-hoc arm A_iii. The program reached its 54-min hard stop at 53.1 min, before them. Both are description only, so the mark is unaffected.
- **Why:** each arm took 434–461 s, against the projected 5.1 min.
  - Its 1300 training steps ran at 0.27–0.28 s a step after taking out the probes.
  - The smoke's 0.164 s a step came from F's dense 50 steps; in this run F's 50 steps again took about 0.18 s a step.
  - The reason the low-rank arms stepped more slowly than the dense F is not measured. The reviewer's pessimistic case (0.27 s a step) is what happened.

## What this shows, and what it does not
**Shown, with the limits of RULES §9.**
- With only the norms, biases and LayerScales retrained (v4, 368,640 numbers), every arm recovers much of its untrained loss: C from 6.8× to 1.97×, A from 5.3× to 1.36×. D recovers least (to 4.2×).
- Allocating rank by the Fisher score (A) beats uniform rank (C) by 31 % on AbsRel K.
- The inverse order (D) is far worse than uniform and far worse than random. Where the cut goes matters a great deal.
- A is better than the average random order, by 0.0126 with an interval below 0.

**Not shown (the pre-registered effect).**
- A is not shown to be better than random orders with the same profile: one of three random seeds (E2) did better than A.
- Under the frozen rule this is NEITHER, and the effect is not shown.
- With intrinsics unknown, A is indistinguishable from random and from uniform.

**Caveats.**
- The Fisher score tracks block depth (ρ 0.89). A, D and E share one profile of fractions, and only the order differs. A puts the cut in early blocks; D in late ones.
- The three random orders range from 0.1181 to 0.1553, a spread of 0.037. That is three times A's margin over their mean (0.0126), so three seeds give a noisy picture of "random".
- One seed per arm; KITTI only; the held-out photos are not fresh; v4 is a light recalibration (RULES §9).

**Against the reference.**
- X34's width pruning at a similar size, untrained (0.0881), is better than every X32c arm after distillation; the best is E2 at 0.1181.
- Rank allocation with v4 does not approach width pruning at this size.
- A beats MoGe-2 ViT-B as released (0.1425). ViT-B is less than half the size, so that comparison is not size-matched.
