# X34 smoke runs (before the freeze; calibration photos only)

Every smoke run ran `x34.py --smoke` on ilab3 (RTX 4500 Ada) under Slurm. In smoke mode, 4 calibration photos stand in for every set, so no held-out photo was read. Distillation ran 10 steps on 4 calibration-drive photos. Logs, scrubbed on the cluster: `smoke1.out.txt` … `smoke5.out.txt`. The numbers there are calibration-photo numbers from a pipeline check; they are not results and were not used for any design choice except the control fix below.

| run | Slurm job | code (x34.py sha256) | what happened |
|---|---|---|---|
| smoke1 | 2109609 | 873e3a88… | All gates pass: G0, G0b, size (−36 parameters against X32's P*), G1 (0.0), G1c (1.1e-7), G2 for all 12 arms. All 13 arms, including both distillations, ran and restored bit-identically. **The planted control FAILED:** with a fixed κ = 30, the 2 heads ranked 1 and 2, but 2 of 16 units ranked 264 and 549 against a limit of 205. |
| smoke2 | 2109612 | b1a6eccc… | Same, with the self-calibrating control (RULES §5). The control PASSED: the 16 units ranked exactly 1–16, as first order predicts, and the heads ranked 1 and 2. |
| smoke3 | 2109622 | 050a2b72… | Redesign: the distilled read is primary, with the shared recipe; W-C (first version, a least-squares repair of whole heads and units); the ViT-B and ViT-S rows; d_ref. All 21 rows ran: full, ViT-B, ViT-S, 8 untrained arms, 7 distilled arms, 4 later arms. A distillation step took about 0.36 s. |
| smoke4 | 2109645 | 54832b61… | After review round 1 and the CORP lookup: `planted_control()` (pre and post on the same photos, separate unit and head passes), and W-C as CORP-like (MLP units only, 36,891 removed, centred ridge repair). Control passed, with units ranked [24, 10, 14, 8, 15, 16, 1, 3, 4, 17, 9, 6, 5, 7, 18, 2] (max 24 against the limit of 32) and heads [2, 1]. The limit was then widened to the top 2 % (82 of 4,096; RULES §5). |

| smoke5 | 2109695 | 812e4867… (the frozen file) | After review round 2: W-S moved into the first untrained group; the pool assert; the dropped-pixel log; d_ref drops bad pixels as X35 does; G2 per arm. All 21 rows ran, and the control passed (largest unit rank 24 against the limit of 82; heads 2, 1). |

**What the failure meant.** The within-block saliency is very heavy-tailed. In smoke2, κ_j = √(10·S_max/S_j) came out at 780–1310 for units from the 25th–50th percentile, so their saliency sits about 10⁶ below the block's maximum. A fixed ×900 boost (κ = 30) therefore could not reach the top 5 % for every unit. The criterion measured the spread of the distribution, not whether the pipeline is right.

**The fix (smoke2).** Each planted unit gets its own κ, chosen from first-order theory (saliency ∝ κ²) to aim at 10× the block's maximum. The pass mark was rank ≤ 32 for every unit (prediction: 1–16) and ranks 1, 2 for the heads; after smoke4 the unit limit became the top 2 % (82), see below. It still fails if the gates sit on the wrong channels, if the head layout is wrong, or if the saliency does not scale as the theory says.

**Timings used for the plan:**
- evaluation about 0.25–0.33 s per photo (U and K), so about 1 min per arm on 200 photos;
- distillation: about 1 s per step in fp32 in smoke1/2 (the first draft), and about 0.36 s per step under the recipe's bf16 autocast in smoke3/4. So 1300 steps plus an evaluation ≈ 9 min per distilled arm.
- The main run is expected at about 65 min, under its 70 min hard stop (RULES §9).

**Why the limit was widened after smoke4.** With units and heads planted separately, some unplanted units rose above some planted ones: planting 16 units at 10× the maximum moves the gradients of the whole block. A rank of 24 against a limit of 32 left too thin a margin for the main run's other photos. The top 2 % keeps the control's power against mis-indexing: on the toy net, a mis-indexed measurement put the planted units as low as rank 113 of 128, and on the real block the chance that all 16 land in the top 2 % by accident is about 0.02¹⁶.

**GPU time used by the five smoke runs:** about 5 × 2.5 min ≈ 0.21 GPU h.
