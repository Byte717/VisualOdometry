# X32: per-block gradient size decides what to keep and what to thread back (MoGe-2 ViT-L, frozen)

Written 2026-12-25 before any model number; frozen at the commit that adds this folder, after one fresh reviewer (two rounds, `review/REVIEW.md`). The owner's brief came to this session through the team lead and is kept verbatim in `BRIEF.md`. The code lives in `code/`:
- `x32.py` is the job;
- `analyze.py` computes the verdict;
- `selftest.py` runs the CPU checks;
- `sample.py` and `sample.json` fix the photos;
- `job.sbatch` runs it on the cluster.

## 0. Which mechanism (step 0 of the brief)
I read the closed record of 12-23/24 (`research_ideas/partition_gradient/REPORT.md` §1 and §10, `research_ideas/backward_threading/REPORT.md`, both `PLAN_NEXT.md`). It holds two ideas:
- **Idea 2 as first written:** "record per-layer gradients during backprop, find the layers whose updates help most, and use that to compress the model". The record found that usefulness mostly re-discovers depth and size, and that layers with high usefulness are the *least* compressible (E3/E4).
- **What the owner then said they meant by it:** "Pick two layers, i and j … thread j back to i", which means feeding layer j's output back into layer i and running i..j again (`backward_threading/`).

This brief joins the two. Gradient size decides "what to keep and what to thread back onto other layers".

**A loop is a tie.** Feeding block j's output back into block i and running i..j again computes exactly what a deeper encoder computes when its extra positions reuse the weights of i..j. So at a fixed depth, removing blocks and filling their positions with a loop is weight tying of a particular kind: the removed positions re-run the blocks just before them, in order. The brief's arm B ("tie to a higher-score neighbour") is the general form. The owner's loop is the form that only ever looks backward. I follow the owner's mechanism:
- **B (the owner's loop; verdict-bearing).** Remove the 6 lowest-score blocks (block 0 is never removed: nothing precedes it). Each maximal run of removed blocks [a..b], of length L, is filled by feeding block a−1's output back into position a−L and running those L positions again. If fewer than L positions precede a, the loop goes round more than once. Later runs use the earlier runs' substitutes. A single removed block simply re-runs its predecessor. (Code: `feedback_seq`.)
- **B′ (the brief's literal tying; description only).** Each removed block runs the kept neighbour (nearest kept block on either side) with the higher score. When that neighbour is on the right, the block runs ahead of its turn, which is not a loop. B′ is reported but cannot pass or kill.
- **"Cheap per-layer scale".** Every position that runs another block gets 2 scalars, one on the attention branch and one on the MLP branch: x ← x + a·attn(x), then x ← x + m·mlp(x). They are fitted greedily from the first position to the last on the 64 calibration photos. Each is the 1-D least-squares fit that brings the compressed residual stream closest to the full model's stream after that branch (`fit_alphas`). That is 12 parameters per arm. No low-rank delta: adjacent DINOv2 blocks are separately trained matrices, so a delta to fit their difference would need to be nearly full rank.

## 1. Model and photos (fixed before any number)
- **Model:** MoGe-2 ViT-L (`microsoft/moge-2-vitl`, sha256 3eefd4ab…cd5, as in `reports/weights.csv`), frozen. Only the DINOv2 backbone ("the encoder", 24 blocks) is compressed; the neck and heads are untouched.
- **Settings:** 3600 tokens (level 9), fp32 (TF32 off), and MoGe's own `infer()` for both cameras: U (camera not given) and K (true camera given, `fov_x` from the loader's intrinsics).
- **Photos:** KITTI as cut by MoGe's benchmark loader (750×375, `_process_instance`), from `/common/users/$USER/vo/data/moge_eval/KITTI`. KITTI is an exposed set, so this is a development use. `sample.json` (sha256 47679ab07683e25a80208e8a2c9e38f09ceac4c99fb8161d8710e6dd53dcfd18) was made by `sample.py` with seed 20261225. It reads only the set, place and file fields of the shared photo list.
  - **Calibration:** 64 photos, 9–10 from each of the 7 drives *not* recorded on 2011-09-26 (09-28, 09-29, 09-30 ×3, 10-03 ×2).
  - **Held-out:** 200 photos, 9–10 from each of the 21 drives recorded on 2011-09-26.
- **Places:** drives are the real places. The two sets share no drive and no recording day. Drives from the same day may still pass through the same streets; this is a known limit, stated, not tested.

## 2. Signal
Fisher score of block b = the mean over the 64 calibration photos of the mean, over the 12,582,912 weights of the block's four matrices (qkv, proj, fc1, fc2), of the squared gradient of the depth loss.
- **Depth loss of one photo:** the mean over valid ground-truth pixels of (ln d_K − ln d*)². Here d_K is MoGe-2's K-mode depth written out so it is differentiable: d_K = (z + shift)·m. The shift's value is MoGe's own `recover_focal_shift` with the true focal, as `infer()` computes it.
- **The shift's gradient (review point 4).** The gradient is that of the shift minimising MoGe's own objective, Σ|f·xy/(z+s) − uv|², on the same nearest-downsampled masked points. It is computed by the implicit function theorem: one exact Newton step whose value is removed (`implicit_shift`). This way a uniform change of z is cancelled by the shift, as it is in `infer()`, and does not inflate the scores. The selftest checks this gradient three ways: against finite differences of an exact solve, against MoGe's solver value, and against the exact −1 response to a uniform z change.
- **What is printed:** the ranking of the 24 blocks, the per-matrix scores, and the split-half Spearman between even and odd calibration photos. The split-half value is description only; a low value predicts that A and B will look like E.

## 3. Arms (all at one parameter count)
- **Count:** P* = backbone − 6 × (one block's parameters) + 12. That is 6 of 24 blocks, about −24.8 % of the backbone. The brief's "−25 %" is read as this, because a tie works in whole blocks. Every arm must land within 0.05 % of the backbone of P* (gate G2). The exact counts are printed, as percentages of the backbone, of MoGe's encoder module (backbone plus output projections) and of the whole model. The write-up will give the real cut and will not say "≥ 25 %".
- **Low-rank arms:** each of the 96 matrices is either dense or a rank-r factor costing r(m+n). Only the four matrices are factored; norms, biases and LayerScales stay. Ranks are floored, then single rank units are added by largest remainder up to the budget. The run multiplies the factors back into a dense matrix, which computes the same function.

| arm | family | what |
|---|---|---|
| full | — | the unmodified model |
| **A** | low rank | kept fraction of block b = min(1, λ·s_b), λ by bisection to the budget ("rank in proportion to the score") |
| C | low rank | the same kept fraction for every block (≈ 0.7497; ranks qkv 576, proj 384, fc1 615, fc2 614) |
| D_A | low rank | A's fractions in reverse score order: the highest-score block gets the lowest-score block's fraction ("inverse") |
| E_A0–2 | low rank | A's fractions in 3 seeded random orders ("random allocation") |
| **B** | loop | §0: the 6 lowest-score blocks are removed and threaded back, with fitted scalars |
| C_B | loop | the same rule on blocks 2, 6, 10, 14, 18, 22 (evenly spread: the uniform choice for a loop; removes none of the taps 5, 11, 17, 23) |
| D_B | loop | the same rule on the 6 highest-score blocks ("inverse") |
| E_B0–2 | loop | the same rule on 6 blocks drawn at random from 1–23 (3 seeds) |
| B0 | loop | B's blocks simply skipped (both scalars 0); description only |
| B′ | tie | §0; description only |

**One change to the brief's controls, with its reason.** The brief compares both A and B against C (uniform rank). For the loop family I compare B against its own uniform and inverse arms (C_B, D_B). "Uniform rank beats or loses to a loop" compares two mechanisms, not whether the signal guides the choice. The brief's own comparisons (B against uniform-rank C, D_B against C) are printed next to the verdict as "owner-literal".

## 4. Metrics (protocol beside every number)
- **Per held-out photo, for U and K:**
  - AbsRel = mean over valid pixels of |d − d*|/d*;
  - e = median over valid pixels of ln(d/d*), reported as mean |e| ("mean |ln scale|").
  - Raw metric depth, no alignment. A predicted value that is not finite or is ≤ 0 is set to 1e-3 m and counted, never dropped.
- **Averages:** each arm's number is the mean over the 200 photos.
- **Primary:** AbsRel with the true camera given (K). The rest is reported.
- **Intervals:** paired, clustered by drive. 10,000 redraws of the 21 held-out drives with replacement, seed 20261225; percentile 95 %.

## 5. Verdict (primary metric only; `analyze.py`)
For each family X ∈ {A, B}, with its C, D and E arms:
1. **Beats its uniform arm:** 1 − AbsRel_X/AbsRel_C ≥ 0.10, and the interval of that ratio lies above 0.
2. **Inverse is worse than uniform:** the interval of AbsRel_D − AbsRel_C lies above 0.
3. **Beyond the noise of random:** AbsRel_X is below every one of the 3 E seeds, and the interval of AbsRel_X − mean_seeds(AbsRel_E) lies below 0. "Noise" is therefore both the seed range and the drive-clustered interval.

**A family must be informative (review point 1).** A family is UNINFORMATIVE in either of two cases:
- its uniform arm (C, or C_B) is wrecked, meaning AbsRel_K ≥ 3 × full's, or more than 1 % of its K pixels are not finite or ≤ 0;
- X and all three of its E seeds have AbsRel_K ≥ 3 × full's (round-2 review). Then X's own profile wrecks every ordering, and a kill would be about the profile, not the ranking. Plain SVD at this cut, with no fine-tuning, may well wreck the model. When it does, the family only compares broken models, so it can neither pass nor count toward a kill. The threshold of 3× is chosen before the result: a model 3× worse is far from "little loss" but still a working depth map.

Outcomes:
- **PASS:** some informative family meets 1, 2 and 3. Condition 3 is my reading of "which shows the signal matters": a pass that random allocation matches is not a pass for the signal. The owner's literal two conditions are printed beside it.
- **KILL:** both families are informative, and for both the interval of AbsRel_X − mean(AbsRel_E) includes 0 or lies above it, i.e. both are within the noise of random or worse (review point 6).
- **UNINFORMATIVE:** both families are uninformative.
- **NEITHER (not shown):** anything else, for example:
  - an arm that clears E but not its uniform arm's 10 % bar: neither a pass nor a kill, and the write-up says the effect is not shown;
  - an arm clearly below mean(E) but not below all three seeds;
  - one family wrecked while the other is within noise.

Pass and kill cannot both hold. Under the null that X is no different from E, X falls below all three seeds by chance with probability 1/4 per family. That is why condition 3 also needs the interval.

The run decides only with all 13 verdict-bearing arms complete. An arm that a cut-off run left incomplete is dropped and named; if a verdict-bearing arm is missing, the result is NOT DECIDED. U-mode AbsRel goes through the same computation as description.

Description only, never verdict:
- B against B0 (does threading add anything over skipping?);
- B against B′;
- each family's best arm against full;
- cross-family comparisons;
- the fitted scalars and each tie arm's calibration distance;
- D − mean(E) with its interval, for both families (review point 5);
- "little loss": X/full in AbsRel_K with its interval. It is called little loss only if the upper bound is ≤ 1.10. A PASS alone does not mean "compressible with little loss".

**Limits, stated before the result.**
- **Depth.** Equal-sized blocks remove the size confound, but not depth. If the Fisher score simply tracks depth, a pass shows that depth-guided allocation works, not something more. The per-block scores are printed so this can be read off.
- **Taps (review point 2).** MoGe-2 reads the outputs of blocks 5, 11, 17 and 23 (gate G0b), and block 23 also gives the class token behind the metric scale. If the Fisher score ranks the taps high, a B pass may mean "don't cut the taps" rather than something finer. The taps each arm removes are printed. C_B removes none of them, so it is not handicapped against B on that account. E_B draws from all of 1–23, the owner's "random", and its tap hits are printed.
- **Concentration (review point 5).** A, D_A and E_A share one profile of fractions that concentrates the cut, while C spreads it evenly. Condition 2 for A therefore mixes "wrong ranking" with "concentrated vs spread"; D − mean(E) separates the two.

**Positive control.** D is the owner's built-in check that the measurement can see a bad allocation (condition 2). The gates also include identity controls (§6).

## 6. Gates (in the job, before any arm is evaluated; a failure stops the run)
- **G0:** the weights' sha256 is checked; `sample.json`'s sha256 must equal the frozen one; the output folder must not already hold records; the KITTI data must be present (the loader raises otherwise).
- **G0b:** `encoder.intermediate_layers` must be (5, 11, 17, 23).
- **G1:** the written-out K depth equals `infer()`'s K depth on calibration photo 1, max relative difference ≤ 1e-4.
- **G1b:** the position wrapper with every position running its own block reproduces the full model's AbsRel on held-out photo 1 to ≤ 1e-7.
- **G2:** every arm's count is within 0.05 % of the backbone of P*. Tie arms are also checked by counting the distinct parameters the modified encoder can reach.
- **After each arm:** the original weights and block list are restored and checked to be bit-identical.
- **Running out of time:** the run stops before an arm if the elapsed time plus 1.2 × the last arm's time would pass the hard stop. Records are flushed after every photo.
- **Out of GPU memory in the Fisher pass:** the pass restarts once with checkpointed blocks, which give the same values; this is logged. The card is ilab3's RTX 4500 Ada (24 GB), and its size is printed.
- **Selftest (CPU, before the freeze):** `selftest.py`, 45 checks, all pass.

## 7. Compute, storage, records
- **Compute:** ilab3 Slurm, one GPU.
  - Main job: limit 50 min (0.83 GPU h), program hard stop 45 min.
  - Distillation (only after a PASS): ≤ 0.5 GPU h.
  - Total ≤ 1.33 GPU h, under the 1.5 cap.
- **Storage:** records.jsonl (one line per arm and photo), fisher.json, plan.json, verdict.json, logs; well under 5 GB. No depth maps are kept.
- **Login name (team rule §11):** every remote output is piped through `sed -E 's/\bva[0-9]{3}\b/$USER/g'` before it enters the repository. This runs on the cluster, because the Mac's BSD sed has no `\b` and would silently leave the name in. At each commit, `git grep -lwE 'va[0-9][0-9][0-9]'` must list none of X32's files.
- **Blocked actions:** a blocked action stays blocked (team rule §12).
- **VO-Depth:** no VO-Depth file is edited. The lead has added the FOR_VO_DEPTH line.

## 8. Only after a PASS: distillation (step 6 of the brief)
- **Student and teacher:** the student is the passing arm with the lower AbsRel_K (the best arm), as built. The teacher is the full model, frozen.
- **What trains:**
  - for a low-rank arm, the factor pairs (U_r·S_r, V_rᵀ) of every factored matrix, starting from the SVD;
  - for a loop arm, every parameter of the kept blocks (a shared block gets gradients from each position it runs at) and the 12 scalars.
  - Everything else stays frozen, and the parameter count does not change.
- **Data:** every KITTI photo of the 7 calibration drives (about 165). No held-out drive.
- **Loss:** the mean over pixels where the teacher's mask > 0.5 of (ln d_K,student − ln d_K,teacher)².
- **Training:** AdamW, lr 3e-5, no weight decay, batch 1, fp32. It trains for 25 min of wall time, then the 200 held-out photos are evaluated as in §4.
- **Report:** AbsRel K and U before and after, and recovery = (AbsRel_arm − AbsRel_distilled)/(AbsRel_arm − AbsRel_full), with the same drive-clustered interval. Distillation on KITTI drives flatters a KITTI test compared with other sets; this will be said beside the number. Description only; no further gate.
- **Before it runs:** its code is reviewed by one reviewer and committed.

## 9. Review and recount
- **Before the freeze:** one fresh reviewer reads these rules and the code.
- **After the run:** a blind recount of the pass/kill numbers only, by an agent with its own code from records.jsonl.
- **Write-up:** RESULT.md gets the verdict, the table with its protocol, the ranking, and the limits.

## 10. Known prior work (from memory, unverified; novelty questions go to the lookups chat)
- Fisher-weighted low-rank factorisation (e.g. FWSVD, Hsu et al. 2022).
- Rank allocation by sensitivity.
- Cross-layer weight sharing (e.g. ALBERT).
- Recurrent or looped transformers, which tie depth to a loop.
- Dropping blocks of a ViT.

X32 claims no novelty. It asks whether the owner's per-block gradient signal guides these choices better than uniform, inverse and random choices on this model.
