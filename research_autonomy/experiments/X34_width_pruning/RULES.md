# X34: does a learning signal choose which attention heads and MLP units to cut? (MoGe-2 ViT-L, frozen base, −24.8 % of the backbone)

Written 2026-12-25 before any X34 number on a held-out photo. It is frozen at the commit that adds this folder, after one fresh reviewer (`review/REVIEW.md`). The lead's brief is kept verbatim in `BRIEF.md`; the lead's later changes are in §0.

The code lives in `code/`:
- `x34.py` is the job;
- `analyze.py` computes the verdict;
- `selftest.py` runs the CPU checks;
- `compare_x32.py` makes the comparison with X32 (§6), run only after RESULT.md holds X34's own verdict;
- `job.sbatch` runs it on the cluster;
- `x32_copy.py` and `x32_analyze_copy.py` are X32's `code/x32.py` and `code/analyze.py` at commit 6fd4461, copied verbatim (sha256 377f11dd… and 353dcff9…, checked by the selftest). X34 imports X32's loader, model loading, metrics, Fisher loss pieces, allocation helpers and bootstrap from them; X32's files are never edited.

## 0. History of this design, and what I knew of X32 when I wrote it
1. **First draft (before any number).** No-training arms carried the verdict, with an optional distillation of W-F and W-U.
   While I was copying X32's frozen files, a `git log` line showed the subject of X32's result commit db6c70f: "UNINFORMATIVE (a 24.8% cut without training wrecks MoGe-2 in every arm; best 3.1x full AbsRel_K); Fisher score tracks depth".
2. **The lead's changes (2026-12-25, after X32 landed; relayed facts from X32):**
   - a 24.8 % cut with no training wrecks MoGe-2 (best arm 3.1× full; every family under X32's ≥ 3× floor);
   - block Fisher tracks depth (Spearman 0.89 with the block index); the earliest blocks score lowest but hurt most to remove.
   - The lead therefore asked for:
     - (a) the **equal-budget distillation as the primary read**, for W-F, W-U, W-D and at least one W-R seed, with the no-training read as description under X32's floor;
     - (b) the shared recipe `research_autonomy/experiments/X35_loops_lowrank/DISTILL_RECIPE.md` (X35 commit 2c20b04, sha256 bb32c1a481c40ee5…), so that width, rank and loop compare at equal training;
     - (c) a CORP-style arm as a named prior-art baseline. The lead approved my own reconstruction, labelled "LS-repair (CORP-like, my reconstruction, not CORP)", to follow the paper more closely if the lookup landed first. It did: `research_autonomy/context/online/COMPRESSION_LIT.md` §CORP_METHOD, commit 1f7bd68. W-C (§3) follows it.
       - Later the owner allowed running CORP's public code, because its licence is permissive ("Yes, if permissive", relayed by the lead; LICENSE is Apache 2.0 with no click-through, per the lookup).
       - I did not add it to this run:
         - W-C already carries the paper's MLP rule;
         - fitting CORP's code to MoGe-2's backbone, including its query/key repair, is separate engineering that would need its own review and smoke run;
         - the 1.5 GPU h cap has about 0.05 h to spare.
       - It is offered to the lead as a follow-up;
     - (d) MoGe-2 ViT-B and ViT-S as released, as description rows: the yardstick a −25 % ViT-L must beat;
     - (e) total ≤ 1.5 GPU h; if it does not fit, W-D's distillation goes first.
   - W-F stays as the brief specified: the owner's signal, even if X32 suggests its allocation may be inverted.
3. **The smoke runs (§9; calibration photos only)** led to one change: the planted control (§5; `review/SMOKE.md`).
4. **The fresh reviewer's round 1** (`review/REVIEW.md`) led to these changes:
   - the control is measured before and after on the same 16 photos, with units and heads planted in separate passes;
   - two cases of the floor were refined (§5);
   - the size wording (§3), the wording of condition 1, and the node pin;
   - more selftest checks.

Apart from these, I have read no X32 number, file or table.

## 1. Model, photos and shared ground (all X32's)
- **Model:** MoGe-2 ViT-L (`microsoft/moge-2-vitl`, sha256 3eefd4ab…cd5), frozen; X32's `load_model` checks the sha.
  - Only the DINOv2 backbone (24 blocks; width 1024; 16 heads of 64; MLP hidden 4096) is pruned.
  - The neck and heads are untouched and never trained.
- **Settings:** 3600 tokens, fp32 with TF32 off, and MoGe's own `infer()` for U (camera not given) and K (true `fov_x` given). X32's `metrics` and `load_photos` are used, and the evaluation repeats X32's `Once` call exactly.
- **Photos:** X32's `sample.json` (sha256 47679ab0…fd18, a verbatim copy, asserted by the job):
  - calibration: 64 photos from the 7 KITTI drives not recorded on 2011-09-26;
  - held-out: 200 photos from the 21 drives of 2011-09-26;
  - distillation pool (§7): all 165 photos of the 7 calibration drives, depth truth deleted.
  - KITTI is an exposed set, so this is a development use. Same-day drives may share streets (X32's stated limit).

## 2. Signals
- **Block Fisher score s_b (W-F's allocation):** X32 §2 exactly. It is the mean over the 64 calibration photos of the mean squared gradient of the 4 matrices' weights (qkv, proj, fc1, fc2), for the depth loss mean (ln d_K − ln d*)² over valid pixels. d_K is the written-out K depth, with the shift's gradient through MoGe's own solve (`implicit_shift`). It comes from the same pass as the unit saliency; the gates leave the forward unchanged.
- **Unit saliency (W-F's ranking inside a block):** the empirical Fisher of a gate on the unit's output, i.e. the per-unit OBD / squared-Taylor estimate of the damage of removing it.
  - **Where the gate sits:** x is the input of `mlp.fc2` (one channel per MLP unit) or of `attn.proj` (head h owns channels h·64 … h·64+63, DINOv2's layout; checked by G1c and the selftest). g is the loss gradient with respect to x.
  - **Gate:** x → μ + c·(x − μ), with μ the mean of x over all calibration tokens in the full model (centred, to match the mean compensation of §3).
  - **Gradient:** dL/dc = Σ over the unit's channels and the photo's tokens of g·(x − μ).
  - **Saliency:** the mean over the 64 photos of (dL/dc)². W-F0 uses the plain gate x → c·x instead.
  - Gate gradients are checked against finite differences in the selftest.
- **Magnitude (W-U's ranking):** ‖weights into the unit‖_F × ‖weights out of it‖_F. For an MLP unit: its fc1 row and fc2 column. For a head: its q, k and v rows and its proj columns.
- **CORP's MLP score (W-C's ranking; no label, no gradient):** E[x_i²]·‖W₂[:, i]‖₂, with x_i the MLP unit's activation (fc2 input) over all calibration tokens in the full model. This is CORP's paper default (§3.3 p. 5); the public code's default differs (CORP_METHOD table).
- **Printed (description):**
  - the block ranking and the split-half Spearman of block scores;
  - per block, the split-half Spearman of unit and head saliencies;
  - per block, the Spearman between unit saliency and magnitude;
  - per block, the Jaccard overlap of kept units for W-F, W-S, W-G and W-C against W-U (W-C keeps fewer units).

## 3. Arms (all at one size)
**Size.**
- Every pruned arm removes 96 heads (25 % of 384) and 24,600 MLP units (25.02 % of 98,304):
  - 96 × 262,336 + 24,600 × 2,049 = 75,589,656 parameters;
  - a head is its q, k, v rows and biases plus its proj columns;
  - a unit is its fc1 row and bias plus its fc2 column.
- X32's cut is 6 blocks − 12 = 75,589,620, so every X34 signal arm is 36 parameters smaller than X32's P*. W-C is 39 smaller (36,891 MLP units × 2,049).
- **"Encoder" means the DINOv2 backbone, X32's reading:** −24.835 %, inside the brief's ±0.5 % of −25 % and X32's 0.05 % gate. Against MoGe's encoder module (backbone plus output projections) the cut is −24.497 %, 0.003 points outside ±0.5 %; against the whole model it is −23.17 %. All three are printed. The write-up will not say "≥ 25 %".
- **The head/MLP split is the same in every signal arm:** 25 % of heads and 25.02 % of MLP units, in proportion to their parameter shares (1/3 and 2/3). W-C, the prior-art baseline, follows CORP's own split instead (MLP units only; see below). Norms, LayerScales and the proj and fc2 biases stay.

**Removal** zeroes every weight and bias of a removed unit, so the block computes exactly what the physically smaller block computes (selftest; G1c on a real block). The zeroed entries are counted and checked.

**Repair at no training, fixed per arm:**
- **mean** (every arm except W-F0, W-U0 and W-C): W_out[:, removed]·μ_removed is added to the existing bias of `attn.proj` or `mlp.fc2`;
- **none:** W-F0 and W-U0;
- **corp** (W-C only): CORP's closed-form MLP repair (Eqs. 7–10).
  - It predicts the removed activations from the kept ones by ridge regression on the calibration tokens: x_P ≈ B x_S + c, with B = C_PS (C_SS + λI)⁻¹ and c = μ_P − B μ_S, from centred covariances, λ = 10⁻³ (the paper's value).
  - The prediction is folded in: W₂,S ← W₂,S + W₂,P B and b₂ ← b₂ + W₂,P c.
  - It is one solve per block from the full model's moments, with no new parameters. With λ = 0 it is the least-squares fit of the layer's output (selftest).
- All of them use the full model's statistics, not the pruned model's.

**Kept counts per block.**
- Fisher allocation is X32's rule A: f_b = min(1, λ·s_b), with λ by bisection so that the kept total is exact. It is solved separately for heads (n = 16, 288 kept) and MLP units (n = 4096, 73,704 kept), then made into integers by largest remainder.
- Uniform means 12 heads and 3,071 units in every block.

| arm | role | kept counts per block | which units in a block | repair |
|---|---|---|---|---|
| full | reference | all | — | — |
| **W-F** | verdict | Fisher allocation | top centred saliency | mean |
| W-U | verdict (uniform) | uniform | top magnitude | mean |
| W-D | verdict (inverse) | W-F's counts in reverse score order | top centred saliency | mean |
| W-R0–2 | verdict (random) | W-F's counts in 3 seeded random orders (X32's `random_perm`, the same permutation for heads and units) | top centred saliency | mean |
| W-C | prior-art baseline: **"LS-repair (CORP-like, my reconstruction, not CORP)"** | MLP units only: 36,891 removed (37.53 %), the same number in every block (2,558 or 2,559 kept); all heads kept | top CORP MLP score | corp |
| W-S | description | uniform | top centred saliency | mean |
| W-G | description | none (global ranking of all heads and of all units) | top centred saliency across blocks | mean |
| W-F0 | description | W-F's counts | top plain saliency | none |
| W-U0 | description | uniform | top magnitude | none |
| ViT-B, ViT-S | description (yardstick) | the makers' MoGe-2 ViT-B / ViT-S as released (`microsoft/moge-2-vitb-normal` sha256 16b8110e…, `moge-2-vits-normal` sha256 79a16621…), evaluated as is | — | — |

**What each comparison isolates.**
- W-F differs from W-U in the ranking and the allocation. W-S splits them: W-U → W-S is the ranking, W-S → W-F the allocation.
- W-D and W-R share W-F's ranking and counts and only move the counts between blocks, so the kill tests the allocation by block Fisher.
- W-C is a different method, a baseline, not a control.

**What W-C is: my reconstruction of CORP from §CORP_METHOD of the literature map** (commit 1f7bd68; the paper and code were read there, not here). It is not CORP.
- **Follows the paper:**
  - MLP units ranked by E[x²]·‖W₂ column‖;
  - the same fraction in every block;
  - one pass of the unpruned model;
  - the centred ridge repair with λ = 10⁻³ folded into fc2;
  - no labels.
- **Departs, and why:**
  - **No query/key cut.** CORP also cuts query/key dimensions inside heads, with a Kronecker-system repair. Its DINOv2 results are "almost all MLP" (50 % of MLP units, about 10 % of query/key dimensions, by the lookup's fit to Table 8), and −25 % of ViT-L is reached with MLP units alone at 37.5 %, so I cut only MLP units.
  - **Calibration:** the 64 KITTI calibration photos at MoGe's resolution, against CORP's thousands of NYUv2 and ADE20K images at 518² (CORP's own table: 100 images cost DeiT-L 1.4 points).
- **CORP's published depth numbers** are probably median-scaled (lookup), so they say nothing about metric scale. W-C is scored here on raw metric depth like every arm.

## 4. Metrics (protocol beside every number; X32 §4 and the recipe)
- **Per held-out photo, for U and K:**
  - AbsRel;
  - e = median ln(d/d*), reported as mean |e| ("mean |ln scale|");
  - raw metric depth, no alignment. A prediction that is not finite or is ≤ 0 is set to 1e-3 m and counted.
- **Distance to the teacher (the recipe's description):** d_ref = the mean over GT-valid pixels of |ln d_K − ln d_K,full|. Pixels where either depth is not finite or ≤ 0 are dropped, as X35 does, and their count is recorded.
- **Averages:** each arm's number is the mean over the 200 photos.
- **Primary metric:** AbsRel with the true camera given (K).
- **Intervals:** X32's, paired and drive-clustered: 10,000 redraws of the 21 drives, seed 20261225, percentile 95 %.

## 5. Verdict (primary metric only; `analyze.py`)
**The verdict is read on the distilled arms** (§7): X = W-F+KD, U = W-U+KD, D = W-D+KD, R = the distilled W-R seeds that ran (W-R0+KD at least).
1. **W-F beats W-U:** r = 1 − AbsRel_X/AbsRel_U ≥ 0.10, and the drive-clustered interval of r lies above 0.
2. **W-D is worse than W-U:** the interval of AbsRel_D − AbsRel_U lies above 0. If W-D+KD did not run (time), condition 2 is untested and no PASS can be given.
3. **Beyond the noise of random:** AbsRel_X is below every distilled W-R seed, and the interval of AbsRel_X − mean(R) lies below 0.
   - Noise is the drive-clustered interval, plus the seed range when more than one seed ran.
   - With one seed, the seed-to-seed spread of the allocation and of training is not measured (a stated limit; the recipe's own limit "one seed per arm").

**Informative floor (X32's, with two cases spelled out after review).** "Wrecked" means AbsRel_K ≥ 3 × full's, or (for W-U) more than 1 % of K pixels not finite or ≤ 0.
- **Profile wrecked, W-U not** (W-F+KD and every distilled W-R seed wrecked, W-U+KD not): **NEITHER (profile wrecks, uniform does not)**. W-F plainly loses to W-U, but the allocation test only compares wrecked models.
- **Both wrecked:** UNINFORMATIVE.
- **W-U wrecked, the profile not:** the allocation test (W-F against mean(W-R)) does not involve W-U and is still read. KILL if it holds, otherwise **UNINFORMATIVE (W-U wrecked)**. There is no PASS, because beating a wrecked W-U means nothing.

**Planted positive control (in the run, before any arm; `planted_control`).** All measurements are on block 12 (not a tap), on the first 16 calibration photos, each pass with its own means.
- **Pre:** measure the centred saliency of block 12's units and heads.
- Pick 16 MLP units at random (seed [20261225, 34, 1]) from those ranked between the 25th and 50th percentile from the bottom of the pre ranking, and 2 heads from those ranked 9th–12th of 16.
- Scale each one's output weights (fc2 column; proj columns) by κ_j = √(10·S_max/S_j), capped at 10⁴. S_j is its own pre saliency and S_max the pre maximum among units (or heads); to first order each planted saliency becomes 10× that maximum.
- Units and heads are planted in two separate passes, so neither shifts the other's prediction.
- **Passes** if all 16 units rank ≤ 82 of 4,096 (the top 2 %; first order predicts 1–16), the 2 heads rank 1 and 2, and every loss and saliency is finite. A mis-indexed measurement spreads the planted units over the whole block: the chance that all 16 land in the top 2 % is about 0.02¹⁶. (On the toy net in the selftest the limit is max(32, 2 %).)
- **What it tests:** that the gates sit on the right channels, the head layout, the link between measurement indices and weight indices, and the κ² scaling. It does not test whether saliency predicts the damage of a 25 % cut. The selftest shows it fails when the measurement is mis-indexed.
- The weights are restored and checked bit-identical. A failure does not stop the run; the verdict becomes CONTROL FAILED and control.json names the reason.
- **History:**
  - After the first smoke run (`review/SMOKE.md`), a fixed κ = 30 with "top 5 %" failed for 2 of 16 units (ranks 264, 549), because the within-block saliency spans about 10⁶. That criterion tested the spread, not the pipeline.
  - After review round 1, κ comes from the same 16 photos as the re-measurement. Before, it came from the 64-photo pass, which could have failed the control for no real reason.
  - After smoke4 (separate passes), the largest unit rank was 24 against the old limit of 32. Planting 16 units at 10× the maximum also moves the other units' gradients. The limit was widened to the top 2 % so that the control fails only for wiring, not for that interplay.

**Outcomes (on the distilled arms):**
- **CONTROL FAILED:** the planted control failed.
- **UNINFORMATIVE:** the floor is hit.
- **PASS:** 1, 2 and 3 all hold.
- **KILL:** the interval of AbsRel_X − mean(R) includes 0 or lies above it, i.e. W-F's allocation is within the noise of random or worse.
- **NEITHER (effect not shown):** anything else.
- Pass and kill cannot both hold.

**Reading and logging.**
- The brief's literal pass (1 and 2) is printed beside the verdict. A KILL is about the Fisher *allocation*; whether the per-unit saliency helps is read from W-S − W-U (description).
- **The decision needs** full, W-F+KD, W-U+KD and W-R0+KD complete; otherwise the result is NOT DECIDED. Arms cut off by time are dropped and named.
- **The no-training read** goes through the same computation on W-F, W-U, W-D and W-R0–2. It is printed as description, with X32's floor, and never as the verdict.
- U-mode AbsRel goes through both as description.

## 6. Description only (never verdict)
- **Pairs, each a difference in AbsRel_K with its interval, at no training and, where both ran, distilled (W-C differs in split as well as method):**
  - W-S − W-U (ranking);
  - W-F − W-S (allocation);
  - W-G − W-F;
  - W-F0 − W-F and W-U0 − W-U (mean compensation);
  - W-C − W-U and W-F − W-C (prior-art baseline);
  - W-D − mean(W-R) (concentration against order).
- **Against full:** each arm's AbsRel/full with its interval; "little loss" only if the upper bound is ≤ 1.10.
- **Recovery** of each distilled arm: (AbsRel_arm − AbsRel_arm+KD)/(AbsRel_arm − AbsRel_full), with its interval.
- **Yardstick:** the best no-training arm and the best distilled arm against ViT-B: difference with its interval. A −25 % ViT-L that does not beat ViT-B (104 M vs ViT-L's 326 M parameters) is not worth having (lead's rule).
- **d_ref** per arm.
- **Comparison with X32 (brief item 4):** `compare_x32.py`, run only after RESULT.md holds X34's verdict and X32's records are committed. It reports:
  - X34's best no-training arm against X32's best arm (lowest AbsRel_K among X32's complete arms other than full), paired on the same photos, with the drive-clustered interval;
  - a photo-by-photo check that the two runs' full arms agree.
  - X32 has no distilled arm. Distilled comparisons with X32b and X35 are the lead's synthesis, on the shared recipe.

## 7. Distillation: DISTILL_RECIPE.md (X35 commit 2c20b04, sha256 bb32c1a481c40ee5064f920f9820918cb5e1f164ef79695d0b0008dcfac85c85), used unchanged
- **Teacher and targets:** the full model, fp32 with TF32 off; ln d_K and the validity mask (mask > 0.5, finite, > 0), cached once per job for the 330 inputs.
- **Pool:** the 165 photos of the 7 calibration drives, in the loader's `.index.txt` order, each with its mirror image. The job asserts 165, since the shared order picks photos by position. Their depth truth is deleted after loading. No held-out drive.
- **Loss:** for each input, the mean over teacher-valid pixels where the student's d_K is finite and > 0 of (ln d_K,student − ln d_K,t)². The student's d_K is computed in fp32 with MoGe's shift solver and the implicit-function gradient. A step with no valid pixel is skipped and counted.
  - This follows the recipe's text. The reviewer noted that X35's reference code uses a soft log with ε = 0.1 m and keeps those pixels. Within X34 every arm shares one loss; the lead is told, to settle equality across families.
  - `kd.jsonl` logs, every 50 steps, the share of teacher-valid pixels dropped because the student's depth is not finite or ≤ 0.
- **Steps:** N = 1300 per arm, batch 1. The order is the recipe's shared sequence (`default_rng([20261225, 3])` permutations of the 330 (photo, mirror) items; the selftest checks it).
- **Optimizer:** AdamW, β (0.9, 0.999), ε 1e-8, weight decay 0.
  - **Learning-rate mapping (the lead's instruction):**
    - "pretrained" (3e-5) means every remaining parameter of the 24 pruned blocks: qkv, proj, fc1, fc2, their biases, the norms and the LayerScales. That includes the biases changed by mean compensation and W-C's refitted fc2, which are existing parameters with values changed in closed form.
    - "new" (3e-4): X34 adds no new parameter (no delta, adapter or scalar), so this rate is unused.
  - Linear warm-up over 50 steps from 0, then cosine to 0 at step N. Gradient-norm clip 1.0 over all trainable parameters. A step with a non-finite gradient norm is skipped and counted.
- **Precision:** bf16 autocast in the network's forward and backward; parameters, optimizer, K depth and loss in fp32. Every evaluation is fp32 with TF32 off.
- **Frozen:** everything outside the 24 blocks (patch embedding, position embedding, class token, final norm, output projections, neck, heads). After every arm all block parameters are restored and checked bit-identical; the rest is never touched.
- **Width-specific points (not departures from the recipe):**
  - the student starts at its untrained arm, including its repair;
  - the removed entries have exactly zero gradient and stay zero; they are also set back to zero after each step and checked at the end, so the parameter count does not change.
- **Which arms are distilled, in priority order:** W-F, W-U, W-R0, W-D, W-C, then W-R1 and W-R2 if time remains.
  - Before each distilled arm the job checks that the elapsed time plus 1.15 × the previous distilled arm's time (for the first, 1300 × 0.35 s plus one evaluation) fits the hard stop; otherwise it stops distilling and says so.
  - Smoke3/4 measured 0.36–0.4 s per step, so one distilled arm with its evaluation takes 9–10 min. W-F, W-U, W-R0 and W-D should end by about 61 min. **W-C's distillation, W-R1/W-R2's, and part of the later description reads (W-G, W-F0, W-U0) may not fit.** The time gates skip them and say so.
  - The no-training reads of W-G, W-F0 and W-U0 run between the two groups. W-S runs with the first untrained group, because W-S − W-U is what explains a KILL (§5).
  - The lead's rule "drop W-D's distillation first" applies to the verdict arms; W-C's distillation, not asked for, is placed after W-D's so it is dropped before it.
- **Reported:** the training curves (`kd.jsonl`, every 50 steps; calibration drives only), skipped and non-finite steps, AbsRel K and U after distillation, the recovery, and d_ref. Distilling on KITTI drives flatters a KITTI test; this is said beside every distilled number. No distilled weights are kept.

## 8. Gates (in the job; a failure stops the run unless stated)
- **G0:** the weights' sha is checked; `sample.json`'s sha must be the frozen one; the output folder must hold no records; the KITTI data must be present. ViT-B and ViT-S rows are skipped (logged) if their sha256 differs.
- **G0b:** the taps are (5, 11, 17, 23); every block has width 1024, 16 heads of 64 and MLP hidden 4096.
- **G2 (size):**
  - the removed count is within 0.05 % of the backbone of X32's cut;
  - every signal arm keeps exactly 288 heads and 73,704 units, and after pruning its zeroed entries number 75,589,656, all 0;
  - W-C keeps 384 heads and 61,413 units, and zeroes 75,589,659 entries;
  - every arm's lists match its counts.
- **G1 (X32's):** the written-out K depth matches `infer()` to ≤ 1e-4 relative.
- **G1c:** on a copy of real block 0, gating the channels equals `prune_block`, with and without compensation, to ≤ 1e-5 relative.
- **Planted control:** §5; it does not stop the run.
- **After each arm:** all block parameters are restored and checked bit-identical.
- **Time:** an untrained arm is not started if the elapsed time plus 1.2 × the last arm's time would pass the hard stop of 70 min; for distilled arms see §7. Records are flushed after every photo.
- **Out of GPU memory in a gradient pass or in training:** the pass restarts, or the step is retried, with checkpointed blocks, which give the same values; this is logged.
- **Selftest (CPU, before the freeze):** `selftest.py`, 53 checks, all pass.

## 9. Compute, storage, records
- **Compute:** iLab Slurm, one GPU (ilab3, RTX 4500 Ada, 24 GB).
  - **Smoke runs:** `--smoke` uses 4 calibration photos for every set (no held-out photo is read) and 10 distillation steps on 4 calibration-drive photos and their mirrors. They check the gates, the pipeline and the timings; their numbers are used for nothing else. Record in `review/SMOKE.md`.
  - **Main run:** Slurm limit 75 min, hard stop 70 min.
  - Pinned to ilab3 (`#SBATCH -w ilab3`), as X32, so that the full arms of both runs are on the same card.
  - Expected: about 13 min of untrained arms and the ViT-B/ViT-S rows, about 9 min per distilled arm (5 arms ≈ 45 min) and about 7 min fixed, so about 65 min.
  - Total ≤ 0.21 h of smoke runs (five, ≈ 2–3 min each) + 1.25 h = 1.46 GPU h, under the 1.5 cap.
- **Downloads:** MoGe-2 ViT-B (419,110,160 bytes) and ViT-S (140,550,416 bytes) from Hugging Face. Same licence as the ViT-L in use (cc-by-nc-sa-4.0), not gated. sha256 checked; stored in the cluster's shared weights cache, not in the repository.
- **Storage** (well under 2 GB; no depth maps or weights kept):
  - records.jsonl (one line per arm and photo), kd.jsonl;
  - fisher.json, saliency.npz, control.json, plan.json, kd.json, verdict.json;
  - logs.
- **Login name (team rule §11):** every remote output is piped through `sed -E 's/\bva[0-9]{3}\b/$USER/g'` on the cluster before it enters the repository. At each commit, `git grep -lwE 'va[0-9][0-9][0-9]'` must list none of X34's files.
- **Blocked actions:** a blocked action stays blocked (team rule §12). VO-Depth files are not edited.

## 10. Review and recount
- **Before the freeze:** one fresh reviewer reads these rules and the code (round 1 on the first draft; round 2 on this design).
- **After the run:** a blind recount of the verdict numbers only (conditions 1–3 and the floor on the distilled arms, and the control), by an agent with its own code, from records.jsonl and control.json.
- **Write-up:** RESULT.md gets:
  - the verdict, the table with its protocol, and the allocation profile;
  - the no-training read and the description;
  - the limits;
  - the X32 comparison, last.

## 11. Limits, stated before the result
- **Depth.** Block Fisher tracks depth (X32, relayed by the lead). If W-F's allocation fails or W-D wins, that is about this depth profile; the counts per block are printed.
- **Concentration.** W-F, W-D and W-R share one concentrated profile, while W-U spreads the cut. Condition 2 mixes order with concentration; W-D − mean(W-R) separates them.
- **Local estimates.** Saliency, compensation and W-C's repair use the full model's statistics, one unit at a time. Removing 25 % at once is far from local. The class token behind the metric scale shares the bias corrections with the patch tokens.
- **One recipe, one seed.** The recipe was fixed before any distilled number and is not tuned. Training noise across seeds is not measured. A W-R allocation trained once gives one draw.
- **W-C is not CORP** (§3): no query/key cut, our calibration photos, and my reading of the paper through a lookup.
- **One set, one model:** KITTI (development use) and MoGe-2 ViT-L. Distillation is on KITTI drives.

## 12. Known prior work (from memory and the lead's literature map; not checked further here)
- Optimal Brain Damage (LeCun et al. 1990);
- Taylor / Fisher unit pruning (Molchanov et al. 2017, 2019; Theis et al. 2018);
- head importance from the gradient of a head gate (Michel et al. 2019);
- post-training structured pruning of transformers with Fisher-based masks (Kwon et al. 2022);
- fluctuation-based pruning with bias compensation (FLAP, An et al. 2024);
- LLM-Pruner and SliceGPT;
- CORP (arXiv 2602.05243): width pruning of DINOv2-L with closed-form repair, NYUv2 depth level at about −35 % with no retraining. Per the lookup, those depth scores are probably median-scaled (§CORP_METHOD).

X34 claims no novelty. It asks whether these standard signals, and the owner's per-block "where learning happened" allocation, choose heads and units on this metric-depth model better than uniform, inverse and random choices, after the same distillation as the other families.
