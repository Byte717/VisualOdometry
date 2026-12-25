# X35: loops plus low-rank deltas, distilled (MoGe-2 ViT-L, frozen base)

Written 2026-12-25 before any model number of X35. Frozen at the commit that adds this folder, after one fresh reviewer (`review/REVIEW.md`). X35 is one branch of the owner's deep dive on "backward threading" compression; the brief came from the team lead (session TEAM LEAD).

**What was known before the freeze.** X32's result (db6c70f, relayed by the lead):
- a 24.8 % cut without training wrecks MoGe-2 in every arm (best 3.1× full AbsRel_K; X32's loop arm B 9.6×);
- the Fisher score tracks block depth, so its lowest blocks are the earliest ones, the costliest to remove;
- the frozen loop's fitted scalars are ≈ 0, so it is barely better than skipping.

On the lead's request this led to:
- one description arm, L-C (§2);
- the shared recipe `DISTILL_RECIPE.md` (2c20b04, updated at this freeze; §3).

No X35 number was seen.

Code in `code/`:
- `x35.py` is the job and the probe;
- `x32.py` is a verbatim copy of X32's frozen `x32.py` (sha256 377f11dd…f28), whose loader, metrics, loop rule, scalar fit and written-out K depth are reused unchanged;
- `analyze.py` computes the marks;
- `selftest.py` runs the CPU checks;
- `job.sbatch` and `probe.sbatch` run it on the cluster.

`sample.json` is X32's (sha256 47679ab0…fd18). No X32 file is edited.

## 0. Question
The owner's "thread back": remove low-signal blocks of the encoder and, in their place, re-run earlier blocks (X32 §0: a loop at fixed depth is weight tying that only looks backward). X35 asks two things:
1. **Recovery:** with a small low-rank delta at each re-used position, fitted by distillation from the full model, how much of the loss does the loop recover at −25 % of the encoder parameters net and no quantization?
2. **Does the loop do work?** Is it better than simply skipping the blocks, when the same delta budget goes on neighbouring kept blocks?

Every arm here is trained, with the same recipe and budget.

## 1. Model and photos
- **Model:** MoGe-2 ViT-L (`microsoft/moge-2-vitl`, sha256 3eefd4ab…cd5), frozen; only the DINOv2 backbone ("the encoder", 24 blocks) is changed. Neck and heads are untouched. 3600 tokens.
- **Held-out:** X32's 200 photos from the 21 KITTI drives of 2011-09-26, MoGe benchmark cut 750×375. KITTI is an exposed set, so this is a development use.
- **Calibration:** X32's 64 calibration photos, from the 7 drives not recorded on 09-26. They give the scalar fits and L-C's removal costs. Their depth truth is used only for L-C's costs, as X33 uses it.
- **Distillation:** all 165 KITTI benchmark photos of those 7 calibration drives (23–24 per drive; the 64 are among them), each also mirrored left-right, giving 330 inputs.
  - The depth truth of the training photos is deleted after loading and never used.
  - Their intrinsics are used (the K-mode depth needs the true focal).
  - No held-out drive and no 09-26 drive is used for training or for any choice.
- **Known limit:** drives of other days may pass through the same streets as the held-out drives (X32 §1). Distilling on KITTI flatters a KITTI test; this is said beside every number.

## 2. Arms and parameter arithmetic
**Count.** Every arm removes 7 blocks and adds 7 rank-105 deltas, each on the four matrices (qkv, proj, fc1, fc2) of one block. One block has BT = 12,598,272 parameters. A rank-r delta on the four matrices costs r·(4096+2048+5120+5120) = 16,384·r.

| quantity | value |
|---|---|
| backbone P_bb | 304,368,640 |
| removed: 7 × BT | −88,187,904 (−28.97 %) |
| deltas: 7 × 105 × 16,384 | +12,042,240 (+3.96 %) |
| loop scalars: 7 × 2 (loop arms only) | +14 |
| **loop arms** | **228,222,990: −25.018 % of the backbone**, −24.68 % of MoGe's encoder module (308,567,040), −23.34 % of the whole model (326,209,221) |
| skip arms | 228,222,976 (−25.018 %) |

- r = 105 puts the net cut closest to 25 % (r = 106 gives −24.98 %).
- Gate G2 enforces the brief's ±0.5 % of the backbone, with counts taken from the modules each arm runs (shared blocks counted once).
- 6 blocks removed would leave room for rank 10 only. 7 blocks "pay for the deltas", as the brief asked.

**Mechanism.**
- **Loop arms (L-):** each maximal run of removed blocks is filled exactly as X32's arm B fills it (`feedback_seq`). The position re-runs the block(s) just before the run, cycling if the run is longer than what precedes it.
- **The re-run block at a looped position j** gets:
  - its own delta: W + B_j·A_j on the four matrices;
  - X32's two branch scalars: x ← x + a·attn(x); x ← x + m·mlp(x).
- **The scalars' starting value** is X32's greedy least-squares fit on the 64 calibration photos. Before distillation, a loop arm is therefore X32's arm B mechanism at 7 blocks.
- **Skip arms (S-):** the same blocks are removed and their positions become the identity. Each removed position's delta goes on a neighbouring kept block, at that block's own position: in increasing order of j, each removed position takes the nearest kept block not yet taken (distance |k − j|, ties to the lower block).
  - So every delta sits on its own block, with the same rank, starting value and learning rate as in the loop arm.
  - A single removed block j gives its delta to j − 1, the block the loop re-runs, so **S-U is exactly L-U minus the extra passes**.
  - For L-F's run 1–7 the deltas go on blocks 0, 8, 9, 10, 11, 12, 13. That is the brief's "neighbouring blocks". The reviewer rejected the first draft, which stacked all seven on block 0 as one rank-735 delta: one block would have received 7× the per-step change, which risks a badly trained control.

| arm | role | removed | what runs there | taps removed |
|---|---|---|---|---|
| full | reference | — | — | — |
| **L-F** | verdict (the owner's arm) | 1–7: the 7 lowest X32 Fisher scores without block 0 (X32 run1 `fisher.json`, sha256 b8caf9fd…404; order 2, 0, 5, 1, 7, 3, 4, 6, 11, …) | positions 1–7 all re-run block 0 (the run is longer than what precedes it) | 5 |
| **S-F** | verdict (does the loop work?) | as L-F | identity; deltas on blocks 0, 8–13 | 5 |
| **L-U** | verdict (uniform) | 2, 6, 9, 12, 15, 19, 22: spread evenly over 1–22 with no tap, as X32's C_B | each re-runs its predecessor | none |
| **L-R0/1/2** | verdict (random) | {2, 4, 5, 10, 11, 19, 23}, {5, 6, 10, 11, 18, 20, 22}, {1, 4, 8, 9, 13, 14, 19}: 7 of 1–23 drawn with `default_rng([20261225, 35, s])`, as X32's E_B (the owner's "random"; taps allowed) | loop | 5, 11, 23 / 5, 11 / none |
| L-C | description (lead's request) | the 7 blocks of 1–23 with the lowest removal cost on the 64 calibration photos (X33's definition: cost_i = mean over photos of AbsRel_K with block i skipped − AbsRel_K full; ties to the lower block). Chosen in the job before any arm; the costs are saved. | loop | printed |
| S-U | description | as L-U | identity; each delta on the predecessor | none |
| CTRL | positive control (§4) | as L-U | loop, against a planted teacher | none |

**The L-F degeneracy, stated before the result.**
- X32's Fisher score ranks the first eight blocks lowest, so L-F's loop is block 0 run eight times in a row, with 7 low-rank variants of it.
- X32 found these to be the costliest blocks to remove, so L-F may be the worst choice of the five.
- The rule is the brief's and is not changed.
- L-C shows what a cost-chosen loop gives; S-U against L-U asks the loop question at scattered positions. Both are description.

## 3. Distillation: the shared recipe, the same for every arm
The recipe is `DISTILL_RECIPE.md`, shared with X32b and X34. In short:
- **Teacher:** the full model, frozen, fp32 with TF32 off. Its K-mode depth on the 330 inputs is cached once: ln d_K and validity (MoGe mask > 0.5, finite, > 0). The control's teacher is the planted model (§4), cached the same way.
- **What trains:** the deltas (A_j, B_j) and, in loop arms, the 14 scalars. Every other parameter and buffer of the model stays frozen; the job checks the whole state dict bit-identical after every arm.
- **Start:**
  - B_j = 0, so every delta starts at 0;
  - A_j ~ N(0, 1/n), from a generator seeded by (20261225·100 + j), identical in every arm that removes j, loop or skip;
  - loop scalars start at X32's fit.
- **Loss:** for each input, the mean over teacher-valid pixels where the student's d_K is finite of (s(d_K,student) − ln d_K,teacher)².
  - s(d) = ln d for d ≥ 0.1 m; below that, its tangent ln 0.1 + (d − 0.1)/0.1. This way pixels the student puts at ≤ 0 still get a gradient, where X32 §8's plain log would drop them; the evaluation scores those pixels at 1e-3 m. This is a reviewer fix.
  - d_K is MoGe-2's K-mode depth: the true focal, MoGe's shift solver, and the implicit-function gradient of the shift (`x32.k_depth`, `implicit=True`).
  - The fraction of pixels below 0.1 m is logged every 50 steps.
- **Optimizer:**
  - AdamW, β (0.9, 0.999), ε 1e-8, no weight decay;
  - learning rate 3e-4 for the deltas, 3e-3 for the scalars;
  - linear warm-up over 50 steps, then cosine to 0;
  - gradient-norm clip 1.0, batch 1.
  - A step with no usable pixel or a non-finite gradient is skipped and counted.
- **Precision:** bf16 autocast in the network while training; parameters, optimizer, loss and K depth in fp32. Every evaluation is fp32 with TF32 off, as X32's.
- **Order:** one fixed sequence of (photo, mirror) pairs, from seeded permutations of the 330 inputs (`default_rng([20261225, 3])`). Every arm, the control included, uses the same sequence.
- **Steps:** N = 1300 per arm (the shared recipe's fixed value), about 3.9 passes over the 330 inputs.
- **Budget:** 9 trainings (control, 6 verdict arms, L-C, S-U), all with N steps. Distillation ≈ 9 × 1300 × 0.238 s + 2 caches ≈ 50 min ≈ 0.83 GPU h (cap 1.2).

### 3a. Probes (gates and timings only; no loss, no metric seen)
**probe1** (Slurm 2109613, ilab3, 1 min 7 s; `logs/probe1.out.txt`; x35.py sha 967ca911…):
- G0, G0c, G2 (all arms) and G1b passed. G3 was 0.0.
- Timings:

| item | time |
|---|---|
| teacher (fp32 forward + K depth) | 0.310 s |
| L-F training step | 0.238 s (peak 8.4 GiB) |
| S-F training step | 0.189 s (peak 7.4 GiB) |
| evaluation, loop arm | 0.336 s per photo |
| evaluation, skip arm | 0.268 s per photo |
| evaluation, full | 0.331 s per photo |

From these the first draft set N = 1600. After the lead's request (L-C, a removal-cost pass, the shared recipe) N became 1300.

**probe2** (Slurm 2109648, 1 min 10 s; `logs/probe2.out.txt`; x35.py sha 7552274f…, the post-review code):
- G0, G0c, G2, G1b (0.0), G3 (0.0) and G4 (0.0) passed.
- Timings:

| item | time |
|---|---|
| teacher | 0.307 s |
| L-F step | 0.232 s (8.4 GiB) |
| S-F step | 0.198 s (7.6 GiB) |
| evaluation, loop / skip / full | 0.328 / 0.264 / 0.322 s per photo |
| removal-cost pass | 5.04 s per calibration photo |

**Expected main run.**
- Fixed time F = 72 (loading) + 203 (caches) + 20 (calibration passes) + 322 (removal costs) + 245 (7 fits) + 66 (full) + 787 (6 loop arms × 2 stages) + 211 (2 skip arms) + 62 (control) + 5 (gates) ≈ 1993 s = 33 min.
- Training = 1300 × (7 × 0.232 + 2 × 0.198) ≈ 2626 s = 44 min.
- Total ≈ 77 min against the 82 min hard stop. The six verdict arms finish at about 63 min.
- After probe2, x35.py is unchanged (same sha256). Only analyze.py, selftest.py and job.sbatch changed, in round 2 of the review.

## 4. Positive control (can fail)
The brief: "distil a planted model whose removed block equals the preceding block exactly; its loop must recover the full model's error". A planted model with an exact copy is already matched by the zero-delta loop, so it tests only the wiring. Gates G1b and G3 do that.

**The control that can fail.** The planted teacher M′ is the full model in which each position j ∈ {2, 6, 9, 12, 15, 19, 22} runs a copy of block j−1 (its norms, biases and LayerScale), with matrices W_{j−1} + T_j. Here T_j is the rank-105 SVD truncation of W_j − W_{j−1}.
- **Representable:** M′ is exactly what the L-U loop with deltas B_j·A_j = T_j and scalars 1 computes (gate G3).
- **But not given:** the control student starts from zero deltas, with scalars fitted against M′'s stream. It is distilled from M′'s cached outputs with the same recipe, steps and order as every arm.

**Measured on 63 held-out photos** (the first 3 of each drive in `sample.json`):
- d = mean over GT-valid pixels where M′'s depth is finite and > 0 of |ln d_K,student − ln d_K,M′|. The student's bad values count at 1e-3 m; M′'s bad pixels are left out, as the loss leaves them out (reviewer fix). M′'s own bad fraction is reported.
- AbsRel_K of M′, of the student before, and of the student after.

**Passes only if both hold:**
1. **Distance:** d_after ≤ 0.5 · d_before, and the drive-clustered interval of d_before − d_after lies above 0.
2. **Error (the brief's "recover the error"):** either
   - the recovery (AbsRel_before − AbsRel_after)/(AbsRel_before − AbsRel_M′) is ≥ 0.5 with its interval above 0; or
   - the interval of AbsRel_after/AbsRel_M′ lies inside [0.90, 1.10]. This second form covers a planted gap too small to measure as a recovery. It is two-sided so that a student that starts better than M′ and stays there does not count (round 2).

**If the control fails,** the recipe cannot recover even an exactly representable low-rank gap at this budget, so no mark is given (CONTROL FAILED).

## 5. Metrics, noise and marks
**Per photo**, for U (camera not given) and K (true camera given), as X32 §4:
- AbsRel over valid pixels;
- e = median ln(d/d*), reported as mean |e| ("mean |ln scale|");
- raw metric depth, no alignment. Values that are not finite or are ≤ 0 are set to 1e-3 m and counted.

Also, description only: d_ref = mean |ln d_K − ln d_K,full| over GT-valid pixels where the full model is valid, the distance to the teacher.

- **Primary:** AbsRel_K of each arm *after* distillation, as the mean over the 200 photos.
- **Noise (X32's rule):** paired, clustered by drive. 10,000 redraws of the 21 drives with replacement, seed 20261225, percentile 95 % interval. Every statistic is a ratio of drive sums.

**Marks** (`analyze.py`, in this order):
1. **NOT DECIDED:** any of the following:
   - full, or L-F, S-F, L-U, L-R0–2 before or after, is missing or incomplete (a run cut off);
   - a verdict arm or the control is not in `plan.json`'s finished arms, or skipped more than 2 % of its N steps.
2. **CONTROL FAILED:** the control is missing or fails §4. Numbers are description only.
3. **UNINFORMATIVE:** L-F and S-F are both wrecked after distillation (AbsRel_K ≥ 3 × full's, or > 1 % bad K pixels; X32's floor).
4. **KILL:** either
   - **K1:** the interval of AbsRel_K(L-F) − AbsRel_K(S-F) includes 0 or lies above it (L-F within noise of S-F, or worse: the loop does no work beyond skipping); or
   - **K2:** the interval of AbsRel_K(L-F) − mean_s AbsRel_K(L-R_s) includes 0 or lies above it (L-F within noise of random, or worse). "Noise" here is the drive-clustered interval of L-F against the per-photo mean of the three L-R arms. It does not include the spread between random draws; the three seeds' values are printed beside it.
5. **PASS:** not KILL, so L-F beats S-F and the random mean beyond noise, and 1 − AbsRel_K(L-F)/AbsRel_K(L-U) ≥ 0.10 with its interval above 0.
6. **NEITHER:** anything else.

**How this reads the brief.**
- PASS and K1 cannot both hold: "L-F beats S-F" means the interval lies below 0.
- The brief's PASS does not name L-R. Because KILL comes first, a PASS also needs L-F beyond the noise of random.
- The marks are about the owner's Fisher-chosen loop. Whether the loop works (L vs S) and whether the choice works (F vs U vs R vs C) are also reported separately.

**Description only, never marks:**
- every arm before and after;
- arm/full with its interval ("little loss" only if the upper bound is ≤ 1.10, X32's bar);
- recovery = (before − after)/(before − full) with its interval;
- L-U − S-U;
- L-C − L-F, and L-C's removal costs;
- L-F − S-F before distillation;
- whether L-F is below every L-R seed;
- U-mode AbsRel through the same computation;
- d_ref, the fitted and final scalars, ‖B_j A_j‖_F per position after training, and the training curves (`train.jsonl`, every 50 steps: loss, gradient norm, fraction below 0.1 m, skipped steps);
- X32's arm B (6 blocks, 2 fitted scalars, no distillation) and its B0 (skip) beside L-F and S-F before distillation, taken from X32's records.

## 6. Gates (in the job; a failure stops it)
- **G0:** the sha256 of `sample.json` and `x32.py`; the weights' sha256 (X32's loader); a fresh output folder. `job.sbatch` also checks the frozen sha256 of `x35.py` and `analyze.py` before it starts.
- **G0b:** taps = (5, 11, 17, 23).
- **G0c** (required in the main run): the X32 Fisher file's sha256, and that its 7 lowest blocks without block 0 are 1–7.
- **G0d:** 165 training photos and 200 held-out photos were loaded.
- **G1b:** the position wrapper with a zero delta and scalars 1 reproduces the full model's K depth on held-out photo 1 to ≤ 1e-6 relative.
- **G2:** every arm's count from its modules equals §2's formula and lies within 25 % ± 0.5 % of the backbone. L-C is checked once it is chosen.
- **G3:** the planted model equals the loop with deltas set to T_j and scalars 1, K depth to ≤ 1e-5 relative. This is the brief's "removed block equals the preceding block" in exact form.
- **G4:** in the removal-cost pass, replaying the cached prefix gives the same AbsRel_K as recomputing it (calibration photo 1, block 12 skipped), to ≤ 1e-6.
- **After every arm:** the model's whole state dict is bit-identical to the start.
- **Selftest (CPU, before the freeze):** `selftest.py`, 57 checks, all pass. Among them:
  - a toy control in which distillation closes a planted gap;
  - a toy skip arm whose deltas learn;
  - the soft log;
  - the replayed prefix;
  - every mark outcome, including the skipped-steps rule.

## 7. Compute, storage, records
- **ilab3 Slurm** (RTX 4500 Ada), one job at a time:
  - probe1 1.1 min and probe2 (§3a);
  - main run limit 86 min, program hard stop 82 min (an arm is not started if elapsed + 1.2 × the last arm's time would pass it).
  - Total at the limits ≤ 1.48 GPU h (cap 1.5).
- **Arm order:** full, CTRL, L-F, S-F, L-U, L-R0, L-R1, L-R2, L-C, S-U. A cut-off run loses the description arms (S-U, then L-C) first; a missing verdict arm gives NOT DECIDED.
- **Storage:** on the cluster under `/common/users/$USER/vo/results/x35/`:
  - records.jsonl (one line per arm, stage and photo; flushed per photo);
  - train.jsonl, plan.json and removal_costs.json;
  - the trained deltas `deltas_<arm>.pt` (≈ 48 MB each, ≈ 0.45 GB in all).
  - Under 3 GB. Records and logs come into this folder; the deltas stay on the cluster.
- **Login name (§11):** every remote output is piped through `sed -E 's/\bva[0-9]{3}\b/$USER/g'` on the cluster before it enters the repository. At each commit, `git grep -lwE 'va[0-9][0-9][0-9]'` must list none of X35's files.
- **Blocked actions:** a blocked action stays blocked (§12). Nothing is pushed.

## 8. Review and recount
- **Before the freeze:** one fresh reviewer read these rules and the code (`review/REVIEW.md`, with what was done for each finding).
- **After the run:** a blind recount of the mark numbers only (K1, K2, P1 and the control), by an agent with its own code from records.jsonl.
- **Write-up:** RESULT.md has the arms before and after, the marks, the gap left to the full model, and X32's arm B beside them.

## 9. Limits, stated before the result
- **One training seed per arm.** The drive-clustered interval does not include seed-to-seed training noise; it is not measured.
- **One recipe.** The learning rates, steps and loss were chosen before any number and not tuned. A different recipe could change every arm. The control says only whether this recipe can recover a representable gap.
- **L-F is degenerate** (§2). The L vs S comparison at the Fisher choice is about block 0 re-run. S-U vs L-U covers the scattered case and L-C the cost-chosen case; both are description.
- **Compute is not parameters.** Loop arms run 24 block passes (the full model's FLOPs, plus the deltas). Skip arms run 17, so they are cheaper per photo. Marks are at equal parameters.
- **KITTI only**, with distillation on KITTI (§1). No claim of generalisation.

## 10. Known prior work (from memory, unverified; novelty questions go to the team lead)
Recurrent or looped transformers and depth re-use with per-iteration LoRA ("relaxed recursive transformers"), layer dropping with LoRA healing, ALBERT-style tying, and distillation-based compression of ViTs are all published. X35 claims no novelty. It asks whether the owner's loop, with these deltas and this budget, recovers MoGe-2's depth on this split, and whether it beats skipping.
