# X38 P2: the two trainer safety checks before P3 (rules, written before any number)

**Status:** pre-registration by engineer Y2, 2026-12-29, **v3.1: the lead's decisions on the review (`P2_REVIEW.md`, F1 to F5) applied, and
the lead's last change before the freeze (harm guards fail only when harm is shown); for the lead's freeze**. Nothing in sections 5 to 7 has run on dev photos; no student exists. Not committed. **Frozen** once the lead records the commit
and the sha256 of this file and of the code in section 10.

**Lead decisions on the review (2026-12-29):**
- **F1:** P2(a) runs 500 steps. Its gate is weight identity within bf16 resolution (saved EMA and raw weights; max |Δ| reported) **and** a dev
  drift median |Δ ln depth| ≤ .001 on the ranking tier. The ±2% band and the stored-label fallback are dropped.
- **F2:** before training, a shifted-B control B + k is scored, with k = the median log-scale offset of L's labels over B's on the training
  pool (never dev). The primary (b) mark is the residual closure f_res = (E_B+k − E_S) / (E_B+k − E_L) ≥ .5, with place-redraw intervals and the
  seeds averaged. Raw f is reported. If E_B+k − E_L is not clearly > 0, (b) is UNREADABLE and P3 proceeds with that caveat.
- **F3:** two seeds of P2(b) always, paid for by F1's savings; the total stays ≤ 18 GPU-h.
- **F4:** harm guards for P2(b), gated, on camera-K size error, AbsRel (U), aligned AbsRel (shape) and δ1 (U). K stays in P2(b)'s evaluation.
  - **v3.1 (lead, last change before the freeze):** a guard fails only when harm is **shown**. That means the student is worse than the
    untouched B by more than 2% relative at the point, **and** the interval of the worsening excludes 0.
  - A point worse by more than 2% whose interval includes 0 reads "harm not excluded": reported, not gating.
  - Non-inferiority (upper end ≤ 2%) is reported on a separate line.
- **F5:** `p2_closure.py` reports UNREADABLE when the denominator's interval includes 0, with tests (planted closure, planted constant shift,
  zero gap).

**Rulings on v1 that still hold:** P2(a') is dropped; the cap is 18 GPU-h with a stop rule (§11); pools are web photos only (§3). The
near-margin rule of v2 no longer has anything to act on: (a) has no band, and (b) always has two seeds.
Review findings F6 to F8 were not part of this round. Two cheap pieces are included: the PC5 control (§7) and a sha256 print of every
student file (`p2_eval.sbatch`).

**Sources:** `PROJECT_CONTEXT/plans/NEXTGEN/PLAN.md` §4 (P2 row) and §5; `STATE.md`; `code/nextgen/DEV_TIER.md` (rules 1 to 6, §4 marks and
power); `code/nextgen/DEV_MANIFEST.md` (the frozen manifest); `experiments/X41_comparators/RESULT.md` (B vs L on the six benchmarks);
`code/nextgen/TRAIN_SPEED.md` (P2(a) fixed point, decay toward init, throughput and memory); `P2_REVIEW.md`; the lead's decisions of
2026-12-29 (checkpointing off at batch 2 per GPU; tokens up to 3,600; no frozen blocks).
**Code:** `code/nextgen/train_student.py`, `train.sbatch`, `configs/{base,p2a_selfdistill_vitb,p2b_vitl_to_vitb}.json`; `evaluate.py` and
`judge.py` (Y3); `p2_eval.sbatch`, `p2_closure.py`, `p2_offset.py` and `p2_identity.py` (Y2, written for P2).

## 1. Questions, and the decision they serve
PLAN §4: P3 (the pilot, ≤ 120 GPU-h) starts only when both checks pass; otherwise the recipe is fixed first.
- **(a) Identity.** Trained toward itself with the online frozen teacher, MoGe-2 ViT-B sits at an exact fixed point: every loss term is 0 and
  the gradient norm ≤ 3e-16 (TRAIN_SPEED.md; probe drift exactly 0 over 165 real steps).
  - So (a) checks the zero-gradient chain: DDP, the optimizer with decay toward the initial weights, EMA, checkpoint, the evaluation's student
    loader and the dev evaluation.
  - It does **not** test the data or the recipe under real gradients.
- **(b) Capacity, and no shown harm under real gradients.** Trained on MoGe-2 ViT-L's stored U labels for 2,000 steps × 32 views:
  - **(b1)** Does the ViT-B close ≥ 50% of the gap to ViT-L that remains once B is given L's global log-scale offset? A student that learns
    only that constant closes 0 of it.
  - **(b2)** Does the training do shown harm, i.e. leave the ViT-B clearly more than 2% worse than it started, on camera-K size error,
    AbsRel, shape or δ1?
  - P2(b) is also the check of the stored-label path (labels at 512 px, warp crops, token count) that every P3 arm uses.

## 2. Arms
| run | config | steps | targets | role |
|---|---|---:|---|---|
| `p2a_s0` | `p2a_selfdistill_vitb.json` | 500 | online: a frozen copy of the initial ViT-B on the exact training view | (a), gated |
| `p2b_s0`, `p2b_s1` | `p2b_vitl_to_vitb.json` (s1: `--set seed=1`) | 2,000 | stored `moge2` (MoGe-2 ViT-L) U labels | (b1) and (b2), gated |
| `B+k` | none: `vitb_init`'s dev records with each photo's signed e shifted by k | — | — | the reference of (b1) |

- The two configs differ only in `target` and `steps` (test `test_configs_load_and_arms_differ_only_in_target`).
- `p2a_stored_vitb.json` (the dropped (a')) stays in the tree as a diagnostic config, marked "NOT RUN in P2".
- **Online targets (F1):** a pseudo-label sample whose teacher mask has fewer than 64 px gets weight 0, never its stored label.
  - In `train_student.online_targets` it gets label type `skip`, with no loss term and no focal term.
  - It is logged as `online/zero_weight_frac`. `online/stored_frac` now counts only ground-truth samples, which keep their truth (none in P2).
  - Tested in `test_online_teacher_is_an_exact_fixed_point`.

## 3. Data
- **Root:** `$NG` = `/freespace/local/$USER/ng` on ilab3.
- **Photos:** image shards 0 to 98. Shards 0–58 are Open Images V7 (59,000 photos); shards 59–98 are Wikimedia Commons (40,000; shard 59
  also holds 448 Open Images photos).
- **Web photos only.** The source in `configs/base.json` sets `shards = [0, 98]`; both P2 configs and every P3 pseudo-label arm inherit it.
  - That keeps out X38a's C1 shards (900000–900012 and 950000–950001), which live under the same root (test `test_source_shard_span`).
  - C1 training shards are used only by arms that need truth (the GT-only control and any GT arm), never by the default pool.
- **Pool rule** (`train_student.StudentData`, applied in this order):
  1. `split == 'train'`. The `dev_holdout` photos (2% of photographers, ACQUISITION.md §9) are never trained on.
  2. Not in `$NG/manifests/excluded_after_shard.txt` (late dedupe against the dev photos: 207 web photos within 10 bits pHash, X38a 2.5).
  3. Not excluded by the dev manifest's `exclude_from_training` families or sites (web photos carry no family: checked, drops nothing).
  4. Has both `moge2_U` and `moge2_vitb_U` labels (`pool_teachers`).
  5. The first 25,000 in the trainer's fixed hash order.
  - So all three runs train on the **same** 25,000 photos, and k is computed on the same photos. The `run_info.json` `pool_digest` of the
    three runs and the `pool_digest` in the k file must all be equal (§7).
- **Launch condition (fixes the pool):** `moge2_U` and `moge2_vitb_U` are complete for shards 59–98, and no labelling job is writing them.
  - At about 07:20 on 2026-12-29, `moge2_vitb_U` was writing shard 62.
  - k, and then every run, read the same label state.
  - The pool counts (eligible, kept, dropped by reason) go into `P2_RESULT.md`.

## 4. Recipe (common to all runs; `configs/base.json` at the frozen commit)
- **Start:** `microsoft/moge-2-vitb-normal` (sha256 `16b8110e…`, checked at load), all weights trained.
- **Optimizer:** AdamW (fused on CUDA).
  - Layer-wise LR decay 0.85; lr 5e-5 for the head, 1e-5 for the encoder.
  - Warm-up 200 steps, then cosine to 0.1 × the peak, over the run's own steps.
  - Gradient clip 1.0.
  - Weight decay 0.01, decoupled and pulled toward the initial weights (`optim.decay_to: init`).
- **EMA:** decay 0.999 with warm-up.
- **Loss:** MoGe-2 recipe B with Huber β 0.03, mask BCE margin 0, and the fast alignment solvers (exact minima, ties evaluated once).
- **Batch:** 32 views per step: 2 GPUs (DDP) × batch 2 per GPU × 8 micro-steps. Steps: 500 for (a), 2,000 for (b).
- **Precision and memory:** no activation checkpointing; bf16 encoder; fp32 neck and heads.
- **Views:** area 150k–450k px; tokens 1,200–3,600; MoGe's warp crops; aspect bucketed.
- **Seeds and logging:**
  - Seed 0, and seed 1 for `p2b_s1`.
  - Checkpoints every 250 steps (resumable).
  - Probe every 100 steps on 16 in-pool photos: drift from the initial model, and distance to the targets.

## 5. Evaluation
- **Tier:** the frozen dev manifest `$VO/ng_dev/manifest.json`, sha256 `0c64d07b9aaae55a197d1da6afb9d0b8e7d2eb706c6b2bc4fd8863798c4c2174`.
  - Role `rank` only: ZEDD, RELLIS-3D, FIORD, InSpaceType, CARLA, Infinigen and ORAD-3D (446 places, 3,029 photos).
  - The report tier and the seven benchmarks are **not** read by P2.
- **Runner:** `evaluate.py` (Y3) through `p2_eval.sbatch` on ilab3 (1 GPU per job).
  - Settings: frame W (whole photo), level top (3,600 tokens), fp32 as `models.py` runs MoGe-2.
  - Camera K exists on six sets; InSpaceType has none.
- **Models evaluated** (record name: spec, photos, cameras):
  - `vitb_init`: `student:$MOGE2_VITB --key=model`, all photos, U and K. The untouched ViT-B through the **same student loader** as the trained
    runs. It is the reference of (a), the B of (b) and the base of B+k.
  - `moge2`: the `models.py` name, all photos, **U only**. It is the L of (b1). No gated mark reads L with K, and the cap leaves no room.
  - `moge2_vitb_parity`: `moge2_vitb` (`models.py` name), `--part=0/20` (every 20th block of 20 photos per set, about 5%), U and K. Parity
    check only.
  - `p2a_s0`: `student:$NG/runs/p2a_s0/checkpoints/00000500.pt --key=ema`, `--part=0/20`, U and K.
    - The weight identity is (a)'s main gate; the dev drift on the same 5% subset confirms the evaluation path.
  - `p2b_s0`, `p2b_s1`: `student:$NG/runs/<run>/checkpoints/00002000.pt --key=ema` (the EMA at step 2,000), all photos, U and K.
  - `B+k`: no evaluation job. `p2_closure.py --k` shifts `vitb_init`'s per-photo signed e by k. A depth map scaled by e^k shifts the
    per-photo median log ratio e by exactly k.
- **Marks** (DEV_TIER §4; X22's per-photo `e` = median ln(pred / truth) over the measured pixels):
  - size error |e|;
  - AbsRel;
  - aligned AbsRel (shape);
  - δ1;
  - boundary F1, reported only where the truth is dense.
- **Counting** (`judge.py`, imported by `p2_closure.py`): photos equal within a place, places equal within a set, sets equal.
  - Intervals: 95%, from 10,000 redraws of whole places within each set, seed 20261223, the same draws for every column.
  - A set enters a mark only if every column has a valid map for ≥ 99% of its photos.
  - **Seeds averaged:** `p2b_s0+p2b_s1` is the per-photo average of the two seeds, and the interval holds place noise only. Each seed is
    also read alone.

## 6. Marks and decisions
Every student mark is read on the EMA (step 500 for (a), 2,000 for (b)), on the ranking tier, frame W.

**(a), gated: identity.** PASS only if both hold:
1. **Weights** (`p2_identity.py`, run at the end of the p2a job by `train.sbatch` with `IDENTITY=1`):
   - Scope: the raw weights (`model`) and the EMA (`ema.shadow`) of `checkpoints/00000500.pt`, every tensor.
   - Rule: |θ − θ0| ≤ 2⁻⁸ max(|θ0|, 1e-6), i.e. half a bf16 step relative to the initial weight, with a floor for weights at 0.
   - No tensor missing or extra.
   - Reported: max |Δ|, max relative |Δ| and the worst tensor.
2. **Dev drift** (`p2_closure.py --drift=p2a_s0:vitb_init`): the median over the photos of |e_p2a − e_init| ≤ .001, on camera U and on
   camera K separately. That is the per-photo shift of the median log depth ratio, i.e. |Δ ln depth| at the median.
- Otherwise **FAIL**.
- **Prediction:** max relative |Δ| far below 1e-6 (AdamW turns the 3e-16 gradients into steps of about lr × 1e-8), and drift 0 on every
  photo. A max relative |Δ| above 1e-6, or any drift above 0, does not change the mark. Its cause is found and written down before P3 starts.
- **Worked example:** θ0 = 0.0213 gives a tolerance of 2⁻⁸ × 0.0213 = 8.3e-5. A change of 1e-11 passes; a change of 1e-4 fails. A dev median
  |Δe| of .0004 passes; .0015 fails.

**(b1), gated unless UNREADABLE: residual closure.**
- f_res = (E_B+k − E_S) / (E_B+k − E_L), with:
  - E = size error, camera **U** (X41: the B → L gap is a camera-U gap; with K, ViT-B equals ViT-L on the six benchmarks);
  - S = `p2b_s0+p2b_s1`, seeds averaged; L = `moge2`.
  - B+k = `vitb_init` with every photo's signed e shifted by k, where k = the median over the 25,000 pool photos of o_i. o_i = the median,
    over the pixels valid in both labels, of logd(moge2_U) − logd(moge2_vitb_U) (`p2_offset.py`; training photos only, no dev photo).
- **UNREADABLE** when the interval of E_B+k − E_L does not lie above 0. This is known at step 1, before any training.
  - **What it means:** on this tier, L's advantage over B is not distinguishable from a single constant: the log-scale offset between L's and
    B's labels on the training photos. A student could match L on dev by learning that constant alone. So the tier cannot show whether the
    recipe transfers anything from L beyond a global rescale.
  - **Then** (b1) gates nothing, and P3 proceeds with this caveat, written into the P3 rules: "P2 did not show that the stored-label recipe
    transfers per-photo information beyond a global log-scale offset". (b2) still gates.
- **PASS:** f_res ≥ .5 and its interval's lower end > 0. **FAIL:** otherwise.
- **Worked example:** E_B = .150, E_B+k = .140 and E_L = .130, so the residual gap is .010.
  - E_S = .134 gives f_res = (.140 − .134) / .010 = .60, a PASS if the lower end is above 0. Its raw f = (.150 − .134) / .020 = .80.
  - A student that learnt only the constant has E_S = .140: f_res = 0, a FAIL, even though its raw f = .50.
- **Reported, not gated:**
  - raw f = (E_B − E_S) / (E_B − E_L);
  - f_res per seed (NEXTGEN's first measured seed spread, which P3's power analysis needs);
  - f_res with each set left out, and per set;
  - the signed mean e per set of B, L and S;
  - the gains of L and S over B and over B+k.

**(b2), gated: harm guards.** S = `p2b_s0+p2b_s1` (seeds averaged) against `vitb_init` (`p2_closure.py --guard`).
- Relative worsening: w = 100 (S / B − 1) for size error, AbsRel and aligned AbsRel, and w = 100 (1 − S / B) for δ1.
- The four guards:
  - camera-K size error (the six sets with K);
  - AbsRel, camera U;
  - aligned AbsRel, camera U;
  - δ1, camera U.
- **A guard FAILS only when harm is shown** (v3.1): w's point > 2% **and** w's interval excludes 0 (lower end > 0). Otherwise it passes.
  - **"Harm not excluded":** w's point > 2% but its interval includes 0. Reported in `P2_RESULT.md`, not gating.
  - **Non-inferiority** (w's upper end ≤ 2%, "not more than 2% worse" shown): reported on its own line for every guard, not gating.
- A guard that loses two or more of its sets to the 99% rule is INVALID. InSpaceType does not count as lost for camera K, because it has no K.
- (b2) **FAIL** = any guard fails; otherwise **INVALID** if any guard is invalid; otherwise **PASS**.
- Each seed's w is reported too.
- **Worked examples** (AbsRel B = .100):
  - S = .104: w = +4.0%. At [+1.1, +6.9], harm is shown: **FAIL**. At [−0.8, +8.8], "harm not excluded": passes, reported.
  - S = .101: w = +1.0%. It passes at [+0.2, +1.8] (worse, but by less than 2%; non-inferiority shown) and at [−0.5, +2.4] (non-inferiority
    not shown).

**(b) as a whole:** PASS = (b2) PASS and (b1) PASS or UNREADABLE. Otherwise **(b) fails**.

**On fail, P3 does not start.**
- **(a):**
  - If the identity fails, find the tensors over tolerance (identity.json), then the first probe step with drift > 0 in `metrics.jsonl`.
    Suspects: DDP, EMA, the decay anchor, the data.
  - If the identity passes but the dev drift fails, the evaluation path differs from the init path. Compare with PC4 and the loader.
  - Fix the defect, write an amendment here, and run attempt 2 (`p2a_r2_s0`).
- **(b1) FAIL:**
  - Read the probe's `target_abs_log` over the steps. It is measured at 2,500 tokens on a 300k-px view, so it has a floor of about .045
    (review F7).
  - Read the signed mean e per set: did S move B's scale toward L's only, or more than that?
  - Changing the optimisation (lr, warm-up, steps) is the first suspect.
- **(b2) FAIL:**
  - Name the guard and the sets.
  - Evaluate the raw weights (`--key=model`) to separate the EMA from training.
  - Check whether L itself is behind B on that mark (`judge.py` on step 1's records, U marks).
- **For any failure:** the lead chooses the change, writes it here as an amendment before launch, and runs attempt 2. After two failed
  attempts of either check, the lead escalates (PLAN: "fix the recipe before anything else").
- Every attempt and every dev read is listed in `P2_RESULT.md`. Attempts beyond the first pass need budget beyond 18 GPU-h (§11).

## 7. Controls
A failed control makes the affected mark **INVALID**. It is not read until the cause is fixed.
- **PC1, done 2026-12-29 (Mac, stored X22 + X41 benchmark records, camera U, CPU).**
  - `p2_closure.py` reproduces X41's L-over-B gain exactly: +12.902% [+1.709, +22.680] vs X41's +12.9% [+1.7, +22.7].
  - With S := L it gives f = 1 [1, 1].
  - Raw design check: P(PASS) .013 / .120 / .469 / .871 / .983 at f = 0 / .25 / .5 / .75 / 1.
  - **Illustration of F2, not the dev result:** on the same six sets, B shifted by k' = .026 leaves a residual L-over-B+k gain of only +8.1%
    [−3.2, +17.9]. So it is UNREADABLE there, and the residual design check fails (P(PASS) .02–.04 at every f).
    - k' is the median of e_L − e_B over the benchmark photos, an offset of the predictions, not the training-pool k.
    - So on the benchmarks most of the B → L gap is a constant, and **(b1) may well be UNREADABLE on dev too**. Step 1 decides.
- **PC2, step 1: k and readability.**
  - `p2_offset.py` on ilab3 (CPU) gives k, its quantiles and the pool digest.
  - `p2_closure.py --plant --k` gives the interval of E_B+k − E_L, which decides whether (b1) is readable.
  - Also reported: raw L over B (`judge.py`, camera U).
  - Written in `P2_RESULT.md` before any training job starts.
- **PC3, step 1, design check of (b1)** (`p2_closure.py --plant --k`, B and L records only).
  - Planted students close exactly f of the B+k → L gap. Each differs from B+k photo by photo as much as L does, but not on L's photos.
  - **design_ok** = P(PASS | f = 1) ≥ .8 and P(PASS | f = 0) ≤ .05.
  - If (b1) is readable but design_ok fails, the lead decides in writing, before any student record is copied, whether (b1) gates.
- **PC4, step 1, student-loader parity.** `vitb_init` (student path) vs `moge2_vitb_parity` (named path) on their shared photos, cameras U
  and K: max |Δe| ≤ .001 and median ≤ .0001. Otherwise (a) and (b) are INVALID until explained.
- **PC5, after p2b_s0: the identity check sees training.** `p2_identity.py` on `p2b_s0`'s `00002000.pt` must report FAIL (exit 1) for both
  the raw weights and the EMA. Otherwise (a)'s weight check is INVALID.
- **Run checks**, for each training run:
  - the `run_info.json` `pool_digest` is equal across the three runs and to the k file's, with 25,000 photos;
  - the code digest equals the frozen code;
  - the event `done` is present and the final checkpoint exists;
  - skipped steps (non-finite gradient) ≤ 1%;
  - `vitb_init`'s weights file has sha256 `16b8110e…` (printed by `p2_eval.sbatch`);
  - P2(a): `online/zero_weight_frac` is reported, and `online/stored_frac` = 0.
- **Coverage:** if two or more ranking sets leave a gated mark under the 99% rule, that mark is INVALID. Sets without camera K do not count
  for camera K.
- **Preflight** (not a result): `bench_options.sh` option `online`, one ilab3 GPU, batch 2, no checkpointing.
  - First the worst view (450k px, 3,600 tokens), then 4 steps over the training view distribution.
  - Peak memory must be ≤ 20 GiB (the card has 22.5 GiB; DDP adds about 0.4 GB). Otherwise P2(a) runs with
    `--set grad_checkpointing=encoder`, and that change is written here before launch.
  - Its views/s replaces the P2(a) projection in §11.

## 8. The dev tier is a gate here, never a ranking
- P2 reads the ranking tier only for the marks above.
- P2 numbers are never compared with P3 arms. They never rank or choose a P3 arm, setting or checkpoint.
- P3 arms start from the public ViT-B (`base.json` `init`), never from a P2 checkpoint.
- k is computed from training labels only; no dev photo or dev truth enters it.
- A recipe change after a P2 failure is a fix to the shared recipe, applied to every arm. It is logged as dev exposure: one line per P2
  read in `P2_RESULT.md` (date, runs read, marks).

## 9. GPUs and order
- **Node:** ilab3 only (the data is on its `/freespace`; Slurm group limit node = 1).
- **Limit:** at most 4 of our GPUs at once, counting every running job of ours (X38a, labelling, P2).
  - X38a has priority: its jobs are never cancelled, held or reordered for P2. A P2 job is submitted only when a GPU is free and no X38a
    job is pending for resources.
  - **P2 uses at most 2 GPUs at once** (lead, 2026-12-29), within the 4.
  - **The P2 operator never cancels any job of ours.** A P2 job left pending as DependencyNeverSatisfied holds no GPU; the lead removes it.
  - P2 training is **one lane**: one 2-GPU job at a time, chained with `-d afterok`.
  - An evaluation job (1 GPU) runs beside it only if the total stays ≤ 4.
  - Before every submission, the operator sums the GPUs of our running jobs (`squeue -u $USER -t R`).
  - If X38a needs GPUs while a P2 job is pending, the lead holds it (`scontrol hold`). Every P2 job is resumable.
- **Order:**
  1. **Step 1**, launched by Y2 after the lead's freeze commit, when a GPU frees (X38a fits first): `vitb_init` and `moge2` (up to 2 GPUs
     at once), then parity.
  2. When the labels are complete: k on ilab3 (CPU). Then the step-1 readouts PC2–PC4 on the Mac, written in `P2_RESULT.md`.
  3. The preflight (1 GPU).
  4. Training lane: `p2a_s0`, with the identity check at the end of its job. Then `p2b_s0` (`afterok`: it starts only if the identity
     passed), then `p2b_s1` (`afterok`).
  5. Evaluations: `p2a_s0` (5%), `p2b_s0` and `p2b_s1`, each after its run ends and only after step 1 is written.
  6. Readouts on the Mac, and PC5 on ilab3.
- Every submission first passes the stop rule of §11.

## 10. Exact commands
On ilab1 unless noted. `R` = repo checkout on the Mac. The `-t` values are the §11 defaults; the stop rule may shorten them.
```sh
# 0. Freeze and deploy (lead): commit C, then a separate code copy, so that X38a's $VO/code/ra is untouched
git -C $R archive --format=tar.gz -o p2_code.tgz C:research_autonomy/code                # Mac; then ilab put to /common/users/$USER/
mkdir -p $VO/code/ra_p2 && tar -xzf /common/users/$USER/p2_code.tgz -C $VO/code/ra_p2 && echo "commit C $(date -Is)" > $VO/code/ra_p2/DEPLOYED_P2.txt
cd $VO/code/ra_p2/nextgen && sha256sum train_student.py targets.py augment.py fastloss.py train.sbatch configs/base.json \
  configs/p2a_selfdistill_vitb.json configs/p2b_vitl_to_vitb.json evaluate.py judge.py p2_closure.py p2_offset.py p2_identity.py \
  p2_eval.sbatch bench_options.sh profile_step.py ../models.py ../x22/run.py ../x25/run.py   # must equal the frozen list
#    Step 1 may run before the freeze from a copy of HEAD plus p2_eval.sbatch ($VO/code/ra_p2s1, DEPLOYED file with HEAD and sha256s).
#    Its records stand only if evaluate.py, models.py, ../x22/run.py and ../x25/run.py have the frozen sha256s; otherwise step 1 is redone.
# launch condition (ilab3): labels/moge2_U and labels/moge2_vitb_U done for shards 59-98; no ng_label job running for either

# 1. Step 1: references and parity (1 GPU each; at most 2 at once; resumable). Before the freeze: C=$VO/code/ra_p2s1
C=${C:-$VO/code/ra_p2}; cd $C/nextgen
E1=$(CODE=$C sbatch --parsable -J x38_p2e_vitb_init -t 01:15:00 p2_eval.sbatch 'student:$MOGE2_VITB' vitb_init --key=model)
E2=$(CODE=$C CAMS=U sbatch --parsable -J x38_p2e_moge2 -t 01:15:00 p2_eval.sbatch moge2 moge2)
E3=$(CODE=$C sbatch --parsable -J x38_p2e_parity -t 00:15:00 -d afterany:$E1 p2_eval.sbatch moge2_vitb moge2_vitb_parity --part=0/20)

# 2. k (ilab3, CPU, a shell rather than Slurm; after the launch condition)
cd $VO/code/ra_p2/nextgen && . $VO/env/bin/activate && NG=/freespace/local/$USER/ng NG_DEV_MANIFEST=$VO/ng_dev/manifest.json \
  OMP_NUM_THREADS=2 nice -n 15 python p2_offset.py --config=configs/p2b_vitl_to_vitb.json --out=$VO/results/x38_p2/k_offset.json
#    copy $VO/results/x38_p2/*.jsonl, *.meta.json and k_offset*.json* to $R/research_autonomy/results/x38_p2/ (login name scrubbed), then on the Mac:
cd $R/research_autonomy && D=results/x38_p2 && SETS=ZEDD,RELLIS-3D,FIORD,InSpaceType,CARLA,Infinigen,ORAD-3D && P=code/nextgen
python $P/p2_closure.py $D --B=vitb_init --L=moge2 --k=$D/k_offset.json --plant --sets=$SETS --cam=U --out=$D/step1_plant.json        # PC2, PC3
python $P/judge.py $D --cand=moge2 --ref=vitb_init --sets=$SETS --cams=U --metrics=e,rel,d1,bf1,al --out=$D/step1_judge.json         # PC2 (raw, reported)
python $P/p2_closure.py $D --drift=moge2_vitb_parity:vitb_init --sets=$SETS --cams=U,K --out=$D/step1_parity.json                      # PC4
#    write k, PC2-PC4, the step-1 GPU-h and (after it runs) the preflight into experiments/X38_nextgen/P2_RESULT.md before any training job

# 3. Preflight (1 GPU; not a result)
sbatch -p unlimited -n 1 -G 1 -w ilab3 -t 00:20:00 -J x38_p2_pre -o $VO/slurm/%x_%j.log --wrap "cd $VO/code/ra_p2/nextgen && \
  CODE=$VO/code/ra_p2 BS='2' OPTS='online' SMOKE=/freespace/local/\$USER/ng_smoke CFG=configs/p2a_stored_vitb.json STEPS=4 bash bench_options.sh"
#    (option 'online' = base.json, i.e. batch 2 without checkpointing, plus P2(a)'s online teacher; CFG only supplies the stored-label recipe)

# 4. Training (ilab3, 2 GPUs each, one lane; RUNS = $NG/runs; logs copied to $VO/ng_runs/<run>)
cd $VO/code/ra_p2/nextgen
J1=$(CODE=$VO/code/ra_p2 IDENTITY=1 sbatch --parsable -J x38_p2a -w ilab3 -G 2 -t 01:15:00 train.sbatch configs/p2a_selfdistill_vitb.json p2a_s0)
J2=$(CODE=$VO/code/ra_p2 sbatch --parsable -J x38_p2b -w ilab3 -G 2 -t 03:15:00 -d afterok:$J1 train.sbatch configs/p2b_vitl_to_vitb.json p2b_s0)
J3=$(CODE=$VO/code/ra_p2 sbatch --parsable -J x38_p2b1 -w ilab3 -G 2 -t 03:15:00 -d afterok:$J2 train.sbatch configs/p2b_vitl_to_vitb.json p2b_s1 --set seed=1)
#    IDENTITY=1: train.sbatch runs p2_identity.py on the last checkpoint after a finished run ($VO/ng_runs/p2a_s0/identity.json); a FAIL makes
#    the job fail, so p2b never starts (its pending jobs show DependencyNeverSatisfied; the lead removes them, the operator cancels nothing).
#    A run that hits its time limit stops itself (STOP, exit 3, resumable): resubmit the same command (same IDENTITY), only if §11 allows,
#    and submit the later runs again chained on it (the lead removes the stranded ones).

# 5. Students (1 GPU each, after the run's event 'done'; only after step 1 is written)
sbatch -J x38_p2e_p2a -t 00:15:00 p2_eval.sbatch 'student:$NG/runs/p2a_s0/checkpoints/00000500.pt' p2a_s0 --key=ema --part=0/20
sbatch -J x38_p2e_p2b -t 01:15:00 p2_eval.sbatch 'student:$NG/runs/p2b_s0/checkpoints/00002000.pt' p2b_s0 --key=ema
sbatch -J x38_p2e_p2b1 -t 01:15:00 p2_eval.sbatch 'student:$NG/runs/p2b_s1/checkpoints/00002000.pt' p2b_s1 --key=ema
#    PC5 (ilab3, CPU, shell): expect FAIL, exit 1
python p2_identity.py $NG/runs/p2b_s0/checkpoints/00002000.pt $(ls -1 $VO/weights/hf/hub/models--microsoft--moge-2-vitb-normal/snapshots/*/model.pt | head -1) \
  --out=$VO/ng_runs/p2b_s0/identity_pc5.json; echo "PC5 exit $? (1 expected)"

# 6. Readouts (Mac; records, identity.json and identity_pc5.json copied as in step 2)
python $P/p2_closure.py $D --drift=p2a_s0:vitb_init --sets=$SETS --cams=U,K --out=$D/drift_p2a.json                                 # (a) 2
python $P/p2_closure.py $D --B=vitb_init --L=moge2 --S=p2b_s0+p2b_s1 --k=$D/k_offset.json --sets=$SETS --cam=U --out=$D/closure_p2b.json  # (b1)
python $P/p2_closure.py $D --guard=p2b_s0+p2b_s1:vitb_init --sets=$SETS --out=$D/guard_p2b.json                                    # (b2)
python $P/judge.py $D --cand=p2b_s0+p2b_s1 --ref=vitb_init --sets=$SETS --cams=U,K --metrics=e,rel,d1,bf1,al --out=$D/judge_p2b.json  # reported
#    sensitivity (reported): judge.py ... --regroup=<manifest copy>:h2 (InSpaceType), :blocks (RELLIS-3D), :seq (ORAD-3D), :room (Infinigen2)
```

## 11. GPU-hours and the stop rule
**Cap: 18 GPU-h** (lead ruling, amending PLAN §4's 10 GPU-h).
- **Reason:** PLAN's 10 GPU-h assumed two 2,000-step runs (128,000 views). That needs at least 3.6 views/s per GPU, with nothing left for
  evaluation. Measured (TRAIN_SPEED.md): 3.3 views/s per GPU at best (3.28, bench, stored labels, batch 2, no checkpointing); 2.22 in a real
  online-teacher run (batch 4, checkpointing).
- F1's 500-step P2(a) pays for F3's second P2(b) seed.

Projections (RTX 4500 Ada GPU-h; the ceiling is `-t` × GPUs):

| item | GPUs | `-t` | ceiling | projected | basis |
|---|---:|---:|---:|---:|---|
| `vitb_init` (U on 3,029 photos, K on 1,769) | 1 | 1:15 | 1.25 | 0.85 | X38a's B-only dev pass on the ranked sets (own code, camera U): 2 × 957 s = 0.53 GPU-h; × 4,798 / 3,029 forwards |
| `moge2` (U) | 1 | 1:15 | 1.25 | 0.8 | ViT-L assumed 1.5 × ViT-B (not measured) |
| parity (~5%, U + K) | 1 | 0:15 | 0.25 | 0.05 | |
| preflight | 1 | 0:20 | 0.33 | 0.2 | |
| `p2a_s0` (500 steps, 16,000 views) + identity | 2 | 1:15 | 2.5 | 2.0 | 2.22 views/s per GPU (batch 4, checkpointing); ≈ 1.8 expected at batch 2 without; the preflight measures it |
| `p2b_s0` | 2 | 3:15 | 6.5 | 5.8 | bench 3.28 views/s per GPU × 0.93 (real run) |
| `p2b_s1` | 2 | 3:15 | 6.5 | 5.8 | as `p2b_s0` |
| `p2a_s0` evaluation (5%, U + K) | 1 | 0:15 | 0.25 | 0.05 | |
| `p2b_s0`, `p2b_s1` evaluations (U + K) | 1 each | 1:15 | 1.25 each | 0.85 each | as `vitb_init` |
| k, PC5 (CPU on ilab3); readouts (Mac) | 0 | | | 0 | |
| **first pass** | | | | **≈ 17.25** | |

**Stop rule.** The cap is never exceeded; at worst P2 stops before its last items.
1. **Ledger.** T = GPU-h already spent by every P2 job, in any state (failed and preflight included), from
   `sacct -X -j <ids> -o JobID,Elapsed,AllocTRES`: elapsed × GPUs. T is written in `P2_RESULT.md` after each job.
2. **Before every submission**, including a resubmission and a release from hold, both must hold:
   - (i) T + the projection of this job + the projections of every remaining first-pass item ≤ 18. Measured numbers replace the table once
     they exist: the preflight's views/s × 0.93 for P2(a), step 1's GPU-h for the evaluations, `p2b_s0`'s GPU-h for `p2b_s1`.
   - (ii) This job's ceiling ≤ 18 − T. For a chained job, T includes the ceilings of the jobs ahead of it. The `-t` is shortened if needed:
     the trainer stops itself at the limit (STOP, exit 3), and evaluate.py resumes.
   - Example: after step 1 and the preflight (T ≈ 1.9), the three chained training jobs have ceilings 2.5 + 6.5 + 6.5. That gives 17.4 ≤ 18,
     so (ii) holds.
3. **If (i) or (ii) fails,** the job is not submitted and **P2 stops**.
4. **When P2 stops:**
   - T, the state and the reason are written in `P2_RESULT.md`.
   - No unfinished run is evaluated, and nothing more is read from dev.
   - The lead rules: more budget, or a cut.
   - Attempt 2 after a failure, and any diagnostic run, always need such a ruling.

Not measured: DDP throughput on 2 GPUs for these settings (the smoke run's ranks were bit-identical, 2.5 views/s per GPU with
checkpointing), evaluate.py's timing on the dev photos, and the time `p2_offset.py` takes to index the shards (CPU).

## 12. Outputs
- **Cluster:**
  - `$VO/results/x38_p2/<name>_<part>.jsonl` and `<name>.meta.json` (evaluate.py; the meta records the checkpoint it read);
  - `$VO/results/x38_p2/k_offset.json` and `k_offset.photos.json.gz` (k, quantiles, pool digest; o_i per photo);
  - `$VO/ng_runs/<run>/` (`metrics.jsonl`, `events.jsonl`, `run_info.json`; `identity.json` for `p2a_s0`; `identity_pc5.json` for `p2b_s0`);
  - the checkpoints under `$NG/runs/<run>/`. Kept until P2 is read, then only the final checkpoint of each run.
- **Repo:**
  - `research_autonomy/results/x38_p2/`: the records and the readout JSONs of §10;
  - `experiments/X38_nextgen/P2_RESULT.md`: step-1 controls and k, pool counts, run checks, the GPU-h ledger, the marks with their words,
    every attempt and every dev read.

## 13. Caveats, and what this cannot show
- **Seeds.** Two seeds are averaged, and the intervals hold place noise only. C1's training-seed SE on size-error gains was 4.4–5.8% per seed
  (DEV_TIER §4). At a 13% gap that would add about .34–.45 to a single seed's f, and about .24–.32 to the two-seed mean.
  - The per-seed f_res shows how far apart the seeds are. It is a measurement for P3's power analysis, not a correction of the interval.
- **(a) is a zero-gradient test.** Passing it shows that the pipeline adds no harm when the gradients are zero.
  - "Within bf16 resolution" would also accept weights that were rounded to bf16 once. The reported max |Δ| shows such a rounding; its
    expected value is about 1e-11 relative.
  - With (a') dropped, P2 has no direct measure of drift under the stored-label pipeline when the target equals the start.
- **(b1) may be UNREADABLE.** On the benchmarks, most of the B → L gap is a constant offset (PC1 illustration). If the same holds on dev, P2
  cannot show transfer beyond a global rescale; P3 then carries that caveat. Two seeds of P2(b) still run, for (b2) and the seed spread.
- **(b2) gates only on harm that is shown** (v3.1). If a guard's interval is wide, a real harm of several percent can read "harm not
  excluded" and pass. The non-inferiority line shows where "not more than 2% worse" was not shown, and `P2_RESULT.md` lists every such guard.
  The widths are not known before the students exist; the L-vs-B intervals of step 1 (camera U) give a first indication.
- **What a PASS of (b) shows.** The stored-label path and the recipe can move a ViT-B toward a teacher of the same family and output
  convention, with no harm above 2% shown on the guarded marks, on the dev ranking tier, in 2,000 × 32 views. With (b1) readable, that move is more than a
  global rescale.
- **What it does not show:**
  - transfer from teachers of other kinds, or from the consensus (P3's default);
  - a student that goes beyond its teacher;
  - camera-K gains;
  - behaviour at 100k photos and 4,000 steps.
- **Memory not measured** for the online teacher with no checkpointing at batch 2 (preflight above).
- **Evaluation cost not measured.** The `moge2` time assumes ViT-L takes 1.5 × ViT-B; step 1 measures it.
- **The probe is not held out.** Its 16 photos are training photos; the probe is a training diagnostic, not a held-out measure.
