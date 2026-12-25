# X34c: does recipe v4 on a mixed pool bring X34's W-F back to "little loss" off KITTI?

Written 2026-12-25, before any X34c number. The rules are frozen at the commit that adds this folder, after one fresh reviewer (`review/REVIEW.md`). The lead's brief is kept verbatim in `BRIEF.md`.

The code lives in `code/`:
- `x34c.py` is the job;
- `analyze_c.py` computes the mark;
- `selftest_c.py` runs the CPU checks;
- `job_c.sbatch` runs it on the cluster;
- `frozen.sha256` lists every file the job reads, and the job checks it before it starts.

These are verbatim copies, sha checked by the job and the selftest:

| file | source |
|---|---|
| `x32b.py` | X32b's frozen job (823def9) |
| `x34b.py`, `analyze_b.py` | X34b's frozen job and analysis (181ff89) |
| `x34_copy.py`, `x32_copy.py` | X34's and X32's frozen job files, as X34b used them |
| `x32.py`, `x35.py` | the files x32b.py imports |
| `diag.py` | the X32b F-diagnosis (f51c811); selftest only |

`sample_b.json` and `wf_mask.npz` are X34b's frozen files.

## 0. Why, and what is known before the run
- **X34b (013103c):** off KITTI, X34's W-F with no training is 1.224× the full model's AbsRel_K [1.178, 1.280]. That is the mean of the six set ratios; the worst set was DDAD at 1.43×. Verdict KILL. ViT-B was 1.149×.
  - W-F-mix, W-F's rule recalibrated on a mixed pool, was 1.18× (description).
  - So a new mask alone does not reach "little loss".
- **X32b addendum (509f189):** v4 is recipe v3 with only the small pretrained tensors trained. These are each block's norms, biases and LayerScales, at 3e-5.
  - On the full model, 50 v4 steps on KITTI moved the probe to 0.000021, against the limit 1e-3.
  - The residual at 3e-4, which v3 also trained, is what harmed.
- **The question:** can 1,300 v4 steps on a mixed indoor and outdoor pool repair W-F off KITTI?
  - v4 can only re-fit the norms, the biases (including the folded-in KITTI means) and the LayerScales.
  - The mask and every weight matrix stay frozen.
- **What I knew when writing this:**
  - X34b's per-set ratios and its pooled numbers;
  - the X32b addendum's result;
  - X32b's own headline ("NOT READ: RECIPE HARMS").
  - No X34c loss, probe or metric exists. The smoke run (§6) prints none.
- **Exposed sets:** the six test sets are exposed and have been seen before by the project (development use, AGENTS.md §10). So this is a confirmation on exposed data, not a fresh held-out test.

## 1. Arms
| arm | what | role |
|---|---|---|
| full | MoGe-2 ViT-L (`microsoft/moge-2-vitl`), evaluated again in this run on every test photo | reference |
| **W-F+v4** | X34's W-F exactly as X34b rebuilt it from `wf_mask.npz` (sha256 c26a1c89…), trained with recipe v4 (§3) on the mixed pool (§2) | **verdict** |
| F | the full model as the student under v4, 50 steps | control (gate only) |
| W-F (untrained) | X34b's own records (X34b `results/main1/records.jsonl`, sha256 cae86263…) | beside, per set |
| ViT-B | MoGe-2 ViT-B as released, from the same X34b records | beside, per set |

**W-F's mask and compensation:**
- It keeps 288 of 384 heads and 73,704 of 98,304 MLP units.
- The means from X34's 64 KITTI calibration photos are folded into the existing proj and fc2 biases.
- It zeroes 75,589,656 entries, which is X32's cut: the backbone goes from 304,368,640 to 228,778,984 (−24.8 %).
- v4 trains no new parameter. It keeps the count and the zeros (gate G4).

**Why the beside rows come from X34b's records and are not re-run:**
- the cap of 1.0 GPU h;
- they are the same photos, frames and code;
- gate G2 checks that this run reproduces X34b's full and untrained W-F numbers on one photo per set;
- the full model is compared with X34b's on every photo (description).

## 2. Photos (fixed before any number)
**Test.** X34b's held-out list (`sample_b.json`, sha256 b4acc0c2…): 1,100 whole photos as in X22, in six sets.

| set | photos | places |
|---|---|---|
| NYUv2 | 200 | 141 |
| ETH3D | 200 | 10 |
| iBims-1 | 100 | 100 |
| DDAD | 200 | 42 |
| HAMMER | 200 | 7 |
| DIODE | 200 | 16 |

- **Order:** X34b's frozen order, round robin over the sets and, within a set, over its places. A run cut by time therefore stays in step.
- **Frame:** the photo as the benchmark stores it, its stored depth, and the true camera (K) or none (U).

**Training pool.** X34b's dev pool, with its 16 DIODE photos left out: 48 whole photos.

| source | photos | places |
|---|---|---|
| KITTI | 16 | X34's calibration drives, outdoor driving |
| NYUv2 | 16 | 16, indoor |
| DDAD | 16 | 8, outdoor driving |

- **This pool was fixed in X34b before any X34b number.** None of its places is a test place: G0d and the selftest check this.
- **Why DIODE is left out:**
  - DIODE's places are scans, and its 16 dev photos come from scenes 00020, 00021 and 00022;
  - those scenes also hold DIODE test scans (X34b RULES §8; selftest);
  - X34b only measured the dev photos for a description arm, but X34c trains on its pool;
  - a scene shared between training and test would flatter the DIODE ratio, so the DIODE photos are dropped;
  - this is the only change to X34b's pool.
- **"Mixed":** 16 indoor photos and 32 outdoor ones. With DIODE gone, NYUv2 is the only indoor source.
- **Order:** round robin over KITTI, NYUv2 and DDAD, in stored order within each.
- **Inputs:** each photo is used with its left-right mirror, 96 inputs in all, at the true camera's field of view.
- **No truth is used:** the loader reads the depth, and it is dropped at once.

**Probe.** The first 20 pool photos (7 KITTI, 7 NYUv2, 6 DDAD), not mirrored. They are in the training pool, as in v3. No test photo is ever probed or trained on.

## 3. Recipe v4 (X32b's recipe v3 with the F-diagnosis's variant (ii); `x34c.distil_v4`)
- **Teacher:** the full MoGe-2 ViT-L, frozen, fp32 with TF32 off, 3,600 tokens.
- **Targets:** cached once per input. Each is the log depth plus a validity mask (MoGe mask > 0.5, finite, > 0):
  - K-mode depth with the true focal (x32's `k_depth`);
  - U-mode depth with the camera unknown (x32b's `u_depth`).
- **Student:** the W-F blocks, with every matrix wrapped as x32b's `LRLinear`, dense, with v3's rank-31 residual frozen at B = 0.
  - That residual adds exactly 0 and never trains. It is variant (ii)'s exact code path, which the diagnosis certified on F.
  - Before evaluation, the 10 trained tensors of each block are copied into the plain W-F blocks. The copy is refused unless every B is still 0 (G4).
- **What trains:** the 10 small pretrained tensors of each block, 240 tensors and 368,640 numbers. They are norm1 and norm2 (weight and bias), the qkv, proj, fc1 and fc2 biases, and ls1 and ls2.
  - Everything else is frozen: the 96 matrices, the residual factors, and everything outside the blocks.
- **Loss:** recipe v3's.
  - For each head h ∈ {K, U}: ℓ_h = mean over teacher-valid pixels with a finite student depth of (s(d_h) − ln d_h,teacher)².
  - s(d) = ln d for d ≥ 0.1 m, and its tangent below.
  - The loss is (ℓ_K + ℓ_U)/2. A head with no usable pixel is left out, and counted.
  - The student's depth uses MoGe's shift solve plus the implicit-function gradient of the shift (x32b).
- **Optimisation:**
  - AdamW, β (0.9, 0.999), ε 1e-8, weight decay 0.
  - Learning rate 3e-5 × x35's `lr_factor`: a linear warm-up over 50 steps, then cosine to 0 at step 1,300. The warm-up factor is (t+1)/50, so the first step already runs at 1/50 of the rate.
  - Gradient-norm clip 1.0 over the trained tensors; batch 1.
  - bf16 autocast for the network; parameters, optimizer state, depths and loss in fp32.
  - A step with a non-finite norm is skipped and counted.
- **Steps and order:** N = 1,300, the shared recipe's count. The order is x35's `train_order(48, 1300)`: concatenated seeded permutations of the 96 inputs, about 13.5 passes.
  - **Difference from v3:** v3 passed about 3.9 times over 330 KITTI inputs. This pool is smaller, because X34b fixed it at 64 photos and DIODE is left out (§2).
  - **Second difference, the frame (review finding 3):** v3 and the F-diagnosis trained and probed on 750 × 375 KITTI cuts. X34c uses whole stored photos of three datasets at mixed sizes, up to 1,216 × 1,936.
    - The addendum's 0.000021, and τ's anchor (X34's 0.0133), were measured on the cut frame.
    - Here v4 is certified by this run's own F control, not by the addendum's number.
- **Selftest:** `distil_v4`'s first 50 steps equal the diagnosis's `distil_diag` variant (ii) bit for bit, on a masked toy.

## 4. Mark (primary: AbsRel with the true camera, K; `analyze_c.py`, through X34b's own `analyze_b` functions)
X34b's mark, exactly:
- **Per set:** r_s = AbsRel_s(W-F+v4) / AbsRel_s(full). AbsRel_s is the mean over the set's places of the place means. Both arms come from this run, paired by photo.
- **Primary:** r = the mean of the six r_s (sets equal). Its interval comes from 10,000 paired redraws of places within every set (seed 20261226, percentile 95 %).
- **LITTLE LOSS:** r ≤ 1.05, the interval's upper end ≤ 1.10, and every r_s ≤ 1.20.
- **KILL:** the interval's lower end > 1.10.
- **NOT SHOWN:** anything else.
- **NOT READ: RECIPE HARMS:** the F control or W-F+v4's own gate failed (§5). W-F+v4 is then not evaluated.
- **NOT DECIDED:**
  - `done.json` missing, or the job stopped before the evaluation;
  - full or W-F+v4 missing;
  - a set with less than half of its photos done;
  - a non-finite AbsRel on a photo with truth.
- **Photos with no stored truth pixel** are left out for every arm and listed.
- **A smoke run** is never analysed, and keeps no metric.

**Printed beside, as description:**
- per set: full, W-F+v4, r_s with its interval, the untrained W-F and ViT-B (X34b);
- untrained W-F / full and ViT-B / full, both within X34b's run;
- W-F+v4 / ViT-B and W-F+v4 / untrained W-F, across the two runs, paired by photo;
- all four X34b rows are computed on the photos done in this run. Only with full coverage do they equal X34b's published 1.224 and 1.149 (review finding 5);
- the mean of r_s over the two sets whose dataset is in the pool (NYUv2, DDAD; places disjoint), and over the other four (ETH3D, iBims-1, HAMMER, DIODE), with intervals;
- U-mode AbsRel through the same computation;
- this run's full model against X34b's: the largest per-photo |Δ AbsRel|.

**After training,** the probe at step 0, step 50 and the end, and the training loss every 50 steps (`train.jsonl`).

## 5. Gates (in the job; a failure stops it unless stated)
- **G0:**
  - `job_c.sbatch` runs `sha256sum -c frozen.sha256` (code and inputs);
  - the job checks the sha256 of every copy, of `sample_b.json`, `wf_mask.npz` and X34b's records;
  - **G0d:** the pool is 48 photos, has no DIODE photo, and has no test place.
  - **G0c:** the card has native bf16 (compute capability ≥ 8.0 and `torch.cuda.is_bf16_supported()`), which v4's autocast assumes (review finding 1).
- **G1:** the rebuilt W-F zeroes exactly 75,589,656 entries.
- **G2:** on the first test photo of each set, the full model and the untrained W-F reproduce X34b's records, U and K: 24 values, |Δ AbsRel| ≤ 1e-4.
  - X34b's own G2 on a different card measured 4.8e-7.
  - A wrong mask, compensation, frame or score would move AbsRel by far more.
- **G1k:** on probe photo 1, the written-out K and U depth equal `infer()`'s, max relative difference ≤ 1e-4 (as X32b).
- **G1b:** before training, the dense students with zero residual reproduce their plain models on probe photo 1, max relative difference ≤ 1e-5. F is checked against full, and W-F against the untrained W-F.
- **F control (the lead's gate):** the full model as student under v4, trained 50 steps on this run's order.
  - Its step-0 probe is 0 by construction.
  - It passes if its probe after step 50 is ≤ τ = 1e-3, the same limit as X32b. NaN fails.
  - If F fails, W-F+v4 runs its own 50 gate steps only (to report them), nothing is evaluated, and the verdict is NOT READ.
- **W-F+v4's own gate:** it passes if the probe after step 50 is ≤ the probe at step 0. NaN fails.
  - If it fails, training stops at step 50, nothing is evaluated, and the verdict is NOT READ.
- **Time guard (review finding 2):** checked after F, before W-F+v4 trains.
  - It projects W-F's 1,300 steps and 3 probes from F's measured time per step and per probe.
  - To that it adds half of pass 1, at 2.8 training steps per photo (smoke1 on the RTX A4000: 1.4 s a photo against 0.50 s a step).
  - If the elapsed time plus this projection exceeds the hard stop, W-F+v4 is not trained, `done.json` records `stopped='time guard'`, and the verdict is NOT DECIDED.
- **G4 (after training):**
  - the trained W-F still has exactly 75,589,656 entries removed, every one of them exactly 0;
  - its residual factors are unchanged, with B = 0;
  - the exported plain model equals the student on probe photo 1, max relative difference ≤ 1e-5.
  - A failure writes `done.json` with `stopped='G4'`, and nothing is evaluated. A non-zero removed entry is caught and reaches this path (review finding 4).
- **Throughout:** the original weights are checked bit-identical after each student.
- **Selftest (CPU, before the freeze):** `selftest_c.py`, 27 checks, all pass. It covers:
  - copies and constants;
  - the pool, the probe, the DIODE overlap and the test order;
  - v4 against variant (ii), bit for bit;
  - only the small tensors moving;
  - removed entries staying 0 through 160 toy steps, and the exact export;
  - the exact-arithmetic F;
  - the gates;
  - the mark against X34b's own function;
  - every NOT READ, NOT DECIDED and smoke case.

## 6. Compute, storage, records
- **Compute:** iLab Slurm, one GPU, not pinned to a node. The group may hold one node at a time, and the card is printed.
  - The pair full / W-F+v4 shares the card, so the card does not enter the verdict.
- **Budget (the lead's cap):** ≤ 1.0 GPU h for smoke and main run together.
- **Smoke:** Slurm limit 10 min, `--smoke`. It runs:
  - every gate but W-F+v4's own step-50 gate, since W-F runs only 20 steps there (review finding 7);
  - F's 50 steps and W-F's first 20 steps (quiet);
  - the export and G4;
  - 3 test photos per set through pass 1, with records written to /dev/null.
  - It prints only gate differences, counts, timings and peak memory.
- **Launch rule (fixed before the smoke result; review finding 2):** launch only if the smoke's timings put the end of training plus half of pass 1 at least 10 min inside the hard stop. Otherwise report to the lead and do not launch.
- **The card:** the job is not pinned. The group may hold one node at a time, and pinning could keep it waiting behind another session's jobs.
  - G0c stops a card without bf16.
  - The time guard stops a card too slow to fit.
  - A faster card only shortens the run.
  - The card is printed (review finding 1).
- **Main run:** the Slurm limit and the hard stop are set from the smoke's timings and recorded in `RUN_LOG.md` before launch.
  - The limit is ≤ 60 min minus the smoke minutes used. The hard stop counts from the job's start.
  - Pass 1, the full model and W-F+v4 per photo, stops at the hard stop. Records are flushed after every photo.
  - `done.json` is written atomically at the end.
  - The teacher targets are freed before pass 1 (review finding 8).
- **Storage:**
  - kept: `records.jsonl`, `train.jsonl`, `done.json`, the run log, the verdict;
  - `trained_small_tensors.pt` (about 1.5 MB, its sha256 in `done.json`) stays on the cluster;
  - no depth map is kept.
- **Login name:** every remote output goes through `perl -pe 's/(?<![A-Za-z0-9])va\d{3}(?!\d)/\$USER/g'`. Before each commit, `git grep -lIE '(^|[^A-Za-z0-9])va[0-9]{3}([^0-9]|$)'` must list none of X34c's files.
- **Blocked actions** stay blocked (team rule §12). Nothing is pushed.

## 7. Review and recount
- **Before the freeze:** one fresh reviewer reads these rules and the code.
- **After the run:** a blind recount of the mark by an agent with its own code, reading only `records.jsonl`, `done.json`, `sample_b.json` and these rules. It recomputes r and its interval, every r_s, and the verdict.

## 8. Limits, stated before the result
- **One seed,** not tuned. The learning rate, steps, pool and τ come from v4, the shared recipe and X34b's pool; none was searched.
- **In-domain share:** NYUv2 and DDAD are both in the pool and in the test, with different places. Their r_s can be flattered, which is why the in-pool and other-four means are printed. KITTI is in the pool only.
  - NYUv2's places are X22's numeric IDs for groups of consecutive test images. Nobody checked whether one room appears under two IDs.
  - DDAD's 8 pool scenes share cities and the camera rig with its test scenes.
  - So the flattering may go beyond "different places" (review finding 6).
- **The frame differs from v4's certification:** whole photos, not 750 × 375 cuts (§3).
- **Small pool:** 48 photos, 96 inputs, about 13.5 passes. Over-fitting to the pool is possible, but only 368,640 numbers train.
- **The probe is in the pool.** The gate checks that the training objective does not rise. It does not check generalization; the test set does that.
- **The F control starts from a perfect model.** It shows that v4 leaves a perfect start alone on this pool for 50 steps. It does not show that v4 repairs W-F; the mark does.
- **The student learns the full model's depth, not the truth.** Its ceiling is the full model; the mark measures the distance from it.
- **Exposed sets,** development use (§0).
- **The beside rows come from X34b's run.** Cross-run ratios are description only.

## 9. Review (pre-freeze, one fresh reviewer): freeze yes after fixes
The full review is in `review/REVIEW.md`. It found no blocker. All eight findings are taken over:
1. **G0c bf16 check,** and the card policy in §6.
2. **The time guard in the job,** plus the launch rule.
3. **The frame disclosure** (§3, §8).
4. **G4 catches a non-zero removed entry,** so it stops cleanly.
5. **The X34b rows are labelled** "on the photos done in this run".
6. **The NYUv2 and DDAD disclosure** (§8).
7. **The warm-up and smoke wording.**
8. **The teacher targets are freed** before pass 1.

The selftest after the fixes still passes 27 of 27. smoke2 runs the code as frozen; its outcome is in `review/SMOKE.md`.
