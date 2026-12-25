# X33 review (one fresh reviewer, before the freeze, 2026-12-25)

Read: BRIEF.md, RULES.md, code/{x33,analyze,selftest,sample_nyu}.py, code/job.sbatch; X32's RULES.md, code/x32.py and results/run1 logs (timing only; X32 is not edited); MoGe pinned source (model/v2.py `forward`/`infer`, dinov2_encoder.py, dinov2 vision_transformer.py `_get_intermediate_layers_not_chunked`, utils/geometry_torch.py `recover_focal_shift`).
Ran: `selftest.py` on CPU: 37/37 ok, 29 s. Nothing on the cluster, no downloads, no code edits.

Checked and found correct (no action): replay against the real DINOv2 loop (taps at positions < i come from the cache, 24 positions kept, `prepare_tokens` output discarded); `Once` monkeypatch (instance `forward` shadows the class method that `infer()` calls; one network pass, clones for U and K); hooks removed before the arms, so the cache is not overwritten; block influence uses block l−1's output as block l's input (nothing sits between blocks); gradient statistics (a) equals X32's `fisher()` definition exactly; OBD, `b_full`, `g_gate`, `h_svd_*` match RULES §3; G2 arithmetic (3,149,824 / 12,598,272 = 25.002 %); G3 key slicing (`'blocks.3.attn.qkv.weight'` → `attn.qkv`); OOM fallback (non-reentrant checkpoint works with an input that needs no grad); record alignment by (phase, arm, id); cluster weights; shared block redraws; Bonferroni level; judge/three-way/domain classes against RULES §4–5; both sample sha256s; sample_nyu draw; NYUv2 ids have the format X24 used with the same loader; G1c/G1d at 1e-7 is achievable (X32's analogous G1b gave exactly 0 on the same GPU).

## Findings

1. **blocking — the indoor phase will probably be cut, so the brief's domain question ends NOT MEASURED.** `x33.py:435-436`, `RULES.md:147`, `RULES.md:73`, `analyze.py:262-263`.
   - Evidence: X32's run on the same GPU and photos (`X32.../results/run1/run.out.txt`) measured 65 s per 200 photos for one full pass with U and K, i.e. 0.325 s per pass; photo loading 44 s; the 64-photo gradient pass about 60 s. With replay, an arm saves on average 0.48 of the encoder, so an arm costs about 0.20–0.26 s (0.325 s if the decoder and the two CPU shift solves dominate).
   - Then one `cal` photo (full + 48 arms) takes 10–13 s (16 s worst), `cal` ≈ 11–14 min (17 worst); with ~2 min setup (MoGe and DINOv2 sha + load, 328 photos, 96 GPU SVDs) and 1 min gradient, `cal` ends at ≈ 14–17 min. `nyu` needs another ≈ 12–15 min, so it ends at ≈ 26–32 min against the 26-min stop. Central estimate: ~40–50 of 64 indoor photos, and `full = Nd.n(kind) == 64` turns the whole domain result into "NOT MEASURED (indoor incomplete)". The RULES' "cal and nyu fit" is not backed by a number.
   - Fix (pick one, write it in RULES §8 with the X32 timing):
     - (preferred) Run removal before SVD in both domains. Phase order `cal` (gradient + skip), `nyu` (gradient + skip), `cal_svd`, `nyu_svd`, `held_skip`, `held_svd`. Removal in both domains then costs ≈ 2 + 1 + 7 + 1 + 7 ≈ 18 min (≈ 21 min worst), so both of the brief's questions are safe on the primary metric. Only the secondary SVD verdict carries the risk. In analyze, read the SVD costs from `cal_svd` and `nyu_svd` (each phase writes its own `full` line, so no duplicates in `order`). Make the removal verdict's `complete` check skip + gradient + bi only, and the SVD verdict's check `cal_svd` only. Build the planted control after `cal`.
     - Or keep the order and ask the lead now for a 45-min limit.
   - In either case:
     - log after the first `cal` photo a projected end time for every phase;
     - declare a minimum indoor count now (e.g. ≥ 48 photos, count printed) instead of all-or-nothing 64.

2. **should fix — the brief's held-out repeat (item 1: "Repeat on X32's 200 held-out photos as a check") cannot run in this budget.** `RULES.md:142-147`. 200 photos × 25 passes ≈ 20 min for removal alone. As written, the check will report a handful of photos, or none. Fix: either declare a subset now (e.g. 21 photos = one per drive, removal only, ≈ 2.5 min, after the removal phases of finding 1), or get the lead's written yes that the held-out check is dropped or moved to a second job. Do not leave it to the hard stop.

3. **should fix — an exception in one arm kills the one-shot run.** `x33.py:326-331` (and the G1c/G1d calls).
   - `infer()` calls scipy `least_squares(method='lm')`. It raises `ValueError` if a masked point gives a non-finite residual at shift 0, e.g. z = 0 exactly with MoGe-2's default `remap_output='linear'`, or inf/NaN points from a wrecked arm such as skip0 or skip23.
   - X32 survived ~2,800 wrecked passes, so this is unlikely, but X33 runs ~6,000 single-block removals and has no guard.
   - Fix: wrap each arm's `once()` in try/except. Write the line with `error=<type>` and metrics `None`, and continue. Pre-declare in RULES §2 how analyze counts it: e.g. the photo is kept and the arm's AbsRel is set to the arm's worst finite value on that photo set, or the photo is dropped from every arm and the count is reported. Never drop silently. Also count `K_bad`/`U_bad` per arm in analyze (AGENTS §6 asks that failures be reported); today they are written but never summarised.

4. **should fix — a free check of the gradient pass on the real model is unused, and prior knowledge is undisclosed.** `X32.../results/run1/fisher.json` holds `per_photo_block_mat` (64×24×4), computed with the identical definition on the identical 64 photos in the same order.
   - Fix: in analyze (or as a non-stopping gate in the job), compare X33's `g2` with it, e.g. max relative difference ≤ 1e-3 per block mean, and Spearman of the block scores = 1. This catches any wiring error in `grad_pass` (W/R/G lists, requires_grad, checkpoint path), which the selftest does not cover (finding 6).
   - Also say in RULES §0 that X32 already reported "Fisher score tracks depth" on these photos (commit db6c70f). Signal (a)'s ranking is therefore known before P2–P4 are written.

5. **should fix — analyze can crash after the run with ZeroDivisionError.** `analyze.py:241-242`.
   - The point partial Spearman divides by `sqrt((1-r_sd²)(1-r_gd²))`. If a signal is exactly monotone in the block index, r_sd = ±1 and analyze crashes. This is plausible for (c): fine-tuning deltas often grow steadily with depth, especially under layer-wise learning-rate decay. The crash comes before `verdict.json` is written.
   - Fix: return NaN when the denominator is 0, as `partial_boot` already does, and print "undefined: the signal is a monotone function of depth". Such a signal is then "depth" by construction, which RULES §10 should say.

6. **should fix — the selftest does not run the job's code paths.** `selftest.py` (whole file).
   - It tests the pure helpers and analyze. It never runs `grad_pass`, `gt_pass`, `Once`, `Clock`, the OOM fallback, the planted-building block in `main` (`x33.py:449-459`) or the `signals_*.json` writing. Those are exactly the parts that run once on the GPU.
   - Fix: add a stub integration test. A fake `m` with `encoder.backbone.blocks` = the toy 24-block stack (with `ls1/ls2.gamma`), `encoder.intermediate_layers`, a `forward(image, num_tokens)` returning `points/mask/metric_scale`, and an `infer()` that calls `self.forward` like MoGe's. Monkeypatch `k_depth`, or give the toy points a valid layout. Then run `grad_pass` (compare `gate`, `gw`, `gdw` with `torch.autograd.grad` on the toy), `gt_pass` with a `Clock` that stops after k photos, and `analyze.analyze` on the written files (check `bi_ids` alignment and the cut-phase handling).
   - Also tighten two loose checks: `selftest.py:229` accepts UNINFORMATIVE or NOT DECIDED, and `selftest.py:232` accepts KILL or NEITHER. Each could pass for the wrong reason, so assert the exact outcome the synthetic case is built for.

7. **should fix — non-finite gradients pass the completeness check silently.** `analyze.py:206`, `analyze.py:104-108`, `x33.py:283-285`.
   - `complete` checks `done == 64` but not finiteness. One photo with a NaN loss (empty `v`, or `h = 0` in `implicit_shift`) makes every gradient signal's mean NaN. ρ is then NaN, the judge silently says NEITHER, and `perm_p` returns p = 1/10001 because `r >= NaN` is all False.
   - Fix: in the job, log non-finite losses or statistics per photo. In analyze, add "a verdict signal is non-finite" to the NOT DECIDED reasons. Make `perm_p` return NaN when `obs` is NaN.

8. **minor — the planted control is weaker than RULES §5 says.** `RULES.md:98-100`, `x33.py:451-456`. The job reads `records.jsonl` from disk, not "in-memory removal costs", and analyze reads the same file with the same arithmetic. Recovery therefore tests analyze's block and photo alignment only, not the job's measurements (G1c/G1d and finding 4 do that). Reword, and keep the power reading (its interval) as its main use. The planted signal also has no photo noise, so it slightly overstates the power available to the real signals. Say so.

9. **minor — the UNINFORMATIVE threshold does not match its stated reason.** `RULES.md:95`, `analyze.py:228`. With split-half reliability 0.5, a perfect signal's ceiling is about √0.5 ≈ 0.71, which is above 0.6. The reason "even a perfect signal could then not reach ρ ≈ 0.6" fits a threshold of 0.36 (= 0.6²). Change the threshold or the sentence.

10. **minor — the "not robust" PASS label is promised but not produced.** `RULES.md:86` against `analyze.py:228-233`. The code outputs `PASS` plus a `bonferroni_robust` list; it never writes "PASS (95 %), not robust to testing four signals". Emit that string in `verdict` when `passing` is non-empty and `bonferroni_robust` is empty, so the blind recount and RESULT.md cannot drift.

11. **minor — KILL's power is unstated.** `RULES.md:87`, `RULES.md:168`. With 24 blocks drawn with replacement, an interval excludes 0 only for ρ ≳ 0.4. KILL therefore means "no signal reaches about 0.4", not "the signals carry no information". Say this in §10. A second planted row at ρ = 0.4 (description) would show it.

12. **minor — no alignment-free description metric.** `x33.py:39-44`. Raw AbsRel K changes mix structural damage with shifts of the metric scale. On KITTI a removal can even lower AbsRel if it happens to correct a scale bias; this matters most for the small SVD costs. Add `absrel_med` (prediction scaled by exp(−e) per photo) to `metrics()` as a labelled diagnostic. It cannot be added after the run, because no depth maps are kept.

13. **minor — description extras that cost nothing.**
    - (i) The first-order Taylor terms −mean(Σ g·w) and −mean(Σ g_γ·γ), signed, are already in `gw` and `gate`. The model is not at a minimum of the KITTI loss, so the linear term may dominate the quadratic; print them in analyze.
    - (ii) A tap indicator (blocks 5, 11, 17, 23) as a covariate, beside depth. X32's review raised the taps.
    - (iii) `analyze.py:277`: `prediction_domain_model.holds` is False when the domain is NOT MEASURED; report "not measured" instead.
    - (iv) `job.sbatch:3`: X32's sacct shows 2 CPUs while OMP and MKL use 4 threads, and each pass runs two scipy solves on the CPU. Add `#SBATCH -c 4` if the lead agrees; it may also help finding 1.
    - (v) NYUv2 places by number // 8 may split one room into several "places". Each indoor photo is its own cluster, so indoor intervals may be too narrow. Add this to §10.

## Counts
blocking 1 · should fix 6 · minor 6 (13 findings).

## Replies (author, before the freeze)
1. **Taken.** The phases now run removal first in both domains: `cal`, `nyu`, `cal_svd`, `nyu_svd`, `held` (RULES §8). The job logs a projected end after each phase's first photo. The indoor domain result needs ≥ 48 photos (RULES §4). I also asked the lead for a 45-min limit; without a yes before the launch, the run uses 30 min.
2. **Taken.** The held-out check is "as many photos as fit, round-robin, at least 21 (one per drive), else NOT MEASURED", and the lead is told. It is one `held` phase with both arm kinds on the same photos.
3. **Taken.** `run_arm` catches any exception per arm and writes the error. A failed arm takes the phase's worst finite value; a failed full pass drops that photo from every arm, counted (RULES §2). Failure counts and bad-pixel shares per arm are printed.
4. **Taken.** `analyze.py` takes X32's `fisher.json` as a third argument: block Fisher max relative difference ≤ 1e-2 and Spearman ≥ 0.99, else NOT DECIDED. RULES §0 now states X32's result and the lead's literature prior.
5. **Taken.** `partial()` returns NaN when the denominator is 0; RULES §3 says such a signal is depth by construction.
6. **Taken.** The selftest now runs `grad_pass` (compared with an independent autograd pass), `run_phases`/`gt_pass`/`Once`/`Clock` on a toy MoGe stand-in, the hard stop, a failing arm, the cost files and `analyze` on the toy output. Every made-up case asserts one exact outcome (PASS, DEPTH ONLY, UNINFORMATIVE, KILL, NOT DECIDED). 48 checks pass.
7. **Taken.** The job logs non-finite losses or statistics; analyze makes "a verdict signal is not finite" a NOT DECIDED reason; `perm_p` returns NaN for a NaN signal.
8. **Taken** (reworded in RULES §5). The planted signal is now built by the job's own arithmetic (`job_costs`), separate from `analyze.py`.
9. **Taken.** The threshold is 0.36 (= 0.6²).
10. **Taken.** `judge()` emits "PASS (95 %), not robust to testing four signals".
11. **Taken.** A second planted signal at ρ = 0.40 (description); the power is stated in RULES §5 and §10.
12. **Taken.** `absrel_med` (median scale removed per photo) is recorded as description.
13. **(i)** taken (`t1_w`, `t1_gate`); **(ii)** taken (`taps`); **(iii)** taken; **(iv)** not possible: iLab's Slurm rejects `#SBATCH -c` (TOOLS.md); **(v)** taken (RULES §10).

**Also from the team lead before the freeze:**
- signal (f), the block index with later meaning less important, is a baseline every candidate must beat (a PASS requires it; otherwise DEPTH ONLY);
- the prior for (c) is a negative sign (P3);
- `cost_cal.json` is written for X35.
