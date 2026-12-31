# X38 P2 pre-registration review (P2_RULES.md v2)

**Reviewer:** fresh subagent (statistics + ML engineering), 2026-12-29. No files were edited, nothing was committed and no cluster command was run.
**Read:** P2_RULES.md v2; `p2_closure.py`; `p2_eval.sbatch`; `configs/{base,p2a_selfdistill_vitb,p2b_vitl_to_vitb}.json`; `train_student.py` (EMA, DecayToInit,
online_targets, probe, train_step, resume); `evaluate.py` (student loader); `judge.py`; `train.sbatch`; PLAN §4/§5; DEV_TIER §4; X41 RESULT.
**Tests:** `pytest test_train.py test_eval.py` gave **52 passed** in 69 s. No test covers `p2_closure.py`.
**Synthetic check** (Mac, scratch dir, using `p2_closure.closure` on made-up records: 7 sets × 60 places × 7 photos). The table is in F2 and F5.

## Verdict: launch after the listed changes
- **Step 1 can launch now:** the preflight, `vitb_init`, `moge2` and the parity run. Its records are needed whatever the fixes are.
- **Training should wait** for F1 to F5. They change what is trained, the budget and the gated rules.
- F6 to F8 should be done before launch. F9 is a change of wording.

**What is already correct:**
- **Same evaluation for `vitb_init` and the students:** both go through `evaluate.student()`.
  - Both use a fresh `MoGeModel(**model_config)` with a strict load, in fp32 (no `enable_mixed_precision`).
  - Both use `num_tokens_range[1]` = 3,600 tokens and frame W. The trainer copies `model_config` from the init file.
  - L goes through x22's sha-checked `Model`, which builds the same `MoGeLike`. PC4 tests that the two ways of building it agree.
- **Labels:** `moge2` is `microsoft/moge-2-vitl` (x22 SHA `3eefd4ab…`), camera U, 512-px long side, 3,600 tokens, bf16. X38a 2.2 checked bf16 against fp32: within ±.001.
- **EMA:** it is an exact lerp, so it is bit-stable at the fixed point.
  - Its warm-up keeps decay at (1+t)/(10+t) for all 2,000 steps: about .9955 at the end, an effective window of about 220 steps, and an init share of about 0.
  - So in (b) the EMA does not stay near the start because of the warm-up.
- **DDP:** 2 GPUs × 2 photos × 8 micro-steps = 32 views per step (`train_student.py:1269`).
- **Data exclusions:** web-only shard span (tested), `dev_holdout` through `split`, the dedupe list, and the family rule. The dev tier is used only as a gate (§8).

## Findings, ranked

### F1 (high; wastes about 7 GPU-h): P2(a) is a zero-gradient identity test that takes half the budget, and its ±2% band is far looser than its prediction
- **Where:** §1, §6 (a) (lines 112–121) and §11 table (lines 270–283).
- **Why it matters:**
  - At the online fixed point the loss is 0 for any photo, so the result does not depend on the learning rate, warm-up, number of steps or what the data contains.
  - So (a) does not test the data, despite §1. It tests DDP, EMA, the decay anchor, the checkpoint and the loader, all with zero gradients.
  - The 165-step run has already shown drift exactly 0.
  - It costs about 8.0 + 0.85 GPU-h out of 18.
  - Its prediction is gain 0 [0, 0], but the PASS rule accepts up to ±2%. A defect that shifts the output by 1.5% would pass: for example the wrong weights key, or weights rounded to bf16.
  - The only non-zero gradients come from the online fallback (`train_student.py:636–649`): a sample whose teacher mask has fewer than 64 pixels keeps its **stored** label. That is the known mismatch of 0.05–0.14 in log depth.
- **Fix:**
  - (i) Gate (a) on identity.
    - A CPU check of the checkpoint: every tensor of `ema.shadow` and of `model` equals θ0 (or is within 1e-6 relative).
    - Dev drift (`p2_closure --drift`): max |Δe| ≤ .001 and median ≤ .0001 on U and K (PC4's bar).
    - Keep the ±2% intervals as reported numbers only.
  - (ii) Shorten `p2a_s0` to 250–500 steps (`--set steps=500`). That still covers DDP, a checkpoint and a resume (test one resume on purpose), EMA, decay and the loader.
  - (iii) In online mode, give fallback samples weight 0 instead of the stored target, or at least gate on `online/stored_frac` = 0 or on knowing its cause.
  - (iv) Evaluate p2a on `--part=0/20` only. The weight-identity check makes the full pass redundant.
  - Together these save about 6.5 GPU-h.

### F2 (high): (b) cannot tell real learning from L ("capacity") from a single global change of log scale
- **Where:** §6 (b) (lines 123–135) and `p2_closure.py:62–79`.
- **Why it matters:**
  - Synthetic test: a "student" S = B − .03 in e, which never sees L, gets **f = .78 [.69, .88]: PASS** at an 11% B→L gap.
  - X41 (`RESULT.md:31`): the trivial arm "MoGe-2 L + .0407" is +18.9% over B, more than L itself (+12.9%). So on the benchmarks the camera-U gap is largely a global bias.
  - The stored-label path brings a per-image log-scale offset of about .045 ln from the token count alone (TRAIN_SPEED). That is the same size as the whole gap (about .02–.03 at E_B ≈ .14–.2).
  - So f ≥ .5 can come from a learnt global rescale, in either direction, and the direction would be luck.
- **Fix:** add a control, PC5, before training, and a gated residual.
  - **PC5 (step 1, uses no truth):** the closure of B shifted by L's global offset, c_L = sets-equal mean of mean_photo(e_L − e_B). If it is ≥ .5, camera-U size error on this tier does not test capacity. The lead then picks the readout before any training.
  - **Gate:** f_resid = f(S) − f(B + c_S) with c_S = the sets-equal mean of (e_S − e_B). Its lower end must be > 0. One global constant is used; per-set shifts are reported only.
  - **Also report** the signed mean e per set for B, L and S.
  - Implement both in `p2_closure.py`.

### F3 (high): the seed plan cannot settle (b), and the budget plan leads to "undecided"
- **Where:** §6 (lines 129–130), §11.5 (lines 299–301), §13 (lines 317–320) and PC1 (lines 162–163).
- **Why it matters:**
  - §13 estimates the seed SD of f at .34–.45. That is wider than the whole ±.15 band, and two seeds still leave about .24–.32.
  - PC1 puts .54 of planted students in the near-margin band at f = .5, and .37 at f = .75.
  - A second seed "never fits" the budget, so the likeliest outcome is P2 stopping undecided.
  - `judge.Pair`'s bootstrap with replacement from k seeds understates the seed variance (DEV_TIER §4). At k = 2 the understatement is a factor of √2 in SD.
- **Fix:**
  - Spend F1's saving on running `p2b_s1` **unconditionally**. It also gives NEXTGEN's first measured seed noise, which DEV_TIER says P3's power analysis needs.
  - Gate on s0+s1 with the seed part of the interval corrected, or require pooled f ≥ .5 with the lower end > 0 **and** f > .35 for each seed.
  - Drop the near-margin rule for (b).
  - Projected total ≈ 16.8 GPU-h: preflight .2, step 1 2.2, two p2b runs 2 × (5.8 + .85), p2a at 500 steps about 1.1.

### F4 (high): no gated check catches harm from training with real gradients
- **Where:** §6 "Also reported" (lines 136–140) and §11 cut 1 (line 293). PLAN `PLAN.md:56` says P2 exists to catch harm like X32b's.
- **Why it matters:**
  - (a) has zero gradients.
  - (b) gates only camera-U size error. K, AbsRel, shape and F1 are only reported, and cut 1 removes K for `p2b_s0`.
  - So a recipe that rescales well but damages shape or camera K passes P2.
- **Fix:**
  - Add a gated harm guard for each p2b seed, against `vitb_init`: camera-K size error, AbsRel (U and K), aligned AbsRel and δ1.
  - FAIL if any interval lies wholly below −2% (−2 points for δ1). The exception is a mark where L itself is behind B; there compare with L.
  - Take `p2b_s0` out of cut 1.

### F5 (medium): the code does not flag a ratio whose denominator interval includes 0
- **Where:** `p2_closure.py:37–38` and `67–75`; §7 PC2/PC3 fallback (lines 171–172).
- **Why it matters:**
  - Synthetic test with the L-over-B gain at +0.2% [−0.9, +1.4]: S = B − .03 gets f = **+37.6 [−222, +229]**.
  - The code prints verdict FAIL with near_margin False. It does not say "unreadable".
  - Other redraws could give a lower end > 0 and a meaningless PASS.
  - The fallback "P3 may start on (a) alone" would then rest on an identity test.
- **Fix:**
  - `closure()` should return `UNREADABLE` unless `word_L_over_B == 'ahead'` and `design_ok`.
  - Print the share of redraws with E_B − E_L ≤ 0.
  - Gate in linear form: E_S ≤ (E_B + E_L)/2 at the point, and the interval of E_B − E_S lies above 0. These are the same rule when the gap is positive, and stable when it is not.
  - Name the fallback readout now. One option: the truth-free distance to L's labels on web photos outside the 25k pool.

### F6 (medium): (a) can pass trivially
- **Where:** §6 (a) and §9 order (line 207).
- **Why it matters:** a dead optimizer gives drift 0 too: `opt.step` never called, an empty trainable set, an EMA that never updates, or a checkpoint that holds θ0.
- **Fix:**
  - A PASS of (a) also requires the p2b run, which uses the same code, to show `grad_norm` > 0, `probe/ema/drift_rms_log` > 0 at step 2,000, `ema/init_share` < 1e-3, and raw weights ≠ θ0.
  - Read (a) only after (b)'s run has ended.

### F7 (medium): (b)'s failure diagnosis cannot be read from the probe
- **Where:** §6 (lines 149–151); `base.json` probe settings (2,500 tokens, 300k px); `train_student.py:1398` and `1437`.
- **Why it matters:**
  - `target_abs_log` is computed at 2,500 tokens on a 300k-px view, while the labels were made at 3,600 tokens.
  - So it includes a floor of about .045. It is also |·| only, with no sign.
  - "Barely falls, so under-fit" therefore cannot be read from it.
- **Fix:**
  - Set `probe.tokens` to 3600 in both P2 configs. The test allows this, because the two configs still differ only in `target`.
  - Log the signed mean log offset as well.
  - Write the step-0 value into P2_RESULT.

### F8 (low): small fixes to the run checks and the code
- **`vitb_init` weights file is not checked:** `p2_eval.sbatch:18` takes the weights file with `ls | head -1`, and `evaluate.py` does not check its sha. Add "the `vitb_init` meta sha256 = `16b8110e…`" to the §7 run checks.
- **No tests for `p2_closure.py`:** add synthetic tests for S = L → 1, S = B → 0, s0+s1 columns, a set dropped below 99%, and UNREADABLE.
- **The (a) rule is applied by hand:** encode it, or name the JSON fields it reads.
- **World size on resume is not checked:** require `world_was == 2` at every resume event. `accum` is recomputed silently if the GPU count changes.

### F9 (wording, for (c)): what a PASS of (b) establishes for P3
- **It shows:** the stored-label path and the recipe can move a ViT-B's camera-U size error toward a teacher of the same family and output convention, on the dev ranking tier, in 2,000 × 32 views.
- **It does not show:**
  - transfer from teachers of other kinds, or from the consensus (P3's default);
  - a student that goes beyond its teacher;
  - gains with camera K or in shape;
  - behaviour at 100k photos and 4,000 steps;
  - no harm (unless F4 is adopted);
  - that the gain is per photo rather than a global rescale (F2).
- Say this in §13.
