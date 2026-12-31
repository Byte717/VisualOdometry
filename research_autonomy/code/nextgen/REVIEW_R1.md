# NEXTGEN code review R1 (fresh reviewer, 2026-12-28)

Scope: `shards.py`, `label.py`, `targets.py`, `augment.py`, `train_student.py`, `evaluate.py`, `judge.py`, `prep_dev.py`, the `models.py` diff (99609868), and their tests. I edited no code.
Tests: `OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -m pytest -q research_autonomy/code/nextgen/` gave **57 passed** (28.9 s).
Scratch check (outside the repo): `$TMPDIR/opencode/r1_shear.py` drew 300 crops from the default augmentation on 1024×768 and 1024×576 photos at 60° and measured the shear (numbers in F3).

Findings are ranked by how much they could silently bias results or waste GPU time. Each one gives where it is, why it matters, a fix, and a test that would catch it.

---

## F1 — HIGH — The trainer ignores both training-exclusion lists (leakage)
- **Where:** `train_student.py:674-685`. The pool filter checks only `split` and whether labels exist. `ShardReader` (`:463-485`) indexes every photo in `images/*.tar`.
- **Why it matters:** two documents say the trainer must skip these photos, and it does not:
  - `ACQUISITION.md:190`: "the newly matching keys go to `manifests/excluded_after_shard.txt`. The trainer must skip them." These are the photos that a later dedupe matched to evaluation photos (`acquire.py:1103-1105`). They stay in the shards and will also be labelled.
  - `DEV_TIER.md:13-14`: the trainer must check `exclude_from_training.families` and `.sites` in the dev manifest. `x38a/train_tower.py:252` does this check, but `train_student.py` does not.
  
  As things stand, a near-copy of an evaluation photo, or a report-only site in a GT source (the `p3_gt_only` / `NG_GT` arm), would enter training without any warning.
- **Fix:**
  1. In `StudentData.__init__`, read `<root>/manifests/excluded_after_shard.txt` for each source and drop those keys.
  2. Add a required `data.dev_manifest` (or `$NG_DEV_MANIFEST`) and drop photos by family and site, as `train_tower.py` does.
  3. Record the counts dropped and the sha256 of each list in `run_info.json`. Refuse to start if the dev manifest is missing.
- **Test:** call `write_synthetic` and write `manifests/excluded_after_shard.txt` naming `syn_00003`. Assert that `syn_00003` is not in `StudentData(cfg).items[0]` and that run_info reports `dropped=1`. Repeat with a manifest that excludes a GT site.

## F2 — HIGH — The P2(a) no-harm control can fail because of the objective, not the data
- **Where:** `train_student.py:54-60` (LOSS_B sets no `beta`) and `configs/base.json` (`focal.beta = 0`). The behaviour is shown by `test_train.py:281-311` itself.
- **Why it matters:** with MoGe's default L1 (beta 0), the gradient does not vanish when the student equals the teacher. The test asserts `res['geom','self'][1] > 0.1 * res['geom','perturbed'][1]`. Adam normalises this rounding-level sign noise into full-size steps: up to 5e-5 on the heads and 1e-5 on the encoder, every step. This is the X32b mechanism. P2(a) would then "fail" because of the recipe, and the plan would go back to fixing a recipe that the test already shows is at fault.
- **Fix:** before reading P2(a), choose between two options:
  - set `beta > 0` (Huber, e.g. .05) on the global, patch and focal terms for every arm (one recipe for all arms), or
  - keep L1 and run P2(a) twice, at beta 0 and beta .05, so the mechanism can be told apart from real harm.
  
  Record the choice in the X38 rules.
- **Test:** an extended `test_self_distillation_is_at_the_minimum` that takes 20 Adam steps from the teacher (stub, the real `param_groups`, lr 1e-4) on the config that P2(a) will actually use. Assert that the probe `drift_rms_log` stays below 1e-3.

## F3 — HIGH — Off-centre crops are labelled as on-axis (wrong geometry in most crops)
- **Where:** `augment.py:27-28` sets `principal_point='centre'` and `max_offset=1.0` as defaults, and no config overrides them. The intrinsics come from `augment.py:59-72`, and the points are built in `train_student.py:300`.
- **Why it matters:** MoGe's own loader avoids this. It warps the view (a camera rotation onto the crop centre, `moge/train/dataloader.py:323-346`) so that the principal point really is at the centre. A plain crop that claims a centred principal point gives target points that are sheared by Δx/z = |c_box − .5| · 2 tan(fov/2). The scratch measurement over 300 default crops at 60°:

  | Photo | Median shear (rad) | p90 | Max | Share of crops > .05 rad (≈3°) |
  |---|---:|---:|---:|---:|
  | 4:3 | .043 | .174 | .29 | 45% |
  | 16:9 | .081 | .222 | .36 | 66% |

  A ground plane is tilted by about that angle, so 10–12° at p90. The focal recovered from the target points still equals the crop FOV (also measured), so the focal term does not notice the problem. However, the image content (horizon and vanishing points) contradicts the targets. The student gets conflicting shape supervision on most crops, the normals target is rotated by the same angle, and in P2(a) even perfect self-labels no longer match the model's own output on the crop.
- **Fix:** do one of the following:
  - port MoGe's `warp_perspective` re-centring for the image, `logd` (as axial depth after the rotation) and the masks, or
  - set `max_offset = 0` (centred crops only: zoom, aspect and flip are kept) for P2 and every P3 arm.
  
  `'true'` is not a fix on its own, because `predicted_log_tan_half_fov` assumes centred uv.
- **Test:** for 200 default `augment.apply` draws on a synthetic ground plane, refit a plane to the target points built with `crop_intrinsics`, and assert that its normal is within 0.5° of the true normal. This fails today: p90 is about 10°.

## F4 — MEDIUM-HIGH — Consensus can mark sky as valid; the student's mask then includes sky
- **Where:**
  - `targets.py:141-152`: `valid = count >= k` and `neg = count == 0`.
  - `configs/base.json`: `k = 2`.
  - `train_student.py:516`: the reader drops `own_mask`.
- **Why it matters:** unik3d and unidepth_v2 have no mask of their own, so a pixel is valid for them whenever the depth is below 1000 m. If both return finite sky depths below 1000 m, every sky pixel has a count of 2 or more and becomes a valid target, even though the three MoGe-like teachers reject it. Then:
  - `neg` is empty in the sky, so the mask BCE pushes the student's mask toward "valid" there;
  - `edge_loss`, the patch losses and the normal map get sky geometry.
  
  At evaluation, `MoGeModel.infer` uses the predicted mask in `recover_focal_shift` (`v2.py:286-301`), even with `apply_mask=False`. Sky points would therefore move the recovered focal and shift, which changes the U-mode size error.
- **Fix:**
  1. Carry `own_mask` through `ShardReader.load` (`train_student.py:516`).
  2. Make validity and negatives depend on the mask-bearing teachers. For example: valid needs count ≥ k **and** a majority of the mask-bearing teachers valid; neg = the mask-bearing teachers reject the pixel.
  3. Before deciding, measure on the 40 smoke photos the share of pixels where all MoGe-like teachers are invalid but both Uni teachers are valid.
- **Test:** three masked teachers invalid in the top rows and two no-mask teachers at 300 m there. Assert that `build_target(...)['valid']` is False and `['neg']` is True in those rows.

## F5 — MEDIUM — The EMA has no warm-up, so the gated weights are part initial weights
- **Where:** `train_student.py:269-288` (decay .999 from step 0) and `:1014` (the exported `ema_model.pt`).
- **Why it matters:** after N steps the initial weights still make up .999^N of the EMA: 13.5% after 2,000 steps (P2a and P2b) and 1.8% after 4,000. P2(a) is gated on the EMA ("within ±2%"), so the EMA dilutes harm and makes the control easier to pass. P2(b)'s "closes ≥ 50% of the gap" is made harder to pass in the same way.
- **Fix:** use the decay min(.999, (1+t)/(10+t)) (timm/MoGe-style warm-up), or bias-correct. Evaluate both `model` and EMA for the P2 gates, and log the share of initial weights.
- **Test:** run 10 steps with a constant parameter update and assert that the EMA equals the bias-corrected mean of the visited weights, i.e. that the share from the initial weights is ≤ (1−decay)-scale.

## F6 — MEDIUM — `evaluate.py` cannot load the trainer's real checkpoints with the documented key
- **Where:**
  - `evaluate.py:117-124` (`weights`);
  - `DEV_TIER.md:167` (documents `--key=ema`);
  - the trainer writes `ema = {'decay', 'shadow'}` (`train_student.py:283`, `:984`) and `ema_model.pt = {'model_config', 'model'}` (`:1014`);
  - the test fixture invents a flat `ema` dict (`test_eval.py:86`).
- **Why it matters:**
  - On `checkpoints/NNNNNNNN.pt`, `--key=ema` raises "missing all keys".
  - On `ema_model.pt` it raises KeyError.
  - Each failure costs a GPU job.
  - The obvious workaround, `--key=model` on a training checkpoint, would score the raw weights under an arm name that implies EMA.
- **Fix:** in `weights()`, unwrap `sd = sd['shadow']` when it holds 'shadow'. For a file with only `model` + `model_config`, accept `--key=ema` only if the file is the trainer's EMA export, using a marker key such as `'ema': True` added in `export_ema`. Write the key actually used into `meta`.
- **Test:** run `train_student.main(['--dry', ...])`, then load `checkpoints/latest` and `ema_model.pt` through `EV.student(..., 'ema', 'cpu', ...)`. Assert that the weights equal `Trainer.ema.shadow`.

## F7 — MEDIUM — Separating H2 (privileged) from H4 (EXIF focal) is confounded
- **Where:** `targets.py:78-80` and `:155`, and `configs/p3_consensus_priv.json`.
- **Why it matters:** K labels store `fov_x` = the EXIF FOV. With `privileged: true` and `use_exif: false`, the consensus focal target on EXIF photos is therefore the EXIF focal anyway. The "priv" arm differs from "consensus" in both the depth targets (H2) and the focal supervision (H4), so H2 cannot be credited on its own.
- **Fix:** add `target.focal_from: 'U' | 'selected'`, so that the priv arm can take its focal from the U labels. Alternatively, run the 2×2 design (priv × exif).
- **Test:** an EXIF photo with privileged=True and use_exif=False and `focal_from='U'`. Assert that `fov_x` equals the U-label mean and not the EXIF value.

## F8 — MEDIUM — Startup cost will strand GPUs at the P4 scale
- **Where:**
  - `train_student.py:491-493`: `labels_of` scans every (teacher_cam, shard) entry for each photo.
  - `:674-684`: this runs on rank 0 first, then on the other ranks after the barrier (`:837-841`).
  - The NCCL timeout is 30 minutes (`:797`).
- **Why it matters:** each photo costs a loop over (number of label dirs × number of shards). That is about 1e8 iterations at 100k photos and 1e9–1e10 at 400k–1M. Every GPU sits idle meanwhile, and at P4 the barrier can time out.
- **Fix:** index by shard, `lab_by_sid[sid] = {name: members}`, then `labels_of = [n for n, mem in lab_by_sid[sid].items() if key+'.npz' in mem]`. Also build the eligible key list once on rank 0 and cache it next to the index cache.
- **Test:** 2,000 fake shard entries × 10 dirs with 50k keys. Assert that `StudentData` setup takes under 10 s.

## F9 — MEDIUM-LOW — Training resolution far exceeds label resolution (GPU waste, blurred targets)
- **Where:** `augment.py:27` (`image_area` 250k–1M px) and `shards.py:34` (labels at 512 on the long side).
- **Why it matters:** a full photo's label holds at most about 196k px. A 35% crop holds about 69k label px, which is then upsampled to as much as 1M px. The neck, heads and full-resolution losses scale with pixels, while the extra pixels carry no label information. The edge and patch_16 terms also see over-smoothed targets, which can hurt boundary F1 for reasons unrelated to the arm.
- **Fix:** lower `image_area` to about 150k–400k px for pseudo-label sources, or label at a long side of 1024 for the pilot. Log the ratio of training pixels to label pixels.
- **Test:** an assertion in `view()` that out_h×out_w ÷ (label pixels inside the box) is ≤ 4, logged as `label_upsample`.

## F10 — LOW — Judge intervals do not reuse Table 5's draws
- **Where:** `judge.py:73` (`self.sets` sorted alphabetically) and `:157`. `D.means` seeds each set by its position in the given list (`e28_without_diode.py:47-49`); e28/X22 use the order of `SEVEN`.
- **Why it matters:** for the same records, judge's intervals differ from Table 5/X22 by Monte Carlo noise. Dropping one set for missing values reshuffles the draws of every set after it. The point values are unaffected.
- **Fix:** seed each set by its canonical index: `SEVEN.index(s)` for the seven sets, and a fixed `crc32(name)`-based index for dev sets.
- **Test:** `judge.mark` on X22's records for const over moge2 (U, seven sets) reproduces e28's printed interval to all printed decimals, with and without `--sets` in a different order.

## F11 — LOW — Deployment path (a loud failure, but a wasted job)
- **Where:** `evaluate.py:32,44` loads `{dirname(nextgen)}/x25/run.py`, while `train.sbatch:25` and SMOKE.md deploy `nextgen/` to `$VO/code/ra/`.
- **Why it matters:** unless `$VO/code/ra/x25/run.py` exists, evaluate dies at its first import. x22 itself imports `models` from `$VO/code/ra`, which is the correct copy.
- **Fix:** let `harness()` look for x25 first at `$VO/code/x25`.
- **Test:** `evaluate.py moge2 --smoke` from the deployed path in the P0 check.

---

## Checked and correct (no action needed)
- **`e`, AbsRel, δ1, aligned AbsRel:** `evaluate.score` calls X22's `score` unchanged: same mask `(g>0) & finite & d>0`, prediction resized bilinearly to the truth grid with `nan_to_num` as in X22, and units in metres. `more()` computes AbsRel, δ1 (max ratio < 1.25), aligned AbsRel (median of the log ratio) and the `_c` fields on exactly those pixels.
- **Lost maps:** the rule (n ≥ .99 n_truth, `x22/judge.value`) applies to every arm.
- **Same photos for candidate and reference:** `mark` keeps only photos where every arm has finite `e` and the metric, and drops sets below 99% coverage (90% for boundary F1). The dropped sets are reported.
- **Boundary F1:** it matches `moge/test/metrics.py:90-119`: pairs, thresholds and weights are the same, with the mask taken from X22's.
- **Judge weighting and sets-as-sample:** places equal in a set, photos equal in a place, and sets equal match `e28.means`. Leave-one-set-out reuses the same draws. The sets-as-sample interval calls X29b's `over_sets`.
- **Labels (`shards.py`, `label.py`):**
  - The masked log-depth resize (normalised convolution with a PIL-like widened triangle kernel and nearest-neighbour `valid`) is correct, and `logd` = 0 off the valid set.
  - K-mode intrinsics: f = w / (2 tan(fov/2)) with the centre at (w/2, h/2).
  - Done/resume, partial-run redo, the settings and weights guards, failure accounting tied to the run, and atomic writes all hold.
- **`models.py`:** existing paths are unchanged (`return_mask` defaults to False and the old outputs are identical).
- **Trainer mechanics:**
  - DDP: `no_sync` on accumulation steps, every output touched with zero weight, `find_unused_parameters=False`, and the parameters reported as unused are frozen.
  - Non-reentrant checkpointing.
  - bf16 is autocast only on the encoder, not a cast of the weights.
  - Resume reloads weights after the DDP wrap on every rank.
  - LLRD and warm-up follow the formulas in the docstring.
