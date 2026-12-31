# VOD-E030 build: layout X (HYB221 / TB0 students) in heal.py

Builder record for design_final.md (Design B). Staging tree only:
- /private/tmp/claude-502/s/825626827942/scratchpad/vodstage6/research_reset/vodepth/heal.py
- tests/test_heal_x.py (new)

No other module was changed and no helper module was added. Every existing test is unedited. The live repo still has the original heal.py (c24f9aca…). CPU only, OMP_NUM_THREADS=2, one test process at a time. No real weights were loaded.

## 1. What was built (heal.py, +1,161 / −10 lines vs a30/orig/heal.py)

**New code** (module section "Layout X", between `remove_new_hooks` and "# Loss"):
- **Lazy imports:** `_scalefit()`, `_harness()`, `_widthprune()`.
- **Classes:**
  - `HybTrunk(T.Trunk)`, with `adapted` and `spliced`.
  - `AdapterLinear(T.TiedLinear)`: the private Parameter itself plus `lora_A` / `lora_B`, alpha = r.
- **Counting:**
  - `x_counts(spec, d, hidden, keep)`: F, P, tie LoRA, vectors and the ordered adapter sites.
  - `x_adapter_rank(counts, r, N)`.
- **Spec checks:**
  - `x_spec_info(spec_text, tokens, manifest, device)`: model-free; HYB via `SF.preflight_hyb`, TB0 via headfit/harness `tied_spec`. The spliced keep comes from the width plan's plan.npz.
  - `check_x_args(args)`: every refusal.
- **Materialize preconditions:** `x_available_gb()`, `x_other_mps_jobs()`, `x_preconditions()`.
- **Materialize child:** `materialize_child(argv, log)` (a module-level spawn; tests replace it) and `cmd_materialize(args)` (`heal materialize`).
- **Base cache:**
  - `x_cache_from_backbone`, `x_reference_outputs` (the G-S fingerprint), `x_gs_check`;
  - `x_save_base`, `x_load_base` (json checked against the run, file sha256, weights-only load, content digests).
- **Assembly and export:**
  - `x_assemble(base, state, rec, spec)`: the only assembly path.
  - `export_x(student)`, with `_x_weight` (fold W' = cast(W64 + s·B64·A64), skipped while B = 0), `_x_linear` and `_x_private`.
  - `x_add_adapters(student, sites, r, seed)`.
- **Export command:** `cmd_export(args)` (`heal export --exp-dir E --update U`).

**Healer methods:** `x_child_argv`, `x_materialize`, `x_checks` (G-A′ and G-S), `build_x`, `x_admit` (G-B), `x_meta`, `x_check_meta`.

**Edits to existing lines** (all 10 removed lines are listed here):
- `LAYOUTS` gains 'X' (`UNTIED_LAYOUTS` is unchanged).
- `EXIT` gains `not_admitted: 3`.
- `core_config`: 'rebuild_base' is skipped, and `X_DEFAULTS` are popped when default.
- `tied_positions`: a first branch for HybTrunk.
- `setup`:
  - `x_materialize()` runs before `load_moge_base`;
  - `build_x` is in the layout dispatch;
  - the rank and expected check and `tie_record` are skipped for X.
- `check_new_options`: `--match-trainable` is allowed for X, and `check_x_args` is repeated. Existing messages are unchanged.
- `save`: adds the `x_meta()` keys, X only.
- `resume`: `x_check_meta` runs on the latest.pt meta before `load_checkpoint`, so before AdamW's positional restore.
- `harness_read`: X uses `export_x`, with n_params asserted at every read; `harness_identity` adds the X keys.
- `_read_and_mark`: `x_admit` runs after the u0 read, before the read is marked done.
- Parser:
  - run options `--student-spec`, `--student-ref`, `--adapter-rank`, `--rebuild-base`;
  - new subparsers `materialize` and `export`;
  - `--match-trainable` help text.
- `main`:
  - `check_x_args` runs before anything is written (SystemExit "heal run refused: …");
  - dispatch for materialize and export;
  - `registered['layout_x']` (X only).
- Docstring: a section "Layout X" and the CLI lines.

**Functions reused unchanged:**
- scalefit:
  - `parse_subject`, `needs_admission`, `is_hyb`, `preflight_hyb`, `plan_dims`, `_base_subject`;
  - `resolve_subject`, `build_subject(…, guard=)`, `ref_backbone_sha`, `identity_vs_reference`, `compare_rows`, `_jsonable`.
- harness: `load_teacher`, `teacher_backbone`, `backbone_digest`, `state_digest`, `tied_spec`, `tied_rank_map`, `code_identity`.
- headfit: `_tied_namespace`.
- widthprune: `read_plan_npz`, `_blocks_arg`.
- tying:
  - `SharedWeights`, `tied_application`, `ComposedMLP`, `TiedLinear`, `Trunk`;
  - `spec_lora_params`, `TieSpec.mlp_entry` / `pair_ranks`, `TyingBuilder`, `variant('L')`, `_linear`, `_blocks`, `default_taps`, `common_prefix`, `sha256_file`.
- p1: `mac_memory`, `atomic_json`, `free`, `read_csv`.
- assets: `footprint`.
- heal's own:
  - `set_trainable`, `param_kinds`, `apply_ln_fix`, `_plain_layernorm`, `GuardLimits`, `memory_reading`, `guard_decision`;
  - `load_checkpoint`, `load_moge_base`, the heads objective, the grad checks, `harness_read`.

## 2. Design deltas (vs design_final.md)
1. **Block 0 in the student** is a `tied_application` over `SharedWeights({}, {qkv_s, proj_s, fc1_s, fc2_s})`: four private TiedLinear (kind 'untied', frozen). It is not a deepcopy of base block 0. `export_x` turns them back into nn.Linear, and G-A′ (digest equal to ROW's) proves the export identical.
2. **No separate `expected_trainable_x`.** `x_counts` gives F, P, tie LoRA, vectors and sites. `build_x` asserts the total, the 'lora' kind (tie LoRA + r·P) and the vector kinds (bias + norm + layerscale).
3. **Checkpoint meta** identifies the base by its **content digest** (`x_base_digest`, `harness.state_digest` of the cached state) plus the backbone sha256, not by the file sha256. base_u0.pt's embedded meta has no timestamp. This makes a run resumable after `--rebuild-base`, which must reproduce both digests (tested). Other meta keys: `x_student_spec`, `x_student_ref`, `x_adapter_rank`, `x_adapter_sites`, `x_seed`, `x_trainable_names_sha256`, `x_admission`.
4. **The strict load is stricter:** every cached tensor must be used once. This is in addition to the names, shapes, dtypes, recorded tie groups and LoRA scale = 1 checks.
5. **The resume test is 2 + 1 == 3 straight**, as the task asks (the design said 2 + 2 == 4).
6. **G-B reuse key:** admission.json has passed, the same reference and the same u0 checkpoint sha256. A failed G-B leaves u0 unmarked, so a resume repeats the read and the gate.
7. **Child exit codes:** 0 complete, 3 not_admitted, 4 stopped (preconditions or memory guard), 130 interrupted, 1 failed. In the parent, 3 maps to Stop('not_admitted') (exit 3), 4 to Stop('stopped') (exit 3), and 130 to KeyboardInterrupt.
8. **Preconditions:**
   - available memory = free % (p1.mac_memory) × physical memory;
   - the other-MPS-job check is a ps scan for `-m research_reset.` without `--device cpu`, excluding the process and its ancestors, applied only for `--device mps`. It is conservative: a CPU job without an explicit `--device cpu` also blocks.
9. **Labelling error in the design:** "36 tied applications" should read **18** (9 pairs, blocks 1–18). Re-derived from the records: tie LoRA 18,272,256 + vectors 269,824 (18 applications at 11d + κ/h, block 0 at 11d + 512) = F 18,542,080, unchanged.
10. **headfit's `heal:<exp>` subject refuses an X run** with ValueError "unknown variant 'X'" (tested).
11. **`heal export`** writes `<ckpt-dir>/export_uNNNN.pt` (weights-only) and `<exp>/exports/uNNNN.json`. It exits 1 if its digest differs from the harness read's student_sha256.

## 3. E030 command (HYB221; M = the --mask-weight-max set by the registering Amendment)
```
cd /Users/Shared/Code/Projects/VisualOdometry && X=DepthModelMax_Research/campaigns/v5_macos_20261216/experiments && \
/Users/Shared/Code/Globals/globalEnv/bin/python -m research_reset.vodepth.heal run \
  --exp-dir $X/VOD-E030_hyb221_heal_heads \
  --manifest DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/frames.jsonl \
  --trunk-source moge-vitl --layout X \
  --student-spec "tied:$X/VOD-E018_wridge_plan:ps:mlp=$X/VOD-E024_composed_cap/composed.json:wplan=$X/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0" \
  --student-ref "$X/VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev" \
  --match-trainable 27965440 --objective heads --mask-weight-max M \
  --lr 2e-5 --warmup 50 --accum 4 --updates 250 --reads 0,100,250 --harness-reads --no-probe-reads --seed 0 --device mps
```
- **N:** 27,965,440 is b1's recorded trainable count (VOD-E022 and VOD-E027 summary.json).
- **Matched with E027's b1c command:** manifest, lr, warmup, accum, updates, reads, objective and device.

**TB0 variant** (supported, not part of E030):
```
  ... --exp-dir $X/VOD-E030b_tb0_heal_heads \
  --student-spec "tied:$X/VOD-E014_harness_plan:ps:map=$X/VOD-E020_wf_ps/rank_map.json:wplan=$X/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0" \
  --student-ref "$X/VOD-E023_eval/vitl-F9r101w+ps+rma7b4c1693e+wb0_dev" \
  --adapter-rank 0  (every other option as above)
```

**Dry check of both lines** (a30/dryrun_cli.py, model-free; `parse_args` + `check_x_args` on the real records, read-only; output in a30/dryrun_cli.out):

| | role | ROW sha | F | P | rank | trainable | next rank | config keys added |
|---|---|---|---|---|---|---|---|---|
| HYB221 | HYB | 13b3f2688ee5… | 18,542,080 | 80,896 | 116 | 27,926,016 (b1 −0.14 %) | 117 → 28,006,912 | student_spec, student_ref, match_trainable |
| TB0 | TB0 | 6bcaeb43b190… | 27,977,216 | 3,072 | 0 | 27,977,216 (+0.04 %) | — | student_spec, student_ref, adapter_rank |

TB0 with `--match-trainable 27965440` is refused (N < F), as designed.

## 4. Resource estimates (ESTIMATES, not measured in this build; the basis is recorded campaign measurements)
- **materialize child (MPS, one-off):**
  - basis: the VOD-E024 eval process recorded 9.52 GB max RSS (build plus 3 row reads; 1,103 s in total);
  - estimate for materialize: ≤ 9.5 GB RSS and minutes rather than hours (the build alone was not measured separately);
  - preconditions: ≥ 14 GB available, no other MPS job.
- **base_u0.pt:** about 0.62 GB for HYB221 (155,905,536 fp32, design count) and about 0.59 GB for TB0. The disk check reserves 0.7 GB.
- **Training (MPS):**
  - basis: b1 / b1c recorded an MPS driver max of 8.06 / 8.07 GB, a phys_footprint max of 10.49 / 10.30 GB, and 4,903 s / 3,408 s for 250 updates with 3 reads;
  - X adds about 0.15 GB of adapter and optimiser state and one transient copy of the adapted applications per export (G-A′ and G-S at setup, and each read; about 0.6 GB);
  - estimate: driver about 8–9 GB, footprint about 10–11.5 GB, about 1–1.5 h. The guards are unchanged.
- **Disk:**
  - milestones u0 / u100 / u250 at about 112 MB each (27.9M fp32 trainables) and latest.pt with AdamW at about 335 MB, so about 0.7 GB, plus the 0.62 GB base: about 1.3 GB;
  - plus harness dumps (size not measured here).

## 5. Tests (CPU, OMP_NUM_THREADS=2, /usr/bin/time -l, one process at a time; logs in a30/suites/)
**tests/test_heal_x.py: 15 passed in 54 s, process max RSS 526 MB.** Earlier subset processes ran at 513–521 MB.
1. `test_hyb_student_u0_read_is_the_eval_hyb_row_and_resume_is_bit_exact` (the strongest test):
   - The child admits the base (G-A). G-A′ and G-S pass, bit-equal.
   - The u0 harness read equals the real `harness eval --tied-mlp-plan --tied-width-plan --tied-width-blocks 0` row in every scored column (`compare_rows` identical; student sha256 = the row's backbone sha256; count = the row's compressed_backbone).
   - The heads grad check passes (no head or final-norm gradient).
   - 2 updates, interrupted, then `--resume` for 1 equals 3 straight updates bit for bit: every trainable tensor, AdamW exp_avg and exp_avg_sq, and the u3 read and digest. `build_hyb` and the child are patched to raise, so nothing is rebuilt.
2. `test_layout_x_refusals_come_before_anything_is_written_or_loaded`: 20 refusal cases. No exp dir, no ckpt dir, no teacher load, no child.
3. `test_x_counts_by_hand_and_the_adapter_rank_rule`: tie LoRA 4,800; vectors 4,416 (κ biases); P 1,344; site order; r and r + 1; N < F refused; P = 0.
4. `test_x_counts_on_the_recorded_hyb221_and_tb0_specs`: the real records, model-free. F 18,542,080, P 80,896, r 116 / 117, the 22 sites; TB0 F 27,977,216, refused.
5. `test_u0_student_is_the_admitted_base_and_its_adapters_start_inert`:
   - kinds 'untied' and frozen for the block-0 matrices; A matches the seeded float64 draw order; B = 0; fold skipped;
   - export digest = ROW's; forward bit-equal to the export; dL/dA = 0 and dL/dB ≠ 0; gradients only on trainables;
   - `x_check_meta` refusals (name-order hash, rank, no G-B after u0);
   - cache refusals: dropped or extra tie group, LoRA scale, missing or unused tensor, spec mismatch, tampered file sha256;
   - the LN fix leaves the export digest and forward unchanged.
6. `test_g_a_and_g_b_refuse_before_update_1_and_the_child_releases_the_teacher`:
   - G-A (a ROW of another backbone): child exit 3, no cache, run not_admitted.
   - G-B (one scored cell changed): not_admitted at update 0, no u1, `mismatched_columns {oracle_absrel: 1}`.
   - The memory guard in the child ("teacher loaded") and the memory precondition give exit 4, mapped to stopped.
   - Every loaded teacher is garbage-collected (weakref).
7. `test_tb0_student_rank_0_reproduces_the_eval_tb0_row`: `--adapter-rank 0` (trainable = F, no AdapterLinear); the u0 read equals the real TB0 eval row; 2 updates.
8. `test_trained_export_folds_adapters_keeps_ties_and_heal_export_matches_the_reads`:
   - After 2 updates, shared matrices are still one tensor (fc2 private), and the export ≈ the forward (rtol 1e-5).
   - `heal export` u0 and u2 match heal's own read digests.
   - Between u0 and u2 the changed matrices are exactly the 6 adapter sites; blocks 5+, embed and norm are unchanged.
   - headfit `build_heal` refuses X.
9. `test_resume_needs_its_recorded_base_and_rebuild_base_reproduces_it`: a tampered base gives a sha256 refusal; a missing base is refused unless `--rebuild-base`, which reproduces the content digest and backbone sha and completes; 2 base_u0 ledger rows.
10. `test_other_layouts_keep_their_trainable_sets` [F9, F8, T24, T22, D]: `param_kinds` by kind, `tied_positions`, `expected_trainable_spec` and the trainable count, pinned to the original heal.py's values (a30/pins.py printed IDENTICAL for original vs new).
11. `test_config_identities_of_the_other_layouts_are_unchanged`: `core_config` sha256 of default / W / D / heads, pinned to the original.

**Existing suites on the final files** (unedited):

| suite | result | time | max RSS |
|---|---|---|---|
| test_heal | 124 passed | 120 s | 528 MB |
| test_headfit | 22 passed | 53 s | 519 MB |
| test_scalefit | 37 passed | 107 s | 509 MB |
| test_e017_contract | 2 passed | 18 s | 507 MB |
| test_alloc | 27 passed | 8 s | 402 MB |
| test_calib | 12 passed | 5 s | 298 MB |
| test_prune | 42 passed | 24 s | 323 MB |
| test_widthprune | 63 passed | 15 s | 383 MB |

Every process stayed under 3 GB.

The pinned config tests among these all pass:
- `test_default_tie_options_leave_the_config_identity_unchanged`
- `test_e017_defaults_leave_the_config_identity_unchanged`
- `test_default_objective_leaves_config_records_and_log_unchanged`
- `test_a26_default_config_identity_is_unchanged_and_the_option_adds_one_key`
- `test_a26_recorded_heads_runs_keep_their_config_identity`
- the pre-whiten, pre-ps and pre-layout-D pins

**Default-behaviour proof** (a30/default_runs/, RESULT.txt):
- **What ran:** 7 tiny no-HYB heal runs with a30/origtree (original heal.py) and with the staging tree (final heal.py), using the same basetemp:
  - F9 whiten (taps), W, F9 ps+whiten heads, F9 heads with `--mask-weight-max`; all on the MoGe trunk with harness reads;
  - F9 `--p1d-ref`, D and T24 on the DINOv2 trunk.
- **Files:** 299 common files, 0 unpaired.
- **Differences:** every differing field is one of: time, duration, memory / free_pct reading, pid, code identity, the tree path, or a sha256 of a file whose only difference is those.
- **Tensors:** 0 differ in any .pt.
- **Text logs:** 0 of 69 differ after masking.
- Max RSS was 510 MB.

## 6. Not verified here (open)
- materialize on MPS with the real MoGe-2 ViT-L (G-A reproducing E024's 13b3f268… is the design's open risk; the gate refuses if it does not).
- `heal closure` run standalone on an X run.
- The ps-scan MPS-job check (only the `--device cpu` path is exercised).
- `--rebuild-base` on MPS.
- GPU.
- Before E030 (design §10):
  - a live-suite run on CPU with no MPS job;
  - a new identity and snapshot;
  - E030 registered by its own amendment, which sets M.

## 7. Final sha256
- heal.py (staging): `c09d50ed95e5255b7e86245a03e5a4f15daf7262ecc5fc21454f79ed5244bda9`
- tests/test_heal_x.py (staging): `17e073048681219f25958443b095e25ec6784479c3fef1bb3459cd376170d85f`
- original heal.py (a30/orig, = live): `c24f9aca155eadfb5b6906e97b7bb93d1080c9cdcda2ed7f9d62d6aab7cb94f9`
- every other vodepth file: identical to live (`diff -rq` shows only heal.py and the new test).
