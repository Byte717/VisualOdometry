# VOD-E030 layout X: review B (tests and mutation)

Scope: the layout-X code in the staging heal.py, mutated only in the private copy a30/mut_tree/. The staging tree's
heal.py was never mutated. CPU only, OMP_NUM_THREADS=2, PYTHONDONTWRITEBYTECODE=1, one pytest process at a time (the
runner waited while reviewer A's suites ran), --basetemp inside a30/rb_tmp/. No weights, no MPS, no git, the live repo
untouched (read-only `git status` only).

## Hashes

| file | sha256 |
|---|---|
| heal.py, builder (first mutation pass) | c09d50ed95e5255b7e86245a03e5a4f15daf7262ecc5fc21454f79ed5244bda9 |
| heal.py, final staging (after reviewer A's fixes; second pass) | bb5212d9f02c1dbcd21d5fd55d907bb594e990b054aef21f4e2ef0b8266b98f6 |
| tests/test_heal_x.py, builder | 17e073048681219f25958443b095e25ec6784479c3fef1bb3459cd376170d85f |
| **tests/test_heal_x.py, final staging (5 test_a30_rb_ tests appended)** | **a2f2754a3a937f524183816f060ac33ce999ea6e21740de3fc83a7bba061a3ab** |
| tests/test_heal_x_review_a.py (reviewer A, unchanged by B) | 7298208352d205bb3e020b62cd522d099cde3e34577b0cf1202fb9c74953cc67 |

The first 559 lines of the final test_heal_x.py hash to 17e07304… (append-only).

## Method

- a30/rb_mut/run.py writes one mutant into a30/mut_tree/research_reset/vodepth/heal.py, runs `pytest -x` (CPU,
  /usr/bin/time -l), records killed / survived and restores the base. Each `old` string occurs exactly once and each
  mutant compiles (checked before the runs). Mutants: a30/rb_mut/mutants.py (M01–M73) and mutants2.py (M74–M76).
- Pass 1: the builder's test_heal_x.py on heal.py c09d50ed (results.jsonl).
- Reviewer A changed heal.py meanwhile (A30-RA-1..3: x_counts sites, summary records, export record). Every mutant
  still applies to the final heal.py bb5212d9 unchanged.
- Pass 2: the final tests (test_heal_x.py with the appended tests, then test_heal_x_review_a.py) on heal.py bb5212d9
  (results_v2.jsonl). Logs: a30/rb_mut/logs/. Table: a30/rb_mut/table.py.
- Areas: CLI parsing and refusals (13), counting (8), trainable set (1), build path (14), adapter init (7), admission
  (7), resume and meta (9), records (6), materialize and memory (11).

- Third batch mutants3.py (M77-M80) targets reviewer A's fixes; run in pass 2 only.
- The first reviewer B process was interrupted during M73; M73-M80 were run on resumption (same base, same tests).
- Equivalent survivors: M13 (the same refusal is raised by x_adapter_rank, still before any write), M71 and M73
  (references that die at the function return anyway).

## Result

- Pass 1 (builder's 15 tests): 43 of 76 killed; of the 73 non-equivalent, 30 survived.
- Pass 2 (final tests): 77 of 80 killed; non-equivalent 77/77.
- Gap worth knowing: with the builder's tests alone, X --match-trainable (the E030 command's sizing path) was never run
  through check_new_options (M12), and the resume meta check, rebuild digest check and G-B reuse key were untested end
  to end (M46, M50, M54).
- No defect in heal.py was found by the mutation work; heal.py was not changed by review B.

## Final run on the staging tree (one process each, CPU, OMP_NUM_THREADS=2)

| file | passed | time | max RSS |
|---|---|---|---|
| test_heal_x.py | 20 (15 builder + 5 test_a30_rb_) | 72 s | 525 MB |
| test_heal_x_review_a.py | 4 | 14 s | 511 MB |
| test_heal.py | 124 | 113 s | 532 MB |

The other suites that import heal were not re-run by review B after reviewer A's changes to heal.py.

## Mutant table

| id | area | mutation | builder tests (c09d50ed) | final tests (bb5212d9) | killed by / note |
|---|---|---|---|---|---|
| M01 | cli | non-X refusal list loses --adapter-rank | killed | killed | test_layout_x_refusals_come_before_anything_is_written_or_loaded |
| M02 | cli | --rebuild-base accepted outside layout X | killed | killed | test_layout_x_refusals_come_before_anything_is_written_or_loaded |
| M03 | cli | --trunk-source moge-vitl not required | killed | killed | test_layout_x_refusals_come_before_anything_is_written_or_loaded |
| M04 | cli | read at update 0 not required | killed | killed | test_layout_x_refusals_come_before_anything_is_written_or_loaded |
| M05 | cli | X_FIXED loses rank_map (--rank-map silently accepted with X) | survived | killed | test_a30_rb_every_x_fixed_option_is_refused_before_anything_is_written |
| M06 | cli | X_FIXED loses width_plan / width_plan_name (refusal moves after the write) | survived | killed | test_a30_rb_every_x_fixed_option_is_refused_before_anything_is_written |
| M07 | cli | X_FIXED loses init (--init silently accepted with X) | survived | killed | test_a30_rb_every_x_fixed_option_is_refused_before_anything_is_written |
| M08 | cli | X_FIXED loses stats_images and ps_eps | survived | killed | test_a30_rb_every_x_fixed_option_is_refused_before_anything_is_written |
| M09 | cli | both --match-trainable and --adapter-rank accepted | killed | killed | test_layout_x_refusals_come_before_anything_is_written_or_loaded |
| M10 | cli | --student-ref row-directory check removed | killed | killed | test_layout_x_refusals_come_before_anything_is_written_or_loaded |
| M11 | cli | main no longer refuses before writing (check_x_args only in check_new_options) | killed | killed | test_layout_x_refusals_come_before_anything_is_written_or_loaded |
| M12 | cli | check_new_options refuses --match-trainable for layout X (E030 command) | survived | killed | test_a30_rb_match_trainable_run_after_a_stopped_and_an_interrupted_materialize |
| M13 | cli | --adapter-rank < 0 check in check_x_args removed (x_adapter_rank repeats it) | survived | survived | equivalent: x_adapter_rank raises the same message inside check_x_args, still before any write |
| M14 | count | x_counts: composed application vectors use hidden, not kappa | killed | killed | test_hyb_student_u0_read_is_the_eval_hyb_row_and_resume_is_bit_exact |
| M15 | count | x_counts: site order matrix-major | killed | killed | test_x_counts_by_hand_and_the_adapter_rank_rule |
| M16 | count | x_counts: untied fc1 / fc2 shapes swapped | killed | killed | test_hyb_student_u0_read_is_the_eval_hyb_row_and_resume_is_bit_exact |
| M17 | count | x_counts: spliced block vectors use hidden, not keep | killed | killed | test_hyb_student_u0_read_is_the_eval_hyb_row_and_resume_is_bit_exact |
| M18 | count | x_adapter_rank: ceiling instead of floor | killed | killed | test_x_counts_by_hand_and_the_adapter_rank_rule |
| M19 | count | x_adapter_rank: N == F refused | killed | killed | test_x_counts_by_hand_and_the_adapter_rank_rule |
| M20 | count | x_spec_info: spliced keep = full MLP width | killed | killed | test_hyb_student_u0_read_is_the_eval_hyb_row_and_resume_is_bit_exact |
| M21 | count | build_x: LoRA count ignores the adapter rank | killed | killed | test_hyb_student_u0_read_is_the_eval_hyb_row_and_resume_is_bit_exact |
| M22 | trainable | tied_positions: HybTrunk branch removed (spliced block frozen) | killed | killed | test_hyb_student_u0_read_is_the_eval_hyb_row_and_resume_is_bit_exact |
| M23 | build | x_assemble: composed MLP class not restored | survived | killed | test_a30_rb_u0_gates_strict_load_and_admission_reuse_on_the_captured_student |
| M24 | build | x_assemble: strict load does not copy (norms / LayerScale keep the base values) | survived | killed | test_a30_rb_u0_gates_strict_load_and_admission_reuse_on_the_captured_student |
| M25 | build | x_assemble: tie-group check removed | killed | killed | test_u0_student_is_the_admitted_base_and_its_adapters_start_inert |
| M26 | build | x_assemble: unused-tensor check removed | killed | killed | test_u0_student_is_the_admitted_base_and_its_adapters_start_inert |
| M27 | build | x_assemble: LoRA scale check removed | killed | killed | test_u0_student_is_the_admitted_base_and_its_adapters_start_inert |
| M28 | build | export_x: per-application deepcopy (ties broken in the export) | killed | killed | test_hyb_student_u0_read_is_the_eval_hyb_row_and_resume_is_bit_exact |
| M29 | build | export_x: CPULayerNorm not converted | killed | killed | test_u0_student_is_the_admitted_base_and_its_adapters_start_inert |
| M30 | build | _x_weight: fold even while B = 0 (-0.0 -> +0.0 at u0) | survived | killed | test_a30_rb_fold_keeps_negative_zero_and_the_materialize_preconditions |
| M31 | build | harness_read exports a layout-X student with export_backbone | killed | killed | test_hyb_student_u0_read_is_the_eval_hyb_row_and_resume_is_bit_exact |
| M32 | build | setup: X skips the trunk-count assertion branch no more | killed | killed | test_hyb_student_u0_read_is_the_eval_hyb_row_and_resume_is_bit_exact |
| M33 | build | setup: the child runs after the parent loads its model | killed | killed | test_g_a_and_g_b_refuse_before_update_1_and_the_child_releases_the_teacher |
| M34 | build | x_child_argv drops --min-disk-free-gb (the child uses its 20 GB default) | survived | killed | test_a30_rb_match_trainable_run_after_a_stopped_and_an_interrupted_materialize |
| M35 | build | x_child_argv drops --ckpt-dir (base cached in the campaign default) | killed | killed | test_hyb_student_u0_read_is_the_eval_hyb_row_and_resume_is_bit_exact |
| M36 | adapter | adapter alpha 1 (scale 1/r) | killed | killed | test_u0_student_is_the_admitted_base_and_its_adapters_start_inert |
| M37 | adapter | adapter B starts non-zero | killed | killed | test_hyb_student_u0_read_is_the_eval_hyb_row_and_resume_is_bit_exact |
| M38 | adapter | adapter A bound 1/in instead of 1/sqrt(in) | killed | killed | test_u0_student_is_the_admitted_base_and_its_adapters_start_inert |
| M39 | adapter | adapter generator ignores --seed | killed | killed | test_u0_student_is_the_admitted_base_and_its_adapters_start_inert |
| M40 | adapter | adapter bias dropped | killed | killed | test_hyb_student_u0_read_is_the_eval_hyb_row_and_resume_is_bit_exact |
| M41 | adapter | adapter site guard removed (adapters allowed on shared matrices) | survived | killed | test_a30_rb_u0_gates_strict_load_and_admission_reuse_on_the_captured_student |
| M42 | adapter | rank 0 still builds adapters | killed | killed | test_tb0_student_rank_0_reproduces_the_eval_tb0_row |
| M43 | admission | G-A always passes | killed | killed | test_g_a_and_g_b_refuse_before_update_1_and_the_child_releases_the_teacher |
| M44 | admission | G-B always passes | killed | killed | test_g_a_and_g_b_refuse_before_update_1_and_the_child_releases_the_teacher |
| M45 | admission | G-B never called | killed | killed | test_hyb_student_u0_read_is_the_eval_hyb_row_and_resume_is_bit_exact |
| M46 | admission | G-B reuse ignores the u0 checkpoint sha256 | survived | killed | test_a30_rb_u0_gates_strict_load_and_admission_reuse_on_the_captured_student |
| M47 | admission | G-A' does not compare the export digest | survived | killed | test_a30_rb_u0_gates_strict_load_and_admission_reuse_on_the_captured_student |
| M48 | admission | G-S tolerance ignored (only finiteness) | survived | killed | test_a30_rb_u0_gates_strict_load_and_admission_reuse_on_the_captured_student |
| M49 | admission | build_x: recorded admission not reloaded (post-resume checkpoints lose it) | survived | killed | test_a30_rb_resume_refusals_rebuild_and_heal_export_mismatch |
| M50 | resume | resume does not check the X meta | survived | killed | test_a30_rb_resume_refusals_rebuild_and_heal_export_mismatch |
| M51 | resume | checkpoints carry no X meta | killed | killed | test_hyb_student_u0_read_is_the_eval_hyb_row_and_resume_is_bit_exact |
| M52 | resume | x_check_meta: trained-without-G-B refusal removed | killed | killed | test_u0_student_is_the_admitted_base_and_its_adapters_start_inert |
| M53 | resume | x_materialize: run-started detection lost (missing base silently rebuilt) | survived | killed | test_a30_rb_resume_refusals_rebuild_and_heal_export_mismatch |
| M54 | resume | --rebuild-base digest comparison removed | survived | killed | test_a30_rb_resume_refusals_rebuild_and_heal_export_mismatch |
| M55 | resume | x_load_base: recorded path check removed | survived | killed | test_a30_rb_u0_gates_strict_load_and_admission_reuse_on_the_captured_student |
| M56 | resume | x_load_base: content digest check removed | survived | killed | test_a30_rb_u0_gates_strict_load_and_admission_reuse_on_the_captured_student |
| M57 | resume | core_config records --rebuild-base | killed | killed | test_resume_needs_its_recorded_base_and_rebuild_base_reproduces_it |
| M58 | resume | core_config always records X options | killed | killed | test_config_identities_of_the_other_layouts_are_unchanged |
| M59 | records | checkpoints.csv base_u0 row kind changed | killed | killed | test_resume_needs_its_recorded_base_and_rebuild_base_reproduces_it |
| M60 | records | --rebuild-base overwrites the old base record (no before_rebuild copy) | killed | killed | test_resume_needs_its_recorded_base_and_rebuild_base_reproduces_it |
| M61 | records | harness identity keeps x_admission | survived | killed | test_a30_rb_match_trainable_run_after_a_stopped_and_an_interrupted_materialize |
| M62 | records | heal export exits 0 on a digest mismatch | survived | killed | test_a30_rb_resume_refusals_rebuild_and_heal_export_mismatch |
| M63 | records | heal export skips the checkpoint sha256 check | survived | killed | test_a30_rb_resume_refusals_rebuild_and_heal_export_mismatch |
| M64 | memory | child: no guard after the teacher load | killed | killed | test_g_a_and_g_b_refuse_before_update_1_and_the_child_releases_the_teacher |
| M65 | memory | available-memory precondition never fails | killed | killed | test_g_a_and_g_b_refuse_before_update_1_and_the_child_releases_the_teacher |
| M66 | memory | disk precondition ignores the cache size | survived | killed | test_a30_rb_fold_keeps_negative_zero_and_the_materialize_preconditions |
| M67 | memory | MPS-job scan does not exclude ancestors (the parent heal run blocks its child) | survived | killed | test_a30_rb_fold_keeps_negative_zero_and_the_materialize_preconditions |
| M68 | memory | MPS-job scan counts --device cpu jobs | survived | killed | test_a30_rb_fold_keeps_negative_zero_and_the_materialize_preconditions |
| M69 | memory | parent maps child exit 4 (stopped) to failed | killed | killed | test_g_a_and_g_b_refuse_before_update_1_and_the_child_releases_the_teacher |
| M70 | memory | parent maps child exit 130 (interrupted) to failed | survived | killed | test_a30_rb_match_trainable_run_after_a_stopped_and_an_interrupted_materialize |
| M71 | memory | child finally keeps the teacher / subject references | survived | survived | equivalent: the locals die when cmd_materialize returns; the child process exits right after |
| M72 | memory | memory guard after the subject build removed | survived | killed | test_a30_rb_match_trainable_run_after_a_stopped_and_an_interrupted_materialize |
| M73 | memory | x_checks keeps the export (del bb removed) | survived | survived | equivalent: bb dies when x_checks returns (next statement) |
| M74 | build | materialize_child spawns another module | survived | killed | test_a30_ra_materialize_child_runs_the_heal_module_in_a_child_process |
| M75 | records | materialize_child does not capture the child output in the log | survived | killed | test_a30_ra_materialize_child_runs_the_heal_module_in_a_child_process |
| M76 | memory | materialize_child reports exit 0 whatever the child returned | survived | killed | test_a30_ra_materialize_child_runs_the_heal_module_in_a_child_process |
| M77 | count | non-composed pair's rank-map untie gets adapter sites again (RA-1 reverted) | - | killed | test_x_counts_on_the_recorded_hyb221_and_tb0_specs |
| M78 | records | summary.json of an X run keeps the unused --rank and no adapter_rank | - | killed | test_a30_ra_summary_and_export_records_of_a_layout_x_run |
| M79 | records | X harness_reads note keeps 'LoRA merged' | - | killed | test_a30_ra_summary_and_export_records_of_a_layout_x_run |
| M80 | records | heal export record drops the code identity | - | killed | test_a30_ra_summary_and_export_records_of_a_layout_x_run |
