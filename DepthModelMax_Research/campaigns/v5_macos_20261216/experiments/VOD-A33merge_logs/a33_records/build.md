# VOD-E033 builder notes (staging only; nothing under the repository was edited)

Staging root: /private/tmp/claude-502/s/825626827942/scratchpad/vodstage8/research_reset/vodepth/

## sha256
- cohort.py               53a853d21f140f4ef746207caedf6c4f0d8cc4fb924385103f73828e6777502f
- harness.py              f788a6bcc4ed61ba88fe28dd8c810e14798ee56e83d191a27ed42a6ff9c15bdc
- tests/test_confirm_split.py (new, 429 lines)
                          d138a6b18873078c5cc1273904f285c98680b60722e2bf637431e22e44b63f20

## cohort.py (new line numbers)
- 39-43      module docstring: the new rules
- 129-133    TRAIN_UNEXPOSED, PLAN_SIDECAR
- 502-560    plan_family: train pool is the unexposed list when set (same salted-hash order); eligible['train'] is the
             pool size; 'train_unexposed' recorded in the section policy only when True (C1)
- 840-896    missing_npz, missing_reason, frames_plan_refusal (C3, C4)
- 899-1015   run_fetch: a done marker with an absent npz -> group 'failed' with reason (failures.jsonl, log); returns
             missing_npz_groups
- 1018-1041  collect_done(..., out_root=, missing=): such groups give no frames.jsonl row, also for rows outside
             --roles / --families
- ~1076      check_plan: exposed train group in a train_unexposed plan is a problem
- ~1170-1190 apply_overrides: FAMILY.train_unexposed=1|0|true|false
- 1215-1224  unread_exposed
- cmd_plan   train_unexposed plan is blocked if an --exposed file gave no record
- cmd_fetch  plan sha256 from the bytes actually read; frames_plan_refusal before any fetch (exit 2, 'blocked');
             sidecar written before frames.jsonl; missing-npz groups -> status incomplete, exit 3

## harness.py (new line numbers)
- 174-176    docstring
- 310-313    ROW_SPLITS, ROW_SUFFIX
- 329        NEW_DEFAULTS split='dev_select' (resume of older analyze runs)
- 350-351    ROW_OPTIONS + 'splits'
- 1228-1266  row_args passes _row_split(args); _row_split; _control_dir (H1, H2)
- 3217-3236  _row_namespace refuses a bad split; _row_protocol records it
- ~3318,3406 _read_row folder <label>_dev / <label>_train
- 3485-3601  PINNED_TEACHER; controls() (options now refused before out_dir is created); read_control();
             _control_row() shared by both (H3)
- 4492-4551  _row_entries / _control_entries / resolve_row_dirs take the suffix
- 4703-4725  _analyze_split, check_row_splits
- 4727-      run_analyze: rows, H16c control rows and the protocol string use the split (H4)
- ~5162      check_analyze_args: --e003 refused with --split train
- ~5498      --split {dev_select,train}

Other '_dev' builders left alone: run_eval / run_tra_row / tra_build (`harness eval` has no split option and stays
dev_select) and e003_check's L1200_dev / B1200_dev (--e003 refused for train).

## Design decisions and deviations
1. 'train_unexposed' is not an entry of POLICY (absent = False), so default plans, plan['policy'] and recorded configs
   do not change.
2. --split uses argparse.SUPPRESS: a default analyze config.json has no new key.
3. read_control has one extra keyword, teacher=None (None: teacher_eval loads the pinned weights after _env_setup()).
   A teacher from controls() and teacher=None give different identity strings, so one never resumes the other.
4. C4 without a sidecar is stricter than "rows all match": every row must be a record in this plan's done markers, every
   planned group must have a row, and the plan must not be train_unexposed. Otherwise a superset plan could rewrite the
   dev cohort file and change its frames_sha256. Cost: a pre-sidecar cohort with a wholly failed group, or one fetched
   in two --roles steps, is refused (fail closed; use a new --out-root).
5. The sidecar also binds the layout (same plan, other layout, same folder would replace every row).
6. Recorded split check: only when recorded. For dev_select a teacher_eval config listing several splits that include
   dev_select is accepted (old behaviour for such rows); for train it must be exactly 'train'.

## Already handled / limits
- C2: an explicit --exposed frames.jsonl was already parsed. On the real dev cohort file (236 rows) the original scan
  yields exactly its 59 (dataset, group) pairs, none extra. Added a test. The gap was a missing / empty / oversize
  (> 50 MB) file being silently ignored; that now blocks train_unexposed plans only.
- C3 and C4 were not safe before (marker rows were emitted for absent files; frames.jsonl was replaced unconditionally).

## Things the lead must know before VOD-E033
- The repository scan skips vod_* and VOD-* outputs. The earlier VOD cohort is excluded ONLY by
  --exposed <dev frames.jsonl>. frames.jsonl lists ok frames only; on the current data all 59 fetched groups are in it.
- A confirm plan needs --set ARKitScenes.dev_frames=0 --set Argoverse2.dev_frames=0, else dev_select groups are picked
  too. Use --families ARKitScenes,Argoverse2, a new --out (the default plan path exists), fetch --roles train with a new
  --out-root.
- Read-only check on the real files: the guard allows vod_cohort_plan_a1.json to rewrite the dev frames.jsonl and refuses
  vod_cohort_plan.json.
- analyze --split train does not rename the experiment label (still VOD-E014 etc.), may report registered=True, and does
  not refuse --h17/--h18/... (not requested).
- As in controls(), the control identity does not record weights_b / expect_sha overrides.

## Tests
Command (per file; script a33/run_tests.sh FILE...):
  cd <scratch>/vodstage8 && source /Users/Shared/Code/Globals/globalEnv/bin/activate && OMP_NUM_THREADS=2
  MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:/Users/Shared/Code/Projects/VisualOdometry
  /usr/bin/time -l python -m pytest research_reset/vodepth/tests/FILE -q -p no:cacheprovider

| file | passed | failed |
|---|---|---|
| test_confirm_split.py | 16 | 0 |
| test_harness.py | 111 | 0 |
| test_cohort.py | 30 | 1 (31/0 in a copy with a git checkout) |
| test_teacher_eval.py | 47 | 1 (48/0 in a copy with reasonedIdeas/) |
| test_teacherdist.py | 26 | 0 |
| test_heal.py | 123 | 1 |
| test_heal_x.py | 20 | 0 |
| test_heal_x_review_a.py | 4 | 0 |
| test_heal_tielr.py | 17 | 0 |

The three staging failures also occur with the original harness.py / cohort.py in a copy of staging. test_heal's
(test_a_run_truncated_before_update_1..., updates_done 1 != 0) was not investigated further.
Max RSS over all runs: 564,723,712 B (test_teacherdist.py).

Differential check against the .orig modules (python a33/verify_orig.py, log a33/verify_orig.log): default
plan_family / POLICY / apply_overrides, read_backbone and controls identity.json and teacher_eval argv, and analyze
outputs (--rows, --runs, --eval: CSVs, report.txt, result, config) are identical. Both modules ran in one process, so
both saw the same code identity; across the real change the code identity differs, as for any edit to vodepth.
