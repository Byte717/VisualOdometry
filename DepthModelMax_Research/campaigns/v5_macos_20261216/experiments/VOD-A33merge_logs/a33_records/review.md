# VOD-E033 adversarial review (staging only; nothing under the repository was edited)

Line numbers refer to the final staged files.

## Findings: bugs (fixed)
1. harness.py ~4709 `_analyze_split`: no validation. A programmatic run_analyze with split='dev_estimate' on the
   --runs / --eval path would have analysed dev_estimate rows (previously refused absolutely). Now ROW_SPLITS only.
2. harness.py `_control_row` (~3554): per_image.csv without identity.json was accepted as a complete control (or resumed;
   teacher_eval's resume keys do not include splits) for read_control and train rows, without any check of frames or
   teacher; read_backbone refuses this. Now refused, except controls() on dev_select (rows written by `harness eval`).
3. harness.py `read_control` (~3521): teacher=None with a non-pinned expect_sha recorded the identity "pinned sha256" and
   resumed a pinned row. A non-pinned expect_sha is now part of the identity (default string unchanged). The
   load_teacher (vitl) object given as 'vitb' is now refused.
4. cohort.py `frames_plan_refusal` (852): a frames.jsonl without sidecar could be rewritten by a plan whose done markers
   hold extra frames for the same groups (frames added), or with npz absent (rows dropped by the C3 filter). Now allowed
   only if the rewrite neither adds nor drops a frame. Read-only check on the real files: vod_cohort_plan_a1.json is
   still allowed to rewrite the dev frames.jsonl; vod_cohort_plan.json is refused.

## Checked, no bug
- Default paths: a33/verify_orig.py re-run after the fixes (a33/verify_orig.review.log): plan_family / POLICY /
  apply_overrides, read_backbone and controls identity.json and teacher_eval argv, analyze --rows / --runs / --eval
  outputs identical to the .orig modules.
- C1: train pool = clean['train'] only when set; policy key recorded only when True; same hash order; trim unchanged.
- C2: explicit --exposed frames.jsonl is scanned; a file yielding no record blocks a train_unexposed plan.
- C3: absent npz -> group failed, no row, exit 3. Existence only is checked, not sha256.
- H1/H2: splits accepts exactly dev_select / train before anything is written; folder suffix comes from the same
  validated value as --splits and the protocol. `harness eval` has no split option and stays dev_select.
- H4: rows and H16c control rows must be of the split (column and recorded config / identity); --e003 refused for train.

## Mutation testing (a33/mutate.py, a33/mutate.log)
61 single-point mutants, including the review fixes. First run 55 killed, 6 survived (#24 summary status, #25 exit code
for a missing npz outside --roles; #54 multi-split record under train; #57/#58 H16c control split checks; #48). Tests
added; re-run of the survivors: 5 killed. Final 60/61. #48 is equivalent (_row_entries ignores `suffix` for a row
folder). The baseline for test_cohort in mutate.py deselects the git-dependent CLI test.

## Final test counts (staging, one file per process; max RSS 571,162,624 B)
| file | passed | failed |
|---|---|---|
| test_confirm_split.py | 21 | 0 |
| test_harness.py | 111 | 0 |
| test_cohort.py | 30 | 1 (31/0 in a copy with a git checkout) |
| test_teacher_eval.py | 47 | 1 (48/0 in a copy with git and reasonedIdeas/) |
| test_teacherdist.py | 26 | 0 |
| test_heal.py | 124 | 0 |
| test_heal_x.py | 20 | 0 |
| test_heal_x_review_a.py | 4 | 0 |
| test_heal_tielr.py | 17 | 0 |

The builder saw one test_heal failure (truncated run, updates_done 1 != 0); it did not recur, cause not investigated.

## Open issues (not changed)
- "Unexposed / never fetched" depends on the operator: the repository scan skips vod_* / VOD-* outputs, so the earlier
  VOD cohort is excluded only by --exposed <dev frames.jsonl> (ok frames only). Omitting it is not refused, and done
  markers are not consulted at plan time. After planning, check the new plan's groups against vod/raw/done and both
  earlier plans.
- A confirm plan needs ARKitScenes.dev_frames=0 and Argoverse2.dev_frames=0 (not enforced); fetch needs a new --out-root.
- analyze --split train keeps the old experiment label, can report registered=True and accepts --h17/--h18/...
- Control identity does not record weights_b (harmless while expect_sha is pinned); controls() (unlike read_control)
  does not record a non-pinned expect_sha.
- A row written through controls(teacher=...) does not resume under read_control(teacher=None) (identity strings differ).

## sha256
- cohort.py                    550656eea567401095fd8601aacb482d4f8b13c124a021b562ab830c3156c489
- harness.py                   95e28347d298a0dc6b3c80335b4d3eee0e9b5c884a58f11c4a49bddf8868dd59
- tests/test_confirm_split.py  a50681a96dbfb37ef66f4f82efa396300b64387bd9261fca0699b7ce105ef2eb
