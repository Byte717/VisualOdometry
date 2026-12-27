# A33 merge: confirmation-split reads (VOD-E033, Amendment 33)

- Identity 56fb92d8… → **5191b9f7b90afa7139a49ea807b74719df09cb7659365bc4f69b5c3686e6438f** (merge.log, identity.txt).
- Files: harness.py 95e28347…, cohort.py 550656ee…, tests/test_confirm_split.py a50681a9… (new). Diffs: a33_records/{harness,cohort}.diff.
- Built by a Sonnet builder in staging (a33_records/build.md), reviewed adversarially by a Sonnet reviewer
  (a33_records/review.md): 4 bugs fixed in review, mutants 60/61 killed (the survivor is equivalent), default paths
  identical to the original modules in a differential run (a33_records/verify_orig.review.log).
- Live tests (live_tests.log): 674 passed, 0 failed, 14 files. Snapshot VOD-code_snapshots/vodepth_20261226T1419.tgz
  (12e495a5…). First merge attempt refused before copying (diff filter path; merge_attempt1_refused.log).
- Live default-path check: VOD-E033 gate G33b (HYB221 package read on dev_select vs the E024 row).
- What changed: cohort train_unexposed + --exposed frames.jsonl + fetch guards (missing npz, foreign-plan frames.jsonl);
  harness row option splits ('dev_select' default, 'train'), *_train folders, read_control, analyze --split.
