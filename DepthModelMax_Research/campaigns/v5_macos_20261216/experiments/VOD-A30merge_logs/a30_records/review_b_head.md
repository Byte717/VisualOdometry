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

