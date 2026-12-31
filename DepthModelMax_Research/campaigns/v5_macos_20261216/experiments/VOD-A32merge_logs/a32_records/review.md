# A32 review: heal run --tie-lr (correctness and mutation)

## Findings
- No bug found in heal.py; it is unchanged by this review.
- Checked: default path (one group, no tie_lr/tie_group keys, lr x 1.0 is bit-identical), membership decided on the
  student as built and written to config.json before update 1, resume uses the recorded names (the rebuild only
  verifies them), tie_lr / sha256 / tied-untied mismatches refused before AdamW state is restored, group order
  [base, tie] in named_parameters order, refusals. closure / headfit / scalefit re-reading a tied run's config.json:
  closure now has a test; headfit/scalefit build_heal were only read (they build no optimiser).
- Minor, not changed: an empty tie group (W, D) is refused at build time (status failed), after files are written;
  train_log.csv 'lr' is the base lr; --resume without --tie-lr now reads latest.pt one extra time; the new option makes
  an abbreviated '--tie' ambiguous with --tie-metric.

## Test gaps fixed (tests/test_heal_tielr.py)
- --tie-lr with --lr 0 / negative / nan refused before writing (mutant m19 had survived).
- checkpoint meta tie_group with right names and wrong sha256 refused (mutant m12 had survived).
- config.json record with edited names under the old sha256, and with a wrong sha256 field, refused.
- heal closure on a tied run completes and leaves config.json unchanged.

## Mutation (private copy a32/mut_tree; a32/mutate.py)
27 single-point mutants. Builder's tests: 25 killed (a32/mutate.log); survivors m12, m19. Final tests: 27/27 killed
(a32/mutate_final.log for 26, a32/mutate3.log for m12).

## Tests (CPU, 2 threads, one process each, max RSS about 0.54 GB)
test_heal_tielr 16, test_heal_x 20, test_heal_x_review_a 4, test_heal 124: all passed.

## sha256
- heal.py 43753645094c34c73adc7211bc5ec7aa0aaa031bdc1469656195fe30df7a1d16
- tests/test_heal_tielr.py 144762ea071d7068e15ed42b5a9cb692908c79d8e6e0b91d34168385ac45c5ff
