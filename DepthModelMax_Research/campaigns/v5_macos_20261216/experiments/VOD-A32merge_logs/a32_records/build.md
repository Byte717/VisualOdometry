# A32 build: heal run --tie-lr

Files (staging vodstage7/research_reset/vodepth): heal.py, tests/test_heal_tielr.py (new). Original: a32/heal.py.orig
(sha256 bb5212d9f02c1dbcd21d5fd55d907bb594e990b054aef21f4e2ef0b8266b98f6).

## Changes in heal.py (new line numbers)
- 53-63 module docstring "Per-group learning rate"
- 504-506 TIE_LR_DEFAULTS
- 2490-2537 check_tie_lr, tie_group_names, tie_group_record, tie_param_groups
- ~3024 core_config pops tie_lr when None; ~3046 Healer.tie_group = None
- ~3359 setup(): groups instead of self.params only with --tie-lr
- 3374-3404 Healer.setup_tie_groups, Healer.check_tie_record
- ~3452 check_new_options; ~3937 save() meta; ~4129 resume() check before load_checkpoint
- ~4520 schedule: lr * g.get('lr_mult', 1.0)
- ~4711 summary_extra; ~4970 CLI; ~5109-5170 main (early refusal; tie_group carried over on --resume)

## Decisions
- Membership: built on the u0 student. config.json's tie_group, if present, is used and must match the build; it is
  added to config.json before the first optimiser step. latest.pt meta must carry the same tie_lr and sha256.
- config_sha256 covers tie_lr (a core_config key) but not tie_group (a build record with its own sha256).
- An empty tie group (W, D) is refused at build time: status failed, exit 1, nothing trained. The > 0 / finite check
  (also --lr > 0) happens before anything is written.
- train_log.csv 'lr' stays the base lr; the tie lr is that x tie_lr / lr.

## Tests (CPU, 2 threads; PYTHONPATH=vodstage7:<live repo>, since staging has no depthModelMax)
- test_heal_tielr.py 12 passed
- test_heal.py 124 passed
- test_heal_x.py 20 passed
- test_heal_x_review_a.py 4 passed
Max RSS about 0.54 GB. Logs: a32/*.log. No MPS and no real weights: nothing measured about training behaviour.

## sha256
- heal.py 43753645094c34c73adc7211bc5ec7aa0aaa031bdc1469656195fe30df7a1d16
- tests/test_heal_tielr.py 73744aab52900f99439775d10e4ae26e857f33fbef5a4dbc03b179763d91ffcf
