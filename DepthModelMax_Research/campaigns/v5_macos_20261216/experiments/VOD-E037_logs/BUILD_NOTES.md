# VOD-E037 driver: build notes

Authority: Amendment 37 in `experiments/VOD-PREREG.md`. Nothing has been trained and no MPS was used.

## Before the gate

1. Copy `heal_gt.py`, `gates_e037.py`, `run_e037.sh`, `score_e037.py`, `tests/` and this file to `experiments/VOD-E037_logs/`.
2. Record the sha256s in a code event. `g37a.json` is tied to the sha256 of `heal_gt.py`; editing that file means a new gate.
3. Delete and log E036's `latest.pt`. The wrapper refuses `gate` and `main` while it exists. The campaign footprint was
   22.48e9 B at build time, so two gate folders would not fit under the 25e9 B cap otherwise.

## Run

| Command (under nohup) | What it does | Estimated time |
|---|---|---|
| `run_e037.sh gate` | identity mode, 3 updates, compared with E032 rows 1-3 | 11 min |
| same command, if E032 differs | also 3 plain heal updates | 22 min in total |
| `run_e037.sh main` | the registered run | 1 h 50 min |
| `run_e037.sh main resume` | continues after a stop | |
| `python -B score_e037.py OUT.json` | paired reads from saved rows | under 1 min |

The estimates come from E032's log: 9 min 45 s from start to the end of the u0 read, then about 11 s per update.

- Between gate and main, delete and log the gate folders' checkpoints and dumps. `main` lists the paths and refuses until
  they are gone. The wrapper deletes nothing.
- Resume only through the wrapper. `python -m research_reset.vodepth.heal run --resume` on this folder would train on
  uncorrected targets, and heal's `command.txt` shows that form. The real command is in `gt_invocations.jsonl`.
- Scratch after `main` is about 24e9 B. A later `heal export` needs another 1.1e9 B, so free space first.

## Can the gate skip the harness reads?

No. Layout X refuses to run without `--harness-reads` and a read at update 0, and that read happens before update 1. The
gate uses the registered arguments (500 updates) plus `--stop-after-updates 3`, so the learning rate and samples are those
of the main run and no read at update 3 takes place. Heal then ends as `interrupted`, exit 130, and saves `latest.pt`.
The wrapper accepts exit 130 only with 3 logged rows and that stop message.

## Design

`heal_gt.py` replaces three names of the imported heal module in its own process:

| Name | Replacement |
|---|---|
| `TrainStream.sample` | the original; also remembers sample index, frame and crop |
| `heads_loss` | the original; with gradients enabled it arms the correction for one call |
| `teacher_raw` | the original; if armed, its output is corrected |

Heal's own loss code still runs. The weights rule runs without gradients and therefore sees the original targets. Heal's
gradient check calls `teacher_raw` directly and is not armed.

## Choices where Amendment 37 was silent

1. **5 % rule.** The run stops when s = 1 fallbacks exceed 5 % of the planned 2,000 samples (the 101st). A running
   percentage would stop on the first early fallback.
2. **Empty solve.** With fewer than 2 mask pixels on the solver's 64 x 64 grid, `recover_focal_shift` returns focal 1 and
   shift 0 without solving. This counts as a failed solve: s = 1, c = 0.
3. **GT pixels.** Each native GT pixel reads the decoded crop pixel that contains it. All native pixels count equally.
4. **f_gt** uses fx only, scaled by capped width / native width.
5. **Decode and solve** run on CPU in fp32. The harness decodes on MPS.
6. **c has no limit.** The amendment sets none; look at column `c` of `gt_samples.csv` after the gate.
7. **G37b and G37c** are also checked in the gate runs. G37c ignores `time`, `seconds` and `config_sha256`; the last one
   must differ because the update count differs.
8. **H37b** is decided on the common mask, since E032's dumps still exist. The own-mask route (all coverages 1.0) is
   printed beside it and decides only if the dumps are gone.
9. A comparison with fewer than 104 scored frames gives no verdict.

`gates_e037.py` is an extra file: the G37a and G37c comparisons.

## Checked

- `tests/test_e037.py`: 38 passed on CPU. Run with
  `E037_REPO=/Users/Shared/Code/Projects/VisualOdometry python -B -m pytest -p no:cacheprovider tests/test_e037.py`.
  They include heal's real training loop around a stub network.
- Wrapper with a fake heal in a temporary tree: gate pass, E032 mismatch with a plain match, gate fail, G37b and G37c
  failures, leftover scratch, heal exit 3.
- Scorer on E032 rows relabelled as E037. It reproduces E032's +1.34 lp at u250.
- E022 b2 and E036 (same recipe, different code identities) have equal loss, terms and gradient norm in rows 1-3, so
  G37a at 1e-6 is realistic.

## Not checked

- Anything on MPS, the real teacher's outputs, and how often fallbacks occur.
- `heal_gt.py` through `heal.main`; a real SIGTERM, resume or watchdog stop.
- The time per update with the correction. On CPU it took 0.02 to 0.35 s per sample with synthetic teacher output.
