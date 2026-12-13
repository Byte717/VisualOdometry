# DepthModelMax V5

On the Lambda checkout:

```sh
./scripts/prepare_v5.sh
./scripts/train_v5.sh --hours 168
```

Both commands detach before doing work. Training waits for an in-progress preparation and runs the same preparation itself when needed. The default budget is 72 hours. Use `--hours 120` or `--hours 168` for a new campaign. GPU indices default to `0,1`.

Reconnect and run `./scripts/monitor_v5.sh` for progress or add `--once` for a snapshot. Use `./scripts/train_v5.sh stop` to request a checkpoint and stop. Rerun the training command to resume an interrupted or stopped campaign under its original deadline. By default, the state and logs are under `~/vo_max/runs/_v5/` and the final package is under `paper_artifacts/` in that directory.

V5 runs a real optimizer and validation preflight for ViT-B, ViT-L, and the ViT-L LoRA control before the campaign. It uses the V4 dataset formats, teacher cache verification, GPU locks, process supervision, and checkpoint and export integrity checks. Real GPU execution and experimental outcomes are recorded on Lambda. See [RELATED_WORK.md](RELATED_WORK.md) for the research question and prior art.

## Recover an existing campaign on Lambda

Run from the Lambda checkout after the original training campaign has stopped.

```sh
./scripts/recover_v5.sh --gpus 0,1
./scripts/recover_v5.sh monitor
```

The first command detaches before reading receipts, preparing isolated adapter environments, or running inference.
It uses each physical GPU only after checking process claims and acquiring the shared GPU lock.
Reconnect and run the monitor again to see progress and failures. Add `--once` for a single snapshot.

Recovery uses the frozen selection and data manifest and writes to `${MAX_RUNS:-$HOME/vo_max/runs}/_v5_recovery`.
It reuses complete measurements and retries unresolved predictions from the recorded checkpoints.
Rerunning resumes from complete recovery receipts. Use `--retry-incomplete` to reproduce already-diagnosed
per-image failures again. Dependency overlays and official parity checks are local to the recovery.
Recovered adapters and checkpoints outside the frozen roster are marked retrospective.

Open `REPORT.md` and `recovery_status.json` in the output directory. The absolute and paired CSV files
include coverage, explicit unavailable cells, and comparisons to the unmodified initialization.
`image_failures.csv` preserves exact source IDs and `failure_sensitivity.csv` gives a retrospective
unit error for invalid pixels alongside the strict coverage outcome.
`training_and_selection.json` records actual optimizer exposure and checksums.
The final log exit code is nonzero while strict coverage or an eligible model remains unresolved.

## Separate development-gated V5 follow-up

The follow-up uses a new run directory and starts from the pinned unmodified MoGe-2 checkpoints.

```sh
./scripts/train_v5_followup.sh "$HOME/vo_max/runs/_v5_followup" --hours 60 --gpus 0,1
./scripts/monitor_v5_followup.sh "$HOME/vo_max/runs/_v5_followup"
```

The monitor refreshes GPU telemetry, live worker progress, and the current phase in a separate terminal screen.
Press `q` to exit the dashboard. Use `--once` to print a snapshot or `--interval` to adjust the refresh interval.
With no run path, the monitor picks the most recently updated follow-up run.

The launcher detaches before preparation. The controller checks for completed V5 recovery receipts, freezes
scene-grouped development and confirmation cohorts, and reserves the public HAMMER and DDAD archive identities.
The two cohorts are built before optimization, and the final archive predictions are first generated after selection.
NYU grouping uses cache blocks. Public pretraining overlap is undetermined.

Pilots compare a scalar control, a bounded image-conditioned scale head, and a bounded local correction on the same
frozen pretrained geometry. Promotion requires a paired improvement on a fixed development cohort, geometry and
per-domain checks, and confirmation on a separate held-out cohort. The unmodified checkpoints stay eligible for
selection and export. The 60-hour wall-clock ceiling covers training including pilots, with up to 3 hours for
preparation and 16 hours for final evaluation. Results include phase elapsed times, worker GPU-hours, and unused
training capacity when promotion or plateau checks stop the workers early.
