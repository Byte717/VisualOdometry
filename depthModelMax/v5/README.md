# DepthModelMax V5

On the Lambda checkout:

```sh
./scripts/prepare_v5.sh
./scripts/train_v5.sh --hours 168
```

Both commands detach before doing work. Training waits for an in-progress preparation and runs the same preparation itself when needed. The default budget is 72 hours. Use `--hours 120` or `--hours 168` for a new campaign. GPU indices default to `0,1`.

Reconnect and run `./scripts/monitor_v5.sh` for progress or add `--once` for a snapshot. Use `./scripts/train_v5.sh stop` to request a checkpoint and stop. Rerun the training command to resume an interrupted or stopped campaign under its original deadline. By default, the state and logs are under `~/vo_max/runs/_v5/` and the final package is under `paper_artifacts/` in that directory.

V5 runs a real optimizer and validation preflight for ViT-B, ViT-L, and the ViT-L LoRA control before the campaign. It uses the V4 dataset formats, teacher cache verification, GPU locks, process supervision, and checkpoint and export integrity checks. Real GPU execution and experimental outcomes are recorded on Lambda. See [RELATED_WORK.md](RELATED_WORK.md) for the research question and prior art.
