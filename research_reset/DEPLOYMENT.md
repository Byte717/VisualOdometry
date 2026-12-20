# Deployment (session 4)

Everything lives under `research_reset/deploy/`. All scripts are idempotent, write timestamped logs to `$RR_HOME/logs`, and keep state under `$RR_HOME` (**put it on a persistent volume**: `export RR_HOME=/persistent/rr_work`). Defaults: `RR_DATA=$RR_HOME/data`, `RR_RUN=$RR_HOME/runs/E1`, `RR_WEIGHTS=$RR_HOME/weights`. Nothing below has been executed on Linux or CUDA (see GPU_READINESS.md); `bash -n` and the Python components were tested on the preparation Mac.

## Phase A - CPU only (cheap instance or the laptop; no GPU attached)
```sh
git clone <repo> && cd <repo>                       # or copy research_reset/ (the vendored MoGe sources are inside it)
export RR_HOME=/persistent/rr_work
bash research_reset/deploy/setup_environment.sh --cpu          # Python 3.10 venv, CPU torch wheels, pinned lock, `pipeline` @ MoGe's pinned commit; verifies vendored sources
bash research_reset/deploy/prepare_data.sh accept              # shows the licences; YOU type "I ACCEPT" (nothing is downloaded without it)
bash research_reset/deploy/prepare_data.sh sample              # ~100 MB; validation report experiments/S4_real_data/*.json, figures
bash research_reset/deploy/prepare_data.sh pilot 30000         # ~47 GB download, ~15 GB prepared; 6 parallel resumable shards; verify + manifest + DATA_READY
bash research_reset/deploy/validate_irs.sh /path/to/IRS_sample # optional: after you downloaded one IRS archive by hand
```
- `prepare_data.sh pilot` is resumable (finished scene groups are skipped; interrupted downloads continue; a watchdog aborts stalled groups and the script retries three times). `CAP_GB` (default 60) is a hard cumulative download cap; `DATASETS=Hypersim,TartanAir,...` restricts it; `SHARDS=n` sets parallelism.
- Integrity: every prepared instance has image/depth SHA-256 in `$RR_DATA/manifests/instances_<dataset>.jsonl`; `prepare_data.sh verify` re-decodes, re-hashes and removes corrupted instances (re-run `pilot` to refetch them). Provenance of every fetched object (URL, member, bytes, sha256, time) is in `$RR_DATA/provenance.jsonl`; `manifests/corpus_manifest.json` records scenes, split counts, renormalised weights, conventions, licences and the repo commit; `manifests/data_config.json` is the training data block (published weights, `depth_unit` 1, `only_known` masks, train indices).
- IRS is manual: extract the archive to `$RR_DATA/raw/irs` and re-run `pilot`; until then it is skipped and the other weights are renormalised.
- Storage: prepared corpus ~15 GB, peak ~20 GB (raw files are deleted per scene group; `--keep-raw` keeps them). Staging on persistent storage means a GPU instance only needs the volume attached: no download, extraction or conversion happens on the GPU machine.

## Phase B - GPU host (volume attached; no data work)
```sh
export RR_HOME=/persistent/rr_work USD_PER_HOUR=1.99 MAX_USD=60      # price of THIS instance and your cap
bash research_reset/deploy/setup_environment.sh                  # CUDA wheels (CUDA_TAG=cu126 default; cu128 if your driver is >= 570), ViT-B weights (sha256-verified)
bash research_reset/deploy/preflight.sh                          # 10-20 min; stops at the first blocker; prints complete-step time per arm and projected hours/$ per tier
bash research_reset/deploy/train.sh plan  --max-usd 60 --usd-per-hour 1.99
bash research_reset/deploy/train.sh start --max-usd 60 --usd-per-hour 1.99      # THE APPROVAL: detached, survives logout, resumable
bash research_reset/deploy/status.sh [--follow]                  # phase, arm, step, cost, evaluations, resources, failures
bash research_reset/deploy/stop.sh [--kill]                      # graceful: checkpoint, then exit
bash research_reset/deploy/export_results.sh [--with-weights]    # tarball + sha256 of logs/evaluations/gate report (+ final models)
```
**Cost and runtime controls.** `train.sh` refuses to run without (a) a preflight that passed on this host and was not a CPU quick run and (b) an explicit cap. The runner picks the largest tier (`full` 5k steps, `lite` 3k, `short` 2k; see `configs/experiment_E1.json`) whose projected time (from the *measured* complete-step times) fits `cap x 0.9`; if even `short` does not fit it refuses. During the run the cap is enforced per optimiser step on the CUMULATIVE runtime (`budget.json`, survives restarts); evaluations may overrun it by up to one evaluation (~minutes). Early termination: 10 consecutive non-finite steps, loss explosion (median of 50 > 5x the first 50), futility (an arm worse than B1 at the same step by > 5 % at zoom 1 after 40 % of its steps), B1 aborted (the experiment cannot be interpreted).
**Recovery.** SIGTERM (spot preemption, `stop.sh`) writes a resumable checkpoint; re-running `train.sh start` with the same cap resumes (finished arms skipped, interrupted arm resumes from `stop.pt` or the newest rolling checkpoint). If the instance is terminated, everything is on the volume: attach it to a new instance, run `setup_environment.sh` (marker-based, seconds) and `train.sh start`. Rolling checkpoints (2 x 0.9 GB per active arm) are deleted when an arm completes; each completed arm keeps `final_model.pt` (0.42 GB).
**Failure.** If `preflight.sh` fails it prints the blocker and says to stop the instance; no retries. A fatal runner error writes `FATAL.txt`; checkpoints and logs stay.

## Files
`common.sh` (environment), `setup_environment.sh`, `prepare_data.sh`, `preflight.sh`, `train.sh`, `status.sh`, `stop.sh`, `export_results.sh`, `validate_irs.sh`, `licences.txt`, `requirements-in.txt` / `requirements-lock.txt`, `checksums.txt`, `Dockerfile` (+ `Dockerfile.dockerignore`; unbuilt), `verify_third_party.py`. Code: `prep/` (data tool), `training/{trainer,preflight,run_experiment,analysis,monitor}.py`, `evaluation/dev_eval.py`, `configs/experiment_E1.json`, `fixtures/parity/` (inference-parity references), `third_party/` (vendored MoGe, utils3d, verified).

## Known limitations of the package
Paths containing spaces are not supported by `train.sh`; the scripts assume bash 4+ and GNU coreutils (Linux); the Dockerfile has not been built; AV2 alignment evidence is weak; the experiment's dev split is held-out scenes of the training families (not unseen families); the weights are CC BY-NC-SA 4.0 and the datasets non-commercial: results are for research use only.
