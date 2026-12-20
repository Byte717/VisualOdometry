# A1 cloud continuation

These commands are for an allocated Linux CUDA cloud server. The workspace closeout ran no model inference on the Mac and allocated no Lambda GPUs.

## Install and bind paths

Copy this research directory to private storage on the server or copy `cloud/`, the complete `models/v4_a1/` subtree and the verification records. Use a CUDA 12.8-compatible NVIDIA driver and Python 3.10.

```bash
cd /path/to/DepthModelMax_Research
export RESEARCH_ROOT="$PWD"
export MAX_HOME="$RESEARCH_ROOT/cloud/work"
export MAX_VENV="$RESEARCH_ROOT/cloud/.venv"
export MAX_DATA="/path/to/your/depth-cache"
export MAX_RUNS="$MAX_HOME/runs"
export HF_HOME="$MAX_HOME/hf_cache"
export PYTHONPATH="$RESEARCH_ROOT/cloud/source"
export PYTHONDONTWRITEBYTECODE=1
bash cloud/scripts/setup-linux.sh
source "$MAX_VENV/bin/activate"
python cloud/scripts/a1.py link-pretrained
```

The setup uses the recorded CUDA 12.8, training-runtime versions and public MoGe utility commits. The V2, V3 and V4 source is archived from A1’s recorded training commit. The later A1 loader and V5 adapters reproduce the evaluated artifact. V5 has separate adapter inventories under `models/v5_continuation/`.

## Single-image inference

```bash
CUDA_VISIBLE_DEVICES=0 python models/v4_a1/export/inference.py /path/to/image.png \
  --device cuda --out /path/to/depth_m.npy
```

For an observed camera matrix add `--fx FX --fy FY --cx CX --cy CY` in the pixel coordinates of the supplied image. The output is planar metric Z with zero for invalid values. The export retains its original standalone interface and parity receipt. For a richer output, use `python -m depthModelMax.v4.predict --image INPUT --model models/v4_a1/export --output OUTPUT`.

## Data acquisition and verification

Obtain dataset content under the original terms. This is a large download and belongs on the rented server.

```bash
python -m depthModelMax.v4.cli prepare --datasets nyu,diode_train,hypersim,vkitti2 \
  --max-download-gb 150 --hypersim-scenes 40 --hypersim-frames 50 --vkitti-stride 5
python cloud/scripts/a1.py verify-data "$MAX_DATA"
```

The validator checks the original training cache arrays and row manifests. It accepts a regenerated `meta.json` whose only substantive mismatch is the creation timestamp. If official archives or preprocessing produce different array or manifest bytes, the optimizer continuation rejects the cache. Use an authorized transfer of the exact caches or start a fresh-data experiment with new identities. Training roles are stored under `benchmarks/raw/_v4/`. Portable cache bindings are in `cloud/configurations/a1_cache_identity.json`.

## Continue A1 training

The selected **step 750 best** contains model weights. It can initialize a new run with a new optimizer and RNG. The **step 1,250 latest and previous** checkpoints contain the model, AdamW state, sampler offset, and saved Torch CPU/CUDA, NumPy, Python and augmentation RNG states. Step 1,250 was the scheduled end. A larger horizon retains optimizer and RNG state and recalculates the original step-based LR schedule against the new target. This is a new experimental trajectory. Bitwise reproducibility across GPU and software stacks remains untested.

```bash
# Print the frozen extension without launching training.
python cloud/scripts/a1.py train --from-state latest --end-step 1750 --run "$MAX_RUNS/a1-extension"

# On the allocated cloud GPU, after data verification. This survives SSH logout.
MAX_GPU_IDS=0 CUDA_VISIBLE_DEVICES=0 bash cloud/scripts/launch-a1.sh --start \
  "$MAX_RUNS/a1-extension" --from-state latest --end-step 1750

# Warm-start from the selected weights at a lower-memory setting.
MAX_GPU_IDS=0 CUDA_VISIBLE_DEVICES=0 bash cloud/scripts/launch-a1.sh --start \
  "$MAX_RUNS/a1-best-warmstart" --from-state best --end-step 1250 --micro-batch 1 --grad-checkpointing

tail -f "$MAX_RUNS/a1-extension.launch/training.log"
```

The optimizer continuation retains microbatch two to preserve the saved minibatch semantics. Fresh and weights-only runs support microbatch 1, 2, 4, 8 or 16 with matched effective batch 16. Smaller microbatches and gradient checkpointing can change floating-point results. The detached launcher runs data checks before training and writes its log and exit status to the adjacent `.launch` directory. Rerun the same command to recover from a verified latest or previous checkpoint. Use disjoint output paths and bind independent seeds or candidates to separate physical GPUs with `MAX_GPU_IDS=0/1` and `CUDA_VISIBLE_DEVICES=0/1`. This workflow supports concurrent single-GPU replicas on a multi-GPU server. Intra-model DDP was outside the preserved A1 protocol. The direct setup, data acquisition, benchmark and export commands in this guide run in the foreground.

## Reproduce a benchmark and export

```bash
# View the pinned archive URL and digest.
python cloud/scripts/benchmark_a1.py --archive-dir "$MAX_HOME/archives" --domain kitti_reserved \
  --output "$MAX_RUNS/a1-kitti-replication.json"

# Acquire the pinned publisher file and run the exact pair.
mkdir -p "$MAX_HOME/archives"
curl -fL -C - -o "$MAX_HOME/archives/KITTI.zip" \
  https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation/resolve/574610d77c0cc14d911a1ff46ec529ba934c8960/KITTI.zip
CUDA_VISIBLE_DEVICES=0 python cloud/scripts/benchmark_a1.py \
  --archive-dir "$MAX_HOME/archives" --domain kitti_reserved --mode unknown \
  --output "$MAX_RUNS/a1-kitti-replication.json" --execute

CUDA_VISIBLE_DEVICES=0 python cloud/scripts/a1.py export \
  --run "$MAX_RUNS/a1-extension" --destination "$MAX_HOME/cloud-export-runs" --execute
```

The benchmark checks model hashes, the archive hash and every decoded RGB fingerprint and saves per-image records, paired intervals and same-card batch-one profiles. It accepts `--mode known` and other frozen archives via `--domain`. These archives are already open and serve reproduction only. Pass a separately frozen `--manifest` and a verified `--a1-export` for prospective evaluations. The export uses the preserved V4 clean-process verification on a prepared NYU cache.

## Prepared future experiments

Inspect the frozen recipes in `configurations/next/` and the [experiment design](../paper/analysis/NEXT_EXPERIMENTS.md). Use separate GPU assignments for the three seeds, or schedule them sequentially. The command without `--execute` prints its options and exits.

```bash
python cloud/scripts/fresh_protocol.py /path/to/new-frozen-cohorts.json
python cloud/scripts/a1.py train --from-state pretrained --end-step 1250 \
  --recipe cloud/configurations/next/B_a1_s17.json --run "$MAX_RUNS/B-a1-s17"

MAX_GPU_IDS=0 CUDA_VISIBLE_DEVICES=0 bash cloud/scripts/launch-a1.sh --start \
  "$MAX_RUNS/B-a1-s17" --from-state pretrained --end-step 1250 \
  --recipe cloud/configurations/next/B_a1_s17.json \
  --fresh-protocol /path/to/new-frozen-cohorts.json
```

Substitute the C, D or E recipe and append `--range-balanced` for D. The fresh protocol is a prerequisite for the prospective recipes. The V4 trainer still saves internal development receipts. Use a separate real outdoor development cohort for family selection and keep new final archives inaccessible until the roster is frozen.
