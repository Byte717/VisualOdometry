# V5 portable continuation

This package contains the preserved training implementation, model weights, optimizer checkpoints, frozen data identities, validation histories, and completed benchmark evidence. `resume.json` names the optimizer checkpoints, their steps and serialized fields. `manifests/provenance.json` records the original protocol, selection, code and data digests. The JSON and CSV copies use portable path placeholders. The protocol and selection digests identify the original records on the experiment host. The package checksum covers the relocated copies.

The original V5 follow-up used AdamW with constant learning rates and autocast without a gradient scaler. Its checkpoint format saved AdamW buffers, the trainable tensors, seed, optimizer step, image counts and selection state. It did not write explicit Python, NumPy, Torch CPU or CUDA RNG snapshots. The minibatch sampler recreates draws from seed, optimizer step, attempt and microbatch index. Resume restores the state that the campaign actually saved. Bitwise continuation across devices and driver versions has not been verified.

## Environment and data

Use Linux, Python 3.10 and a CUDA 12.8 compatible NVIDIA driver. Create a fresh environment. The base runtime used Torch `2.9.1+cu128` and torchvision `0.24.1+cu128`. `requirements_observed.txt` contains the exact versions and public VCS commits observed on the experiment host. The separate `requirements_*_observed.txt` files document the frontier adapter environments.

```bash
sha256sum --quiet -c SHA256SUMS
python3.10 -m venv .venv
source .venv/bin/activate
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install --no-deps -r requirements_v5_core.txt
python -c 'import torch, cv2, h5py; from moge.model.v2 import MoGeModel; print(torch.__version__)'
```

The core list is derived from the actual environment and pins the MoGe source and its installed dependencies. It uses the recorded headless OpenCV build. The installation uses `--no-deps` to avoid changing the CUDA stack and preserves the original environment's omission of optional packages declared by MoGe. Use the separate official-adapter environment inventories if reproducing the frontier benchmarks. The model identities include pinned repository revisions and SHA-256 hashes. The required ViT-L initialization is already under `hf_cache/`.

Obtain training and validation data separately under their respective terms. The cache layout is `$MAX_DATA/<dataset>/<split>/{meta.json,manifest.jsonl,rgb.npy,depth.npy,COMPLETE}`. `manifests/continuation_data.json` gives the exact cache files, original identities and checksums needed by the resume command. `resume.json` gives the cohort rows. The [`NYU PNG conversion`](https://github.com/ultralytics/assets/releases/download/v0.0.0/nyu-depth-png.zip), [DIODE](https://diode-dataset.org/), [Hypersim](https://github.com/apple/ml-hypersim), and [Virtual KITTI 2](https://europe.naverlabs.com/research/computer-vision/proxy-virtual-worlds-vkitti-2/) are fetched and processed by the preserved `depthModelMax/v2/data` source modules.

The following acquisition command requests the original cache sources with the V4 defaults. Downloads are large. Set the storage root and budget on the GPU server before running it.

```bash
export MAX_DATA=/path/to/your/cache
python -m depthModelMax.v4.cli prepare --datasets nyu,diode_train,hypersim,vkitti2 \
  --hypersim-scenes 40 --hypersim-frames 50 --vkitti-stride 5 --max-download-gb 150
```

Verify the cache hashes before resuming. The validator accepts a regenerated `meta.json` when all fields except the creation timestamp match the verified original. If the arrays, row manifest or other metadata differ, arrange an authorized server-to-server copy of the original caches or define a new protocol with new data identities.

KITTI and GSO are reserved test data. Their archives are identified by pinned URLs and SHA-256 hashes in `manifests/protocol.json`. Keep them outside training and candidate selection. The package includes measurements and model-derived figures. The source archives, RGB images and ground-truth arrays are obtained separately.

## Resume

Choose a decoder, LoRA or joint candidate with a `latest` checkpoint in `resume.json`. `best` is the checkpoint selected by validation. `latest` is the state for optimizer continuation. The new output must be outside the package and absent before starting. Run training on a server where the requested GPU is reserved for your use.

```bash
export MAX_DATA=/path/to/your/cache
export CUDA_VISIBLE_DEVICES=0
python resume.py --cache-dir "$MAX_DATA" --candidate CANDIDATE \
  --output /path/to/new-run --validate-only
python resume.py --cache-dir "$MAX_DATA" --candidate CANDIDATE \
  --output /path/to/new-run --additional-steps 512 --hours 2
```

The resume command validates cache bytes and the pinned official initialization. It copies checkpoint states into the new output before stepping, restores the original recipe and repeats the existing development and confirmation gates. Each candidate uses one GPU. The two-GPU campaign previously scheduled independent candidates across devices. The calibration-only export and its optimizer checkpoint are also preserved.

Append `--checkpoint best` to start a new continuation window from the optimizer state of the validation-selected checkpoint. The default `--checkpoint latest` restores the latest validated state and its recorded plateau history.

## Standalone inference

```bash
python exports/MODEL/inference.py image.jpg --device cuda:0 \
  --output depth.npy --mask valid.npy
```

Outputs are planar metric depth in meters and a validity mask. For a calibrated camera, append `--intrinsics FX FY CX CY`. See each export's `verification.json` for separate-process parity and its `artifact_manifest.json` for file hashes.
