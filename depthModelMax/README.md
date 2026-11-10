# Depth Model Max

This is an independent, larger copy of `depthModel` for the new computer. The
model changes are marked with inline comments in `ModelConstants.py` and
`model.py`. It retains the original corner-query ratio targets and the same
`probabilitiesToDepth` fitting function.

## Run

Copyable SSH commands are also collected in `examples.sh`.

For measured indoor depth, download and prepare NYU Depth V2 from the project
root (approximately 1.5 GB to download, plus space for extracted files and
the processed arrays):

```text
python depthModelMax/train.py download --dataset nyu
```

Then train and evaluate the held-out test split:

```text
python depthModelMax/train.py train --dataset nyu
python depthModelMax/train.py test --dataset nyu
```

Training also downloads/prepares the data if needed. The source is Ultralytics'
[NYU PNG conversion](https://docs.ultralytics.com/datasets/depth/nyu-depth-v2/).
It supplies 795 training images and 654 test images, with metric depth stored
in millimeters. We hold out 10% of the 795 training images for validation and
checkpoint selection, and never use the 654 test images during training. The
validation subset is image-random, so it is not guaranteed scene-disjoint. NYU
is a small indoor dataset; it is not sufficient by itself for frontier-level
generalization. Ultralytics lists this dataset as CC BY-NC-SA 3.0; review its
terms and cite the original NYU authors before using or sharing it.

The test command reports raw-scale, pixel-weighted errors after resizing to
128 x 128 and masking values outside 0.5–10 m. It does not implement the
official benchmark protocol and its figures are not directly comparable to
published aligned, full-resolution benchmark results.

For the original teacher-label workflow, place images under `train/Images/`:

```text
python depthModelMax/train.py
```

The default teacher workflow uses the same YOLO teacher, 128 x 128 image-processing steps, and
`train/data/` arrays as `train/train.py`. If the arrays are absent it creates
them using the original labeling process. It saves a separate model checkpoint
at `depthModelMax/depthModelMax.pt` and a live report in `depthModelMax/reports/`.
Configure paths at the top of `train.py`
if the images or teacher weights are elsewhere. Install a CUDA-enabled PyTorch
build, OpenCV, NumPy, tqdm, and a compatible Ultralytics release; the existing
labeling code requires Ultralytics 8.4.104 or newer.

To label your images with a larger teacher instead, use:

```text
python depthModelMax/train.py --teacher-model yolo26x-depth.pt
python depthModelMax/train.py eval --teacher-model yolo26x-depth.pt
```

This teacher produces pseudo-labels rather than sensor ground truth and may
need additional download time and GPU memory. Its generated labels and
checkpoint are isolated by model argument, so they do not overwrite or reuse
the default teacher's cache. Using the same argument later reuses that cache;
choose a different path/name if replacing the contents of the weights file.
The trainer prints the teacher checkpoint path. To initialize a subsequent NYU
run from it:

```text
python depthModelMax/train.py train --dataset nyu --init-from PATH_TO_TEACHER_CHECKPOINT
```

This loads model weights and starts a fresh optimizer; it does not resume
optimizer state or mix both datasets in one run.

To evaluate an existing Max checkpoint with the same labeled data and split:

```text
python depthModelMax/train.py eval
```

The weights are specific to the Max architecture and cannot be loaded into the
original smaller model. Run the Max model's ordinary forward method with RGB
images normalized as `(rgb / 255 - 0.45) / 0.25`. A single image and scalar
query returns an H x W map; batches with distances shaped (B, Q) return
(B, Q, H, W).

## GPUs and memory

When at least two CUDA devices are visible, `torch.nn.DataParallel` splits each
image batch across them and gathers gradients. The default `BATCH = 2` is the
total number of images, so with two GPUs each normally receives one image.
The last batch may use fewer GPUs. Queries are evaluated in groups of
`QUERY_CHUNK = 4`, with gradients accumulated before one optimizer step. This
retains the original mean loss across real queries while keeping peak memory
lower. Each chunk re-encodes the image, which trades speed for lower memory.
Bfloat16 is enabled on CUDA devices that report support.

Two 3090s have separate memory; they do not form one 48 GB allocation. If a
model is replicated for data parallelism, its weights must fit on each card.
The default 1024-wide, 16-layer model has 206,009,856 parameters. Its FP32
weights, gradients, and two Adam moment tensors alone total about 3.07 GiB on
the primary GPU; activations, temporary tensors, CUDA allocations, gathered
outputs, and optimizer overhead add to this. This is not a measured peak or a
guarantee that the model fits. More parameters also do not guarantee greater
accuracy; compare models on held-out data.

If a batch runs out of memory, reduce `QUERY_CHUNK` first. Batch size 1 can run on
only one GPU at a time. The training script also supports one GPU or CPU, but
the default model can be slow on CPU. Check that both GPUs are active and test
a short run on the new machine before committing to the full training run.

The teacher workflow uses the same deterministic image-level split as the
original trainer. If images include neighboring video frames, split by recording
or scene for a more trustworthy accuracy estimate. Evaluation against teacher
targets measures agreement with that teacher.
