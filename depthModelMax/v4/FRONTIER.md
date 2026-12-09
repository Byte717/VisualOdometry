# A1 inference and frontier comparison

These are local tools. They do not start training, prepare datasets, download checkpoints, or contact a server. They must be run explicitly in an existing environment with the export and dependencies. They have not yet been run against the actual A1 export; no Lambda verification or frontier result is claimed.

## A1 single image

Use the **entire verified** export directory; do not copy only `model.pt`. From the repository root, in the existing model environment with NumPy, Pillow, PyTorch, MoGe, and Matplotlib installed:

```sh
python -m depthModelMax.v4.predict --image /path/to/example.jpg --model /path/to/accuracy_A1 --output /path/to/results
```

Add `--fx FX --fy FY --cx CX --cy CY` only if all four measured intrinsics are available for that image in pixel coordinates. All four are required together. The exported GPSD implementation uses the horizontal FOV derived from fx as well as its own camera features; unknown camera is the default. The output directory must not be inside the export, and existing output files are never overwritten. The exported loader falls back to CPU if CUDA is unavailable; the summary records the actual device. There are no network downloads by this command.

For `example.jpg` the output contains `example_depth.npy`, `example_depth_16bit.png`, `example_depth_color.png`, `example_comparison.png`, and `example_summary.json`. The NPY is float32 planar z-depth in meters at the input pixel dimensions. Both NPY and PNG use zero for invalid. PNG is rounded to millimeters, valid values are clamped to 1–65535, and the JSON counts depths over 65.535 m and below 1 mm; use the NPY for full range. Visualizations show a labeled colorbar and clip the display to the 5th–95th percentile; they do not clip the NPY. JSON statistics describe predictions, never ground truth.

The command validates the export manifest and checks A1's student, calibration and configuration before importing its own `inference.py`; a missing or mismatched artifact fails rather than falling back to a base model. The manifest establishes consistency with the export, not independent authenticity; record its checkpoint hash. Only use trusted exports: the exported loader uses PyTorch checkpoint deserialization and executes the export's Python code. The command checks that `moge.model.v3` was not loaded; full process-level teacher-weight verification still requires an actual run.

On the target host, inspect the five files and independently compare summary counts/statistics and PNG values with the NPY, including invalid and saturated pixels. Test a known-camera run only with real calibration. Verify the checkpoint hash against the export manifest and check the process for teacher imports. This is a pending validation, not a completed test.

## Frontier benchmark

`frontier.py` implements a separate, opt-in measurement path using the existing `evaluation.py` with the same official held-out V4 caches: NYU test, DIODE validation indoor and outdoor. It checks all three are present, computes fixed image manifests from GT before prediction, verifies cache hashes, reports incomplete coverage as incomplete, applies the same domain depth ranges and NYU crop, and retains per-image AbsRel, RMSE, delta1, aligned AbsRel and log median-scale bias. Boundary and surface-normal metrics are computed where supported; normals require documented calibration. The existing evaluation resizes predictions to GT, never GT to predictions. It reports the original model mask separately and requires finite positive unmasked depth on all scored pixels.

Each process runs one model to avoid module collisions. For example, **these are foreground evaluation commands** and may take a long time; they are not a disconnected SSH workflow. Run them only in an environment where you have decided how to manage the session and GPU:

```sh
python -m depthModelMax.v4.frontier run --model a1 --export /path/to/accuracy_A1 --data /path/to/data --output /path/to/results/a1.json --device cuda:0
python -m depthModelMax.v4.frontier run --model moge3_vitl --data /path/to/data --output /path/to/results/moge3.json --device cuda:0
python -m depthModelMax.v4.frontier table /path/to/results/a1.json /path/to/results/moge3.json
```

The MoGe-3 model is loaded from the existing `HF_HOME` cache, using the registry's official pinned checksum and source; missing or mismatched files fail. Existing `MAX_HOME`/`HF_HOME` settings control paths. No checkpoint is installed or fetched. The independent `table` command rejects differing cache identities, GT manifests, crop or range, and reports only complete measured rows. Keep the JSON files: they include all camera/resolution modes, per-image data, profiles, identity, hardware, and failure details. Null/missing is unknown, not zero.

`unknown` never passes intrinsics; `known` uses documented dataset calibration only and skips sets lacking it. `native` passes the stored image dimensions; `common` resizes input to a 384-pixel short side with aspect ratio preserved. Each model may internally resize or use a different token count: equal input dimensions do not guarantee equal model compute. A separate synthetic 384×512 batch-one profile records synchronized latency (10 warm-ups, 30 timed iterations by default), allocated peak VRAM, total parameters, and partial PyTorch FLOPs; report GPU model, device/software and profile setup. FLOPs may omit custom kernels and are not sufficient alone. A1's adaptation trainable-parameter count is calculated from the calibration group only when export provenance confirms that training configuration. Native-resolution latency, adaptation GPU-hours, teacher inference and preprocessing costs are not measured by this runner; they are null until separately measured from campaign records. It does not automatically decide whether objectives are met.

## Official model sources and adapter status

Official repositories and reference model/checkpoint lists checked 2026-12-09:

| Model | Source | Camera and implementation status |
|---|---|---|
| MoGe-3 ViT-L (also ViT-G available) | [Microsoft MoGe](https://github.com/microsoft/MoGe) | Optional FOV. V4 ViT-L adapter and pinned official checkpoint available; real comparison still pending. ViT-G is not yet integrated. |
| DA3 Metric Large | [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) | Official README specifies metric = focal × output / 300. Requires correctly scaled focal length. V4 adapter is blocked pending API, resolution, and parity verification. Do not rank it as unknown-camera by supplying ground-truth K. |
| UniDepthV2 ViT-L | [UniDepth](https://github.com/lpiccinelli-eth/UniDepth) | Official model supports camera estimation and camera input. Existing adapter needs real checkpoint and reference parity validation; blocked in this runner. |
| Metric3D v2 | [Metric3D](https://github.com/YvanYin/Metric3D) | Focal-dependent metric conversion. Existing adapter needs real reference parity validation and remains blocked in this runner; known-camera only. |
| DA3 Nested Giant Large 1.1 | [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) | Officially listed as metric; single-image behavior, provenance, resources, and reference parity need investigation before inclusion. |

Reference code versions, weight hashes, exact internal resolutions, precision and camera transformations must be fixed and verified on the benchmark machine before any result is called comparable. The V4 registry's initial campaign scope must not be changed just to enable these models. The existing adapters are not proof of correct upstream behavior. Check dataset overlap against each model's training data before describing the benchmark as zero-shot.

## Decision and next experiments

There are no measured cross-model results in this checkout. Accuracy objective: **undetermined**. Efficiency objective (within 5% relative AbsRel and at least 2× faster or fewer reliable FLOPs): **undetermined**. Neither a frontier advantage nor a weakness relative to a frontier model has been established. The only defensible comparison table at present has no measured rows.

One structural limitation is established by the A1 configuration: its sole correction is a per-image global multiplier, so it cannot independently sharpen an edge or correct spatially varying depth errors in the underlying student prediction. This is a property of the design, not a measured gap against any baseline.

After the matched baseline runs, rank small experiments based on measured errors rather than assuming improvements:

1. If outdoor and far-range errors dominate, test a matched-data calibration-head continuation using balanced outdoor depth bands; compare with an equal-step control and measure indoor regressions.
2. If scale bias varies with camera/FOV, evaluate existing camera augmentation and calibration data coverage with camera-disjoint validation; compare against the original A1 and a matched control.
3. If boundary or normal metrics lag despite good aligned depth, test one edge-aware loss on the existing decoder, with equal training budget and a no-edge-loss control; check if this increases inference cost.
4. If accuracy is close but latency misses the 2× target, profile token/resolution settings first and measure accuracy on the exact same images; no parameter-count-only efficiency claim.

These are conditional experiments, not evidence of novelty or a plan to launch training. Freeze the benchmark and acceptable domain-regression thresholds before evaluating; do not tune on held-out test images.
