# Extra public models in `models.py` (Y6, 2026-12-28)

Same-size comparators for a ViT-B student (UniK3D and UniDepthV2 S/B) and newer large models (DA3METRIC-L, MoGe-3 ViT-L), loadable as possible teachers. Not committed. `$VO = /common/users/$USER/vo`.

## 1. What works

| Load name | Model | Weights (HF repo @ revision, file, bytes) | Parameters (measured) | Licence of the weights | Cameras |
|---|---|---|---|---|---|
| `unik3d_s` | UniK3D ViT-S | `lpiccinelli/unik3d-vits` @ 80a99bfe, model.safetensors, 141,789,264 | 35,436,684 | CC BY-NC-SA 4.0 (repo LICENSE; README says BY-NC 4.0) | U, K |
| `unik3d_b` | UniK3D ViT-B | `lpiccinelli/unik3d-vitb` @ c65bb3a8, 468,978,064 | 117,233,804 | as above | U, K |
| `unidepth_v2_s` | UniDepthV2 ViT-S | `lpiccinelli/unidepth-v2-vits14` @ 038c238f, 136,777,580 | 34,184,323 | CC BY-NC 4.0 (repo LICENSE and README) | U, K |
| `unidepth_v2_b` | UniDepthV2 ViT-B | `lpiccinelli/unidepth-v2-vitb14` @ 6830c15e, 457,726,148 | 114,421,379 | as above | U, K |
| `da3metric_l` | Depth Anything 3 metric, large | `depth-anything/DA3METRIC-LARGE` @ 4010e39f, 1,336,734,448 | 334,171,394 | **Apache-2.0** (HF card and repo LICENSE) | **K only** |
| `moge3` | MoGe-3 ViT-L with its sparse 3D refiner | `microsoft/moge-3-vitl` @ cad1078e, model.pt (already on iLab) | 370,284,393 (refiner 39,382,849) | CC BY-NC-SA 4.0 | U, K; **CUDA only** |

- No repository is gated and none asked for a licence or form. The HF cards of the four lpiccinelli repos carry no licence field; the licences above are those of the makers' GitHub repos.
- **No DA3 small/base metric model exists.** The depth-anything HF account (listed 2026-12-28) has DA3-SMALL/BASE/LARGE/GIANT (any-view, relative), DA3MONO-LARGE (relative), DA3METRIC-LARGE and DA3NESTED-GIANT-LARGE(-1.1) (metres, but 1.40B and CC BY-NC). Only DA3METRIC-LARGE was taken.
- Depth Pro 2 S/B/L were not touched (owner's yes needed, RULES §3).
- Parameter counts: `sum(p.numel() for p in m.m.parameters())` after `models.load` (CPU on ilab3; MoGe-3 on the smoke GPU).

## 2. How they load (`research_autonomy/code/models.py`)

- **Every new model runs in `$VO/env`** (torch 2.11 cu128, Python 3.12). No other venv is needed and `$VO/env` was not modified. `build()` puts the extra code on `sys.path` itself, so `label.py`, `evaluate.py` and `predict.py` run them unchanged with the usual `python`.
- `PINNED` holds snapshot revision, file and sha256 for each new name. `pinned(name)` reads exactly that snapshot file and stops (`RuntimeError`) on another sha256; absent weights give `FileNotFoundError` before anything is imported. `weights(name)` returns the same path, so `label.py` records it.
- `same_keys()` / `strict_moge()`: the makers' loaders do not check that every weight loads (HF mixin `strict=False`, MoGe `strict=False`). For the new names, every network tensor must come from the file and every file tensor must be used, or the load stops.
- **UniK3D / UniDepthV2 S, B**: the L loaders' code (`$VO/code/UniK3D` @ 29f7862f, `$VO/code/UniDepth` @ 8d8cfe4c), the same `Uni` wrapper and settings (resolution level 9, bilinear). `load()` applies the D79 padding repair to `unidepth_v2_s/_b` too (same code, same fault). Their configs have `pretrained: null`: nothing else is downloaded.
- **DA3METRIC-L** (`DA3Metric` class): code `$VO/code/Depth-Anything-3` @ 3d835ec1 (sparse checkout of `src/` + LICENSE; commit checked at load). Its three missing pure-Python packages are in `$VO/pylib/da3` (`pip --target`, `--no-deps`: omegaconf 2.3.0 BSD-3, antlr4-python3-runtime 4.9.3 BSD-3, addict 2.4.0 MIT; 1.6 MB), *appended* to `sys.path` so `$VO/env` wins any clash. The makers' `api.py` (which imports export, pose-alignment and video packages) is bypassed: the network is built from their `da3metric-large` config and loaded strictly.
  - Input as the makers' `inference()`: longest side 504 px, each side to the nearest multiple of 14 (INTER_AREA shrinking, INTER_CUBIC growing), ImageNet normalisation, bf16 autocast on CUDA (their `forward`; fp32 on CPU/MPS). Checked on ilab3 (CPU) against their own `InputProcessor` on smoke photos (600×960 and two crops): same input size and same rescaled focal on all 6 cases, input tensor identical (max difference 0.0).
  - **Metres = output × f / 300**, f = mean of fx and fy in pixels of the network input (DA3 README; their `apply_metric_scaling`). The principal point is not used. **No focal estimator: `predict(rgb, None)` raises `ValueError`.** `NEEDS_K = True` on the class.
  - The raw map must have the network input's size (`depth_guard.require`, so a wrong-sized output still stops the run); it is then resized **bilinearly** to the photo and checked again. Not put in `depth_guard.OUTPUT_SIZE`, which would resize by NEAREST (see §5).
  - Own mask (`return_mask=True`) = not sky (sky output < .3, the makers' threshold). Sky pixels carry the makers' fill (99th percentile of the other depths).
  - `tokens` recorded by `label.py` = 504 (longest input side, px).
- **MoGe-3 ViT-L**: the pinned MoGe code (`$VO/code/third_party/moge_pinned`, MoGe 74fbce05, which has `v3.py`) plus **FlexGEMM** `$VO/code/FlexGEMM` @ b2fadb29 (the commit MoGe's pyproject pins; MIT; 2 MB). At that commit FlexGEMM is **pure Triton**: its CUDA extension is optional and not built, so nothing was compiled; it runs on `$VO/env`'s triton 3.6.0. Appended to `sys.path` (the repo also holds `tests`/`benchmarks` packages).
  - FlexGEMM queries the GPU when imported, so `moge3` stops with a clear error on CPU/MPS. The stub route of the SOTA scan (no FlexGEMM, `refine_steps=0`) was not needed.
  - Makers' defaults: 3 refinement steps, top of the token range, fp32 (`use_fp16=False`, as all MoGe-like models here). `m.predict(rgb, K, refine_steps=0)` gives the base model without the refiner.
  - FlexGEMM autotune: its default `adaptive` mode, cache `~/.flex_gemm/autotune_cache.json`; Triton cache `~/.triton`.

## 3. GPU smoke (20 photos of the X38 smoke shard)

**Where:** lab desktop `python`, **NVIDIA GeForce RTX 4060 8 GB**, outside Slurm (0 users logged in, idle GPU, `nice 10`), 2026-12-28 20:12–20:19 EST, ~7 min in all. Slurm was tried first: ilab3 was full, and a job on ilab2 waited with `AssocGrpNodeLimit` (the group may use one node, and the label arrays hold ilab3), so it was cancelled. **These timings are RTX 4060 timings: compare them only with the reference rows of the same run, not with the RTX 4500 Ada numbers of SMOKE_RESULT.md.**
- Photos: the first 20 EgoWalk photos of `ng_smoke/images/shard-000000.tar` (600×960; sha256 43661edd…), copied via `/common` (staging copy deleted). `label.py --limit 20`, fp32 unless noted, models' own defaults. **K = a made-up 60° field of view (`--smoke-fov 60`): a K-mode test, not K labels.** No truth: speed, format and sanity only.
- Code: `$VO/code/ra_y6` = this repo's `models.py` 4885e86e…, `nextgen/label.py` 63ad8dce…, `extra_models_smoke.sh` 0bff5a54…; `depth_guard.py` and `shards.py` unchanged. Log: `research_autonomy/experiments/X38_nextgen/extra_models_smoke_y6.out.txt`; labels kept on ilab3 in `/freespace/local/$USER/ng_smoke_y6_rtx4060` (56 KB).
- Every run: 20/20 labelled, 0 failed, `shards.py check` OK. `da3metric_l --cam U` stopped as intended (exit 2, `STOP: … needs the camera`).

| Model | Cam | s/photo median (mean, incl. warm-up) | Peak GPU GB (allocated) | fov median ° | depth median m | own mask | Size gap to reference: median (max) of per-photo \|median Δ ln d\| |
|---|---|---|---|---|---|---|---|
| `unik3d_s` | U | .050 (.505) | .72 | 88.65 | 4.03 | 0 | .153 (.584) vs `unik3d` U |
| `unik3d_s` | K | .051 (.102) | .83 | 60 | 5.94 | 0 | |
| `unik3d_b` | U | .095 (.114) | 1.33 | 90.51 | 4.54 | 0 | .191 (.711) vs `unik3d` U |
| `unik3d_b` | K | .097 (.115) | 1.42 | 60 | 6.71 | 0 | |
| `unidepth_v2_s` | U | .047 (.071) | .69 | 87.66 | 4.40 | 0 | .102 (.347) vs `unidepth_v2` U |
| `unidepth_v2_s` | K | .049 (.067) | .69 | 60 | 6.14 | 0 | |
| `unidepth_v2_b` | U | .094 (.110) | 1.28 | 87.41 | 4.85 | 0 | .168 (.824) vs `unidepth_v2` U |
| `unidepth_v2_b` | K | .095 (.113) | 1.28 | 60 | 6.62 | 0 | |
| `da3metric_l` | K | .063 (.236) | 1.61 | 60 | 6.94 | 20 (sky) | .076 (.859) vs `moge2` K; .253 (.642) vs `unik3d` K |
| `moge3` | U | 1.463 (2.583) | 2.96 | 93.69 | 4.15 | 20 | .037 (.626) vs `moge2` U |
| `moge3` | K | 1.318 (1.363) | 2.75 | 60 | 7.42 | 20 | .028 (.570) vs `moge2` K |
| `moge3` bf16 | U | .730 (1.435) | 2.59 | 93.84 | 4.17 | 20 | .0024 (.0088) vs `moge3` fp32 U |
| *ref* `unik3d` (L) | U / K | .194 / .195 | 2.67 / 2.81 | 92.43 / 60 | 3.74 / 5.51 | 0 | |
| *ref* `unidepth_v2` (L) | U | .193 | 2.61 | 91.02 | 4.54 | 0 | |
| *ref* `moge2` (L) | U / K | .737 / .744 | 2.35 / 2.35 | 92.09 / 60 | 4.14 / 7.53 | 20 | |

- **Sanity.** All maps finite on ≥95% of pixels, fields of view 87–94° in U (the L references 91–92°), depth medians 4.0–4.9 m in U. MoGe-3 stays within .03–.04 ln (median) of MoGe-2 on these photos, as expected for a MoGe-2 base plus refiner. The S/B models differ from their L siblings by .10–.19 ln per photo (median): plausible (small models lose mostly scale, SOTA scan §2), not a correctness check. DA3 with the same made-up camera lands .08 ln from MoGe-2 (median). There is no truth here, so none of this says which model is right.
- **MoGe-3 refiner is active:** on 5 photos (U) 3 refinement steps vs 0 change the global size by only −.0005 to −.0034 ln (median per photo) but move the 90th percentile pixel by .012–.054 ln (local detail, as its paper says). Parameters measured on the GPU: **370,284,393**, of which the refiner 39,382,849.
- **Speed (RTX 4060):** MoGe-3 fp32 ≈ 2.0× MoGe-2 (1.46 vs .74 s); bf16 halves it (.73 s) with a median .0024 ln change (max .0088). S models ≈ .05 s and B ≈ .095 s, about a quarter and a half of their L siblings (.19 s). DA3 .063 s (504-px input, bf16 autocast inside). First-photo warm-up dominates some means (e.g. `unik3d_s` U .505 = first model of the process; MoGe-3 first call compiles FlexGEMM's Triton kernels).
- **K-mode fov reported by the models** (label.py uses the given angle anyway): unchanged behaviour of the `Uni` wrapper, which reports UniDepthV2's predicted intrinsics; see `fov_k_max_dev_deg` in the done lines.

## 4. Storage and downloads

- Downloaded 2026-12-28: the five safetensors + config.json above, 2.54 GB (quota 72,426 → 74,588 MiB), sha256 equal to the HF LFS values; `pytorch_model.bin` duplicates not taken. Code + pylib: 4.9 MB. Total far below the 15 GB cap.
- Rows added to `research_autonomy/reports/weights.csv` (storage name = the blob name = sha256 for these files). The MoGe-3 row was already there.

## 5. Changes outside models.py, and what the lead must still do

- **`label.py` (done, per the lead):** `--cam U` stops with exit 2 and `STOP: <teacher> needs the camera (NEEDS_K ...)` for a name in `models.NEEDS_K` (before loading, nothing written) and, as a second check, for a loaded model whose class has `NEEDS_K = True`. Test `test_label.py::test_u_refused_for_models_that_need_the_camera`. With the currently deployed `models.py` (no `NEEDS_K`) the first check is simply empty.
- **`test_label.py::test_new_model_names`** edited: the `da3metric_l` stub assertions (NotImplementedError, `weights()` ValueError) now expect `FileNotFoundError` without weights; the `ValueError` check uses an unknown name.
- **Lead to do:**
  1. **Deploy** `models.py` and `nextgen/label.py` (+ `nextgen/test_extra_models.py`, `nextgen/extra_models_smoke.sh`) to `$VO/code/ra` when no label job runs from there. `depth_guard.py` and `shards.py` are unchanged. The tested copies are in `$VO/code/ra_y6` (sha256 in §3).
  2. **`evaluate.py`**: run `da3metric_l` with `--cams=K` (or `K,J,X`) and `--level=top` (no token levels). `moge3` works through the X22 `Model` caching (the refiner is inside `forward`, before the camera). The new names are not in x22's `FILE`/`SHA`, so its meta says `checked: no`, but `models.py` checks every new file's sha256 at load.
  3. **Optional**: if DA3 maps must follow the guard's single resize rule, declare `OUTPUT_SIZE['da3metric_l'] = lambda H, W: DA3Metric.input_size(H, W)[1]` and drop the bilinear resize in `DA3Metric.predict` (then NEAREST).

## 6. Commands

- Mac tests (CPU, no weights): `OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider research_autonomy/code/nextgen/test_extra_models.py research_autonomy/code/nextgen/test_label.py research_autonomy/code/test_depth_guard.py` → 36 passed (8 + 17 + 11).
- Downloads (done; for the record): `HF_HOME=$VO/weights/hf`, `HF_HUB_OFFLINE` unset, `hf_hub_download(repo, f, revision=rev)` for `config.json`, `model.safetensors` of each repo at the revisions in `PINNED`.
- Code: `git clone --depth 1 --filter=blob:none --sparse https://github.com/ByteDance-Seed/Depth-Anything-3.git` + `git sparse-checkout set src` + checkout 3d835ec1; FlexGEMM: `git init` + `git fetch --depth 1 origin b2fadb29d41846c7981ade6801ffc689fae119cf` + checkout; `$VO/env/bin/pip install --no-deps --target $VO/pylib/da3 omegaconf==2.3.0 antlr4-python3-runtime==4.9.3 addict==2.4.0`.
- Smoke through Slurm (where the group's one node allows it): `cd $VO/code/ra && sbatch -J ng_extra_y6 -w <host> -G 1 -t 00:45:00 gpu.sbatch bash $VO/code/ra_y6/nextgen/extra_models_smoke.sh $VO/code/ra_y6 [<staged shard on /common>]`.
- Smoke as run (idle desktop `python`, outside Slurm): copy `ng_smoke/images/shard-000000.tar` to `/common/users/$USER/tmp_y6/`, then on the desktop with the `gpu.sbatch` variables (`TMPDIR` on /common, no /freespace there): `nice -n 10 bash $R/nextgen/extra_models_smoke.sh $R $W/shard-000000.tar $W/root` with `R=$VO/code/ra_y6`, `W=/common/users/$USER/tmp_y6`.
