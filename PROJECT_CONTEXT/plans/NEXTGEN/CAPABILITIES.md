# NEXTGEN capabilities inventory: what already exists for eval, pseudo-labels, student training and focal feeding

Written 2026-12-28 by a read-only inventory subagent. Sources: repo files only (grep and targeted line ranges). iLab was not contacted (not logged in), so **every iLab fact below is as last recorded in the repo (2026-12-22 to 12-25) and must be re-checked with one `ls`/`nvidia-smi`/`quota` job before planning**. Nothing was run, downloaded or committed. `$VO` = `/common/users/$USER/vo`; `RA` = `research_autonomy/`. Sister file: `DATA_SUPPLY.md` (data side).

## 0. One-screen digest
- **Inference stack is mature for 6 models**: `RA/code/models.py` (`models.load(name)`) + `predict.py` (U/K/S regimes, resumable, optional maps), the both-feedings runner `RA/code/x22/run.py` (+ `x25/run.py` for DIODE and token levels, `x36/run.py` for Depth Pro 2 H). Published cut errors are reproduced to ≤.0005 median (X22 C1, X25 T1).
- **Not loadable today**: MoGe-2 ViT-B/S (weights on iLab, but no `models.py` entry), MoGe-3 (missing `flex_gemm`), Depth Pro 2 S/B/L, DA2/DA3, UniDepthV2/UniK3D S/B (not downloaded).
- **Training**: GPU-proven code exists only for (i) a scale-only branch (`train_c1.py`, `train_scale.py`) and (ii) batch-1 KITTI/benchmark-pool distillation with MoGe-2 ViT-L as teacher (X32b/X34c/X35 code). The full upstream MoGe-2 trainer port (`research_reset/training/`) has **never run on CUDA**.
- **"Safe light retraining"** = recipe v4 (norms, biases and LayerScales only, 3e-5). It is safe (do-no-harm probe 1e-4) but recovers little. Training full matrices or a zero-initialised residual with AdamW at batch 1 harms even the exact teacher within 50 steps.
- **GPU conflict**: repo logs show ilab1 = 8× RTX A4500 **19,190 MiB each**, not 80 GB. See §4.

## 1. Models

All run through `$VO/env` (a venv, Python 3.12; torch 2.11.0+cu128 / CUDA 12.8 as recorded by X24 and X23; X22 did not record its own version). It is activated by `RA/code/gpu.sbatch:9` with `HF_HOME=$VO/weights/hf HF_HUB_OFFLINE=1`. The site forbids Anaconda (`MACHINE_INVENTORY.md:25`). Run **one model per process**, because package names clash (`models.py:1`). HF weights resolve as `$VO/weights/hf/hub/models--<org>--<repo>/snapshots/<rev>/<file>` (`models.py:18-27`). Revisions and sha256 values are from `RA/reports/weights.csv`.

| Model (load name) | Weights on iLab: rev / sha256 | Loader | Default input | Measured time per photo (GPU, conditions) | Peak GPU mem | U | K |
|---|---|---|---|---|---|---|---|
| MoGe-2 ViT-L (`moge2`) | `microsoft/moge-2-vitl` 5d29d9b5 / 3eefd4ab… | `models.py:87-93` → `MoGeLike` (code `$VO/code/third_party/moge_pinned`, `utils3d_moge_pinned`) | 3,600 tokens (level 9; X22 sets `num_tokens_range[1]`, `x22/run.py:37`); fp32 (`use_fp16=False`), `apply_mask=False` (`models.py:43`) | **.42 s** whole benchmark photo, U+K, network once (X22 stage 2: 2,756 photos in 1,164 s, RTX A6000, rlab7, reading included); .33 s KITTI cut, fp32 TF32 off (X34, RTX 4500 Ada) | 2.4 GB (1242×375 smoke, A6000) | own focal | **fx only** via `fov_x=2·atan(W/2fx)`; fy and the principal point are ignored (`models.py:43`) |
| MoGe-2 ViT-L normal (`moge2_normal`) | 645fabb5 / 280741fd… | `models.py:93` | as above | .36 s for U+K+X on the 1242×375 smoke | 2.4 GB | yes | fx only |
| MoGe-2 ViT-B (normal) | `moge-2-vitb-normal`, 419 MB, sha 16b8110e…, **rev not recorded**; not in `weights.csv` | **not in `models.py`**; loaded ad hoc in `RA/experiments/X34_width_pruning/code/x34.py:600-610` | 3,600 tokens, fp32 | .195 s KITTI cut, U+K (200 photos in 39 s, RTX 4500 Ada) | not recorded | yes | fx only |
| MoGe-2 ViT-S (normal) | `moge-2-vits-normal`, 141 MB, sha 79a16621…, rev not recorded | same as ViT-B | same | .145 s (200 in 29 s) | not recorded | yes | fx only |
| MetricAnything PointMap (`metricanything_pointmap`) | 8f1f08c5 / f3b49bf7… | `models.py:94-99` (`$VO/code/metric-anything/models/student_pointmap`; ships its own `moge` package, which `x22/run.py` Photos purges) | 3,600 tokens | .42 s (1,167 s / 2,756, A6000) | 2.4 GB | yes | fx only |
| FoundationGeo-1.1 (`foundationgeo`) | d2d95d9e / 029f04f3… | `models.py:100-105` (key `depth_metric`) | 2,500 tokens (top of its range) | .32 s (884 s / 2,756) | 1.8 GB | yes | fx only |
| UniDepthV2-L (`unidepth_v2`) | 52b349b5 / ba73d3de… | `models.py:106-109`. **Must use `load()`**: it applies the D79 padding repair (`depth_guard.py:53-67`) | `resolution_level=9`, bilinear (`models.py:54-56`) | .25 s (677 s / 2,756). The network runs once per camera, so U+K is two passes | 2.6 GB | predicted K | full 3×3 Pinhole (`models.py:66`) |
| UniK3D-L (`unik3d`) | 008aa543 / 890be796… | `models.py:110-113` | level 9 | .26 s (706 s / 2,756) | 2.8 GB | angle from rays (`models.py:72-73`) | full Pinhole |
| Depth Pro 2 H (`depthpro2_h`) | `$VO/weights/apple/DepthPro2-H` rev 68426c78, sha cfc53233…; focal net `DepthPro2-focal` rev 622659d4, sha 8f567d1c…; code `$VO/code/ml-depth-pro-2` @ aa389cbb | **not in `models.py`**; `Giant` class in `RA/code/x36/run.py:32-56` | stored size padded to a multiple of 32, bf16, far values clipped at 1,000 m; 895.6 M parameters | **.66 s** whole photo (stage 2: 1,823 s / 2,756, RTX A4000, rlab3); smoke .11 s (375×1242) to .79 s (1366×2048), RTX 4500 Ada | 8.7 GB | makers' FOV net (`x36/run.py:51`). **U control failed on iBims-1 (.0056 > .005, unexplained)**, so U rows are description only (X36 RESULT) | fx only (`depth = f/(w·inv)`) |
| Depth Pro 2 S/B/L | not on iLab | none | none | none | none | published DIMED per-photo errors only (`depthpro2`, `_s`, `_b`, ±K) | |
| MoGe-3 ViT-L | downloaded: cad1078e / 9b41b7b9… | `models.py:89-91` stub. **Fails: `No module named 'flex_gemm'`** (`RA/results/depth_guard/gpu_result.json:920`); FlexGEMM must be built from source (`RA/experiments/R2/A_RESULT.md:23`) | none | not run | none | DIMED `moge3`, `moge3_vitg`, ±K only | |
| DA2 / DA3 | nothing on iLab. The DA2 ViT-S `.pth` recorded on 2026-12-24 at `interest-points/Depth-Anything-V2/` is **not present** at that path now | none | none | none | none | DIMED has `da3_metric_withK` only (K) | |
| UniDepthV2 / UniK3D S, B | not on iLab | none | none | none | none | DIMED ±K only | |

- **Other speed figures.** K22 ran four teachers (MetricAnything, FoundationGeo, UniDepthV2, UniK3D) at **1.34 s per photo** on one A4500, loading included (`RA/experiments/X13_small_model/attack.md:15`). The X25 A4000 timing gives hours for all 4,325 photos at few/mid/most tokens: MoGe-2 .50/.73/1.59; MetricAnything .52/.75/1.64; FoundationGeo .56/.79/1.12; UniK3D .41/.52/.79; UniDepthV2 .41/.51/.79 (`X25_tokens/SPEC.md:62-70`). All five also ran on RTX 4060 8 GB desktops (`X25_tokens/RUN_LOG.md`).
- **Peak memory** comes from the 1242×375 smoke runs. Whole-photo peaks (up to 2048×1365) were not logged, except Depth Pro 2 H at 8.7 GB.
- **Licences** (`X13_small_model/allowed_and_known.md:22-25,41`):
  - MoGe-2 (all sizes): CC BY-NC-SA 4.0 (MIT until 2026-12-11).
  - UniDepthV2: BY-NC. UniK3D: BY-NC or BY-NC-SA (its README and LICENSE file disagree).
  - MetricAnything: apache-2.0. FoundationGeo: MIT.
  - Depth Pro 2: Apple research-only licence. **The owner approved only the X36 run** (`X36/RULES.md:3-8`). Use as a pseudo-label teacher, or of other sizes, needs a new owner yes.

## 2. Evaluation harness

**Data on iLab** (last seen 2026-12-25):

| What | Path | Content |
|---|---|---|
| 7 benchmarks, raw | `$VO/data/moge_eval/{NYUv2,KITTI,ETH3D,iBims-1,DDAD,DIODE,HAMMER}` | MoGe's eval copy: `.index.txt`, `image.jpg`, `depth.png`, `meta.json` (intrinsics only). DIODE val is 771 photos (569 MB). ETH3D has 454 on disk, **including the locked delivery_area/pipes/terrace**, which every script must drop (`LOCKED`, `x22/run.py:25`) → 373 photos. Totals: NYUv2 654, KITTI 652, iBims-1 100, DDAD 1,000, HAMMER 775; **4,325 in all** |
| Cut panels | `$VO/data/mb/<set>` | made by `prep_mogeeval.py` (MoGe loader: recentre, crop, resize). Panel format = `index.jsonl {id,family,scene,npz}` + npz (`rgb` uint8, `depth` m with 0 = none, `K` px). Identical to X22's L frame (`X17_feeding_steps/SPEC.md:56`) |
| Cut results | `$VO/results/mb/<set>/<model>.jsonl` | `moge2` confirmed (`eval_scale.sh`, `c1_eval.sh`); which other models exist is not recorded |
| Gate-1 sets | `$VO/data/g1/{zedd,rellis,fiord}` | panels in MoGe eval geometry, i.e. **cut only**. ZEDD 46 photos / 46 scenes; RELLIS-3D 200 / 20 blocks; FIORD 92 / 4. Results with 1,024-px maps in `$VO/results/g1/<set>/` (`g1_predict.sh`); local records in `RA/experiments/R2/gate1_records/*.jsonl.gz`. **No whole-photo Gate-1 panel exists.** All three sets are now exposed |
| Other | `$VO/data/TUM-Ref` | parity check, 215 images, all 12 model×regime runs within .0002–.0007 (`R2/A_RESULT.md:21-23`). Gate 2 is under `$VO/data/g2/` |

**Scripts**

| Purpose | Script | Notes |
|---|---|---|
| Cut, reproduces published numbers | `prep_mogeeval.py <moge_eval/set> <panel> <family> <w> <h>` then `predict.py <model> <panel> <out> U,K` | median gap to DIMED .0002–.0006 |
| Cut + whole, U/K, one run | **`RA/code/x22/run.py`**: 6 sets (no DIODE); frames W (stored photo), L (cut, every 20th photo), R (KITTI, smaller); camera X = focal ×1.10 as a positive control; MoGe-like nets run once per photo; stages 1/2; weights sha-checked; `--smoke`, `--dry` | photo list `$VO/code/x22/list.json` (sha eeb3ded0…) |
| + DIODE, token levels | **`RA/code/x25/run.py`** imports x22 | DIODE is W only. K = 1321.4/1321.7 as published; camera J = 1336/1321 per D139 (`x25/run.py:46`). Levels: low 1,200 tokens / level 0, mid 1,800 / 3, top (`:20`). Lists `list6.json`, `list7.json`. `launch.sh` (Slurm lanes), `desk.sh` (idle desktops) |
| Depth Pro 2 H | `RA/code/x36/run.py` | imports X22's photos, frames and score |
| Judging | `x22/judge.py`, `x25/judge.py`, `x36/judge.py` on top of `RA/code/x12/e28_without_diode.py` | |
| Published cut errors offline | `RA/results/dimed_errors/errors_44runs.npz` (44 runs × 4,325 photos; **size factor only, no AbsRel or δ1**; local use only, do not push) + `dimed_store.py unpack` | |
| Existing records | `RA/results/{x22,x25,x36}/records.jsonl.gz` (sha in `SHA256.txt`) | |

**Scoring**
- **Size error.** e = median ln(pred/true) over the mask, raw metres (`predict.py:28`, `x22/run.py:68-75`); size error = |e|.
- **Aggregation P.** Photos equal within a place, places equal within a set, sets equal (`e28_without_diode.py:44-53`). Gain % = the cut in mean |e|. Intervals: 10,000 place redraws, seed 20261223. **X29c found these intervals too narrow** (swap-null error 17.2% against 5%). DDAD's 50 scenes come from about 23 drives (X20).
- **AbsRel** (raw) = mean |p−t|/t (`predict.py:29`, `rel`). `al` = AbsRel after per-photo median scaling, a GT-derived diagnostic only. `d1` = δ<1.25. **X22/X25/X36 records hold e, quantiles, n, n_truth and e_in, but no AbsRel.** X34b/c compute AbsRel per set in their own code.
- **Masks.** Truth = loader `depth_mask` & finite & >0. Prediction = finite & >0. Their intersection is scored; fewer than 50 px gives no score (`predict.py:25-27`).
  - X22 counts a photo as lost if its map covers <99% of the measured points (`x22/judge.py:28`).
  - `e_in` uses only the pixels the loader keeps (`x22/run.py:55-60`).
  - Resizing differs: `predict.score` uses NEAREST (`:23-24`), X22 uses bilinear (`:69`). This only matters when the truth is stored at another size than the photo.
- **Trivial baseline.** MoGe-2 + .0407 ln (`x22/judge.py:12`).

**Storage and guard**
- `predict.py` writes `<out>/<model>.jsonl` with one line per (id, regime): fov, fov_gt, lpm, e_med, e_mean, rel, al, d1, lz, lp, n, cov, or `fail`.
  - It resumes by (id, reg) and skips old lines even if they are wrong. UniDepthV2 therefore needs fresh folders after D79.
  - `--maps` writes `<out>/maps/<model>_<reg>/<id>.npy`: fp16, longest side ≤ `--mapsize` (default 256; Gate 1 used 1024), NEAREST. Depth only: no mask, points or confidence.
- **DEPTH_GUARD** (`RA/code/DEPTH_GUARD.md`, `depth_guard.py`).
  - `models.load` → `check`: the map must have the photo's shape and ≥1 usable value. Otherwise `BadDepth` stops the run, no line is written, and a restart stops there again. Each protocol must say beforehand how such a photo is handled.
  - `OUTPUT_SIZE` is empty: nothing is resized.
  - Use `require_saved(np.load(p),(h,w),model,p)` before reading any saved map.
  - Tests: `test_depth_guard.py` (CPU), and its `gpu` mode.
  - `depth_guard.py`, `models.py`, `predict.py`, `arms.py`, `b_panel.py` and `test_depth_guard.py` travel together to `$VO/code/ra`.
  - Policy differs in X22: it catches `BadDepth` and writes a NaN map ("LOST") (`x22/run.py:46-48`).
  - Unguarded legacy scripts: `b1_ruler.py`, `b3_objects.py`, `prep_ms.py`.

## 3. Training code

| Code | What trains | Targets / loss / recipe | GPU evidence and throughput |
|---|---|---|---|
| `RA/code/train_c1.py` (C1) | a copy of MoGe-2 ViT-L's encoder backbone; scale head and geometry frozen | ln S_frozen − e per view; Gaussian-weighted squared loss (`:134`). AdamW lr 1.12e-6, bs 8 × accum 12, 1,700 steps, warm 95 / hold 550 / cosine (`:115-129`). fp16 autocast + GradScaler; 1,200 tokens, 12 aspect buckets (`:24-25`); photometric augmentation only. Subcommands `targets` / `fit` / `gate` / `panel`; run by `c1_run.sh` and `c1_eval.sh` | **13.6 img/s with grad checkpointing (7.1 GB), 17.2 img/s without (15.8 GB), RTX 4500 Ada** (`RESOURCE_LEDGER.md:11`). Logged runs: 13.5–15.2 img/s at 15.8–16.5 GB (`RA/results/r4_C1/runs/b*`). 5 runs = 16.8 GPU h. **FAIL**: +3.8% [−1.3, 8.4] over MoGe-2 + constant; learned places (slope .48 home, .11 away) |
| `train_scale.py` (Block D) | encoder + scale head (`Branch`, `:19-27`, reused by C1) | smooth L1, lr 1e-5 / head 1e-4, 5 aspect buckets, 6,000 steps; `eval` subcommand | 4.26 GPU h. It learned dataset offsets |
| `c2_views.py` + `c2_train.patch` | virtual-camera views (rotation only) | built and self-tested, never trained (`RA/experiments/R4_final/C2_VIEWS.md`) | .11 s per view |
| Distillation, X32b / X34c / X35 (`RA/experiments/X32b_rank_distilled/code/x32.py:293` `k_depth`; `x32b.py:103` `u_depth`, `:138` `LRLinear`, `:221` `distil_v3`, `:286` `teacher_cache_v3`; `x35.py:78` `lr_factor`, `:84` `train_order`, `:112` `soft_log`, `:204` `make_opt`, `:257` `teacher_cache`, `:273` `distil`; `X34c…/code/x34c.py:106` `distil_v4`) | compressed MoGe-2 ViT-L students (low rank, width-pruned, loops) | Teacher: MoGe-2 ViT-L, fp32, TF32 off, 3,600 tokens. Target ln d_K (plus ln d_U in v4); mask = MoGe mask >.5, finite, >0. Student depth via MoGe's shift solver with the true focal and its implicit gradient. Loss (s(d)−ln d_t)², with a log tangent below .1 m. Batch 1, 1,300 steps, AdamW, warm-up 50 then cosine, clip 1, bf16 autocast with fp32 parameters. **F control**: the uncompressed model must keep its probe ≤1e-3 after 50 steps | X35: .238 s/step, 8.4 GiB (RTX 4500 Ada, 750×375 cuts). X34c: .36 s/step, 10.3 GiB (A4500, whole photos up to 1216×1936). Teacher cache for 330 inputs ≈1.7 min |
| `research_reset/training/` (`trainer.py`, `data.py`, `run_experiment.py`, `preflight.py`, `compat.py`, `real_adapters.py`, …) | **all of MoGe-2 (B or L)**, with freeze globs | A faithful single-process port of upstream `train_moge12.py`. Pinned MoGe 74fbce05 is in `research_reset/third_party/moge_pinned` and includes `train_moge12.py`, `train_moge3.py`, `losses.py`, `dataloader.py`. Full objective (global, local, edge, normal, mask, metric scale), EMA .999, the upstream camera-aware augmenting loader. Runner: spending cap, SIGTERM checkpoint, resume. Configs: `configs/upstream_moge2_train_v2.json`, `experiment_E1.json`. Converters `research_reset/prep/{arkit,av2,hypersim,irs,tartanair,taskonomy}.py`. `deploy/` is a Docker/Lambda design, not Slurm | **Never run on CUDA** (`GPU_READINESS.md:3`); bit-identical to upstream on CPU. Mac M5: ViT-B, batch 2, 7.9–9.8 s/step. Checkpoint 938 MB (ViT-B with AdamW and EMA) (`COMPUTE_BUDGET.md:25,57,62`) |
| `research_reset/architecture_v1/s7/ft.py` | neck + points/mask/scale heads, on cached frozen ViT-L features (1,728 tokens) | `compute_loss` from that trainer; arms FT_s6 / FT_lo / FT_hi; MPS | FT_hi@3600 +5.2% [2.0, 8.1] on SUN over untouched (`SESSION7_REPORT.md:22`). About half of FT_s6's gain is one log offset |

**The "safe light retraining" finding**
- **Recipe v4** (`X34c/RULES.md:99-…`; F-diagnosis 509f189):
  - Trains only the 10 small pretrained tensors of each block (norm1/2 weight and bias; qkv, proj, fc1 and fc2 biases; ls1/2), i.e. 240 tensors and 368,640 numbers, at 3e-5.
  - The full model stays unharmed: probe 2e-5 (diagnosis), 1.0e-4 (X34c).
- **Failure mode** (X32b RESULT):
  - v2: AdamW at batch 1 on full pretrained matrices at 3e-5 tripled the pruned model's probe in 50 steps.
  - v3: a zero-initialised low-rank residual at 3e-4 moved the *exact teacher copy* from probe 0 to .0191 (13.8% RMS log depth) in 50 steps.
  - Hypothesis: Adam turns bf16 noise into full-size steps.
- **Limit**: v4 recovers little.
  - Width-pruned ViT-L goes from 1.224× to 1.173× full AbsRel_K off KITTI, mostly on the datasets in its pool. It is still not better than the released ViT-B (1.060× [.948, 1.171]).
  - Rank cut: 5.3× → 1.36× on KITTI (`PROJECT_CONTEXT/knowledge/compression.md:29`).
  - Released ViT-B against full ViT-L, whole photos, 6 sets, K: 1.149× [1.072, 1.277] (X34b).

**Data loaders** (panel format; `RA/code/`)
- **Families**:
  - ARKitScenes and AV2: `prep_video.py`, `prep_train.py`.
  - CARLA: `prep_ca.py` (CC BY 4.0).
  - Hypersim: `prep_hs.py` (CC BY-SA 3.0).
  - PanoInfinigen: `prep_pi.py` (indoor and nature BSD-3; the NC urban part is not touched).
  - TartanAir V2: `prep_ta.py`.
  - MetricScenes: `prep_ms.py` (CC BY 4.0; its AerialMegaDepth part is MegaDepth).
  - ZEDD: `prep_zedd.py`. TUM-Ref: `prep_dimed_tum.py`.
- **Helpers**: `c1_data.py` (exclusions), `c1_overlap.py` (SIFT and encoder look-alike search against eval photos), `train_overlap.md` (which families each teacher trained on: only PanoInfinigen and CARLA are wholly new to MoGe-2).
- **C1 data**: 41,068 views (2,538 dropped), 2,295 training sites, 7 families (`RA/reports/c1_training_data.csv`).
  - Location: **ilab1 node-local** `/freespace/local/$USER/train/{c1/<fam>, src/{ark,av2}, c1k, c2v2_pilot, c1/runs}`, 33 GB (`storage.csv`).
  - C1 view directories hold JPEG ≤700 px plus scalar targets (e, al, fov). Dense depth stays only in the source npz.

## 4. Slurm and GPU facts

| Host | GPUs in Slurm | VRAM per card (source) |
|---|---|---|
| ilab1 | 8× RTX A4500 | **19,190 MiB**, measured in Slurm job 2101309 on 2026-12-23 (`RA/results/r4_C1/recount/chk_c1.out.txt:2`) |
| ilab2 | 8× RTX A4500 | 19,190 MiB (X34c job 2112125, 2026-12-25) |
| ilab3 | 8× RTX 4500 Ada | 23,034 MiB (X36 jobs). Another user held 4 of 8 on 12-23 |
| ilab4 | 8× RTX PRO 5000 Blackwell | not measured in the repo |
| rlab1 | 3× RTX 4500 Ada | not measured (presumably as ilab3) |
| rlab2 | 4× A100 | **40 or 80 GB variant not recorded** |
| rlab3 / rlab4 | 8× RTX A4000 | 15,352 MiB (rlab3, X36) |
| rlab6 | 4× A5000 | not measured |
| rlab7 | 7× RTX A6000 | 46,068 MiB (X22 jobs) |
| ilabu | 8× A4000, outside Slurm, ≤4 per user | |
| desktops | RTX 4060 8 GB (`python`, `assembly`, `frost`, `crayon`, `candle`, …); idle use approved by the owner | |

- **Conflict to flag.** The owner says ilab1 has 80 GB of VRAM. The repo's memory note and logs say ilab1–2 are RTX A4500 at ~19 GB per card. Possible sources of the 80 GB figure:
  - a 4-GPU job on ilab1 has 4 × 19–20 GB ≈ 80 GB in total, but split over four cards;
  - per-user host RAM outside Slurm is capped at 87.4 GB, and "80 GB per user" appears in `X31/RULES.md:126`;
  - rlab2's A100s, if they are the 80 GB variant.
  - **Resolve it with one `nvidia-smi --query-gpu=name,memory.total` inside a 1-minute Slurm job on ilab1 before sizing any batch.**
- **Template** `RA/code/gpu.sbatch`: `-p unlimited -n 1 -G 1 --mem=24G -t 04:00:00`, log `/common/users/%u/vo/slurm/%x_%j.log`.
  - Sets `TMPDIR=/freespace/local/$USER/tmp`, 4 threads per library, venv; runs from `$VO/code/ra`; prints HOST/JOB/GPU and `EXIT` code.
  - Use: `sbatch -J name [-w host] [-t ..] [-d afterany:ID] gpu.sbatch <cmd>`.
  - Lane chaining: `x25/launch.sh`. Experiment jobs check `sha256sum -c frozen.sha256` (X32b/X34c `job*.sbatch`, `--mem=48G`).
- **Limits.**
  - Group (sacctmgr): gres/gpu = 8, mem = 768G, **node = 1**. Jobs on a second node wait with `AssocGrpNodeLimit`; the account seems limited to ~2 jobs.
  - Per job: ≤4 GPUs; ≤7 days; default memory 40 GB. `-c`/`--cpus-per-task` is rejected. 2,000 threads per user.
  - Slurm nodes are for GPU jobs (`TOOLS.md:14-18`, `MACHINE_INVENTORY.md:21-27`, `RESOURCE_LEDGER.md:10`).
- **Outside Slurm.**
  - Processes die after 24 CPU-hours, and when the last login on that host closes, unless `keep-job N` is called in the same call that starts them (`RA/HANDOFF.md:17`, `X11/NOTES_build.md:222`).
  - Desktop jobs can lose NFS when the launching shell's Kerberos cache expires (X30): keep a keep-alive session and make jobs resumable.
  - Slurm jobs survive login gaps (`X25/RUN_LOG.md:17`).
- **Login.** Only the owner logs in (`ilab login [HOST]`); the Kerberos ticket lasts ~24 h. Switching hosts needs `ilab logout`. Use ≤6 parallel `ilab run` calls.
- **Storage.**

  | Place | Limits | Notes |
  |---|---|---|
  | `/common/users/$USER` | 100 GB quota | 47.6 GB used on 12-23 (`storage.csv`) |
  | home | 50 GB | |
  | `/freespace/local/$USER` | no quota, no backup | node-local; **may be wiped between semesters**; ilab1 had 776 GB free and ilab3 3.7 TB on 12-22 |
  | `/tmp` | 3 GB per user | |
  | datasets | scout caps 1.5 TB in total, 300 GB per set | never on the Mac |

- **Scrub rule** (RULES §11, D52). Pipe every remote output through `perl -pe 's/(?<![A-Za-z0-9])va\d{3}(?!\d)/\$USER/g'` before saving it in the repo. BSD sed lacks `\b`. Before a commit, `git grep -lIE '(^|[^A-Za-z0-9])va[0-9]{3}([^0-9]|$)'` must list none of your files. Never push `research/autonomy`.

## 5. Local Mac assets: `DepthModelMax_Research/.scratch/research_reset_s7/` (5.8 GB; read-only, do not modify)

| Item | Size | Content |
|---|---:|---|
| `weights/moge-2-vitl-normal/model.pt` | 1.32 GB | official ViT-L normal, sha256 280741fd… (= iLab `moge2_normal`) |
| `data/` | 583 MB | 1,365 npz: 384-px planar-z labels + normalised K; **RGB removed** |
| `cache/o1200`, `o1728`, `o3600` | 269 / 727 / 727 MB | frozen MoGe-2 outputs (relative depth, mask, CLS log scale) |
| `cache/aux`, `heads`, `pred` | 683 MB / 100 MB / 1.5 GB | DMC targets; 9 DMC heads; arm predictions (CLS, DMC_*, FT_*, cal*) |
| `raw/` | 65 MB | `sun_members.json`, `av2`, `arkitscenes`, `provenance.jsonl`, `done` |
| `downloads.jsonl` | 1.3 MB | byte ledger: 3.83 GB downloaded of a 6 GB cap |

- **Cohorts** (`research_reset/architecture_v1/s7/PROTOCOL.md`, `groups.json`, `frames.jsonl`): train (80 ARKitScenes visits + 80 AV2 logs, 4 frames each), s6_train 160, inner 64, dev 160, s6_dev 128, sun 218 (SUN RGB-D non-NYU).
- **Feature caches** (13.8 GB) were deleted. Rebuilding them needs RGB fetched again plus ~1.5 h on the M5 (`s7/storage.json`).
- **Mac Python**: `~/.venvs/orin/bin/python -I` (torch 2.14), or the repo `.venv` (torch 2.13, MPS). The M5 has 16 GB and is shared.

## 6. Gaps for steps (a)–(d), ranked by how much they block

1. **(c) No GPU-validated full-weight student trainer.**
   - The only full-model trainer (`research_reset/training`) is CPU/MPS-verified, Docker/Lambda-oriented, and has no Slurm launcher, CUDA bf16/memory check or measured throughput.
   - It has no multi-teacher or pseudo-label loss, no ViT-L→ViT-B distillation config, no DDP, and no requeue or checkpoint template beyond the 4 h `gpu.sbatch`.
   - The GPU-proven code is narrow: C1 is scale-only, and X3x distillation runs at batch 1 on small tensors.
   - Before reuse, the X32b lesson must be built in: an F do-no-harm control in which the teacher copy must stay ≤1e-3, and no Adam on zero-initialised or full matrices at batch 1 without that control.
2. **(b) No label-free teacher-dump tool or storage plan.**
   - `predict.py` needs panel npz files with a `depth` key and scores every photo. Its maps are depth-only fp16 with NEAREST resizing and ≤ mapsize, with no mask, focal or points per map.
   - At 1024×768 fp16 (1.57 MB), 100k photos × 5 teachers ≈ 0.8 TB. That exceeds `/common` (100 GB) and forces node-local `/freespace`, which ties training to one node and has no backup.
   - Compute estimate from the X22 rates: ≈2.3 s per photo for 6 teachers on one GPU (U+K), so 100k photos ≈ 65 GPU h, about 8 h of wall time on 8 GPUs of one node.
   - The image pool (C1 families, 41k views, JPEG ≤700 px) is on ilab1 `/freespace` and **may have been wiped at semester end**: verify first.
3. **(a) MoGe-2 ViT-B/S are not first-class**: they are absent from `models.py`, `x22/run.py` `NAMES`/`SHA`/`FILE` and `weights.csv`, and their revisions are unrecorded. This is a small edit, and the student baseline needs it.
4. **(a) No single runner gives cut + whole × U/K with AbsRel, δ1 and maps.**
   - X22/X25 records hold size error only; `predict.py` has AbsRel but cut panels only.
   - Merging means extending X22's `Photos`/frames with `predict.score` metrics and `--maps`, not rebuilding.
   - The resize rules (bilinear vs NEAREST) and the BadDepth policies (stop vs LOST) must be unified.
5. **(a) Missing models.**
   - MoGe-3 needs FlexGEMM built from source.
   - Depth Pro 2 S/B/L, DA3 metric, and UniDepthV2/UniK3D S/B are not downloaded; download budget and licences are needed.
   - Depth Pro 2 needs the owner's yes beyond X36. Its U mode has an unexplained control failure.
   - For all of these, DIMED cut errors (size factor only) exist offline.
6. **(a) No whole-photo Gate-1 panels** (ZEDD/RELLIS/FIORD exist only in cut geometry). The DIODE K focal must also be chosen: 1321 (published) or 1336/1321 (D139).
7. **(d) Focal feeding mostly exists; the gaps are a wrapper and one approximation.**
   - Already there: `predict.py` regime S with `--focal=<json id→px>` (principal point at the centre); `arms.py focals` (UniK3D and consensus focals, no truth used); the Depth Pro 2 FOV net (`x36/run.py:51` `fov.focal_length_px`).
   - Missing: a standalone estimator→json runner, and K-mode support for the principal point and fy in `MoGeLike` (fov_x only).
   - Prior evidence is negative: MoGe-2 size + UniK3D camera scored −5.8% [−11.4, .4] against MetricAnything (`R2/A_RESULT.md:12`). True K is uneven: RELLIS-3D gets 152% worse (Gate 1).
8. **Infrastructure checks to do first** (minutes each): ilab1 VRAM; `quota -s`; whether `/freespace/local/$USER/train` still exists on ilab1; `$VO/env` torch version; whether the `$VO/code/third_party/moge_pinned` commit equals 74fbce05 (the commit for iLab is not recorded in the repo); which models exist under `$VO/results/mb/*`.
