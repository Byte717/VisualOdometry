# Frozen HYB221 factorized export verification

**Passed on Mac MPS FP32.** The rebuilt HYB221 matched the recorded E028 backbone digest. A fresh Python process instantiated the vendored topology with `pretrained=False`, loaded the tensor-only package without the teacher checkpoint, and reproduced the shared parameter map, backbone digest and outputs bit for bit.

| Check | Result |
|---|---:|
| Factorized backbone parameters | 220,907,008 |
| Complete diagnostic model, including teacher neck and heads | 247,439,912 |
| Full-model cap | 248,176,158 |
| Shared parameter references restored | 20 |
| Tensor-only package size | 989,942,965 bytes |
| Campaign scratch footprint after the check | 24,473,520,113 bytes |

The two identity probes were a small synthetic RGB input and the fixed E024/E028 benchmark frame `37735e05ee01fdfe` at 1,200 nominal tokens. The check compared the raw point, normal, mask and log-scale outputs. On the real RGB frame it also compared the unknown-camera depth, validity masks, focal and shift. It did not read ground-truth depth or evaluate accuracy.

The package is retained at `DepthModelMax_Research/.scratch/v5_macos_20261216/vod/exports/HYB221_opencheck_20261225/hyb221.pt`, SHA-256 `d4700c602faaf0394ef18bdaf9012cf6db36bfce75deadcc24fd5a7deebebcaa`. The topology, alias names and pre-save output digests are in [build.json](build.json); the fresh-process results are in [reload.json](reload.json). Both processes exited 0 ([build log](build.log), [reload log](reload.log)).

The loader uses [the saved model configuration and per-matrix topology](build.json), including canonical references to shared weights. It restores those relationships before strictly loading the tensors. [`verify_hyb221_export.py`](verify_hyb221_export.py) is the exact script used; [preflight.json](preflight.json) identifies its digest, resource limits and approved scope. To reproduce a reload, the script takes `reload <new-report-dir> <package.pt>` from the repository root in the shared environment. The new report directory needs a copy of `build.json` and no pre-existing `reload.json`.

**Scope:** this verifies a local, frozen diagnostic model that keeps the teacher neck and heads. It closes the factorized-export feasibility question on this Mac. It does not verify a healed E030 export, an export with VO-Depth’s own heads, CUDA portability, inference speed or generalization.
