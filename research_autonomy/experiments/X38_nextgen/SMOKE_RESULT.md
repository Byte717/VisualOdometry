# X38 labeler GPU smoke (Slurm 2131231, ilab3, RTX 4500 Ada, 2026-12-28 19:16–19:24 EST)

40 EgoWalk training photos (RGB only), 7 teachers × {U fp32, K with a made-up 60° fov, U bf16}. Log: `smoke_label_2131231.out.txt`. Every run: 40/40 labelled, 0 failed, all labels pass the contract check.

| Teacher | s/photo fp32 (median) | s/photo bf16 | peak GB | own mask | bf16 vs fp32: median / max |Δ log-scale| |
|---|---:|---:|---:|---:|---|
| moge2 | .304 | .104 | 2.35 | 40/40 | .0039 / .0249 |
| metricanything_pointmap | .306 | .103 | 2.35 | 40/40 | .0039 / .0156 |
| foundationgeo | .216 | .114 | 1.77 | 40/40 | .0029 / .0096 |
| unik3d | .087 | (no effect) | 2.67 | 0 (< 1000 m rule) | identical |
| unidepth_v2 | .087 | (no effect) | 2.61 | 0 | identical |
| moge2_vitb | .172 | .079 | 1.47 | 40/40 | .0042 / .0127 |
| moge2_vits | .124 | .071 | 1.17 | 40/40 | .0039 / .0139 |

- The float16 storage step of `logd` is .002–.004, so the median bf16 shift is at the storage resolution; the worst photo moves .025 ln (2.5%).
- **Lead decision:** label MoGe-like teachers in bf16 (≈3× faster), Uni models in fp32 (bf16 has no effect on them). One 5-teacher label costs ≈ .49 s per photo on this card (≈ 13.6 GPU-h per 100k photos). The bf16 choice is recorded in every done line; a 500-photo fp32 subsample is kept for an audit against truth-bearing photos later.
- No truth here: these are speed/format/precision checks only.
