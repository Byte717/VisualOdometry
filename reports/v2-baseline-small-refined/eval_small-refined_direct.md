# Evaluation: small-refined:depthModelCPU-refined-nyu.pt (4,474,289 parameters, decode=direct)

| split | domain | images | AbsRel | RMSE m | MAE m | logRMSE | d1 | d2 | d3 | edge AbsRel | edge F1 | aligned AbsRel | ms/img |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nyu/test | indoor | 654 | 0.3630 | 1.027 | 0.830 | 0.3704 | 0.4531 | 0.7531 | 0.9057 | 0.3672 | 0.001 | 0.2432 | 110.8 |
| diode/val_indoor | - | - | not available (missing COMPLETE marker) | | | | | | | | | | |
| diode/val_outdoor | - | - | not available (missing COMPLETE marker) | | | | | | | | | | |
| hypersim/test | - | - | not available (missing COMPLETE marker) | | | | | | | | | | |
| vkitti2/val | - | - | not available (missing COMPLETE marker) | | | | | | | | | | |

Metric columns are raw metric depth (no rescaling). "aligned AbsRel" uses per-image median scaling and is not metric.
