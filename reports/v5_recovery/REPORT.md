# V5 evaluation recovery

Frozen accuracy selection **G.vitl.s0.lora**.
Frozen efficiency selection **main.vitl**.

Paired intervals give each domain equal weight. iBims-1 intervals are conditional on the archive because scene grouping is unavailable. Upstream pretraining overlap is undetermined.

## Paired comparisons for the frozen accuracy winner

Negative values favor the V5 winner. CI is the paired 95% interval.

| Reference | Split | Metric | Relative change | CI |
|---|---|---|---:|---:|
| A.vitl | historical | abs_rel | +12.1% | [+4.6%, +17.7%] |
| A.vitl | historical | aligned_abs_rel | -5.3% | [-6.4%, -2.2%] |
| A.vitl | reserved | abs_rel | +58.2% | [+31.5%, +91.2%] |
| A.vitl | reserved | aligned_abs_rel | +3.0% | [+0.3%, +6.0%] |
| B.vitl.s0 | historical | abs_rel | -55.6% | [-60.5%, -51.4%] |
| B.vitl.s0 | historical | aligned_abs_rel | -14.3% | [-20.1%, -11.1%] |
| B.vitl.s0 | reserved | abs_rel | -52.8% | [-60.5%, -43.0%] |
| B.vitl.s0 | reserved | aligned_abs_rel | -35.6% | [-40.1%, -31.8%] |
| V4-A1 | historical | abs_rel | +14.9% | [+7.4%, +24.3%] |
| V4-A1 | historical | aligned_abs_rel | -11.7% | [-12.7%, -10.5%] |
| V4-A1 | reserved | abs_rel | -3.3% | [-18.8%, +13.0%] |
| V4-A1 | reserved | aligned_abs_rel | -18.6% | [-23.1%, -12.9%] |
| moge3_vitl | historical | abs_rel | +10.5% | [-1.3%, +19.4%] |
| moge3_vitl | historical | aligned_abs_rel | -5.4% | [-7.1%, -1.0%] |
| moge3_vitl | reserved | abs_rel | +57.1% | [+27.4%, +93.0%] |
| moge3_vitl | reserved | aligned_abs_rel | +3.1% | [-0.8%, +7.3%] |
| unidepth_v2_vitl14 | historical | abs_rel | -10.0% | [-17.9%, +12.9%] |
| unidepth_v2_vitl14 | historical | aligned_abs_rel | -11.7% | [-13.9%, -6.4%] |
| unidepth_v2_vitl14 | reserved | abs_rel | +40.2% | [+13.7%, +71.6%] |
| unidepth_v2_vitl14 | reserved | aligned_abs_rel | +5.9% | [-0.1%, +12.3%] |
| moge3_vitg | historical | abs_rel | +2.5% | [-9.3%, +11.0%] |
| moge3_vitg | historical | aligned_abs_rel | -0.3% | [-2.5%, +6.2%] |
| moge3_vitg | reserved | abs_rel | +57.6% | [+24.2%, +99.7%] |
| moge3_vitg | reserved | aligned_abs_rel | +30.5% | [+24.4%, +36.3%] |

## common/unknown

Raw AbsRel averaged over each domain. N/A indicates unsupported camera mode or calibration.

| Model | NYU | DIODE indoor | DIODE outdoor | iBims-1 | ETH3D | Scope |
|---|---:|---:|---:|---:|---:|---|
| G.vitb.s0 | 0.19812 | 0.21848 | 0.45046 | 0.17920 | 0.29951 | Frozen |
| G.vitl.s0 | 0.48035 | 0.45225 | 0.48948 | 0.47982 | 0.49649 | Frozen |
| B.vitb.s0 | 0.21762 | 0.24071 | 0.49262 | 0.21684 | 0.49261 | Frozen |
| C.vitb.s0 | 0.27561 | 0.23252 | 0.55860 | 0.21655 | 0.46796 | Frozen |
| D.vitb.s0 | 0.20544 | 0.27832 | 0.48154 | 0.26604 | 0.27371 | Frozen |
| E.vitb.s0 | 0.36267 | 0.45198 | 0.54699 | 0.43848 | incomplete | Frozen |
| F.vitb.s0 | 0.11757 | 0.26262 | 0.57540 | 0.19155 | 0.35266 | Frozen |
| Eraw.vitb.s0 | 0.17230 | 0.22476 | 0.46114 | 0.17572 | 0.37459 | Frozen |
| Gshared.vitb.s0 | 0.21364 | 0.33661 | 0.45602 | 0.27588 | 0.21493 | Frozen |
| B.vitl.s0 | 0.21708 | 0.62482 | 0.91027 | 0.37710 | 0.41770 | Frozen |
| F.vitl.s0 | 0.18773 | 0.62973 | 1.39883 | 0.34408 | 0.38542 | Frozen |
| G.vitl.s0.lora | 0.10105 | 0.20125 | 0.53056 | 0.16125 | 0.21801 | Frozen |
| E.vitb.s1 | 0.10407 | 0.20338 | 0.54176 | 0.16403 | 0.37171 | Frozen |
| F.vitb.s1 | 0.20842 | 0.20659 | 0.43516 | 0.16900 | 0.39643 | Frozen |
| E.vitb.s2 | 0.24393 | 0.29106 | 0.51365 | 0.25914 | 0.34710 | Frozen |
| F.vitb.s2 | 0.12283 | 4.44782 | 3.46161 | 0.21277 | 0.35652 | Frozen |
| A.vitb | 0.10496 | 0.19302 | 0.48524 | 0.14964 | 0.13680 | Frozen |
| A.vitl | 0.08622 | 0.21216 | 0.41880 | 0.12696 | 0.11068 | Frozen |
| H.vitb.scalar_depth | 0.12924 | 0.21359 | 0.45503 | 0.18201 | 0.12691 | Frozen |
| H.vitb.affine_inverse_depth | 0.10565 | 0.17735 | 0.44007 | 0.12967 | 0.18706 | Frozen |
| H.vitl.scalar_depth | 0.08559 | 0.21121 | 0.41936 | 0.12622 | 0.11070 | Frozen |
| H.vitl.affine_inverse_depth | 0.08279 | 0.18694 | 0.41086 | 0.11308 | 0.13388 | Frozen |
| V4-A1 | 0.08749 | 0.16946 | 0.48003 | 0.12781 | 0.29427 | Frozen |
| main.vitb | 0.11757 | 0.26262 | 0.57540 | 0.19155 | 0.35266 | Frozen |
| main.vitl | 0.10105 | 0.20125 | 0.53056 | 0.16125 | 0.21801 | Frozen |
| moge3_vitl | 0.08958 | 0.21424 | 0.41639 | 0.13004 | 0.10953 | Frozen |
| moge3_vitg | 0.10276 | 0.22532 | 0.43284 | 0.10785 | 0.13127 | Frozen |
| E.vitl.s0 | 2.25350 | incomplete | 2.23531 | incomplete | incomplete | Retrospective |
| da3_metric_large | N/A | N/A | N/A | N/A | N/A | Retrospective |
| unidepth_v2_vitl14 | 0.08153 | 0.13950 | 1.30313 | 0.08062 | 0.22176 | Retrospective |
| metric3d_v2_vit_large | N/A | N/A | N/A | N/A | N/A | Retrospective |

## common/known

Raw AbsRel averaged over each domain. N/A indicates unsupported camera mode or calibration.

| Model | NYU | DIODE indoor | DIODE outdoor | iBims-1 | ETH3D | Scope |
|---|---:|---:|---:|---:|---:|---|
| G.vitb.s0 | 0.20020 | 0.41364 | 0.45202 | 0.30099 | 0.29948 | Frozen |
| G.vitl.s0 | 1.42046 | 0.69339 | 0.48849 | 0.69923 | 0.49508 | Frozen |
| B.vitb.s0 | 0.23146 | 3.84207 | 0.49267 | 0.86990 | 0.49274 | Frozen |
| C.vitb.s0 | 0.27813 | 0.28903 | 0.56129 | 0.21904 | 0.46706 | Frozen |
| D.vitb.s0 | 1.51156 | 35.07775 | 0.48155 | 7.87719 | 0.58094 | Frozen |
| E.vitb.s0 | 33.08929 | 80.31353 | 0.54549 | 54.15613 | 13.67189 | Frozen |
| F.vitb.s0 | 0.11420 | 0.22458 | incomplete | 0.21548 | 0.30561 | Frozen |
| Eraw.vitb.s0 | 0.17290 | 5.96535 | 0.46181 | 0.65558 | 0.37312 | Frozen |
| Gshared.vitb.s0 | 0.21187 | 4.50922 | 0.45491 | 3.01120 | 0.21518 | Frozen |
| B.vitl.s0 | 0.10564 | 0.19339 | incomplete | 0.19927 | 0.23093 | Frozen |
| F.vitl.s0 | 0.12572 | 0.22060 | incomplete | 0.20405 | 0.20307 | Frozen |
| G.vitl.s0.lora | 0.09279 | 0.19779 | 0.37504 | 0.16190 | 0.13520 | Frozen |
| E.vitb.s1 | 0.10784 | 0.20782 | incomplete | 0.22100 | 0.32672 | Frozen |
| F.vitb.s1 | 0.20901 | 0.32022 | 0.43543 | 0.16993 | 0.39669 | Frozen |
| E.vitb.s2 | 7.37401 | 48.70476 | 0.51605 | 21.41987 | 3.82953 | Frozen |
| F.vitb.s2 | 0.09689 | 0.31125 | incomplete | 0.12208 | 0.19147 | Frozen |
| A.vitb | 0.09038 | 0.26095 | 0.43037 | 0.10914 | 0.14338 | Frozen |
| A.vitl | 0.07122 | 0.28274 | 0.43940 | 0.09484 | 0.09737 | Frozen |
| H.vitb.scalar_depth | 0.10783 | 0.29253 | 0.42985 | 0.11730 | 0.12603 | Frozen |
| H.vitb.affine_inverse_depth | 0.11420 | 0.21936 | 0.44987 | 0.15126 | 0.19828 | Frozen |
| H.vitl.scalar_depth | 0.07101 | 0.28165 | 0.43911 | 0.09461 | 0.09770 | Frozen |
| H.vitl.affine_inverse_depth | 0.09013 | 0.24270 | 0.44228 | 0.11084 | 0.13401 | Frozen |
| V4-A1 | 0.09438 | 0.22785 | 0.41633 | 0.19087 | 0.31264 | Frozen |
| main.vitb | 0.11420 | 0.22458 | incomplete | 0.21548 | 0.30561 | Frozen |
| main.vitl | 0.09279 | 0.19779 | 0.37504 | 0.16190 | 0.13520 | Frozen |
| moge3_vitl | 0.07133 | 0.27611 | 0.43115 | 0.08879 | 0.09506 | Frozen |
| moge3_vitg | 0.09006 | 0.27723 | 0.43540 | 0.08082 | 0.10955 | Frozen |
| E.vitl.s0 | 0.49795 | 0.27204 | 1.76475 | 0.35321 | 0.59131 | Retrospective |
| da3_metric_large | 0.08283 | 0.34386 | 0.58559 | 0.07304 | 0.13819 | Retrospective |
| unidepth_v2_vitl14 | 0.07124 | 0.15225 | 1.08671 | 0.07458 | 0.15664 | Retrospective |
| metric3d_v2_vit_large | 0.07656 | 0.09139 | 0.21991 | 0.12654 | 0.11717 | Retrospective |

## native/unknown

Raw AbsRel averaged over each domain. N/A indicates unsupported camera mode or calibration.

| Model | NYU | DIODE indoor | DIODE outdoor | iBims-1 | ETH3D | Scope |
|---|---:|---:|---:|---:|---:|---|
| G.vitb.s0 | 0.17593 | 0.21887 | 0.44763 | 0.17717 | 0.29535 | Frozen |
| G.vitl.s0 | 0.44484 | 0.42144 | 0.48049 | 0.42508 | 0.43471 | Frozen |
| B.vitb.s0 | 0.20775 | 0.23774 | 0.48618 | 0.21115 | 0.49766 | Frozen |
| C.vitb.s0 | 0.24715 | 0.23093 | 0.54862 | 0.20867 | 0.47363 | Frozen |
| D.vitb.s0 | 0.21793 | 0.27611 | 0.47631 | 0.26754 | 0.27924 | Frozen |
| E.vitb.s0 | 0.38421 | 0.45148 | 0.54559 | 0.44260 | incomplete | Frozen |
| F.vitb.s0 | 0.11451 | 0.26275 | 0.56286 | 0.18862 | 0.36164 | Frozen |
| Eraw.vitb.s0 | 0.16307 | 0.22718 | 0.45870 | 0.17086 | 0.37411 | Frozen |
| Gshared.vitb.s0 | 0.22849 | incomplete | 0.45987 | 0.28297 | 0.21679 | Frozen |
| B.vitl.s0 | 0.15468 | 0.50537 | 0.83399 | 0.31219 | 0.40661 | Frozen |
| F.vitl.s0 | 0.16554 | 0.53345 | 1.36081 | 0.36075 | 0.39527 | Frozen |
| G.vitl.s0.lora | 0.09166 | 0.17034 | 0.52711 | 0.14887 | 0.20362 | Frozen |
| E.vitb.s1 | 0.10354 | 0.20200 | 0.52833 | 0.16187 | 0.37993 | Frozen |
| F.vitb.s1 | 0.18948 | 0.20896 | 0.43369 | 0.16049 | 0.39459 | Frozen |
| E.vitb.s2 | 0.23345 | 0.28867 | 0.50367 | 0.26138 | 0.34409 | Frozen |
| F.vitb.s2 | 0.11924 | 4.39839 | 3.54015 | 0.21043 | 0.36157 | Frozen |
| A.vitb | 0.10989 | 0.18956 | 0.47894 | 0.14715 | 0.13858 | Frozen |
| A.vitl | 0.08336 | 0.23484 | 0.41503 | 0.12708 | 0.09878 | Frozen |
| H.vitb.scalar_depth | 0.13615 | 0.21126 | 0.45025 | 0.18016 | 0.12717 | Frozen |
| H.vitb.affine_inverse_depth | 0.10421 | 0.17590 | 0.44134 | 0.12847 | 0.19061 | Frozen |
| H.vitl.scalar_depth | 0.08291 | 0.23378 | 0.41533 | 0.12643 | 0.09861 | Frozen |
| H.vitl.affine_inverse_depth | 0.08661 | 0.20224 | 0.41387 | 0.11617 | 0.12296 | Frozen |
| V4-A1 | 0.08797 | 0.16965 | 0.47257 | 0.12805 | 0.29900 | Frozen |
| main.vitb | 0.11451 | 0.26275 | 0.56286 | 0.18862 | 0.36164 | Frozen |
| main.vitl | 0.09166 | 0.17034 | 0.52711 | 0.14887 | 0.20362 | Frozen |
| moge3_vitl | 0.08762 | 0.24126 | 0.41613 | 0.12992 | 0.09981 | Frozen |
| moge3_vitg | 0.09994 | 0.25778 | 0.43454 | 0.10556 | 0.13320 | Frozen |
| E.vitl.s0 | 2.24088 | incomplete | 2.11566 | incomplete | incomplete | Retrospective |
| da3_metric_large | N/A | N/A | N/A | N/A | N/A | Retrospective |
| unidepth_v2_vitl14 | 0.08334 | 0.16796 | 1.23194 | 0.08537 | 0.21522 | Retrospective |
| metric3d_v2_vit_large | N/A | N/A | N/A | N/A | N/A | Retrospective |

## native/known

Raw AbsRel averaged over each domain. N/A indicates unsupported camera mode or calibration.

| Model | NYU | DIODE indoor | DIODE outdoor | iBims-1 | ETH3D | Scope |
|---|---:|---:|---:|---:|---:|---|
| G.vitb.s0 | 0.17750 | 0.49840 | 0.44909 | 0.29532 | 0.29532 | Frozen |
| G.vitl.s0 | 1.08932 | 0.63367 | 0.47959 | 0.57497 | 0.43437 | Frozen |
| B.vitb.s0 | 0.22049 | 4.59910 | 0.48622 | 0.85286 | 0.49779 | Frozen |
| C.vitb.s0 | 0.24942 | 0.28557 | 0.55116 | 0.21090 | 0.47272 | Frozen |
| D.vitb.s0 | 2.22388 | 39.39748 | 0.47631 | 8.35183 | 0.49062 | Frozen |
| E.vitb.s0 | 36.76316 | 80.98501 | 0.54406 | 49.83135 | 8.48447 | Frozen |
| F.vitb.s0 | 0.11501 | 0.22385 | incomplete | 0.20974 | 0.30511 | Frozen |
| Eraw.vitb.s0 | 0.16354 | 5.87186 | 0.45929 | 0.62779 | 0.37262 | Frozen |
| Gshared.vitb.s0 | 0.24077 | 8.74655 | 0.45873 | 2.54887 | 0.21704 | Frozen |
| B.vitl.s0 | 0.08686 | 0.18631 | incomplete | 0.15431 | 0.22661 | Frozen |
| F.vitl.s0 | 0.10485 | 0.20832 | incomplete | 0.18098 | 0.20690 | Frozen |
| G.vitl.s0.lora | 0.08249 | 0.18647 | 0.37468 | 0.14598 | 0.13270 | Frozen |
| E.vitb.s1 | 0.11112 | 0.20784 | incomplete | 0.21578 | 0.32727 | Frozen |
| F.vitb.s1 | 0.19000 | 0.31879 | 0.43395 | 0.16130 | 0.39485 | Frozen |
| E.vitb.s2 | 9.11806 | 40.98760 | 0.50589 | 21.27012 | 4.20861 | Frozen |
| F.vitb.s2 | 0.09860 | 0.31203 | incomplete | 0.11792 | 0.19176 | Frozen |
| A.vitb | 0.09197 | 0.26066 | 0.43244 | 0.10837 | 0.14300 | Frozen |
| A.vitl | 0.07097 | 0.27435 | 0.43918 | 0.09408 | 0.09434 | Frozen |
| H.vitb.scalar_depth | 0.10919 | 0.29217 | 0.43216 | 0.11684 | 0.12592 | Frozen |
| H.vitb.affine_inverse_depth | 0.11530 | 0.21960 | 0.45283 | 0.14960 | 0.19813 | Frozen |
| H.vitl.scalar_depth | 0.07084 | 0.27323 | 0.43887 | 0.09395 | 0.09462 | Frozen |
| H.vitl.affine_inverse_depth | 0.09176 | 0.23344 | 0.44407 | 0.11375 | 0.13446 | Frozen |
| V4-A1 | 0.09596 | 0.23025 | 0.41685 | 0.18517 | 0.30979 | Frozen |
| main.vitb | 0.11501 | 0.22385 | incomplete | 0.20974 | 0.30511 | Frozen |
| main.vitl | 0.08249 | 0.18647 | 0.37468 | 0.14598 | 0.13270 | Frozen |
| moge3_vitl | 0.07185 | 0.27081 | 0.43099 | 0.09063 | 0.09408 | Frozen |
| moge3_vitg | 0.08481 | 0.27293 | 0.43324 | 0.07948 | 0.11400 | Frozen |
| E.vitl.s0 | 0.53395 | 0.26140 | 1.82233 | 0.33760 | 0.55317 | Retrospective |
| da3_metric_large | 0.08280 | 0.32536 | 0.59288 | 0.07297 | 0.12412 | Retrospective |
| unidepth_v2_vitl14 | 0.07288 | 0.15883 | 1.10628 | 0.07426 | 0.15399 | Retrospective |
| metric3d_v2_vit_large | 0.07557 | 0.08547 | 0.21076 | 0.12855 | 0.11525 | Retrospective |


## Campaign accounting

The scheduler ran for 47.01 wall-clock hours and recorded 35.73 worker GPU-hours. Logged training totals include 59,720 optimizer updates and 477,760 training image draws after subtracting inherited continuation exposure.

## Evidence files

- accuracy.csv contains every evaluated model, camera mode, resolution, metric, and coverage count.
- paired_comparisons.csv contains raw and median-aligned contrasts and reasons for unavailable comparisons.
- image_failures.csv identifies source images, original failures, retry exceptions, and invalid pixel counts.
- training_and_selection.json and training_curves.csv contain optimizer, validation, and checkpoint evidence.
