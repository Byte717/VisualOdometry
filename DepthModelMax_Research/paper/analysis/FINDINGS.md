# A1 and V5 research findings

## A1 improved its own initialization on several measured datasets

All model changes below are relative AbsRel changes on paired, common-input, unknown-camera records. A negative value favors A1. V4 and original V5 cache variants remain distinct in the numerical tables.

| Benchmark | A1 | MoGe-2 ViT-B | Relative change | 95% paired interval |
|---|---:|---:|---:|---:|
| KITTI, 652 images | 0.09807 | 0.14578 | −32.7% | −36.2% to −28.8% |
| KITTI, excluding both mapped clone drives, 604 images | 0.09674 | 0.14373 | −32.7% | −36.3% to −28.5% |
| NYU Depth V2, V4 official | 0.08797 | 0.10989 | −20.0% | −23.1% to −16.4% |
| DIODE indoor, V4 official | 0.16965 | 0.18956 | −10.5% | −18.0% to −5.6% |
| DIODE outdoor, V4 official | 0.47257 | 0.47894 | −1.3% | −10.5% to +2.8% |
| iBims-1 | 0.12781 | 0.14964 | −14.6% | −29.8% to +2.3% |
| ETH3D | 0.29427 | 0.13680 | +115.1% | +74.5% to +180.5% |
| HAMMER | 0.19128 | 0.20478 | −6.6% | −31.3% to +17.9% |
| DDAD | 0.19730 | 0.18661 | +5.7% | Unavailable at the scene level |

DDAD has complete point measurements. The archived scene assignments do not supply multiple independent clusters for a scene-resampled interval. The iBims-1 interval is conditional on the available image grouping. The KITTI interval resamples 28 drives and preserves their image counts in the score. On GSO, both A1 and its initialization scored approximately 0.01897 scale-aligned AbsRel. The GSO archive lacks a metric-depth unit in the publisher’s protocol. [Publisher benchmark configuration](https://raw.githubusercontent.com/microsoft/MoGe/74fbce054ebed49800de42d0ad0e83495065719a/configs/eval/moge2.json)

A1 freezes the backbone and applies a bounded, learned per-image log-scale correction. It updated 106,127 calibration parameters and selected step 750 from a 1,250-step run that consumed 0.276 training-worker GPU-hours. On KITTI, aligned AbsRel was 0.05654643 for both A1 and the initialization to the shown precision. This isolates the useful effect to metric calibration at the reported shape metric. With KITTI intrinsics supplied, A1 reduced raw AbsRel by 16.7% versus the corresponding ViT-B condition, with a paired 95% interval of 7.0% to 26.2% lower. The adverse ETH3D result is evidence that the same type of calibration can transfer poorly across domains.

### Training exposure and KITTI sensitivity

The exact RGB audit found no matching saved A1 training images in the decoded or 384×512-resized KITTI, GSO, HAMMER or DDAD archive comparisons. The original V4 split audit also recorded zero exact train/test matches on its official NYU and DIODE splits. These checks cover the declared transforms and do not establish source-scene or pretrained-data independence.

The publisher describes Virtual KITTI 2 as synthetic clones of KITTI tracking sequences. A public raw-drive mapping links A1’s training Scene01 to `2011_09_26_drive_0009`, represented by 24 test images. A1 had 900 synthetic training rows from Scene01. The full archive also includes 24 images from `2011_10_03_drive_0047`, the mapped source of Scene20, which was outside A1’s training rows. Excluding the confirmed training-linked drive gives **32.5% lower** error versus ViT-B on 628 images. Excluding both mapped drives gives **32.7% lower** error on 604 images. These are retrospective provenance-based sensitivity analyses over the frozen predictions. Upstream pretraining coverage and other near-duplicate scene relationships remain unknown. [Virtual KITTI 2 publisher](https://europe.naverlabs.com/research/publications/virtual-kitti-2/) · [Raw-drive mapping, Table 3.1](https://escholarship.org/content/qt9n6212hv/qt9n6212hv_noSplash_ef457553175ee22b6870421645e9798e.pdf?t=rytc7d)

### Frontier competitiveness and cost

In the same KITTI unknown-camera evaluation, A1 scored 0.09807 and UniDepthV2 ViT-L scored 0.09768. The paired relative gap was +0.4% with a wide interval from −16.1% to +20.9%, so these data support similar point accuracy and leave equivalence unresolved. A1 was 17.5% lower in raw error than MoGe-3 ViT-L and 15.8% lower than MoGe-3 ViT-G on this KITTI protocol. Both MoGe-3 models had better KITTI scale-aligned scores and better GSO aligned scores than A1.

The follow-up profiled A1 at 42.53 ms and 23.48 images/s, with 104.85M parameters and 1.13 GiB peak allocated VRAM. UniDepthV2 measured 62.80 ms on the same physical card and the same presented 384×512 input. Its effective internal grid was 532×700 versus A1’s 518×686. The older unified V5 profile gives a strict same-card, same-presented-grid, same-recorded-internal-grid comparison at unknown camera. A1 was 42.15 ms, ViT-B was 42.40 ms, pretrained ViT-L was 66.51 ms, MoGe-3 ViT-L was 275.07 ms and MoGe-3 ViT-G was 582.92 ms. A1’s added calibration has negligible measured cost relative to its own backbone. DA3 Metric Large and Metric3D v2 require intrinsics under these adapters and belong in the separate known-camera comparison.

## What the V5 follow-up established

The adaptation follow-up used 78.47 training-worker GPU-hours and 80.36 total GPU-hours. Its decoder updated 12,949,924 pretrained weights, selected step 128 and reduced the shared confirmation score by 4.39% versus pretrained ViT-L. The Virtual KITTI 2 confirmation improved by 4.19%, but represented only two synthetic scene groups. On 652 real KITTI images, the decoder increased raw AbsRel by 30.5% versus pretraining and 16.3% versus calibration alone. The paired intervals were +25.4% to +35.7% and +13.9% to +18.7%. The decoder’s KITTI regression remained +30.3% after removing both mapped clone drives. Scale-aligned AbsRel changed by about +0.02% on KITTI and −0.02% on GSO, both with intervals spanning zero.

**Measured failure mechanism.** The KITTI median predicted-to-reference scale ratio went from 0.908 for pretrained ViT-L to 0.887 for calibration alone and 0.864 for decoder adaptation. The pretrained model already underestimated scale. Both adaptation stages deepened that underestimation while leaving measured relative geometry nearly unchanged. The frozen decoder therefore provided no held-out metric gain beyond calibration on this test. The earlier original V5 experiment also recorded substantial negative results, including a 58.2% reserved raw-error regression for its chosen trained model relative to its own ViT-L on iBims-1 and ETH3D. All original unsuccessful arms and image failures remain in the consolidated tables.

**Plausible explanation, with attribution unresolved.** The full-window objective fitted metric scale using NYU and DIODE, while Virtual KITTI 2 and Hypersim were development or confirmation checks rather than supervision. The cohorts and masks differ from held-out real driving. The scale/shape anchor, conservative decoder rates and short selected exposure are consistent with limited shape drift. They cannot by themselves establish a causal explanation. Repeated confirmation reuse across 531 completed candidate windows can also overstate development generalization. A1 and V5 used different capacities, training mixtures, objectives and selection regimes, so this cross-study comparison cannot isolate architecture, optimization or supervision as the cause. A controlled equal-exposure replication on real outdoor development data is needed for causal attribution.

## Claim to take forward

An inexpensive learned image-level calibrator can improve absolute metric depth on some domains while preserving its pretrained backbone’s relative geometry. Under the measured KITTI protocol, A1 combines competitive raw error with lower latency than the compared large models. It can fail sharply under domain shift, and neither overall state of the art nor broad out-of-domain accuracy is supported. The documented negative results show why metric scale and scale-aligned geometry must be audited separately and why real outdoor development data matters.
