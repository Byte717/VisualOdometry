# X13: what is allowed and what is already known

2026-12-23, 21:20 EST. Reading only: licence texts, model cards, paper pages, stored records. Nothing trained, no weights or photos fetched, no licence accepted. This is a careful reading, not legal advice.

**How licences are written here.** `code style` is the exact value the makers put in the licence field of the card, repository or data record. Sentences are put in our own words, with the link to check.

## Short answer

1. **Training the student for research is allowed for all four teachers**, as long as the use is non-commercial. No teacher's terms forbid training another model on its output.
2. **For publishing the student's weights there is one careful way:** under `CC BY-NC-SA 4.0`, with credit to all makers. UniDepthV2 brings the non-commercial part, UniK3D (strict reading) and any MoGe-2 start the share-alike part. Any other release, or any commercial use, needs the makers or a lawyer first. Every release needs the owner's decision anyway (D9).
3. **Leave M3ED out, and Hypersim if C1's photos are reused.** Read strictly, their share-alike terms (`CC BY-SA`) and UniK3D's (`CC BY-NC-SA`) cannot both be met by one released model.
4. **Do not start from DINOv3 or EUPE weights** without the owner: their terms count use as acceptance.
5. **A freer second path exists:** only MetricAnything and FoundationGeo as teachers, an Apache start, and MIT, BSD, Apache and CC0 photos. Stored results say that pair keeps about half of the ensemble's gain (section 4).
6. **Copying several depth models into one is not new.** We found no paper that does it for metric depth from one photo into a small model. The gain to expect is speed, not accuracy.

## 1. The four teachers and the baseline

"NC" means non-commercial. The Creative Commons text defines it as "not primarily intended for or directed towards commercial advantage or monetary compensation" ([legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en)). University research fits; a product does not.

| Model | Licence given by the makers | Train a student on its output? | Publish that student's weights? | Open point |
|---|---|---|---|---|
| MetricAnything, student point map | `apache-2.0` on the [weight card](https://huggingface.co/yjh001/metricanything_student_pointmap) and in the [repository](https://github.com/metric-anything/metric-anything/blob/main/LICENSE) | Yes | Yes by its own tag, notices kept | The card says it is fine-tuned from MoGe-2 ViT-L. At its upload (2026-01-31) MoGe-2 was tagged `mit`, so the tag is consistent. Our report (`reports/FINAL_REPORT.md`, licence table) treats it as non-commercial until clarified; the dates answer most of that. **Ask the makers** before a free release |
| FoundationGeo 1.1 | `mit` on the [weight card](https://huggingface.co/mxliu-hku/FoundationGeo-1.1); README also MIT ([repository](https://github.com/mx-liu6/FoundationGeo)) | Yes | Yes by its own tag | It starts from DINOv3 ([paper](https://arxiv.org/html/2607.11588)). [Meta's agreement](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) follows distributed derivative works, and the card does not mention it. The agreement has no clause against training on outputs. **Ask the makers** |
| UniDepthV2 L | `CC BY-NC 4.0` in the [repository](https://github.com/lpiccinelli-eth/UniDepth/blob/main/LICENSE); the [weight card](https://huggingface.co/lpiccinelli/unidepth-v2-vitl14) names none | Yes, NC only | NC only, with credit | Does the repository licence cover the weights, and is a student on its output an adaptation? **Ask the makers** |
| UniK3D L | **Two answers:** the [README](https://github.com/lpiccinelli-eth/UniK3D#license) says BY-NC 4.0, the [LICENSE file](https://github.com/lpiccinelli-eth/UniK3D/blob/main/LICENSE) is BY-NC-SA 4.0; the weight card names none | Yes, NC only | NC only; on the strict reading only as BY-NC-SA | **Ask the makers** which one holds. Until then take the stricter |
| MoGe-2 ViT-L (baseline, not copied) | `cc-by-nc-sa-4.0` since 2026-12-11 ([card](https://huggingface.co/microsoft/moge-2-vitl)); before that `mit` | Comparing is fine | Not affected if it is only compared | See below |

**MoGe-2 changed its licence twelve days ago.** The old weight pages carried `mit` from 2025-06-10 to 2026-12-11 (commit history of [vitl](https://huggingface.co/Ruicheng/moge-2-vitl/commits/main), [vitb-normal](https://huggingface.co/Ruicheng/moge-2-vitb-normal/commits/main), [vits-normal](https://huggingface.co/Ruicheng/moge-2-vits-normal/commits/main)). A developer asked whether older copies stay MIT. The team answered on 2026-12-14 that non-commercial training data made the change necessary, and that it cannot comment on older copies ([issue 183](https://github.com/microsoft/MoGe/issues/183)). So:
- Treat every MoGe-2 start as BY-NC-SA. Do not fetch an old revision to get round the change.
- The same reason may one day reach MetricAnything, which was tuned from MoGe-2.

**What Creative Commons itself says about training** ([primer](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/)): the terms bind only where copyright permission is needed; NC then covers every step, up to sharing the trained model; share-alike applies once something based on the work is shared. It speaks about training **data**. Whether a model's output carries the licence of its weights is not settled in any text we opened. **That is the question for a lawyer**, and only if the release is not BY-NC-SA.

## 2. Start weights for the student

| Start | Size | Licence | Usable now? |
|---|---|---|---|
| [DINOv2 S, B](https://huggingface.co/facebook/dinov2-small) | ViT-S, ViT-B, no depth head | `apache-2.0`, open | Yes, freest. Depth head must be learned from zero |
| [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small), also its [indoor](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small) and [driving](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small) metric versions | 24.8M | `apache-2.0`, open | Yes. Base, Large and Giant are BY-NC 4.0 ([README](https://github.com/DepthAnything/Depth-Anything-V2#license)) |
| [DA3 Small](https://huggingface.co/depth-anything/DA3-SMALL), [Base](https://huggingface.co/depth-anything/DA3-BASE) | 80M, 120M | `apache-2.0`, open | Yes. No metric depth in these two; the metric one is Large (350M, `apache-2.0`) |
| [MoGe-2 S](https://huggingface.co/microsoft/moge-2-vits-normal), [B](https://huggingface.co/microsoft/moge-2-vitb-normal) | 35M, 104M | `cc-by-nc-sa-4.0` | Yes for research. **The student is then an adapted work: release only as BY-NC-SA.** Best fit in content: metres, point map and lens are already there |
| UniDepthV2 S, UniK3D S | 34M (UniDepthV2 S) | as their large versions | Research only, same open points |
| [DINOv3 S, B](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) | ViT-S, ViT-B | own agreement, access granted by hand | **No, needs the owner.** Use counts as acceptance; derived weights must be passed on under the same agreement |
| [EUPE S, B](https://huggingface.co/facebook/EUPE-ViT-S) | ViT-S, ViT-B | [`fair-noncommercial-research-license`](https://huggingface.co/facebook/fair-noncommercial-research-license/blob/main/LICENSE) | **No, needs the owner.** Use counts as acceptance; weights and their outputs only for non-commercial research; derived weights stay under the same agreement |

## 3. Photos without labels

| Set | Licence at the source | Train? | Release the student? | Remark |
|---|---|---|---|---|
| OctoSense | `mit` ([card](https://huggingface.co/datasets/anthonytec2/OctoSense)) | Yes | Yes | Driving. 20 recordings stay out (New York, Jersey City, no position) |
| ORAD-3D | Apache 2.0, stated in the [README](https://github.com/chaytonmin/ORAD-3D-Dataset-For-Off-Road-Autonomous-Driving#license) for code and data; GitHub shows no licence file | Yes | Yes | Off-road driving, about 9 days in China |
| Infinigen2 Flying Indoors | `bsd-3-clause` ([card](https://huggingface.co/datasets/infinigen/infinigen2-flying-indoors)) | Yes | Yes | Rendered rooms |
| GND | `CC0 1.0` ([record](https://dataverse.orc.gmu.edu/dataset.xhtml?persistentId=doi:10.13021/orc2020/JUIW5F)) | Yes | Yes | 9 campuses, photos 640 px wide. The missing calibration does not matter for unlabelled use |
| PBR-Rooms | `cc-by-nc-4.0` ([card](https://huggingface.co/datasets/pbr-rooms-benchmark/PBR-Rooms)) | Yes, NC only | NC only; fits a BY-NC-SA student | Rendered rooms made with the Infinigen pipeline, so little new beside Infinigen2 |
| M3ED | `CC BY-SA 4.0` ([site](https://m3ed.io/#license)) | Yes | **Conflict** with BY-NC-SA on the strict reading | About 15 places, city shared with OctoSense: leave out |
| Open Images V7 (named in one draft, not on our list) | Photos **listed** as CC BY 2.0; Google gives no warranty and asks users to check each photo ([page](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)) | Yes | Yes, with credit; per-photo doubt stays | Everyday photos, the only real rooms in this table. Download needs the owner's yes |

**C1's training photos, which two drafts reuse** (from `experiments/R4_final/PROTOCOL.md` and the report's licence table; only Hypersim and ARKitScenes opened again today): MetricScenes `CC BY 4.0`, PanoInfinigen `BSD-3`, TartanAir V2 `BSD-3` / `CC BY 4.0`, CARLA set `CC BY 4.0`: free with credit. Argoverse 2 `CC BY-NC-SA 4.0` and ARKitScenes (Apple's own terms, accepted earlier by the owner; the main grant is non-commercial): fit path A only. Hypersim `CC BY-SA 3.0`: same conflict as M3ED on the strict reading. The field does not treat it as one: MoGe-2 trained on Hypersim by our notes and is released as BY-NC-SA.

**The gap is content, not licence.** The six listed sets are roads, campuses and rendered rooms; real homes and offices are missing. Section 5 shows why that matters. Real rooms could come from ARKitScenes and MetricScenes (path A) or Open Images.

## 4. The two paths

| | Path A: all four teachers | Path B: free teachers only |
|---|---|---|
| Teachers | the frozen ensemble | MetricAnything + FoundationGeo |
| Start | MoGe-2 S or B, or an Apache start | DINOv2 or Depth Anything V2 Small |
| Photos | all but M3ED | OctoSense, ORAD-3D, Infinigen2, GND |
| Release | BY-NC-SA 4.0 only | MIT or Apache, once the makers of both teachers have answered (section 7) |
| Raw metric error \|ln(pred/truth)\| of the teacher average, no camera, 7 exposed sets (`experiments/X6_claim1/LINES_RESULT.md`, point 6) | .099 [.085, .113] | .105 [.093, .117] |

MetricAnything alone is .112 [.097, .129] there. Share kept by the pair: (.112 - .105) / (.112 - .099) = .007 / .013 = 54%. This is a description of exposed photos with overlapping intervals, not a test. Path A is what the owner asked for; path B is the fallback if a free release matters.

**What stands behind both:** on data that was fresh then, the ensemble's lead over the best single model (UniK3D) was 8.1% [-8.2, 21.1], not established (`experiments/R2/GATE1_RESULT.md`). A copy cannot be expected to lead by more.

## 5. Published work on copying one or several depth models

All numbers are the authors' own. "Aligned" means scale (and shift) are fitted to the truth before scoring, so size errors are invisible.

| Work | Teachers to student | Result | Caution |
|---|---|---|---|
| [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) (2015, speech) | 10 averaged models to 1 of the same size | Accuracy 58.9% alone, 61.1% ensemble, 60.8% copy: (60.8 - 58.9) / (61.1 - 58.9) = **86% of the gain kept** | Not depth; student not smaller |
| [Distill Any Depth](https://arxiv.org/html/2502.19204v2) (2025), table 4 | 2 unlike teachers to ViT-L; 200,000 photos, 20,000 steps, batch 8, one V100 | ETH3D / DIODE error: labels **averaged .228 / .371**, one teacher **picked at random per sample (7:3) .054 / .258**, teachers alone .131 / .262 and .096 / .226 | Relative depth, aligned. Not a small student. The .131 teacher scores .051 on the same set in the ZipDepth paper, so "beats its teachers" depends on the alignment |
| [Monitored Distillation](https://arxiv.org/abs/2203.16034) (ECCV 2022), table 1 | 3 to 4 teachers to 5.3M | Mean error in mm, four supervised teachers: **mean 34.0, median 34.6, random pick 35.2**; three the paper calls unsupervised: mean 42.0, median 43.9, **random pick 39.4**. Choosing per pixel by a check on measured data: 30.9 and 36.4 | Metric, but sparse measured depth is an input |
| [MetricAnything](https://arxiv.org/html/2601.22054v2) (ECCV 2026), table 5 | 1 teacher to MoGe-2 ViT-L; 10,000 steps on 80 H200 | Metric error over four sets **14.9% to 9.8%**, no camera | The teacher saw measured depth, ours see only the photo. ETH3D got slightly worse (10.4 to 10.8) |
| [Depth Anything V2](https://arxiv.org/html/2406.09414v2) (2024), tables 2 and 11 | 1 ViT-G to ViT-S, 62M photos | Small against giant: NYUv2 .053 / .044, KITTI .078 / .075, ETH3D .142 / .132, DIODE .073 / .065: **4 to 21% worse**. Same steps on one photo set instead of eight: NYUv2 .073 instead of .054 | Aligned |
| [ZipDepth](https://arxiv.org/html/2607.08771) (2026), tables 2 and 4 | 1 ViT-L to 6.1M; 14.1M photos; 2 RTX 3090 for 3 days = 144 GPU hours | Student / teacher: NYUv2 8.4 / 5.1%, KITTI 12.3 / 7.7%, ETH3D 10.0 / 5.1%. From 0.1M to 14.1M photos: NYUv2 12.2 to 8.4, **KITTI 12.1 to 12.3 (no gain)** | Aligned |
| [EUPE](https://arxiv.org/html/2603.22387) (2026), table 2 | 3 image encoders to ViT-B | Depth error on NYUv2: straight from three teachers .616, through one large go-between model .557, with several photo sizes .391 | Copies inner features, not depth maps |
| [DUNE](https://arxiv.org/html/2503.14405v2) (CVPR 2025), table 3 | 3 ViT-L to ViT-B | Depth error on NYUv2 .377 (.358 at higher resolution); its DINOv2 ViT-L teacher .384 | Features again; a depth head is trained afterwards |

**What a small model costs without any copying** ([UniDepthV2](https://arxiv.org/html/2502.20110), tables 1, 2, 8): Small against Large, metric error SUN RGB-D 10.5 / 6.8%, iBims-1 13.5 / 7.8%, DDAD 16.4 / 13.8%, ETH3D 113.2 / 16.6%. Time 23.0 / 65.4 ms, so 2.8 times faster; memory .66 / 3.47 GiB.

**Not found:** a paper that copies several *metric* models into one small single-photo model. Five searches, 2026-12-23; not finding is no proof. Our own ledger already lists multi-teacher copying as known (`NOVELTY_LEDGER.md`).

## 6. What this means for the plan

1. **Copy the log mean, and put "one random teacher per photo" beside it as a cheap control arm.** The mean is what was measured here (16.5% [5.2, 27.6] less size error than MetricAnything, Gate 1). The literature is split: the strong warning against averaging comes from relative depth and two unlike teachers; in metric depth the mean was 3% ahead of random picking with one set of teachers and 6% behind with another.
2. **The two rules aim at different numbers.** Teachers say 2.0, 2.2, 2.6 and 4.0 m. The log mean is 2.60 m. With an absolute loss, random picking aims anywhere between the two middle values, 2.2 to 2.6 m.
3. **More road photos will probably not help; more kinds of places may.** ZipDepth: 140 times more photos did nothing on driving and cut the error in rooms (NYUv2) by 31%. Depth Anything V2: eight photo sets instead of one, at the same number of steps, cut the error by 26% on NYUv2 and 6% on KITTI, not on ETH3D or DIODE. Our list is weakest in real rooms.
4. **Expect a smaller share than 86%.** That number is for a copy as large as one member. A small student loses on top.
5. **Teacher answers are not truth.** The one strong metric result in the table had measured depth behind its labels. Ours has not, so C1's failure (size learned at its own places: slope .48 at home, .11 elsewhere) is the nearest warning, though a copy needs no laser and can use many more places.
6. **Earlier ruling:** a "consensus student" was dropped before training when Gate 2 failed (D10). `context/driver/R2_directive.md` had already said that a copy is compression and cannot beat the ensemble on principle. The present plan is different only because its goal is speed.

## 7. Whom to ask, and when

| Question | To whom | Needed before |
|---|---|---|
| BY-NC or BY-NC-SA? Is a student on the outputs an adaptation? | UniK3D and UniDepthV2 makers (same group) | releasing weights; not before training |
| Does Meta's DINOv3 agreement travel with the weights? | FoundationGeo makers | any release, also of path B |
| Does Apache 2.0 stand after MoGe-2's change? | MetricAnything makers | a free release (path B) |
| May a MoGe-2 start taken before 2026-12-11 count as MIT? | a lawyer; the makers declined | only for a release that is not BY-NC-SA |
| Do outputs carry the licence of the weights? | a lawyer | only for a release that is not BY-NC-SA, or commercial use |
| Accept DINOv3 or EUPE terms; download Open Images | the owner | using them |

Sending such questions is the owner's decision; none was sent.

## 8. Not checked

- The licences of the photos behind the teachers' own training.
- Argoverse 2, MetricScenes, PanoInfinigen, TartanAir V2 and the CARLA set: licences taken from our own records.
- The UniK3D S size.
- Page readings are of 2026-12-23; a licence can change again, as MoGe-2 shows. Save the pages on the day training starts.
