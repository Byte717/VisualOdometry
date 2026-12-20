# Experimental independence audit (session 3, 2026-12-19)

Scope: every evaluation dataset proposed in EXPERIMENTAL_PROTOCOL.md / STAGED_PILOT.md, audited against the **published training sources** of the checkpoints that are inherited or compared. No new literature search was run; the sources are the project's own records (DATA_METHODOLOGY.md §4, MoGe-2 Table A.1 as verified in session 1, E020/FOUNDATION_MODEL_COMPARISON.md). Evidence grades: **[P]** published source read by this project, **[K]** recalled / project record, not re-verified, **[?]** unknown.

## 1. Four distinct levels of "unseen"
| Level | Meaning | What proves it | What does *not* prove it |
|---|---|---|---|
| **Unseen images** | the exact files were not in the training set | per-frame training lists (not published for any checkpoint audited) | a different frame of the same dataset |
| **Unseen scenes** | no training image shows the same physical/synthetic scene, room, drive or log | scene-level lists, or a dataset that is not in the training list at all | frames from the same dataset with a different file name |
| **Unseen cameras** | no training image came from the same sensor model/optics | camera metadata of every training source | a different dataset recorded with the same sensor type (not auditable from the lists) |
| **Unseen dataset family** | the dataset (and its collection protocol) is not in the training list | the published dataset list | absence of a clone/derivative (e.g. Virtual KITTI 2 → KITTI) |

**Rule used in this project:** "zero-shot" is claimed only for *dataset family unseen* **and** no documented clone/derivative, and only for the checkpoint whose list was read. Image-, scene- and camera-level independence cannot be established for any inherited checkpoint, because no checkpoint publishes frame lists; for those levels the honest statement is "not shown".

## 2. Training sources of the inherited / compared checkpoints
| Checkpoint | Published training sources relevant here | Grade |
|---|---|---|
| **MoGe-2** (ViT-B/L, the base of every pilot arm) | 24 datasets (Table A.1): Hypersim, TartanAir, IRS, ARKitScenes, Taskonomy, Argoverse 2, Waymo, ScanNet++, BlendedMVS, MegaDepth, ObjaverseV1, Structured3D, MidAir, ApolloSynthetic, GTA-SfM, UrbanSyn, Synscapes, UnrealStereo4K, KenBurns, MatrixCity, MVS-Synth, Synthia, EDEN, A2D2. No NYU, KITTI, DIODE, ETH3D, iBims, HAMMER, DDAD, Sintel, Spring, GSO, SUN RGB-D, TUM, nuScenes. | [P] |
| FoundationGeo | MoGe-family mixture + Argoverse 2 (1.5 M frames), ARKitScenes (441 k), focal-diverse renders | [K] |
| MetricAnything | ≈ 20 M pseudo-labelled frames; ARKitScenes, SUN RGB-D among the sources | [K] (SUN RGB-D inclusion recorded in the project's earlier review) |
| DA3-Metric | Taskonomy, DDAD, Argoverse, Waymo, ScanNet++, ARKitScenes, DIML-outdoor, Cityscapes … | [K] |
| UniDepthV2 | large multi-dataset mixture incl. driving sets; exact list not re-read | [?] |
| Metric3D v2 | large driving/indoor mixture | [?] |

## 3. Proposed evaluation data vs each checkpoint
Legend: **F** dataset family unseen (list read) · **f** family unseen only if the recorded list is complete · **S** seen family · **?** unknown. Image/scene/camera levels are "not shown" for all rows unless stated.

| Evaluation data | MoGe-2 (the pilot's base) | FoundationGeo | MetricAnything | DA3-Metric | Status for the pilot |
|---|---|---|---|---|---|
| SUN RGB-D, non-NYU sensors (kv1/kv2/RealSense/Xtion) | **F** [P] | f | **S** (SUN RGB-D listed) | ? | development family (V6 train/dev buckets only) — usable to **rank pilot arms against each other**, because every arm shares MoGe-2 initialisation. Not "zero-shot" for MetricAnything. |
| TUM RGB-D (V6 train/dev buckets) | **F** [P] | f | ? | ? | development family; small (underpowered; cannot pass/fail a gate alone) |
| nuScenes val keyframes | **F** [P] (not in Table A.1) | f | ? | ? | development family. Near-domain to Argoverse 2/Waymo (driving), so "unseen family" ≠ "unseen domain". |
| NYU Depth v2 | **F** [P] | f | ? | ? | exposed to this project (diagnostic only) |
| KITTI | **F** [P] | f | ? | ? | exposed to this project; a Virtual KITTI 2 clone of KITTI drives entered the historical V4 A1 training (DepthModelMax_Research/README.md), so KITTI is doubly non-independent for those models; VKITTI2 stays excluded |
| ETH3D | **F** [P] | f | ? | ? | exposed; **nine images in V6-locked scenes (delivery_area, terrace, pipes) stay excluded** (manifests/LOCKED_PARTITION_DISCLOSURE.md); 191 usable |
| iBims-1, HAMMER, DIODE, Sintel, Spring, GSO | **F** [P] | f | ? | ? | exposed to this project |
| DDAD | **F** [P] | f | ? | **S** (trained on DDAD) | not zero-shot for DA3-Metric |
| ARKitScenes / Argoverse 2 (V6 LOFO families, locked visits/logs) | **S** [P] | **S** | **S** | **S** | never an "unseen" family for any model; V6-locked visits/logs stay excluded from pilot training by id |

## 4. Consequences for the pilot design
1. **Training/fine-tuning data are seen by the base.** The six pilot datasets (Hypersim, TartanAir, IRS, ARKitScenes, Taskonomy, Argoverse 2) are inside MoGe-2's own mixture. The fine-tuned arms therefore see (a) possibly the *same images* (unknown) and (b) certainly the *same scenes/families*. A gain after fine-tuning is **not** evidence of domain adaptation, and a held-in loss decrease says nothing about generalisation. The pilot's comparisons are *paired between arms* on dev families; absolute numbers are not comparable with the published MoGe-2.
2. **Development families are "unseen family" only for MoGe-2.** They must not be described as zero-shot for MetricAnything or DA3. The pilot never ranks other checkpoints on them.
3. **Image-, scene- and camera-level independence between our fine-tuning split and the base's training set cannot be shown.** The scene-grouped train/dev/held indices (training/moge_format.py) guarantee independence **within our own splits** only.
4. **Camera independence (relevant to the zoom-consistency hypothesis):** MoGe-2's mixture contains diverse FOV augmentation by design, so "camera-augmented" is not "camera-unseen". Unseen-camera claims require camera metadata per dataset; none has been audited.
5. **Standard benchmarks (NYU, KITTI, ETH3D, iBims-1, HAMMER, DIODE, …)** are exposed to this project (AGENTS.md §10). They may gate (veto) but not rank, and they carry no generalisation claim.
6. **Clone/derivative rule:** Virtual KITTI 2 is excluded (KITTI clone). New mappings found while preparing real data are recorded here: *none found this session* (only Hypersim and TartanAir were opened; no overlap with an evaluation set is documented for either).

## 5. What a clean final test would need (unchanged, still not satisfied)
A pre-registered cohort whose dataset family is absent from **every** compared checkpoint's published list, with scene-group ids and a frozen protocol, chosen before any pilot result is seen. Candidates recorded earlier (DIML indoor, Cityscapes/DrivingStereo, ScanNet v1 test scenes) each still need checking against every list above — DA3-Metric lists Cityscapes and DIML-outdoor, so those two are **excluded for DA3-based comparisons**.
