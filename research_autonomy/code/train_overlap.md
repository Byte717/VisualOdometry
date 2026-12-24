# Overlap of the seven training families with the scoring sets and with other models' training sets

Written 2026-12-23. "Listed" means named in the paper's own list of training data, read in the arXiv HTML. "Not listed" is not "unseen". "Not verified" means I found no text that settles it. No image comparison was run between any two sets.

## Read this first
1. **Only two of the seven families are wholly new to MoGe-2: PanoInfinigen and CARLA.** ARKitScenes, Argoverse 2, Hypersim and TartanAir (V1) are in its training table.
2. **MetricScenes is only partly new.** Its AerialMegaDepth part is real MegaDepth photos under MegaDepth's scene numbers (134 of 2,215 folders, but 50,148 of 109,508 frames). MoGe-2, UniDepthV2 and UniK3D trained on MegaDepth. MoGe-2 used it without metric scale, so the scale labels are new and the pictures are not. This touches configuration (c), which treats MetricScenes as released after MoGe-2.
3. **DDAD is a listed training source of MetricAnything**, and so is Virtual KITTI, a synthetic copy of KITTI drives. MetricAnything is one of the four ensemble members, so the ensemble's error on DDAD is not a held-out error, and on KITTI it is doubtful.
4. **Argoverse 2 and DDAD share Detroit and the San Francisco Bay Area.** Whether they share streets is not verified.
5. No training family contains images of a scoring set, as far as the papers say.

## Training families against the five models
| Family | MoGe-2 [1] | MetricAnything [2] | FoundationGeo [3] | UniDepthV2 [4] | UniK3D [5] |
|---|---|---|---|---|---|
| ARKitScenes | listed, 449K frames | listed | listed, 441K | listed | listed, 1.75M |
| Argoverse 2 | listed, 1.1M | listed | listed, 1.5M | listed | listed, 403K |
| MetricScenes: AerialMegaDepth part | MegaDepth listed, 92K, not metric | not listed | not listed | MegaDepth listed | MegaDepth listed, 273K |
| MetricScenes: MegaScenes and Stereo4D parts | not listed | not listed | not listed | not listed | not listed |
| PanoInfinigen (repository created 2026-02) | not listed | not listed | not listed | not listed | not listed |
| Hypersim | listed, 75K | listed | listed, 64K | not listed | not listed |
| TartanAir V1 (we use V2) | listed, 306K | listed | listed, 259K | listed | listed, 306K |
| CARLA varying cameras | not listed | not listed | not listed | not listed | not listed |

- MetricAnything gives citations, not a table, so its frame counts are unknown. Its point-map student, the one we run, starts from MoGe-2's weights, so **it inherits everything in the MoGe-2 column**.
- TartanAir V2 against V1: 16 of the 18 environment names in the V1 download list reappear in V2's environment list (abandoned factory, amusement park, car welding, end of the world, Gascola, hospital, Japanese alley, ocean, office, old town, seaside town, seasonal forest, soul city, western desert, with night and winter variants). "neighborhood" and "office2" have no exact namesake. V2 has new trajectories; that the 3D worlds are the same is likely but not verified.
- Which Argoverse 2 logs, ARKitScenes homes and Hypersim scenes each model used is not stated. The frame counts are close to the full sets, so assume our sites were seen.
- FoundationGeo's released training files also name ScanNet++ and PointOdyssey, which its paper's table does not. Its "Voyager" set is not described; the authors work at Voyager Research (DiDi), so it is probably private driving data. Cities not verified.
- Held-out sites are held out from our fine-tune only, not from MoGe-2. On ARKitScenes, Argoverse 2, Hypersim and probably TartanAir this favours MoGe-2.

## The five models against the scoring sets
| Scoring set | MoGe-2 | MetricAnything | FoundationGeo | UniDepthV2 | UniK3D |
|---|---|---|---|---|---|
| NYUv2 | test only | test only | test only | separate fine-tuned model only | test; separate fine-tuned model |
| KITTI | test only | test only, but **Virtual KITTI listed** | test only | separate fine-tuned model only | test; separate fine-tuned model |
| ETH3D | test only | test only | test only | test only, **but see below** | test only |
| iBims-1 | test only | test only | test only | test only | test only |
| DDAD | test only | **listed for training** | test only | test only | not listed |
| DIODE | test only | test only | test only | not listed | test only (indoor) |
| HAMMER | test only | not listed | test only | test only | not listed |
| ZEDD (2026-03) | not listed | not listed | not listed | not listed | not listed |
| RELLIS-3D | not listed | not listed | not listed | not listed | not listed |
| FIORD (2025-04) | not listed | not listed | not listed | not listed | not listed |

- UniDepthV2's shipped ViT-L configuration file names ETH3D and Waymo as `train_datasets`. The paper says ETH3D was never trained on. UniK3D's file names only KITTI, against 26 sets in its paper, so these fields look like leftovers. Not verified.
- MetricAnything states that its training and test sets share no origin. It reports no test on DDAD, so that fits the table. It does test on KITTI, and Virtual KITTI imitates KITTI drives.
- DINOv2, the starting point of MoGe-2, was pretrained without depth on 142M images. NYUv2 and KITTI training images were among the seeds used to pull similar web images (1M for each) [6].

## Training families against the scoring sets: physical places
| Family | Where it is | Known or possible overlap |
|---|---|---|
| ARKitScenes | rented homes in London, Newcastle and Warsaw [7] | None known. FIORD is one campus in Tampere, RELLIS-3D one campus in Texas. NYUv2 is from three cities, which I did not find named in the papers read |
| Argoverse 2 | Austin, Detroit, Miami, Palo Alto, Pittsburgh, Washington DC [8] | **DDAD: Detroit and Bay Area in both** [9]. Same streets: not verified. KITTI is Karlsruhe: none |
| MetricScenes | world landmarks, and YouTube stereo videos of unknown place | ETH3D: `Grossmünster` (Zurich) is dropped by the protocol. DDAD: `Akasaka_Palace` is in Tokyo, where DDAD also drove. DIODE: `Chicago_Theatre`; the DIODE authors are in Chicago, but the paper says only "three different cities" [10]. Numbered MegaDepth scenes and Stereo4D videos: not verified |
| PanoInfinigen indoor, nature | procedural, no real place [11] | None possible |
| Hypersim | artist-made interiors (Evermotion Archinteriors) [12] | None known |
| TartanAir V2 | game-engine worlds [13] | None known. Some are named after real cities, but they are not scans of a scoring site as far as stated |
| CARLA | simulator towns 01 to 07 and 10HD [14] | None known. Not a copy of KITTI, unlike Virtual KITTI |

- Locations of iBims-1 and HAMMER (authors at TU Munich) and ZEDD (authors at Princeton) are not stated in the parts I read. Not verified.
- **Between two training families:** MetricScenes has `Lincoln_Memorial` and `Ford's_Theatre` in Washington DC, an Argoverse 2 city. Sites are hashed per family, so a held-out place in one could be a training place in the other. Not verified, and small.

## Sources
1. MoGe-2, arXiv 2507.02546, Table A.1 and section 4
2. MetricAnything, arXiv 2601.22054, sections 3.1, 7.1 and 7.3, references [28] (Virtual KITTI) and [34] (DDAD)
3. FoundationGeo, arXiv 2607.11588, Table 1; `configs/train/*.json` in its repository
4. UniDepthV2, arXiv 2502.20110, "Data" and Tables V and VI; `configs/config_v2_vitl14.json` in its repository
5. UniK3D, arXiv 2503.16591, Tables 12 and 13
6. DINOv2, arXiv 2304.07193, Table 15
7. ARKitScenes, arXiv 2111.08897
8. Argoverse 2, arXiv 2301.00493
9. DDAD, arXiv 1905.02693 (appendix) and github.com/TRI-ML/DDAD
10. DIODE, arXiv 1908.00463
11. PanoInfinigen card, huggingface.co/datasets/prs-eth/PanoInfinigen, and arXiv 2605.26368, appendix A
12. Hypersim, arXiv 2011.02523
13. tartanair.org/environments.html; V1 names from `download_training_zipfiles.txt` in github.com/castacks/tartanair_tools
14. zenodo.org/records/7899804

Also read: MetricScenes, arXiv 2606.02379, and huggingface.co/datasets/yx642/MetricScenes (folder counts and landmark names, from the project's own `pick.json`); AerialMegaDepth, arXiv 2504.13157; FIORD, arXiv 2504.01732; RELLIS-3D, arXiv 2011.12954; ZEDD, arXiv 2603.26658.
