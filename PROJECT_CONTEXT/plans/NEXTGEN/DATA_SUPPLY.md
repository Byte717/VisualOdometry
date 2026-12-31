# NEXTGEN data supply audit: distilled small student + one fresh pre-registered test

Written 2026-12-28 by a read-only data-supply auditor (subagent). Sources were read with grep and targeted line ranges only. Nothing was downloaded, nothing was run on iLab, and nothing was committed. The cluster login name appears here only as `$USER`.

**Presence on iLab was last recorded on 2026-12-23 to 12-25.** Node-local `/freespace` has no backup and "may be wiped between semesters, which is now" (DB:137, DC:2480). Before planning any GPU work, list the folders and confirm sizes against DC:2452-2478.

Abbreviations:

| Short | File |
|---|---|
| DB | `PROJECT_CONTEXT/knowledge/data_and_benchmarks.md` |
| DC | `research_autonomy/DATASET_CANDIDATES.md` |
| R | `PROJECT_CONTEXT/RULES.md` |
| D | `research_autonomy/DECISIONS.md` |
| AK | `research_autonomy/experiments/X13_small_model/allowed_and_known.md` |
| PD | X13 `PLAN_DRAFT.md` |
| AT | X13 `attack.md` |
| DS / DSO | X13 `design_strong.md` / `design_scale_only.md` |
| TO | `research_autonomy/code/train_overlap.md` |
| C1R | `research_autonomy/experiments/R4_final/C1/RESULT.md` |
| PR | `research_autonomy/experiments/R4_final/PROTOCOL.md` |

Teacher codes: M2 = MoGe-2 L, MA = MetricAnything, FG = FoundationGeo, U2 = UniDepthV2-L, K3 = UniK3D-L. "Not listed" means a model's paper does not name the set; it does not prove the model never saw it (TO:3, DC:23).

## 0. Bottom line
- **Training supply is small in places.** Usable metric ground truth (GT) already on iLab: about 28,400 full photos (C1 16,455; Infinigen2 8,000; OctoSense 2,808; ORAD-3D 1,160).
  - Of the roughly 6,950 site or room units, only about 1,060 are real places with measured GT: ARKitScenes 453 visits, Argoverse 2 396 logs, OctoSense at most 205 areas, ORAD-3D about 9 days, KUCL 2.
  - All five teachers list ARKitScenes and Argoverse 2 as training data (TO:15-16).
  - Real homes and offices are the main gap (AK:60).
- **Pseudo-label pool on disk with no new approval: 31,279 RGB photos** (DSO:20-21, AT:24). Labelling them takes about 11.7 GPU-h for four teachers, measured at 1.344 s per photo on an A4500 (AT:15, 24).
  - The next step up is Open Images V7: 43,000 photos (PD:23, about 13 GB, PD:39), 60,000 (about 18 GB, DSO:22) or 120,000 (about 35 GB, DS:19).
- **No fresh set that is open now has both 70+ independent places and a proven photo-to-laser fit** (DB:8).
  - **Best path:** SYNS (needs an owner account) plus New England TLS (already on iLab): about 85-125 places, outdoor and mostly green. The fit must be measured on 3-5 sacrificed scenes per set (DB:86).
  - **Indoor arm:** Realsee3D, 1,000 homes, needs a signed agreement.
  - **Driving arm:** ZOD Frames (500+ places, access e-mail) or Vienna Kappazunder (one city, e-mail and conditions).

## 1. Data already on iLab
Groups: **TRAIN** (training for good); **FRESH** (never used: no depth model, never trained or pseudo-labelled); **EXP** (exposed, diagnostic only); **SPENT** (was fresh, scored once, now exposed); **CLOSED** (no depth model may touch it).

Source rows: DB:145-181 and the ledger at DC:2452-2478.

### 1a. Training group
| Dataset | Path (ilab node) | Size | Content | Licence | Independent places | Teacher overlap | Status |
|---|---|---:|---|---|---|---|---|
| C1 families (7): ARKitScenes, Argoverse 2, Hypersim, PanoInfinigen, TartanAir V2, CARLA, MetricScenes | ilab1 `/freespace/local/$USER/train/src/{ark,av2,hs,pi,ta,ms1,…}`, C1 views under `train/c1` | 33 GB of views (`reports/storage.csv`:3); ark and av2 sources 4.2 GB each (`R4_final/C2_VIEWS.md`:18) | RGB plus metric GT. Real: iPad/Faro laser, AV2 lidar. MetricScenes scale comes from SfM or stereo, and its Stereo4D part is filtered to 0.5-2x M2's own scale (PR:49). The rest is synthetic. Intrinsics known | ARKitScenes: Apple terms (non-commercial). AV2: CC BY-NC-SA 4.0. Hypersim: CC BY-SA 3.0. PanoInfinigen: BSD-3. TartanAir: BSD-3/CC BY. CARLA: CC BY. MetricScenes: CC BY 4.0 (AK:58) | 2,735 sites (train 2,295 / stop 165 / gate 275): ARKit 453, AV2 396 (6 cities), Hypersim 209, PanoInfinigen 838, TartanAir 55, CARLA 8 towns, MetricScenes 776 (`reports/c1_training_data.csv`:2-9) | ARKit and AV2: all five. Hypersim: M2, MA, FG. TartanAir V1: all five (V2 has likely the same worlds). MetricScenes' MegaDepth part: M2 (non-metric), U2, K3; MA inherits M2. PanoInfinigen and CARLA: none (TO:6-27) | TRAIN. Hypersim and TartanAir are also EXP (R:37) |
| Infinigen2 Flying Indoors | ilab3 `/freespace/local/$USER/datasets/infinigen2/frames` | 7.31 GB | rendered RGB plus exact depth | BSD-3 | 4,000 rooms; counts as one source with PanoInfinigen (AT:49) | not listed | TRAIN-DL: downloaded, no training run found (DB:142) |
| OctoSense | ilab3 `…/datasets/octosense/frames` | 3.08 GB | RGB (stereo pair) plus Ouster OS1-64 GT summed over 61 sweeps | MIT | 205 areas >1 km apart before the exclusion; 20 recordings excluded (New York/Jersey City or no GPS, D:32); 2,808 frames remain | not listed | TRAIN for good (D27, D:28) |
| ORAD-3D | ilab3 `…/datasets/orad3d/frames` | 0.44 GB | RGB plus sparse lidar (about 1% of pixels). Do not use the interpolated `dense_depth` | Apache 2.0 per the README; no licence file (AK:51) | 145 sequences but only about 9 recording days (AT:50) | not listed | TRAIN-DL |
| KUCL | ilab3 `…/datasets/kucl` | 4.80 GB | 360° Ladybug5 plus sparse VLP-16 | CC BY 4.0 | 2 | not listed | TRAIN-DL |
| THAB | ilab3 `…/datasets/thab` | 3.97 GB | 360° plus OS2-128 | CC BY-NC 4.0 | 2 | not listed | TRAIN-DL. Metric use blocked: depth unit not confirmed |
| EgoWalk | ilab3 `…/datasets/egowalk/frames` | 1.47 GB | RGB plus ZED depth; the metres are NOT trustworthy (3-15% below the stated heights, D:32) | MIT | 238 walks; places unknown | not listed | TRAIN-DL. Usable as RGB only |
| SANPO real | ilab3 `…/datasets/sanpo/frames` | 14.96 GB | RGB plus stereo | CC BY 4.0 | 701 walks; places unknown | not listed | **Forbidden** (possible New York overlap with Wanderland; D30, D31) |
| Panoramax views (K11, stopped) | ilab2 `/freespace/local/$USER/x2/K11` | unknown (photos were deleted after the views were cut; limit 25 GB per group) | street-level RGB with GPS; no GT | Licence Ouverte 2.0, IGN server only (`experiments/X2/K11/AMENDMENT_1.md`:8) | 37 of 60 foot tracks | n/a | Leftover from a stopped test; RGB only |

### 1b. Exposed, spent and closed
| Dataset | Path | Size / count | GT | Places | Teacher overlap | Group |
|---|---|---|---|---|---|---|
| KITTI, NYUv2, DDAD, iBims-1, ETH3D, DIODE, HAMMER (MoGe evaluation copy) | ilab3 `/common/users/$USER/vo/data` (`moge_eval`) | KITTI 652 / NYUv2 654 / DDAD 1,000 / iBims-1 100 / ETH3D 373 (454 with locked scenes) / DIODE 771 / HAMMER 775 photos | lidar, structured light, scanner or render | 28 drives / 157 groups (stand-in) / 23 drive groups (DC:2307) / rooms unknown / 10 / 6 scenes / 7 | DDAD: in MA's training. KITTI: VKITTI in MA's training. ETH3D: in U2's config field (not verified). The rest are test-only (TO:31-46) | EXP |
| DIODE val, makers' archive | ilab3 `/freespace/local/$USER/diode_val` | 2.77 GB plus 882 MB indoor extract | Faro | 6 scenes | test only | EXP (`context/online/LS1_DOWNLOAD_LOG.md`) |
| DDAD val, partial (X20) | iLab node-local path not recorded in the sources read | 1.90 GB | lidar | of 23 drive groups | MA | EXP (X20 `RESULT.md`:69) |
| ZEDD / RELLIS-3D / FIORD | ilab3 `/common/users/$USER/vo/data` | 46 / 200 / 92 images | dense laser / sparse Ouster with our motion compensation / SfM scaled by us to Faro | 46 / 20 time blocks on 1 campus / 4 scenes on 1 campus | not listed | SPENT (Gate 1) |
| MAN TruckScenes | ilab3 `…/fresh_test/truckscenes`, `ruler_only/truckscenes` | 1.78 + 0.94 + 0.93 GB | 6 lasers. Photos 0-30 ms late; laser about 4.4 cm low | 330 (75 scorable) | not listed | **CLOSED** (D131) |
| Wanderland | ilab3 `…/fresh_test/wanderland`, `ruler_only/wanderland`, `claim1/fault/walk_docs` | about 188 GB | Livox fused. Camera poses 55-68 mm off | 105 60-minute groups | not listed | **CLOSED** (D131) |

### 1c. Fresh group already on iLab (never pseudo-label, never train)
| Dataset | Path | Size | GT | Licence | Places | Note |
|---|---|---:|---|---|---|---|
| New England TLS (WFSI) | ilab3 `…/fresh_test/new_england_tls/files` | 27.9 GB | BLK360 laser, ray distance, 360° panorama from the same tripod | CC BY 4.0 | 56 (58 groups at 100 m, minus 2 viewed); **37 at 300 m**; 2 study areas | candidate primary test |
| Ropedia Xperience 2 | ilab3 `…/fresh_test/ropedia_x2/scenes` | 90.5 GB | handheld lidar mesh; depth must be rendered; no stated accuracy | CC BY-NC 4.0 | 56 groups (60-minute rule); 86 / 122 / 222 under looser rules | kept closed as fresh indoor data (D49); 1 scan seen |
| EgoDepth-Bench | ilab3 `…/fresh_test/egodepth_bench` | 11.3 GB | learned stereo, 0.25-2 m | CC BY-SA 4.0 | 37 sites, 1 rig | close range only |
| Pumpire-6k | ilab3 `…/fresh_test/pumpire6k` | 0.53 GB | 1 tape distance per scene | Apache-2.0 | 100 set-ups, few sites | already publicly scored on M2 and MA (DC:192) |
| SNAPMe | ilab3 `…/fresh_test/snapme` | 2.03 GB | 38.1 mm marker only (table plane) | CC BY-SA 4.0 | 95 people | the makers say do not train on it (DC:181) |
| Q-Spatial++ | ilab3 `…/fresh_test/qspatial_plus` | 0.13 GB | 1 measured distance per question | Apache-2.0 | 45 | — |
| InSpaceType (sample only) | ilab3 `…/fresh_test/inspacetype/_sample` | 0.17 GB | ZED stereo | CC BY-SA 4.0 | 88 environments | — |
| GOOSELoc (metadata only) | ilab3 `…/fresh_test/gooseloc/meta` | 7.9 MB | Velodyne; calibration marked "preliminary" | CC BY-SA 4.0 | 181 km² cells (256 traverses) | blocked |
| Redwood Indoor (bedroom) | ilab3 `/freespace/local/$USER/x21/` | 4.46 GB | FARO + Xtion | public domain | 1 of 5 rooms | used for a truth-only check, no depth model (X21 `RESULT.md`:1-3) |

**Volume:** about 360.7 GB on ilab3 (DB:62) plus the ilab1 training sources. Caps: 1.5 TB in total and 300 GB per set. Keep 30% of each disk free. `/common/users` held 47.6 of 100 GB on 12-23 (`reports/storage.csv`:2; R:46).

## 2. Metric-GT training supply and the C1 mix
**C1 mix** (PR:47-52, 75-77; `reports/c1_training_data.csv`):

| Family | Views kept / before drops | Sites (train / stop / gate) | Licence |
|---|---:|---|---|
| ARKitScenes | 3,596 / 3,596 | 381 / 27 / 45 | Apple terms |
| Argoverse 2 | 4,687 / 4,722 | 332 / 24 / 40 | BY-NC-SA |
| CARLA | 3,949 / 4,000 | 6 / 1 / 1 | CC BY |
| Hypersim | 2,077 / 2,080 | 175 / 13 / 21 | BY-SA (211 of 457 scenes, all 60°) |
| PanoInfinigen | 6,104 / 6,840 | 704 / 50 / 84 | BSD-3 |
| TartanAir V2 | 3,828 / 4,297 | 46 / 3 / 6 | BSD-3 / CC BY |
| MetricScenes | 14,289 / 15,533 | 651 / 47 / 78 | CC BY |
| **Total** | **38,530 / 41,068 views**; 16,455 full train photos on 2,280 sites (`research_autonomy/experiments/X1/K5/RESULT.md`:18) | **2,735 sites** | |

What C1 left out:
- Hypersim scenes `ai_039_010` and `ai_021_010`.
- TartanAir worlds OldIndustrialCity and SoulCity.
- MetricScenes photo folders ms_146, ms_042, ms_366 and ms_300.
- MetricScenes video frames with median depth of 10 m or more, and folders whose own frames disagree in scale by more than .2 in logs (`code/c1_data.py`:11-12, 27).
- Grossmünster_0 (`PR`:49).
- Taskonomy (its licence needs the owner).

**C1 result: FAIL** (C1R:3-28). Protocol: 7 exposed sets, raw, camera unknown, |ln scale| error, family-equal weights.
- Against MoGe-2: 11.1% better [7.3, 14.9].
- Against MoGe-2 plus one constant: 3.8% [-1.3, 8.4], which fails the bar.
- By set: KITTI +41.6%, NYUv2 -21.7%. Without KITTI the gain is 3.4% [-0.9, 7.4].
- C1 followed the needed correction with slope .48 at its own sites and .11 on the benchmarks: it learned places.
- A leak through posters seen in many ARKitScenes homes takes ARKitScenes from 8.2% to 1.9%.

**Total metric GT allowed for training today** (open terms, on disk):

| Source | Photos | Places |
|---|---:|---|
| C1 | 16,455 full photos + 1,129 stop photos (38,530 views with crops) | 2,735 sites |
| Infinigen2 | 8,000 | 4,000 rooms |
| OctoSense | 2,808 | <205 areas |
| ORAD-3D | 1,160 | about 9 days |
| KUCL | — | 2 |
| **Total** | **about 28,400 full photos** | **about 6,950 site or room units** |

Of those units:
- **Real and measured: about 1,060 places**: ARKitScenes 453, AV2 396, OctoSense <205, ORAD-3D 9, KUCL 2.
- **MetricScenes: 776 places**, with scale from reconstruction, not measured.
- **The rest is synthetic.**

Blocked or forbidden: THAB (unit), EgoWalk (scale), SANPO (New York), GND (no calibration; not downloaded). DB:64 counts 24 open eye-level camera lines from 16 sets; only 6 of those sets have about 10 places or more (DC:2228).

## 3. Unlabelled RGB pool and licence constraints for distillation
| Source | Photos / places | State | Licence for a released student (AK:48-58) |
|---|---|---|---|
| C1 photos | 16,455 / 2,280 | on disk | Path A only: AV2 and ARKitScenes are non-commercial; Hypersim's BY-SA conflicts with a BY-NC-SA release on the strict reading |
| Infinigen2 | 8,000 / 4,000 rooms | on disk | free (BSD-3) |
| OctoSense | 2,808 / <205 | on disk | free (MIT) |
| ORAD-3D | 1,160 / about 9 days | on disk | free (Apache, per README) |
| EgoWalk (RGB only) | 2,856 / 238 walks | on disk | free (MIT) |
| **On-disk total** | **31,279** (DSO:20-21) | 11.7 GPU-h for 4 teachers (AT:24) | |
| Open Images V7 | 43,000 in X13 step 3 (PD:23, 30, 39: about 13 GB), 60,000 (DSO:22, 18 GB) or 120,000 (DS:19, 35 GB) | not downloaded; X13 says it needs the owner's yes (PD:39, AK:113) | listed as CC BY 2.0, with per-photo doubt and no warranty. The only source of real everyday rooms (AK:56, 60) |
| GND | 9 campuses, 640 px wide | not downloaded | CC0, free (AK:53) |
| PBR-Rooms | rendered rooms | not downloaded | BY-NC; little new beside Infinigen2 |
| M3ED | about 15 places | not downloaded | **leave out**: BY-SA conflicts with BY-NC-SA, and it shares a city with OctoSense (AK:55) |
| Panoramax (IGN server) | street views with GPS, so splits by place are possible | 37 tracks of cut views on ilab2 | Licence Ouverte 2.0. Only the IGN server: OSM-France forbids AI use (K11 `AMENDMENT_1.md`:8) |

### Licence findings (AK:7-14, 20-44, 64-72)
1. Training a student is allowed for research with all four teachers (MA, FG, U2, K3), as long as the use is non-commercial. No teacher's terms forbid training on its outputs.
2. **Path A** (all teachers, possibly an M2 start):
   - A released student can only be CC BY-NC-SA 4.0.
   - MoGe-2 changed from MIT to CC BY-NC-SA on 2026-12-11. Do not fetch an old revision to get round it (AK:28-30).
   - UniK3D's README says BY-NC but its LICENSE file says BY-NC-SA; take the stricter reading.
   - Before any release, ask the makers of UniK3D/UniDepthV2, FoundationGeo (DINOv3 terms) and MetricAnything.
3. **Path B** (MA + FG as teachers; DINOv2 or Depth Anything V2 Small as start, both Apache; only MIT/BSD/Apache/CC0 photos):
   - On exposed photos, MA+FG average .105 against .099 for the four-model average and .112 for MA alone, so the pair keeps about 54% of the ensemble's gain. Descriptive only; the intervals overlap.
4. DINOv3 and EUPE start weights need the owner: using them counts as accepting their terms.
5. **Depth Pro 2:** the owner lifted the licence hold for running it (`OWNER_DECISIONS.md`:31). Its terms for distillation were not read in these sources: unknown.

### Lessons from earlier work and published results (AK:97-101, AT:45-52, DS:18)
- Gather places, not frames: C1 learned its own places.
- Published results:
  - ZipDepth: 140 times more photos did not help on KITTI but cut the error on NYUv2 by 31%.
  - Depth Anything V2: eight photo sets instead of one cut the error by 26% on NYUv2 (both aligned).
- Leaks to handle:
  - Teachers already saw ARKitScenes, AV2, Hypersim and TartanAir. Their labels are better there, so report these families apart.
  - Count Infinigen2 and PanoInfinigen as one source.
  - Treat a drive or day as one place, not each recording.
  - Web photos can show test places: New York, landmarks such as York Minster, the SYNS area.

## 4. Candidate FRESH sets for one final pre-registered evaluation
The mark is 70 or more independent places (DC:22; PR:13).

**Compatibility with the team's rules:**
- A set stays in one group for good.
- No depth model may touch a fresh set before registration. That includes our own pseudo-labelling of its RGB.
- A scene anyone has read before registration leaves the list (D57, D:63).
- The unit is places, not frames.

| Set | Places | Metric GT | Access | Known GT problems | Compatible? |
|---|---|---|---|---|---|
| **SYNS** (DC:139-149) | 56 with the 688x1032 stereo product (4.6-6.1 GB); about 69-72 with panorama plus point cloud (about 165 GB for all records). All within about 40 km of Southampton | Leica P20 laser, about 1 mm RMS | **owner account** (reCAPTCHA, accept the "Terms of Website Use") | Stereo product: no fit figure, false matches admitted. Panorama: about 1 arcmin alignment. Convention (z or ray) unknown. Photo taken minutes after the scan. SYNS-Patches (panorama crops) is the public MDEC test set, so the places are publicly known: needs an exposure ruling. Not listed by the 5 teachers | yes, with the ruling; exclude ForEnt (same area) from training |
| **New England TLS** (DC:163-173) | 56 (100 m rule) / 37 (300 m rule); 2 study areas; forest and some fields | BLK360, 4 mm at 10 m, ray distance | **already on iLab** | Panorama-to-laser parallax up to about 6 px at 2 m (reader estimate, DB:163). Panorama 4096x2048, so a 90° crop is about 1,300 px. Fit checked on only 3 of 74 scans. Branch motion | yes |
| **Realsee3D (real part)** (DC:151-161) | 1,000 homes (city unknown; may include show homes) | device laser, ±10 mm; sparse; ray distance | **owner signs an agreement** (non-commercial, indemnity, Hong Kong law) | Makers admit calibration errors. Panorama 1600x800, so pinhole crops are only about 400-500 px wide. Total size unknown | yes, best indoor arm |
| **ZOD Frames** (DC:223-232) | 500 or more, 14 countries | VLS-128 + 2 VLP-16; range accuracy unknown | **owner access e-mail** | 120° fisheye; laser-to-photo timing on a moving car is unmeasured (the TruckScenes lesson); frames in Germany must be checked against Karlsruhe (KITTI) by GPS; about 3.4 TB in all | yes; check the fit first |
| **Vienna Kappazunder** (DC:316-325) | over 500 (estimate), but one city | survey laser about 2 cm; 95% of positions within 10 cm | **owner e-mail + accept conditions** (CC BY 4.0); an open 5.5 GB test part needs no form | Mobile mapping: cloud built over the whole drive, so hidden points must be removed; moving objects give wrong points; places are correlated within one city | yes; claim scope is one city |
| Ropedia X2 (DC:127-137) | 56 groups (below 70) | handheld lidar mesh; no stated accuracy | on iLab | about 32% of scans graded partial or defective without saying which; depth must be rendered | fresh, closed for a later method (D49); not enough on its own |
| InSpaceType (DC:234-244) | 88 environments (not proven separate) | ZED stereo, 0.8% at 3 m to 4.2% at 15 m | open; 11.5 GB evaluation set | no intrinsics in the sample; no place list; UniDepth v1 has a published score | supplementary only; keep UniSIN out of training |
| **MuSHRoom** (DC:386-396) | 10 rooms | Faro X130 rendered at the device pose | open, about 6.5 GB | Rendered depth is in device scale: multiply by the ICP scale (iPhone up to 1.0208). Registration error not stated. May share a campus with FIORD (spent) | kept fresh (R:42); too few places; best kept for a truth-vs-truth audit |
| OpenHeritage3D (DC:246-256) | 78 projects, fewer distinct places | survey E57 scans | owner form for each request | photos NOT registered to the scans; no intrinsics; several sites are in MegaScenes, which C1 trained on | weak |
| TruckDrive / ROVR / LIVE (DC:270-279, 421-430, 293-303) | several hundred / unknown / at most 98 | lidar / sparse lidar / RIEGL | owner click-through (non-commercial) / signed agreement / form | moving-truck timing; ROVR's licence statements conflict; LIVE likely only 2 sites | low priority |
| GOOSELoc (DC:747-756) | 181 one-km cells around Munich | Velodyne | metadata on iLab | **blocked**: camera-to-laser calibration "preliminary" | not now; keep GOOSE and GOOSE-Ex out of training |
| EgoDepth-Bench / Pumpire / SNAPMe / Q-Spatial++ | 37 / few sites / 95 / 45 | see §1c | on iLab | close range, sparse or marker-only GT | supplementary close-range arms only |

Closed sets must not be used: Wanderland, MAN TruckScenes, Oxford Spires, RealX3D/ZüriPano, Holo360D, ETH3D delivery_area/pipes/terrace (R:38-41). OctoSense is training-only for good (R:42).

## 5. Full exclusion and exposure list
| Category | Sets | Source |
|---|---|---|
| Closed to every depth model | Wanderland, MAN TruckScenes (until a documented maker correction plus a new owner yes); Oxford Spires; RealX3D/ZüriPano; Holo360D; ETH3D delivery_area, pipes, terrace. Their averages count as seen | R:38-41, D131, D104 |
| Exposed, diagnostic only (never evidence) | KITTI, GSO, HAMMER, DDAD, iBims-1, ETH3D, NYUv2 (train and test), DIODE (train and val), Hypersim, VKITTI2, TartanAir, ZEDD, RELLIS-3D, FIORD; earlier campaigns also exposed TUM-Ref, SPECTRA-type, Boreas, SUN RGB-D (holds NYUv2 photos) and Booster | R:37, DB:155-156 |
| Fresh group: never train, never pseudo-label | every fresh candidate in DC:26-99 (71 sets): New England, Ropedia X2, EgoDepth, Pumpire, SNAPMe, Q-Spatial++, InSpaceType, GOOSELoc, MuSHRoom, SYNS, Realsee3D, ZOD, OpenHeritage3D, TruckDrive, LIVE, Vienna, ROVR, SpatialArena, Rohbau3D, Redwood, … | DC:22, D:29 |
| Out of training because of a fresh or reserved place | SANPO real and New York/Jersey City drives (Wanderland); GOOSE and GOOSE-Ex (GOOSELoc); UniSIN (InSpaceType); ForEnt (SYNS area); Newer College and Hilti-Oxford (Oxford Spires); KITTI-360 (KITTI city); CA-1M and SceneFun3D (ARKitScenes rooms); Spheriverse (watch); York Minster in MetricScenes if SpatialArena is ever a test set | D30, D31, DC:2368-2450, DC:414 |
| Not usable (data or legal reasons) | EgoWalk metres; THAB metres; GND (no calibration); DROID (licence still with the owner); HOI4D (browser download only); Skoltech3D (sanctions); Middlebury far rooms (2.835x unit doubt); Make3D; LaMAR; NVIDIA PhysicalAI-AV (licence); aiMotive (one ensemble model learned from it) | DC:17, 2258-2263, 2370-2448; DB:75 |
| Teachers' own training data (shapes pseudo-label bias) | All five: ARKitScenes, AV2, TartanAir V1. M2, MA, FG: Hypersim. MegaDepth: M2 (non-metric), U2, K3. MA: DDAD, VKITTI. FG configs: ScanNet++, PointOdyssey. U2 config field: ETH3D, Waymo (not verified). MA and FG: FoundationStereo synthetic. DINOv2's web data was pulled with NYUv2/KITTI seed images | TO:6-27, 44-46; DC:286 |
| Rejected as test sets because models trained on them | ScanNet, ScanNet++, Matterport3D, HM3D, Taskonomy, Structured3D | DC:2407 |
| Rule-level exclusions | A dataset stays in one group for good; a scene read before registration leaves the list (D57); new DIODE work uses fx 1336 / fy 1321; never use NYUv2 train, DIODE train, DDAD, VKITTI2 or another benchmark family's training split in the student's pool (zero-shot fairness; my recommendation, not a written rule) | R:43-44, D:63 |

## 6. Recommendation
### (a) Training mix for an ensemble-distilled student
1. **Stage 1, no download:** pseudo-label the 31,279 photos on disk (C1 16,455; Infinigen2 8,000; OctoSense 2,808; ORAD-3D 1,160; EgoWalk RGB 2,856).
   - Cost: about 11.7 GPU-h for four teachers. A fifth teacher (M2 or Depth Pro 2) adds about 25% by linear extrapolation (not measured).
   - Label storage: about 1 GB per 1,000 photos for four teachers' maps (145 GB for 147,000; DS:24).
   - Mix in the metric GT already there (§2, about 28,400 photos) as a scale anchor, weighted by place, not by frame.
2. **Stage 2, real places at scale:**
   - Open Images V7: 43,000-60,000 photos (13-18 GB), one per photographer.
     - Drop photos whose titles name a place, and anything near New York, Southampton, Maine/New Hampshire plots, Vienna, Zurich, Oxford, Karlsruhe or Munich.
     - Search for near-copies of MetricScenes and SpatialArena landmarks.
     - Record the remaining leak risk as unknown.
   - Add Panoramax/IGN street views (Licence Ouverte 2.0; GPS allows a split by place) and GND (CC0). This gives roughly 75,000-110,000 photos. The independent-place count cannot be checked for Open Images (photographer ≠ place).
   - Labelling: about 28-41 GPU-h with four teachers.
3. **Licence plan:**
   - Default to **Path A, research only**. A released student can be CC BY-NC-SA 4.0 at most, and only after the owner decides.
   - Leave out Hypersim and M3ED if a release is possible.
   - Keep a **Path B** arm (MA + FG teachers; Apache start; MIT/BSD/Apache/CC0/LO-2.0 photos only: Infinigen2, OctoSense, ORAD-3D, GND, Panoramax, PanoInfinigen, TartanAir, CARLA, MetricScenes CC BY). It is the only route to a permissive release.
4. Report families the teachers trained on (ARKitScenes, AV2, Hypersim, TartanAir) apart from the rest.

### (b) Best fresh test, and what the owner must do
- **Primary: SYNS + New England TLS** (outdoor).
  - Conservative count: SYNS stereo 56 + New England 37 (300 m rule), minus 3-5 sacrificed scenes each, gives about 85 places. With SYNS panoramas and the 100 m rule: about 117.
  - Report each set separately as well as pooled. Limit the claim's scope to outdoor and natural scenes.
- **Indoor arm: Realsee3D** (1,000 homes). **Driving arm: ZOD Frames** (500+ places) or **Vienna** (CC BY 4.0, one city).
- **Owner actions:**
  1. Create the free SYNS account and accept its terms (the scout earlier advised waiting), and rule on whether the public MDEC SYNS-Patches exposure is acceptable.
  2. Sign and e-mail the Realsee3D Exhibit A (DC:2318).
  3. Send the ZOD access e-mail (DC:2319) and/or register for the Vienna mobile-mapping download (DC:2324).
  4. Say yes to the Open Images download and accept its residual place-leak risk (PD:39).
- **Team actions:**
  - Freeze the student and pre-register before any fresh file is opened.
  - Measure the photo-to-laser fit on 3-5 sacrificed scenes per set (pass: median shift ≤1 px, no direction >2 px, planted controls of 1-2 px; DB:86).
  - Drop every scene anyone has read.
  - Run each model once and have the result recounted blind.
- **Without any owner action**, no fresh laser set reaches 70 places with a proven fit. New England (37-56) plus Ropedia X2 (56 groups) would be the fallback, and only with documented weaker truth.
