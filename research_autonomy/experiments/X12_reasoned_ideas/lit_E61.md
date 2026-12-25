# E61, a fresh far-indoor test set: which public sets exist (2026-12-23)

**Answer in five lines**
1. No set found meets every condition with enough places. The project asks for 70 or more separate places to confirm a small gain; the largest open laser set has 14.
2. Best open set with real photos: **NAVER LABS** (metro station, department store, mall; Seoul). Only 3 places, and its download server did not answer today.
3. Best open set by laser quality: **Rohbau3D** (survey scanner, 14 building sites, CC BY 4.0). Its pictures are drawn from coloured laser points, so they are not normal photos.
4. Best match by content: **SpatialArena, own scenes** (about 14 sites, not all indoor), but it needs a login and shares contact data. **360Loc** (4 large halls) is good but states no licence.
5. All open sets together give about 13 to 15 sites with photos, plus the 14 of Rohbau3D (estimated). That supports a described check of far indoor error, not a confirmed claim.

**Reading rule.** "Reported" = in the paper or on the maker's page. "Estimated" = my count or arithmetic. Nothing was measured here: no data file was opened or downloaded.
"No overlap by name" = the set's name is in none of the eight papers. That is not proof that a model never saw it. Exposed list: AGENTS.md section 10 and HANDOFF.md.
The rows for IRIS, LivingBIM, MuSHRoom and Redwood rest mainly on our earlier record in DATASET_CANDIDATES.md; their papers were not read again.
What the lost ideas file said about sources, beyond rank 6, about 200 frames and at most 1 GB: not in the excerpts.

## A. Open, licence stated, no account seen

| Set | Sensor, range | Places and photos | Licence, access | Size | Overlap / exposed here | Verdict |
|---|---|---|---|---|---|---|
| [NAVER LABS indoor](https://www.naverlabs.com/en/storyDetail/211) | 2 Velodyne VLP-16; laser error not stated | 3 places, 6 floors of 5,250 to 20,879 m2; over 130k photos | CC BY-NC-ND with an extra line: "may create derivative work only for research purposes"; direct links, no login seen | 114 GB; validation photos + laser about 19 GB (estimated) | none by name / no | **First choice with photos**, if the server works and the owner accepts the terms |
| [Rohbau3D](https://doi.org/10.60776/ZWJFI4) | FARO Focus M70; cut at 25 m; 2 mm at 10 m, 3 mm at 25 m | 14 sites near Munich, 504 scans; about 6 sites with large rooms or halls (my reading of Table 1) | CC BY 4.0, open | 359.5 GB in 305 files (earlier record) | none by name / no | **First choice for laser quality**; images drawn from points, with holes; bare concrete, not furnished rooms |
| [MuSoHu](https://doi.org/10.13021/ORC2020/HZI4LJ) | helmet VLP-16, 100 m | 3 to 5 indoor places by file name: malls, campus buildings (estimated) | CC0 1.0, open, 0 restricted files | 1,044 GB, 384 files | none by name / no | Reserve; camera-to-laser calibration not found |
| [SCAND](https://doi.org/10.18738/T8/0PRYRH) | VLP-16 | 1 campus (Austin), 138 walks, 8.7 h, indoor and outdoor | CC0 1.0, open (DataCite record) | 344 GB, 284 files | none by name / no | Reserve; indoor share and calibration not confirmed |
| [VBR Rome](https://github.com/rvp-group/vbr-devkit) | Ouster + colour stereo pair | 1 building indoors (DIAG, 1.48 km, part outdoor) | CC BY-SA 4.0 (LICENSE-DATA.md, year and holder still marked TODO); no login to download | not noted | none by name / no | Usable as 1 place |
| [NCLT](https://robots.engin.umich.edu/nclt) | Velodyne HDL-32E + Ladybug3 | 1 campus (Michigan), 27 sessions, some indoor | ODbL, open | not noted | none by name; may share places with GND, which we train on | Weak: 1 place, possible overlap |
| [BS3D](https://arxiv.org/abs/2301.01057) | FARO X130, 28 scans, 800 m2 | 1 campus (Oulu): lobby and corridors; Azure Kinect photos | CC BY 4.0, access type open ([record](https://etsin.fairdata.fi/dataset/3836511a-29ba-4703-98b6-40e59bb5cd50)) | 837 GB, 133 files | none by name / no | Usable as 1 place; use the FARO scans, not the Kinect depth |
| [InCUBE Santa Chiara](https://zenodo.org/records/23686802) | Leica RTC360, 359 scans | 1 building, 359 panoramas | CC BY 4.0, open | 7.8 GB | none by name / no | Usable as 1 place if panorama poses are given |
| [IRIS](https://zenodo.org/records/18671364) | Z+F 5016C | 1 boiler room, 530 m2, posed panoramas | CC BY-NC-ND 4.0, open | 52.3 GB, photos 9.9 GB | none by name / no | Usable as 1 place |
| [LivingBIM](https://zenodo.org/records/17934615) | laser scan | 1 building, 45 panoramas | CC BY 4.0, open | 15.2 GB | none by name / no | Usable as 1 place |
| MuSHRoom | FARO | 10 rooms, 5.1x4.4 to 19x6.4 m | CC BY 4.0, open | reference depth 3.85 GB (earlier record) | none by name; same group as FIORD, which is exposed | Only a few rooms reach 8 m |
| Redwood Indoor LiDAR-RGBD | FARO X330, 0.6 to 330 m | 5 scenes of 21 to 86 m2 | public domain, open | not known | none by name / no | Mostly too small |

## B. Good content, but blocked

| Set | What it has | What blocks it | Verdict |
|---|---|---|---|
| [360Loc](https://arxiv.org/abs/2311.17389) | VLP-16 + 6144x3072 panoramas; 9,334 images, 18 walks, 4 halls of 93x15, 105x52, 65x36 and 98x70 m (the last partly outdoor), 1 campus; 26.5 GB in an open folder | No licence on GitHub, README or project page. Depth files are not named in the README | **Ask the authors** for a licence. New: not in earlier lists |
| [SpatialArena, own scenes](https://huggingface.co/datasets/mvp-lab/SpatialArena-Dataset) | Handheld laser, under 1 m to over 100 m; 30 scenes, 13 indoor (museums, stations, library, office floor); about 14 sites without York Minster | Login and contact sharing. Licence is mixed per part (own scenes CC BY-NC 4.0 by our earlier note). Same repository holds Oxford Spires, which is reserved | **Best match if the owner accepts the gate**; fetch only the own-scene folders |
| [JRDB](https://arxiv.org/abs/1910.11792) | Two 16-beam Velodynes, 360 degree colour; 33 of 54 sequences indoor, 1 campus | Login needed (from a search result; the site did not answer). Licence not confirmed | Low: 1 campus |
| FusionPortable v1/v2, SLABIM, Semantic-ITC, HIndoor-8K, WideDepth | Laser + colour, each 1 campus or a few rooms | No data licence found. SLABIM's GPL-3.0 tag is a code licence | Blocked |
| SYNS | Leica P20, 120 m; six indoor types near 1 campus | Free account; indoor count not stated | Low |
| Ropedia Xperience 2 | 404 handheld laser scans, 56 time groups, CC BY-NC 4.0, no login; part is already stored by the project | **Kept closed by D49.** No scan accuracy stated. Mostly homes | Owner's choice only: using it here spends it |

Xperience 2 has few far rooms. Its paper (Table 7) lists, for the full collection of 1,589 kept scans, 12 stores, 13 restaurants, 14 offices, 9 meeting rooms and 25 car parks. How many are in the 404 public scans was not checked.

**Not suitable, no new reason to reopen.** SCALE3D and Spheriverse (not released); 3DSES, InLUT3D, TUM CMS (point clouds, no separate photos); Realsee3D (signed agreement); OpenHeritage3D (form); InLoc (README asks to agree);
Hilti 2023 (3 sites, rejected before); THUD (Kinect v2, not laser); NIST Point Cloud City, Enfield part (on request); Fukuoka SICK (grey images only). ScanNet, ScanNet++, Matterport3D, HM3D, Taskonomy, ARKitScenes: training data of one or more of the eight models.

## C. Claims checked

| # | Claim | Source, place, read in full? | Verdict |
|---|---|---|---|
| C1 | NAVER: two VLP-16, floors of 5,250 to 20,879 m2, over 130k images, laser projected into photos | [2105.08941](https://arxiv.org/abs/2105.08941), ar5iv copy, Sec. 3, Fig. 6; full | CONFIRMED. Laser accuracy: not stated |
| C2 | NAVER is open without login | maker's page read; licence files and download server timed out on two tries | Page CONFIRMED; working download NOT CONFIRMED |
| C3 | Rohbau3D: 14 sites, 504 scans, 25 m cut, 2 mm at 10 m and 3 mm at 25 m (maker of the scanner) | [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12378930/), Methods, Data Records, Table 1; read in the relevant parts | CONFIRMED. Colour comes from the scanner's own HDR photos, taken after the scan |
| C4 | 360Loc: 4 halls, 18 sequences, VLP-16, depth maps made for reference images | [2311.17389v3](https://arxiv.org/abs/2311.17389), Sec. 3.2, Tables 2 and 3; full | CONFIRMED in the paper; that the maps are shipped: NOT CONFIRMED |
| C5 | SpatialArena: beyond 20 m all ten analysed models predict too near; mean log error -0.18 (UniDepthV2) to -1.03 (SenseNova-Vision) | [2611.32816](https://arxiv.org/abs/2611.32816), MonoDepth analysis on 1,688 images; one scale and shift fitted per image, so **not raw metric error**; data and depth parts read | CONFIRMED as reported. Indoor and outdoor are mixed. MoGe-2, UniDepthV2 and Depth Pro were already scored there by its authors |
| C6 | MuSoHu, SCAND, VBR: sensors and scope as in table A | [2303.14880](https://arxiv.org/abs/2303.14880), [2203.15041](https://arxiv.org/abs/2203.15041), [2404.11322](https://arxiv.org/abs/2404.11322); licences from the archive records and repository | CONFIRMED. Indoor place counts: estimated |
| C7 | BS3D: 28 FARO scans over 800 m2 | [2301.01057](https://arxiv.org/abs/2301.01057), Sec. 4; full | CONFIRMED |
| C8 | None of the sets in tables A and B is a named training set of the eight models | about 35 names searched in the eight full texts, no hit | CONFIRMED as a name search only; two of the eight lists are incomplete (section D) |

**Training lists read:** [MoGe-2](https://arxiv.org/abs/2507.02546) Table A.1 (24 sets); [MetricAnything](https://arxiv.org/abs/2601.22054) Sec. 3.1 and 7.1 (citations, no table); [UniDepthV2](https://arxiv.org/abs/2502.20110) data section (23); [UniK3D](https://arxiv.org/abs/2503.16591) Table 12 (26);
[FoundationGeo](https://arxiv.org/abs/2607.11588) Table 1 (19); [Depth Pro v2](https://arxiv.org/abs/2410.02073) Table 15; [Metric3D v2, v4](https://arxiv.org/abs/2404.15506) supplement Table 2 (18); [DA3 v1](https://arxiv.org/abs/2511.10647) Table 1 and the DA3-metric list.

## D. Not confirmed
- NAVER: exact licence files; whether the policy text counts as a new agreement; whether the download still works; laser error; the COEX licence link points to the Gangnam file.
- NAVER's no-derivatives term: whether we may publish depth maps made from its laser data. Publishing only error numbers looks safer, but that is my reading, not legal advice.
- Share of pixels beyond 8 m: not measured for any set. Hall sizes only suggest it.
- Rohbau3D: how many holes a drawn view has, and whether models behave on it as on photos. Both can be tested, but only after a download is approved.
- Camera-to-laser calibration of MuSoHu, SCAND and InCUBE; indoor share of SCAND and NCLT; NCLT overlap with GND.
- MetricAnything gives no full training list, and FoundationGeo does not describe its "Voyager" set. So "no overlap" cannot be proved for these two.
- Not reached: JRDB site, SCAND archive page, NAVER server. I did not try to get around this.

## E. What the owner would have to decide
1. Drop "confirmed gain" as the goal for E61 and accept a described check on few places, or leave E61 parked.
2. If yes: approve NAVER (about 19 GB) or a part of Rohbau3D, with places as the unit and the protocol fixed first. Or accept the SpatialArena gate, or ask the 360Loc authors.
