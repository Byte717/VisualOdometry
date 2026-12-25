# Dataset candidates

Updated 2026-12-23 15:19 EST, final; the entries of MAN TruckScenes and Wanderland corrected 22:28 EST (D112). Written only by the dataset session; the lead session commits it. `$USER` stands for the cluster user name.

## Summary
- **105 training candidates**, 80 of them open to download now.
- **71 fresh test candidates**, 46 open now, with 1961 counted places in the open ones; sets without a count add nothing.
- **46 need the owner.** 83 rejected, with reasons.
- **Two open laser fresh test sets clear the 70-place mark with no owner action:** MAN TruckScenes (330 places; 75 that are not motorway may be scored, in 55 map cells of 5 x 5 km, after leaving out three that a format check of ours had read; D57; download complete, every file matches its checksum) and Wanderland (105 separate 60-minute groups in the 169 downloaded scenes, after leaving out group g008, which may show the scene we opened; D49).
- **Warning (D112): in both of these sets the makers' own data do not lay the laser exactly on the photo.** MAN TruckScenes: photos later than their time stamp by an amount that differs per scene (seen in 3 scenes). Wanderland: camera places 55 to 68 mm off (seen in 1 scene). How many other scenes are affected is not known. The main test on them is halted.
- **Open, indoor, kept closed (D49):** Ropedia Xperience 2, 404 hand-held laser scans, mostly homes. By the scanner's own clock, with all crews pooled, they form 56 groups, not 150, and no accuracy is stated. It stays fresh for a later test.
- **New and open, close range:** SNAPMe (95 people's food photos with a marker of known size; it tests size on the table plane only) and Pumpire-6k (100 set-ups, each with one tape-measured distance of 0.22 to 1.49 m; one camera, probably only a few sites). No open set was found that has laser or scanner depth at 0.1 to 3 m in 70 or more places.
- **If the owner does only three things, in this order:** the Realsee3D agreement, the ZOD access e-mail and the SYNS account.
- **New: photos with a scale rod, open:** training, about 1,650 Dutch digs (DANS, an estimate); fresh test, 196 UK digs (ADS, counted) that give the rod length in the caption of a photo. They give the size of one object, not a depth map.
- **Sources for training:** 24 open cameras or rigs at eye level with measured depth, but from only 16 separate sets (26 and 17 before HOI4D was found to refuse scripted downloads).
- **Corrected by the second check:** SYNS 56 places (was 69), GrandTour 12 (was 23), SpatialArena 14 (was 30, and York Minster must be left out), ORAD-3D about 9 recording days. Homes of New York is now rejected: no camera data.
- **Not to be used now:** real SANPO (lead's decision D31: may meet Wanderland in New York), EgoWalk (size not confirmed), THAB (unit not confirmed), Skoltech3D (US sanctions list, a legal question).
- The place totals above add only sets whose places were counted; do not read them as one test.

## How to read this
- **Places** = independent sites, homes, objects or people, not frames or recordings; `unknown` when only recordings are counted. **Checked** = a second agent or I confirmed the entry from primary sources; "sample" = files were opened.
- A dataset is in one group for good. No depth model is run on a fresh test candidate.
- "Not listed" means a model's paper does not name the set; it is not proof that the model never saw it.
- `unknown` means no source stated it.

## FRESH TEST candidates (ranked)
| # | Dataset | Kind | Places | Depth | Licence | Access | Size | Checked |
|---:|---|---|---:|---|---|---|---|---|
| 1 | [MAN TruckScenes](https://registry.opendata.aws/man-truckscenes/) | driving | 330 | Six lasers: two Hesai Pandar64 (200 m) and four Ouster OS0 (35 m). Accuracy: Laser range ... | CC BY-NC-SA 4.0 | open download | 747 scenes of 20 s. v1.2: mini 9.6 GB, ... | yes; laser and photo do not fit, seen in 3 scenes (D112) |
| 2 | [Wanderland](https://huggingface.co/datasets/ai4ce/wanderland) | indoor and outdoor on foot | 188 | Livox Mid-360 laser + motion sensor + RTK satellite position, fused by closed software. ... | Apache-2.0 (dataset card) | open download | 1,149 GB in all; taken: 145.4 GB | yes; laser and photo do not fit, seen in 1 scene (D112) |
| 3 | [Ropedia Xperience 2 (public release)](https://huggingface.co/datasets/ropedia-ai/Ropedia-Xperience-2) | indoor, homes | 56 | No depth maps shipped. Handheld LiDAR mesh (mesh.obj) and a dense point set share one ... | CC BY-NC 4.0 (page: 'CC BY-NC 4.0: free ... | open download | 1.95 TB. By kind: scanner photos 1,470 ... | yes |
| 4 | [SYNS (Southampton-York Natural Scenes)](https://syns.soton.ac.uk/) | outdoor on foot | 56 | Leica ScanStation P20 laser scanner. Site: range accuracy 0.4 mm to 9 mm at 100 m, ... | "TERMS OF WEBSITE USE": "non-exclusive, ... | free account | Per-scene sizes are public. Stereo ... | yes, twice |
| 5 | [Realsee3D (real part only)](https://dataset.realsee.ai/) | indoor | 1000 | The device's own laser scanner, merged and projected into the panorama with calibrated ... | "REALSEE OPEN DATASET END USER LICENSE ... | form or request | unknown. Not stated on the site, ... | yes, twice |
| 6 | [New England Terrestrial Laser Scan Data 2023 (WFSI Data Portal, USDA Forest Service)](https://portal.wfsi-data.org/view/doi:10.60594/W4ZK56) | outdoor on foot, forest | 58 | Time-of-flight laser, organised PTX text grid (header read: 5484 columns x 2700 rows, ... | This work is licensed under the ... | open download | 36.41 GB for 74 PTX scans (362 to 551 ... | yes |
| 7 | [SNAPMe (food photos with a sizing marker, taken by 95 people)](https://agdatacommons.nal.usda.gov/articles/dataset/SNAPMe_A_Benchmark_Dataset_of_Food_Photos_with_Food_Records_for_Evaluation_of_Computer_Vision_Algorithms_in_the_Context_of_Dietary_Assessment/24856449) | close-up, food on a table | 95 | No depth map and no measured distance. The paper states a checkerboard marker with ... | CC BY-SA 4.0 | open download | One tar.gz, 2,034,227,035 bytes; page ... | yes |
| 8 | [Pumpire-6k (tape-measured point pairs, 2026)](https://pumpire.github.io/) | close-up, tape-measured distances | 100 | Truth is one tape-measured distance per scene between two sticker centres, with pixel ... | apache-2.0 | open download | 17.24 GB in 38,502 files, not gated. ... | yes |
| 9 | [Archaeology Data Service (ADS), UK image archives](https://archaeologydataservice.ac.uk/) | photos with a scale bar | 196 | No depth map. Size comes from the rod; caption lengths seen are 0.3, 0.5, 1 and 2 m. ... | Creative Commons Attribution 4.0 ... | open download | 943 CC BY image archives match the ... | yes |
| 10 | [Digital Photo Series / Natural Fuels Photo Series (US Forest Service and University of Washington)](https://depts.washington.edu/nwfire/dps/) | forest, scale sign at known distance | 330 | No depth map. The intro page puts the 1-foot (0.3048 m) sign and the pole 30 feet (9.14 ... | unknown | open download | 470 online site photos, one per site. ... | yes |
| 11 | [Zenseact Open Dataset (ZOD), Frames](https://zod.zenseact.com/download/) | driving | 500 | Vehicle LiDAR: Velodyne VLS-128 and two VLP-16, up to 245 m, about 254,000 points per ... | CC BY-SA 4.0 (home page and licence ... | form or request | About 3.4 TB in all (proposer's ... | yes |
| 12 | [InSpaceType](https://github.com/DepthComputation/InSpaceType_Benchmark) | indoor | 88 | Stereo depth from the ZED's own on-device software. Not laser. Accuracy: Maker: under 1% ... | CC BY-SA 4.0 (stated in the repository ... | open download | Sample 167 MB; evaluation set 1,260 ... | yes, sample passed |
| 13 | [OpenHeritage3D](https://openheritage3d.org/data) | heritage sites | 78 | Survey laser scans in E57, one pose per scan position, mostly gridded; ray distance. No ... | Creative Commons, set per project. Of ... | form or request | 226 of the scan entries state a size: ... | yes, twice |
| 14 | [Open Forest Observatory (OFO) drone catalog](https://openforestobservatory.org/data/drone/) | aerial | 229 | No laser. Metashape mesh and point cloud from the same photos, so aligned with them by ... | Per mission, as written in the mission ... | open download | 9,773 GB of images over 687 missions ... | yes, twice |
| 15 | [TruckDrive (Torc Robotics)](https://huggingface.co/datasets/Torc-Robotics/TruckDrive) | driving | unknown | Several long-range lasers, plus a summed-up ground-truth depth file per scene. Accuracy: ... | TruckDrive Dataset NONCOMMERCIAL ... | click-through licence | 28.83 TB; 3,828 sequences; about ... | yes |
| 16 | [EgoDepth-Bench](https://huggingface.co/datasets/genrobot2025/EgoDepth-Bench) | close-up, objects, people | 37 | Planar z (optical axis) of camera 2 in metres, float16 .npy with a boolean mask, already ... | "Creative Commons ... | open download | 454.75 GB compressed (882.62 GB ... | yes, twice |
| 17 | [LIVE Color+3D Database, Release 2](https://live.ece.utexas.edu/research/3dnss/live_color_plus_3d.html) | outdoor on foot | unknown | RIEGL VZ-400 terrestrial laser scanner. Point clouds projected into the photo with a ... | No standard name. "Copyright (c) 2017 ... | form or request | unknown | yes, twice |
| 18 | [OrthoLoC (NeurIPS 2025)](https://deepscenario.github.io/OrthoLoC/) | aerial | 47 | Photogrammetric mesh tied to RTK or hand-marked ground control points. NOT laser. Some ... | CC BY-NC-SA 4.0 | open download | 287.3 GB; 16,425 images on the page ... | yes |
| 19 | [Vienna Kappazunder mobile mapping 2020](https://www.data.gv.at/katalog/datasets/9586a616-48e4-46c8-b418-1432f2515407) | driving | unknown | Survey laser scanner on the same car. Accuracy: Laser about 2 cm, up to 50 m. 95% of the ... | CC BY 4.0 (City of Vienna open data) | form or request | Whole campaign over 100 TB; you choose ... | yes |
| 20 | [Q-Spatial++ (the new-photo part of Q-Spatial Bench)](https://huggingface.co/datasets/andrewliao11/Q-Spatial-Bench) | measured point pairs, indoor and outdoor | 45 | No depth map. One measured distance between two named objects per question, from 1.5 cm ... | apache-2.0 | open download | One parquet of 129,408,418 bytes; 87 ... | yes |
| 21 | [Dense MPO - Multi-modal Panoramic 3D Outdoor Dataset (Kyushu University, Kurazume Lab)](https://robotics.ait.kyushu-u.ac.jp/en/archives/research/db) | outdoor, 360 degrees | 42 | Time-of-flight laser, maximum 150 m per the paper. Metric depth is only in the PTX point ... | No named licence. Page: "Without prior ... | form or request | 242 GB in full. Open now: 6 example ... | yes |
| 22 | [GrandTour (legged robot, Switzerland)](https://grand-tour.leggedrobotics.com/) | legged robot, many terrains | 12 | Point clouds, not depth images: Hesai XT-32 (stated accuracy 0.01 m, range 0.05 to 120 ... | Project page: "Creative Commons ... | open download | 2.68 TB storage on Hugging Face. For ... | yes, twice |
| 23 | [ROPE (real part of Omni6DPose)](https://github.com/Omni6DPose/Omni6DPoseAPI) | close-up, objects, people | unknown | Object meshes from two scanners, EinScan H2 and Revopoint POP 3. Camera poses come from ... | MIT license (repository text: 'This ... | open download | 363 scenes, about 500 MB each, about ... | yes, twice |
| 24 | [Wild6D](https://github.com/oasisyang/Wild6D) | close-up, objects, people | unknown | iPhone front depth camera. The sensor is not named. Accuracy: Not stated. Unknown. ... | MIT License file in the repository; the ... | open download | 5,166 videos, over 1.1 million images; ... | yes |
| 25 | [MuSHRoom](https://zenodo.org/communities/mushroom) | indoor | 10 | Faro Focus 3D X130 tripod laser scans (4 to 10 positions per room), meshed, then rendered ... | cc-by-4.0 (licence id on each of the ... | open download | Reference depth 3.85 GB (one archive ... | yes, twice |
| 26 | [Rohbau3D](https://doi.org/10.60776/ZWJFI4) | indoor construction sites, 360 degrees | 14 | FARO Focus M70 terrestrial laser scanner. Accuracy: 2 mm at 10 m, 3 mm at 25 m ... | CC BY 4.0 (archive record) | open download | 359.5 GB in 305 files, none restricted | yes |
| 27 | [SpatialArena, own captured scenes only](https://huggingface.co/datasets/mvp-lab/SpatialArena-Dataset) | indoor and outdoor on foot | 14 | Two versions per image in MonoDepth, VideoDepth and MVRecon: sparse LiDAR depth (folder ... | "Spatial Arena is released under CC ... | click-through licence | 146.4 GB for the five Spatial Arena ... | yes, twice |
| 28 | [ROVR Open Dataset](https://github.com/rovr-network/ROVR-Open-Dataset) | driving | unknown | Car laser, projected into the camera. Accuracy: The list gives about 2 cm. I could not ... | Conflict. README: CC BY-NC-SA 4.0 for ... | form or request | 1,363 clips of 30 s (1,296 + 67); about ... | yes |
| 29 | [USGS drone surveys (ScienceBase, Woods Hole)](https://www.sciencebase.gov/catalog/item/67c9df85d34ed3737708ca1a) | aerial | 8 | Laser point cloud in map coordinates; planar z must be rendered. Mapper Plus releases use ... | "Creative Commons CC0 1.0 Universal ... | open download | 0.35 to 32.4 GB of products per release ... | yes, twice |
| 30 | [MuSoHu](https://doi.org/10.13021/ORC2020/HZI4LJ) | helmet walks | 12 | Velodyne VLP-16 laser on the helmet. Depth must be projected. Accuracy: Not stated. ... | CC0 1.0 (dataset record) | open download | 1,043.8 GB, 384 files; about 50 km, 10 ... | yes |
| 31 | [NAVI](https://github.com/google/navi) | close-up, objects, people | unknown | 36 objects scanned at true size (EinScan-SP and Pro HD), aligned to each photo by hand, ... | Data: CC BY according to the paper ... | open download | v1.5 30 GB, v1.0 16 GB, one archive each | yes |
| 32 | [RPX](https://huggingface.co/datasets/IRVLUTD/RPX) | tabletop objects | 20 | D435 active stereo sensor. Accuracy: No laser check. The paper says D435 depth may be ... | CC BY 4.0 (dataset card) | open download | 368 GB, 100 scenes | yes |
| 33 | [StereOBJ-1M](https://sites.google.com/view/stereobj-1m) | close-up, objects, people | 11 | Object meshes scanned with an EinScan Pro 2X Plus, stated accuracy 0.04 mm. Fiducial ... | Creative Commons 4.0 License (the link ... | open download | 393,612 stereo frames and 1.5 million ... | yes, twice |
| 34 | [InLoc with WUSTL indoor scans](http://www.ok.sc.e.titech.ac.jp/INLOC/) | indoor | 2 | FARO Focus 3D, about 44 million coloured points per scan; the scan paper claims ... | "Open Database License: ... | click-through licence | cutouts 366 GB, scans 160 GB, iPhone ... | yes, twice |
| 35 | [SkyLume](https://huggingface.co/datasets/vavaw/SkyLume) | aerial | unknown | DJI Zenmuse L2 drone lidar, plus a mesh made from photos guided by the lidar. Accuracy: ... | Repository field 'other': research ... | form or request | 782.6 GB stored now, 17 files, one zip ... | yes |
| 36 | [JB3D](https://zenodo.org/records/22787920) | aerial | 1 | 5 laser clouds from a DJI L2 on a drone, in the same local metric frame. No depth maps ... | Creative Commons Attribution 4.0 ... | open download | 84.95 GB. Smallest useful subset: ... | yes, twice |
| 37 | [SCRREAM](https://github.com/Junggy/SCRREAM) | indoor | unknown | Rendered from Artec Leo and EinScan-SP scans. Accuracy: unknown (no figure noted). ... | Repo licence file is MIT; no separate ... | open download | Scenes 01-05 59 GB, 06-11 101 GB, human ... | yes |
| 38 | [UseGeo](https://github.com/3DOM-FBK/UseGeo) | aerial | unknown | Drone lidar, about 50 points per square metre. Accuracy: Not stated on the page: unknown. ... | CC BY-NC-SA 4.0 | open download | GB unknown. 829 images (224 / 328 / ... | yes |
| 39 | [Sundre medieval tower, Gotland](https://zenodo.org/records/17121716) | aerial | unknown | Terrestrial laser scanner (Faro). Accuracy: Not recorded: unknown. Convention: No depth ... | CC BY 4.0 | open download | 27.2 GB (Faro scans 4.14, drone photos ... | yes |
| 40 | [Middlebury 2014 and 2021 mobile stereo](https://vision.middlebury.edu/stereo/data/scenes2021/) | indoor | unknown | Structured light. Accuracy: unknown (not stated on the page). Convention: Disparity. Z = ... | unknown (none stated) | open download | unknown (an all.zip exists) | yes |
| 41 | [Redwood Indoor LiDAR-RGBD](http://redwood-data.org/indoor_lidar_rgbd/) | indoor | 5 | FARO laser. Accuracy: unknown (no figure read). Convention: unknown (render from the scan ... | Public domain, per the site, which asks ... | open download | unknown | yes |
| 42 | [XYZ-IBD](https://huggingface.co/datasets/bop-benchmark/xyzibd) | close-up, objects, people | unknown | PhoXi scanner, DLP structured light, D415 stereo. Accuracy: Authors claim sub-millimetre ... | CC BY-NC-SA 4.0 | open download | 82.3 GB; real parts are val 7.71 GB and ... | yes |
| 43 | [InCUBE Santa Chiara (Trento)](https://zenodo.org/records/23686802) | indoor | unknown | Laser scan. Accuracy: unknown. Convention: unknown (must be rendered) | CC BY 4.0 | open download | Laser 7.46 GB, panoramas 0.33 GB, ... | yes |
| 44 | [GeoPose3K](https://cphoto.fit.vutbr.cz/geoPose3K/) | aerial | unknown | Rendered from a terrain model. Accuracy: Not stated. Near depth is wrong because trees, ... | unknown (no dataset licence on the page) | open download | 38 GB archive (40.1 GB by file header) | yes |
| 45 | [A Large Dataset of Object Scans (Redwood 3DScan)](http://redwood-data.org/3dscan/) | close-up, objects, people | unknown | PrimeSense structured light. Accuracy: Not stated. Unknown. Convention: 16-bit PNG, ... | Public domain (stated on the project ... | blocked | About 4 TB, 10,933 scans, one zip per ... | yes |
| 46 | [YCB-M (YCB-Multicam)](https://zenodo.org/records/2579173) | close-up, objects, people | unknown | Structured light, active stereo and time of flight. Object poses allow re-rendered depth. ... | CC BY 4.0 | open download | 15.8 GB, one archive per camera; 49,294 ... | yes |
| 47 | [Eyeful Tower](https://github.com/facebookresearch/EyefulTower) | indoor | unknown | Mesh from photos (Metashape). Not laser. Accuracy: unknown. Convention: unknown (must be ... | MIT (repo licence) | open download | 1K JPEG versions of all scenes 14.1 GB; ... | yes |
| 48 | [RoboCap LiDAR-100](https://huggingface.co/datasets/BitRobot/RoboCap-LiDAR-100) | close-up, objects, people | unknown | Solid-state LiDAR, 320x240 range image, about 125 x 89 degrees, 10 or 30 Hz. Accuracy: ... | CC BY-NC 4.0 plus the publisher's ... | form or request | 3.40 TB; 1,964 episodes, 50 hours; ... | yes |
| 49 | [MCD (Multi-Campus Dataset)](https://mcdviral.github.io/) | campus robots and vehicles | 3 | Ouster and Livox LiDAR, plus survey-grade maps of each campus. Accuracy: Maps called ... | CC BY-NC-SA 4.0, 'intended for ... | open download | About 15 to 42 GB per recording, one ... | yes |
| 50 | [LayeredFlow (real benchmark)](https://layeredflow.cs.princeton.edu) | close-up, objects, people | unknown | Marker tags triangulated with the calibrated stereo pair, so true scale at tag corners ... | Data licence not found. The code ... | unknown | One Google Drive file; size not stated; ... | yes |
| 51 | [MicroDepth](https://zenodo.org/records/23793900) | close-up, objects, people | unknown | PhoXi XS structured-light scanner moved on a calibrated stage. Accuracy: Mean step error ... | CC BY 4.0 | open download | 13.5 GB main file, 16.5 MB supplement; ... | yes |
| 52 | [WildDepth (wild animals)](https://yunshin.github.io/WildDepth/) | animals, zoom lens | 3 | Livox LiDAR projected into each frame as 16-bit PNG, sparse, 0 = no return. Bubye README: ... | cc-by-4.0 on all five Zenodo records | open download | 195.7 GB in five Zenodo records: 48.4 ... | yes, twice |
| 53 | [ARKitTrack](https://github.com/lawrence-cj/ARKitTrack) | close-up, objects, people | unknown | Phone LiDAR processed by the phone's own software, 256x192. Accuracy: Not stated. ... | MIT License on the repository; no ... | click-through licence | 300 sequences, 229,700 frames; GB not ... | yes |
| 54 | [TERN Dronescape](https://portal.tern.org.au/metadata/TERN/6f06238f-8fbf-4306-8131-3b74729e1fc4) | aerial | 244 | Drone lidar (Zenmuse L2) with a D-RTK2 base. Accuracy: Not stated. Convention: No depth ... | CC BY 4.0 | unknown | unknown | yes |
| 55 | [MUSeg: multimodal semantic segmentation dataset for underground mines](https://doi.org/10.6084/m9.figshare.28749098) | underground mines | 6 | Azure Kinect time of flight in NFOV unbinned mode, 'Native SDK alignment' to colour ... | Creative Commons Attribution 4.0 ... | open download | 1.49 GB, one zip (1,490,901,809 bytes) | yes |
| 56 | [NEON snow depth and understory phenology images (DP1.00042.001), served by PhenoCam](https://data.neonscience.org/data-products/DP1.00042.001) | Real fixed-camera photos of ground ... | 47 | No depth map. Three staff gauges per site are described in NEON.DOC.001882. The 2.0 m ... | CC BY 4.0 | open download | Years of repeated frames from 47 sites; ... | yes |
| 57 | [GOOSELoc (with GOOSE and GOOSE-Ex, one family)](https://huggingface.co/datasets/Skyy93/GOOSELoc) | off-road driving | 256 | 128-beam Velodyne LiDAR, one sweep per scene. Accuracy: unknown. Calibration is marked ... | Ground data CC BY-SA 4.0; aerial photos ... | open, but blocked | 79.5 GB: cameras 40, LiDAR 26, aerial ... | yes |
| 58 | [OSDaR23 (rail)](https://data.fid-move.de/dataset/osdar23) | rail | unknown | Several lasers on the rail vehicle. Accuracy: unknown. Convention: Point clouds in ... | The list says CC BY-SA 3.0 DE. I could ... | unknown | 45 short sequences, 1,534 multi-sensor ... | yes |
| 59 | [NASA G-LiHT](https://glihtdata.gsfc.nasa.gov/files/G-LiHT/) | aerial | 51 | Two Riegl VQ-480i laser scanners on the same aircraft, up to 12 points per square metre, ... | unknown (no named licence). The Data ... | unknown | Total not stated. Two photos measured ... | yes, twice |
| 60 | [Images&PointClouds Cultural Heritage Dataset](https://zenodo.org/records/14626611) | outdoor on foot and indoor (heritage ... | 5 | Point cloud only. It is a Metashape reconstruction from these same photos, not the laser ... | Creative Commons Attribution 4.0 ... | open download | 31.28 GB in 5 RAR5 files | yes |
| 61 | [D4D (Dresden Dataset for 4D Reconstruction)](https://doi.org/10.25532/OPARA-1033) | close-up, objects, people | unknown | Zivid 2+ M60 structured light, joined to the endoscope by optical tracking. Accuracy: ... | CC BY 4.0 reported by the first agent ... | not available yet | unknown; 98 main clips and 30 ... | yes |
| 62 | [IRIS (Industrial Room In Saclay)](https://zenodo.org/records/18671364) | indoor | 1 | 67 Z+F 5016C laser stations, more than 2.1 billion points, E57 files. The record says all ... | cc-by-nc-nd-4.0 | open download | 52.3 GB in total: photos 9.9 GB, scan ... | yes |
| 63 | [HouseCat6D](https://sites.google.com/view/housecat6d/dataset) | Household objects in a laboratory, ... | 1 | Objects scanned with an EinScan-SP structured-light scanner. Object pose from a tracked ... | CC BY 4.0 | open download | 275,192,809,670 bytes in 6 zips: ... | yes |
| 64 | [WideDepth benchmark (indoor, many lenses)](https://huggingface.co/datasets/IlyaInd/WideDepth) | indoor, unusual lenses | 1 | Survey laser scanner. Accuracy: 1 to 2 mm; about 1 mm at 10 m. Convention: Dense depth ... | None stated on the card or in the paper | unknown | 46.6 GB, 33,257 files | yes |
| 65 | [REAL3EXT](http://lttm.dei.unipd.it/paper_data/real3ext/) | indoor | unknown | Line laser, seen from the left ZED view. Accuracy: unknown (not given). Convention: ... | unknown (none stated) | unknown | unknown | yes |
| 66 | [MAROON](https://zenodo.org/records/18254440) | close-up | 1 | Reference: Agisoft Metashape from the 5 DSLRs, as mesh and per-photo depth TIFs with ... | cc-by-nc-4.0 | open download | 194.15 GB in full. Useful parts: meta ... | yes |
| 67 | [LivingBIM](https://zenodo.org/records/17934615) | indoor (academic building with ... | 1 | One merged coloured point cloud per room (.pts: x, y, z in metres to 1 mm, intensity, ... | cc-by-4.0 | open download | 15.2 GB in 9 archives. Needed parts ... | yes |
| 68 | [SZU-Campus-GLVI](https://zenodo.org/records/20604186) | unusual lens (fisheye), outdoor on a ... | 1 | Livox Mid-360 points, metres, 'Measurement Error < 0.02 m' and 100 m range (README). ... | CC BY 4.0 (GitHub page: 'Dataset: CC BY ... | open download | 38.83 GB in 13 zips plus ... | yes |
| 69 | [Pix3D (IKEA furniture part)](https://github.com/xingyuansun/pix3d) | Web photos of furniture in real rooms ... | unknown | No metric value in the dataset. Models are normalised and the paper says many CAD models ... | Creative Commons Attribution 4.0 ... | open download | 3,783,261,880 bytes. 10,069 images, of ... | yes |
| 70 | [Fengtai Wanda Plaza indoor localisation set](http://vision.ia.ac.cn/Faculty/wgao/data_code/data_indoor_localizaiton/data_indoor_localization.htm) | indoor | unknown | Scanner depth panorama of 1024x512. The 8192x4096 depth is filled in by the authors' ... | unknown (none; footer says All Rights ... | unknown | unknown. 679 panoramas, 2,664 phone ... | yes |
| 71 | [OutcropDepth](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/UY2DLQ) | rock faces, drone and hand-held | 23 | 64-bit float TIFF rendered from manually refined SfM-MVS reconstructions, dense. The ... | Creative Commons Zero v1.0 Universal ... | unknown | 617.2 GB in 273 files (270 zip files, ... | yes |

### Details, fresh test

**1. MAN TruckScenes** ([page](https://registry.opendata.aws/man-truckscenes/))
- Places: 747 scenes with a public position: 454 places over 500 m apart, 330 over 1 km (after the pick rule), 210 over 2 km, 105 over 5 km. Mostly motorway (252 of the 330), southern Germany; 50 rural, 14 residential, 11 city, 2 parking, 1 other. The 78 places that are not motorway lie in 57 map cells of 5 x 5 km (50 to 57 if the grid is moved); all 330 lie in 162. The pick was rebuilt from the public tables on the Mac with the same result. Three of the 78 places (one parking, one residential, one city) are no longer to be scored, because a format check of ours read their laser points and photo edges before registration (decision D57): 75 places in 55 map cells are left.
- Cameras: Four cameras, 1928x1208, 120 x 73 degrees, high up on a truck. Released with distortion removed (pinhole) and cropped. Calibration supplied. The photos are already straightened: 1980x943, 640 pixels, but the lens axis is at (960, 520), not at the photo middle (990, 471).
- Depth: Six lasers: two Hesai Pandar64 (200 m) and four Ouster OS0 (35 m). Accuracy: Laser range error is not stated. Camera-laser fit is described as pixel level. Position accuracy 0.01 m. Convention: Point clouds in metres, nuScenes file format. Project into the camera. Every laser point has its own time stamp (file header and paper). Each corner module holds a front camera, a back camera and one Hesai Pandar64: LIDAR_LEFT is 0.13 m from CAMERA_LEFT_FRONT, LIDAR_RIGHT 0.14 m from CAMERA_RIGHT_FRONT. The three roof lasers are Ouster OS0, 1.1 to 1.2 m higher, rated only 35 m on dark targets.
- Licence: CC BY-NC-SA 4.0
- Overlap and models: None found with our sets. No GPS check was run. Models: Not named in any of the five model papers (text search).
- Privacy: unknown
- Size: 747 scenes of 20 s. v1.2: mini 9.6 GB, trainval about 560.7 GB in 7 zips, test 143.8 GB.
- **Fault in the makers' data, seen in 3 scenes (D112, `experiments/X6_claim1/fault_hunt/trucks_judge.md`):** the photo was taken later than its time stamp, measured against the laser's stamps, by an amount that differs per scene: about 30, 20 and 0 ms. The truck and other cars move on in that time, so near things lie beside their laser points: on average 3 to 6 pixels, at most 31, in the two late scenes. No table of the makers shows the delay, so it cannot be corrected from their documents. Why it happens and how many of the other scenes have it is not known.
- Seen in the files: The format is as described; the fit of laser and photo is NOT confirmed (see the fault above). Our first check on 3 places, numbers only, called the fit good because laser edges lay within one 8-pixel cell of photo edges in 10 of 12 views. That check was too coarse to see the fault. Still valid: the merged laser puts the road at 0.02 to 0.12 m in the truck frame, and the cameras are 2.1 m up. All four cameras are one type: 1980x943, focal length 640 pixels, about 114 degrees wide. The truck body may show in the laser and must be masked.
- Why this rank: The largest open laser test: 330 places, no owner action. Weak point: mostly motorway, so one kind of scene.

**2. Wanderland** ([page](https://huggingface.co/datasets/ai4ce/wanderland))
- Places: 335 released scenes, all in New York City and Jersey City (homes, business districts, streets, plazas, campuses; indoor and outdoor). Scene IDs are opaque and no location is published, so how many are truly separate is unknown.
- Cameras: Two synced 4K fisheyes over 180 degrees on a handheld MetaCam Air scanner (released fisheye JPGs are 1920x1080). Fisheye calibration with k1-k4. One evaluation-ready scene also has 1600x1600 pinhole images, f=800, 90 degrees. v2 scenes have fisheye only, from a newer scanner (MetaCam Air2). The three photos taken per scene are the makers straightened ones (800x800, 90 degrees), all from the left camera and the first part of the walk; a 65 degree cut is 510x382. The raw fisheye twins have four lens terms per photo. The lens table always says 3040x4032, but the stored photos come in three sizes (file headers of all 169 scenes): 3040x4032, 1520x2016 and 760x1008. A 65 degree cut is about 1516, 760 or 380 pixels wide; of the 168 scenes to be scored, 45, 72 and 51 have these sizes. Scale the lens values to the stored size. On the opened scene, the raw photo and lens terms rebuild the straightened one (correlation 0.98 to 0.99).
- Depth: Livox Mid-360 laser + motion sensor + RTK satellite position, fused by closed software. Depth must be projected from the laser cloud. Accuracy: Not independently checked. The paper claims millimetre level; the scanner maker's own page says centimetre level. Use the centimetre figure. Convention: No depth maps; metric cloud (metres) plus poses and intrinsics. We choose planar z when we project.
- Licence: Apache-2.0 (dataset card)
- Overlap and models: None with our sets by city. Argoverse 2 did not drive in New York. Models: Finder found it in none of the five papers. I did not re-read those papers. Our train_overlap file does not name it.
- Privacy: unknown
- Size: 1,149 GB in all; taken: 145.4 GB
- **Fault in the makers' data, seen in 1 scene (D112, `experiments/X6_claim1/fault_hunt/walk_judge.md`):** the filed camera places are 55 to 68 mm off against the makers' own laser cloud, by a shift that is fixed to the scanner. Photos and filed poses alone show it too, without the laser. Added to that are about 10 ms of time and a read-out of about 29 ms per photo. At a focal length of 900 pixels the shift moves points by about 100 pixels at 0.6 m and 6 pixels at 10 m. Probable cause, not proven: the step between motion sensor and laser was left out. Other scenes were not measured.
- Seen in the files: The format is as described on one scene, which is marked never to be scored; the fit of laser and photo is NOT confirmed (see the fault above). Our first check said that the overlay lines up. That was wrong for near things: it was judged by eye. Still valid: laser depth in metres, camera 1.2 to 1.3 m above the floor. Use the `sparse/0` poses, not `transforms.json`. Points behind near surfaces show through and must be filtered. Taken: 169 of 188 places, one scene each, chosen by a fixed rule before viewing (`picked_places.json`).
- Why this rank: OPEN, laser, homes to plazas, seconds to fetch per scene. 335 scenes; grouped by capture time they are 121 places (gap over 60 min) to 188 (over 10 min). An estimate, since no location is published.

**3. Ropedia Xperience 2 (public release)** ([page](https://huggingface.co/datasets/ropedia-ai/Ropedia-Xperience-2))
- Places: 404 scans, not 404 homes. Counted from the clock in the scanner photo names and the calibration of each scanner: 10 scanners, 21 days (2026-08-25 to 2026-09-28). By decision D49 it stays closed as fresh indoor data and is not used in claim 1. All scanners pooled, a gap over 60 min starts a new group: 56 groups (46 with home rooms only); gap over 30 min: 86; day and clock hour: 122; each scanner alone, 60 min: 222. The crews work side by side: half of the scans overlap another scan in time, and on several days all scanners start within minutes, so they are often in one building. The head-camera clock is wrong for 199 of 419 recordings (it starts at 2026-03-24 21:47), so the capture_date in the published table must not be used for grouping.
- Cameras: Scanner: in both scenes opened, 3 cameras in COLMAP: 1 PINHOLE 1536x2048 (f about 958 to 968 px) and 2 OPENCV_FISHEYE 4928x6144 (f about 1745 px, 4 distortion terms), with intrinsics per scene and metric poses. The paper says two fisheye and two wide-angle cameras. Separate head rig HOMIE Gen 2: 4 fisheye cameras, released only as undistorted pinhole keyframes with intrinsics and poses in their own SLAM frame.
- Depth: No depth maps shipped. Handheld LiDAR mesh (mesh.obj) and a dense point set share one metric frame with the scanner photos, so planar z can be rendered. Scan accuracy is not stated. My projection of the laser points into two photos of one bathroom lined up with wall corners, ceiling edge and shelf, and the room size was plausible in metres. The mesh and point cloud in the mapping folders belong to the head-rig recording, not to the scan. The head rig's stereo depth described in the paper is not in the release.
- Licence: CC BY-NC 4.0 (page: 'CC BY-NC 4.0: free for research and other non-commercial use with attribution'; tag cc-by-nc-4.0) ([source](https://huggingface.co/datasets/ropedia-ai/Ropedia-Xperience-2))
- Overlap and models: No overlap found with our used, seen or reserved sets. Its name does not appear in the text of the five model papers. Same maker as Xperience-10M (egocentric video).
- Privacy: Private homes and public places. The page offers removal on request. No blurring statement found.
- Size: 1.95 TB. By kind: scanner photos 1,470 GB, head-camera keyframes 178 GB, scan meshes 48.7 GB, splats 43.5 GB, masks 29.9 GB, COLMAP models 28.6 GB. Smallest useful subset: all meshes and COLMAP models (77 GB) plus about 20 scanner photos per scene pulled from the zips by range request (roughly 4 to 16 GB).
- Seen in the files: Opened two COLMAP zips: cameras.txt, images.txt (world-to-camera), points3D.bin with 67,523 points in the small scene. mesh.obj starts '# Created by Open3D', 1,353,364 vertices with colour. Photo sizes match cameras.txt for the pinhole camera (1536x2048). How to check its size without a depth model, neither run yet: (1) fit the laser scan to the head camera own 3D map of the same room (the recordings are public; the head camera gets its size from a calibrated camera pair and motion sensor) and read the scale of the best fit; (2) project posed scanner photos onto the floor plane and compare the tile spacing with standard tile sizes (600 or 800 mm); (3) compare scans of the same home by two scanners, for repeatability only.
- Not known: Scan accuracy; home identity per scan; grade (Perfect, Usable, Reuse) of each released scan; country (recording clock is UTC+8); mesh quality on glass, which the protocol says was covered where possible.
- Why this rank: OPEN and indoor: 404 hand-held laser scans, mostly homes, with calibrated photos. The cautious count is 56 separate groups, which is under the mark of 70 in decision D41; the count per scanner is 222. No accuracy is stated for the scans. Fresh test, never training.

**4. SYNS (Southampton-York Natural Scenes)** ([page](https://syns.soton.ac.uk/))
- Places: Counted from all 92 public scene pages. 74 records have registered 688x1032 stereo photos + depth; they carry 56 distinct titles, and grouping their published GPS positions at 20 m also gives 56 (54 at 150 m: two Shirley gardens are 62 m apart, Adhurst farm and forest 136 m apart). All 92 records together have 72 distinct titles, usable only through panorama + point cloud. All within about 40 km of Southampton, UK.
- Cameras: One rig: 2x Nikon D5200, 35 mm f/2D lenses, 63 mm baseline through mirrors, static tripod at 1.65 m. One intrinsics file per camera, not per image. Read from the left file: 6000x4000, fx 9217.9, fy 9214.1, cx 2984.5, cy 1940.3 (36.1 degrees wide), so fx is about 1585 at 1032x688. Photos are supplied undistorted. Also SpheroCam HDR 360x180 degree panorama, 5400x2700. The registration step searched the field of view around the nominal value for each view, so a view's true focal length may differ slightly from the file.
- Depth: Leica ScanStation P20 laser scanner. Site: range accuracy 0.4 mm to 9 mm at 100 m, maximum range 120 m; paper: about 1 mm RMS measured between 2.5 and 50 m. Points are projected into the left photo with a camera pose fitted to matched features. Dense; NaN where there is no return. Planar z or ray distance is not stated anywhere (the page only says colour gives range).
- Licence: "TERMS OF WEBSITE USE": "non-exclusive, limited, revocable licence"; material may be reproduced for "academic, commercial and/or personal use" with the credit "(c) October 2016 SYNS Dataset". No standard licence name
- Overlap and models: SYNS is not named in any of the five model papers, for training or testing. SYNS-Patches (1,175 crops of 1242x376 from the PANORAMAS of all 92 scenes) is the test set of the Monocular Depth Estimation Challenge, so the places are publicly known; the Nikon photos are different images of the same places. No place overlap with our used, seen or reserved sets.
- Privacy: No privacy statement for the photos. Exact GPS of private gardens is public, and people and cars can appear. Registration asks for user name and e-mail, a GDPR tick box and a reCAPTCHA; confirmation comes by e-mail.
- Size: Per-scene sizes are public. Stereo LiDar 688x1032 (depth + stereo photos + masks): 6.1 GB for all 74 records, 4.6 GB for one record per place. All files of all 92 records: about 165 GB (mostly raw NEF, about 1 GB per scene)
- Seen in the files: None: files need the account.
- Not known: Depth convention; registration error of the stereo product in pixels (page admits occasional false matches); exact number of views kept; whether files download without login (not tried).
- Why this rank: The best-measured outdoor test: survey laser, random places, 56 of them in the ready stereo product (6.1 GB); 69 places in all if the panoramas are used too.

**5. Realsee3D (real part only)** ([page](https://dataset.realsee.ai/))
- Places: 1,000 real homes: 917 with one floor, 64 with two, 19 with three (repository metadata page). The agreement describes the real part as samples of new homes and showrooms, so lived-in clutter may be rare. City or country not stated. The 9,000 synthetic homes are not counted.
- Cameras: One device type, Realsee Galois P4 on a tripod. Equirectangular colour panoramas, typically 1600x800, stitched from several fisheye photos; the original fisheye photos are not listed. No lens file is needed because the panorama model is known. A 90-degree pinhole view cut from 1600x800 is only about 400 to 500 pixels wide. Metric pose (4x4 camera-to-world) per viewpoint. Top and bottom are blind; a mask is supplied and the authors' script drops 30 degrees at each pole.
- Depth: The device's own laser scanner, merged and projected into the panorama with calibrated camera-to-laser extrinsics. 16-bit PNG at panorama size; metres = pixel value / depth_scale.txt; 0 is invalid. RAY DISTANCE, shown by the authors' generate_pcd.py. SPARSE for the real part (stated in the repository and paper). Maker's figure for the P4: measurement error under +/-10 mm from 0.1 to 15 m, which is about 0.6 percent at the real part's mean depth of 1.68 m. The paper itself warns that real captures contain noise and camera calibration errors.
- Licence: "REALSEE OPEN DATASET END USER LICENSE AGREEMENT" (last updated November, 2025). Non-commercial, revocable. The code only is PolyForm Noncommercial 1.0.0. The Zenodo record says cc-by-4.0 but holds only a 9 MB copy of the code repository, not the data.
- Overlap and models: None found with our used, seen or reserved sets. None of the five models lists it. Argus (Realsee's own model) was trained on 90 percent of the scenes.
- Privacy: Private homes and showrooms. The agreement forbids trying to find the address or owner, or combining the data with other data in a way that could re-identify people or property. No statement on faces found.
- Size: unknown. Not stated on the site, repository or paper. Smallest useful subset: a few viewpoints from each of 150 to 300 real homes, but the download layout is only shown after approval.
- Seen in the files: None yet.
- Not known: Total size, city or country of homes, time to approval, whether single homes can be fetched, measured colour-to-depth alignment error.
- Why this rank: 1,000 real homes with laser depth: the best indoor test, if the owner accepts the agreement. Second check: Licence name found and the full agreement read. Its definition of derived information includes models trained on the data, which stay under the same non-commercial terms. It also asks for indemnity and arbitration in Hong Kong. Depth convention settled as ray distance. Real depth is sparse, not dense. Resolution 1600x800 confirmed. Accuracy found on the maker's page https://www.realsee.ai/products/realsee-galois-p4-1

**6. New England Terrestrial Laser Scan Data 2023 (WFSI Data Portal, USDA Forest Service)** ([page](https://portal.wfsi-data.org/view/doi:10.60594/W4ZK56))
- Places: 73 plots in the crosswalk file (61 Maine, 12 New Hampshire) and 74 scans. I recomputed the distances: nearest neighbour 12 m to 3.8 km, median 157 m. Merging plots closer than 100 m leaves 58 groups; closer than 300 m leaves 37. All lie in two study areas. 7 plots are coded as non-forest (open field) and several are coded open canopy, so it is not all closed forest.
- Cameras: One device: Leica BLK360 Gen1 with three calibrated HDR cameras. Exported as a 4096x2048 equirectangular panorama (checked on 2 files). That is about 11.4 pixels per degree, so a 90 degree crop at native sharpness is only about 1300 pixels wide. The cone below the scanner is black. Pose is the scanner pose.
- Depth: Time-of-flight laser, organised PTX text grid (header read: 5484 columns x 2700 rows, identity pose) with x y z intensity R G B in the scanner frame, so depth is ray distance. Near dense; sky and no-return cells are zeros. The Leica manual in the archive states range accuracy 4 mm at 10 m and 7 mm at 20 m, and 3D point accuracy 6 mm at 10 m and 8 mm at 20 m, one sigma, range 0.6 to 60 m. Panorama and scan come from the same tripod position.
- Licence: This work is licensed under the Creative Commons Attribution 4.0 International License. ([source](https://portal.wfsi-data.org/catalog/d1/mn/v2/object/doi:10.60594/W4ZK56))
- Overlap and models: Not in the five models' lists; not used, seen or reserved. No place overlap found.
- Privacy: Forest and field plots; no people in the 2 panoramas I viewed; no privacy statement
- Size: 36.41 GB for 74 PTX scans (362 to 551 MB each), 75.3 MB for 74 JPG panoramas (0.51 to 1.25 MB each), plus 74 small CSV files. Sizes read from the server for all 222 files.
- Seen in the files: Read PTX headers and 14 slices of 260 KB from scans ZA-01 and NI-01 and compared scan colour with the panorama: best yaw 3072 px and vertical shift 1 px in both, correlation 0.961 and 0.925, against 0.15 or less at the three other quarter turns. Viewed both panoramas (open field and forest edge). Smallest useful subset: one scan per 100 m group, about 28 GB, or byte ranges of the column-ordered text for single crops.
- Not known: Whether the mapping holds on all 74 scans (3 of 74 checked in total). Branch motion between photo and laser pass. Parallax between camera and laser close to the scanner. Scan FE-31 has no coordinates.
- Why this rank: OPEN laser scans with a 360-degree photo from the same instrument: 58 forest plots more than 100 m apart (37 if 300 m apart), all in two study areas. Small: 36 GB.

**7. SNAPMe (food photos with a sizing marker, taken by 95 people)** ([page](https://agdatacommons.nal.usda.gov/articles/dataset/SNAPMe_A_Benchmark_Dataset_of_Food_Photos_with_Food_Records_for_Evaluation_of_Computer_Vision_Algorithms_in_the_Context_of_Dietary_Assessment/24856449))
- Places: 95 participants, confirmed from the archive: the link table has 95 subject IDs, and the before and after folders each link to 95 subject folders. One home each is an assumption. Recruits had to eat at least 50 percent of meals at home, and the paper says restaurant food was under-represented on purpose. One sampled person used at least two different surfaces, so group by participant.
- Cameras: Participants' own phones, mostly unknown. In 40 readable photos from 2 participants, 7 had camera tags: iPhone X (4.0 mm, 29 mm equivalent), iPhone 13 Pro (5.7 mm, 27 mm), iPhone XR (4.25 mm, 26 mm, full 4032x3024). Most others are 800x800 with no camera tags.
- Depth: No depth map and no measured distance. The paper states a checkerboard marker with squares of 0.75 x 0.75 in, 1.5 x 1.5 in overall (38.1 mm). Markers were mailed to participants by the study team, so they were not printed at home. It gives metric size on the table plane. Participants were asked to shoot from about 18 in (0.46 m) at 45 degrees; the real distance was not recorded.
- Licence: CC BY-SA 4.0 ([source](https://api.figshare.com/v2/articles/24856449))
- Overlap and models: No overlap found with used, seen or reserved sets. Not in the five models' lists in the rules file.
- Privacy: Coded participant IDs linked to food records; parts of homes visible. No GPS tags in the sample. The dataset page says it should not be used to train models, so use it for testing only.
- Size: One tar.gz, 2,034,227,035 bytes; page states 3,311 photos. The archive cannot be read out of order, so take the whole file. Useful part: about 2,900 before and after photos of unpackaged food.
- Seen in the files: Read the first 16 MB of the archive: README, full link table, folder links for all photos, and 42 photo files. Viewed 12 photos; the marker was clear in all 12.
- Not known: Share of all photos with a visible marker (the study accepted some without one); position of the 800x800 crop; marker print tolerance; true number of homes; some files named .jpeg are HEIF.
- Why this rank: The best close-range set for many homes and phones: 95 people photographed food beside a marker of known size (38.1 mm). It gives metric size on the table plane only, not a depth map, and most photos were cropped by the app, so the image centre is unreliable.

**8. Pumpire-6k (tape-measured point pairs, 2026)** ([page](https://pumpire.github.io/))
- Places: 100 scene folders confirmed in the listing; the paper says 40 indoor and 60 outdoor. These are small spots (a table, a wall, some steps), not 100 separate sites. In the 15 scenes I viewed, similar red-brick buildings and lounge furniture recur, which suggests a few neighbouring sites. Locations are not stated, so the number of independent sites is unknown and probably well below 100.
- Cameras: One physical Intel RealSense D435: all 100 scene files carry the same colour intrinsics (fx 905.47, fy 904.39, cx 650.52, cy 382.11, 1280x720, distortion all zero). No poses.
- Depth: Truth is one tape-measured distance per scene between two sticker centres, with pixel coordinates in every frame. Read from all 100 files: 22.0 to 148.9 cm. Tape error is not stated. Aligned D435 depth is included (depth scale 0.001 m) but is sensor quality only; the paper marks 24 scenes where it is unreliable. No dense truth, so there is no z or ray question.
- Licence: apache-2.0 ([source](https://huggingface.co/datasets/Rain729/pumpire-6k))
- Overlap and models: In none of the five training lists, and not in our used, seen or reserved sets. The paper already scores MoGe-2, MoGe-3, UniDepth, UniDepthV2 and MetricAnything on it, so published numbers exist. That is test exposure, not training.
- Privacy: No statement found. No faces in the 15 frames viewed.
- Size: 17.24 GB in 38,502 files, not gated. Smallest useful subset: one rgb.png (about 1.3 MB) plus frame_metadata.json and scene_metadata.json for each of 100 scenes, about 130 MB.
- Seen in the files: Read all 100 scene_metadata.json files and 15 RGB frames (1280x720 PNG, one per scene). Keys: distance (cm), camera_parameters, intrinsics (colour and depth), stream_configurations, anchor_frames_rgb. Frame files hold annotation_points_rgb and distance_cm. Files per frame: rgb, depth, rgb_aligned_depth and two visualisations. I read about 28 MB here (19 MB of images plus an 8.5 MB listing), which is over the 20 MB limit per set.
- Not known: Tape error; locations and number of separate sites; true lens distortion (listed as zero).
- Why this rank: OPEN, close range, tape-measured: 100 set-ups, one known distance each (0.22 to 1.49 m). One camera, and the set-ups come from what looks like a few neighbouring sites, so they are not 100 independent places. In at least one photo the tape itself is visible.

**9. Archaeology Data Service (ADS), UK image archives** ([page](https://archaeologydataservice.ac.uk/))
- Places: Counted from the photo captions of 942 of 943 archives on 2026-12-23: 196 write the rod length in a photo caption (31 or more makers; 2 of them name Oxford in the title), 12 mention a scale without a length, 734 mention neither. 25 of 25 matches read by eye were right; at most 4 archives with shorthand were missed. An earlier guess was about 300. Many of the 734 may still show a rod: in 22 random archives 14 did. Lengths given only in a report cannot be counted, because the report library refuses scripts. Two archives may share a site.
- Cameras: About 20 different cameras in 22 files: iPhone 12 mini, Samsung and Sony phones, Canon, Nikon, Sony A7, Fujifilm X-T2, Pentax K-50. EXIF focal length in 21 of 22 (the other is a film scan). No calibration files.
- Depth: No depth map. Size comes from the rod; caption lengths seen are 0.3, 0.5, 1 and 2 m. Camera to rod distance is not stated. Distance from the rod would be planar z at the rod.
- Licence: Creative Commons Attribution 4.0 International ([source](https://doi.org/10.5284/1106872 (example; the licence is set per archive. Archives without it fall under the ADS terms, limited to non-commercial research and teaching)))
- Overlap and models: No match with the used or seen sets, and not on the lists of the five models. Place overlap risk with the reserved Oxford Spires set: leave out all Oxford archives, for example 10.5284/1147315 (Merton College) and 10.5284/1084718 (Tumbling Bay).
- Privacy: Some photos may show site workers. No separate privacy terms seen.
- Size: 943 CC BY image archives match the search. In 22 random ones: 788 photos, 7 to 196 per archive (median about 25), about 0.4 to 15 MB each. Total not counted.
- Seen in the files: Counts of 943 and 1,668 repeated through DataCite. Opened the file lists of 22 random archives, viewed one photo from each and read its EXIF. Viewed 9 photos from archives 1005007 and 1007772 for twins.
- Not known: Number of separate sites; number of strict twins with and without rod (66 archives have both kinds of caption); whether ADS objects to a large pull.
- Why this rank: OPEN: 196 UK digs and buildings give the length of the scale rod in the caption of a photo (11,733 photos, mostly 1 m and 2 m). Many different real cameras. No depth map, camera distance not stated. Leave out Oxford college digs.

**10. Digital Photo Series / Natural Fuels Photo Series (US Forest Service and University of Washington)** ([page](https://depts.washington.edu/nwfire/dps/))
- Places: 470 sites confirmed (17 volumes, 47 series). Many lie close together: from the site coordinates I estimate about 330 separate places at 1 km spacing and about 235 at 5 km.
- Cameras: Film cameras, scanned. Volume pages state the lens: wide-angle 50 mm for volumes I to X (with IIa, Va, VIa) and XII, 35 mm for XI, 16 to 24 mm for XIII; no page found for Hawaii. Frames are close to square, which suggests medium format film, but the film size is not stated. EXIF names only the scanner in some files.
- Depth: No depth map. The intro page puts the 1-foot (0.3048 m) sign and the pole 30 feet (9.14 m) from the camera. Horizontal or ray distance is not stated, and no accuracy is given. My check of the sign size with a nominal 50 mm lens on a 53 to 56 mm frame gives about 8.2 to 8.9 m, so the 30 feet may be off by 3 to 9%, or the lens or crop differs.
- Licence: unknown ([source](https://www.washington.edu/online/terms/ (no licence on the photo series pages; the university website terms ask for prior written permission for reuse, except where the law allows it)))
- Overlap and models: None found with the used, seen or reserved sets. Not on the lists of the five models.
- Privacy: No people seen in the 13 photos viewed.
- Size: 470 online site photos, one per site. 12 fetched files were 117 KB to 1.3 MB each, so well under 1 GB in total (estimate).
- Seen in the files: Fetched 12 images (all HTTP 200) and viewed 13: the sign is visible in all 13. Sign width is about 3.3% of image width in 8 volumes (spread about 2.6%), but 5.0% in LLP_09 and 5.2% in BG_01, so a longer lens there.
- Not known: Licence; true film size and crop, so focal length in pixels is not known directly; true accuracy of the 30 feet; lens for the Hawaii volumes.
- Why this rank: OPEN page, licence unknown: 470 US forest and range sites, about 330 of them over 1 km apart, each with a 1-foot sign at a stated 30 feet. My own size check gives 8.2 to 8.9 m, so the stated distance may be off by up to 10%.

**11. Zenseact Open Dataset (ZOD), Frames** ([page](https://zod.zenseact.com/download/))
- Places: 100,000 single Frames, 1,473 Sequences of 20 s and 29 Drives in 14 European countries. Far more than 500 separate places if split by position.
- Cameras: One front camera, 3848x2168, 120 degree fisheye, calibration supplied
- Depth: Vehicle LiDAR: Velodyne VLS-128 and two VLP-16, up to 245 m, about 254,000 points per scan. Accuracy: LiDAR range accuracy unknown. Vehicle position about 0.01 m. Convention: Point clouds in metres; project with the fisheye model and choose planar z or ray yourself
- Licence: CC BY-SA 4.0 (home page and licence page; a notice must be shown)
- Overlap and models: None known with our training sets (USA). Germany is included, so frames near Karlsruhe (KITTI) must be checked by GPS. Models: Not named in the five model papers. This is not proof.
- Privacy: unknown
- Size: About 3.4 TB in all (proposer's number). A mini subset exists; its size is unknown.
- Seen in the files: None: both routes need the owner.
- Why this rank: The most places of any test set found: single frames from 14 countries. The number 500 is a lower bound.

**12. InSpaceType** ([page](https://github.com/DepthComputation/InSpaceType_Benchmark))
- Places: 88 different environments (paper), 26 space types. Not proven to be 88 separate buildings.
- Cameras: One camera model: ZED 2i stereo, 12 cm baseline, 120 degree view, 2208x1242. No intrinsics file seen in the evaluation set listing.
- Depth: Stereo depth from the ZED's own on-device software. Not laser. Accuracy: Maker: under 1% to 3 m, under 5% to 15 m. Authors' own check: about 0.8% at 3 m, 2.7% at 8 m, 4.2% at 15 m. Range to 20 m. Convention: unknown (unit and planar z or ray distance not stated where I looked)
- Licence: CC BY-SA 4.0 (stated in the repository README)
- Overlap and models: None found with our sets. Same author group and same camera as UniSIN, which was filmed around a university, so never train on UniSIN if this is a test set. Models: Not listed by any of the five models. UniDepth v1 has a published score on it, so it is a known public benchmark.
- Privacy: unknown
- Size: Sample 167 MB; evaluation set 1,260 image and depth pairs, about 11.5 GB; full set 40K pairs, about 500 GB in 8 parts
- Seen in the files: Sample opened (17 photos): depth in metres; the floor fits planar z better than ray distance; camera about 1.2 to 1.8 m above the floor where the fit is good. The sample has no camera file, so the exact focal length is still missing.
- Not known: Camera parameters per recording; list of which recordings share a place.
- Why this rank: OPEN, 88 indoor environments, but stereo depth from the camera maker, not laser; no list of places.

**13. OpenHeritage3D** ([page](https://openheritage3d.org/data))
- Places: 98 published projects have both ground laser scans and separate ground photos, in 23 countries; 78 of them have no no-derivatives clause. Several are parts of one site (San Marino, Florence, Kilwa, Bagerhat, Chan Chan, Hue, Women's Rights Park), so distinct places are fewer. The 266 in the proposal counts laser-scan projects without usable photos. Counted from 535 of 598 project pages.
- Cameras: Photos from Nikon D810, D750 and D5600, Canon 5DSR, 6D and 5D MkII, Sony A7R IV, Fuji XT2, Phase One, DJI drones and others. NO intrinsics supplied. In the archives opened, a CameraPoses.csv gives x, y, z, heading, pitch, roll per photo but no focal length, and the two ground photos checked (Brandenburg, Mesa Verde) carry no EXIF. Intrinsics would have to be recovered by structure from motion.
- Depth: Survey laser scans in E57, one pose per scan position, mostly gridded; ray distance. No accuracy stated per project (one page gives 1.2 mm mean scan-to-scan error). NOT registered to the photos as supplied: in two of three sites checked (Mesa Verde, Brandenburg) the photo positions and scan positions are clearly not in the same frame; Ancient Corinth looks compatible but is not proven. No depth maps supplied.
- Licence: Creative Commons, set per project. Of 266 published projects with ground laser scans: CC BY-NC-SA 192, CC BY-NC 36, CC BY-NC-ND 34, CC BY-SA 2, CC BY 2 (recounted from the saved project pages). The archive.org copies are marked http://creativecommons.org/licenses/by-nc/4.0/
- Overlap and models: Not in the five models' lists. Overlap with MegaScenes, which we trained on, is real: its scene index names Brandenburg Gate, Fountain of Peirene (Ancient Corinth), Geghard, Salvation Mountain, Chumash Painted Cave, Sixty Dome Mosque, Great Mosque of Kilwa, Nur al-Din Bimaristan, Osun-Osogbo and Waikiki Natatorium. Not found under the spellings tried: Chan Chan, Eshmun, Taos Pueblo, Mesa Verde dwellings, Khayminga, Zilla School, Lyon Martin House, Paphos Castle, An Dinh Palace. Check every site by name.
- Privacy: No statement found. Tourists may appear in photos.
- Size: 226 of the scan entries state a size: 4,255 GB in all, median 8.8 GB. Photo packages run from 0.3 GB to over 400 GB. Archive.org copies: 31 items, 1.94 TB. Smallest useful pilot: the photo ZIP and scan of Khayminga (26 GB), or single photos and single scan positions by range request for Ancient Corinth and Mesa Verde.
- Seen in the files: None: gated.
- Not known: Whether E57 files made after 2018 contain photos (contributor instructions ask for it; only older ones were opened). Whether newer photo packages also contain pose files. Photo alignment error. Licence standing of the archive.org copies, which name CyArk as creator but were uploaded by a private person.
- Why this rank: 78 projects have a ground laser scan, ground photos and no no-derivatives clause. The photos are NOT lined up with the scans, so each site needs alignment first, and some sites (Brandenburg Gate and others) are also in MegaScenes, which we trained on: check each one.

**14. Open Forest Observatory (OFO) drone catalog** ([page](https://openforestobservatory.org/data/drone/))
- Places: Mission centres at least 1 km apart, recomputed from the current mission table: 229 of 687 missions (126 at 5 km, 70 at 20 km). Leaving out withheld missions: 190 at 1 km, 110 at 5 km, 60 at 20 km. Western United States, latitude 33.8 to 48.6, longitude -124.3 to -105.5. 627 of 687 missions are forest focused, so many places but one kind of scene.
- Cameras: 13 sensor entries on 11 aircraft names. Main ones: Mavic 3 Enterprise RGB (301 missions), Phantom 4 RTK (205), Mavic 3 Multispectral RGB (67), Phantom 4 Advanced (44), Zenmuse X7 (24), Phantom 4 Standard (13), S.O.D.A. 3D (10), Zenmuse X3 (7), Zenmuse P1 (7). Widths 4000 to 8192 px. cameras.xml holds initial and adjusted focal length, principal point and distortion (one mission checked: f 3,594 px at 5472x3648). Camera height above ground: median 110 m, 10th to 90th percentile 79 to 139 m.
- Depth: No laser. Metashape mesh and point cloud from the same photos, so aligned with them by construction. Scale comes from satellite positioning: 523 of 687 missions have at least 90% of images with a fixed RTK solution. Accuracy against laser not stated. The mesh is coarse for its area (1.67 million points in mission 000001). Planar z must be rendered.
- Licence: Per mission, as written in the mission table: 'CC-BY-SA 4.0' (546), 'CC BY SA 4.0' (81), 'CC-BY 4.0' (60)
- Overlap and models: No overlap found with used, seen or reserved sets. Not named in the papers of the five models (text search of the local copies).
- Privacy: Forest from the air. The mission table carries contributor names and contact details.
- Size: 9,773 GB of images over 687 missions (sum of file_size_derived in the mission table). Median mission among those not withheld: 9.1 GB.
- Seen in the files: None yet.
- Not known: Depth error against laser; use of ground control points not seen. How many of the 687 table entries have finished photogrammetry (the bucket shows 669 mission folders).
- Why this rank: OPEN, 105 to 296 forest places from drones; depth is photogrammetry, not laser. Second check: The Zenodo record 20835532 now redirects to 25336191, and the table downloads through the API address. Exact totals replace estimates: 687 missions in the table, 669 folders in the bucket (not 672), 1.10 million images, 9.77 TB. Withheld missions: 128 of 687 (18.6%). The rule covers models intended for broad use by the forest mapping community; leaving them out is still the safe choice. Licences are now counted over

**15. TruckDrive (Torc Robotics)** ([page](https://huggingface.co/datasets/Torc-Robotics/TruckDrive))
- Places: 8 US states, 1,261 km2 by the authors' own count. Probably several hundred separate places or more; not counted.
- Cameras: 11 to 15 cameras of 8 MP at truck height, several focal lengths.
- Depth: Several long-range lasers, plus a summed-up ground-truth depth file per scene. Accuracy: 3D data up to 400 m. Camera angle error under 0.015 degrees. Range error of the depth files not confirmed. Convention: Metres. Planar or ray depth not confirmed.
- Licence: TruckDrive Dataset NONCOMMERCIAL License Agreement, Version 1.0 (effective 1 May 2026)
- Overlap and models: US highways. The states should be checked against the Argoverse 2 and DDAD cities. Models: Not named in any of the five model papers (text search).
- Privacy: unknown
- Size: 28.83 TB; 3,828 sequences; about 475,000 samples. One zip per data type and scene.
- Seen in the files: None: gated.
- Why this rank: 8 US states and long range; likely several hundred places.

**16. EgoDepth-Bench** ([page](https://huggingface.co/datasets/genrobot2025/EgoDepth-Bench))
- Places: 37 physical sites: 24 train, 5 validation, 8 test. Confirmed in metadata/sites.json, the shard folders (37 site folders counted) and Table II of the paper. Types: domestic 7, retail 9, hospitality 5, leisure 6, commercial 4, institutional 3, other 3. City or country not stated. All sites share one rig and five participants.
- Cameras: One head-worn rig: 6 global-shutter RGB fisheye cameras, 512x416 JPG, 30 Hz hardware trigger. Each camera has its own double-sphere calibration (fx, fy, cx, cy, xi, alpha) and a metric rig pose T_body_cam. Read from calibrations.json: fx about 163 to 164 px, alpha about 0.57.
- Depth: Planar z (optical axis) of camera 2 in metres, float16 .npy with a boolean mask, already on the RGB pixel grid. It is learned stereo: FoundationStereo on infrared pairs from five Orbbec Gemini 336L modules (95 mm baseline), checked against onboard depth, then fused by taking the nearest value. Average coverage 66.9%. Ball-bar spacing error (499.99 mm bar): median 1.27 mm, P95 6.66 mm; 9.79 mm median and 22.78 mm P95 at 1.2 to 2.0 m. Official scoring uses 0.25 to 2.0 m only.
- Licence: "Creative Commons Attribution-ShareAlike 4.0 International" (dataset card tag cc-by-sa-4.0; full text in the LICENSE file)
- Overlap and models: No place or image overlap found with our used, seen or reserved sets. A name search of the five model papers found no mention. MetricAnything and FoundationGeo trained on the FoundationStereo synthetic set, which is related to the labelling network but is not this data.
- Privacy: No privacy, consent or blurring statement in the README, DATA.md, project page or paper. One of the starter photos I opened shows a second person with an unblurred face.
- Size: 454.75 GB compressed (882.62 GB restored). Train 294.85 GB, validation 63.46 GB, test 96.43 GB. Smallest whole-file subset with all 37 sites (one opening shard per site): 11.3 GB. The 8 test sites alone: 2.42 GB.
- Seen in the files: None yet.
- Not known: Error on shiny, dark or transparent surfaces; consent and privacy handling; country; whether models released after November 2026 train on it.
- Why this rank: Best checked scale at close range, with hands, tools and work surfaces at many real sites. 33 sites is below the 70 needed, so it cannot confirm a claim alone. Second check: Core claims hold. Added or fixed: (1) an unblurred face is present, and no privacy statement exists. (2) The ball-bar figure is optimistic: only 38.8% of localised frames passed the fit checks and were counted. (3) DATA.md says to sign in, but the starter archive downloaded with no login and the API reports gated: false. (4) An 11.3 GB whole-file subset covers all 37 sites. (5) Stored depth goes beyond the scoring ra

**17. LIVE Color+3D Database, Release 2** ([page](https://live.ece.utexas.edu/research/3dnss/live_color_plus_3d.html))
- Places: Number of places not stated. Release 2: the page says 98 stereo sets, the authors' paper says 99 pairs. Release 1: 12 sets. The page says they cover areas around Austin 'including the campus at The University of Texas and the Texas State Capitol', and the 2011 paper names only those two sites, so the number of independent sites may be small. 98 is only an upper limit.
- Cameras: One Nikon D700 mounted on the scanner, mount calibrated by hand in RiSCAN PRO. Lens, intrinsics and stereo baseline are not stated on the page or in the two papers read.
- Depth: RIEGL VZ-400 terrestrial laser scanner. Point clouds projected into the photo with a pinhole model plus lens distortion, giving dense 2D range maps. No accuracy figure given. The page uses both 'range' and 'depth', so planar z or ray distance is unknown.
- Licence: No standard name. "Copyright (c) 2017 The University of Texas at Austin"; permission "without written agreement and without license or royalty fees, to use, copy, modify, and distribute this database" for any purpose, with the notice kept and the source acknowledged
- Overlap and models: Not named in any of the five model papers. No overlap found with our used, seen or reserved sets.
- Privacy: No statement on people in the photos. The form asks for name, title, affiliation, reason and e-mail.
- Size: unknown
- Seen in the files: None: password needed.
- Not known: Size, intrinsics, lens, stereo baseline, number of sites, depth convention, accuracy, depth unit, whether requests are still answered.
- Why this rank: 98 photo pairs with survey laser depth. Second check: 98 scenes should not be read as 98 places: named sites are the UT campus and the Texas State Capitol. The photos are not shown to be 'calibrated' for a user, since no intrinsics are mentioned. Set count is 98 on the page and 99 in the paper. The https address of the UT page timed out twice here; http and the Colorado page work.

**18. OrthoLoC (NeurIPS 2025)** ([page](https://deepscenario.github.io/OrthoLoC/))
- Places: 47 locations in 19 cities, Germany and US. The supplement also says 51 locations, so the count is inconsistent.
- Cameras: Drone cameras, models not named. Images are undistorted; intrinsics and a 6-DoF pose per image.
- Depth: Photogrammetric mesh tied to RTK or hand-marked ground control points. NOT laser. Some control points were read from public orthophotos. Accuracy: Residual control-point RMSE 0.023 / 0.030 / 0.042 m in x / y / z, 0.051 m in 3D. This is a fit residual, not an independent check. Convention: Point map (H,W,3) per image; frame and scale value must be checked on one file, then take camera z.
- Licence: CC BY-NC-SA 4.0
- Overlap and models: Cannot be checked. The authors changed the coordinates at random so that real places cannot be recovered. US cities could meet Argoverse 2 or DDAD; German cities could meet KITTI. Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: 287.3 GB; 16,425 images on the page (16,427 files in the listing)
- Seen in the files: None yet.
- Why this rank: 47 posed places with depth-ready geometry and no form. Good second pool beside OFO because it shows towns and roads.

**19. Vienna Kappazunder mobile mapping 2020** ([page](https://www.data.gv.at/katalog/datasets/9586a616-48e4-46c8-b418-1432f2515407))
- Places: One city, but its whole street network: over 4,600 km, plus Danube Island, some parks and city motorways. 1,371,422 image positions, about one every 3 m. My estimate: well over 500 places more than 500 m apart.
- Cameras: 250 MP panorama, supplied as six flat perspective images with distortion already removed. Focal length, pixel size, position and rotation are given per image. Sensor height above the road is given to 5 cm.
- Depth: Survey laser scanner on the same car. Accuracy: Laser about 2 cm, up to 50 m. 95% of the data is positioned better than 10 cm. Only the first echo is kept, and moving objects can give wrong points. Convention: LAZ point clouds in metres in the Austrian map grid. Project them into each cube face with the given pose. Points come from the whole drive, so hidden points must be removed.
- Licence: CC BY 4.0 (City of Vienna open data)
- Overlap and models: None found. ZüriPano (reserved) is a similar kind of set but another city. MegaScenes may hold some Vienna landmarks; not checked. Models: Not named in any of the five model papers (searched for Vienna and Kappazunder).
- Privacy: unknown
- Size: Whole campaign over 100 TB; you choose an area. The open test part for 2020 is one 5.5 GB zip. The open test part for 2023 is 3.9 GB.
- Seen in the files: None yet; a 5.5 GB test part needs no form.
- Why this rank: A whole city, 4,600 km of streets, under CC BY 4.0. One city only, so its streets are not fully independent.

**20. Q-Spatial++ (the new-photo part of Q-Spatial Bench)** ([page](https://huggingface.co/datasets/andrewliao11/Q-Spatial-Bench))
- Places: About 45 separate measured set-ups: many photos are repeat views of the same measured pair. I grouped 86 photos by shared question. Some set-ups are in the same home or shop, so true places are fewer. Seen: kitchen, living room, furniture shop, covered walkway, street, garden deck, container yard.
- Cameras: The paper says an iPhone; model not stated. Photos are 3024x4032. No camera tags in the 8 photos checked, and no tag text in the first 3 MB of the file.
- Depth: No depth map. One measured distance between two named objects per question, from 1.5 cm to 2.2 m, median 0.56 m. The page says distances were physically measured; tool and error are not stated. Most values are given to 0.5 or 1 cm, so gaps under about 20 cm can carry more than 3 percent rounding error.
- Licence: apache-2.0 ([source](https://huggingface.co/datasets/andrewliao11/Q-Spatial-Bench))
- Overlap and models: Use only the QSpatial_plus split; the other split is made from ScanNet. Not in the five models' lists in the rules file.
- Privacy: Home interiors and street scenes with parked cars; number plates may be visible. Keep photos private.
- Size: One parquet of 129,408,418 bytes; 87 photos, 101 questions
- Seen in the files: Read 100 of the 101 questions and values through the public row viewer, checked tags on 8 photos and viewed them (about 15 MB).
- Not known: Measuring tool and error, iPhone model, camera distance (part of the outdoor scenes is beyond 3 m), exact number of places.
- Why this rank: Small and open: hand-measured distances between two objects in about 45 real set-ups, 1.5 cm to 2.2 m. Use distances over 20 cm.

**21. Dense MPO - Multi-modal Panoramic 3D Outdoor Dataset (Kyushu University, Kurazume Lab)** ([page](https://robotics.ait.kyushu-u.ac.jp/en/archives/research/db))
- Places: 6 categories x 7 sets; the page says each set is a different place, with 12 to 18 scans taken 10 to 100 m apart. The public maps confirm separate positions, but some are neighbours: Urban 1 and Urban 4 are about 400 m apart and Residential 1 to 5 lie within about 3 km. Only 6 places (one scan each) are open without asking.
- Cameras: FARO Focus3D scanner with built-in camera, on a car roof at 1.8 m (the car shows at the bottom). Raw photos are 2048x1536 with no intrinsics or poses supplied. The panorama is usable as an equirectangular image at 0.0701 degrees per pixel, from about -34 to +90 degrees elevation (worked out from the point file; to be confirmed on more scans).
- Depth: Time-of-flight laser, maximum 150 m per the paper. Metric depth is only in the PTX point file (X Y Z in metres, intensity, RGB, same 5136x1757 grid as the panorama), so ray distance is the length of XYZ. The depth PNG is only an 8-bit grey preview and is NOT metric. Ranging error and colour alignment error not stated.
- Licence: No named licence. Page: "Without prior approval from the principal investigator, the Dense MPO Dataset, in whole or in part, may not be modified or used for commercial purposes"; no redistribution without approval; citation required ([source](https://robotics.ait.kyushu-u.ac.jp/en/archives/research/db))
- Overlap and models: Not named in any of the five model papers. No overlap found with our used, seen or reserved sets.
- Privacy: No statement. Street scenes may show people and plates; not checked for blurring.
- Size: 242 GB in full. Open now: 6 example scans, 1.02 GB together
- Seen in the files: Listed all 6 zips: 62 members each (57 partial/PictureNNN.jpg, .Dep.png, .Ref.png, .RGB.png, .ptx of 395 to 415 MB, _low.ptx of about 25 MB). Opened Coast: panorama is a clean real photo mosaic with sky, Dep.png is 8-bit grey, PTX header gives 5136 x 1757 and metre coordinates.
- Not known: Ranging and alignment error; whether the lab still answers; whether cutting pinhole views counts as modification; raw photo calibration.
- Why this rank: Dense laser depth on the same pixel grid as a real panorama, 42 places in Japan of kinds our tests lack. The full set needs an e-mail to dbadmin@irvs.ait.kyushu-u.ac.jp, which should also ask permission to cut views from the panoramas, because the terms forbid modification without approval.

**22. GrandTour (legged robot, Switzerland)** ([page](https://grand-tour.leggedrobotics.com/))
- Places: Counted from the project's own missions.json and from start coordinates I read for 37 missions. Usable sites outside the city of Zurich: Jungfraujoch (codes SPX, ICE and SNOW are one site), Eigergletscher, Grindelwald village, Grindelwald glacier canyon, Burglauenen (HIL), Pilatus Kulm, Fraekmuentegg (ROOT), Verkehrshaus transport museum (HAUS), ARCHE training site at Wangen (ARC), Leica Heerbrugg, SBB Loewenberg, AuPark construction site by Lake Zurich (CON). That is 32 missions with images. In Zurich city, to exclude: ETH, LEE, HOEB, HEAP, KAEB, TRIM, ALB, LMB (16 missions).
- Cameras: One rig: 5 Sevensense CoreResearch fisheye (1440x1080, global shutter), 3 TierIV C1 HDR fisheye (1920x1280, rolling shutter), 1 ZED2i stereo (1920x1080). Equidistant model for the fisheyes, radial-tangential for ZED2i. Intrinsics and extrinsics per mission in YAML files, which I read. Metric poses from RTK GNSS with inertial, and a Leica MS60 total station.
- Depth: Point clouds, not depth images: Hesai XT-32 (stated accuracy 0.01 m, range 0.05 to 120 m), Livox Mid-360 (0.02 m, to 40 m), Velodyne VLP-16 (0.03 m). Motion-undistorted versions supplied. Sparse per sweep. User must project. LiDAR-to-camera calibration is checked by overlay figures only; no pixel error is given (the 3 mm figure is camera-to-prism consistency). ZED2i depth is stereo.
- Licence: Project page: "Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0)" for data, MIT for software. Hugging Face card: "mit".
- Overlap and models: None of the five models lists it. Sixteen missions are in Zurich city, near the reserved ZueriPano / RealX3D places, so drop them. AuPark is by Lake Zurich; I could not check it against the reserved scenes.
- Privacy: People and staff appear. No blurring or consent statement found on the project page, card or paper.
- Size: 2.68 TB storage on Hugging Face. For the one mission listed: 0.44 to 0.53 GB per global-shutter camera, 0.61 to 0.90 GB per HDR camera, 1.89 GB for the undistorted Hesai cloud.
- Seen in the files: File list read: 51 mission folders, one archive per sensor, camera files per camera.
- Not known: LiDAR-to-camera error in pixels. Which licence statement wins. Whether reserved Zurich scenes include AuPark. Whether LiDAR arrays can be read in small pieces: they are chunked by 512 sweeps, about 38 MB for intensity alone.
- Why this rank: Open now; the widest mix of place types: mountain, snow, forest, rail yard, warehouse. 22 or 23 places. Second check: The proposal would have excluded the wrong missions: LEE, HOEB, HEAP, KAEB, TRIM, ALB and LMB are also in Zurich, while HIL (Burglauenen) and HAUS (transport museum) are not. Usable places fall from 23 codes to 12 sites. RIV-1 has no images on Hugging Face, only a map. LiDAR accuracy is stated in the paper. The page says ROS files need registration, but "ZARR format is registration free". missions.json reports wrong

**23. ROPE (real part of Omni6DPose)** ([page](https://github.com/Omni6DPose/Omni6DPoseAPI))
- Places: 363 videos, 581 object instances, 149 categories. 10 sampled scenes showed 10 different supports (chair, box, tables, sofas, cushion, bench, sill). They look like lounges and offices, possibly on one campus. The number of separate rooms is not stated.
- Cameras: One model, Intel RealSense D415. Intrinsics are in every frame's meta file, e.g. fx 915.1, fy 914.1, cx 641.2, cy 363.5 at 1280x720.
- Depth: Object meshes from two scanners, EinScan H2 and Revopoint POP 3. Camera poses come from structure from motion; object poses from hand-marked keypoints, then adjusted by hand. No pose error in mm is stated. Render the mesh to get planar z on objects. The supplied depth maps are raw D415 and too coarse for a test. Object distance in two sampled scenes: 0.49 to 0.85 m, medians 0.57 and 0.60 m.
- Licence: MIT license (repository text: 'This project is released under the MIT license'); the dataset page itself states no data licence
- Overlap and models: The real part is self-captured. Do not use the synthetic part SOPE, which is built on ScanNet++, Matterport and IKEA scenes. Not in the five models' lists in the rules file.
- Privacy: No people targeted; none seen in 10 frames.
- Size: 363 scenes, about 500 MB each, about 180 GB in total; aligned object models (PAM) about 14 GB. Each scene has separate meta, color, depth and mask zips with direct links in data_links.json. Smallest useful subset: meta zip (about 1.2 MB) plus the first frames of color.zip per scene, plus PAM.
- Seen in the files: None yet.
- Not known: Pose error in mm, number of rooms, whether the MIT text covers the images as well as the code.
- Why this rank: The first list missed it. It is the only close-range real set found with over 300 scenes, per-frame cameras, metric depth and small separate downloads. 149 object types. One camera, so it tests places and objects, not lenses. Second check: Scene count found: 363. Size found: about 180 GB with direct per-scene links. Second scanner named: Revopoint POP 3, a lower-cost model. Intrinsics confirmed in the files. Licence changed from unknown to MIT for the project, with a remaining doubt about the images.

**24. Wild6D** ([page](https://github.com/oasisyang/Wild6D))
- Places: 1,722 objects, three videos each in different scenes, filmed by different paid workers. The number of homes or workers is not given; it is probably large, but unknown.
- Cameras: Many different iPhones, front camera. A 3x3 camera matrix is stored in each video's metadata file (seen in the authors' evaluation code). Distortion not given.
- Depth: iPhone front depth camera. The sensor is not named. Accuracy: Not stated. Unknown. Convention: Depth PNG beside each JPG; the authors divide by 1000 to get metres and unproject with the matrix, so planar Z in millimetres
- Licence: MIT License file in the repository; the README adds that the repository is for academic research use only. No separate data licence.
- Overlap and models: None found with our own sets. Sister set: WildRGB-D comes from the same group and also used the iPhone front camera, and two averaged models trained on it. Models: None of the five by name. UniDepthV2 and UniK3D trained on WildRGB-D, which has the same kind of phone and depth sensor, so they may have an advantage here.
- Privacy: unknown
- Size: 5,166 videos, over 1.1 million images; GB not stated. The test part is 486 videos of 162 objects.
- Seen in the files: None yet.
- Why this rank: Probably passes 70 to 500 separate settings, with many phones and measured depth. The first list's main doubt, intrinsics, is settled. Weak points: five object types and unknown depth accuracy.

**25. MuSHRoom** ([page](https://zenodo.org/communities/mushroom))
- Places: 10 rooms, from the README table and the archive names: coffee room, computer room, classroom, honka, koivu, vr room, kokko, sauna, activity, olohuone. Sizes 5.1x4.4 m to 19x6.4 m. Authors are at Tampere University, Finland; the exact buildings are not stated.
- Cameras: Two devices per room: Azure Kinect (1280x720 colour) and an iPhone (738x994 colour). One long and one short walk for each. Intrinsics per frame for the iPhone (focal about 810 px, zero distortion). Poses are COLMAP poses scaled to the device's own tracking (Spectacular AI for Kinect, Polycam for iPhone).
- Depth: Faro Focus 3D X130 tripod laser scans (4 to 10 positions per room), meshed, then rendered at each photo's pose. Stored as 16-bit PNG in millimetres, planar z, 0 where nothing was hit. The rendered depth is in the DEVICE scale, not the laser scale: multiply by the scale factor in icp_iphone.json or icp_kinect.json to get laser metres. Registration error is not stated.
- Licence: cc-by-4.0 (licence id on each of the five Zenodo records checked)
- Overlap and models: A name search of the five model papers found no mention. FIORD, which we have already seen, comes from the same group with the same type of scanner on the Tampere University Hervanta campus. FIORD's rooms (kitchen 12 m2, meeting room 15 m2, hallways) do not match any MuSHRoom room by name or size, so shared rooms look unlikely, but a shared building is possible.
- Privacy: The paper says privacy concerns were addressed before recording and rooms show no confidential information. No faces statement.
- Size: Reference depth 3.85 GB (one archive for all rooms). iPhone rooms 2.66 GB in total (147 to 413 MB each). Kinect rooms 20.8 GB in total (1.1 to 3.7 GB each). Laser meshes 3.9 GB in total. Smallest useful set (iPhone, reference depth, scale files): about 6.5 GB.
- Seen in the files: None yet.
- Not known: Registration error between mesh and photos; whether rooms are on the same campus as FIORD; total frame count. The published render script was read, but I did not confirm it is the exact version that made the archive.
- Why this rank: Laser truth with two real cameras, small and fully open. Second check: The open question about scale is answered, and it matters. The published render script applies the INVERSE of the alignment matrix to the laser mesh, and that matrix includes a scale. I read all 20 matrices. Kinect scale is 1.0006 to 1.0045. iPhone scale is 0.9990 to 1.0208: koivu 1.0208, sauna 1.0159, activity 1.0109, olohuone 1.0106, computer 1.0100, coffee room 1.0096, vr room 1.0064, kokko 1.0045, honka 1.0036, c

**26. Rohbau3D** ([page](https://doi.org/10.60776/ZWJFI4))
- Places: 14 construction sites, 504 scanner positions, Munich area
- Cameras: No separate photos. Images are rendered from coloured laser points, so any lens can be made with exact values.
- Depth: FARO Focus M70 terrestrial laser scanner. Accuracy: 2 mm at 10 m, 3 mm at 25 m (proposer's reading). Convention: Panorama depth is ray distance; convert for pinhole views. Unit not stated, probably metres.
- Licence: CC BY 4.0 (archive record)
- Overlap and models: GOOSELoc (test) is in the same region but outdoors on tracks. No shared place known. Models: Not named in the five model papers.
- Privacy: unknown
- Size: 359.5 GB in 305 files, none restricted
- Seen in the files: None yet.
- Why this rank: Indoor laser depth, 2 to 3 mm. Images are rendered from the coloured scan, not photos. CONFLICT SETTLED: one list said training, one fresh test; fresh test wins.

**27. SpatialArena, own captured scenes only** ([page](https://huggingface.co/datasets/mvp-lab/SpatialArena-Dataset))
- Places: 30 scenes in London, Cambridge, Edinburgh and York, but many are repeat walks at one site. By scene name, 25 scenes ship LiDAR depth and fall into about 15 sites: Cambridge library, small garden and upstairs; Celestial House; Chrisp Street; King's Cross; St Pancras; Natural History Museum; National Museum of Scotland; York Minster; Bank station; Canary Wharf; Dugald Stewart Monument; St Giles' statue; ArtHouse. Without York Minster, 14. The MonoDepth folder alone covers about 10 sites, 9 without York.
- Cameras: Handheld scanner with three synchronised cameras (forward, up, sideways). Shipped as pinhole images with intrinsics per frame; SLAM source frames are 1600x1296. Metric poses from LiDAR SLAM refined by bundle adjustment. Scanner model and original lens not stated.
- Depth: Two versions per image in MonoDepth, VideoDepth and MVRecon: sparse LiDAR depth (folder lidar_depths, uint16 in centimetres) and dense depth in metres rendered from Gaussian splats. The dense version agrees with LiDAR within 25 percent on 98.3 percent of pixels, AbsRel 0.036 (MonoDepth). SfM and three SLAM sequences carry LiDAR depth only. LiDAR accuracy not stated.
- Licence: "Spatial Arena is released under CC BY-NC 4.0" (dataset card); repository tag is "mixed-per-dataset"
- Overlap and models: PLACE OVERLAP FOUND: MetricScenes, which we trained on, contains York_Minster_0 and York_Minster_9, so drop YorminsterTheChapteraofRoof. None of its other 211 MegaScenes landmark names matches; its AerialMegaDepth scenes are only numbered, so not checked. The repository also holds Oxford Spires (reserved) under SLAM/oxford_spires, plus ETH3D, HAMMER, iBims-1, KITTI, NYUv2, DIODE and TUM: fetch only folders named spatialarena. The four cities do not include Oxford. None of the five models lists it.
- Privacy: In MonoDepth, VideoDepth and MVRecon, people and vehicles are blacked out in the images themselves. SfM and SLAM frames are released unmasked.
- Size: 146.4 GB for the five Spatial Arena folders: MonoDepth 18.43, VideoDepth 49.70, MVRecon 56.86, SfM 18.56, SLAM 2.86 GB. Whole repository 680 GB.
- Seen in the files: None: gated.
- Not known: LiDAR and camera model, LiDAR accuracy, image-to-LiDAR error in pixels, overlap with numbered AerialMegaDepth scenes. File contents not opened because of the gate.
- Why this rank: 30 scenes but about 14 sites. Leave out York Minster: MetricScenes, which we trained on, contains it.

**28. ROVR Open Dataset** ([page](https://github.com/rovr-network/ROVR-Open-Dataset))
- Places: North America, Europe and Asia. Up to about 1,363 clips; only a rough region tag is given, so the separate place count is unknown.
- Cameras: One camera, about 100 degrees wide, 1920x1080 files (the paper also says 1920x1280). Focal length and distortion given per device.
- Depth: Car laser, projected into the camera. Accuracy: The list gives about 2 cm. I could not confirm it. Convention: 16-bit PNG in millimetres, sparse, camera frame.
- Licence: Conflict. README: CC BY-NC-SA 4.0 for research and CC BY 4.0 for commercial use, only after signing their agreement. Hugging Face card and licence file: CC BY 4.0.
- Overlap and models: Unknown, because exact places are not given. It may touch Argoverse 2 or DDAD cities. Models: Not named in any of the five model papers (text search).
- Privacy: unknown
- Size: 1,363 clips of 30 s (1,296 + 67); about 200,000 frames. The public Hugging Face part is only 0.39 GB. Full size in bytes unknown.
- Seen in the files: None: gated.
- Why this rank: Three continents, up to 1,363 clips, but its licence statements conflict.

**29. USGS drone surveys (ScienceBase, Woods Hole)** ([page](https://www.sciencebase.gov/catalog/item/67c9df85d34ed3737708ca1a))
- Places: 8 named sites with drone laser and original photos, confirmed from 21 ScienceBase releases. Lower Darby Creek has at least 4 separate areas and Assateague 2, so about 12 areas. Marsh Island, Town Neck, Marconi and Lower Darby Creek were flown several times. All are on the US east coast.
- Cameras: Sony UMC-R10C, 20.4 MP, inside the YellowScan Mapper Plus unit for most releases; Wingtra Map61 for the 2025-2026 Wingtra releases; Ricoh GR II at Great Sippewissett; also thermal and multispectral cameras. Published per photo: name, time and position only. No rotation angles and no intrinsics are released; both need structure from motion.
- Depth: Laser point cloud in map coordinates; planar z must be rendered. Mapper Plus releases use a Livox Avia at about 61 to 68 m above ground. Vertical RMSE varies by release: 0.031 m (Marsh Island March 2025), 0.03 m (Lower Darby Creek March 2025), 0.043 m (Great Sippewissett), 0.104 m (Assateague north), 0.113 m (Town Neck April 2024). Horizontal accuracy at Marsh Island is within 0.30 m.
- Licence: "Creative Commons CC0 1.0 Universal License" (Marsh Island March 2025, Marconi January 2025, Lower Darby Creek March 2025); "Public domain (CC0-1.0) data from the U.S. Government" (Sesuit, Great Sippewissett, Laudholm, Assateague, Town Neck April 2024, Lower Darby Creek March 2024)
- Overlap and models: None by name with our used, seen or reserved sets. A name search of the five model papers found no mention.
- Privacy: No special terms seen. Beach visitors may appear at a few centimetres per pixel.
- Size: 0.35 to 32.4 GB of products per release (21 releases with laser files found). Photos are served separately: examples 431 images = 3.7 GB (Sesuit), 6,016 images = 145 GB (Assateague).
- Seen in the files: None yet.
- Not known: Whether the photo files download in an ordinary browser; whether raw trajectories are released (not in the file list I read); full number of drone laser sites.
- Why this rank: Free, laser-measured coast and marsh, with ground control. Good to pool with OrthoLoC. Second check: (1) The image viewer (cmgds.marine.usgs.gov/idsviewer) gave no answer to repeated requests and returned HTTP 403 to a web fetch, so no original photo was seen. Search results say large collections cannot be downloaded all at once. (2) 'Same-flight laser' is not true for every release: at Lower Darby Creek March 2025 the photos and laser were separate flights, and Assateague used separate Wingtra payloads. (3) The 3.1

**30. MuSoHu** ([page](https://doi.org/10.13021/ORC2020/HZI4LJ))
- Places: Roughly 12 to 15 real places, judged from file names (shopping centres, Georgetown, Old Town Alexandria, Reston, GMU, Washington memorial). One region.
- Cameras: Helmet-worn ZED 2 (wide, 120 degrees) plus a 360 camera
- Depth: Velodyne VLP-16 laser on the helmet. Depth must be projected. Accuracy: Not stated. Convention: No laser depth maps; laser clouds in recordings.
- Licence: CC0 1.0 (dataset record)
- Overlap and models: Shares GMU and Georgetown with GND: keep both in one group. Argoverse 2 also drove in Washington DC. Models: Unknown: the five papers were not searched for it. Our train_overlap file does not name it.
- Privacy: unknown
- Size: 1,043.8 GB, 384 files; about 50 km, 10 h, 150 trials, 7 people
- Seen in the files: None yet.
- Why this rank: True head-height walking views in malls and streets with a laser. Few open sets have this.

**31. NAVI** ([page](https://github.com/google/navi))
- Places: 267 unique multi-view scenes, 140 unique video scenes, and 35 in-the-wild collections with 2,298 images on different backgrounds. Only 36 objects.
- Cameras: The paper says 12 cameras; its table lists 11 models: phones, tablets, a DSLR and two mirrorless cameras. Focal length in pixels per image; centre assumed; no distortion.
- Depth: 36 objects scanned at true size (EinScan-SP and Pro HD), aligned to each photo by hand, then rendered. Accuracy: Scanner 0.04-0.05 mm (fixed mode). Two annotators on accepted alignments differ by about 1.7 degrees and 0.97 mm. That is agreement, not true error. Convention: 16-bit PNG of scaled inverse depth (factor 10). Object pixels only. The unit of the decoded depth is still to be checked.
- Licence: Data: CC BY according to the paper (version not seen). Code: Apache License 2.0. The README names no separate data licence.
- Overlap and models: Some objects may also be in Google Scanned Objects (a seen set). Not checked. Photos are not shared. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: v1.5 30 GB, v1.0 16 GB, one archive each
- Seen in the files: None yet.
- Why this rank: Many real cameras and backgrounds with true object size. Important caution: focal length starts from the photo's EXIF data and was adjusted during hand alignment, so focal length and distance can trade off. Use it to test object size, and report it by object.

**32. RPX** ([page](https://huggingface.co/datasets/IRVLUTD/RPX))
- Places: 20 sites, five scenes each: 12 indoor and 8 outdoor per the paper's appendix. The card's 50/50 split is wrong. Locations not stated.
- Cameras: RealSense D435 640x480 plus T265 tracking camera, hand-carried; also a GoPro head view
- Depth: D435 active stereo sensor. Accuracy: No laser check. The paper says D435 depth may be less reliable at 0.3 to 1.0 m during interaction. Convention: Sensor depth map (RealSense depth is normally planar z). Not confirmed on the card.
- Licence: CC BY 4.0 (dataset card)
- Overlap and models: None known. Models: Finder found it in none of the five papers; I did not re-read them.
- Privacy: unknown
- Size: 368 GB, 100 scenes
- Seen in the files: None yet.
- Why this rank: Table-top objects indoors and outdoors. Second-class truth, so use only as a side check.

**33. StereOBJ-1M** ([page](https://sites.google.com/view/stereobj-1m))
- Places: 11 environments: 8 indoor (desktop, washbasin, wooden floor and others) and 3 outdoor. The 182 scenes are re-arrangements inside these 11. 18 objects.
- Cameras: One hand-held stereo camera (the paper calls it Weewiew). A camera.json with calibration ships with the data; not opened.
- Depth: Object meshes scanned with an EinScan Pro 2X Plus, stated accuracy 0.04 mm. Fiducial boards measured with a vernier caliper give camera pose. Stated keypoint label error is 2.3 mm RMSE, about 0.3 percent at the typical distance. There are no ready depth maps: render the mesh at its pose to get planar z, on objects only. In validation labels read so far, object distance is 0.32 to 1.16 m, median 0.70 m.
- Licence: Creative Commons 4.0 License (the link goes to CC BY 4.0)
- Overlap and models: No overlap found with used, seen or reserved sets. Not in the five models' lists in the rules file.
- Privacy: No people targeted; bystanders not checked.
- Size: 393,612 stereo frames and 1.5 million pose labels in 182 scenes; download size unknown. Files are tar archives in one Dropbox folder. Take single files in a browser: a plain command-line request to the folder link streams everything as one zip.
- Seen in the files: None yet.
- Not known: Download size, stereo baseline, how the 11 environments map to scene names (the labels read so far show only two name prefixes, biolab and mechanics).
- Why this rank: Clear and shiny objects, indoors and outdoors, with a stated millimetre error and an open licence. Few places and few objects, so it is a side test. Second check: Added: 8 indoor plus 3 outdoor environments, the camera name, and the measured distance range. The 2.3 mm error is a root-mean-square keypoint error, not a surface error. Test labels are held out, so use training and validation scenes.

**34. InLoc with WUSTL indoor scans** ([page](http://www.ok.sc.e.titech.ac.jp/INLOC/))
- Places: 2 buildings of Washington University in St. Louis, 5 floors (DUC1, DUC2, CSE3, CSE4, CSE5), 277 scan positions. The iPhone photos cover only DUC1 and DUC2, that is ONE building.
- Cameras: Views cut from FARO panoramas: 1600x1200 with a 60-degree field of view stated in the paper, no lens file, but intrinsics follow from size and angle. iPhone 7: focal length only assumed in the demo code (4032 x 28/36 = 3136 px).
- Depth: FARO Focus 3D, about 44 million coloured points per scan; the scan paper claims millimetre accuracy. Each cutout has a MATLAB file with an XYZ point per pixel (XYZcut), so planar z or ray distance can be computed. Dense and registered, because colour and points come from the same scanner.
- Licence: "Open Database License: http://opendatacommons.org/licenses/odbl/1.0/", contents under the "Database Contents License" 1.0, for scans and cutouts. The iPhone photos carry an MIT-style permission text, copyright 2017 Hajime Taira.
- Overlap and models: None found with used, seen or reserved sets. None of the five models lists it.
- Privacy: The authors altered the online iPhone photos for privacy. No other terms.
- Size: cutouts 366 GB, scans 160 GB, iPhone photos 1.2 GB. Smallest useful subset: range requests, about 37 to 44 MB per view (0.8 MB JPG plus the point file); 5 floors x 10 views is about 2 GB.
- Seen in the files: None yet.
- Not known: Units inside the point files (metres expected, not opened). Position of stitching errors in the scanner colour. Whether the verified iPhone poses can be had by asking the authors.
- Why this rank: Real phone photos in laser-scanned buildings, but only 2 places. Second check: The main reason given is refuted: the verified poses of the iPhone photos are NOT released. The download holds only JPGs, the authors' code has none, and scoring goes through the visuallocalization.net server. Only 329 of 356 photos have verified poses, and they sit in one building. Licence was found (ODbL 1.0), not unknown. Sizes found through the open Czech mirror linked from visuallocalization.net. On the original

**35. SkyLume** ([page](https://huggingface.co/datasets/vavaw/SkyLume))
- Places: 10 urban regions. City not found in the paper; probably campus and nearby districts in China. Each place is flown at three times of day.
- Cameras: CHCNAV C30, 130 MP, five views at once (one nadir, four oblique), on a DJI M350 RTK at about 120 m.
- Depth: DJI Zenmuse L2 drone lidar, plus a mesh made from photos guided by the lidar. Accuracy: The paper gives a 5 cm horizontal and about 4 cm vertical sensor figure. No independent check seen. Convention: Per-frame lidar depth (projected cloud) and dense mesh depth; COLMAP format. Planar z not confirmed.
- Licence: Repository field 'other': research terms, non-commercial only, no redistribution, must cite. The CC BY-NC-SA 4.0 mark on arXiv is for the paper.
- Overlap and models: The city must be checked against GauU-Scene V2, which is inside AerialMetric (training). Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: 782.6 GB stored now, 17 files, one zip per scene
- Seen in the files: None yet.
- Why this rank: Ten laser-backed city regions with calibrated oblique views: the kind of truth OFO and OrthoLoC lack.

**36. JB3D** ([page](https://zenodo.org/records/22787920))
- Places: One festival site of about 650 x 750 m filmed on 2 days. The frame origin converts to about 51.495 N, 7.473 E (western Germany).
- Cameras: Video 3840x2160 at 30 fps, one calibration per day in the 3 videos checked (COLMAP RADIAL, focal about 2,772 px, about 69 degrees wide, two distortion terms), pose for every frame. Stills from DJI Mavic 3T and the DJI L2 unit with their own camera files. Poses are metric.
- Depth: 5 laser clouds from a DJI L2 on a drone, in the same local metric frame. No depth maps supplied; render_depth_maps.py makes them but accepts only undistorted pinhole cameras, so images must be undistorted first. No LiDAR or pose accuracy figure found (journal page refused the request). Indirect evidence: the authors' reconstructions differ from the laser clouds by 3.5 to 10 cm on average for the best methods. Cameras fly 40 to 60 m above the local origin in the three videos checked.
- Licence: Creative Commons Attribution 4.0 International License (CC BY 4.0)
- Overlap and models: No overlap found with used, seen or reserved sets; Florianturm and Westfalenpark, the landmarks at those coordinates by our own reading, are not in the part of the MegaScenes index read. None of the five models lists it.
- Privacy: Moving people and cars filmed from the air; no blurring statement found.
- Size: 84.95 GB. Smallest useful subset: Garden_II and Main_stage_I videos plus day_1_complete_100m.ply, about 5 GB; one laser cloud is unavoidable.
- Seen in the files: None yet.
- Not known: Stated LiDAR and pose accuracy. Which cloud belongs to which video when time has passed between flights (moving people, cars).
- Why this rank: Open, laser-backed, posed drone video at low height with free camera motion. Easiest small aerial test add-on. Second check: Added: the pose correction is large and required. The published shifts reach 0.71 m (Entrance_II and Entrance_III, height) and 0.56 m (Entrance_I, north); apply Translation_correction/<scene>/transform.txt to the 14 benchmark videos. Cameras are RADIAL, not pinhole. The videos have to be decoded with the authors' time-based frame naming.

**37. SCRREAM** ([page](https://github.com/Junggy/SCRREAM))
- Places: At most about 7 rooms (11 scenes, but only 7 room meshes)
- Cameras: 5 MP polarisation RGB camera, RealSense D435, Lucid Helios time-of-flight
- Depth: Rendered from Artec Leo and EinScan-SP scans. Accuracy: unknown (no figure noted). Convention: unknown
- Licence: Repo licence file is MIT; no separate data licence is stated
- Overlap and models: Same group as HAMMER, which we have already seen. Shared rooms are possible. Models: Not listed by any of the five models
- Privacy: unknown
- Size: Scenes 01-05 59 GB, 06-11 101 GB, human 7.7 GB, pose 7.4 GB; single-scene zips exist
- Seen in the files: None yet.
- Why this rank: Very clean depth with several sensors; good for close-range edges and shiny objects.

**38. UseGeo** ([page](https://github.com/3DOM-FBK/UseGeo))
- Places: 1 (1100 x 650 m)
- Cameras: One mapping camera, 7952 x 5304, flown at 80 m. Poses and interior parameters supplied.
- Depth: Drone lidar, about 50 points per square metre. Accuracy: Not stated on the page: unknown. Convention: Depth maps at 1989 x 1320 are supplied. Planar z or ray distance is not stated: check.
- Licence: CC BY-NC-SA 4.0
- Overlap and models: None found with our sets. Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: GB unknown. 829 images (224 / 328 / 277).
- Seen in the files: None yet.
- Why this rank: Ready-made laser depth maps with known cameras. Other papers already use it as a test, so results can be compared.

**39. Sundre medieval tower, Gotland** ([page](https://zenodo.org/records/17121716))
- Places: 1
- Cameras: Drone and ground cameras; models not recorded.
- Depth: Terrestrial laser scanner (Faro). Accuracy: Not recorded: unknown. Convention: No depth maps. Photos must be registered to the scan; then render planar z in metres.
- Licence: CC BY 4.0
- Overlap and models: None found with our sets. Models: None found: not named in the five model papers. Not listed is not proof of unseen.
- Privacy: unknown
- Size: 27.2 GB (Faro scans 4.14, drone photos 21.46, ground photos 1.55)
- Seen in the files: None yet.
- Why this rank: Laser truth with air and ground photos of the same object, fully open.

**40. Middlebury 2014 and 2021 mobile stereo** ([page](https://vision.middlebury.edu/stereo/data/scenes2021/))
- Places: 2021: 11 scenes, 24 image sets, all lab set-ups. The 2014 count was not rechecked.
- Cameras: 2021: iPod touch 6G on a robot arm, 1920x1080, calibration for every scene
- Depth: Structured light. Accuracy: unknown (not stated on the page). Convention: Disparity. Z = baseline x f / (d + doffs), in millimetres, planar z
- Licence: unknown (none stated)
- Overlap and models: None with our sets. Models: Not in any training list. MetricAnything reports a test on Middlebury.
- Privacy: unknown
- Size: unknown (an all.zip exists)
- Seen in the files: None yet.
- Why this rank: Very precise depth with a real phone-type camera. Good for sharp edges, not for claims about places.

**41. Redwood Indoor LiDAR-RGBD** ([page](http://redwood-data.org/indoor_lidar_rgbd/))
- Places: 5 rooms or scenes
- Cameras: One Asus Xtion type RGB-D camera
- Depth: FARO laser. Accuracy: unknown (no figure read). Convention: unknown (render from the scan with the poses)
- Licence: Public domain, per the site, which asks for a citation
- Overlap and models: None found with our sets. Models: Not listed by any of the five models
- Privacy: unknown
- Size: unknown
- Seen in the files: None yet.
- Why this rank: Free of licence problems and laser based, but only 5 places and an old camera.

**42. XYZ-IBD** ([page](https://huggingface.co/datasets/bop-benchmark/xyzibd))
- Places: 75 real bin scenes (15 validation, 60 test), one laboratory
- Cameras: RealSense D415 (the only colour camera), a DLP camera and a PhoXi M scanner, both grey only. Calibrated.
- Depth: PhoXi scanner, DLP structured light, D415 stereo. Accuracy: Authors claim sub-millimetre labels; their error budget is 0.99 mm (simulated). Working distance 600-1000 mm. Convention: BOP depth image with a scale factor per image
- Licence: CC BY-NC-SA 4.0
- Overlap and models: None found. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: 82.3 GB; real parts are val 7.71 GB and test 2.91 GB, the rest is synthetic
- Seen in the files: None yet.
- Why this rank: Accurate depth on shiny metal parts. One place, so a stress test only. To pair colour photos with scanner depth, the depth must be moved into the D415 view.

**43. InCUBE Santa Chiara (Trento)** ([page](https://zenodo.org/records/23686802))
- Places: 1 building
- Cameras: Panorama photos. Whether each has a known pose was not confirmed.
- Depth: Laser scan. Accuracy: unknown. Convention: unknown (must be rendered)
- Licence: CC BY 4.0
- Overlap and models: None found with our sets. Models: Not listed by any of the five models
- Privacy: unknown
- Size: Laser 7.46 GB, panoramas 0.33 GB, joined clouds 9.65 GB, mobile scan 4.84 GB, building model 0.58 GB
- Seen in the files: None yet.
- Why this rank: Open licence and laser. Only useful joined with other single-building sets.

**44. GeoPose3K** ([page](https://cphoto.fit.vutbr.cz/geoPose3K/))
- Places: Over 3,000 photos in the Alps; number of separate places unknown
- Cameras: Many consumer cameras; field of view and pose per photo
- Depth: Rendered from a terrain model. Accuracy: Not stated. Near depth is wrong because trees, people and buildings are not in the model. Convention: Distance from the camera in metres = RAY distance, not planar z.
- Licence: unknown (no dataset licence on the page)
- Overlap and models: May share places with smapshot and FATDOM-DB (training list). Photos come from Flickr (proposer), so MegaScenes-type overlap is possible. Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: 38 GB archive (40.1 GB by file header)
- Seen in the files: None yet.
- Why this rank: Very long range with many cameras. Far-field screening only, not a clean confirmation.

**45. A Large Dataset of Object Scans (Redwood 3DScan)** ([page](http://redwood-data.org/3dscan/))
- Places: 70 operators scanned things in their own surroundings, indoors and outdoors. 70 people is the only firm count.
- Cameras: PrimeSense Carmine, 640x480. One shared nominal camera: focal 525 px, centre (319.5, 239.5). No calibration per unit.
- Depth: PrimeSense structured light. Accuracy: Not stated. Unknown. Convention: 16-bit PNG, millimetres, registered to colour
- Licence: Public domain (stated on the project page, which also asks for a citation)
- Overlap and models: None found. It is not the Redwood indoor reconstruction set. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: About 4 TB, 10,933 scans, one zip per scan; 9,131 scans in 320 categories
- Seen in the files: Four scan links tried on 2026-12-23 with one-byte requests: the server refuses all of them (403).
- Why this rank: Weak: a cheap depth camera from 2012 to 2016 with one nominal focal length for all, objects scanned by 70 operators, places not listed.

**46. YCB-M (YCB-Multicam)** ([page](https://zenodo.org/records/2579173))
- Places: 32 table scenes; authors in Osnabrueck; one laboratory is likely but not stated
- Cameras: Seven 3D cameras on the same scenes; five give colour (Xtion, Astra, Kinect2, R200, Ensenso) and two give grey only. Intrinsics file in every scene folder.
- Depth: Structured light, active stereo and time of flight. Object poses allow re-rendered depth. Accuracy: No numbers, only remarks in words. Unknown. Convention: PNG along the optical axis, 0.1 mm per step, registered to colour (README)
- Licence: CC BY 4.0
- Overlap and models: 20 YCB objects. The same objects are in GraspClutter6D. No shared photos known. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: 15.8 GB, one archive per camera; 49,294 frames
- Seen in the files: None yet.
- Why this rank: Same scene through several cameras, with a very small download. Skoltech3D does this job better; this one has a freer licence.

**47. Eyeful Tower** ([page](https://github.com/facebookresearch/EyefulTower))
- Places: More than 11 scenes (apartment, kitchen, offices, workshop and others). Nine were added in March 2026. Several share one building, so separate places are unknown.
- Cameras: Rigs of 9, 19 or 22 cameras, with Metashape and COLMAP calibration
- Depth: Mesh from photos (Metashape). Not laser. Accuracy: unknown. Convention: unknown (must be rendered)
- Licence: MIT (repo licence)
- Overlap and models: Made by Meta. No overlap found. Models: Not listed by any of the five models
- Privacy: unknown
- Size: 1K JPEG versions of all scenes 14.1 GB; full size unknown
- Seen in the files: None yet.
- Why this rank: Excellent photos with well-calibrated cameras. Weak as metric truth.

**48. RoboCap LiDAR-100** ([page](https://huggingface.co/datasets/BitRobot/RoboCap-LiDAR-100))
- Places: 5 sites in Southeast Asia (3 restaurant kitchens, 1 car repair shop, 1 car detailing shop), 19 scenes, 132 sessions
- Cameras: Cap-mounted fisheye, 1600x1200, intrinsics and equidistant distortion per session, three caps
- Depth: Solid-state LiDAR, 320x240 range image, about 125 x 89 degrees, 10 or 30 Hz. Accuracy: Not stated. Unknown. Convention: Point cloud in metres, or ray distance with unit rays, in the LiDAR frame. It must be projected into the camera. Three file layouts exist.
- Licence: CC BY-NC 4.0 plus the publisher's access terms
- Overlap and models: None found. Models: None of the five by name; published November 2026.
- Privacy: unknown
- Size: 3.40 TB; 1,964 episodes, 50 hours; calibration 13 MB, metadata 1 MB
- Seen in the files: None yet.
- Why this rank: The only real LiDAR set found for hands-on work at close range. Only five sites, so a side test.

**49. MCD (Multi-Campus Dataset)** ([page](https://mcdviral.github.io/))
- Places: 3 campuses: NTU (Singapore), KTH (Stockholm), TUHH (Hamburg)
- Cameras: RealSense D435i and D455, calibration files supplied
- Depth: Ouster and Livox LiDAR, plus survey-grade maps of each campus. Accuracy: Maps called survey grade; no number. Convention: Point clouds and maps; depth must be rendered
- Licence: CC BY-NC-SA 4.0, 'intended for non-commercial academic use'
- Overlap and models: None known Models: Not named in the five model papers.
- Privacy: unknown
- Size: About 15 to 42 GB per recording, one file per sensor
- Seen in the files: None yet.
- Why this rank: Only 3 places, but survey maps on three campuses, day and night. CONFLICT SETTLED: fresh test wins.

**50. LayeredFlow (real benchmark)** ([page](https://layeredflow.cs.princeton.edu))
- Places: 185 scenes: 155 indoor, 30 outdoor, 360 objects (paper)
- Cameras: Two 4K webcams on a stereo mount, calibrated per session with at least 40 photo pairs. Whether the calibration is in the release is not stated.
- Depth: Marker tags triangulated with the calibrated stereo pair, so true scale at tag corners only. Accuracy: Not given. Unknown. Convention: Sparse 2D point pairs (20 to 500 per image pair). The authors' loader reads only 2D points, no depth and no camera.
- Licence: Data licence not found. The code repository is BSD 3-Clause.
- Overlap and models: None confirmed. The authors are at Princeton, like the authors of ZEDD (a seen set), so shared rooms are possible. Not verified. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: One Google Drive file; size not stated; 2,000 images
- Seen in the files: None yet.
- Why this rank: 185 separate scenes with glass and mirrors would meet the 70-place need. Usable only if intrinsics and baseline are supplied. If not, reject it.

**51. MicroDepth** ([page](https://zenodo.org/records/23793900))
- Places: 34 sessions of tissue and instruments; one laboratory is likely, not stated. Sessions can share a specimen.
- Cameras: One calibrated pair of industrial colour cameras, 1280x960, 31.51 mm baseline
- Depth: PhoXi XS structured-light scanner moved on a calibrated stage. Accuracy: Mean step error 0.10 mm on a certified gauge block; repeat noise 10.6 micrometres (95th percentile). The authors say this is not an accuracy for tissue. Convention: Planar Z of the original camera, millimetres, on the rectified image grid. The authors' code converts it to the rectified camera.
- Licence: CC BY 4.0
- Overlap and models: None found. Models: None of the five by name; published November 2026.
- Privacy: unknown
- Size: 13.5 GB main file, 16.5 MB supplement; 3,586 stereo pairs, 34 sessions
- Seen in the files: None yet.
- Why this rank: Very accurate depth at 0.21-0.25 m, far from the usual training range. One set-up, so a stress test only.

**52. WildDepth (wild animals)** ([page](https://yunshin.github.io/WildDepth/))
- Places: Kgalagadi (South Africa), Bubye Valley (Zimbabwe), Longleat Safari Park (UK). Paper table: 131 + 37 + 70 = 238 snippets; the 37 radar snippets are extra data on Longleat snippets.
- Cameras: Kgalagadi: zoom camera with Livox TELE-15. Bubye: 4K camera with Livox Mid-70. Longleat: 1080p rig, and a second rig with a 640x480 Intel RealSense colour camera. One fixed intrinsic, distortion and extrinsic file per record in the two I opened. Rectified 1080p intrinsics are anamorphic: fx 902.5, fy 1069.3.
- Depth: Livox LiDAR projected into each frame as 16-bit PNG, sparse, 0 = no return. Bubye README: values in centimetres. The paper says Longleat is in millimetres. Sensor precision rated 2 cm. Longleat 640x480 depth maps were projected with per-frame extrinsics that drift by a median of 2.1 degrees and up to 25 degrees.
- Licence: cc-by-4.0 on all five Zenodo records
- Overlap and models: None with used, seen or reserved sets. None of the five models lists it.
- Privacy: The paper says recordings were made with permission of site operators. It says unreleased hidden-test footage contains visitors and number plates that must be anonymised; no statement about the released clips.
- Size: 195.7 GB in five Zenodo records: 48.4 (19371340), 39.9 (19372084), 43.9 (19103277), 41.1 (19152060) and 22.4 GB (19154614). Kgalagadi raw data is on pCloud, size unknown.
- Seen in the files: None yet.
- Not known: Registration error of the Bubye and Longleat 1080p records. Where the corrected v2 depth maps are hosted. Zoom setting per Kgalagadi clip.
- Why this rank: 3 reserves only; a special-case test with a real zoom lens. CONFLICT SETTLED: fresh test wins. Second check: The two Zenodo records in the proposal are not extra: they are Bubye part 2 and Longleat v2 part 2. Three more records exist. Clips number 238, not about 270. The drift problem belongs to the 640x480 Longleat record (19103277), whose page entry also says "Per-frame DA3 calibration", so avoid that one; the Bubye and 1080p records use one fixed extrinsic. The Longleat 1080p original intrinsics are exactly half of the B

**53. ARKitTrack** ([page](https://github.com/lawrence-cj/ARKitTrack))
- Places: 300 videos indoors and outdoors (zoo, market, office, street, square, corridor). Number of separate places not given.
- Cameras: One iPhone 13 Pro, rear wide camera. Intrinsics and pose for every frame.
- Depth: Phone LiDAR processed by the phone's own software, 256x192. Accuracy: Not stated. Unknown. Convention: Unknown
- Licence: MIT License on the repository; no separate data licence found
- Overlap and models: No shared places found. ARKitScenes (used here for training) has the same kind of sensor. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: 300 sequences, 229,700 frames; GB not stated
- Seen in the files: None yet.
- Why this rank: Varied places with a known camera per frame. Weak points: phone depth is smoothed by Apple's software, and the download is awkward.

**54. TERN Dronescape** ([page](https://portal.tern.org.au/metadata/TERN/6f06238f-8fbf-4306-8131-3b74729e1fc4))
- Places: 244 plots with photo mosaic and lidar on the same date (proposer); 306 plot folders. Australia.
- Cameras: DJI Zenmuse P1 on M350 RTK
- Depth: Drone lidar (Zenmuse L2) with a D-RTK2 base. Accuracy: Not stated. Convention: No depth maps. Would be rendered as planar z in metres.
- Licence: CC BY 4.0
- Overlap and models: None found. The GeoNadir training pool must stay 5 km away from these plots. Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: unknown
- Seen in the files: None yet.
- Why this rank: Would be the best aerial test of all: 200+ laser places with one good camera. BLOCKED because raw photos were not found.

**55. MUSeg: multimodal semantic segmentation dataset for underground mines** ([page](https://doi.org/10.6084/m9.figshare.28749098))
- Places: 6 mines (paper Table 2 and folders 01-Mine to 06-Mine): 3 producing coal mines in Shanxi, 1 in Shandong, 1 in Shaanxi, and 1 training gold mine in Shandong, 10 m deep, with a 'Simulated Mining Face'. Each mine was filmed on one day (mine 06 on two). File names give 1,915 mine+group pairs; the paper says 1,916 location groups. Groups inside one mine are not independent places.
- Cameras: Azure Kinect DK, perspective. One calibration file for the whole set (Experiment/CameraInformation.txt): colour fx 979.596, fy 979.503, cx 1022.301, cy 773.656 at 2048x1536, plus k1-k6, p1, p2. Images are plain crops (462,311,1544,1243) to 1082x932, so cx is about 560.3 and cy about 462.7 (computed here), and lens distortion is still in the images. The device field is '01' in every file name. No poses.
- Depth: Azure Kinect time of flight in NFOV unbinned mode, 'Native SDK alignment' to colour (paper Table 1), 16-bit PNG. Microsoft's documentation defines the depth map as Z-coordinate values in millimetres, so planar z in mm. Microsoft's specification: range 0.5 to 3.86 m, systematic error under 11 mm + 0.1% of distance without multi-path interference, random error up to 17 mm. The authors state no accuracy of their own. Tunnels favour multi-path error.
- Licence: Creative Commons Attribution 4.0 International (DataCite record of the DOI, cc-by-4.0); the paper says 'released on Figshare under a CC BY 4.0 license'. The Figshare API licence field is null. ([source](https://api.datacite.org/dois/10.6084/m9.figshare.28749098))
- Overlap and models: No overlap found with our used, seen or reserved sets. No hit for MUSeg in the five stored model papers.
- Privacy: 'Person' is a labelled class with 100 to 1,000 instances, so miners are visible. No statement on consent or face blurring found in the paper.
- Size: 1.49 GB, one zip (1,490,901,809 bytes)
- Seen in the files: Zip has 15,893 members: NN-Mine/Image/*.jpg, Depth/*.png, Label/*. Six pairs read, one per mine: PNG 1082x932, 16-bit. Median depths 1517, 1330, 3534, 3711, 2949, 3494. In the three pairs viewed, edges in depth and colour lined up by eye; one colour image was almost black.
- Not known: Real depth error in these tunnels; whether more than one device was used (the name field may be a fixed placeholder); whether the single calibration fits every mine.
- Why this rank: Open licence, rare place type, active depth registered to colour, intrinsics supplied, small. It qualifies only after filtering: mask depth beyond about 3.9 m (or report it separately) and drop the near-black images. It counts as 6 places, not 1,916.

**56. NEON snow depth and understory phenology images (DP1.00042.001), served by PhenoCam** ([page](https://data.neonscience.org/data-products/DP1.00042.001))
- Places: 47 sites across the USA in the NEON list, one understory camera each. PhenoCam lists 49 such cameras; 2 are test cameras at headquarters. One site (DELA) stopped on 2025-10-08.
- Cameras: One camera type for all sites. The NEON document gives a 6.2 mm lens. No EXIF in the frames. NEON states that this camera has no calibration requirement.
- Depth: No depth map. Three staff gauges per site are described in NEON.DOC.001882. The 2.0 m gauge length comes only from the proposal and I could not confirm it. Camera to gauge distance is not stated.
- Licence: CC BY 4.0 ([source](https://phenocam.nau.edu/webcam/fairuse_statement/))
- Overlap and models: None found with the used, seen or reserved sets. Not on the lists of the five models.
- Privacy: Remote ground plots; no people seen.
- Size: Years of repeated frames from 47 sites; total size not counted. One frame per site is only tens of MB.
- Seen in the files: Viewed frames from 7 sites. Gauges seen at CPER, BART, UNDE, YELL, TOOL and NIWO; none at HEAL. No EXIF found.
- Not known: Gauge length and the distance to each gauge; sensor size, so focal length in pixels; how many sites have a gauge clearly in view.
- Why this rank: 47 widely spread places, open, clear licence, several gauges per view. Below the 70 places needed for a test alone, so use it as a top-up beside other sets.

**57. GOOSELoc (with GOOSE and GOOSE-Ex, one family)** ([page](https://huggingface.co/datasets/Skyy93/GOOSELoc))
- Places: 9,356 scenes in 181 map cells of 1 km (train 132, dev 37, test 17; a few shared) near Munich, four seasons. One region, so places are only partly independent.
- Cameras: Four Basler roof cameras, 2448x1000 after cropping, off-road vehicle
- Depth: 128-beam Velodyne LiDAR, one sweep per scene. Accuracy: unknown. Calibration is marked 'preliminary'. Convention: Points in metres in the vehicle frame; must be projected
- Licence: Ground data CC BY-SA 4.0; aerial photos CC BY 4.0
- Overlap and models: CONFIRMED: its ground data come from GOOSE, so GOOSE and GOOSE-Ex must stay out of training. Rohbau3D is also in Munich but inside building sites. Models: Not named in the five model papers.
- Privacy: unknown
- Size: 79.5 GB: cameras 40, LiDAR 26, aerial 4.5, model files 4.1
- Seen in the files: calibration.yaml says "preliminary": camera-to-laser alignment "not yet released" and the crop is "assumed". Depth cannot be put on the photos exactly today.
- Why this rank: 256 traverses on paper, but blocked until the authors release the final camera alignment.

**58. OSDaR23 (rail)** ([page](https://data.fid-move.de/dataset/osdar23))
- Places: Hamburg only, September 2021, several spots on the rail network. At most 45.
- Cameras: Several calibrated colour and infrared cameras, 3.9 to 10.3 MP, on a rail vehicle.
- Depth: Several lasers on the rail vehicle. Accuracy: unknown. Convention: Point clouds in metres. Project into the camera.
- Licence: The list says CC BY-SA 3.0 DE. I could not confirm it: the page is down.
- Overlap and models: None found. Models: Not named in any of the five model papers (text search).
- Privacy: unknown
- Size: 45 short sequences, 1,534 multi-sensor frames. Bytes unknown.
- Seen in the files: None: the page did not answer.
- Why this rank: A scene type no other set has. CONFLICT SETTLED: fresh test wins. Hamburg, like one MCD campus.

**59. NASA G-LiHT** ([page](https://glihtdata.gsfc.nasa.gov/files/G-LiHT/))
- Places: 53 photo folders listed (Alaska 24, Florida 16, New Hampshire 8, Oregon 5). Two are not new places: 'moved_20170607_Loudon' repeats Loudon and '20180721_pm_34_NOTDONE' repeats another. That leaves 51 flights. Each crosses several sites: 229 named laser folders share a date with the Alaska and Florida photo flights. Some Florida sites were flown before and after the 2017 hurricanes.
- Cameras: One camera model from 2017: Phase One iXU 1000-R, 11608x8708, Rodenstock 50 mm (read from EXIF of an Oregon photo). Field of view 56.2x43.7 degrees, 1 frame per second, GPS-IMU synchronised. Intrinsics come from EXIF and pixel pitch; no lens distortion file found. Per-photo metric position and roll, pitch and heading are published.
- Depth: Two Riegl VQ-480i laser scanners on the same aircraft, up to 12 points per square metre, classified LAS tiles. Stated position accuracy 10 cm horizontal and 20 cm vertical. The pose tables list standard deviations of 2 to 8 cm and 0.01 to 0.09 degrees. No depth maps: planar z must be rendered from the point cloud with the pose table.
- Licence: unknown (no named licence). The Data Policy text says NASA "promotes the full and open sharing of data with all users" and asks users to acknowledge the funding sources.
- Overlap and models: None by name with our used, seen or reserved sets. A name search of the five model papers found no mention.
- Privacy: No special terms seen. High-altitude landscape; faces not resolvable at 3 to 4 cm per pixel.
- Size: Total not stated. Two photos measured 4.1 MB (Florida) and 14.8 MB (Oregon). Laser tiles seen from under 1 MB to 212 MB each. A useful subset is a few photos per flight plus the matching laser tiles.
- Seen in the files: None yet.
- Not known: Camera-to-IMU angles, lens distortion, and height above ground per photo. I did not render laser into any photo. Whether every photo flight has a matching laser folder: none was found by name for the 2017 Acadia, MEF, Rachel, LI and CC flights.
- Why this rank: If photos are released it could give 70+ laser places by itself. BLOCKED today. Second check: (1) The proposal said the photo-to-trajectory link was not verified. It is published: 51 of 53 folders hold a loc_ref.txt table with time, position, roll, pitch, heading and their standard deviations. Acadia and the NOTDONE folder have none. (2) Use the '<folder>_loc_ref.txt' version where it exists: the plain loc_ref.txt in 20180731_am_shrub is 174 MB and holds wrong, ground-level rows; the plain file in 20180717_17

**60. Images&PointClouds Cultural Heritage Dataset** ([page](https://zenodo.org/records/14626611))
- Places: 5 buildings in Tuscany, Italy, named in the group's 2021 paper (doi 10.5194/isprs-archives-XLVI-M-1-2021-539-2021): Spedale del Ceppo (Pistoia), Ospedale di Sant'Antonio (Lastra a Signa), Basilica Santissima Annunziata, Certosa del Galluzzo and Cappella Buontalenti (all Florence).
- Cameras: Nikon D60 (3 buildings) and D80 (2 buildings), same 18 mm lens setting, 3872x2592. One K with 3 radial and 2 tangential terms per building (focal 3048 to 3054 px), one pose per photo. Poses are in an arbitrary photogrammetry scale; 2_transformation_matrix.txt in each RAR takes them to metres.
- Depth: Point cloud only. It is a Metashape reconstruction from these same photos, not the laser scan. Scale and position come from hand-picked points and then ICP against a laser scan, which is not included. Subsampled to 1 cm. No error against the scan is stated. We must render the depth ourselves.
- Licence: Creative Commons Attribution 4.0 International (Zenodo licence id cc-by-4.0) ([source](https://zenodo.org/records/14626611))
- Overlap and models: The larger MegaScenes collection has reconstructions of three of these buildings: Santissima Annunziata, Ospedale del Ceppo and Certosa (Florence). I read one metadata file for each of the 367 MegaScenes folders in MetricScenes, and none is one of these buildings; the nearest is Duomo (Pistoia). MegaDepth and AerialMegaDepth landmarks were not checked. No reserved site.
- Privacy: The paper says the work does not involve human subjects. No statement about visitors in the photos.
- Size: 31.28 GB in 5 RAR5 files
- Seen in the files: RAR indexes and headers read by range request: N_XX/1_Images/1_RGB/*.png, 2_labels, 3_camera_info/1_interior_parameters.txt and 2_exterior_parameters.txt, 2_PointCloud/1_point_cloud.txt and 2_transformation_matrix.txt. PNG header 3872x2592, 8-bit colour. The exterior file header is labelled 'X,Y,K' where the third column is Z. Cloud rows are X Y Z R G B label and, except for building 3, normals.
- Not known: Error of the cloud against the laser scan; how many photos show objects that were deleted from the cloud; overlap with MegaDepth landmarks.
- Why this rank: Real DSLR photos, 5 separate buildings, full lens model, metric scale tied to laser scans, open licence. It is a weak test: the surface comes from the same photos, and unwanted objects were deleted from the cloud. Use only pixels with nearby cloud support and check for removed foreground objects by hand.

**61. D4D (Dresden Dataset for 4D Reconstruction)** ([page](https://doi.org/10.25532/OPARA-1033))
- Places: Six pig cadaver sessions, one site
- Cameras: da Vinci Xi stereo endoscope, 894x714, calibration files given
- Depth: Zivid 2+ M60 structured light, joined to the endoscope by optical tracking. Accuracy: After hand curation the mean of the median gaps is 2.37 mm; 34% of points lie within 1 mm and 58% within 3 mm. Convention: Point clouds at the start and end of each clip; stereo depth is computed. Units not stated.
- Licence: CC BY 4.0 reported by the first agent from the DataCite record; the paper gives no separate data licence. I did not re-open that record.
- Overlap and models: None found. Models: None of the five by name; paper from March 2026.
- Privacy: unknown
- Size: unknown; 98 main clips and 30 lower-quality clips
- Seen in the files: None yet.
- Why this rank: Real structured light at endoscope range. A 2.4 mm gap is large at a few centimetres, and there are only six sessions. Low priority.

**62. IRIS (Industrial Room In Saclay)** ([page](https://zenodo.org/records/18671364))
- Places: One boiler room of 530 m2, from the record.
- Cameras: Two panoramic cameras. Full 2:1 spherical images, so no focal length is needed; perspective crops must be cut. Every panorama has a pose file: translation in millimetres and axis-angle rotation in the scan frame.
- Depth: 67 Z+F 5016C laser stations, more than 2.1 billion points, E57 files. The record says all modalities share one coordinate system. No accuracy figure for scans or image poses. The project page gives a tolerance only for the CAD model (2.56 sigma = +/-2 cm). For the Z+F photos the scan was taken from almost the same point (poses differ by about 1 mm in the two pairs read), so ray distance comes straight from the station scan; XPhase views need rendering from merged scans.
- Licence: cc-by-nc-nd-4.0 ([source](https://zenodo.org/records/18671364))
- Overlap and models: None found with used, seen or reserved sets. Not named in the papers of the five models (text search of the local copies).
- Privacy: No statement on the record. Industrial room.
- Size: 52.3 GB in total: photos 9.9 GB, scan stations 34.9 GB, the rest merged clouds, CAD model and annotations
- Seen in the files: Listed the photo zips and one scan zip. Read all three pose archives (67, 312 and 67 files; the XPhase text needs care with encoding), the headers of one Z+F photo (10000x5000) and one XPhase photo (16384x8192), and the signature of one E57 scan (about 1.1 GB each unpacked).
- Not known: Pose error of the XPhase photos and scan accuracy. The scan dates were not checked against the photo date (2023-05-11). Whether depth maps made from the scans count as a derivative that may not be shared under the ND term: keep them internal unless the authors agree.
- Why this rank: Rare industrial interior with dense laser, posed original photos and open files, in no model list. It adds only one place, so it helps variety, not the place count.

**63. HouseCat6D** ([page](https://sites.google.com/view/housecat6d/dataset))
- Places: 41 arranged scenes with 194 objects, all recorded inside one tracked capture space. Three sampled test scenes show the same kind of cluttered laboratory.
- Cameras: One hand-held rig. Intrinsics file per scene, e.g. fx 705.5, fy 703.0, cx 554.1, cy 432.4 for 1096x852 images.
- Depth: Objects scanned with an EinScan-SP structured-light scanner. Object pose from a tracked tip and infrared tracking, stated error 1.35 to 1.74 mm. Ready ground-truth depth maps exist in a depth_gt folder (16-bit, mm), aligned to the RGB. In one sampled frame they cover 16 percent of pixels, 0.37 to 0.77 m, median 0.48 m. The plain depth folder is sensor depth; do not use it.
- Licence: CC BY 4.0 ([source](https://github.com/Junggy/HouseCat6D))
- Overlap and models: No overlap found with used, seen or reserved sets. Not in the five models' lists in the rules file. Shares authors with HAMMER, which is already exposed; shared room or objects not ruled out.
- Privacy: No people targeted; none seen in 3 frames.
- Size: 275,192,809,670 bytes in 6 zips: validation 15.0 GB, test 32.3 GB, training 33.5, 65.7 and 127.6 GB, models 1.1 GB. Range requests work, so a few frames per scene can be taken for well under 1 GB.
- Seen in the files: Listed most of the test zip, read intrinsics for 2 scenes, viewed one frame from 3 scenes and decoded one depth_gt map and one sensor depth map (about 13 MB).
- Not known: Whether the room or objects are shared with HAMMER; whether depth_gt is planar z (likely, as rendered depth, but not stated).
- Why this rank: Clean licence, no login, accurate ready depth maps on objects, including glass and cutlery. Only one place, so use a few views per scene as a small part of a wider test.

**64. WideDepth benchmark (indoor, many lenses)** ([page](https://huggingface.co/datasets/IlyaInd/WideDepth))
- Places: 101 scenes but only 36 separate scanner positions, all in one office space
- Cameras: Virtual views cut from laser panoramas: fisheye at 120, 140, 165 and 195 degrees and a 90 degree pinhole
- Depth: Survey laser scanner. Accuracy: 1 to 2 mm; about 1 mm at 10 m. Convention: Dense depth and disparity; planar z or ray distance not stated
- Licence: None stated on the card or in the paper
- Overlap and models: None known. Same authors as WideDepth-train (outdoor). Models: Not named in the five model papers. Its authors tested UniK3D-L on it.
- Privacy: unknown
- Size: 46.6 GB, 33,257 files
- Seen in the files: None yet.
- Why this rank: One office, images rendered from scans, no licence stated. Lens check only.

**65. REAL3EXT** ([page](http://lttm.dei.unipd.it/paper_data/real3ext/))
- Places: 10 lab scenes
- Cameras: Kinect v2, ZED, RealSense R200, with a calibration file
- Depth: Line laser, seen from the left ZED view. Accuracy: unknown (not given). Convention: Millimetres; planar z or ray distance not stated
- Licence: unknown (none stated)
- Overlap and models: None found with our sets. Models: Not listed by any of the five models
- Privacy: unknown
- Size: unknown
- Seen in the files: None yet.
- Why this rank: Several sensors on the same scene, but tiny and in one lab.

**66. MAROON** ([page](https://zenodo.org/records/18254440))
- Places: One radar lab setup with 45 objects (paper) at 30, 40 and 50 cm. The files hold 46 object folders, including a second 'bunny box' placement and several versions of plates and balls. Count it as one place with about 40 distinct subjects.
- Cameras: Stereolabs ZED X, Intel RealSense D435i, Azure Kinect, and five DSLRs (four Canon EOS 250D, one EOS 5D Mark III). Intrinsics per capture for ZED and RealSense (read), DSLR cameras in a Metashape cams.xml. Transforms between all sensors in alignment.json.
- Depth: Reference: Agisoft Metashape from the 5 DSLRs, as mesh and per-photo depth TIFs with object masks. Sub-millimetre accuracy is quoted from other work, not measured here; calibration between sensors is expected to be 1 to 2 mm (paper). The paper defines depth along the axis perpendicular to the image plane, so planar z. ZED and RealSense depth are 16-bit PNGs in millimetres.
- Licence: cc-by-nc-4.0 ([source](https://zenodo.org/records/18254440))
- Overlap and models: None found with used, seen or reserved sets. Not named in the papers of the five models (text search of the local copies).
- Privacy: No statement on the record. A few captures show a real hand.
- Size: 194.15 GB in full. Useful parts: meta 0.7 MB, Kinect 4.85 GB, RealSense 1.79 GB, ZED 4.39 GB, photogrammetry 29.79 GB
- Seen in the files: Listed the RealSense (12,411 entries), ZED (11,345) and photogrammetry (6,164) zips. Read calibration files (ZED fx 743.1 at 1920x1200; RealSense colour fx 919.3 at 1280x720, depth scale 0.001) and depth PNG headers (16-bit). Each photogrammetry folder has rgb, depth, masked_depth, mask, meshes, cams.xml and a report.
- Not known: The 'error' field in alignment.json has a median of 0.004 for Kinect, 0.005 for RealSense but 0.10 for ZED (maximum 0.22); unit and meaning are undocumented where I looked, so check ZED alignment before trusting it. Unit of the DSLR depth TIFs. How the scale of the photogrammetry was fixed.
- Why this rank: Accurate depth at 30 to 50 cm, seen by four camera families, open files, in no model list. Narrow: one lab, objects in front of a black cloth, so use it only as a near-range check.

**67. LivingBIM** ([page](https://zenodo.org/records/17934615))
- Places: One recently built academic building: 8 rooms or hallways on 3 floors, counted from the archive names. Building name not stated; the authors are at The University of Texas at Austin and Concordia University.
- Cameras: Panoramas of 8192x4096 pixels (one opened), so intrinsics are fixed by the format. Each has a text file with position in metres and a quaternion. Several file names contain 'Setup' and a number, which suggests scanner stations. Camera model not stated.
- Depth: One merged coloured point cloud per room (.pts: x, y, z in metres to 1 mm, intensity, RGB). No depth maps; render ray distance from the cloud at each panorama position. Scanner model and accuracy are not stated in the record.
- Licence: cc-by-4.0 ([source](https://zenodo.org/records/17934615))
- Overlap and models: None found with our used, seen or reserved sets. A name search of the five model papers found no mention.
- Privacy: No statement in the record.
- Size: 15.2 GB in 9 archives. Needed parts only (45 panoramas and 8 merged clouds) can be read by range request: about 0.23 GB of photos plus about 4.2 GB of compressed clouds.
- Seen in the files: Listed all 9 zip directories remotely. Example files: L3_C102/L3_C102.pts (252 MB compressed, 1.17 GB raw), L3_C102_pano/GLT_L3_C102- Setup119.jpg (4.7 MB, 8192x4096) and .txt ('position = [2.16833, -0.0839484, 0.00333508]'). L1_CR102.zip uses Deflate64; the other archives use ordinary deflate.
- Not known: Scanner model and accuracy, building name, occlusion between merged stations when rendering, and whether the other 43 posed panoramas line up as well as the one tested.
- Why this rank: Open licence, posed panoramas and laser-style clouds in the same frame, and not in any of the five model papers. It counts as one place only, so it is a small addition for panorama cameras.

**68. SZU-Campus-GLVI** ([page](https://zenodo.org/records/20604186))
- Places: One campus and its surroundings (Shenzhen University). 13 sequences, but 9 of them (1 to 8 and 13) start between 19:51 and 21:47 local time by the bag clocks. The daytime ones start between 11:46 and 12:40 on one day, and at least seq9, seq10 and seq12 start at the same road corner.
- Cameras: Two fisheye cameras, left and right, both in the bags as colour JPEG at 760x1008. calibration.json gives OPENCV_FISHEYE k1 to k4, focal about 1190 px at 3040x4032, so divide by 4. LiDAR-to-camera transform is given for each. RTK position in the bags.
- Depth: Livox Mid-360 points, metres, 'Measurement Error < 0.02 m' and 100 m range (README). Sparse: about 20,000 raw points per scan, of which roughly 2,000 to 7,500 fall in each image. Points give either z or ray distance. I projected one daytime scan with the given calibration; it lined up with palm trunks, a lamp post and road signs to within a few pixels by eye. No calibration error is stated.
- Licence: CC BY 4.0 (GitHub page: 'Dataset: CC BY 4.0'; Zenodo licence id cc-by-4.0) ([source](https://zenodo.org/records/20604187))
- Overlap and models: None found with used, seen or reserved sets; not in the lists of the five models.
- Privacy: The authors describe dense crowds. No statement about blurring faces or plates was found.
- Size: 38.83 GB in 13 zips plus calibration.json. Daytime subset: seq9 to seq12, 20.85 GB; smallest daytime file is seq11 at 3.06 GB.
- Seen in the files: Listed several zips (each holds data_N.bag files). Topics: /camera/left/jpeg, /camera/right/jpeg, /livox/lidar (PointCloud2 with x, y, z, intensity, tag, line, timestamp), /livox/imu, /rtk/gnss_soln, /rtk/raw_obs. Decoded first frames of most sequences and projected scans from seq2 and seq12.
- Not known: Frame totals; calibration error; how much of the night sequences is lit indoor footage; motion smear while moving; meaning of seq3/data_2_new.bag beside data_2.bag.
- Why this rank: Open, metric, and the calibration checks out, but it is one campus and most sequences are outdoors at night with nearly black images. Useful as a small fisheye add-on from the four daytime sequences. Counts as one place.

**69. Pix3D (IKEA furniture part)** ([page](https://github.com/xingyuansun/pix3d))
- Places: Number of rooms unknown. 5,371 internet photos are neither truncated nor occluded, covering 163 product names. Some are plain catalogue shots with no room.
- Cameras: Unknown web cameras. 2 of 20 sampled photos kept a focal-length tag. The focal length in the file is fitted from keypoints and is not reliable: values run from 0.4 to 41,667 mm on an assumed 32 mm sensor.
- Depth: No metric value in the dataset. Models are normalised and the paper says many CAD models in the source IKEA set have an incorrect scale. Size must come from IKEA product data, checked product by product. Pose and distance depend on the fitted focal length, so do not use them.
- Licence: Creative Commons Attribution 4.0 International License ([source](https://github.com/xingyuansun/pix3d))
- Overlap and models: No overlap found with used, seen or reserved sets. Not in the five models' lists in the rules file. Photos are public web images, so image encoders may have seen them.
- Privacy: Home interiors collected from the web; people may appear. The dataset licence may not cover the photographers' own rights.
- Size: 3,783,261,880 bytes. 10,069 images, of which 8,522 use IKEA models: 8,096 internet and 426 from IKEA. Single files can be fetched by range request; the 8,096 internet photos add up to about 0.93 GB, median about 45 kB each.
- Seen in the files: Listed the zip, read the full annotation file (5.8 MB compressed) and fetched 20 photos by range request; viewed 5 of them.
- Not known: Room count, near-duplicate rate, correct product variant per photo, camera distance.
- Why this rank: Only as an object-size test on products whose published dimensions and model proportions are checked first. It offers many real homes, but no measured distance, no camera data and small images.

**70. Fengtai Wanda Plaza indoor localisation set** ([page](http://vision.ia.ac.cn/Faculty/wgao/data_code/data_indoor_localizaiton/data_indoor_localization.htm))
- Places: 1 shopping mall
- Cameras: Three Huawei phones and a panorama scanner. Phone intrinsics not seen.
- Depth: Scanner depth panorama of 1024x512. The 8192x4096 depth is filled in by the authors' method. Accuracy: unknown. Convention: unknown
- Licence: unknown (none; footer says All Rights Reserved)
- Overlap and models: None found with our sets. Models: Not listed by any of the five models
- Privacy: unknown
- Size: unknown. 679 panoramas, 2,664 phone photos
- Seen in the files: None yet.
- Why this rank: A real mall with phone photos, but one place and rights are not given.

**71. OutcropDepth** ([page](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/UY2DLQ))
- Places: 23 outcrop sites in Italy, Croatia, Malta, Oman and Qatar, from the description in the DataCite record. No site list could be read, so how far apart the sites are and how frames divide among them is unknown.
- Cameras: UAVs, DSLR and mirrorless cameras, smartphones, tablets; up to 6000x4000; per-image self-calibrated model with radial, tangential and affinity terms. Number of camera models not stated. Metric poses not mentioned.
- Depth: 64-bit float TIFF rendered from manually refined SfM-MVS reconstructions, dense. The description gives a mean deviation of about 5 mm against a FARO Focus S350 laser survey, written as a single survey, so it may cover one site only. How metric scale was set at each site (control points, scale bars, GPS) is NOT stated. Planar z or ray distance is not stated.
- Licence: Creative Commons Zero v1.0 Universal (DataCite record, SPDX id cc0-1.0, with openAccess flag). Not read on the dataset's own page. ([source](https://api.datacite.org/dois/10.7910/dvn/uy2dlq))
- Overlap and models: None of the five models' training lists names it and it is not in our used, seen or reserved sets. The same group's GeoDepth (doi 10.7910/DVN/HJM2FT, CC0, 8,272 images, 10.4 GB, 788 files) covers the same five countries and has been public since 2025-05-17. Many images are probably shared, though I could not confirm this. Treat the two as one set.
- Privacy: No statement found; rock faces, people unlikely.
- Size: 617.2 GB in 273 files (270 zip files, most about 2.4 GB; 3 tables of 110 kB, 219 kB and 768 kB)
- Seen in the files: No file could be opened. Seen only in DataCite: 273 sizes summing to 617.2 GB, 270 application/zip and 3 text/tab-separated-values, version 2.0, available 2026-08-20.
- Not known: Whether a person can download it without a guestbook or terms box; scale source per site; whether the laser check covers more than one site; z or ray; depth units; file layout and which zip holds which site; overlap with GeoDepth.
- Why this rank: Conditional. If the files open and scale is documented per site, 23 sites with many cameras make this the most useful set in this batch. Until then neither download nor metric scale is shown, so do not count its sites as test places yet.

## TRAINING candidates (ranked)
| # | Dataset | Kind | Places | Depth | Licence | Access | Size | Checked |
|---:|---|---|---:|---|---|---|---|---|
| 1 | [OctoSense](https://huggingface.co/datasets/anthonytec2/OctoSense) | driving | 205 | Ouster OS1-64 laser. 61 scans (about 6 s) are added together and moving objects removed. ... | MIT | open download | 8.50 TB. 371 car sequences, 9 boat, 2 ... | yes, sample passed |
| 2 | [ORAD-3D (off-road, China)](https://github.com/chaytonmin/ORAD-3D-Dataset-For-Off-Road-Autonomous-Driving) | off-road driving | 145 | Spinning LiDAR projected to the photo: 16-bit PNG, metres = value / 256, planar z, about ... | GitHub README: 'Our codes and dataset ... | open download | 325.5 GB in 145 zips on ModelScope ... | yes, twice |
| 3 | [Infinigen2 Flying Indoors](https://huggingface.co/datasets/infinigen/infinigen2-flying-indoors) | indoor | 4000 | Exact, from the renderer. Accuracy: Exact for the rendered shape; some surfaces are ... | BSD-3-Clause | open download | 3,001 GB; 16,000 stereo clips of 24 ... | yes, sample passed |
| 4 | [GeoNadir FAIR Data](https://registry.opendata.aws/geonadir-fair-data/) | aerial | 426 | Photogrammetry; the surface model is optional. Accuracy: Not stated. Scale mostly comes ... | CC-BY-4.0 | open download | 27.3 TB of raw photo zips (proposer) | yes |
| 5 | [InFlux++ Synth (Princeton, ECCV 2026)](https://huggingface.co/datasets/princeton-vl/InFlux-Synth) | synthetic, zoom lenses | 818 | Rendered planar z in metres, float32 .npy, pixel aligned. Two versions: DepthSharp (ideal ... | cc-by-4.0 | open download | 3.08 TiB (3.38 TB). Per depth video: ... | yes |
| 6 | [DROID](https://droid-dataset.github.io/) | indoor | 52 | Not measured. FoundationStereo on the factory-calibrated ZED pair, registered to the left ... | Paper: "CC-BY 4.0 license". ... | open download | Raw stereo 8.7 TB. Ready version: 224.3 ... | yes, twice |
| 7 | [HOI4D](https://hoi4d.github.io) | close-up, objects, people | 282 | Time of flight and active stereo, by the first list's reading of the paper. Accuracy: Not ... | CC BY-NC 4.0 | browser only | RGB 21.7 GB (one zip), depth 118 GB (7 ... | yes |
| 8 | [OverMaps-1K](https://huggingface.co/datasets/OverTheReality/OverMaps_1k) | indoor and outdoor, phones | 1000 | (1) Raw iPhone LiDAR depth for some scenes. (2) 'depth_est': computed by multi-view ... | cc-by-nc-4.0 (card text: 'Creative ... | click-through licence | 3,895.5 GB: computed depth 1,802.5 GB ... | yes |
| 9 | [EgoAtlas (FPV Labs)](https://huggingface.co/datasets/fpvlabs/ego-atlas) | head-worn stereo, workplaces | 118 | No depth maps. The card says the pairs are rectified and calibrated so depth is metric, ... | CC BY 4.0 | form or request | 15.6 TB; 1,000 hours; 23,245 episodes, ... | yes |
| 10 | [DANS Data Station Archaeology (Dutch excavation photo archives)](https://archaeology.datastations.nl/) | photos with a scale bar | 1650 | No depth map. Size comes only from the rod in the photo. Rod length is not stated in the ... | CC-BY-4.0 | open download | 156,236 public CC-BY-4.0 JPEG files. ... | yes |
| 11 | [SynthHuman (Microsoft DAViD)](https://github.com/microsoft/DAViD) | close-up, objects, people | unknown | Exact rendered z-depth (planar) in centimetres, one float32 channel in EXR, pixel ... | "CDLA-2.0"; the licence file is titled ... | open download | about 330 GB in 60 ZIPs of 5,000 ... | yes, twice |
| 12 | [EventKitchen](https://doi.org/10.4121/583f8a2f-5448-4a9f-84c7-caaca92b1835.v2) | kitchens, close-up | 13 | RealSense active stereo, 1280x720, 16-bit per the paper, planar z as RealSense outputs ... | CC BY 4.0 | open download | 900.5 GB, nearly all event data and ... | yes |
| 13 | [WMGStereo-150k](https://huggingface.co/datasets/princeton-vl/WMGStereo) | synthetic | unknown | Exact render (stored as disparity). Accuracy: Exact. Convention: Disparity plus ... | BSD-3-Clause (dataset card) | open download | 1,487 GB, 484 archives | yes |
| 14 | [AerialMetric (ECCV 2026)](https://huggingface.co/datasets/Kuiee/AerialMetric-ECCV2026) | aerial | 62 | Lidar for the UAVScenes and GauU-Scene V2 parts; photogrammetry elsewhere; Synthetic part ... | DATA_LICENSE.md in ... | open download | 244.7 GB stored | yes |
| 15 | [HABI-12K](https://huggingface.co/datasets/Inception3D/HABI-12K) | indoor | 12081 | Exact shape from the renderer, but scale is partly estimated. Accuracy: Scale is not ... | CC BY-NC 4.0 | form or request | 2,429 GB; 2.16 million panoramas of ... | yes |
| 16 | [PBR-Rooms](https://huggingface.co/datasets/pbr-rooms-benchmark/PBR-Rooms) | synthetic | 1000 | Exact render. Accuracy: Exact. Convention: Metres. z or ray not confirmed. | CC BY-NC 4.0 (dataset card) | open download | 1,179 GB | yes, sample passed |
| 17 | [KUCL (Korea University)](https://zenodo.org/records/2640062) | 360 degrees, indoor and outdoor | 2 | Velodyne VLP-16 single scans in metres as text, 20,636 points in the scan read, reaching ... | 'Creative Commons Attribution 4.0 ... | open download | 4.80 GB in two zips; small enough to ... | yes, twice |
| 18 | [Helvipad (360-degree stereo)](https://huggingface.co/datasets/chcorbi/helvipad) | 360 degrees, indoor and outdoor | 1 | Ouster OS1-64 LiDAR projected into the panorama. Accuracy: LiDAR error not given. ... | Conflict: metadata cc0-1.0, card text ... | open download | 105.2 GB | yes |
| 19 | [M3ED](https://m3ed.io/) | car, legged robot, drone | 15 | Ouster laser, summed into depth images. Accuracy: not confirmed. Convention: Metres. ... | CC BY-SA 4.0 | open download | 68 recording folders seen in the ... | yes |
| 20 | [GND (Global Navigation Dataset)](https://people.cs.gmu.edu/~xiao/Research/GND/) | campus robots, 360 degrees | 9 | VLP-16 (16 beams) or Ouster OS1-32 point clouds at 10 Hz, sparse, metres. Per-campus zips ... | CC0 1.0 | open download | 875.6 GB, 205 files, none restricted. ... | yes, twice |
| 21 | [Insta360 IMU metric-scale surveys](https://huggingface.co/datasets/OverTheReality/insta360-imu-metric-scale-surveys) | 360 degrees, motion sensor | 9 | 3DMakerPro Eagle handheld LiDAR scans, tied to photo models by a scale transform. ... | CC BY-NC 4.0 | click-through licence | 6 to 6.8 GB | yes |
| 22 | [EgoWalk](https://huggingface.co/datasets/EgoWalk/trajectories) | body-worn, indoor and outdoor | unknown | ZED stereo software. Not laser. Accuracy: Not stated. Convention: Metric stereo depth; ... | MIT | open download | 267.7 GB (a second, raw repository is ... | yes, sample passed |
| 23 | [Princeton365](https://huggingface.co/datasets/p365/princeton365) | indoor | unknown | ZED X software stereo depth. Accuracy: unknown. Camera path error is millimetre level. ... | BSD-3-Clause | open download | 449.7 GB | yes |
| 24 | [CM-EVS (Blender indoor part only)](https://huggingface.co/datasets/CM-EVS-Dataset/cmevs-erp-eval) | indoor | 326 | Exact, from the renderer. Accuracy: Exact for the model. Whether the source models are ... | CC BY 4.0 (for the Blender part) | open download | 120 GB; 13,631 panoramas | yes |
| 25 | [UAVFF3D](https://github.com/yanxian-ll/UAVFF3D) | aerial | 107 | Zenmuse L2 lidar in 3 areas; photogrammetry in the other real scenes; exact render in the ... | CC BY-NC 4.0 for the data ... | click-through licence | GB unknown. 170k real images, 370k ... | yes |
| 26 | [HSSD; we would render it)](https://huggingface.co/datasets/hssd/hssd-hab) | synthetic | 211 | Our own render of 3D models. Accuracy: Exact to the model. The paper says objects mostly ... | CC BY-NC 4.0 (dataset card) | open download | 15.6 GB (compressed version); ... | yes |
| 27 | [THAB Equirectangular Dataset](https://zenodo.org/records/16779617) | driving, 360 degrees | 2 | Ouster OS2-128 Rev 7 LiDAR moved into the camera frame and projected to the same ... | cc-by-nc-4.0 (Zenodo licence field) | open download | 3.97 GB, one zip | yes, twice |
| 28 | [SANPO](https://github.com/google-research-datasets/sanpo_dataset) | body-worn, outdoor | 4 | Metric stereo, no laser. Sparse maps from the ZED SDK at photo size, and CREStereo ... | 'Creative Commons V4.0' as worded; the ... | open download | about 6 TB including synthetic. ... | yes, twice |
| 29 | [WristDepth-procedural](https://huggingface.co/datasets/christianengel/WristDepth-procedural) | close-up, objects, people | unknown | Exact, from the renderer (Blender). Accuracy: Exact. Convention: Planar Z, 16-bit PNG, ... | CC BY 4.0 (renders); assets CC0; ... | open download | 53.4 GB: realistic set 13.8 GB, clean ... | yes |
| 30 | [XRStereo](https://huggingface.co/datasets/facebook/xrstereo) | synthetic | unknown | Exact render. Accuracy: Exact. Real size of the placed objects not confirmed. Convention: ... | CC BY-NC 4.0 (dataset card) | open download | 372.8 GB in 72 parts; smallest part 3.6 ... | yes |
| 31 | [WideDepth-train (outdoor fisheye)](https://huggingface.co/datasets/IlyaInd/WideDepth-train) | outdoor, 180-degree fisheye | unknown | Two Livox Mid-360 LiDARs projected into the images. Accuracy: No number. About 8.1 ... | CC BY-NC 4.0 | open download | 117.9 GB; single files can be fetched | yes |
| 32 | [UAVScenes / MARS-LVIG](https://huggingface.co/datasets/sijieaaa/UAVScenes) | aerial | unknown | Livox Avia lidar per frame, plus maps. Accuracy: Not recorded: unknown. Convention: Lidar ... | The card contradicts itself: the tag ... | open download | 37.06 GB (every 5th frame) | yes |
| 33 | [LingBot-Depth (mdm_depth)](https://huggingface.co/datasets/robbyant/mdm_depth) | indoor | unknown | Two maps, 16-bit PNG in mm: raw sensor depth, and 'ground truth' that is really stereo ... | Conflict on the same page: metadata ... | open download | 2.71 TB of unique files (3.03 TB ... | yes, twice |
| 34 | [OccuFly (CVPR 2026)](https://huggingface.co/datasets/markus-42/OccuFly) | aerial | unknown | Photogrammetry (SfM + MVS). No lidar. Accuracy: Only reprojection error 1.24 px ... | CC BY-NC-SA 4.0 | open download | 563 GB, including predicted depth that ... | yes |
| 35 | [UAV3DCrop](https://huggingface.co/datasets/Link-Dev/UAV3DCrop) | aerial | 8 | Photogrammetry (Agisoft Metashape multi-view stereo), scaled by RTK camera positions. ... | cc-by-4.0 | open download | 987 GB images plus 309 GB depth ... | yes, twice |
| 36 | [TUM Downtown (TUM2TWIN)](https://zenodo.org/records/15282970) | aerial | 1 | Drone laser scan from the same flight; the project states 0.08 m absolute and 0.05 m ... | cc-by-4.0 (Zenodo record of the drone ... | open download | 767 GB in all; drone record version ... | yes, twice |
| 37 | [stereo-dataset](https://huggingface.co/datasets/stereo-dataset/stereo-dataset) | synthetic | unknown | Exact render. Accuracy: Exact, with log coding. Convention: Planar z in metres: 0.1 x ... | CC BY 4.0 (dataset card) | open download | 631 GB | yes |
| 38 | [CrossLoc Benchmark](https://zenodo.org/records/6376262) | aerial | unknown | Z-buffer rendered from a 3D model. Source of the model not confirmed. Accuracy: unknown. ... | CC0 | open download | About 111.4 GB | yes |
| 39 | [GraspClutter6D](https://huggingface.co/datasets/GraspClutter6D/GraspClutter6D) | close-up, objects, people | unknown | Active stereo, time of flight, structured light. Accuracy: Mean error after correction: ... | CC BY-SA 4.0 (HF card) | open download | 219.6 GB; 52,000 images | yes |
| 40 | [NVIDIA PhysicalAI-SmartSpaces](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) | indoor | unknown | Exact, from the simulator. Accuracy: Exact for the simulation. Convention: PNG inside ... | CC BY 4.0 | open download | 7,753 GB in all; 2025 part 3.31 TB, ... | yes |
| 41 | [Yonder](https://huggingface.co/datasets/astralhf/yonder) | synthetic | unknown | Exact render. Accuracy: Exact. Convention: float16, metres. z or ray not confirmed. | CC BY-NC 4.0 (from HSSD) | open download | 3,735 GB; 387,527 viewpoints x 12 ... | yes |
| 42 | [MUN-FRL](https://mun-frl-vil-dataset.readthedocs.io/en/latest/) | aerial | unknown | Velodyne VLP-16 lidar with RTK/PPK. Accuracy: Not stated. The UAVScenes paper notes that ... | CC BY 4.0 | open download | 9 sequences, 27.2 to 89.9 GB each, ... | yes |
| 43 | [BIDCD (Bosch Industrial Depth Completion Dataset)](https://zenodo.org/records/5172207) | close-up, objects, people | unknown | D415 views cleaned, fused into a mesh and projected back. Accuracy: Authors say about 2 ... | CC BY 4.0 | open download | Images and depth: 120.2 GB in this one ... | yes |
| 44 | [Robot@Home2](https://zenodo.org/records/10928908) | indoor | unknown | Consumer RGB-D sensor. Accuracy: unknown. Convention: unknown | CC BY 4.0 | open download | 13.72 GB plus a 0.52 GB database | yes |
| 45 | [UAV Surveying (three power / industrial structures)](https://zenodo.org/records/8092129) | aerial | 3 | Ouster OS1-128 Rev7 point clouds, sparse, not projected. Camera to LiDAR only by chaining ... | cc-by-4.0 (Zenodo licence field) | open download | 79.5 GB without the duplicate: 25.83 GB ... | yes, twice |
| 46 | [PACE](https://huggingface.co/datasets/qq456cvb/PACE) | close-up, objects, people | unknown | D415 active stereo; scanned object models with poses. Accuracy: Not stated. Unknown. ... | MIT, except models 693-1260 (CC BY 4.0) ... | open download | 871.7 GB in all; real test 61.8 GB, ... | yes |
| 47 | [SAGE-10k](https://huggingface.co/datasets/nvidia/SAGE-10k) | synthetic | unknown | Our own render of AI-generated objects. Accuracy: Exact to the model, but object height ... | Apache-2.0 (dataset card) | open download | 1,026 GB | yes |
| 48 | [FATDOM-DB](https://zenodo.org/records/18940068) | aerial | unknown | Photogrammetry with ground control. Accuracy: WEAK: check-point RMSE runs from 0.49 to ... | CC BY 4.0 | open download | Data.zip 6.95 GB | yes |
| 49 | [Objectron](https://github.com/google-research-datasets/Objectron) | close-up, objects, people | unknown | Phone motion sensors and tracking: sparse points, planes and true-size 3D boxes. No dense ... | Computational Use of Data Agreement ... | form or request | 4.4 TB total, 1.9 TB raw video, by the ... | yes |
| 50 | [HumanStereo](https://huggingface.co/datasets/asergiu/HumanStereo) | close-up, objects, people | unknown | Exact, from the renderer. Accuracy: Exact. Convention: Centimetres, on the raw image; Z ... | CC BY-NC 4.0 | open download | 1.196 TB; 417,280 stereo captures | yes |
| 51 | [MolmoSpaces; we would render it)](https://huggingface.co/datasets/allenai/molmospaces) | synthetic | unknown | Our own render. Accuracy: Exact to the model. Real object sizes not confirmed. ... | ODC-BY and CC BY 4.0 (card metadata ... | open download | 13,232 GB in all, split into packages | yes |
| 52 | [Heritage3DMtl](https://zenodo.org/records/13370335) | aerial | unknown | Photogrammetry (clouds and meshes). Scale source not stated. Accuracy: unknown. ... | CC BY 4.0 | open download | 15.69 GB, 17 zips | yes |
| 53 | [D405 Hand-Surface Depth](https://huggingface.co/datasets/muxiddin19/d405-hand-surface-depth) | close-up, objects, people | unknown | Short-range passive stereo of the D405. Accuracy: The card quotes under 0.5 mm at 35 cm, ... | CC BY-NC 4.0 | open download | 52.4 GB; 53,300 pairs | yes |
| 54 | [BEDLAM2 depth](https://huggingface.co/datasets/Intelligent-Systems/BEDLAM2-depth) | synthetic | 9 | Exact rendered depth, 16-bit float in the red channel of a multilayer EXR (layer ... | "BEDLAM2 License: Data & Software ... | form or request | Depth repository 16.70 TB; image ... | yes, twice |
| 55 | [Rocktopo](https://zenodo.org/records/13838949) | aerial | unknown | Terrestrial laser (Trimble X7). Accuracy: Not recorded: unknown. Convention: No depth ... | CC BY 4.0 | open download | 29.05 GB (photos 4.36 and 5.19, scans ... | yes |
| 56 | [WE3DS (crops and weeds)](https://zenodo.org/records/7457983) | close-up, objects, people | unknown | Calibrated stereo. Accuracy: About 1.6 mm at 90 cm height (paper). Convention: Distance ... | CC BY 4.0 | open download | 10.8 GB, one file; 2,568 images | yes |
| 57 | [HO-Cap](https://huggingface.co/datasets/JWRoboticsVision/HO-Cap-Dataset) | close-up, objects, people | unknown | RealSense active stereo and HoloLens depth. Accuracy: unknown. Convention: PNG; unit not ... | CC BY 4.0 | open download | 119.3 GB; 64 videos, 656,000 RGB-D ... | yes |
| 58 | [UnrealMVS](https://huggingface.co/datasets/flw-tu-dortmund/UnrealMVS) | synthetic | unknown | Exact render. Accuracy: Exact. Convention: Metres in EXR files. Ray or z not stated. | CC BY 4.0 (dataset card) | open download | 581 GB, 13,500 frames | yes |
| 59 | [PanoHK360](https://huggingface.co/datasets/adadai3132/PanoHK360) | streets, 360 degrees | unknown | RIEGL VUX-1HA22 mobile survey LiDAR. Accuracy: Not stated on the card; survey-grade ... | CC BY 4.0 | click-through licence | 4.72 TB in all; one zip of 2.77 GB is ... | yes |
| 60 | [Baltic coast drone surveys](https://zenodo.org/records/14655548) | aerial | unknown | None supplied. We would run photogrammetry with RTK positions. Accuracy: unknown. ... | CC BY-SA 4.0 (also records 14655290 and ... | open download | 31.4 / 32.0 / 20.9 GB; 3,606 / 3,663 / ... | yes |
| 61 | [OmniScene](https://huggingface.co/datasets/henryzhou998/OmniScene) | synthetic | unknown | Exact render. Accuracy: Exact. Convention: Stored value / 256 = metres. z or ray not ... | CC BY-NC 4.0 (dataset card) | open download | 1,643 GB, 564 sequences | yes |
| 62 | [KITScenes Multimodal (without Karlsruhe)](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal) | driving | unknown | Seven lasers. Accuracy: not confirmed. Convention: Point clouds in metres. Project into ... | CC BY-NC 4.0 (card tag) plus the ... | click-through licence | 16.63 TB now (the list said 12.1 TB). ... | yes |
| 63 | [VPAIR](https://github.com/AerVisLoc/vpair) | aerial | unknown | Rendered from public height data. Accuracy: Not recorded: unknown. Convention: Rendered ... | Own terms: academic only, no commercial ... | open download | 20.5 GB full; sample 0.86 GB | yes |
| 64 | [InfinigenSV](https://huggingface.co/datasets/MatchLab/InfinigenSV) | synthetic | unknown | Exact render. Accuracy: Exact. Convention: Metres. z or ray not confirmed. | CC BY-NC-SA 4.0 (dataset card) | open download | 3,114 GB; a related set, ... | yes |
| 65 | [HILO](https://zenodo.org/records/15263380) | close-up, objects, people | unknown | Time of flight; 253 objects also scanned and posed. Accuracy: unknown. Convention: unknown | CC BY 4.0 | open download | 39.5 GB, one zip; 32,256 images | yes |
| 66 | [RoboSense (SJTU / SenseAuto, CVPR 2025; used in the RoboSense Challenge)](https://github.com/suhaisheng/RoboSense) | outdoor on foot (street-sweeping robot ... | 22 | Point clouds from 5 LiDARs: Hesai Pandar40M on top, 3 Zvision ML30s and 1 Livox Horizon. ... | Conflict: Hugging Face tag ... | open download | 705.4 GB: image trainval 162.6 GB, ... | yes |
| 67 | [L2D, Learning to Drive (Yaak and Hugging Face LeRobot)](https://huggingface.co/datasets/yaak-ai/L2D) | Real. Driving-school cars with one ... | 30 | No depth. Scale from vehicle speed, GPS and camera positions. The blog lists a ... | apache-2.0 | open download | 100,000 episodes at 10 fps, 5.56 TB ... | yes |
| 68 | [PApple_RGB-D-Size](https://zenodo.org/records/7260694) | close-up, objects, people | unknown | Photogrammetry, plus measured fruit diameters. Accuracy: Not stated. How the scale was ... | CC BY 4.0 | open download | 13.6 GB data plus a 0.9 GB model file; ... | yes |
| 69 | [smapshot](https://smapshot.heig-vd.ch) | aerial | unknown | Would be rendered from the Swiss terrain model. Accuracy: unknown; volunteer poses have ... | Set per photo; not confirmed by me | unknown | unknown | yes |
| 70 | [Isar riverbed near Wallgau](https://zenodo.org/records/21460578) | aerial | unknown | Drone lidar in four surveys, photogrammetry in two. Accuracy: Not recorded: unknown. ... | CC BY 4.0 | open download | 80.5 GB; zips of 4.6 to 9.8 GB | yes |
| 71 | [HomebrewedDB (BOP version)](https://huggingface.co/datasets/bop-benchmark/hb) | close-up, objects, people | unknown | Structured light and time of flight. Accuracy: unknown. Convention: BOP depth image with ... | CC0 1.0 Universal | open download | 83.8 GB; PrimeSense validation 2.36 GB, ... | yes |
| 72 | [DDOS](https://huggingface.co/datasets/benediktkol/DDOS) | synthetic | unknown | Exact render. Accuracy: Exact to 16-bit steps over 0 to 100 m. Convention: 16-bit, linear ... | CC BY-NC 4.0 (dataset card) | open download | 273 GB stored; 340 flights, 34K images | yes |
| 73 | [WildCross (and its extension M3GA-Wild)](https://data.csiro.au/collection/csiro:72329) | forest / outdoor on foot | 2 | Semi-dense depth and normals per image, 16-bit PNG in mm (loader script), projected from ... | Creative Commons Attribution ... | open download | WildCross 4.20 TB (4,197,062,606,124 ... | yes |
| 74 | [BoatScenes](https://doi.org/10.4121/2a92a063-9881-4708-9520-ec81afead7d3.v2) | other: city canals seen from a boat | 2 | RoboSense M1 Plus and Velodyne VLP-16 point clouds in metres, motion-corrected, stored in ... | CC BY 4.0 | open download | 63.9 GB in 11 files. Smallest useful ... | yes |
| 75 | [FrodoBots-Mini-4K (and sister sets FrodoBots-2K, Berkeley-FrodoBots-7K)](https://huggingface.co/datasets/BitRobot/FrodoBots-Mini-4K) | Real. Small remote-driven sidewalk ... | 45 | No depth. Scale from wheel speed (95 mm wheels on Mini+ per the SDK page), GPS, IMU and ... | CC BY-SA 4.0 | open download | About 2.0 TB in 1,139 tar shards of up ... | yes |
| 76 | [USGS river and gauge webcams (NIMS / HIVIS)](https://apps.usgs.gov/hivis/) | Real fixed-camera photos of streams, ... | 36 | No depth map. Gauges are marked in feet and tenths, readable in the 9 frames viewed. ... | U.S. "Public Domain" | open download | 1,470 cameras in all; 41 name a staff ... | yes |
| 77 | [MonoDBH (tree trunks with a hand at arm's length)](https://doi.org/10.5281/zenodo.19412511) | Real close phone photos of tree trunks, ... | 42 | No depth map. Distance follows from the photographer's arm length (33 to 47 cm, 43 cm for ... | cc-by-4.0 | open download | 5.20 GB zip with 978 photos, plus a 144 ... | yes |
| 78 | [HOT3D](https://huggingface.co/datasets/bop-benchmark/hot3d) | close-up, objects, people | unknown | Motion-capture poses of scanned objects and hands. No depth image; it must be rendered ... | HOT3D Dataset License Agreement (29 May ... | click-through licence | 762 GB on HF | yes |
| 79 | [IPD (Industrial Plenoptic Dataset)](https://huggingface.co/datasets/bop-benchmark/ipd) | close-up, objects, people | unknown | Structured light by the first list; not re-checked. Accuracy: unknown. Convention: BOP ... | Conflict confirmed: HF card CC BY 4.0, ... | open download | 257.1 GB; validation 6.07 GB, test 83.5 ... | yes |
| 80 | [PanoCity](https://huggingface.co/datasets/YijingGuo/PanoCity) | synthetic | unknown | Render in Unreal Engine 5 with AirSim. Accuracy: Exact to the model. True metre scale is ... | CC BY 4.0 (dataset card) | open download | 1,510 GB stored (card says 1.4 TB); ... | yes |
| 81 | [DREDS and STD](https://github.com/PKU-EPIC/DREDS) | close-up, objects, people | unknown | STD: sensor depth plus depth from posed object models. DREDS: simulated noisy depth and ... | CC BY-NC 4.0 (README licence section) | open download | 130,000 synthetic and about 38,000 real ... | yes |
| 82 | [TartanGround](https://huggingface.co/datasets/theairlabcmu/TartanGround) | synthetic | unknown | Exact render. Accuracy: Exact. Convention: Metres, same style as TartanAir. Not re-read. | CC BY 4.0 (dataset card) | open download | 17.9 TB; 878 paths, 1.44M samples | yes |
| 83 | [Beeldmateriaal Nederland original stereo frames, with AHN national laser scan](https://www.beeldmateriaal.nl/dataroom) | aerial | 496 | AHN laser clouds from separate flights, in the same national coordinates (EPSG:7415); ... | Photos: 'CC BY 4.0 licentie'. Laser: ... | open download | unknown for the frames; the index files ... | yes |
| 84 | [ACME social-navigation dataset (2026)](https://huggingface.co/datasets/acmesocnavdataset/ACME-dataset) | indoor and outdoor on foot height, ... | 6 | VLP-16 (RoboSense at UEx) point clouds, one PCD per photo, sparse, not projected, no ... | cc-by-4.0 | open download | 1.47 TB, 6,665 files. The 4 Hz sampled ... | yes |
| 85 | [Svalbox Digital Model Database (DMDb), v2022.9](https://doi.org/10.5281/zenodo.7108099) | aerial and some ground photos: geology ... | 102 | Photogrammetry, not measured. Scale comes from camera GNSS. Only 2 of 131 models list ... | Set per Zenodo record: cc-by-nc-4.0 on ... | open download | 1,275.7 GB for the 129 Zenodo records, ... | yes |
| 86 | [Vegbilder 360 (Norwegian Public Roads Administration)](https://dataut.vegvesen.no/en/dataset/vegbilder) | Real. National archive of 360-degree ... | unknown | No depth. Scale only from position, heading and road distance between images (steps of ... | Norsk lisens for offentlige data (NLOD) | open download | 28,411,006 panorama records, recounted: ... | yes |
| 87 | [WayveScenes101](https://github.com/wayveai/wayve_scenes) | Real. Driving clips from five ... | 2 | No LiDAR. COLMAP geometry has no metric scale by itself; it can be scaled with ... | WayveScenes101 Dataset Licence ... | open download | 101 scenes of 20 s, 101,000 images, one ... | yes |
| 88 | [New Mexico and Colorado snow pole photos (HydroShare, 3 resources)](https://www.hydroshare.org/resource/cfdc97bd92c14353b886268702878975/) | Real fixed-camera photos of snow plots ... | 9 | No depth map. The README gives a 2.5 m pole with 5 cm bands and an orange mark every 50 ... | This resource is shared under the ... | open download | 13.80, 10.69 and 8.25 GB. Smallest ... | yes |
| 89 | [ORNL DAAC 1656, Wrangell snow stake cameras (ABoVE)](https://doi.org/10.3334/ORNLDAAC/1656) | Real fixed trail-camera photos of ... | 44 | No depth map. The guide gives a 1.5 m stake marked every 5 cm. Camera to stake distance ... | Data Use Policy | open download | 44 camera zips, 113.75 GB in all, 0.52 ... | yes |
| 90 | [UrbanScene3D](https://vcc.tech/UrbanScene3D) | aerial | unknown | Trimble X7 laser for real scenes (proposer); exact models for synthetic ones. Accuracy: ... | Own terms: non-commercial only, must ... | click-through licence | 1.43 TB | yes |
| 91 | [SEEmear (apple and grape)](https://zenodo.org/records/17750202) | close-up, objects, people | unknown | Calibrated stereo; depth must be computed. Accuracy: Not measured. The page claims ... | CC BY 4.0 (both records) | open download | Apple 47.8 GB (17750202), grape 37.5 GB ... | yes |
| 92 | [Zillow Indoor Dataset (ZInD)](https://github.com/zillow/zind) | Real. 360-degree real-estate tours of ... | 1575 | No laser and no depth maps. Scale comes from a photographed calibration target through ... | ZInD Terms of Use | form or request | About 40 GB; 67,448 panoramas; 2,737 ... | yes |
| 93 | [DrivingDojo](https://huggingface.co/datasets/Yuqi1997/DrivingDojo) | Real. Front-camera clips from a ... | unknown | No depth or LiDAR. Metric scale from camera-to-world poses in metres, from the vehicle's ... | apache-2.0 | click-through licence | About 1.69 TB in SIX repositories: main ... | yes |
| 94 | [WildUAV](https://github.com/hrflr/wuav) | aerial | unknown | Photogrammetry (README). One web snippet said lidar; the README does not. Accuracy: ... | In WildUAV_License.pdf, not read by me: ... | form or request | Mapping part 175 GB unpacked | yes |
| 95 | [C3VDv2 (colonoscopy phantoms)](https://doi.org/10.7281/T1/JC64MK) | close-up, objects, people | unknown | Known 3D phantom model aligned to each video. Accuracy: No millimetre figure found in the ... | CC BY 4.0 (the older C3VD is CC ... | open download | About 975 GB by the first list; not ... | yes |
| 96 | [Aria Synthetic Environments (ASE)](https://www.projectaria.com/datasets/ase/) | synthetic | unknown | Exact render. Accuracy: Exact. Convention: 16-bit, millimetres, distance along the ... | Aria Synthetic Environments Dataset ... | click-through licence | 100,000 homes. Download size not looked ... | yes |
| 97 | [DRENDS](https://zenodo.org/records/17598453) | close-up, objects, people | unknown | A point cloud per frame; the sensor is not named on the page. Accuracy: unknown. ... | CC BY 4.0 | open download | 117.5 GB; phantom sequences 1.5 GB, ex ... | yes |
| 98 | [RealOmni-Open (10Kh-RealOmin-OpenData, GenRobot)](https://huggingface.co/datasets/genrobot2025/10Kh-RealOmin-OpenData) | Real. Handheld gripper devices of one ... | 3000 | No depth topic listed on the card. The maker's reading kit does describe stereo and depth ... | cc-by-sa-4.0 | click-through licence | Card: 95 TB, 13,000+ hours, 5 million+ ... | yes |
| 99 | [NASA SnowEx time-lapse images (SNEX17_TLI, SNEX20_TLI, SNEX23_TLI)](https://doi.org/10.5067/WYRNU50R9L5R) | fixed cameras with snow sticks | 60 | No depth map. Pole length in 2020 is 3.05 m, with the camera 3 to 5 m from the pole ... | "These data are freely, openly, and ... | free account | About 285 GB: 2017 is 134.9 GB in 35 ... | yes |
| 100 | [Danish Skråfoto oblique photos](https://github.com/SDFIdk/skraafoto_stac_public) | aerial | 98 | Separate airborne laser flights in the same national coordinates; depth must be projected ... | CC BY 4.0 (the agency's terms page: ... | click-through licence | unknown (whole country, five flight ... | yes, twice |
| 101 | [MovingDrone](https://arxiv.org/abs/2606.25245) | aerial | unknown | Ray cast from the Berlin city mesh. Accuracy: 0.18 m median vertical accuracy for the ... | unknown | not available yet | 343,114 frames, 194 sequences | yes |
| 102 | [MVTec 3D-AD](https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad) | close-up, objects, people | unknown | Industrial 3D sensor (structured light by the first list; the page does not say). ... | CC BY-NC-SA 4.0 | form or request | Not stated; over 4,000 scans | yes |
| 103 | [RoboCap-10k](https://huggingface.co/datasets/groundedsi/RoboCap-10k) | close-up, hands, people | unknown | No depth maps. Stereo video only; depth would have to be computed. Convention: none | CC BY 4.0 | form or request | about 127 TB in 412 parts of about 310 ... | yes |
| 104 | [Egocentric-10K](https://huggingface.co/datasets/builddotai/Egocentric-10K) | close-up, hands, people | 85 | None: a single camera, no depth and no camera path. Convention: none | Apache 2.0 | form or request | 16.4 TB by its page | yes |
| 105 | [DIML/CVL RGB-D](https://dimlrgbd.github.io/) | indoor, outdoor on foot | 200 | Kinect v2 time of flight indoors; outdoors stereo matching converted with calibration, ... | own terms: attribution, no commercial ... | unknown | unknown | page read by me |

### Details, training

**1. OctoSense** ([page](https://huggingface.co/datasets/anthonytec2/OctoSense))
- Places: US East Coast. 376 sequences have GPS: 204 centres more than 1 km apart, 151 more than 2 km, 76 more than 5 km (my recount). 222 on the Philadelphia side, 154 on the New York side.
- Cameras: Stereo colour cameras, 1920x1456, pinhole with distortion. Calibration per sequence. Rectified images supplied.
- Depth: Ouster OS1-64 laser. 61 scans (about 6 s) are added together and moving objects removed. Accuracy: Not stated for the depth images. Convention: 16-bit, centimetres, 0 = no value, in the rectified left image, nearest depth kept. Planar or ray depth is not stated.
- Licence: MIT
- Overlap and models: M3ED is also in Philadelphia. None found with our sets. Models: Not named in any of the five model papers (text search).
- Privacy: unknown
- Size: 8.50 TB. 371 car sequences, 9 boat, 2 robot dog. One car sequence I looked up: left video 0.37 GB, depth 3.63 GB, data 3.68 GB; the 20.5 GB event file can be skipped.
- Seen in the files: Passed. Depth in cm is planar z; camera 2.03 to 2.07 m above the road; depth lines up with trees, kerbs and houses. 371 of 382 recordings done; the other 11 return "not found" at the source (two looked up: no depth file there).. 20 recordings must be left out (14 near New York or Jersey City, 6 without a position): see `octosense/EXCLUDE_NYC_JERSEYCITY.json`.
- Why this rank: Fits the need for one fixed rig over many places. CONFLICT SETTLED as training: both checked lists say so, its depth accuracy is not stated, and driving tests are covered by four other sets. It has not been trained on yet, so the lead can still object.

**2. ORAD-3D (off-road, China)** ([page](https://github.com/chaytonmin/ORAD-3D-Dataset-For-Off-Road-Autonomous-Driving))
- Places: Rough lower bound: the 145 sequence names fall on only 9 recording days (22, 23 and 28 February, 1 March, 3 April, 2, 9, 13 and 16 June), so many sequences are probably from the same few sites. The paper gives no number of sites. Counted here: 145 sequences; how many share a place is unknown.
- Cameras: One colour camera (part of a Hesai Pandora kit on a car roof), 1280x720, f 1473 / 1453 px in the frame read, with a calibration file per frame. Poses from LiDAR odometry (KISS-ICP); no GPS or IMU was recorded.
- Depth: Spinning LiDAR projected to the photo: 16-bit PNG, metres = value / 256, planar z, about 1 percent of pixels filled. I confirmed unit and convention against the raw point cloud (median ratio 255.97 to z, 249.0 to ray distance). LiDAR accuracy is not stated. dense_depth is made by interpolation (README), so do not use it.
- Licence: GitHub README: 'Our codes and dataset are released under the Apache 2.0 license.' ModelScope field: 'Apache License 2.0'
- Overlap and models: The older ORFD set of the same group overlaps it: ORFD's example sequence y0613_1242 is also in ORAD-3D's test folder. Name absent from the text of the five model papers. No overlap found with RELLIS-3D or our other sets.
- Privacy: Rural roads; people and vehicles are labelled classes. No blurring statement found.
- Size: 325.5 GB in 145 zips on ModelScope (about 350 GB on Baidu). Smallest useful subset: 10 frames per zip of photo, sparse depth and calibration by range request, about 1.7 GB.
- Seen in the files: Passed. 145 sequences, 1,148 frames, 0 failed. Sparse laser depth is planar z = value / 256 m (100% of projected points hit); camera 1.56 to 2.01 m above the ground. The filled-in dense depth is not used.
- Not known: LiDAR accuracy; number and location of sites; whether bulk downloads later ask for an account.
- Why this rank: Off-road, up to 145 sequences; use only the sparse measured depth. Second check: The paper text I read does not state 145 sequences, about 100 m each, or sites across China; 145 is the zip count, and 100 m is the older ORFD paper's figure. The paper says winter to summer, not spring to winter. The licence is stated on GitHub too. dense_depth is interpolated. Independent places cut from 145 to about 9 recording days.

**3. Infinigen2 Flying Indoors** ([page](https://huggingface.co/datasets/infinigen/infinigen2-flying-indoors))
- Places: About 4,000 synthetic scenes (4 clips each)
- Cameras: Virtual stereo, 1280x720
- Depth: Exact, from the renderer. Accuracy: Exact for the rendered shape; some surfaces are coarse and normals are poor. Convention: Planar z, metres (stated on the card)
- Licence: BSD-3-Clause
- Overlap and models: Same generator family as PanoInfinigen, already used here, so style is partly repeated. Models: Not listed by any of the five models
- Privacy: unknown
- Size: 3,001 GB; 16,000 stereo clips of 24 frames
- Seen in the files: Passed on parts A, B and C: planar z in metres, floor at 0.00 m with the authors own scaling file (PartA/cvdpack.json: logarithmic, 0.05 to 5633 m). Camera always 600 pixels at 1280x720 (94 degrees). First frames can be read alone, about 3.5 MB each; script `ex_inf2.py`. Downloaded: 8,000 photos with depth from 4,000 rooms, all 1280x720 and all readable. The lowest point is never more than 2.4 cm below the floor. Middle depth of a photo: 0.26 to 4.8 m, half of the photos under 2.2 m. One photo is nearly blank, a wall 26 cm away (3653043_56, traj0).
- Why this rank: Thousands of different indoor scenes, open licence, exact depth and clear depth type.

**4. GeoNadir FAIR Data** ([page](https://registry.opendata.aws/geonadir-fair-data/))
- Places: 8,340 surveys; 426 separate 5 km cells in a sample of 500; 40+ countries (proposer, not re-counted)
- Cameras: About 40 drone cameras, median height 60 m (proposer). No calibration is supplied.
- Depth: Photogrammetry; the surface model is optional. Accuracy: Not stated. Scale mostly comes from drone GPS, so it can be metres off in height. 40 surveys have ground control files (proposer). Convention: No depth maps. Solve cameras, then render planar z in metres.
- Licence: CC-BY-4.0
- Overlap and models: Keep at least 5 km from OFO, USGS and TERN test places. Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: 27.3 TB of raw photo zips (proposer)
- Seen in the files: None yet.
- Why this rank: By far the widest mix of places and drone cameras with a clean licence and no account.

**5. InFlux++ Synth (Princeton, ECCV 2026)** ([page](https://huggingface.co/datasets/princeton-vl/InFlux-Synth))
- Places: 818 videos with depth: 525 indoor and 293 nature, each with its own scene identifier, from the dataset card. Another 1,023 videos have no depth. The paper describes generating a scene and then one camera path; it does not say outright that no world is reused.
- Cameras: Virtual lenses at 1280x720 with zoom and focus changing during each video; per-frame K, metric camera-to-world pose, lens and camera focal length. Horizontal field of view in the two videos I read: 22.9 to 120.7 degrees (indoor) and 4.6 to 11.4 degrees (nature). Released photos have no lens distortion.
- Depth: Rendered planar z in metres, float32 .npy, pixel aligned. Two versions: DepthSharp (ideal pinhole, use this one) and Depth (blurred by defocus, mixed values at edges). Sky or no hit appears as 1e10.
- Licence: cc-by-4.0 ([source](https://huggingface.co/datasets/princeton-vl/InFlux-Synth))
- Overlap and models: Confirmed: it is built on Infinigen and Infinigen Indoors, so its assets and style are shared with our PanoInfinigen training data. The worlds are newly generated. A name search of the five model papers found no mention of InFlux or Infinigen.
- Privacy: None, synthetic.
- Size: 3.08 TiB (3.38 TB). Per depth video: photos about 0.3 to 0.36 GB, sharp depth about 0.67 to 0.77 GB, cameras under 0.1 MB. Photos, sharp depth and cameras for all 818 depth videos: roughly 0.85 TB. Because archives can be read from the front, the first frames of every video would need roughly 10 to 20 GB (my estimate).
- Seen in the files: Read two camview archives (240 .npz each with K, T, HW, focus_distance, focal_length, LFL, CFL) and the first 5 MB of one DepthSharp archive: DepthSharp_1_0_0001_0.npy, float32, 720x1280, minimum 3.88, median 5.64, far value 1e10.
- Not known: World reuse between videos; focal range over all videos; how much of the nature part is extreme telephoto like the one sampled.
- Why this rank: Open licence, 818 worlds with exact metric depth and strongly varying focal length, which helps the unknown-camera problem.

**6. DROID** ([page](https://droid-dataset.github.io/))
- Places: 52 buildings (paper), the honest count of independent places. The paper also gives 564 scenes, but a scene is a workspace change, so one building gives many. Building name and scene id are in each raw metadata file; the ready version stores the lab, date and episode path, so buildings can be looked up.
- Cameras: One hardware kit at 13 institutions: two ZED 2 on tripods and one ZED Mini on the wrist. 1,417 camera viewpoints. The ready version gives a pinhole K per video and a camera pose per frame (sample: fx 413.6, fy 414.3 at 1008x568). The raw metadata and trajectory file hold extrinsics only; raw intrinsics sit inside the SVO files, which need the ZED software.
- Depth: Not measured. FoundationStereo on the factory-calibrated ZED pair, registered to the left image, 16-bit log-encoded metres at 1008x568. Mean coverage was 55% of pixels in the one video I read. No accuracy stated. The raw set has stereo video and SVO files, no depth maps.
- Licence: Paper: "CC-BY 4.0 license". WildTrack3D-2M card, droid row: "DROID: CC BY 4.0. Our 3D labels and depth: CC BY 4.0" (repository licence field is 'other / per-source')
- Overlap and models: Not named in the papers of the five models. The same repository also carries HOI4D, nuScenes, EmbodiedScan and Google Scanned Objects material; take only the droid folder.
- Privacy: The project page says raw data was face-blurred before release. Raw metadata contains the names of the data collectors.
- Size: Raw stereo 8.7 TB. Ready version: 224.3 GB full-resolution depth, 66.6 GB video, 17.9 GB small depth, 1.5 GB annotations. Shards are tars of about 4 GB.
- Seen in the files: None yet.
- Not known: Stereo depth error. Whether the missing 20% of raw episodes was ever uploaded: the page still carries that note. How many of the 52 buildings the 16,870 ready episodes cover.
- Why this rank: The widest range of real indoor work spaces here, with real camera calibration. Second check: Independent places set to 52 buildings, not 564 scenes. Raw episodes do not ship intrinsics in readable files. The improved calibrations that the project page points to (huggingface.co/datasets/KarlP/droid) are not there now: that repository shows only a README. The ready version holds 16,870 episodes, about a fifth of DROID, seen by all three cameras, with sparse depth frames.

**7. HOI4D** ([page](https://hoi4d.github.io))
- Places: The public list (release.txt) has 2,971 videos with 282 room ids, 4 cameras, 4 people and 16 kinds of object; the page speaks of 610 rooms, 9 people and over 4,000 videos. Rooms may share buildings.
- Cameras: Head-worn RGB-D cameras (Kinect v2 and RealSense D455 according to the first list; the page itself does not name them). Camera parameters are a separate download.
- Depth: Time of flight and active stereo, by the first list's reading of the paper. Accuracy: Not stated. Unknown. Convention: Depth video aligned to colour, decoded with a supplied script; unit not confirmed
- Licence: CC BY-NC 4.0
- Overlap and models: None with our own sets; two averaged models saw it. Models: UniDepthV2 and UniK3D (59K images). Not MoGe-2, MetricAnything or FoundationGeo.
- Privacy: unknown
- Size: RGB 21.7 GB (one zip), depth 118 GB (7 parts of one tar.gz), camera values 2 KB; 140 GB in all
- Seen in the files: Not possible by script: on 2026-12-23 the OneDrive links refused plain requests (403) and the public share interface (401). Depth unit and camera values not seen.
- Why this rank: Many rooms at hand distance and new to MoGe-2, but under half the rooms the page suggests, and the files can only be fetched by hand in a browser.

**8. OverMaps-1K** ([page](https://huggingface.co/datasets/OverTheReality/OverMaps_1k))
- Places: '1,000 distinct real-world scenes' on the card, picked from a private pool of 155,000. No map or country list is public for the 1,000, so separation between scenes is not checked.
- Cameras: Many crowd phones, iOS and Android, with ARKit or ARCore tracking; the number of models is not stated. COLMAP intrinsics per scene, plus phone intrinsics in the metadata. Undistorted and raw photos are both given. In the larger parent set most photos are 1920x1080. Poses are metric from phone tracking and then refined.
- Depth: (1) Raw iPhone LiDAR depth for some scenes. (2) 'depth_est': computed by multi-view matching (ICG-MVS); the folder list on the card calls these 'Aligned depth predictions (*.pfm)'. (3) COLMAP points. Metric scale comes from phone motion tracking; no scale error is given anywhere I read. Planar z or ray distance not stated.
- Licence: cc-by-nc-4.0 (card text: 'Creative Commons Attribution-NonCommercial 4.0 International license') ([source](https://huggingface.co/datasets/OverTheReality/OverMaps_1k))
- Overlap and models: Not in the five model papers and not in our records. Photos carry GPS, so reserved or test sites (for example Oxford colleges) can and should be filtered out before training. Landmark overlap with MegaScenes is possible.
- Privacy: People, vehicles and plates are detected and painted over; use the masks. The card warns that removal may be incomplete. Access shares the user's Hugging Face contact details with the publisher.
- Size: 3,895.5 GB: computed depth 1,802.5 GB (70 parts), raw photos 1,082.5 GB (26), undistorted photos 606.5 GB (15), 3D splats 340.4 GB, raw iPhone LiDAR depth 35.7 GB (1 part), COLMAP 27.0 GB
- Seen in the files: Full file list with sizes read through the public API. Card, licence and manifest files answer 'restricted' without login (automatic approval after agreeing). No image or depth file opened.
- Not known: Scale error; number of phone models; countries; units and format of the raw LiDAR files; true share of scenes with LiDAR.
- Why this rank: 1,000 real places and many phones in one set, which is the variety we lack. Scale rests on phone tracking and most depth is computed, so it cannot serve as truth for a test.

**9. EgoAtlas (FPV Labs)** ([page](https://huggingface.co/datasets/fpvlabs/ego-atlas))
- Places: 118 working sites in 22 cities; no site holds more than 4.8% of the hours. Card: 6 countries (India 449 h, China 256 h, Nepal 209 h, Japan 31 h, Indonesia 30 h, Ghana 26 h). The paper page says five countries.
- Cameras: Four headset designs, 129 headsets. Spacing: S1 about 70 mm (431.5 h), S2 about 62 mm (209.9 h), GS global shutter about 121 mm (75.6 h), M6 about 105 mm downward and 86 mm forward pair (284 h). Rectified pinhole 1920x1080, 30 fps, f about 590 to 643 px, calibration in every file.
- Depth: No depth maps. The card says the pairs are rectified and calibrated so depth is metric, but we would compute it by stereo matching (planar z). The authors' paper page says their checks cannot verify metric accuracy or catch every error in spacing or yaw, so scale rests on the calibration before deployment.
- Licence: CC BY 4.0 ([source](https://huggingface.co/datasets/fpvlabs/ego-atlas))
- Overlap and models: Not in any of the five model lists as given in the rules file. No known place overlap.
- Privacy: Workers recorded at work with consent; worker and site identifiers are anonymous; audio removed. Not to be used to identify people. Face blurring is not mentioned.
- Size: 15.6 TB; 1,000 hours; 23,245 episodes, one MCAP file each. Subsets can be picked per episode from metadata.parquet once access is granted; median episode 104 s.
- Seen in the files: Read the public card page and the file list only. Files are gated, so no calibration or metadata was opened.
- Not known: Depth error at range, face blurring, how long the review takes and whether a university request is accepted.
- Why this rank: Four known fixed rigs over 118 workplaces in Asia and Africa. Good for NEED 2. Not a test reference, because depth would be our own estimate at a short spacing.

**10. DANS Data Station Archaeology (Dutch excavation photo archives)** ([page](https://archaeology.datastations.nl/))
- Places: Estimate, not a count. My 40 random files came from 39 datasets; weighting by photos per dataset (12 to 423) gives about 1,650 digs. The proposal said about 2,050. Coordinates (RD) are in the metadata, so digs close together can be grouped.
- Cameras: Many consumer cameras: Nikon D80, D90, D3100, Olympus mju and TG series, Ricoh Caplio and G600, Pentax Optio WP, W90, WS80, Panasonic FT3, FT4, FT5, a Samsung GT-I8200N. EXIF focal length present in 40 of 40 sampled files; the 35 mm equivalent is present in many. No calibration files.
- Depth: No depth map. Size comes only from the rod in the photo. Rod length is not stated in the captions I read, so it must be read from the rod's own bands or assumed. Camera to rod distance is not stated. Distance from the rod would be planar z at the rod.
- Licence: CC-BY-4.0 ([source](https://doi.org/10.17026/DANS-2A9-EA2A (example; the licence is set per dataset in its own licence field, https://dans.knaw.nl/en/legal-information/)))
- Overlap and models: None found with the used, seen or reserved sets. Not on the lists of the five models. All sites are in the Netherlands.
- Privacy: Some photos show field workers. No privacy terms seen beyond the per-dataset licence.
- Size: 156,236 public CC-BY-4.0 JPEG files. Mean of my sample is 3.04 MB, so about 475 GB in total (estimate). One photo per dig is about 5 GB.
- Seen in the files: Re-ran the search and got the same file total. Read the first 64 KB of 40 random JPEGs: EXIF focal length in all 40, and 38 embedded thumbnails viewed. Viewed two twin pairs in DANS-2A9-EA2A (Wijchen, 174 JPEGs, all unrestricted): photo 49, files 1519981 with and 1520008 without rod, board and arrow; photo 16, files 1520122 with two rods and 1520019 without.
- Not known: Rod length per photo; the exact number of digs; how many digs have a with and without pair; whether DANS accepts a bulk pull. robots.txt says Disallow: / for all agents (a default Dataverse file), and the legal page has no rule on bulk use, so ask DANS first.
- Why this rank: OPEN: about 1,650 Dutch digs (estimate), 156,236 field photos with camera data kept, a banded scale rod or scale bar in about 60% of the 38 I had viewed. Two true twin pairs, with and without the rod, are confirmed. Rod length must be read from its bands. No depth map.

**11. SynthHuman (Microsoft DAViD)** ([page](https://github.com/microsoft/DAViD))
- Places: Synthetic single images. Number of identities and backgrounds not stated in the README, and not found in the paper.
- Cameras: Virtual pinhole, 384x512, one 3x3 matrix per image, principal point always at the centre. Focal length in 15 samples per part: faces 1,231 to 1,916 px (about 15 to 24 degrees tall view), full body 415 to 686 px (about 41 to 63 degrees), upper body 714 to 1,135 px (about 25 to 40 degrees).
- Depth: Exact rendered z-depth (planar) in centimetres, one float32 channel in EXR, pixel aligned. PERSON ONLY: background pixels hold 65504, which means no depth.
- Licence: "CDLA-2.0"; the licence file is titled "Community Data License Agreement - Permissive - Version 2.0"
- Overlap and models: None with our sets. None of the five models lists it. It is a different generator from BEDLAM, which UniDepthV2 and UniK3D used.
- Privacy: Synthetic people.
- Size: about 330 GB in 60 ZIPs of 5,000 samples. Smallest useful subset: parts 0000, 0020 and 0040, about 17.8 GB for 15,000 images; single samples by range request also work.
- Seen in the files: None yet.
- Not known: Number of identities, clothes and backgrounds.
- Why this rank: Best open answer for people: true size, exact depth, own camera per image. Second check: Focal range and background question answered: the background has no valid depth, so the 65504 value must be masked. The largest part is 9.38 GB in decimal units (8.73 GiB, matching the stated 8.75). The rest is confirmed.

**12. EventKitchen** ([page](https://doi.org/10.4121/583f8a2f-5448-4a9f-84c7-caaca92b1835.v2))
- Places: 13 kitchens stated in the paper: 8 private and 5 public. 10 participants.
- Cameras: Helmet rig. RealSense D435i (f about 886 or 641 px) or D455 colour, plus two CMOS colour cameras and two event cameras. One calibration set per RealSense model, intrinsics with distortion.
- Depth: RealSense active stereo, 1280x720, 16-bit per the paper, planar z as RealSense outputs it, dense with holes. The paper states error below 2 percent at 2 m and a range of 0.2 to 1.5 m, and says the colour (D-RGB) and depth are aligned pixel to pixel.
- Licence: CC BY 4.0 ([source](https://doi.org/10.4121/583f8a2f-5448-4a9f-84c7-caaca92b1835.v2))
- Overlap and models: None found with our used, seen or reserved sets. Name absent from the text of the five model papers.
- Privacy: Paper: ethics approval, signed consent, identifiable items removed before recording, participant data anonymised.
- Size: 900.5 GB, nearly all event data and stereo video. The aligned colour and depth videos alone are about 33 GB for all 14 sessions and can be pulled by range request.
- Seen in the files: Listed Calibration.zip and all 14 session zips: 108 colour and depth video pairs. DEPTH.avi is FFV1 (lossless), 1280x720; its header lists 24 bits per pixel, so check that 16-bit values survive decoding. DRGB.mp4 is lossy video. Read both D-RGB intrinsic files.
- Not known: Which session used which RealSense model; exact depth unit in the video (millimetres assumed from the paper's histogram); country of the kitchens (authors are at TU Delft).
- Why this rank: 13 kitchens, close range, open licence and easy RGB-D subset. Active stereo depth with no independent check, and compressed colour video, so not a test set.

**13. WMGStereo-150k** ([page](https://huggingface.co/datasets/princeton-vl/WMGStereo))
- Places: Generated scenes counted from the manifest: 3,625 indoor, 434 nature, 403 filtered nature, 359 flying objects
- Cameras: Intrinsics, pose and image size stored for every frame. How much the view angle varies: not found.
- Depth: Exact render (stored as disparity). Accuracy: Exact. Convention: Disparity plus intrinsics and stereo spacing give planar z. That the unit is metres was not seen stated.
- Licence: BSD-3-Clause (dataset card)
- Overlap and models: Same generator family as PanoInfinigen (indoor and nature) and Infinigen2. Models: Finder found it in none of the five papers; I did not re-read them.
- Privacy: unknown
- Size: 1,487 GB, 484 archives
- Seen in the files: None yet.
- Why this rank: Several thousand separate scenes, clean licence, small archives. Skip the flying-object part: its sizes are not real.

**14. AerialMetric (ECCV 2026)** ([page](https://huggingface.co/datasets/Kuiee/AerialMetric-ECCV2026))
- Places: 62 scenes in final_merged.csv (47,794 entries); 42 of them (32,424 images) have poses, intrinsics and distortion per image; 4 test-only Decoupled scenes; 100 Wild scenes with pseudo scale (do not use)
- Cameras: Several survey drones, nadir and oblique; Decoupled part is M300 RTK with L1 / P1 at 80 and 120 m
- Depth: Lidar for the UAVScenes and GauU-Scene V2 parts; photogrammetry elsewhere; Synthetic part from Google 3D Tiles; Wild part is YouTube video. Accuracy: No single figure recorded: unknown. Convention: Metric depth maps; planar z not confirmed.
- Licence: DATA_LICENSE.md in github.com/kuieless/AerialMetric-ECCV2026: academic research and education only, non-commercial; terms of the source sets win (UrbanBIS, GauU-Scene V2, UAVScenes CC BY-NC-SA 4.0, UrbanScene3D, OpenDroneMap, Esri).
- Overlap and models: Contains UAVScenes and UrbanScene3D, so do not add those twice. It is also inside the SpatialArena repository. Models: None of the five base papers names it (checked by me). Its own repository holds MoGe2-Aerial, a fine-tuned MoGe-2.
- Privacy: unknown
- Size: 244.7 GB stored
- Seen in the files: None yet.
- Why this rank: Built for exactly this gap: the paper shows MoGe-2 is poor on aerial scale and that fine-tuning fixes it.

**15. HABI-12K** ([page](https://huggingface.co/datasets/Inception3D/HABI-12K))
- Places: 12,081 synthetic scenes; 57.2% commercial or public spaces
- Cameras: Virtual panorama with poses
- Depth: Exact shape from the renderer, but scale is partly estimated. Accuracy: Scale is not exact for all scenes: the paper sets it from recorded units or from estimates using camera height and building cues. Convention: Ray distance
- Licence: CC BY-NC 4.0
- Overlap and models: Unknown whether it shares 3D models with Hypersim. Models: Not listed by any of the five models. It is newer than all of them.
- Privacy: unknown
- Size: 2,429 GB; 2.16 million panoramas of 2048x1024
- Seen in the files: None yet.
- Why this rank: The most varied indoor scenes, including shops and public spaces.

**16. PBR-Rooms** ([page](https://huggingface.co/datasets/pbr-rooms-benchmark/PBR-Rooms))
- Places: 1,000 generated rooms (5 types x 200), 39 images each
- Cameras: 1280x720. Intrinsics not seen by me.
- Depth: Exact render. Accuracy: Exact. Convention: Metres. z or ray not confirmed.
- Licence: CC BY-NC 4.0 (dataset card)
- Overlap and models: None known. Generator not checked against the Infinigen family. Models: Unknown: the five papers were not searched for it.
- Privacy: unknown
- Size: 1,179 GB
- Seen in the files: Passed on 2 rooms: planar z in metres, flat floor. Same camera (600 pixels, 1280x720) and same floor offset as Infinigen rooms, so it is the same kind of synthetic home as Infinigen2 and PanoInfinigen and adds little variety.
- Why this rank: 1,000 separate rooms with metric depth. Adds kitchens, bathrooms and dining rooms.

**17. KUCL (Korea University)** ([page](https://zenodo.org/records/2640062))
- Places: The page describes one static indoor environment and one outdoor environment with buildings and trees. The 124 standing positions are not listed as separate places.
- Cameras: One Point Grey Ladybug5 with 6 lenses. Panoramas 8000x4000; rectified pinhole photos 2448x2048 with f 447 to 462 px (about 139 degrees wide), centre and extrinsics per lens, plus masks.
- Depth: Velodyne VLP-16 single scans in metres as text, 20,636 points in the scan read, reaching 68 m. Point cloud, so planar z or ray distance can be computed. Only 16 scan lines, so each lens photo gets a narrow band of depth. Accuracy and calibration error are not stated on the page.
- Licence: 'Creative Commons Attribution 4.0 International License, CC BY 4.0' (Zenodo field cc-by-4.0)
- Overlap and models: None found with our used, seen or reserved sets. Name absent from the text of the five model papers.
- Privacy: No privacy statement. The operator, at close range, is visible in both indoor photos opened, so mask that area.
- Size: 4.80 GB in two zips; small enough to take whole
- Seen in the files: Whole set taken, checksums match. 63 indoor and 61 outdoor panoramas (8000x4000), one laser scan each, in metres judged by room size. Projection not tested.
- Not known: Laser and calibration error; number of distinct rooms and outdoor spots; content of the journal paper (not read).
- Why this rank: 124 still 360-degree captures with laser; small enough to take whole. Second check: The laser-to-camera transform is not in the Zenodo files; it is only in the small Google Drive MATLAB zip (reachable today): yaw, pitch, roll -55.14, 15.47, -0.18 degrees and translation 0.0934, 0.0597, -0.1659 m. That pinhole script reads lens 0's translation for every lens (tr_cam(4:6)), so lenses 1 to 5 would be misplaced by several cm to about 12 cm; write our own projection from cam_param_pinhole.txt. Photos are

**18. Helvipad (360-degree stereo)** ([page](https://huggingface.co/datasets/chcorbi/helvipad))
- Places: One campus (EPFL, Switzerland). 29 sequences in the main paper, 26 in its appendix. 39,553 image pairs.
- Cameras: Two Ricoh Theta V 360 degree cameras, one above the other
- Depth: Ouster OS1-64 LiDAR projected into the panorama. Accuracy: LiDAR error not given. Projection error 1.7 pixels on average, 8.0 at the edges. 0.5 to 225 m. Convention: ray (radial) distance, by the paper
- Licence: Conflict: metadata cc0-1.0, card text CC BY-SA 4.0. Use CC BY-SA 4.0.
- Overlap and models: None known (not Zurich) Models: Not named in the five model papers.
- Privacy: unknown
- Size: 105.2 GB
- Seen in the files: calibration.json read.
- Why this rank: 360-degree images with laser, indoor and outdoor, but one campus.

**19. M3ED** ([page](https://m3ed.io/))
- Places: Philadelphia city and campus, one or more forests, some indoor. About 10 to 20 separate places (my reading of the folder names).
- Cameras: Stereo colour cameras, 1280x800, and event cameras on a car, a Spot robot and a drone. Calibration supplied.
- Depth: Ouster laser, summed into depth images. Accuracy: not confirmed. Convention: Metres. Planar or ray depth not confirmed.
- Licence: CC BY-SA 4.0
- Overlap and models: Philadelphia is also in OctoSense. Models: Not named in any of the five model papers (text search).
- Privacy: unknown
- Size: 68 recording folders seen in the bucket, not counting calibration (the list says 57 sequences). One car sequence: depth 0.31 GB, video 0.10 GB, raw video 4.1 GB, full data 76 GB.
- Seen in the files: Scripted download works (first kilobyte of the largest file read on 2026-12-23; the bucket lists over 100 recording folders, calibration runs included; the largest file is 177 GB, so read single frames). Content not opened.
- Why this rank: Same sensors on car, legged robot and drone: camera height changes, places do not. Philadelphia, like OctoSense, so both stay in one group.

**20. GND (Global Navigation Dataset)** ([page](https://people.cs.gmu.edu/~xiao/Research/GND/))
- Places: The file listing has 9 campus folders (AU, CUA, GMU, GTown, GWU, Marymount, NOVA, UDC, UMD), and the project gallery names the same 9. The paper claims ten; the tenth is not in the release. All are in the Washington DC area. UMD makes up most of the bytes.
- Cameras: Front camera and Ricoh Theta V panorama on Jackal robots, close to the ground. As released the images are small: ZED 2 rectified JPEG at 640x360 (fx 263.8, Marymount bag), panorama already stitched to a 512x256 full-sphere image, UMD front image 640x480 bgr8 with its own intrinsics (fx 372.2, k1 -0.297). UMD has no panoramas. Intrinsics are in the bags.
- Depth: VLP-16 (16 beams) or Ouster OS1-32 point clouds at 10 Hz, sparse, metres. Per-campus zips hold scans and optimised poses. In the non-UMD bag read, a LiDAR to ZED chain exists through the robot's frame tree, whose origin (design values or calibrated) is not stated. I found no transform for the panorama camera and none for the UMD camera.
- Licence: CC0 1.0
- Overlap and models: Not in any of the five models' lists; no overlap with our used, seen or reserved sets found. The searcher's note on shared places with ACME and MuSoHu at GMU was not checked.
- Privacy: No blurring statement found. A person is visible in the one panorama I opened.
- Size: 875.6 GB, 205 files, none restricted. Smallest useful subset: one bag chunk for each of the 9 campuses, about 16.7 GB.
- Seen in the files: File list read: 205 files, 8 campuses, 876 GB of recordings. CC0 1.0.
- Not known: LiDAR-to-camera error; panorama and UMD extrinsics; whether other campuses use the same image sizes; whether the authors will supply calibration files.
- Why this rank: Weak for training: the files carry no calibration for the 360-degree camera, and front images are only 640 pixels wide.

**21. Insta360 IMU metric-scale surveys** ([page](https://huggingface.co/datasets/OverTheReality/insta360-imu-metric-scale-surveys))
- Places: 9 outdoor or half-outdoor sites, walks of 101 to 238 m
- Cameras: Insta360 X5 360 degree consumer camera
- Depth: 3DMakerPro Eagle handheld LiDAR scans, tied to photo models by a scale transform. Accuracy: Scanner: 2 cm at 10 m, 3 cm at 20 m, 5 cm at 40 m. Convention: LiDAR clouds; depth must be rendered
- Licence: CC BY-NC 4.0
- Overlap and models: Site locations not stated Models: Not named in the five model papers.
- Privacy: unknown
- Size: 6 to 6.8 GB
- Seen in the files: None: gated.
- Why this rank: Consumer 360-degree camera with motion sensor and laser scan: the closest match to labels whose size comes from motion.

**22. EgoWalk** ([page](https://huggingface.co/datasets/EgoWalk/trajectories))
- Places: 50 hours of walking in Moscow, indoor and outdoor, July 2024 to February 2025. Number of places not stated.
- Cameras: Chest ZED X stereo camera, camera values in the metadata
- Depth: ZED stereo software. Not laser. Accuracy: Not stated. Convention: Metric stereo depth; planar z not confirmed
- Licence: MIT
- Overlap and models: None known Models: Not named in the five model papers.
- Privacy: unknown
- Size: 267.7 GB (a second, raw repository is gated)
- Seen in the files: Format passed, SIZE NOT CONFIRMED. 238 walks taken. Over 182 walks the fitted camera height is 3 to 15% below the stated one (median 8%), steady to 1.5 cm within a walk but different between groups of walks: neither one scale factor nor one offset. Do not use the stated heights or this depth as exact size labels.
- Why this rank: One fixed rig worn on 238 walks, indoors and outdoors, and it states the camera height of every walk: a second true-size cue. 238 is the number of recordings; separate places are not counted.

**23. Princeton365** ([page](https://huggingface.co/datasets/p365/princeton365))
- Places: unknown (indoor, outdoor and object scans)
- Cameras: Insta360 X4 views and ZED X stereo, with intrinsics and distortion per sequence
- Depth: ZED X software stereo depth. Accuracy: unknown. Camera path error is millimetre level. Convention: unknown
- Licence: BSD-3-Clause
- Overlap and models: None found with our sets. Models: Not listed by any of the five models
- Privacy: unknown
- Size: 449.7 GB
- Seen in the files: Scripted download works (first kilobyte of the largest file read on 2026-12-23; 367 files, 435 GB). Content not opened.
- Why this rank: Very exact camera paths. Depth is only a side product.

**24. CM-EVS (Blender indoor part only)** ([page](https://huggingface.co/datasets/CM-EVS-Dataset/cmevs-erp-eval))
- Places: About 326 different synthetic scenes (374 folders, but 48 ids appear twice)
- Cameras: Virtual 360 degree panorama, with poses; any view can be cut from it
- Depth: Exact, from the renderer. Accuracy: Exact for the model. Whether the source models are true size is unconfirmed. Convention: Ray distance, metres
- Licence: CC BY 4.0 (for the Blender part)
- Overlap and models: None for the Blender part. Do not use its ScanNet++, HM3D or TartanGround adapters. Models: Not listed by any of the five models
- Privacy: unknown
- Size: 120 GB; 13,631 panoramas
- Seen in the files: None yet.
- Why this rank: Open licence, full panoramas, so many camera types can be made from each scene.

**25. UAVFF3D** ([page](https://github.com/yanxian-ll/UAVFF3D))
- Places: 107 real scenes and 291 synthetic scenes. 3 real areas have lidar (27 sub-scenes). China.
- Cameras: Five-view oblique camera on M350 RTK for the lidar areas; 32 field-of-view and height groups in all
- Depth: Zenmuse L2 lidar in 3 areas; photogrammetry in the other real scenes; exact render in the synthetic ones. Accuracy: Not recorded: unknown. Scale source of the non-lidar scenes is not confirmed. Convention: Depth .exr, intrinsics and poses supplied. Planar z not confirmed.
- Licence: CC BY-NC 4.0 for the data (LICENSE-DATA.md)
- Overlap and models: Place names were not matched against ours. The paper uses UseGeo as a test, so check that UseGeo is not in its training part. Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: GB unknown. 170k real images, 370k synthetic images.
- Seen in the files: None yet.
- Why this rank: Largest aerial set found with depth, cameras and many fields of view.

**26. HSSD; we would render it)** ([page](https://huggingface.co/datasets/hssd/hssd-hab))
- Places: 211 houses, 18,656 objects, mostly re-creations of real houses
- Cameras: None supplied. We choose any view angle, height and distortion when we render.
- Depth: Our own render of 3D models. Accuracy: Exact to the model. The paper says objects mostly match real brands of furniture. It does not give a size check. Convention: Ours to choose (planar z, metres)
- Licence: CC BY-NC 4.0 (dataset card)
- Overlap and models: None known with our sets. It is the source of Yonder, so use one or keep both in one group. Models: Unknown: the five papers were not searched for it. Our train_overlap file does not name it.
- Privacy: unknown
- Size: 15.6 GB (compressed version); hssd-scenes is 81.7 GB
- Seen in the files: None yet.
- Why this rank: Real-sized homes with fully random cameras for about 16 GB, against 3.7 TB for Yonder. Costs us rendering work.

**27. THAB Equirectangular Dataset** ([page](https://zenodo.org/records/16779617))
- Places: 9 sequences in one city (Aschaffenburg, Germany), but frame times show only two outings: sequence 0000 on 2024-03-07 (109 s) and sequences 0001 to 0008 on 2024-03-19 within 16 minutes. Total driving time is about 8 minutes. So 9 street stretches, not 9 independent places.
- Cameras: Teledyne FLIR Ladybug 5+ on a car roof, stitched equirectangular 2048x1024. The car body and roof bars fill the lower part; the bottom is black.
- Depth: Ouster OS2-128 Rev 7 LiDAR moved into the camera frame and projected to the same panorama, so ray distance from the camera. 16-bit PNG. UNIT: not millimetres. The script inside the zip writes range / 150 m * 65535, so metres = value * 150 / 65535 (0.00229 m per step), capped at 150 m. Valid pixels 10% (a band of about +11 to -11 degrees). Accuracy not stated.
- Licence: cc-by-nc-4.0 (Zenodo licence field)
- Overlap and models: Same recordings as SemanticTHAB (Zenodo 14906179). Not named in any of the five model papers. No overlap found with our used, seen or reserved sets.
- Privacy: Page: all faces and licence plates anonymised.
- Size: 3.97 GB, one zip
- Seen in the files: Whole set taken, checksum matches. 4,750 pairs. DEPTH UNIT NOT CONFIRMED: two readings fit about equally (camera height 2.34 m or 1.83 m). Do not use yet.
- Not known: Calibration error; whether the folder name range_img_FG means extra filtering; accuracy.
- Why this rank: 9 drives, 360-degree images with laser range. Second check: IMPORTANT: the millimetre assumption is wrong and would make every depth 2.29 times too small. Two checks agree: the encoding line in the supplied script (max_depth = 150.0), and the road plane, which puts the roof camera 1.74 m and 1.85 m above the road with the 150 m scale but 0.76 m and 0.81 m with millimetres. Places reduced from 9 to 2 outings. Role changed to training.

**28. SANPO** ([page](https://github.com/google-research-datasets/sanpo_dataset))
- Places: Four US regions named in the paper (San Francisco, Mountain View, Boulder, New York City). The 701 sessions must cover many different streets and parks, but the paper gives no count of separate spots and I found no location tag in the session file I read.
- Cameras: 2 stereo camera models per session: ZED 2i (chest, 4 mm lens, baseline 0.120 m, f 1974 px) and ZED Mini (head, baseline 0.063 m, f 1368 px) in the session read. Intrinsics, raw distortion and baseline in description.json per session. Photos are rectified: 2208x1242 in 597 sessions, 1920x1080 in the rest. Poses supplied (use fixed_camera_poses.csv).
- Depth: Metric stereo, no laser. Sparse maps from the ZED SDK at photo size, and CREStereo learned stereo at 1280x720 limited to 0-80 m. Planar z in metres, float16, registered to the left photo. No error figure stated. In one frame the two depths agreed within 1 percent (median) up to 25 m for the chest camera, but for the head camera differed by 5 percent at 6-12 m and 34 percent at 12-25 m.
- Licence: 'Creative Commons V4.0' as worded; the README links it to https://creativecommons.org/licenses/by/4.0/ (CC BY 4.0). The repository code is Apache License 2.0.
- Overlap and models: None found with our used, seen or reserved sets. Name absent from the text of the five model papers.
- Privacy: Faces and licence plates blurred. Depth was computed before blurring.
- Size: about 6 TB including synthetic. Smallest useful subset: 1 left photo plus both depth files per camera per session, about 5.5 MB each, so about 8 GB for all 701 sessions and both cameras.
- Seen in the files: Format passed. 701 of 702 real walks taken, 8 frames each (one gives 404). Planar z in metres from the stereo camera; chest camera 1.08 to 1.40 m, head 1.55 to 1.78 m. Agreement with a second stereo method: chest 93% of pixels, head 64%; a mask is stored with each frame.
- Not known: Depth error by range; number of distinct streets or parks; number of physical camera units.
- Why this rank: OUT by decision D31: filmed partly in New York with no place given per walk, so it may meet Wanderland, which is reserved for testing. The synthetic part has no conflict.

**29. WristDepth-procedural** ([page](https://huggingface.co/datasets/christianengel/WristDepth-procedural))
- Places: Synthetic. Random rooms, tables and objects; number of scenes not stated, but each frame carries a scene id.
- Cameras: Virtual and varied: 55 to 125 degree view angles (v4 frames), pinhole or fisheye-like radial distortion. fx, fy, cx, cy and k1 per frame.
- Depth: Exact, from the renderer (Blender). Accuracy: Exact. Convention: Planar Z, 16-bit PNG, 0.1 mm per step, 0 means no label
- Licence: CC BY 4.0 (renders); assets CC0; gripper model Apache-2.0
- Overlap and models: None found. Models: None of the five by name; published November 2026.
- Privacy: unknown
- Size: 53.4 GB: realistic set 13.8 GB, clean set 39.5 GB; 98,180 frames
- Seen in the files: None yet.
- Why this rank: Exact depth from 4 cm to 2.5 m with many view angles and lens distortion: just what the current models lack. Cheap and fully open. One robot gripper appears in most frames; 25% of v4 scenes have none.

**30. XRStereo** ([page](https://huggingface.co/datasets/facebook/xrstereo))
- Places: 13 virtual environments (9 indoor, 4 outdoor), filled with random objects from 200 models
- Cameras: Pinhole 1024x1024 with horizontal view angle varied from 50 to 130 degrees and stereo spacing 40 to 120 mm
- Depth: Exact render. Accuracy: Exact. Real size of the placed objects not confirmed. Convention: Depth = focal length x spacing / disparity: planar z, metres
- Licence: CC BY-NC 4.0 (dataset card)
- Overlap and models: None known. Models: Unknown: the five papers were not searched for it. Released in 2026.
- Privacy: unknown
- Size: 372.8 GB in 72 parts; smallest part 3.6 GB, others about 5 GB. Card: 17,922 sequences; paper: 20K sequences, 137K frames.
- Seen in the files: None yet.
- Why this rank: The only ready-made set found here with a wide, controlled spread of view angles. Few environments.

**31. WideDepth-train (outdoor fisheye)** ([page](https://huggingface.co/datasets/IlyaInd/WideDepth-train))
- Places: About 18,000 frame pairs in streets and parks. City and number of places not stated.
- Cameras: Two ZED X One fisheye cameras, about 180x120 degrees, Double Sphere model, handheld
- Depth: Two Livox Mid-360 LiDARs projected into the images. Accuracy: No number. About 8.1 percent of pixels have depth; noisy on thin and far parts. Convention: Millimetres; planar z or ray distance not confirmed
- Licence: CC BY-NC 4.0
- Overlap and models: Unknown, because the city is not stated Models: Not named in the five model papers.
- Privacy: unknown
- Size: 117.9 GB; single files can be fetched
- Seen in the files: BLOCKED for exact use: 10,000 frames, but the repository gives no camera parameters and no sequence names.
- Why this rank: True 180-degree lens with laser depth; one fixed rig.

**32. UAVScenes / MARS-LVIG** ([page](https://huggingface.co/datasets/sijieaaa/UAVScenes))
- Places: 4 (AMtown, AMvalley, HKairport, HKisland)
- Cameras: One Hikvision camera looking straight down, calibrated
- Depth: Livox Avia lidar per frame, plus maps. Accuracy: Not recorded: unknown. Convention: Lidar points with calibration and 6-DoF poses; project to planar z in metres.
- Licence: The card contradicts itself: the tag says cc-by-sa-4.0, the text says CC BY-NC-SA 4.0, academic only. Follow the stricter text.
- Overlap and models: Already inside AerialMetric. Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: 37.06 GB (every 5th frame)
- Seen in the files: None yet.
- Why this rank: True per-frame laser from the air with known camera.

**33. LingBot-Depth (mdm_depth)** ([page](https://huggingface.co/datasets/robbyant/mdm_depth))
- Places: Number of real places is not stated. The percentages in paper Table 1 fit exactly 59 equal units (1.70% = 1/59, 3.39% = 2/59, 10.16% = 6/59), which suggests about 59 scene units; this is my inference. Folder names seen are site_scene_type, such as 00001_01_room, 00010_46_Classroom and 00018_09_corridor, so there are at least 18 numbered groups with many rooms in some. The simulated part uses 442 indoor scenes (paper).
- Cameras: Released real part: Orbbec 335 and 335L, RealSense D415, D435, D455; RealSense D405 on Franka and UR7e robots. One intrinsic.txt per sequence. No poses listed.
- Depth: Two maps, 16-bit PNG in mm: raw sensor depth, and 'ground truth' that is really stereo matching on the infrared pair following FoundationStereo, with a left-right check. No measured ground truth and no accuracy figure for the labels.
- Licence: Conflict on the same page: metadata 'apache-2.0', card text 'CC BY-NC-SA 4.0'
- Overlap and models: None found with our sets. In the five stored model papers LingBot appears only as a comparison method in MetricAnything, not as training data.
- Privacy: No statement found. Homes, hospitals and schools are filmed.
- Size: 2.71 TB of unique files (3.03 TB stored). RobbyReal is six .tar.zst files: 124.2, 109.2, 116.7, 318.6, 175.0 and 170.5 GB. RobbyVla is one file of 115.6 GB
- Seen in the files: Scripted download works (first kilobyte of the largest file read on 2026-12-23; 30 files, 3.03 TB). Content not opened.
- Not known: Which licence applies; number of places; label error; whether depth is planar z (expected for these cameras, not stated).
- Why this rank: 1.4M real frames with raw and cleaned depth, 581K robot frames, 999K synthetic frames. Second check: The card calls the labels 'ground truth depth', but the paper calls them pseudo depth labels. Batch 4 is stored twice, whole and as part01 to part06, so do not fetch both. Folder names in the archives differ from the card: sequence folders end in a camera serial number and at least some label folders are named 'gt', not 'gtdepth'. The archives are single compressed streams, so a subset means streaming from the start

**34. OccuFly (CVPR 2026)** ([page](https://huggingface.co/datasets/markus-42/OccuFly))
- Places: 9 scenes, 20,000+ samples
- Cameras: Phantom 4 RTK and Mavic 3E at 30 / 40 / 50 m (proposer); intrinsics per sample; nadir and oblique
- Depth: Photogrammetry (SfM + MVS). No lidar. Accuracy: Only reprojection error 1.24 px (proposer). Metric accuracy unknown. Convention: Metric depth maps; planar z not confirmed.
- Licence: CC BY-NC-SA 4.0
- Overlap and models: None found with our sets. Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: 563 GB, including predicted depth that must not be used as truth
- Seen in the files: None yet.
- Why this rank: Low flights with oblique views and per-image cameras.

**35. UAV3DCrop** ([page](https://huggingface.co/datasets/Link-Dev/UAV3DCrop))
- Places: 8 crop plots followed over a season (2023 corn, 2023 soybean, 2024 corn plots 1 and 2, 2025 corn, soybean, wheat, oat) in the US Midwest, giving 91 dated scenes of 0.41 to 1.51 ha. The 91 scenes are repeats, not independent places.
- Cameras: One camera, DJI Mavic 3M colour camera, 5280x3956, 84-degree diagonal view. Intrinsics with OPENCV distortion terms per scene in transforms.json (focal about 3,718 px in the one read). Metric poses constrained by RTK positions.
- Depth: Photogrammetry (Agisoft Metashape multi-view stereo), scaled by RTK camera positions. Planar z in metres along the viewing axis, 16-bit float TIFF at image size, 0 = none. The authors say no independent laser scan exists. Median camera residual 2.34 cm; depth error itself not measured. From pixel size and focal length the range is roughly 13 to 22 m.
- Licence: cc-by-4.0
- Overlap and models: None with our sets. None of the five models lists it.
- Privacy: No statement found; fields only.
- Size: 987 GB images plus 309 GB depth (proposal figures, not recomputed). Every image and depth map is a separate file: 91 scenes x 10 images is about 10 GB.
- Seen in the files: None yet.
- Not known: Absolute depth error. Whether the 8 plots are on separate farms.
- Why this rank: Clean licence, single files can be fetched, clear depth convention, very fine plants. Few places and one camera. Second check: No errors found. Added: per-file access, the camera model with distortion (photos are not undistorted), and the authors' own statement that geometry is least reliable in moving or repetitive canopies. 561 of the 940 missing depth maps are in 2024/Day023_Corn1.

**36. TUM Downtown (TUM2TWIN)** ([page](https://zenodo.org/records/15282970))
- Places: One city quarter of about 100,000 square metres around the TUM main campus (paper).
- Cameras: DJI Zenmuse L2 mapping camera on a Matrice 350 RTK. One perspective model: focal 3717.2 px, centre 2649.9, 1951.8, 3 radial and 2 tangential terms, 5280x3956. Per-photo position and rotation in UTM 32N metres. 371 photos look within 15 degrees of straight down, 566 are oblique (computed here).
- Depth: Drone laser scan from the same flight; the project states 0.08 m absolute and 0.05 m relative. Automatic flights at 75 m above ground, plus manual flights along the facades. A shift inside the scan was fixed by ICP, leaving mean gaps of 3.6 and 5.8 cm between parts. Photo reconstruction against laser: mean 1.7 cm, standard deviation 22.8 cm. We must render the depth.
- Licence: cc-by-4.0 (Zenodo record of the drone part); licences of the other parts not found
- Overlap and models: No image overlap found. TUM RGB-D (seen) is a different, indoor set. TUM2TWIN has no hit in the five stored model papers. MetricScenes (used by us) contains Neues Rathaus (Munich), a different building. A2D2, used by several of the models, was driven partly in Munich as far as I recall; not checked.
- Privacy: Images with recognisable persons or licence plates were removed: 962 of 1,104 published (documentation PDF).
- Size: 767 GB in all; drone record version 1.2.0 is 20.0 GB, of which images 5.9 GB
- Seen in the files: None yet.
- Not known: Exact fit between photo poses and the laser cloud per image; licences of the street-level and tripod-scan parts.
- Why this rank: Dense city laser with matching posed photos and a clean licence. Second check: The proposal pointed to version 1.0 (record 14548134), which lacks camera calibration. Versions 1.1.0 and 1.2.0 add opf.zip with calibrated cameras and poses, so that unknown is resolved. Use record 15282970. The frame count is 962. The tripod scans need a 0.7551 m height offset before they line up with the other data (project page), so they are not a drop-in check. The Zenodo record linked for street panoramas holds

**37. stereo-dataset** ([page](https://huggingface.co/datasets/stereo-dataset/stereo-dataset))
- Places: About 23 Unreal maps, several science-fiction or cartoon-like
- Cameras: Six cameras, 1280x1280, 81 frames per clip, intrinsics per scene in baseline.json
- Depth: Exact render. Accuracy: Exact, with log coding. Convention: Planar z in metres: 0.1 x 50000^((v-1)/65534), v=0 invalid. Poses and spacings are in centimetres.
- Licence: CC BY 4.0 (dataset card)
- Overlap and models: Bought Unreal maps may repeat ones in TartanAir. Not checked. Models: Finder found it in none of the five papers; I did not re-read them.
- Privacy: unknown
- Size: 631 GB
- Seen in the files: None yet.
- Why this rank: Clear depth definition and licence. Few maps after dropping the unreal ones.

**38. CrossLoc Benchmark** ([page](https://zenodo.org/records/6376262))
- Places: 2 (one urban, one nature)
- Cameras: Real drone photos with focal length and pose per image, plus synthetic views
- Depth: Z-buffer rendered from a 3D model. Source of the model not confirmed. Accuracy: unknown. Convention: Z-buffer depth; units and planar z to be checked on one file.
- Licence: CC0
- Overlap and models: None found with our sets. Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: About 111.4 GB
- Seen in the files: None yet.
- Why this rank: The freest licence here, real photos with supplied depth and cameras.

**39. GraspClutter6D** ([page](https://huggingface.co/datasets/GraspClutter6D/GraspClutter6D))
- Places: 1,000 clutter arrangements in 75 set-ups (15 pieces of furniture, 5 backgrounds). Place not stated; one laboratory is likely.
- Cameras: RealSense D415 and D435, Azure Kinect, Zivid One+ M on a robot arm
- Depth: Active stereo, time of flight, structured light. Accuracy: Mean error after correction: D415 5.0 mm, D435 7.0 mm, Azure Kinect 15.8 mm. Zivid error not stated in the paper. Convention: 16-bit, millimetres by the first list; not re-checked
- Licence: CC BY-SA 4.0 (HF card)
- Overlap and models: 92 of 200 objects come from YCB, HOPE, GraspNet-1Billion, DexNet and APC. HOPE was already used here. Photos do not repeat. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: 219.6 GB; 52,000 images
- Seen in the files: None yet.
- Why this rank: Four cameras with measured error on 200 real objects. One place.

**40. NVIDIA PhysicalAI-SmartSpaces** ([page](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces))
- Places: 139 scenes in all, but depth is only in the 2025 part (23 scenes) and the 2026 synthetic part (26 scenes, 6 of them re-coloured copies). Mostly warehouses.
- Cameras: Fixed ceiling and wall cameras with full calibration, 1080p
- Depth: Exact, from the simulator. Accuracy: Exact for the simulation. Convention: PNG inside HDF5; unit and depth type unknown
- Licence: CC BY 4.0
- Overlap and models: None found with our sets. Models: Not listed by any of the five models
- Privacy: unknown
- Size: 7,753 GB in all; 2025 part 3.31 TB, 2026 part 2.94 TB, mostly depth
- Seen in the files: None yet.
- Why this rank: High, fixed camera angles in large spaces. Poor variety for its size.

**41. Yonder** ([page](https://huggingface.co/datasets/astralhf/yonder))
- Places: 167 HSSD homes in the paper's subset; about 60 more Isaac scenes appear in the gallery
- Cameras: 640x480. Intrinsics not seen on the card.
- Depth: Exact render. Accuracy: Exact. Convention: float16, metres. z or ray not confirmed.
- Licence: CC BY-NC 4.0 (from HSSD)
- Overlap and models: Same homes as HSSD: use one, or keep both in one group. Models: Finder found it in none of the five papers; I did not re-read them.
- Privacy: unknown
- Size: 3,735 GB; 387,527 viewpoints x 12 directions
- Seen in the files: None yet.
- Why this rank: Ready-made renders of real-sized homes. If we can render, HSSD itself is far cheaper and lets us vary the camera.

**42. MUN-FRL** ([page](https://mun-frl-vil-dataset.readthedocs.io/en/latest/))
- Places: A few sites in Canada; exact number unknown
- Cameras: FLIR 1140 x 1080 looking down and 720 x 540 looking forward
- Depth: Velodyne VLP-16 lidar with RTK/PPK. Accuracy: Not stated. The UAVScenes paper notes that this lidar misses much of the ground at height. Convention: Raw lidar in ROS bags; project to planar z in metres.
- Licence: CC BY 4.0
- Overlap and models: None found with our sets. Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: 9 sequences, 27.2 to 89.9 GB each, about 435.5 GB. Small bags of 3.55 GB (Lighthouse) and 6.00 GB (Bell412_dataset1).
- Seen in the files: None yet.
- Why this rank: Helicopter and drone views with motion sensors.

**43. BIDCD (Bosch Industrial Depth Completion Dataset)** ([page](https://zenodo.org/records/5172207))
- Places: About 340 table scenes, about 60 views each, one robot cell
- Cameras: Two RealSense D415 on a robot arm; camera parameters in record 5175815
- Depth: D415 views cleaned, fused into a mesh and projected back. Accuracy: Authors say about 2 mm either way. Convention: Depth map with 0.1 mm steps, 0.2-1.2 m, zero is invalid. Camera radius about 350-417 mm.
- Licence: CC BY 4.0
- Overlap and models: None found. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: Images and depth: 120.2 GB in this one record. Camera parameters, poses and meshes: another 35.0 GB in record 5175815. Both are needed.
- Seen in the files: None yet.
- Why this rank: Clean depth on shiny metal parts at about 0.4 m. One place and nearly one distance.

**44. Robot@Home2** ([page](https://zenodo.org/records/10928908))
- Places: unknown (a small number of homes; I did not confirm the count)
- Cameras: RGB-D cameras on a robot
- Depth: Consumer RGB-D sensor. Accuracy: unknown. Convention: unknown
- Licence: CC BY 4.0
- Overlap and models: None found with our sets. Models: Not listed by any of the five models
- Privacy: unknown
- Size: 13.72 GB plus a 0.52 GB database
- Seen in the files: Scripted download works (first kilobyte of the largest file read on 2026-12-23; 2 files, 14.2 GB). Content not opened.
- Why this rank: Small, open and real homes, but old sensors and few places.

**45. UAV Surveying (three power / industrial structures)** ([page](https://zenodo.org/records/8092129))
- Places: 3 targets in Portugal. GPS read from the bags: electrical line at 41.513 N, 8.433 W; water tower at 40.479 N, 8.706 W, over 100 km apart. School building position not read, so it may or may not be the school with the water tower.
- Cameras: One camera: the drone's own FPV camera (/dji_osdk_ros/fpv_camera_images), 1280x960 colour (rgb8). The same calibration file for all records: Kalibr pinhole-radtan, fx 535.3, fy 536.4, cx 636.0, cy 476.1, 4 distortion values. That is about 100 x 84 degrees; the page's 145 degrees is not what the calibration gives.
- Depth: Ouster OS1-128 Rev7 point clouds, sparse, not projected. Camera to LiDAR only by chaining two given transforms through the IMU. No calibration or range error stated. In the frame seen, most of the view is far farmland and sky where a drone LiDAR is unlikely to give returns.
- Licence: cc-by-4.0 (Zenodo licence field)
- Overlap and models: Not named in any of the five model papers. No overlap found with our used, seen or reserved sets.
- Privacy: Not stated.
- Size: 79.5 GB without the duplicate: 25.83 GB (electrical), 18.63 GB (water tower, newer record 8099333), 35.06 GB (school, 8092129). Smallest: one 2.2 GB bag
- Seen in the files: None yet.
- Not known: Calibration error, camera-LiDAR time offset, school location, depth coverage in the photo.
- Why this rank: Rare: very wide lens from a drone with dense true laser. Second check: The images come from the drone's FPV camera; propellers and motor arms are visible. Field of view is about 100 degrees across, not 145. Images are colour. Frame counts now known. The water tower record 8095585 is superseded by 8099333, which has the same bags.zip (same MD5) without the duplicated electrical bag. The tower and the electrical site are not the same grounds. Role lowered to training.

**46. PACE** ([page](https://huggingface.co/datasets/qq456cvb/PACE))
- Places: 10 environments (basket, box top, cabinet, carpet, chair, floors, desks, stairs). 300 videos.
- Cameras: Three RealSense D415 on one frame, 1280x720, calibrated with Intel's tool; parameters per scene
- Depth: D415 active stereo; scanned object models with poses. Accuracy: Not stated. Unknown. Convention: BOP depth image with a scale factor per image; 0.5-1.5 m
- Licence: MIT, except models 693-1260 (CC BY 4.0) and models 1165-1166 (GrabCAD licence)
- Overlap and models: None found. Models: None of the five by name. Text hits for 'pace' in the papers are parts of the word 'space'.
- Privacy: unknown
- Size: 871.7 GB in all; real test 61.8 GB, real validation 14.8 GB
- Seen in the files: None yet.
- Why this rank: 238 real objects in clutter, open licence. Ten places, one camera model.

**47. SAGE-10k** ([page](https://huggingface.co/datasets/nvidia/SAGE-10k))
- Places: 10,000 generated scenes, 50 room types, 565K objects
- Cameras: None supplied; we render
- Depth: Our own render of AI-generated objects. Accuracy: Exact to the model, but object height is estimated by a language-vision model (paper). Real size is a guess. The card says there was no manual filtering. Convention: Ours to choose
- Licence: Apache-2.0 (dataset card)
- Overlap and models: None known. Models: Finder found it in none of the five papers; I did not re-read them.
- Privacy: unknown
- Size: 1,026 GB
- Seen in the files: None yet.
- Why this rank: Many room types and an open licence, but sizes are estimated. Better for shape than for metric scale.

**48. FATDOM-DB** ([page](https://zenodo.org/records/18940068))
- Places: 12 models, 43 square km
- Cameras: DJI L2D-20c 12.29 mm, 5280 x 3956, full calibration in the report (one model read)
- Depth: Photogrammetry with ground control. Accuracy: WEAK: check-point RMSE runs from 0.49 to 3.11 m over the 12 models (control points 0.02 to 1.47 m). Model 2024-0006: control 0.036 m but check points 3.03 m. Convention: No depth maps recorded. Render planar z in metres.
- Licence: CC BY 4.0
- Overlap and models: May share mountain areas with smapshot and GeoPose3K. Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: Data.zip 6.95 GB
- Seen in the files: None yet.
- Why this rank: Steep terrain, long range, honest check-point figures. At 196 m height a 0.5 m error is about 0.3%.

**49. Objectron** ([page](https://github.com/google-research-datasets/Objectron))
- Places: 10 countries on five continents by the first list; number of places unknown
- Cameras: Many phones, rear camera, intrinsics per frame
- Depth: Phone motion sensors and tracking: sparse points, planes and true-size 3D boxes. No dense depth. Accuracy: Not stated. Unknown. Convention: Sparse points and poses in metres
- Licence: Computational Use of Data Agreement v1.0 (C-UDA)
- Overlap and models: None found. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: 4.4 TB total, 1.9 TB raw video, by the first list's reading; not re-checked
- Seen in the files: None yet.
- Why this rank: Many places and phones with true scale. Sparse and unchecked, so training only.

**50. HumanStereo** ([page](https://huggingface.co/datasets/asergiu/HumanStereo))
- Places: Four virtual indoor scenes, 128 people models
- Cameras: Virtual stereo, view angles 10, 15, 20, 25 and 30 degrees, baseline 5-15 cm, 109 set-ups, full calibration per capture
- Depth: Exact, from the renderer. Accuracy: Exact. Convention: Centimetres, on the raw image; Z or ray distance not stated
- Licence: CC BY-NC 4.0
- Overlap and models: None found. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: 1.196 TB; 417,280 stereo captures
- Seen in the files: None yet.
- Why this rank: Faces at 0.2-2 m through narrow lenses, which are rare. Only four scenes. The card bans facial recognition and surveillance uses.

**51. MolmoSpaces; we would render it)** ([page](https://huggingface.co/datasets/allenai/molmospaces))
- Places: Over 230,000 virtual indoor scenes (hand-made iTHOR, generated ProcTHOR and Holodeck); 130,000 objects
- Cameras: None supplied; we render
- Depth: Our own render. Accuracy: Exact to the model. Real object sizes not confirmed. Convention: Ours to choose
- Licence: ODC-BY and CC BY 4.0 (card metadata lists both)
- Overlap and models: None known. SAGE and MolmoSpaces use different object sources. Models: Unknown: the five papers were not searched for it.
- Privacy: unknown
- Size: 13,232 GB in all, split into packages
- Seen in the files: None yet.
- Why this rank: Largest open scene count, simulator-ready. Simpler looks and heavy rendering work.

**52. Heritage3DMtl** ([page](https://zenodo.org/records/13370335))
- Places: Up to 17 buildings, Montreal
- Cameras: Drone cameras with poses
- Depth: Photogrammetry (clouds and meshes). Scale source not stated. Accuracy: unknown. Convention: No depth maps. Render planar z after the scale is checked.
- Licence: CC BY 4.0
- Overlap and models: Montreal landmarks may be in MegaScenes: check. Models: None found: 'Heritage' has 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: 15.69 GB, 17 zips
- Seen in the files: None yet.
- Why this rank: Small, open, building-level drone views. Useful only if scale proves metric.

**53. D405 Hand-Surface Depth** ([page](https://huggingface.co/datasets/muxiddin19/d405-hand-surface-depth))
- Places: 15 people, three camera angles; place not stated, one laboratory is likely
- Cameras: RealSense D405, 640x480, one model. Intrinsics (fx, fy, cx, cy) are supplied.
- Depth: Short-range passive stereo of the D405. Accuracy: The card quotes under 0.5 mm at 35 cm, which is a sensor claim, not a check on this data. Convention: 16-bit PNG, millimetres, 70-500 mm. Colour is stored in BGR order.
- Licence: CC BY-NC 4.0
- Overlap and models: None found. Models: None of the five by name; created March 2026.
- Privacy: unknown
- Size: 52.4 GB; 53,300 pairs
- Seen in the files: None yet.
- Why this rank: Hands at 7-50 cm, a range almost nothing else covers. One camera.

**54. BEDLAM2 depth** ([page](https://huggingface.co/datasets/Intelligent-Systems/BEDLAM2-depth))
- Places: 9 modelled 3D environments have depth, read from the 25 job folder names: ai1004, ai1101, ai1102, ai1105, bus station, Rome, chemical plant, Yokohama, Middle East. The whole set has 15 environments (paper), each with 3 to 25 shot locations, plus 94 HDRI backgrounds that are not real 3D places.
- Cameras: Virtual 36 x 20.25 mm sensor, focal length 14 to 400 mm; 9% of videos zoom. Camera truth per frame as CSV and JSON.
- Depth: Exact rendered depth, 16-bit float in the red channel of a multilayer EXR (layer WorldDepth), taken at the centre sub-frame. The same EXR holds a colour image without motion blur, so the depth repository alone may be enough. Unit and planar-or-ray convention are not stated on the pages I read; verify before use.
- Licence: "BEDLAM2 License: Data & Software Copyright License for non-commercial scientific research purposes"; Hugging Face field: other, bedlam2-non-commercial
- Overlap and models: BEDLAM version 1 is named in the UniDepthV2 and UniK3D papers. The BEDLAM2 paper says one 3D environment is shared between the two versions.
- Privacy: Synthetic people. Licence is personal, single-user, no redistribution, no commercial or surveillance use; the site needs a valid e-mail address.
- Size: Depth repository 16.70 TB; image repository about 11 TB more
- Seen in the files: None yet.
- Not known: Depth unit and convention. Frame counts per environment. Which environment is shared with version 1.
- Why this rank: Best focal-length spread and real-sized people. Costly to fetch and needs sign-up. Second check: Environment count is now known: 15 in the paper, 9 with depth. The two HDRI jobs hold 270 of the 500 depth tars, and their background is an image projected on a virtual half dome, so background depth there is not real: use only people pixels or skip those jobs. A slice of one tar from each of the 9 environments is still roughly 150 to 350 GB.

**55. Rocktopo** ([page](https://zenodo.org/records/13838949))
- Places: 1 rock wall
- Cameras: DJI Spark
- Depth: Terrestrial laser (Trimble X7). Accuracy: Not recorded: unknown. Convention: No depth maps. Photos need registration first.
- Licence: CC BY 4.0
- Overlap and models: None found with our sets. Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: 29.05 GB (photos 4.36 and 5.19, scans 4.64 and 7.49, aligned clouds 2.54)
- Seen in the files: None yet.
- Why this rank: Laser truth on natural rock, but one place only.

**56. WE3DS (crops and weeds)** ([page](https://zenodo.org/records/7457983))
- Places: Three sites on one experimental farm in Austria, 25 measuring dates in 2020 and 2021
- Cameras: Two industrial colour cameras with 12 mm lenses, 4-5 cm baseline, recalibrated on every date. Whether the numbers are in the archive is not stated.
- Depth: Calibrated stereo. Accuracy: About 1.6 mm at 90 cm height (paper). Convention: Distance map; unit not stated on the pages read
- Licence: CC BY 4.0
- Overlap and models: None found. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: 10.8 GB, one file; 2,568 images
- Seen in the files: None yet.
- Why this rank: Plants on soil from above with stated millimetre accuracy, in a small download. One farm.

**57. HO-Cap** ([page](https://huggingface.co/datasets/JWRoboticsVision/HO-Cap-Dataset))
- Places: One laboratory (likely; not stated on the page), 9 people, 64 objects
- Cameras: Eight RealSense cameras and one HoloLens headset; a calibration file is supplied
- Depth: RealSense active stereo and HoloLens depth. Accuracy: unknown. Convention: PNG; unit not stated on the page
- Licence: CC BY 4.0
- Overlap and models: None found. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: 119.3 GB; 64 videos, 656,000 RGB-D frames
- Seen in the files: None yet.
- Why this rank: Hands holding objects from outside and from the head. One place.

**58. UnrealMVS** ([page](https://huggingface.co/datasets/flw-tu-dortmund/UnrealMVS))
- Places: 14 virtual scenes
- Cameras: Four fisheyes plus a 360 view, intrinsics per scene
- Depth: Exact render. Accuracy: Exact. Convention: Metres in EXR files. Ray or z not stated.
- Licence: CC BY 4.0 (dataset card)
- Overlap and models: Bought Unreal maps may repeat ones in TartanAir. Not checked. Models: Finder found it in none of the five papers; I did not re-read them.
- Privacy: unknown
- Size: 581 GB, 13,500 frames
- Seen in the files: None yet.
- Why this rank: Fisheye views with exact depth, but 14 scenes.

**59. PanoHK360** ([page](https://huggingface.co/datasets/adadai3132/PanoHK360))
- Places: Hong Kong streets, split by location. Count not found. One city.
- Cameras: Ladybug 360 degree camera, 8000x4000 panoramas, positions supplied
- Depth: RIEGL VUX-1HA22 mobile survey LiDAR. Accuracy: Not stated on the card; survey-grade sensor. Convention: Metric depth and normals; ray distance or z not stated
- Licence: CC BY 4.0
- Overlap and models: None known Models: Not named in the five model papers.
- Privacy: unknown
- Size: 4.72 TB in all; one zip of 2.77 GB is the smallest useful part seen
- Seen in the files: None: gated.
- Why this rank: Hong Kong street panoramas; one city.

**60. Baltic coast drone surveys** ([page](https://zenodo.org/records/14655548))
- Places: 2, not 3: the Wustrow coast and the bunker are about 0.5 km apart
- Cameras: Two Phantom 4 RTK; the bunker adds a Mavic 3M
- Depth: None supplied. We would run photogrammetry with RTK positions. Accuracy: unknown. Convention: No depth maps.
- Licence: CC BY-SA 4.0 (also records 14655290 and 14002501)
- Overlap and models: None found with our sets. Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: 31.4 / 32.0 / 20.9 GB; 3,606 / 3,663 / 2,410 images
- Seen in the files: None yet.
- Why this rank: RTK photos of cliffs and beach. Costly for only 2 places.

**61. OmniScene** ([page](https://huggingface.co/datasets/henryzhou998/OmniScene))
- Places: 103 virtual scenes (91 train, 12 test), some science-fiction or cartoon-like
- Cameras: Four fisheyes (Mei model) and two pinholes, 1920x1200
- Depth: Exact render. Accuracy: Exact. Convention: Stored value / 256 = metres. z or ray not confirmed.
- Licence: CC BY-NC 4.0 (dataset card)
- Overlap and models: The finder saw file names with Archinteriors, which is Hypersim's source. Drop those scenes. Models: Finder found it in none of the five papers, but the Archinteriors scenes may be in Hypersim, which most used.
- Privacy: unknown
- Size: 1,643 GB, 564 sequences
- Seen in the files: None yet.
- Why this rank: Matched fisheye and normal views of the same scene.

**62. KITScenes Multimodal (without Karlsruhe)** ([page](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal))
- Places: 2,079 drives of 7 to 70 s, 339 km, 50 km2, in Karlsruhe, Frankfurt and Sindelfingen.
- Cameras: Nine cameras: 7.1 MP all round, a stereo pair, and a 16.2 MP long-range one. Calibration supplied.
- Depth: Seven lasers. Accuracy: not confirmed. Convention: Point clouds in metres. Project into the camera.
- Licence: CC BY-NC 4.0 (card tag) plus the dataset's own terms
- Overlap and models: Karlsruhe is the KITTI city. Leave out all Karlsruhe drives. Models: Not named in any of the five model papers (text search).
- Privacy: unknown
- Size: 16.63 TB now (the list said 12.1 TB). Sample repo 5.10 GB.
- Seen in the files: None: gated.
- Why this rank: Large, but 50 km2 in three German cities; Karlsruhe is KITTI's city and must be left out.

**63. VPAIR** ([page](https://github.com/AerVisLoc/vpair))
- Places: 1 long flight, 2,706 image pairs, Germany
- Cameras: One camera looking down, over 300 m above ground
- Depth: Rendered from public height data. Accuracy: Not recorded: unknown. Convention: Rendered depth in metres; planar z not confirmed.
- Licence: Own terms: academic only, no commercial use. The small Zenodo sample (6473989) is marked CC BY 4.0.
- Overlap and models: None found with our sets. Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: 20.5 GB full; sample 0.86 GB
- Seen in the files: None yet.
- Why this rank: High flight over varied land; cheap sample.

**64. InfinigenSV** ([page](https://huggingface.co/datasets/MatchLab/InfinigenSV))
- Places: About 215 generated nature scenes
- Cameras: 720x1280, intrinsics per frame
- Depth: Exact render. Accuracy: Exact. Convention: Metres. z or ray not confirmed.
- Licence: CC BY-NC-SA 4.0 (dataset card)
- Overlap and models: Same generator as PanoInfinigen, which already has a nature part. Less new than the finder said. Models: Finder found it in none of the five papers; I did not re-read them.
- Privacy: unknown
- Size: 3,114 GB; a related set, MatchLab/Infinigen, is 253 GB
- Seen in the files: None yet.
- Why this rank: Nature video with exact depth. Costly for what it adds.

**65. HILO** ([page](https://zenodo.org/records/15263380))
- Places: 144 table scenes, one laboratory likely
- Cameras: Two Azure Kinects on robot wrists with a turntable; intrinsics said to be included
- Depth: Time of flight; 253 objects also scanned and posed. Accuracy: unknown. Convention: unknown
- Licence: CC BY 4.0
- Overlap and models: None found. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: 39.5 GB, one zip; 32,256 images
- Seen in the files: None yet.
- Why this rank: 253 scanned real objects at two distances. One place, one sensor, no accuracy figure.

**66. RoboSense (SJTU / SenseAuto, CVPR 2025; used in the RoboSense Challenge)** ([page](https://github.com/suhaisheng/RoboSense))
- Places: 22 places in 6 scene types, all around Dishui Lake, Shanghai (paper), so one district. Each annotated frame has a map_token with the place name, so data can be split by place.
- Cameras: 4 pinhole (1920x1080) and 4 fisheye (1280x720) cameras on one robot model. Annotation files hold cam_intrinsic, cam_dist and sensor pose for each camera and frame. These files exist only for training and validation; none is listed for the test part.
- Depth: Point clouds from 5 LiDARs: Hesai Pandar40M on top, 3 Zvision ML30s and 1 Livox Horizon. Sparse, must be projected into the images. Calibration error not stated. Sensors are matched to the nearest 100 ms tick, so offsets of tens of ms are possible.
- Licence: Conflict: Hugging Face tag 'cc-by-sa-4.0'; the text of that same page and the GitHub README both say 'CC BY-NC-SA 4.0' ([source](https://huggingface.co/datasets/suhaisheng0527/RoboSense))
- Overlap and models: None found with our sets. No hit in the five stored model papers.
- Privacy: The paper says human faces, car plates and road signs are masked. In the one image viewed (rear camera) the robot operator fills much of the frame, wearing a medical mask, and no blur was obvious.
- Size: 705.4 GB: image trainval 162.6 GB, image test 119.0 GB, lidar+occupancy trainval 239.4 GB, lidar+occupancy test 183.3 GB, annotation files about 1.06 GB
- Seen in the files: First 8 MB of image_trainval_part_01: image_trainval/processed_data_20231011/SWEEPER-001/images/3/2023-10-08-17-32-09-613.jpg, 1920x1080, plus val_missing_img_list.txt with 2,554 missing images. Keys read from the val annotation file without running it: cam_intrinsic, cam_dist, sensor2ego_rotation, hs2livox, hs64_path, map_token.
- Not known: Which licence applies; calibration error; fisheye lens model behind cam_dist; true lidar-camera offset; calibration for the test part.
- Why this rank: Good low-viewpoint pedestrian-area data with near-range LiDAR and real fisheye. Registration quality is not stated and only one district is covered, so it does not meet the test bar.

**67. L2D, Learning to Drive (Yaak and Hugging Face LeRobot)** ([page](https://huggingface.co/datasets/yaak-ai/L2D))
- Places: 30 German cities, fleet of 60 KIA Niro EVs, 3 years. One country. Number of distinct streets not stated.
- Cameras: Six cameras, 1920x1080: left_forward, front_left, right_forward, left_backward, rear, right_backward. No intrinsics or distortion in the repository, card, blog or discussions.
- Depth: No depth. Scale from vehicle speed, GPS and camera positions. The blog lists a multi-band, centimetre-level RTK module in the hardware, but the accuracy of the released positions is not stated.
- Licence: apache-2.0 ([source](https://huggingface.co/datasets/yaak-ai/L2D))
- Overlap and models: Not in any of the five model lists as given in the rules file. German streets could coincide with Cityscapes or A2D2; not checked.
- Privacy: No blurring or anonymisation statement on the card or blog.
- Size: 100,000 episodes at 10 fps, 5.56 TB stored. Frame count: the card says 19,042,712 but the live meta/info.json says 26,466,954. The 90+ TB and 5,000+ hours describe the full collection, not this repository. Smallest subset: one video chunk of about 0.5 GB per camera.
- Seen in the files: Read both YAML files, the live info.json, the file listing, the blog hardware table and discussion 3. Camera is 1.42 m above the rear axle in the 2026 file (my calculation).
- Not known: Intrinsics, car-to-car spread, which positions file is right, blurring, camera-to-camera timing.
- Why this rank: Fits NEED 2: one rig design, many cities, open licence, direct download. The camera positions are only approximate per car, so scale should come from speed or GPS, and intrinsics must be solved first.

**68. PApple_RGB-D-Size** ([page](https://zenodo.org/records/7260694))
- Places: Fuji apple trees at two growth stages; number of orchards not stated, probably one
- Cameras: One camera; focal length 5805.34 px for every image (HF copy), so a narrow view of about 13 degrees
- Depth: Photogrammetry, plus measured fruit diameters. Accuracy: Not stated. How the scale was set was not found. Convention: 64-bit float arrays; unit not stated
- Licence: CC BY 4.0
- Overlap and models: None found. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: 13.6 GB data plus a 0.9 GB model file; 3,925 images of 1300x1300
- Seen in the files: None yet.
- Why this rank: Long lens plus measured fruit size. One kind of place.

**69. smapshot** ([page](https://smapshot.heig-vd.ch))
- Places: 64 collections. 404,550 images, 359,501 with checked poses, 94,765 from 1990 on (proposer).
- Cameras: Very many, old and new; pose and focal length estimated by volunteers
- Depth: Would be rendered from the Swiss terrain model. Accuracy: unknown; volunteer poses have unknown error. Convention: No depth maps. Render planar z in metres.
- Licence: Set per photo; not confirmed by me
- Overlap and models: Zurich photos touch ZüriPano (reserved): exclude collections 14, 48, 55, 56 and every Zurich photo. Also keep away from GeoPose3K viewpoints. Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: unknown
- Seen in the files: None yet.
- Why this rank: Huge place variety and long range, but weak truth. Far-field ideas only.

**70. Isar riverbed near Wallgau** ([page](https://zenodo.org/records/21460578))
- Places: 1, six surveys
- Cameras: unknown; raw photos not confirmed
- Depth: Drone lidar in four surveys, photogrammetry in two. Accuracy: Not recorded: unknown. Convention: No depth maps recorded.
- Licence: CC BY 4.0
- Overlap and models: None found with our sets. Models: None found: not named in the five model papers. Not listed is not proof of unseen.
- Privacy: unknown
- Size: 80.5 GB; zips of 4.6 to 9.8 GB
- Seen in the files: None yet.
- Why this rank: Laser on gravel and water edge. Useful only if raw photos are inside.

**71. HomebrewedDB (BOP version)** ([page](https://huggingface.co/datasets/bop-benchmark/hb))
- Places: 13 scenes, one laboratory likely; 33 objects
- Cameras: PrimeSense Carmine 1.09 and Kinect 2 by the first list; camera files in the base archive
- Depth: Structured light and time of flight. Accuracy: unknown. Convention: BOP depth image with a scale factor per image
- Licence: CC0 1.0 Universal
- Overlap and models: This project once tried to read it and stopped before scoring (research_pmcn PROGRESS.md). Not fresh. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: 83.8 GB; PrimeSense validation 2.36 GB, Kinect validation 12.93 GB
- Seen in the files: None yet.
- Why this rank: Free licence and two cameras, but small and one place.

**72. DDOS** ([page](https://huggingface.co/datasets/benediktkol/DDOS))
- Places: 2 kinds of virtual environment, 340 flights (300/20/20)
- Cameras: One virtual drone camera; intrinsics not confirmed
- Depth: Exact render. Accuracy: Exact to 16-bit steps over 0 to 100 m. Convention: 16-bit, linear 0 to 100 m. z or ray not confirmed.
- Licence: CC BY-NC 4.0 (dataset card)
- Overlap and models: None known. Models: Finder found it in none of the five papers; I did not re-read them.
- Privacy: unknown
- Size: 273 GB stored; 340 flights, 34K images
- Seen in the files: None yet.
- Why this rank: Thin wires and poles from a drone. Narrow.

**73. WildCross (and its extension M3GA-Wild)** ([page](https://data.csiro.au/collection/csiro:72329))
- Places: 2 forests near Brisbane, Australia (Venman and Karawatha), 4 walks each over 14 months, repeating mostly the same trails. M3GA-Wild adds no new places with usable photos: the paper says ground RGB is not available for QCAT and Samford, and its aerial pictures are Nearmap orthorectified images.
- Cameras: Images come only from the forward camera of a 4-camera handheld rig, 2016x1512, already rectified. Two calibration files (walks 01-02 and walks 03-04), focal about 1322 to 1326 px. The files give the original K and distortion; whether the rectified images keep the same K is not stated. 6-DoF poses given.
- Depth: Semi-dense depth and normals per image, 16-bit PNG in mm (loader script), projected from the accumulated lidar map with hidden points removed. The paper words it as distance along the ray through the pixel; whether the files hold ray distance or planar z must be tested. No accuracy figure. Moving people are not handled in the frame checked.
- Licence: Creative Commons Attribution Noncommercial-Share Alike 4.0 Licence ([source](https://data.csiro.au/collection/csiro:72329))
- Overlap and models: No hit in the five stored model papers. Not used or seen by us. Same walks as Wild-Places, and the paper follows the sequence names of WildScenes, so treat those as the same places.
- Privacy: No statement found. A person and a parked car were visible in the sample frame.
- Size: WildCross 4.20 TB (4,197,062,606,124 bytes, 72 files). M3GA-Wild 3.20 TB (129 files). Smallest useful part: one walk with 504x378 images and full-size depth, about 50 GB
- Seen in the files: V-02 archives opened by range request: depth 2016x1512 16-bit PNG named by time stamp, 70% zeros, median 18.1 m, maximum 60.0 m; images_shrunk 504x378 PNG with the same time stamps; full images 2016x1512 PNG. Two calibration YAML files read.
- Not known: Per-pixel depth error; ray distance or planar z; intrinsics after rectification.
- Why this rank: Rare dense forest views with ready depth, but only 2 places, no stated depth error, wrong depth on moving people, and a non-commercial licence.

**74. BoatScenes** ([page](https://doi.org/10.4121/2a92a063-9881-4708-9520-ec81afead7d3.v2))
- Places: 2 cities: 31 sequences in Amsterdam and 7 in Delft, 17 km in all, one recording session per city (README, sequences.csv). Sequences are stretches of the same trips.
- Cameras: 3 cameras of 1920x1200, AVIF. Intrinsics measured on cam1 only: fx = fy = 1468, cx 964.8, cy 593.6, 5 distortion values, about 66 degrees wide; cam0 and cam2 files repeat the same numbers. From Amsterdam_07 on, use extrinsics_2: cam1 was hit and the calibration was then re-adjusted by hand.
- Depth: RoboSense M1 Plus and Velodyne VLP-16 point clouds in metres, motion-corrected, stored in 4 mm steps (2 mm error or less from storage). Sparse, to be projected. LiDAR to camera from an explicit calibration; error not stated. Sensors matched within 60 ms. In Delft the Velodyne is not index-aligned. Water gives few returns, so the lower half of the view will be mostly empty (expected, not measured).
- Licence: CC BY 4.0 ([source](https://data.4tu.nl/datasets/2a92a063-9881-4708-9520-ec81afead7d3/2))
- Overlap and models: Not named in any of the five model papers; not used or seen by us. Delft streets also appear in View-of-Delft and RaDelft, from roads.
- Privacy: Timestamps are anonymised. Face and plate blurring is not mentioned in the README or on the page.
- Size: 63.9 GB in 11 files. Smallest useful part: cam1 + RoboSense lidar + calibration + odometry = 30.5 GB. Files are whole tar.gz archives, so single sequences cannot be picked
- Seen in the files: README, sequences.csv and all calibration files read. Streamed the first 5 MB of cam1.tar.gz: files are cam1/Amsterdam_28/NNNNNN.avif of about 78 KB; two decoded, clear canal views with visible compression smoothing.
- Not known: Projection error, lidar accuracy, share of photo pixels with depth.
- Why this rank: New viewpoint at water level with real lidar and an open licence. Two trips only, and calibration re-adjusted by hand, so not a test. Use cam1 only.

**75. FrodoBots-Mini-4K (and sister sets FrodoBots-2K, Berkeley-FrodoBots-7K)** ([page](https://huggingface.co/datasets/BitRobot/FrodoBots-Mini-4K))
- Places: 45 named city entries with at least 1 hour (my count), about 41 after merging spelling doubles such as Wuhan and Wu Han Shi. The proposed 59 also counted 14 entries whose city is Unknown. 29 countries, 453 robots, of which 222 have at least 1 h of front video. Very uneven: Antipolo City 834 h and Kon Tum 748 h make up about half of all front video.
- Cameras: Earth Rover Mini / Mini+, front and optional rear, commonly 1024x576 (front) and 480x270 (rear), about 20 fps. NEW: the maker's SDK page gives nominal optics for Mini+: GC2093 sensor, focal length 2.72 mm, field of view 148 diagonal, 126 horizontal, 67 vertical degrees, distortion below 20%. No per-robot calibration.
- Depth: No depth. Scale from wheel speed (95 mm wheels on Mini+ per the SDK page), GPS, IMU and low camera height. Camera height is not stated; the Mini+ body is 195 mm tall.
- Licence: CC BY-SA 4.0 ([source](https://huggingface.co/datasets/BitRobot/FrodoBots-Mini-4K))
- Overlap and models: Not in any of the five model lists as given in the rules file. No known place overlap.
- Privacy: The FrodoBots-2K card lists face blurring only as a wish for future releases and says an attempt failed. The Mini-4K card says nothing, so assume faces are visible.
- Size: About 2.0 TB in 1,139 tar shards of up to about 1.9 GB; 14,141 rides; 3,965 h of sessions, 3,231 h of front video. Smallest subset: one shard plus metadata.parquet (0.7 MB).
- Seen in the files: Counted all 14,141 rides in metadata.parquet and read the first 20 kB of shard 0000, which lists a ride folder as described.
- Not known: Real per-robot intrinsics, exact camera height, wheel slip, which rides are Mini and which Mini+ optics.
- Why this rank: Fits NEED 2 for country variety and an unusual low viewpoint, with nominal optics now known. Low resolution, compressed video, wheel slip and uneven places keep it weak.

**76. USGS river and gauge webcams (NIMS / HIVIS)** ([page](https://apps.usgs.gov/hivis/))
- Places: 41 text matches, less one false match, one duplicate and several cameras at the same spot, leaves about 36. The whole network has 1,152 distinct station ids, but a gauge in view is not recorded for the others.
- Cameras: Mixed fixed webcams, 1920x1080 and 3840x2160 seen. No EXIF in 3 full-size and 9 small frames. Strong barrel distortion in some. No calibration found.
- Depth: No depth map. Gauges are marked in feet and tenths, readable in the 9 frames viewed. Camera distance is not stated and focal length is unknown, so distance cannot be computed directly.
- Licence: U.S. "Public Domain" ([source](https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits))
- Overlap and models: None found with the used, seen or reserved sets. Not on the lists of the five models.
- Privacy: Public waterway cameras. No privacy terms seen.
- Size: 1,470 cameras in all; 41 name a staff gauge or similar. Total size not counted. One frame per useful camera is under 100 MB.
- Seen in the files: Viewed 9 frames, all with a readable gauge. Read headers of 3 full-size frames: no EXIF. The API and the image store both answered without a key; the limit is 1,000 requests per hour.
- Not known: Focal length for every camera; how many of the other cameras also show a gauge; the API page warns that some content may be copyrighted.
- Why this rank: Open and free to use, but focal length is missing and about half the matches are farm-runoff flumes shown as tight close-ups. Weak as a test.

**77. MonoDBH (tree trunks with a hand at arm's length)** ([page](https://doi.org/10.5281/zenodo.19412511))
- Places: 978 trees in 2 regions of India. By coordinates: 7 cells of about 1 km, 42 cells of about 100 m.
- Cameras: 5 phones: realme 9 5G SE (400 photos), realme 6 (218), OnePlus Nord 2T (151), realme 7 (139), OnePlus Nord CE3 (70). EXIF make, model and focal length kept in the 2 photos opened; 3456x4608 px.
- Depth: No depth map. Distance follows from the photographer's arm length (33 to 47 cm, 43 cm for 755 photos) and trunk diameter (2.5 to 70.4 cm, median 17.5). In one photo the trunk width gives 56 cm to the trunk axis, against 57 cm from arm plus radius. Accuracy not stated.
- Licence: cc-by-4.0 ([source](https://zenodo.org/records/19412511))
- Overlap and models: None found with the used, seen or reserved sets. Not on the lists of the five models.
- Privacy: A hand and forearm are visible in the 2 photos opened. Tree positions are given.
- Size: 5.20 GB zip with 978 photos, plus a 144 KB CSV.
- Seen in the files: Listed the zip by range request, read the whole CSV and opened 2 photos. The geometry check on 1716987255810.jpg agrees within about 1 cm.
- Not known: Accuracy of the arm length and of the diameters; whether EXIF is kept in all 978 photos.
- Why this rank: Two measured lengths per photo and focal length kept, but everything is about 0.4 to 0.6 m away, in few places. It is a near-range top-up only.

**78. HOT3D** ([page](https://huggingface.co/datasets/bop-benchmark/hot3d))
- Places: One laboratory (stated), with furniture and decoration changed; 19 people, 33 objects by the first list
- Cameras: Project Aria glasses and Quest 3, fisheye, calibrated
- Depth: Motion-capture poses of scanned objects and hands. No depth image; it must be rendered for objects and hands only. Accuracy: Not stated. Unknown. Convention: To be rendered
- Licence: HOT3D Dataset License Agreement (29 May 2024): sequences CC BY-SA; hand data CC BY-NC-SA; 3D models CC BY-SA with a no-sale rule
- Overlap and models: None found. Models: None of the five by name. UniK3D trained on other Aria data (synthetic ASE).
- Privacy: unknown
- Size: 762 GB on HF
- Seen in the files: None yet.
- Why this rank: Real headset fisheyes with objects of known size. One place, no scene depth.

**79. IPD (Industrial Plenoptic Dataset)** ([page](https://huggingface.co/datasets/bop-benchmark/ipd))
- Places: One work cell. The 2,300-scene figure comes from the paper, which I could not open. The BOP version has 10 objects.
- Cameras: Three cameras per scene in the BOP version, with polarization images. Whether the images are normal colour photos was not confirmed.
- Depth: Structured light by the first list; not re-checked. Accuracy: unknown. Convention: BOP depth image with a scale factor per image
- Licence: Conflict confirmed: HF card CC BY 4.0, BOP page CC BY-SA 4.0. Use the stricter one.
- Overlap and models: None found. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: 257.1 GB; validation 6.07 GB, test 83.5 GB, the rest synthetic
- Seen in the files: None yet.
- Why this rank: Industrial parts under very different light. One place, and colour is uncertain.

**80. PanoCity** ([page](https://huggingface.co/datasets/YijingGuo/PanoCity))
- Places: 3 virtual cities, 137 blocks
- Cameras: 360 panoramas
- Depth: Render in Unreal Engine 5 with AirSim. Accuracy: Exact to the model. True metre scale is not stated; the card only says metrically consistent. Convention: 16-bit. Unit factor and ray or z not confirmed.
- Licence: CC BY 4.0 (dataset card)
- Overlap and models: None known. Models: Finder found it in none of the five papers; I did not re-read them.
- Privacy: unknown
- Size: 1,510 GB stored (card says 1.4 TB); 119,537 panoramas
- Seen in the files: None yet.
- Why this rank: Outdoor city panoramas, but only three cities and unproven scale.

**81. DREDS and STD** ([page](https://github.com/PKU-EPIC/DREDS))
- Places: STD: 30 real scenes, 50 objects. DREDS: synthetic.
- Cameras: Depth camera model and intrinsics not stated in the README
- Depth: STD: sensor depth plus depth from posed object models. DREDS: simulated noisy depth and exact depth. Accuracy: unknown for STD; exact for DREDS. Convention: unknown
- Licence: CC BY-NC 4.0 (README licence section)
- Overlap and models: None found. LingBot-Depth mentions DREDS only for comparison. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: 130,000 synthetic and about 38,000 real images; GB not stated
- Seen in the files: None yet.
- Why this rank: Shiny and clear objects. Few places, camera details missing.

**82. TartanGround** ([page](https://huggingface.co/datasets/theairlabcmu/TartanGround))
- Places: 63 virtual worlds
- Cameras: Virtual pinhole cameras facing six ways, one intrinsic
- Depth: Exact render. Accuracy: Exact. Convention: Metres, same style as TartanAir. Not re-read.
- Licence: CC BY 4.0 (dataset card)
- Overlap and models: Strong: same makers and mostly the same worlds as TartanAir V2, which we already use. Models: TartanGround: none found. TartanAir V1 was trained on by all five (our file).
- Privacy: unknown
- Size: 17.9 TB; 878 paths, 1.44M samples
- Seen in the files: None yet.
- Why this rank: Low robot views, but little new and the largest download. Last.

**83. Beeldmateriaal Nederland original stereo frames, with AHN national laser scan** ([page](https://www.beeldmateriaal.nl/dataroom))
- Places: 496 squares of 10 x 10 km contain at least one spring 2024 photo centre, counted from the index file. The same file fills 10,191 squares of 2 km and 27,973 of 1 km. One country, flat land.
- Cameras: 2024 spring: five camera and lens combinations (UltraCam Eagle M3 with f100 and f210, UltraCam Eagle M3 UC-EpII f100, UltraCam Eagle 4.1 f120, IGI Penta-DigiCAM-280). 2024 summer: UltraCam-type cameras with f90, f100 and f120. The index gives centre, roll, pitch, yaw, date and camera name with focal length per frame. The product page says orientation parameters come with the photos.
- Depth: AHN laser clouds from separate flights, in the same national coordinates (EPSG:7415); depth must be projected by the user. For AHN2 to AHN4: height error at most 5 cm systematic and 5 cm random per point, about 5 cm random and 8 cm systematic in plan. Density about 6 to 10 points per square metre for AHN2 and AHN3, about 10 to 14 for AHN4. Photo mapping accuracy stated as 20 cm or better in X and Y.
- Licence: Photos: 'CC BY 4.0 licentie'. Laser: AHN4 is CC0 1.0, AHN5 and AHN6 are CC BY 4.0 (Dutch national geo-register records). ([source](https://www.beeldmateriaal.nl/dataroom))
- Overlap and models: Not in our used, seen or reserved sets. Not named in the five model papers.
- Privacy: Aerial at 6 cm or coarser; no special terms seen.
- Size: unknown for the frames; the index files are small
- Seen in the files: Opened the 2024 spring and summer index tables by range request. Fields: contractor, camera, aperture, date, photo name, pitch, roll, yaw, x, y, z, resolution. No photo or laser file opened.
- Not known: Frame file sizes and exact frame format; whether calibration files (principal point, distortion) are in the download; laser year per area for AHN5 and AHN6 accuracy.
- Why this rank: Open licence, real frames with full camera data and very wide coverage, but every view is straight down from about 1.4 to 7.7 km, so depth is almost constant within a photo and far beyond normal use. A small sample is enough.

**84. ACME social-navigation dataset (2026)** ([page](https://huggingface.co/datasets/acmesocnavdataset/ACME-dataset))
- Places: Robot photos + LiDAR exist for 6 sites only: CMU, GMU, UMich (USA), Keio, Miraikan (Japan), UEx (Spain). NUS (Singapore) and Bonn have only calibration or overhead material in both the sampled and the ROS2 folders. File names show about 14 named spots inside the Miraikan museum, 5 at Keio and 4 at GMU; the rest are not named.
- Cameras: Robot cameras: RealSense D435i (Miraikan, Keio, UMich), ZED 2 (CMU, GMU), ZED 2i and Ricoh Theta Z1 (UEx). One intrinsics file per site. Values are for 640x360, except UMich at 1280x720; all distortions read are zero.
- Depth: VLP-16 (RoboSense at UEx) point clouds, one PCD per photo, sparse, not projected, no accuracy stated. Extrinsics come from static transform files; the UMich one is typed in with rounded values, so visible misalignment is likely.
- Licence: cc-by-4.0 ([source](https://huggingface.co/datasets/acmesocnavdataset/ACME-dataset))
- Overlap and models: Not named in any of the five model papers. The GMU campus is shared with GND, and UMich may share places with NCLT (not checked). No overlap found with our used, seen or reserved sets.
- Privacy: Paper: no anonymisation at GMU and CMU; face blurring at NUS, UMich and Keio; full body segmentation at UEx, Miraikan and Bonn, meaning people are masked in the photos. Ethics approval or exemption reported per site.
- Size: 1.47 TB, 6,665 files. The 4 Hz sampled zips total about 195 GB (CMU 6.5, GMU 35.6, Keio 12.5, Miraikan about 71, UEx 34.9, UMich 33.7 GB); median 38 to 212 MB per trajectory. One zip per named spot would be about 2 to 4 GB
- Seen in the files: Full file list read. Three zips listed: imgs/N.jpg (27 to 35 KB each) with a matching pcd/N.pcd (about 1.7 MB) plus a few text files. Intrinsics of all 6 sites read: Keio and Miraikan identical, GMU Insta360 file all zeros.
- Not known: True calibration error; whether the Miraikan and Keio intrinsics are measured (both files hold identical numbers); the paper text does not list all extrinsic methods.
- Why this rank: Crowded indoor places are rare and the licence is open, but images are small, depth is 16-beam and calibration is rough. Not fit for a test.

**85. Svalbox Digital Model Database (DMDb), v2022.9** ([page](https://doi.org/10.5281/zenodo.7108099))
- Places: 131 models at 109 named localities. From the coordinates in the table, merging models closer than 1 km leaves 102 groups, closer than 2 km 83, closer than 5 km 49.
- Cameras: Mostly drones: Hasselblad L1D-20c in 90 models, DJI FC3170 in 9, DJI FC2103 in 5. Also ground cameras: Nikon D800 in 9, D90 in 6, iPhone 6 in 5. Intrinsics are solved per project inside Metashape files.
- Depth: Photogrammetry, not measured. Scale comes from camera GNSS. Only 2 of 131 models list ground control points, and their stated errors are 1.8 m and 22.9 m. Stated camera position error: median 3.3 m, from 0.02 to 411 m. Typical camera distance 178 m. Metashape depth maps are inside the project archive in the one I listed.
- Licence: Set per Zenodo record: cc-by-nc-4.0 on 100 records, cc-by-4.0 on 29 (all queried); 2 records are hosted elsewhere and were not read ([source](https://doi.org/10.5281/zenodo.7108099))
- Overlap and models: None with used, seen or reserved sets. None of the five models lists it.
- Privacy: Remote terrain; no statement read
- Size: 1,275.7 GB for the 129 Zenodo records, of which 445.1 GB is original photos (data.zip, median 2.1 GB, 0.13 to 25.8 GB)
- Seen in the files: Read the full table of 131 models and queried 129 Zenodo records. Listed the smallest record by range: data.zip has original DJI JPEG files of about 4.5 MB, metashape.zip has a .psx project with depth_maps, dense_cloud and model files.
- Not known: True scale error per model. Whether intrinsics can be exported without Metashape software. Quality of the shipped depth maps.
- Why this rank: Many real outcrops with original photos and cameras, but no laser and almost no surveyed control, so scale is weak. Not a test set.

**86. Vegbilder 360 (Norwegian Public Roads Administration)** ([page](https://dataut.vegvesen.no/en/dataset/vegbilder))
- Places: National and county roads across Norway, one image about every 10 m, repeated over years. One country; no count of independent places.
- Cameras: Equirectangular JPEG with no EXIF. Size differs by year: 8000x4000 in the 2021, 2022 and 2023 samples and 8192x4096 in the 2024 and 2025 samples, so the camera or its processing probably changed. Model, height and calibration are not in the records.
- Depth: No depth. Scale only from position, heading and road distance between images (steps of about 10 m). Position accuracy not stated.
- Licence: Norsk lisens for offentlige data (NLOD) ([source](https://dataut.vegvesen.no/en/dataset/vegbilder))
- Overlap and models: Not in any of the five model lists as given in the rules file. No known place overlap.
- Privacy: The portal says all images are anonymised automatically before publication, for GDPR.
- Size: 28,411,006 panorama records, recounted: 2021 1,806,785; 2022 4,660,352; 2023 4,231,453; 2024 5,013,677; 2025 5,875,820; 2026 6,822,919. About 2.3 to 2.9 MB per image. Any small area can be queried.
- Seen in the files: Queried all six yearly layers and read JPEG headers for 2021 to 2025. The 2026 header request failed. No images viewed.
- Not known: Camera model and height per year, position accuracy, rules for bulk fetching.
- Why this rank: Huge open road variety for NEED 3 streets, but outdoors only, one country, 10 m steps, unknown camera height and no measured depth. Weak scale signal.

**87. WayveScenes101** ([page](https://github.com/wayveai/wayve_scenes))
- Places: Two metropolitan areas: London and the San Francisco Bay Area, per the paper. 101 clips; how many share streets is not stated.
- Cameras: Five fisheye rolling-shutter cameras, 1920x1080, 10 Hz, intrinsics and poses in COLMAP files. Two rigs (US and UK).
- Depth: No LiDAR. COLMAP geometry has no metric scale by itself; it can be scaled with data/baselines.json: front to right-front 0.850 m (US) and 0.890 m (UK), front to left-front 1.297 m (US) and 1.159 m (UK). Accuracy not stated.
- Licence: WayveScenes101 Dataset Licence Agreement for Non-Commercial Use (June 2024) ([source](https://wayve.ai/wp-content/uploads/2024/06/WayveScenes101-Dataset-Licence-Agreement.pdf))
- Overlap and models: Not in any of the five model lists as given in the rules file. London and the Bay Area do not overlap the Oxford Spires sites.
- Privacy: Faces and plates are blurred, and masks mark the blurred regions and the vehicle.
- Size: 101 scenes of 20 s, 101,000 images, one zip per scene on Google Drive. Sizes shown for the first 50 zips run from 313 to 544 MB, so about 45 to 50 GB in all (my estimate). Smallest subset: one zip.
- Seen in the files: Read the licence PDF, baselines.json, the scene table and the public Google Drive listing (live, status 200). No scene opened.
- Not known: Spacing accuracy, clip positions, point density on roads.
- Why this rank: Two calibrated fixed rigs with stated spacing. Small and only two regions, so it adds little place variety for NEED 2.

**88. New Mexico and Colorado snow pole photos (HydroShare, 3 resources)** ([page](https://www.hydroshare.org/resource/cfdc97bd92c14353b886268702878975/))
- Places: 18 plots at about 9 locations in 3 areas (Collins Lake 3, Valles Caldera 4, Banded Peak 2). Paired plots are only about 40 to 60 m apart.
- Cameras: Wingscapes TimelapseCam Pro, 4224x2376. The one photo opened has EXIF focal length 3.0 mm. No calibration.
- Depth: No depth map. The README gives a 2.5 m pole with 5 cm bands and an orange mark every 50 cm. Flags at a stated 4 and 8 feet from the pole give extra known lengths. Camera to pole distance is not stated.
- Licence: This resource is shared under the Creative Commons Attribution CC BY. ([source](http://creativecommons.org/licenses/by/4.0/))
- Overlap and models: None found with the used, seen or reserved sets. Not on the lists of the five models.
- Privacy: Remote plots. No privacy terms seen.
- Size: 13.80, 10.69 and 8.25 GB. Smallest useful zip is 265 MB (103 photos).
- Seen in the files: Listed VCP_N.zip by range request and opened WSCT0189.JPG: pole clear, flags visible, focal length 3.0 mm, info strip along the bottom.
- Not known: Camera to pole distance; lens distortion; whether any frame exists before the pole was set up.
- Why this rank: Good known lengths and focal length, but only about 9 places and one camera model.

**89. ORNL DAAC 1656, Wrangell snow stake cameras (ABoVE)** ([page](https://doi.org/10.3334/ORNLDAAC/1656))
- Places: 44 cameras, but in only 2 study areas of one Alaskan park (22 at Jaeger Mesa and Rambler Mine, 22 at Pass Creek).
- Cameras: Reconyx PC900 at every site, 2048x1536. EXIF has make, model and date but no focal length in the 2 photos opened. No calibration.
- Depth: No depth map. The guide gives a 1.5 m stake marked every 5 cm. Camera to stake distance is not in the guide.
- Licence: Data Use Policy ([source](https://science.nasa.gov/earth-science/earth-science-data/data-information-policy (the address in the NASA catalogue; it returned 404 today)))
- Overlap and models: None found with the used, seen or reserved sets. Not on the lists of the five models.
- Privacy: Remote park land. No privacy terms seen.
- Size: 44 camera zips, 113.75 GB in all, 0.52 to 2.8 GB or more each; about 300,000 photos.
- Seen in the files: Read the size of all 44 zips, listed 2 of them (7,081 and 7,654 entries) and opened one photo from each. The stake is clear in both, one by day and one at night.
- Not known: Focal length and distance to the stake; exact licence text, because the policy address is dead.
- Why this rank: Clear stake with a known length and open files, but one park, one camera model and no focal length in EXIF.

**90. UrbanScene3D** ([page](https://vcc.tech/UrbanScene3D))
- Places: 16 scenes, real and synthetic
- Cameras: Drone cameras with poses
- Depth: Trimble X7 laser for real scenes (proposer); exact models for synthetic ones. Accuracy: Not recorded: unknown. Convention: Depth or models by scene; not confirmed.
- Licence: Own terms: non-commercial only, must cite, no redistribution of it or of changed versions, no commercial derivatives
- Overlap and models: Already partly inside AerialMetric: use one, not both. Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: 1.43 TB
- Seen in the files: None yet.
- Why this rank: Only if one laser scene is needed beyond AerialMetric.

**91. SEEmear (apple and grape)** ([page](https://zenodo.org/records/17750202))
- Places: 2: one research orchard in southern Brazil (March 2025) and one vineyard area in Sao Paulo state (December 2025)
- Cameras: Two ZED X stereo cameras, 1920x1200, with survey-grade GNSS positions
- Depth: Calibrated stereo; depth must be computed. Accuracy: Not measured. The page claims sub-centimetre resolution, which is not an accuracy. Convention: SVO2 files; depth to be produced
- Licence: CC BY 4.0 (both records)
- Overlap and models: None found. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: Apple 47.8 GB (17750202), grape 37.5 GB (17969390)
- Seen in the files: Scripted download works (first kilobyte of the largest file read on 2026-12-23; apple part 5 files, 47.8 GB). Content not opened.
- Why this rank: Trees and vines at about 1.0-1.5 m with true scale. Two sites and extra work.

**92. Zillow Indoor Dataset (ZInD)** ([page](https://github.com/zillow/zind))
- Places: 1,575 unfurnished homes, 20 US cities, 12 states. Confirmed on the repository page, which also admits rare duplicates.
- Cameras: Off-the-shelf 360 cameras (Ricoh Theta V or Z1 given as examples), tripod height fixed within a home. The sample panorama is only 2048x1024, equirectangular. No EXIF in the sample.
- Depth: No laser and no depth maps. Scale comes from a photographed calibration target through scale_meters_per_coordinate per floor, which is empty for some floors. In the sample home it gives a camera height of 1.435 m and ceilings of 2.24 to 2.62 m, which is plausible. Depth can be rendered only for layout planes (walls, floor, ceiling, openings), as planar z or ray distance. Accuracy is not stated; non-flat ceilings are approximate.
- Licence: ZInD Terms of Use ([source](https://bridgedataoutput.com/zillowterms))
- Overlap and models: Not in any of the five model lists as given in the rules file. No known place overlap with used, seen or reserved sets.
- Privacy: Panoramas with people, photographs of people or a significant outdoor view were removed automatically, per the authors.
- Size: About 40 GB; 67,448 panoramas; 2,737 floor plans; 22,484 room layouts. Smallest subset: one open home in the code repository (sample_tour/000, 32 panoramas of about 0.5 MB each plus zind_data.json).
- Seen in the files: Read the terms page in full, the repository page, and the sample home's zind_data.json (scale 3.550 m per unit on floor_01, 32 panoramas). Read the header of one sample panorama.
- Not known: Scale accuracy, share of floors without scale, and whether sharing trained weights counts as sharing derivative data under section 29.4.3.
- Why this rank: Largest set of real homes with a metric scale for NEED 3, but coarse, layout-only and low resolution. The terms are strict, so read them before applying.

**93. DrivingDojo** ([page](https://huggingface.co/datasets/Yuqi1997/DrivingDojo))
- Places: Number of cities not stated: the paper names Beijing, Shenzhen and Xuzhou and says more than 500 vehicles, May 2022 to May 2024.
- Cameras: One front fisheye camera, 120 degrees horizontal, on Meituan autonomous delivery vehicles. NEW: intrinsics and extrinsics are given per frame. Four clips from different days gave f of 1007 to 1013 px at 1920x1080, principal points that differ per vehicle, and four fisheye coefficients.
- Depth: No depth or LiDAR. Metric scale from camera-to-world poses in metres, from the vehicle's HD-map localisation, set to zero at the first frame. Camera height above the road is not given. Accuracy not stated.
- Licence: apache-2.0 ([source](https://huggingface.co/datasets/Yuqi1997/DrivingDojo))
- Overlap and models: Not in any of the five model lists as given in the rules file. No known place overlap.
- Privacy: Paper: faces and licence plates are detected and blurred in every frame.
- Size: About 1.69 TB in SIX repositories: main 282.6 GB plus Extra1 to Extra5 (283.1, 290.9, 310.0, 290.8, 231.2 GB); 45 archives of about 400 videos each; about 18,000 videos, 1920x1080, 5 fps, mostly about 20 s. Smallest subset: camera_info.tar.gz (0.2 GB) plus one archive of about 33 GB. An ungated 2.5 GB sample of 64 clips exists at jiaweihe/DrivingDojo-mini, without a licence.
- Seen in the files: Listed the ungated mini archive by range request (about 5 MB) and read camera parameter files of four clips. Example: f 1009.34 px, centre (932.1, 520.3), k1 to k4, camera_to_world in metres. No images viewed.
- Not known: Which licence applies, city count, camera height, pose accuracy.
- Why this rank: One camera design on 500+ vehicles, with real per-vehicle calibration and metric poses: better suited to NEED 2 than first described. Depth must be built from motion at 5 fps, and the licence conflict must be settled first.

**94. WildUAV** ([page](https://github.com/hrflr/wuav))
- Places: 4 mapping sequences
- Cameras: Undistorted 5280 x 3956; intrinsics, rotation and position per image
- Depth: Photogrammetry (README). One web snippet said lidar; the README does not. Accuracy: unknown. Convention: Metric depth maps; planar z not confirmed.
- Licence: In WildUAV_License.pdf, not read by me: unknown
- Overlap and models: None found with our sets. Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: Mapping part 175 GB unpacked
- Seen in the files: None yet.
- Why this rank: Ready depth and cameras, but few places and a form.

**95. C3VDv2 (colonoscopy phantoms)** ([page](https://doi.org/10.7281/T1/JC64MK))
- Places: Two colon shapes in segments and full phantoms, one laboratory
- Cameras: One clinical colonoscope (Olympus CF-HQ190L), strong fisheye, intrinsics file, 0.43 px mean reprojection error
- Depth: Known 3D phantom model aligned to each video. Accuracy: No millimetre figure found in the paper. Unknown. Convention: 16-bit TIFF, 0-100 mm mapped to the full range; Z by the first list
- Licence: CC BY 4.0 (the older C3VD is CC BY-NC-SA 4.0)
- Overlap and models: None found. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: About 975 GB by the first list; not shown on the project page. 192 videos (169 with depth), 169,371 frames
- Seen in the files: None yet.
- Why this rank: Extreme fisheye at 0-10 cm. One lens and one place, and far from normal photos. Low priority.

**96. Aria Synthetic Environments (ASE)** ([page](https://www.projectaria.com/datasets/ase/))
- Places: 100,000 generated homes
- Cameras: Virtual Aria glasses fisheye colour camera, one model
- Depth: Exact render. Accuracy: Exact. Convention: 16-bit, millimetres, distance along the pixel's ray (not z)
- Licence: Aria Synthetic Environments Dataset License Agreement (updated April 7, 2023)
- Overlap and models: None with our sets. Models: UniK3D-L trained on it (finder). Others: none found.
- Privacy: unknown
- Size: 100,000 homes. Download size not looked up.
- Seen in the files: None yet.
- Why this rank: Very many homes, but one camera, one of our averaged models already used it, and the licence is strict.

**97. DRENDS** ([page](https://zenodo.org/records/17598453))
- Places: One phantom and pig organs, three light levels; one or two laboratories
- Cameras: Stereo endoscope with calibration data
- Depth: A point cloud per frame; the sensor is not named on the page. Accuracy: unknown. Convention: Point clouds; the authors' code makes depth maps
- Licence: CC BY 4.0
- Overlap and models: None found. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: 117.5 GB; phantom sequences 1.5 GB, ex vivo sequences 3.8 GB
- Seen in the files: None yet.
- Why this rank: Moving tissue at very short range. The source of the depth is unknown, so do not use it before that is settled.

**98. RealOmni-Open (10Kh-RealOmin-OpenData, GenRobot)** ([page](https://huggingface.co/datasets/genrobot2025/10Kh-RealOmin-OpenData))
- Places: Claim only, and the card words it three ways: over 3,000 households, 3,000+ contributors, and 10,000+ household scenarios. No household identifier was found on the card, and the share of homes in the uploaded part is unknown.
- Cameras: One device design (Gen DAS Gripper), fisheye 1600x1296 at 30 fps, 6-axis IMU, left and right gripper. CORRECTION: the card does document a camera_info topic with intrinsics, distortion and camera-to-base transform. But a user reports that it is missing in about 60% of the first 5,000 episodes, is given for 640x480, and that focal length varies between about 247 and 301. That question is unanswered.
- Depth: No depth topic listed on the card. The maker's reading kit does describe stereo and depth topics, but nothing shows they are in this release. Scale comes from the camera-plus-IMU device track, with no accuracy figure.
- Licence: cc-by-sa-4.0 ([source](https://huggingface.co/datasets/genrobot2025/10Kh-RealOmin-OpenData))
- Overlap and models: Not in any of the five model lists as given in the rules file. Same company as EgoDepth-Bench, which is on the known list; shared homes unknown.
- Privacy: No statement on blurring or consent found on the card.
- Size: Card: 95 TB, 13,000+ hours, 5 million+ clips. Hugging Face shows 36.9 TB, although the card says the stage 3 upload is complete. Stage 1: 950 h, 3.45 TB. Stage 2: 653 h, 1.92 TB.
- Seen in the files: Read the public card page, folder listing, reading kit page and discussions 9 and 10. Files are gated, so none was opened.
- Not known: Countries, real household count in the upload, track accuracy, how to scale the intrinsics, whether any file holds depth.
- Why this rank: Most homes seen with one device design. Views are close to the hands, calibration is patchy, and depth would have to be built from motion.

**99. NASA SnowEx time-lapse images (SNEX17_TLI, SNEX20_TLI, SNEX23_TLI)** ([page](https://doi.org/10.5067/WYRNU50R9L5R))
- Places: Rough count of cameras with a pole: about 18 in 2017 (sites with pole labels), up to 29 in 2020 and 15 to 18 in 2023. They sit in only 4 areas: Grand Mesa and Senator Beck (Colorado), Bonanza Creek and Caribou-Poker Creeks (Alaska). Some 2017 and 2020 sites may be the same spot.
- Cameras: Wingscapes TimeLapseCam and TimeLapseCam Pro. EXIF not checked, because the images need a login. A camera of the same make in the HydroShare set below keeps a 3.0 mm focal length in EXIF.
- Depth: No depth map. Pole length in 2020 is 3.05 m, with the camera 3 to 5 m from the pole (Breen et al. 2024). In 2017 the image guide gives 3.049 m and says only some cameras have a pole; the depth guide contradicts itself (3.048 m and 1.52 m). In 2023 poles are 1.52 m, or 1.47 to 1.55 m where measured, mean 1.51 m. Exact distance per camera is not given.
- Licence: "These data are freely, openly, and fully available to use without restrictions, provided that you cite the data" (use constraint in the NASA catalogue; no named licence) ([source](https://cmr.earthdata.nasa.gov/search/collections.umm_json?short_name=SNEX17_TLI))
- Overlap and models: None found with the used, seen or reserved sets. Not on the lists of the five models.
- Privacy: Remote sites. No privacy terms seen.
- Size: About 285 GB: 2017 is 134.9 GB in 35 files, 2020 is 65.2 GB in 29 files, 2023 is 84.6 GB in 18 files. Smallest useful file named here is 582 MB.
- Seen in the files: Read the catalogue records, the 2017 image guide, the 2023 depth guide and the Breen et al. 2024 paper. Images not opened, because they need a NASA Earthdata login. The 2020 guide address returned a web page, not a PDF.
- Not known: Whether EXIF is kept; exact camera to pole distance; which 2017 cameras show a pole beyond the 18 labelled.
- Why this rank: Known pole length and hand-marked pole ends, but only 4 areas and one camera make, so it adds little variety.

**100. Danish Skråfoto oblique photos** ([page](https://github.com/SDFIdk/skraafoto_stac_public))
- Places: The whole of Denmark. 98 is only a cautious stand-in, the number of Danish municipalities, from general knowledge and not from the dataset. Photos are filed by 1 km blocks, so thousands of separate areas are available.
- Cameras: Survey cameras with five views (straight down plus north, south, east, west). The docs show two: Osprey, 122.982 mm, 5775x7725, and UltraCam Osprey M3 nadir, 82 mm, 13470x8669, 5.2 micrometre pixels. Every item gives focal length, pixel size, principal point offset, calibration date, camera centre, angles and rotation matrix in EPSG:25832 with heights. About 0.1 m ground pixel; about 1.5 km flying height in the example.
- Depth: Separate airborne laser flights in the same national coordinates; depth must be projected by the user, so planar z or ray distance can be chosen. Photo position accuracy: about 0.5 m after aerotriangulation, about 5 m for the early release of each block. Laser height accuracy: from a few centimetres to about half a metre depending on surface. The laser scan is renewed over a 5-year cycle, about a fifth of the country each year. A search snippet of the European metadata record gives 8 points per square metre from 2018 on; I could not open that record.
- Licence: CC BY 4.0 (the agency's terms page: 'Anvendelsen af frie geografiske data reguleres af CC BY 4.0 licensen'). The API's own licence field only says 'various'.
- Overlap and models: Denmark is not in our used, seen or reserved sets. Not named in the five model papers.
- Privacy: About 10 cm pixels; no blurring statement or special terms seen.
- Size: unknown (whole country, five flight years)
- Seen in the files: None yet.
- Not known: Whether the free login needs anything beyond an e-mail; the new address of the image host after the platform move on 7 December 2026; file sizes; how the laser tiles are fetched and the flight year per tile.
- Why this rank: Nearly unlimited places with exact cameras, but flown high, so depth range is narrow. Second check: (1) The licence is found: CC BY 4.0. The licence page moved; the address in the API is now a 404 page. (2) Years are confirmed: 2017, 2019, 2021, 2023 and 2025, next in 2027. (3) 'Estimated accuracy' is in pixels, not metres. (4) The data are officially free ('gratis'), but a token from a login is required for both the API and the image files, and the public viewer now also asks for login. (5) The image host in the d

**101. MovingDrone** ([page](https://arxiv.org/abs/2606.25245))
- Places: 21 regions of Berlin, 64 to 1,183 m high
- Cameras: Paths designed in Google Earth Studio
- Depth: Ray cast from the Berlin city mesh. Accuracy: 0.18 m median vertical accuracy for the mesh. Convention: Ray cast; planar z or ray distance not confirmed.
- Licence: unknown
- Overlap and models: OrthoLoC also uses Berlin geodata: possible overlap with a fresh test. Models: None found: 0 hits in the five model papers (checked by me). Not listed is not proof of unseen.
- Privacy: unknown
- Size: 343,114 frames, 194 sequences
- Seen in the files: None yet.
- Why this rank: Only if released, and only if Google terms allow it.

**102. MVTec 3D-AD** ([page](https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad))
- Places: One laboratory likely; ten object types
- Cameras: One industrial 3D sensor, model not named; no camera data mentioned
- Depth: Industrial 3D sensor (structured light by the first list; the page does not say). Accuracy: unknown. Convention: 3D scans; unit not stated on the page
- Licence: CC BY-NC-SA 4.0
- Overlap and models: None found. Models: None of the five by name (full-text search of the five papers).
- Privacy: unknown
- Size: Not stated; over 4,000 scans
- Seen in the files: None yet.
- Why this rank: Food and small parts from one fixed view. Least useful here.

**103. RoboCap-10k** ([page](https://huggingface.co/datasets/groundedsi/RoboCap-10k))
- Places: not stated: 11 countries and 1,168 devices, but no list of sites; a device is not a place
- Cameras: One model of head-worn rig: front stereo pair (86.8 mm apart), eye stereo pair (106.2 mm) and two side cameras, 1920x1080, camera values for every episode, videos already undistorted
- Depth: No depth maps. Stereo video only; depth would have to be computed. Convention: none
- Licence: CC BY 4.0
- Overlap and models: None found.
- Privacy: Faces are blurred; the form asks for a promise not to identify anyone.
- Size: about 127 TB in 412 parts of about 310 GB
- Seen in the files: None: behind a form.
- Why this rank: Work at hand distance in many countries, with calibrated stereo. But one camera model, no measured depth, and even one part is 310 GB.

**104. Egocentric-10K** ([page](https://huggingface.co/datasets/builddotai/Egocentric-10K))
- Places: 85 factories, 2,144 workers
- Cameras: One head-worn camera, 1920x1080, 128 degrees wide, fisheye camera values per worker
- Depth: None: a single camera, no depth and no camera path. Convention: none
- Licence: Apache 2.0
- Overlap and models: None found.
- Privacy: Workers are filmed; no statement on face blurring was checked.
- Size: 16.4 TB by its page
- Seen in the files: None: behind a form.
- Why this rank: No metric depth and no known sizes, so it cannot be used for training on metres. Listed because the lead session asked; not worth the form.

**105. DIML/CVL RGB-D** ([page](https://dimlrgbd.github.io/))
- Places: "more than 200 indoor / outdoor scenes" in Korea
- Cameras: Kinect v2 (indoor), ZED stereo camera (outdoor); 2 camera types
- Depth: Kinect v2 time of flight indoors; outdoors stereo matching converted with calibration, with a confidence map: too coarse for a test
- Licence: own terms: attribution, no commercial use, share under the same licence ([source](https://dimlrgbd.github.io/))
- Overlap and models: Not listed by any of the five models.
- Privacy: people outdoors; no special terms found
- Size: unknown
- Seen in the files: none yet
- Not known: download steps, size
- Why this rank: Many scenes, but coarse outdoor depth; the lead session is still checking it.

## SCREENING ONLY (neither training nor fresh test)
- **[WildRGB-D](https://wildrgbd.github.io/)** (MIT License): about 8,400 objects in about 23,000 phone videos with sensor depth. UniDepthV2 and UniK3D trained on it. Number of places: not published. A maker wrote on GitHub (issue 5, 2024-08-22) "We roughly have over one hundred backgrounds"; a background is a table or room corner, so separate buildings may be well under 100.

## Open eye-level sources with measured depth, one line per camera or rig
**Usable for training today: 24 lines from 16 sets** (15 lines from 11 sets have laser depth). Only 6 of the sets have about 10 places or more. Not counted: 9 blocked lines, 6 table-scene sets from single laboratories, and the 13 fresh test lines, which may not be used for training. Aerial, synthetic, medical and micro sets are left out.

| Set | Camera or rig | Depth from | Places | Group | State |
|---|---|---|---|---|---|
| ARKitScenes | iPad Pro wide camera | iPad laser, Faro scans | 1,661 scenes | training | in use |
| Argoverse 2 | ring of 7 colour cameras on a car | 2 spinning lasers | 6 cities | training | in use |
| OctoSense | stereo colour pair on a car | Ouster OS1-64 | 205 areas over 1 km apart, before the New York exclusion | training | ready |
| ORAD-3D | Hesai Pandora colour camera on a car | spinning laser | about 9 days | training | ready |
| KUCL | Ladybug5, 360 degrees | Velodyne VLP-16 | 2 | training | ready |
| Helvipad | Ricoh Theta V, 360 degrees | Ouster OS1-64 | 1 campus | training | ready |
| M3ED | one stereo colour rig on car and walking robot | Ouster | about 15 | training | ready |
| WildCross | hand-held rig, forward camera | spinning laser map | 2 forests | training | ready |
| BoatScenes | 3 cameras on a boat | RoboSense M1 Plus, VLP-16 | 2 | training | ready |
| RoboSense (SJTU) | pinhole cameras on a street robot | 5 lasers | 22, one district | training | ready; two licence texts conflict |
| RoboSense (SJTU) | fisheye cameras on the same robot | 5 lasers | the same 22 | training | ready; two licence texts conflict |
| ACME | RealSense D435i on a robot | Velodyne VLP-16 | 3 | training | ready; rough calibration |
| ACME | ZED 2 on a robot | Velodyne VLP-16 | 2 | training | ready; rough calibration |
| ACME | ZED 2i on a robot | RoboSense 16-beam | 1 | training | ready; rough calibration |
| ACME | Ricoh Theta Z1 on the same robot | RoboSense 16-beam | the same 1 | training | ready; rough calibration |
| HOI4D | Kinect v2, head-worn | time of flight | 282 room ids in the public list, both cameras | training | blocked: scripts refused, browser only |
| HOI4D | RealSense D455, head-worn | active stereo | of the 282 | training | blocked: scripts refused, browser only |
| EventKitchen | RealSense D435i on a helmet | active stereo | 13 kitchens, both cameras | training | ready |
| EventKitchen | RealSense D455 on a helmet | active stereo | of the 13 | training | ready |
| LingBot-Depth, real part | Orbbec 335 and 335L | stereo matching on infrared | about 59 in all (my inference) | training | ready; two licence texts conflict |
| LingBot-Depth, real part | RealSense D415 | stereo matching on infrared | of the 59 | training | ready; two licence texts conflict |
| LingBot-Depth, real part | RealSense D435 | stereo matching on infrared | of the 59 | training | ready; two licence texts conflict |
| LingBot-Depth, real part | RealSense D455 | stereo matching on infrared | of the 59 | training | ready; two licence texts conflict |
| Princeton365 | ZED X stereo | calibrated stereo | unknown | training | ready; depth accuracy unknown |
| Robot@Home2 | RGB-D cameras on a home robot | consumer depth sensor | a few homes | training | ready |
| SEEmear | ZED X stereo in orchards | calibrated stereo, to be computed | 2 | training | ready; extra work |
| THAB | Ladybug5+ on a car | Ouster OS2-128 | 2 | training | blocked: unit not confirmed |
| GND | ZED 2 on a campus robot | VLP-16 or OS1-32 | 9 campuses | training | blocked: no calibration file |
| EgoWalk | ZED X on the chest | stereo software | unknown | training | blocked: size not confirmed |
| DROID | ZED 2 on tripods | learned stereo on a calibrated pair | 52 buildings | training | blocked: owner to settle the licence |
| DROID | ZED Mini on the wrist | learned stereo on a calibrated pair | of the 52 | training | blocked: owner to settle the licence |
| DIML | Kinect v2 indoors | time of flight | over 200 with outdoors | training | blocked: download steps unknown |
| DIML | ZED outdoors | stereo matching | of the 200 | training | blocked: download steps unknown |
| GraspClutter6D | D415, D435, Azure Kinect, Zivid (4 cameras) | 3 kinds of sensor | 1 laboratory | training | table scenes, 1 place |
| BIDCD | RealSense D415 | fused active stereo | 1 laboratory | training | table scenes, 1 place |
| PACE | RealSense D415 | active stereo, scanned objects | 10 set-ups | training | table scenes |
| HO-Cap | RealSense and HoloLens (2 cameras) | active stereo, time of flight | 1 laboratory | training | table scenes, 1 place |
| HILO | Azure Kinect | time of flight | 1 laboratory | training | table scenes, 1 place |
| HomebrewedDB | PrimeSense Carmine and Kinect v2 (2 cameras) | structured light, time of flight | 1 laboratory | training | table scenes, 1 place |
| MAN TruckScenes | 4 wide cameras on a truck | 6 lasers | 330 (78 not motorway) | fresh test | open |
| Wanderland | 2 fisheyes on a hand-held scanner | Livox Mid-360 | 106 60-minute groups downloaded | fresh test | open |
| Ropedia Xperience 2 | 1 pinhole and 2 fisheyes on a hand-held scanner | hand-held laser | see its own table | fresh test | open |
| New England scans | Leica BLK360, 360 degrees | the same scanner | 58 plots | fresh test | open |
| GrandTour | fisheye and wide cameras on a legged robot | Hesai XT-32, Livox | 12 | fresh test | open |
| MCD | RealSense D435i and D455 | Ouster, Livox | 3 | fresh test | open |
| WildDepth | 4 rigs with zoom cameras | Livox | 3 | fresh test | open |
| MuSoHu | ZED 2 and a 360 camera on a helmet | Velodyne VLP-16 | 12 | fresh test | open |
| InSpaceType | ZED 2i | stereo software | 88 | fresh test | open |
| EgoDepth-Bench | 6 fisheyes, head-worn | learned stereo on infrared | 37 | fresh test | open |
| MUSeg | Azure Kinect in mines | time of flight | 6 | fresh test | open |
| RPX | RealSense D435 | active stereo | 20 | fresh test | open |
| Pumpire-6k | RealSense D435 | tape measure, one distance each | 100 set-ups, few sites | fresh test | open |

## Metric 3D boxes with class names for whole rooms
Asked by the lead; checked by two agents on 2026-12-23. **No open set gives new real rooms in many places with named metric boxes.** The large open ones are already used or seen. SUN RGB-D's labels are small and need no form, but no licence is written anywhere, so whether they may be passed on is unknown. One warning about SUN RGB-D: about 299 views were shot with two cameras within seconds of each other, and 135 more are close repeats with a third, so they are not separate samples.

| Set | Licence | Access | Rooms and places | Boxes | Classes | For us |
|---|---|---|---|---|---|---|
| SUN RGB-D | none stated anywhere; only a request to cite four papers | open, no login; labels alone: 3D boxes 9.9 MB, room layouts about 4 MB | 10,335 photos, one layout each. Total places unknown; its reused parts have at most 746 rooms or scenes, and the 207 SUN3D folders lie in probably 41 buildings or fewer | 58,657 on the web page, 64,595 in the paper | about 800 names, 19 in the benchmark | already seen as test, and holds NYUv2 photos |
| ARKitScenes | custom Apple text | open, about 65 MB of labels | 1,661 scenes in 5,047 captures; homes unknown | 51,000 to 56,000 | 17 | already in our training |
| Hypersim | CC BY-SA 3.0 | open | 461 synthetic scenes | about 54,000 | 40 | already in our training |
| CA-1M | CC BY-NC-ND 4.0 | open, one file per capture with photos | over 1,000 rooms, the same captures as ARKitScenes | about 440,000 | free-text names since 2025, no fixed list | no new places; no-derivatives licence |
| Omni3D | CC BY-NC 4.0 | open, one 4.4 GB label file | no new places: SUN RGB-D, ARKitScenes, Hypersim, KITTI, nuScenes, Objectron | over 3 million, counted once per photo | 98 | mix of used and seen sets |
| SceneNN | no named licence ("free for educational and research use") | open, labels 7.7 MB | 95 listed scenes on 2 campuses | 7 to 63 per scene | 40 | new, but only 2 campuses |
| Replica | own research terms | open script, using it accepts the terms | 35 rooms, at most 13 different spaces | about 1,500 (estimate) | 88 | real scans, too few places |
| SpatialLM Dataset | CC BY-NC 4.0 | open, labels 195 MB | 54,778 synthetic rooms in 12,328 homes | 412,932 | 59 | no photos: size statistics only |
| S3DIS | unknown | point clouds open, no box file | about 270 rooms in 3 buildings | 6,005 objects | 13 | too few places |
| 3RScan | behind the form, not read | form | 478 indoor places | about 48,000 over repeat scans | 534 | needs the owner |
| MultiScan | CC BY-NC 4.0 | login and form, approved automatically | 117 scenes | 10,957 | 20 | needs the owner |
| ScanNet; ScanNet++ | own research terms | signed forms | 707 spaces; 1,006 scenes | 36,213; 111,000 | 18; about 3,400 | needs the owner |
| Matterport3D; HM3D | Matterport academic agreement | signed form; login and request | 90 buildings; 216 spaces | 50,811; 142,646 | 40; 40 | needs the owner |
| 3D-FRONT; Structured3D | own research terms | signed e-mail; form | 18,968 and 21,835 synthetic rooms | not stated | not stated; none | needs the owner; synthetic |

## Facts about sets already in use (found while working with their own files)
**DDAD, validation part** (2026-12-25, experiment X20; files in `experiments/X20_ddad_second_truth/`):
- **50 scenes, but only 23 drive groups** (scenes at most 60 s apart). Four pairs of scenes overlap in time and hold the same photos: 000151+000172, 000152+000168, 000165+000185, 000170+000180. Use drive groups as places (`scene_drives.json`, `ddad_val_scene_map.csv`).
- **One of our 1,000 photos is in twice:** val/000148/CAMERA_05 = val/001879/CAMERA_05. Its depth is practically the same in both.
- **Times:** the "timestamp" fields of 36 scenes are wrong (year 2464, one digit too many). Use the photo file names.
- **Calibration files are not fixed mounts:** they contain the car's movement between laser and photo, 10 to 20 cm from scene to scene (`DS_I1_RESULT.md`). For laser-to-photo work use the poses in the scene files.
- Single files can be read from the makers' 275 GB archive without fetching it whole (`fetch.py`).

**Redwood Indoor LiDAR-RGBD** (row 41): Google Drive refused all 35 files on 2026-12-24 ("quota exceeded") and let the bedroom through on 2026-12-25 at 03:00 EST (4.46 GB). The first step of X21 ran on that room: `experiments/X21_nyu_sensor_type/RESULT.md`. In the bedroom, 99% of the used depth is nearer than 2.9 m. The other four rooms are not fetched.

## NEEDS THE OWNER
| Dataset | Group | Page | What must be accepted or filled in | What it gives |
|---|---|---|---|---|
| Realsee3D (real part only) | fresh test | https://dataset.realsee.ai/ | Fill in and sign Exhibit A of the agreement (full name, e-mail, institution, industry, intended use, country, signature, date) and e-mail it to developer@realsee.com with subject [Realsee3D Dataset Application]. Terms to accept: non-commercial only; models trained on it carry the same limits; agreement or link goes with anything published; no attempt to find addresses or owners; you indemnify Realsee; Hong Kong law; access can be revoked. | 1,000 real residential scenes, 9,483 rooms. The agreement calls them new homes and showrooms, so some may be show homes. Not stated that every one is a differen |
| Zenseact Open Dataset (ZOD), Frames | fresh test | https://zod.zenseact.com/download/ | Send the access e-mail described on https://zod.zenseact.com/download/ (name, affiliation, intended use, Dropbox e-mail). The other route, Academic Torrents, has an "I accept the terms" box. | Hundreds of separate places in 14 European countries with long-range laser. We would take about 1,000 frames. |
| SYNS (Southampton-York Natural Scenes) | fresh test | https://syns.soton.ac.uk/ | Register at https://syns.soton.ac.uk/wp-login.php?action=register (there is a robot check) and accept the "Terms of Website Use" (credit line "(c) October 2016 SYNS Dataset"). | 56 random places with millimetre laser depth, 6.1 GB. Files wanted: "Stereo LiDar 688x1032": Depth Maps, Motion Masks, Stereo Images. |
| OpenHeritage3D | fresh test | https://openheritage3d.org/data | Fill in the form per request at https://openheritage3d.org/data (name, organisation, e-mail) and tick "I agree to the data license terms". Licence differs per site. | 87 sites with both a ground laser scan and ground photos, 67 of them without a "no derivatives" clause. |
| TruckDrive (Torc Robotics) | fresh test | https://huggingface.co/datasets/Torc-Robotics/TruckDrive | Sign in at https://huggingface.co/datasets/Torc-Robotics/TruckDrive and accept "TruckDrive Dataset NONCOMMERCIAL License Agreement", Version 1.0. Read first what it says about trained models, indemnity and destroying copies. | Highway and city driving in 8 US states; a single scene can be fetched alone. |
| LIVE Color+3D Database, Release 2 | fresh test | https://live.ece.utexas.edu/research/3dnss/live_color_plus_3d.html | Fill in the Google form for each release, linked from http://live.ece.utexas.edu/research/3dnss/live_color_plus_3d.html; a link and password follow. | 98 stereo pairs with RIEGL laser depth; number of places not stated. |
| Vienna Kappazunder mobile mapping 2020 | fresh test | https://www.data.gv.at/katalog/datasets/9586a616-48e4-46c8-b418-1432f2515407 | For the full city: enter an e-mail address in the city's "Mobile Mapping Download" tool, confirm it and accept the conditions (CC BY 4.0). Start: https://www.wien.gv.at/stadtplanung/mobile-mapping-daten-beziehen | Any streets we choose, with panoramas and survey laser. |
| EgoAtlas (FPV Labs) | training | https://huggingface.co/datasets/fpvlabs/ego-atlas | Request access at https://huggingface.co/datasets/fpvlabs/ego-atlas; each request is reviewed by the owner of the set. Licence CC BY 4.0. | 118 working sites in 22 cities; no site holds more than 4.8% of the hours. Card: 6 countries (India 449 h, China 256 h, Nepal 209 h, Japan 31 h, Indonesia 30 h, Ghana 26 |
| OverMaps-1K | training | https://huggingface.co/datasets/OverTheReality/OverMaps_1k | Sign in at https://huggingface.co/datasets/OverTheReality/OverMaps_1k and agree to share contact information. Licence CC BY-NC 4.0 (non-commercial). | '1,000 distinct real-world scenes' on the card, picked from a private pool of 155,000. No map or country list is public for the 1,000, so separation between scenes is not |
| SpatialArena, own captured scenes only | fresh test | https://huggingface.co/datasets/mvp-lab/SpatialArena-Dataset | Log in to https://huggingface.co/datasets/mvp-lab/SpatialArena-Dataset and agree to share contact information. Allow only the spatialarena folders. | About 14 usable sites in London, Cambridge, Edinburgh and York; 18.4 GB for the single-photo part. |
| ROVR Open Dataset | fresh test | https://github.com/rovr-network/ROVR-Open-Dataset | Sign, scan and e-mail the "ROVR Open Dataset Agreement". It needs a Responsible Party who is permanent staff of an institution. Ask which licence applies. Page: https://github.com/rovr-network/ROVR-Open-Dataset | Up to about 1,363 clips on three continents. |
| Dense MPO - Multi-modal Panoramic 3D Outdoor Dataset (Kyushu University, Kurazume Lab) | fresh test | https://robotics.ait.kyushu-u.ac.jp/en/archives/research/db | Written approval from the principal investigator at Kyushu University, page https://robotics.ait.kyushu-u.ac.jp/en/archives/research/db. Ask whether cutting ordinary views out of the panoramas is allowed, because changes to the data are restricted. | 6 categories x 7 sets; the page says each set is a different place, with 12 to 18 scans taken 10 to 100 m apart. The public maps confirm separate positions, but some are |
| OutcropDepth | fresh test | https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/UY2DLQ | Open the page in a normal browser and see whether the files download freely or need a guest book; the site refuses automated requests. | 23 outcrop sites in Italy, Croatia, Malta, Oman and Qatar, from the description in the DataCite record. No site list could be read, so how far apart the sites are and how |
| HOI4D | training | https://hoi4d.github.io | No form and no account: in a browser, open the page and download three items (RGB Video, Depth Video, Camera Parameters), 140 GB in all, then copy them to the cluster. A Baidu copy exists too but needs a Baidu account. | 282 room ids with colour and depth at hand distance. |
| RoboCap-10k | training | https://huggingface.co/datasets/groundedsi/RoboCap-10k | Hugging Face login, then a request approved by hand in 2 to 3 working days. The form asks for full name, work e-mail, affiliation, planned use, research or product area, and a tick box: "I will not attempt to re-identify any person in the dataset". | Calibrated stereo video of hand work from 1,168 devices in 11 countries. No depth maps. |
| NASA G-LiHT | fresh test | https://glihtdata.gsfc.nasa.gov/files/G-LiHT/ | Ask the G-LiHT team whether raw calibrated Phase One photos can be shared, and under what terms. | About 1,600 campaign folders |
| NASA SnowEx time-lapse images (SNEX17_TLI, SNEX20_TLI, SNEX23_TLI) | training | https://urs.earthdata.nasa.gov/users/new | Create a free NASA Earthdata login (name, e-mail, country, affiliation). Low value: only 4 areas. | About 60 fixed cameras with a snow pole of known length, in only 4 areas. |
| Egocentric-10K | training | https://huggingface.co/datasets/builddotai/Egocentric-10K | Hugging Face login and a form that is approved automatically: first name, last name, affiliation, e-mail, phone number, country. | Video from 85 factories without depth. Not recommended. |
| Insta360 IMU metric-scale surveys | training | https://huggingface.co/datasets/OverTheReality/insta360-imu-metric-scale-surveys | Log in to https://huggingface.co/datasets/OverTheReality/insta360-imu-metric-scale-surveys and agree to share contact information. Licence CC BY-NC 4.0. | 9 sites, 6 to 7 GB. |
| PanoHK360 | training | https://huggingface.co/datasets/adadai3132/PanoHK360 | Log in to https://huggingface.co/datasets/adadai3132/PanoHK360 and agree to share contact information. | 360-degree streets of Hong Kong, CC BY 4.0. |
| KITScenes Multimodal (without Karlsruhe) | training | https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal | Sign in at https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal and accept CC BY-NC 4.0 and the KITScenes terms. | Drives in Frankfurt and Sindelfingen. |
| OSDaR23 (rail) | fresh test | https://data.fid-move.de/dataset/osdar23 | Nothing yet: read the licence at https://data.fid-move.de/dataset/osdar23 when the page is up. | Up to 45 spots on the Hamburg rail network. |
| WideDepth benchmark (indoor, many lenses) | fresh test | https://huggingface.co/datasets/IlyaInd/WideDepth | Nothing to accept; the authors must state a licence before any use. Page: https://huggingface.co/datasets/IlyaInd/WideDepth | The same views through five lens angles with laser depth. |
| InLoc with WUSTL indoor scans | fresh test | http://www.ok.sc.e.titech.ac.jp/INLOC/ | Read and agree to the licence text in the InLoc repo README before download. | 2 buildings, 5 floors |
| SkyLume | fresh test | https://huggingface.co/datasets/vavaw/SkyLume | Fill the Hugging Face form: full name, institution, contact e-mail, country, intended use, project title, research purpose. Tick non-commercial use, no redistribution, and citation. An institution e-mail is preferred. | 10 urban regions. City not found in the paper; probably campus and nearby districts in China. Each place is flown at three times of day. |
| RoboCap LiDAR-100 | fresh test | https://huggingface.co/datasets/BitRobot/RoboCap-LiDAR-100 | On Hugging Face give name, affiliation and intended use, and tick agreement to four terms: non-commercial research only; do not try to identify people or places; do not pass on raw data; delete on request. | 5 sites in Southeast Asia (3 restaurant kitchens, 1 car repair shop, 1 car detailing shop), 19 scenes, 132 sessions |
| LayeredFlow (real benchmark) | fresh test | https://layeredflow.cs.princeton.edu | Ask the authors for the data licence and the camera calibration. The test labels are held back; do not try to obtain them. | 185 scenes: 155 indoor, 30 outdoor, 360 objects (paper) |
| ARKitTrack | fresh test | https://github.com/lawrence-cj/ARKitTrack | A Baidu Netdisk account would probably be needed, and the authors should confirm the data licence. | 300 videos indoors and outdoors (zoo, market, office, street, square, corridor). Number of separate places not given. |
| TERN Dronescape | fresh test | https://portal.tern.org.au/metadata/TERN/6f06238f-8fbf-4306-8131-3b74729e1fc4 | Ask TERN data support (address on their page) to release the level0_raw P1 photos. | 244 plots with photo mosaic and lidar on the same date (proposer); 306 plot folders. Australia. |
| REAL3EXT | fresh test | http://lttm.dei.unipd.it/paper_data/real3ext/ | Ask the authors for a licence. | 10 lab scenes |
| Fengtai Wanda Plaza indoor localisation set | fresh test | http://vision.ia.ac.cn/Faculty/wgao/data_code/data_indoor_localizaiton/data_indoor_localization.htm | Ask the authors for permission and phone intrinsics. | 1 shopping mall |
| HABI-12K | training | https://huggingface.co/datasets/Inception3D/HABI-12K | Sign in to Hugging Face, accept the gate and CC BY-NC 4.0 (non-commercial). | 12,081 synthetic scenes; 57.2% commercial or public spaces |
| UAVFF3D | training | https://github.com/yanxian-ll/UAVFF3D | Download is on Baidu Netdisk (code is in the README). Probably needs a Baidu account: owner to decide. | 107 real scenes and 291 synthetic scenes. 3 real areas have lidar (27 sub-scenes). China. |
| Objectron | training | https://github.com/google-research-datasets/Objectron | Accept the Computational Use of Data Agreement v1.0: computational use only; keep credits and pass on the same terms if sharing the data. There is no form or button. | 10 countries on five continents by the first list; number of places unknown |
| BEDLAM2 depth | training | https://huggingface.co/datasets/Intelligent-Systems/BEDLAM2-depth | Register at bedlam2.is.tuebingen.mpg.de with a valid e-mail, accept the BEDLAM2 non-commercial licence, then accept the gate on Hugging Face. Terms: no redistribution and no commercial model training. | 15 3D environments (9 indoor) plus 94 sky photos used as backdrops |
| smapshot | training | https://smapshot.heig-vd.ch | none now (licence must be read for each photo) | 64 collections. 404,550 images, 359,501 with checked poses, 94,765 from 1990 on (proposer). |
| HOT3D | training | https://huggingface.co/datasets/bop-benchmark/hot3d | Accept the HOT3D Dataset License Agreement (read it at projectaria.com/datasets/hot3d/license). | One laboratory (stated), with furniture and decoration changed; 19 people, 33 objects by the first list |
| UrbanScene3D | training | https://vcc.tech/UrbanScene3D | Agree to the five terms on the page. | 16 scenes, real and synthetic |
| Zillow Indoor Dataset (ZInD) | training | https://github.com/zillow/zind | Account on Zillow's Bridge Platform, an application, proof of academic status with an institution address, and a manual decision. Terms: 'ZInD Terms of Use'. Page: https://github.com/zillow/zind | 1,575 unfurnished homes, 20 US cities, 12 states. Confirmed on the repository page, which also admits rare duplicates. |
| DrivingDojo | training | https://huggingface.co/datasets/Yuqi1997/DrivingDojo | Accept the gate at https://huggingface.co/datasets/Yuqi1997/DrivingDojo. Settle first which licence applies: the pages conflict. | Number of cities not stated: the paper names Beijing, Shenzhen and Xuzhou and says more than 500 vehicles, May 2022 to May 2024. |
| WildUAV | training | https://github.com/hrflr/wuav | Read WildUAV_License.pdf and fill the Microsoft form. | 4 mapping sequences |
| Aria Synthetic Environments (ASE) | training | https://www.projectaria.com/datasets/ase/ | Read and accept the agreement on the site (using the data also counts as acceptance). Terms: listed non-commercial research fields only, no sharing of the data or of works derived from it, indemnity, delete derived works if it ends. This could block releasing a model trained on it. | 100,000 generated homes |
| RealOmni-Open (10Kh-RealOmin-OpenData, GenRobot) | training | https://huggingface.co/datasets/genrobot2025/10Kh-RealOmin-OpenData | Accept the gate at https://huggingface.co/datasets/genrobot2025/10Kh-RealOmin-OpenData. Licence CC BY-SA 4.0. | Claim only, and the card words it three ways: over 3,000 households, 3,000+ contributors, and 10,000+ household scenarios. No household identifier was found on the card, |
| Danish Skråfoto oblique photos | training | https://github.com/SDFIdk/skraafoto_stac_public | Create a free account token at the Danish data agency and confirm the licence. | All of Denmark: thousands of places |
| MVTec 3D-AD | training | https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad | Fill in the web form on the download page and accept non-commercial, share-alike use. | One laboratory likely; ten object types |
| DIML/CVL RGB-D | training | https://dimlrgbd.github.io/ | Nothing known yet: download steps not found on the page. | "more than 200 indoor / outdoor scenes" in Korea |

## REJECTED
| Dataset | Reason |
|---|---|
| [GOOSE and GOOSE-Ex](https://goose-dataset.de/docs/setup/) | REJECT for training while GOOSELoc is kept for testing. If GOOSELoc is dropped, this becomes a good training set. |
| [Spheriverse (added; missed by the list)](https://feit-feiteng.github.io/Spheriverse/) | REJECT for now: no download and no licence yet. If released, it could be a strong 360 degree fresh test. Watch it and keep it out of training. |
| [CroCoDL](https://huggingface.co/CroCoDL) | REJECT: no licence, 10 cm position error, Zurich risk. A pity, because it has phone photos with laser depth. |
| [HoliCity (added; own find)](https://holicity.io) | REJECT: depth is not measured and the image rights are weak. |
| [aiMotive (added; own find)](https://github.com/aimotive/aimotive_dataset) | REJECT: one of our averaged models has already learned from it, and the official download is off. |
| [Tanks and Temples](https://www.tanksandtemples.org/license/) | REJECT: only 7 places, conflicting licence, estimated cameras. |
| [Hilti-Trimble SLAM Challenge 2026](https://huggingface.co/datasets/Hilti-Research/hilti-trimble-slam-challenge-2026) | REJECT: no depth. |
| [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/) | REJECT: not fresh, same city as KITTI. |
| [LaMAR and LaMAria](https://lamar.ethz.ch/) | REJECT: Zurich overlap and no clear data licence. |
| [Hilti-Oxford SLAM Challenge 2022 and Newer College](https://arxiv.org/abs/2602.18164) | REJECT: must not touch places of a reserved set. |
| [NVIDIA PhysicalAI-Autonomous-Vehicles](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles) | It would be the best set by places, but the licence does not allow our use. |
| [GO (Great Outdoors)](https://www.unmannedlab.org/the-great-outdoors-dataset/) | Little: one site and no licence. |
| [Ford Multi-AV Seasonal Dataset](https://registry.opendata.aws/ford-multi-av-seasonal/) | Little new: one route in a city we already have. |
| [Make3D](http://make3d.cs.cornell.edu/data.html) | The authors say depth and photo "cannot be completely aligned"; laser depth is only 55 x 305 points, stored in spherical coordinates, and no calibrated intrinsics are given. |
| [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) | CC BY 4.0, about 5,000 dishes with RealSense depth, but one fixed overhead camera at one distance: it would teach a constant offset, the failure already seen in Block D. |
| [Astrobee ISS Free-Flyer Datasets](https://astrobee-iss-dataset.github.io/) | Photos, motion data and poses from the space station, but no depth maps found in the release; four modules only. |
| [ORFD (Off-Road Freespace Detection)](https://github.com/chaytonmin/Off-Road-Freespace-Detection) | Set aside, too little for its size or terms: About 30 off-road sequences in China; ORAD-3D is the larger set of the same kind. |
| [WildScenes (CSIRO)](https://csiro-robotics.github.io/WildScenes/) | Set aside, too little for its size or terms: 2 forests only. |
| [CADC (Canadian Adverse Driving Conditions)](http://cadcd.uwaterloo.ca/) | Set aside, too little for its size or terms: Downloading means accepting its terms; one Canadian region of 75 scenes adds little. |
| [CitrusFarm](https://ucr-robotics.github.io/Citrus-Farm-Dataset/) | Set aside, too little for its size or terms: 3 fields on one farm in 1.3 TB. |
| [EnvoDat](https://huggingface.co/datasets/Linpen/EnvoDat) | Set aside, too little for its size or terms: 13 places near one town; the open copy has no laser data. |
| [DurLAR](https://huggingface.co/datasets/l1997i/DurLAR) | Set aside, too little for its size or terms: One town; gated terms with a named researcher. |
| [STONE (off-road, South Korea)](https://konyul.github.io/STONE-dataset/) | Set aside, too little for its size or terms: No licence given by the authors. |
| [ForEnt (Unitree Go2 in a wood)](https://zenodo.org/records/18824718) | Set aside, too little for its size or terms: One wood; also on Southampton Common, inside the SYNS area, so it would touch a fresh test place. |
| [Robs4Crops recordings](https://zenodo.org/records/14266691) | Set aside, too little for its size or terms: 2 farms. |
| [Chilean Underground Mine Dataset](http://dataset.amtc.cl) | Set aside, too little for its size or terms: One mine, licence unknown. |
| [SubT-MRS (added; missed by the list)](https://superodometry.com/datasets) | Set aside, too little for its size or terms: No licence found. |
| [RTK-SLAM dataset (Stuttgart)](https://huggingface.co/datasets/Willyzw/rtk-slam-dataset) | Set aside, too little for its size or terms: 2 places. |
| [CAVERS (natural cave)](https://zenodo.org/records/19367714) | Set aside, too little for its size or terms: 1 cave. |
| [ROVER (gardens and parks, all seasons)](https://huggingface.co/datasets/iis-esslingen/ROVER) | Set aside, too little for its size or terms: 5 places in 945 GB. |
| [Valeo Near-Field](https://zenodo.org/records/23506696) | Set aside, too little for its size or terms: Conflicting licence; one parked car. |
| [AevaScenes](https://scenes.aeva.com) | Set aside, too little for its size or terms: Bay Area again, licence unread, page script-only. |
| [Hilti SLAM Challenge 2023 and 2021](https://huggingface.co/datasets/Hilti-Research/hilti-slam-challenge-2023) | Set aside, too little for its size or terms: About 10 places in 568 GB. |
| [Construction-Site Traversability](https://huggingface.co/datasets/Voxel51/Construction-Site-Traversability) | Set aside, too little for its size or terms: 2 building sites. |
| [M2DGR](https://github.com/SJTU-ViSYS/M2DGR) | Set aside, too little for its size or terms: 1 campus. |
| [ByteCameraDepth](https://huggingface.co/datasets/ByteDance-Seed/ByteCameraDepth) | Rejected: only 7 places, no true depth, and nearly 3 TB must be fetched to open the archive. Could later help to copy sensor noise. |
| [InStereo2K](https://github.com/YuhuaXu/StereoDataset) | Rejected: with no focal length or baseline there is no metric depth. Move to training if the authors send these numbers. |
| [ScaleMaster](https://scalemaster-dataset.github.io/) | Rejected: its scale is not free of a depth network, 18 of 25 sequences have only a path, and no licence is given. |
| [SCALE3D](https://ex2333.github.io/scale3d/) | Rejected for now: no data yet and no promise of photos. Look again when it is released. |
| [ScanNet++, ScanNet, Matterport3D, HM3D, Taskonomy, Structured3D](https://arxiv.org/pdf/2308.11417) | Rejected as test sets because the models have trained on them. As training data they add little that is new. |
| [CA-1M and SceneFun3D](https://github.com/apple/ARKitScenes) | Rejected: same rooms as ARKitScenes, so it is neither fresh nor new. |
| LLScenes | Rejected: the places are not new and I could not find its own page. |
| [WHU-Forest](https://doi.org/10.57760/sciencedb.01auk) | REJECT for now: 45 good laser places, but the six listed folders hold clouds, tree tables, tree photos and videos; no posed photos are described. |
| [DublinCity 2015 (aerial laser + photos)](https://v-sense.scss.tcd.ie/DublinCity/) | REJECT for now: the project page did not answer and the NYU archive was in maintenance. One city only. |
| [Oxford Osprey](https://dynamic.robots.ox.ac.uk/datasets/oxford-osprey/) | REJECT: no licence and only 3 structures. Good fisheye drone data if a licence is given. |
| [TerraSky3D](https://huggingface.co/datasets/mattia-durso/TerraSky3D) | REJECT: scale is not metric. Could help shape-only training. |
| [WRIVA / ULTRRA public data](https://ieee-dataport.org/open-access/wriva-public-data) | REJECT: no depth truth. Good camera variety only. |
| [ACC-NVS1](https://arxiv.org/abs/2503.18711) | REJECT: city overlap and no download link found. |
| [SkyReg](https://parthpk.github.io/skyreg-webpage) | REJECT: overlap with training, rendered images, Google and Bing terms. |
| [DepthTrack](https://doi.org/10.5281/zenodo.5792146) | Rejected: it fails the known-camera rule. It could return only if the authors supply the intrinsics, because factory D415 values are nominal. |
| [TRISTAR (RGB, thermal, depth of people)](https://zenodo.org/records/7996570) | Rejected for now: no known camera, sensor or unit on any page read. It is one of few open sets of real people, so it is worth one question to the authors. |
| [Google dual-pixels dataset](https://github.com/google-research/google-research/tree/master/dual_pixels) | Rejected: the depth has no true scale and no camera data is described. |
| [UnrealBokeh](https://huggingface.co/datasets/itsmag11/UnrealBokeh) | Rejected: 2 places. Could serve as a small check of focal-length and blur effects. |
| [BotanicGarden](https://github.com/robot-pesg/BotanicGarden) | Rejected: one place and no licence. Truth quality is very good, though. |
| [CODa](https://amrl.cs.utexas.edu/coda/) | Rejected: one campus. |
| [OmniRooms](https://huggingface.co/datasets/Insta360-Research/OmniRooms) | Rejected: 16 scenes and likely Hypersim overlap. |
| [US Malls public sample (not in the list)](https://huggingface.co/datasets/collectivememory/us-malls-public) | Rejected: depth is a model's guess. Listed so nobody picks it up by mistake. |
| [BIMAGE datasets (FHNW, Basel city centre and forest)](https://www.fhnw.ch/habg/bimage-datasets) | Cannot be downloaded today: both known share links return 404 and I found no mirror. It would also need our own trajectory solution. Reconsider only if the authors restore the link. |
| [New Jersey, Silas Little, Fort Stewart and Eglin BLK360 scan archives (WFSI Data Portal)](https://portal.wfsi-data.org/view/doi:10.60594/W4BS3X) | Fails rule 1: 'images with colour only on points do NOT count'. There are no photos. In the scan I sampled, 63% of the cells are empty, with colour 0 0 0 wherever the laser did not return, so sky, gaps and thin branches are missing. |
| [MIN3D (Walim tunnels and Wroclaw university)](https://github.com/3DOM-FBK/MIN3D) | Set aside, too little value: Rare dark tunnels with a 5 mm reference scan and in no model list, but only two places, low-resolution cameras and heavy registration work, and only if the server returns. Low priority. |
| [ER-COAST: Embry-Riddle Coastline Dataset](https://data.mendeley.com/datasets/dydg3rkyc9/1) | Set aside, too little value: A rare place type (water, boats, dusk and night) with real LiDAR. Not a fresh test: few places, calibration not verified, and no file could be opened. Low priority because of size and access. |
| [InspecSafe-V1 (TetraBOT industrial inspection robots, 2026)](https://huggingface.co/datasets/Tetrabot2026/InspecSafe-V1) | Fails the basic rule: photos have neither known intrinsics nor calibration to the depth sensors, and the lens zoom changes over a factor of about 24. |
| [HAInich forest dataset (fisheye cameras with LiDAR)](https://zenodo.org/records/6891131) | The public archive is incomplete and will not open normally, the images are strongly magenta, and it offers only 2 plots for 215 GB. |
| [AGH VisualDepth](https://agh.rodbuk.pl/dataset.xhtml?persistentId=doi:10.58032/AGH/TOGSQD) | The images are mono8 greyscale, so it fails the RGB requirement, and it has only 2 rooms. The depth is excellent, so it could still serve as a small greyscale stress test, reported apart from the colour sets. |
| [BIMAGE backpack mobile mapping datasets (FHNW)](https://www.fhnw.ch/de/architektur-bau-geomatik/forschung-dienstleistungen/forschung/projekte/bimage-datasets) | Cannot be downloaded today: the project page's only download link is dead. Two places would not justify chasing it first. Reopen if the authors restore the link. |
| [SCATTER ancient oaks: laser scans plus 360-degree video](https://zenodo.org/records/11658042) | Does not meet the rule that depth must be registered to the images. A usable reference would need our own reconstruction and alignment of moving foliage to a scan possibly taken at another time, so the error would be ours. Reopen only if a trial on one tree ... |
| [HIndoor-8K](https://huggingface.co/datasets/ushah/HIndoor-8K) | Set aside, too little value: The only ready-made set here with real indoor panoramas and registered LiDAR depth. Very small, and it must not be used until the authors give a licence. |
| [Amsterdam Open Panorama](https://api.data.amsterdam.nl/panorama/panoramas/) | Set aside, too little value: Matches the NEED 3 street case with close spacing and an open licence, but one city, unknown camera height and no depth make it low value. |
| [HiFi-UMI-2K](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K) | No intrinsics, no stereo spacing, no head-camera poses, 640x512 images and near-range table work. There is no practical route to metric depth from what is released. |
| [Map901 (Memphis, NIST Point Cloud City)](https://map901.memphis.edu/) | Not obtainable through the stated route today, no licence, and no evidence that image poses would be included. Only processed point-cloud scenes of some buildings appear on ArcGIS, without the panoramas. |
| [Caltech Multi-Distance Portraits (CMDP)](https://data.caltech.edu/records/n5vnm-mqr05) | The stated distance is wrong by far more than 3 percent in the near range, and there is only one place. It can still serve as an unscored check of whether a model confuses zoom with distance. |
| [Pacific Northwest beach sand photos with a coin, plus companion set SandSnap](https://zenodo.org/records/10467331) | Two thirds of the photos are closer than the wanted 0.1 m, only two phones were used, and every scene is flat sand seen from above. It adds places on paper but almost no variety for depth. |
| [NoW face benchmark](https://now.is.tue.mpg.de/) | Set aside, too little value: Accurate head size at near range, but only 20 people have open scans, and it gives size, not distance. A small extra at best. |
| [Human Bodies in the Wild (HBW, SHAPY project)](https://shapy.is.tue.mpg.de/datasets.html) | Only 10 measured people, no measured distance, no camera data, and full-body framing puts most photos near or beyond 3 m (my inference, not stated). About half are against a white laboratory background. |
| [DualPixelFace](https://github.com/MinJunKang/DualPixelFace) | Set aside, too little value: Dense scanner-type depth on many people at about 1 m, with a long lens that few sets cover. One room and a signed agreement limit it. |
| [TIP3D (tiny industrial parts)](https://zenodo.org/records/22771386) | Scans are not registered to the photos, the parts cover only a few pixels, and all photos repeat one flat scene. The laser precision cannot be used for a depth test. |
| [Learning to Autofocus](https://learntoautofocus-google.github.io) | The authors' own readme says the absolute scale is unknown, so it is not metric depth. It fits neither the test nor metric training, and no licence is stated. |
| [Open Context archives on Zenodo (Avkat, Tel Dor Area G, Petra Great Temple)](https://zenodo.org/records/10565175) | Too few places, and most images are objects on a plain background with a small card, not scenes with a stick. |
| [Cambridge Archaeological Unit digital archives (Apollo repository)](https://www.repository.cam.ac.uk/handle/1810/408802) | Set aside, too little value: Clear rods in new places, but only about 20 places, few photos and often no focal length. Use only as a small top-up to the ADS set. |
| [Habitat-Net / imageseg understory photos (orange sheet)](https://doi.org/10.5061/dryad.x0k6djhnj) | The photos were cropped to the sheet itself, so the scene around it is gone, and they are tiny with no focal length. |
| [Skoltech3D](https://skoltech3d.appliedai.tech/) | On hold for a legal reason: the institute behind it is on the US Treasury sanctions list (SDN, program RUSSIA-EO14024; page read 2026-12-23). Whether a US university may use the data is a question for its compliance office. Little is lost: 107 objects but one ... |
| [Homes of New York (Dobb-E)](https://dobb-e.com/#dataset) | No camera file in either version. I read the full file lists on 2026-12-23: the 814 MB version has video and labels, the 77 GB version (77 parts, 18,163 entries) adds depth, still without camera values. Two users asked the makers for them without a public ... |
| [SUN3D](https://sun3d.cs.princeton.edu/data/) | 207 of its 209 place folders also appear in SUN RGB-D, which we have already seen as a test. No licence stated. |

## DOWNLOAD LEDGER
| Dataset | Source and revision | Expected bytes | Actual bytes | Checksum | Machine and folder | Purpose | Status |
|---|---|---:|---:|---|---|---|---|
| MAN TruckScenes, picked places | s3://man-truckscenes/release v1.2, single files by range request | about 1.1e9 (limit 20e9) | 1779530421 | all 3,300 files match size and CRC32 of the archive, 2026-12-23 13:52 EST; pick list sha256 b66c85d2dd2c12f5afb5ef0d97298181ccd8214639a440fcf56d7e7e1cab4b19 | ilab3 /freespace/local/$USER/fresh_test/truckscenes/raw | fresh test: 330 places, 4 cameras and 6 lasers each | done; 3 of the 330 places are marked not to be scored (D57) |
| MAN TruckScenes, metadata | s3://man-truckscenes/release v1.2 | 937945553 | done, unpacked parts kept | size check | ilab3 /freespace/local/$USER/fresh_test/truckscenes/meta | fresh test: positions and cameras | done |
| Wanderland | HF ai4ce/wanderland @ 2ef8b26ff0 | 75e9 to 200e9 (limit 230e9) | 145418799560 | byte count of each laser cloud; pick list sha256 starts 3bb739d88dba40b88866 | ilab3 /freespace/local/$USER/fresh_test/wanderland/scenes | fresh test: 169 places; laser cloud, cameras and 3 photos each. 4 more scenes from a first run share a place with a picked one; do not count them. | done, 0 failed |
| TruckScenes, ruler-only scenes | s3://man-truckscenes/release v1.2, single files by range request | about 1e9 (limit 6e9) | about 0.93e9, 1,650 of 1,650 files match size and CRC32 | file checksum (CRC32) inside the archive, each file | ilab3 /freespace/local/$USER/fresh_test/ruler_only/truckscenes/raw | never scored: laser error only. 165 scenes: 125 in 26 places that are not motorway, and 40 motorway places (D55, D59) | done, 26 of 26 and 40 of 40 places whole |
| Wanderland, ruler-only scenes | HF ai4ce/wanderland @ 2ef8b26ff0 | 31.0e9 of laser clouds (limit 45e9) | 31329109003 | byte count of each laser cloud | ilab3 /freespace/local/$USER/fresh_test/ruler_only/wanderland/scenes | never scored: laser error only. 40 scenes in 26 groups (D59) | done, 440 of 440 files present |
| Wanderland, 12 more ruler-only scenes | HF ai4ce/wanderland @ 2ef8b26ff0 | 10.5e9 of laser clouds, at most 16.1e9 of traffic (stop at 20e9) | 10549037444 | byte count of each laser cloud | ilab3 /freespace/local/$USER/fresh_test/ruler_only/wanderland/scenes | never scored: laser error only. Named by the lead session on 2026-12-23: 6 scenes with 760x1008 raw photos, 6 with 1520x2016, 9 groups | done, 12 of 12 scenes, 36 raw photos |
| Wanderland, raw fisheye twins | HF ai4ce/wanderland @ 2ef8b26ff0 | about 15e9 traffic, 1.5e9 kept (limit 160e9 with the clouds) | 587894741 | length of each file inside the archive | ilab3 /freespace/local/$USER/fresh_test/wanderland/scenes/*/fisheye | fresh test: raw photos with lens values of the three photos per scene | done, 507 photos |
| Wanderland, the one scene opened for the format check | HF ai4ce/wanderland @ 2ef8b26ff0 | about 0.3e9 (inside the 230e9 limit) | 266782139 | laser cloud, transforms.json and images.bin equal by sha256 to the files of the format check | ilab3 /freespace/local/$USER/fresh_test/wanderland/scenes/1-9ZBpkK... | never scored: dry run only. Its photos had not been on the disk; fetched with the same functions (`experiments/X6_claim1/evidence/dry_fetch.py`) | done, 15 files, 2026-12-23 20:12 EST |
| Wanderland, more photos of that same opened scene | HF ai4ce/wanderland @ 2ef8b26ff0 | limit 0.3e9 | about 290e6 (from the report of the fetching agent, not a byte count) | 185 left and 32 right photos whole, 53 damaged ones deleted | ilab3 /freespace/local/$USER/claim1/fault/walk_docs | never scored: search for the cause of the laser misfit only (D112) | done, 2026-12-23 |
| Q-Spatial++ | HF andrewliao11/Q-Spatial-Bench @ 17b92e470d | 0.13e9 (limit 0.5e9) | 129412715 | sha256 match for the data file | ilab3 /freespace/local/$USER/fresh_test/qspatial_plus | fresh test: 87 new photos with one measured distance per question | done |
| SNAPMe | figshare 24856449, file 44532971 | 2.03e9 (limit 3e9) | 2034227035 | md5 match | ilab3 /freespace/local/$USER/fresh_test/snapme | fresh test: food photos with a marker; archive not unpacked | done |
| Pumpire-6k, 3 frames per set-up | HF Rain729/pumpire-6k @ 22b0389c68 | 0.53e9 (limit 2e9) | 527605036 | 600 files by sha256, 401 by size | ilab3 /freespace/local/$USER/fresh_test/pumpire6k | fresh test: tape-measured distances | done |
| EgoDepth-Bench, smallest shard of each site | HF genrobot2025/EgoDepth-Bench @ 71f67b8665 | 11.3e9 (limit 20e9) | 11301277953 | 37 data files by sha256, 10 small files by size | ilab3 /freespace/local/$USER/fresh_test/egodepth_bench | fresh test: 37 sites | done |
| New England Terrestrial Laser Scan Data 2023 | tier2.wfsi-data.org, WFSI doi:10.60594/W4ZK56 | about 26e9 (limit 40e9) | 27882359065 | md5 match, all 168 files | ilab3 /freespace/local/$USER/fresh_test/new_england_tls/files | fresh test: 56 forest places, one scan, photo and table each (58 places, less the 2 a checker had viewed) | done |
| Ropedia Xperience 2, part | HF ropedia-ai/Ropedia-Xperience-2 @ 793448aec8 | about 90e9 (limit 100e9) | 90497715310 | byte count of each mesh; no checksum used | ilab3 /freespace/local/$USER/fresh_test/ropedia_x2/scenes | fresh test, stays closed (D49): mesh, camera model and 20 scanner photos with masks of each of 404 scans | done, 404 of 404; one scan is marked seen |
| Infinigen2 Flying Indoors | HF infinigen/infinigen2-flying-indoors @ cad073eed3 | about 7.5e9 kept, 25e9 traffic (limit 40e9) | 7313733306 | none for extracted frames; every photo and depth map was read once | ilab3 /freespace/local/$USER/datasets/infinigen2/frames | training: first frame of 2 of 4 clips in each of 4,000 rooms | done, 8,000 of 8,000 clips, 4,000 rooms, 0 failed |
| InSpaceType, sample only | authors' sample file (Google Drive link in their README) | 167000000 | 174940420 | none supplied | ilab3 /freespace/local/$USER/fresh_test/inspacetype/_sample | fresh test: format check | done |
| GOOSELoc, metadata only | HF Skyy93/GOOSELoc @ 1dfc9905a2 | under 10e6 | 7904601 | CHECKSUMS.sha256 supplied | ilab3 /freespace/local/$USER/fresh_test/gooseloc/meta | fresh test: calibration and place list | done |
| OctoSense | HF anthonytec2/OctoSense @ ba8cd6d897 | about 4.4e9 (limit 25e9) | 3075299073 | none for extracted frames | ilab3 /freespace/local/$USER/datasets/octosense/frames | training: 8 frames from each of 371 recordings (8.5 TB set); the other 11 of 382 return not found at the source | done |
| EgoWalk | HF EgoWalk/trajectories @ 8a167f27e7 | about 1.6e9 (limit 8e9) | 1470253553 | none for extracted frames | ilab3 /freespace/local/$USER/datasets/egowalk/frames | training: 12 frames from each of 238 walks; size not confirmed | done, 0 failed |
| SANPO real | gs://gresearch/sanpo_dataset/v0/sanpo-real | about 15e9 | 14962274946 | none for extracted frames | ilab3 /freespace/local/$USER/datasets/sanpo/frames | training, not to be used (D31) | done, 1 of 702 missing at the source |
| ORAD-3D | ModelScope Georgehhhh/ORAD-3D | about 0.5e9 | 444817786 | none for extracted frames | ilab3 /freespace/local/$USER/datasets/orad3d/frames | training: 8 frames from each of 145 sequences | done, 0 failed |
| KUCL | Zenodo 2640062 | 4802928934 | 4802928934 | md5 match: 2a570876e27e126f7abf0b4b0c2534bd, e49b39227f649414dcedc593a211463f | ilab3 /freespace/local/$USER/datasets/kucl | training, whole set | done |
| THAB Equirectangular | Zenodo 16779617 | 3966718043 | 3966718043 | md5 match: d1c24791c08eac331df84ee30aa240f3 | ilab3 /freespace/local/$USER/datasets/thab | training, whole set; unit not confirmed | done |

**Site rules for downloads** (the cluster's own help page, dated 2026-12-15): a process outside the scheduler ends after 24 processor-hours unless extended with `keep-job`; node-local storage has no quota or backup and may be cleared between semesters, which is now. No rule on download volume was found.

**To fetch again:** the plans and scripts are in `/freespace/local/$USER/datasets/_scripts` on ilab3 and in the dataset session's scratch folder. Every source above names its revision.


















**Found but not checked by a second agent** (low priority, never proposed; decide the group before any use): [FLSea (visual-inertial part, FLSea-VI)](https://www.kaggle.com/datasets/viseaonlab/flsea-vi); [NOAA NCRMP fixed-site coral reef photogrammetry imagery (Pacific islan](https://www.fisheries.noaa.gov/inport/item/63091); [Soneva Corals (wildflow)](https://huggingface.co/datasets/wildflow/soneva-corals); [CropDriveSD](https://huggingface.co/datasets/Sainath001/CropDriveSD); [Sweet Corals (wildflow)](https://huggingface.co/datasets/wildflow/sweet-corals); [SQUID (Stereo Quantitative Underwater Image Dataset, Haifa)](https://csms.haifa.ac.il/profiles/tTreibitz/datasets/ambient_forwardlooking/index.html); [NORA (oil and gas mock-up)](https://zenodo.org/records/19003529); [AutoMine](https://automine.cc); [ShotcreteDepth](https://huggingface.co/datasets/dtu-pcas/shotcrete-depth); [AirZoo (ECCV 2026)](https://nudt-sawlab.github.io/AirZoo/); [HFD-3D (High-Fidelity 3D Dataset for Fine-Grained Monocular Depth Esti](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/NQFSWQ); [M2P2 (Multi-Modal Passive Perception, off-road at night)](https://dataverse.orc.gmu.edu/dataset.xhtml?persistentId=doi:10.13021/ORC2020/SP577T); [MUT (Maritime Urban Tracking)](https://doi.org/10.11582/2025.l0rcnf5k); [MarScenes3D](https://www.scidb.cn/detail?dataSetId=4119b699e43f428498cad9a3ed3e8a65); [SubSurfaceGeoRobo](https://doi.pangaea.de/10.1594/PANGAEA.975532); [Martine multi-view object set](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/2BEPEH); [NAVER LABS indoor localization datasets (Korea)](https://www.naverlabs.com/en/blogDetail?seq=33898); [MSD-VMMS-HK (Hong Kong Polytechnic University)](https://www.nature.com/articles/s41597-025-05471-1); [3DRef (ShanghaiTech University)](https://3dref.github.io/); [TBPos visual positioning dataset](https://zenodo.org/records/7466448); [CropCount3D](https://zenodo.org/records/17235316); [2015 Dublin aerial laser and photogrammetry survey (NYU)](http://hdl.handle.net/2451/38684); [EuroSDR RPAS benchmark, Wards Hill Quarry](https://zenodo.org/records/10059050); [PolyU Open 3D Spatial Dataset, Hong Kong vehicle mobile mapping](https://www.polyu.edu.hk/scri/open-data-and-resource/open-3d-spatial-dataset/); [Spanish national photo library (IGN Fototeca digital / PNOA frames) wi](https://www.ign.es/resources/fototeca/help_es.pdf); [Wuppertal oblique aerial images, March 2024, whole city](https://www.offenedaten-wuppertal.de/dataset/schr%C3%A4gluftbilder-wuppertal-032024-fl%C3%A4chendeckend); [Aerial Stereo Dataset (Wu et al.): Toulouse, Enschede, Vaihingen](https://zenodo.org/records/17700388); [Operation IceBridge DMS raw photos with camera calibration and ATM las](https://nsidc.org/data/IODMS0); [OverMaps360-50](https://huggingface.co/datasets/OverTheReality/OverMaps360_50); [MultiScan (open repackaging: MultiScan Clean)](https://huggingface.co/datasets/XXXpilar/multiscan-clean); [SceneNN (frames extracted)](https://huggingface.co/datasets/frankielp/scenenn); [MonoDBH tree trunk phone photos with a hand as scale](https://zenodo.org/records/19412511); [Open Context excavation and survey media archives on Zenodo](https://zenodo.org/communities/opencontext).
