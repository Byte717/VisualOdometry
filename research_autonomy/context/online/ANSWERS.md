# Answers to QUESTIONS.md
2026-12-24, by the chat for online questions. One agent read the papers, the makers' repositories and one manual; a second one, without these notes, read the key sources again, and the parts below are corrected by it (see "Second reading"). [M] = from memory, [calc] = our arithmetic. Numbers like [1] are those of the draft, letters like [A] stand at the end. Nothing was posted; no data or weights were loaded.

## 1. Is the one-constant control known?
**Partly. The control is known, also for one model that predicts metres. We found no paper that uses it between published one-photo models with a constant fitted on other data sets, and none that says a gain between such models is mostly one global bias.**

| Source | What was done | How it differs from ours |
|---|---|---|
| **[A] EgoDepth-Bench 2026, sec. IV-E, Table VI (closest)** | One factor, fitted on 1,024 training samples of six views, for a frozen metric model (MapAnything), beside fine-tuning, at 8 unseen sites. Mean relative error .708 plain, .601 with the factor, .091 fine-tuned: a sixth of the gain [calc]. Even a true factor per photo leaves .327 | Six views with known camera places; other sites of the *same* data set; gain from fine-tuning, not from a newer model |
| [31], Table 3 | One scale and shift fitted on NYUv2, tested on VOID. The draft's sentence on [31] holds | Models without metres |
| [B] Godard 2019, supplement; [C] McCraith 2020, Table 1 | One factor from training photos: for the KITTI server [B], as the opponent of a new method [C] | Models without metres; same data set |
| [E] Gurram 2021, sec. III-H; [D] Klingner 2020 | One factor from *rendered* scenes [E] or validation photos [D] | Models without metres; a means, not a control |
| [1], App. E | The part of the squared size error that one constant removes: median 14% (0 to 98%) of 140 cases | In hindsight, on the same photos; tests no gain |

**Proposed, section 2**, in place of "we did not find such a control … neither exists": *"For a model that predicts metres from six views, one factor fitted at other sites of the same data set was set beside fine-tuning, and gave about a sixth of the gain [A]. We did not find this control between published models that predict metres from one photo, with the constant fitted on other data sets. That does not prove that there is none."* **Section 1, contribution 1**, in place of "The second control is common practice; we did not find the first …": *"Both controls are known in other settings (section 2)."*

**Unchecked.** [F] (2026) reports much smaller errors of metric models after "rescaling"; it stays closed, so one factor per photo or one for all is unknown, and it should not be cited for either. About 20 searches; work outside arXiv is thinly covered.

## 2. References
**All seven arXiv numbers belong to their names.** Entries ready to paste are below. HAMMER has a later version (CVPR 2023) to which the makers now point; we suggest citing both. For TartanAir V2 we found no paper of its own. MetricScenes and PanoInfinigen have venues by now.

## 3. How exact is the measured depth?
**Partly answered. For none of the three sets did we find a published error of the distance *from place to place*, which is what matters. Figures for the sensors alone are smaller than needed, but not always "several times", and for KITTI and DDAD there are published doubts about the places or values of the *cameras*, not about the laser's distances.**

| Set (scatter needed) | Published figures | Against the expectation |
|---|---|---|
| **KITTI (.041)** | Laser 2 cm by its makers [G], 2.5 cm for another unit [H]. Depth maps against a hand-cleaned set: .35 pixels on average [I], about 1.8% at 20 m, 3.6% at 40 m [calc, focal length M]; per pixel, not per place | The hand-cleaned set uses the same laser [M] and cannot see a common error. Beam angles off by .2 degrees [J, K], alike in all drives. Laser placed by 50 hand-picked points and stereo, no error given [G]. Grey cameras calibrated anew by others [L]; turns between four camera pairs found inconsistent, in five drives of one day [N] |
| **DDAD (.034)** | Range *precision* under 1 cm, by the makers (App. B). No measured accuracy | Authors from the group that made it suspect slightly wrong camera places [O]: one sentence of conjecture, no measurement. Cars recalibrated between scenes (issue 20) |
| **NYUv2 (.053)** | No check of NYUv2 itself. One Kinect, first calibrated by the authors, against a laser scanner: no scale difference (fitted 1.01, within the noise), random error up to 4 cm at 5 m [P]. Another: offset up to 4 cm, growing with distance [Q] | Three Kinects differ by about 1.5 to 3% at 4 to 6 m (two readings of the colours in [R], Fig. 9; no numbers given; far against near, not absolute). Warming up: 1.9 cm at 1.5 m [S]. Number of Kinects used: unknown |
| HAMMER, ZEDD, iBims-1 (.149, .286, .129) | .8 mm for robot-placed objects; laser under 1 cm; noise .4 mm at 10 m | Nothing found |

So the expectation holds clearly for the last row only. For NYUv2 the largest effect found is about half of what is needed; for KITTI the margin is thin at long range; for DDAD nothing published tests it. None of this shows that the measured depth *is* wrong from place to place.

**Proposed, section 5.3**, after "… on these sets we do not know.": *"Published figures do not settle it: we found none for the error of the distance from place to place. The makers give a distance accuracy of 2 cm for the laser of KITTI [G] and a range precision under 1 cm for that of DDAD, and one Kinect that had been calibrated first showed no scale difference from a laser scanner [P]; this is less than would be needed. But such figures do not cover the calibration of single drives. For KITTI others have calibrated two cameras anew [L] and found the published values of camera pairs inconsistent [N]; for DDAD authors from the group that made it suspect, without a measurement, slightly wrong camera places [O]. None of these papers tests the distances of the laser."* **Section 6**, one clause: *"published figures for the sensors are smaller than this, but do not cover single places".*

**Unchecked:** KITTI's calibration files, the NYUv2 toolbox, papers behind paywalls.

## 4. Have the makers corrected or explained anything?
**No correction found for either set. The makers of TruckScenes have explained a like report. Wanderland's repaired version was never announced as such; a further release of a version 2 is planned for the end of 2026.**

- **TruckScenes.** Issue 27 (15 Sept. 2025, answered 27 Sept.): laser points that do not meet the photo. The makers thought a wrong calibration unlikely and named the time gap between laser and photo, distortion by motion, and the tilting cabin. A second complaint there, doubled road markings in merged scans, they put down to noise in the position of the truck. [N] finds the two front cameras well calibrated *to each other*, which does not test the laser. Issue 32: no answer yet.
- **Wanderland.** The notice stood from 30 April to 30 June 2026; it named no fault and promised a fixed version for the end of May, then early June. A note that scenes may be repaired remains, without a list. 42 "v2" preview scenes are out since July; a v2 release is planned by the end of the year (issue 7, 19 October; said about scenes that join indoors and outdoors, not about repairs). Issue 10: no answer yet.

**Possible, section 5.2:** *"To a user who had reported a like misfit, the makers of TruckScenes answered in 2025 that a wrong calibration was unlikely, and named the time gap, motion and the tilting cabin."* *"The makers of Wanderland plan a further release for the end of 2026; they do not say that it repairs this."* **Unchecked:** TruckScenes' project page; older states of the Wanderland data.

## 5. Two source facts
**Both stand.** arXiv 2407.07462, A.2: a match only in a static scene (time differences, the laser's sweep, rolling shutter). Livox Mid-360 manual v1.2, PDF page 17: x 11.0, y 23.29, z −44.12 mm.

## 6. Licences
**Yes, with one contradiction.** MoGe-2: weights CC BY-NC-SA 4.0, code MIT. UniDepthV2: CC BY-NC 4.0. UniK3D: licence file CC BY-NC-**SA** 4.0, readme CC BY-NC 4.0. The model pages of the last two name no licence.

---

## References for the paper (question 2)
Venues from Crossref, the proceedings or the makers' pages.

- DDAD: V. Guizilini, R. Ambrus, S. Pillai, A. Raventos, A. Gaidon. 3D Packing for Self-Supervised Monocular Depth Estimation. CVPR 2020, 2482–2491, arXiv 1905.02693.
- HAMMER: H. Jung, P. Ruhkamp, G. Zhai, N. Brasch, Y. Li, Y. Verdie, J. Song, Y. Zhou, A. Armagan, S. Ilic, A. Leonardis, B. Busam. Is my Depth Ground-Truth Good Enough? HAMMER – Highly Accurate Multi-Modal Dataset for DEnse 3D Scene Regression. arXiv 2205.04565, 2022. Later version: the same authors with N. Navab before Busam. On the Importance of Accurate Geometry Data for Dense 3D Vision Tasks. CVPR 2023, 780–791, arXiv 2303.14840.
- ZEDD: Y. Zuo, H. Wen, V. Subramanian, P. Chen, K. Kayan, M. Bijelic, F. Heide, J. Deng. Zero-Shot Depth from Defocus. ECCV 2026, 1–17, arXiv 2603.26658.
- RELLIS-3D: P. Jiang, P. Osteen, M. Wigness, S. Saripalli. RELLIS-3D Dataset: Data, Benchmarks and Analysis. ICRA 2021, 1110–1116, arXiv 2011.12954.
- FIORD: U. Gunes, M. Turkulainen, X. Ren, A. Solin, J. Kannala, E. Rahtu. FIORD: A Fisheye Indoor-Outdoor Dataset with LIDAR Ground Truth for 3D Scene Reconstruction and Benchmarking. SCIA 2025, 3–17, arXiv 2504.01732.
- ARKitScenes: G. Baruch, Z. Chen, A. Dehghan, T. Dimry, Y. Feigin, P. Fu, T. Gebauer, B. Joffe, D. Kurz, A. Schwartz, E. Shulman. ARKitScenes: A Diverse Real-World Dataset For 3D Indoor Scene Understanding Using Mobile RGB-D Data. NeurIPS 2021 Datasets and Benchmarks, arXiv 2111.08897. (The proceedings page lists the authors in another order.)
- Argoverse 2: B. Wilson, W. Qi, T. Agarwal, J. Lambert, J. Singh, S. Khandelwal, B. Pan, R. Kumar, A. Hartnett, J. Kaesemodel Pontes, D. Ramanan, P. Carr, J. Hays. Argoverse 2: Next Generation Datasets for Self-Driving Perception and Forecasting. NeurIPS 2021 Datasets and Benchmarks, arXiv 2301.00493.
- Hypersim: M. Roberts, J. Ramapuram, A. Ranjan, A. Kumar, M. A. Bautista, N. Paczan, R. Webb, J. M. Susskind. Hypersim: A Photorealistic Synthetic Dataset for Holistic Indoor Scene Understanding. ICCV 2021, 10892–10902, arXiv 2011.02523.
- MetricScenes: Y. Xiangli, H. Chen, X. Tsang, N. Snavely. Honey, I Shrunk the Arc de Triomphe! ECCV 2026, 277–294, arXiv 2606.02379.
- PanoInfinigen: V. Bozic, I. Slavkovic, D. Narnhofer, N. Metzger, D. Rozumny, K. Schindler, N. Kalischek. Unified Panoramic Geometry Estimation via Multi-View Foundation Models. NeurIPS 2026, arXiv 2605.26368.
- TartanAir V2: W. Wang, D. Zhu, X. Wang, Y. Hu, Y. Qiu, C. Wang, Y. Hu, A. Kapoor, S. Scherer. TartanAir: A Dataset to Push the Limits of Visual SLAM. IROS 2020, 4909–4916, arXiv 2003.14338; version 2: tartanair.org.
- CARLA: A. Dosovitskiy, G. Ros, F. Codevilla, A. Lopez, V. Koltun. CARLA: An Open Urban Driving Simulator. CoRL 2017, PMLR 78, 1–16, arXiv 1711.03938.
- SigLIP 2: M. Tschannen, A. Gritsenko, X. Wang, M. F. Naeem, I. Alabdulmohsin, N. Parthasarathy, T. Evans, L. Beyer, Y. Xia, B. Mustafa, O. Hénaff, J. Harmsen, A. Steiner, X. Zhai. SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features. arXiv 2502.14786, 2025.

## Sources
- [A] Y. Gao, D. Wei, X. Lin, S. Cao, X. Guo, Z. Li, Y. Wang. EgoDepth-Bench: Benchmarking Metric Depth for Egocentric Manipulation. [arXiv 2611.30734](https://arxiv.org/abs/2611.30734), 2026.
- [B] C. Godard, O. Mac Aodha, M. Firman, G. Brostow. Digging Into Self-Supervised Monocular Depth Estimation. ICCV 2019, [arXiv 1806.01260](https://arxiv.org/abs/1806.01260).
- [C] R. McCraith, L. Neumann, A. Vedaldi. Calibrating Self-supervised Monocular Depth Estimation. [arXiv 2009.07714](https://arxiv.org/abs/2009.07714), 2020.
- [D] M. Klingner, J.-A. Termöhlen, J. Mikolajczyk, T. Fingscheidt. Self-Supervised Monocular Depth Estimation: Solving the Dynamic Object Problem by Semantic Guidance. ECCV 2020, [arXiv 2007.06936](https://arxiv.org/abs/2007.06936).
- [E] A. Gurram, A. F. Tuna, F. Shen, O. Urfalioglu, A. M. López. Monocular Depth Estimation through Virtual-world Supervision and Real-world SfM Self-Supervision. IEEE T-ITS 2021, [arXiv 2103.12209](https://arxiv.org/abs/2103.12209).
- [F] Asfaw, Montana Cuellar, Ragot, Duval. Benchmarking Open-Source Segmentation and Metric Monocular Depth Methods in 6DoF Object Pose Estimation with FoundationPose. 2026, [doi 10.1145/3831600.3831602](https://doi.org/10.1145/3831600.3831602). **Only a search excerpt seen.**
- [G] = [38] of the draft, KITTI, read at [cvlibs.net](https://www.cvlibs.net/publications/Geiger2013IJRR.pdf), sec. II and IV.
- [H] C.-Y. Chen, H.-J. Chien. On-Site Sensor Recalibration of a Spinning Multi-Beam LiDAR System Using Automatically-Detected Planar Targets. Sensors 12(10), 13736–13752, 2012, [PMC3545590](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3545590/).
- [I] J. Uhrig, N. Schneider, L. Schneider, U. Franke, T. Brox, A. Geiger. Sparsity Invariant CNNs. 3DV 2017, [arXiv 1708.06500](https://arxiv.org/abs/1708.06500), sec. 4.1, Table 1.
- [J] J.-E. Deschaud. IMLS-SLAM: scan-to-model matching based on 3D data. [arXiv 1802.08633](https://arxiv.org/abs/1802.08633), 2018, page 5.
- [K] P. Dellenbach, J.-E. Deschaud, B. Jacquet, F. Goulette. CT-ICP: Real-time Elastic LiDAR Odometry with Loop Closure. [arXiv 2109.12979](https://arxiv.org/abs/2109.12979), 2021, page 5.
- [L] I. Cvišić, I. Marković, I. Petrović. Recalibrating the KITTI Dataset Camera Setup for Improved Odometry Accuracy. ECMR 2021, 1–6, [arXiv 2109.03462](https://arxiv.org/abs/2109.03462). Errors of three driving-path programs fell by about 30% (distance) and 50% (turning).
- [N] J. Moravec, R. Šára, A. Sugimoto. TESO: Online Tracking of Essential Matrix by Stochastic Optimization. CVPR 2026, 28634–28642, [arXiv 2604.19420](https://arxiv.org/abs/2604.19420), sec. 5.2 and 5.3.
- [O] T. Kanai, I. Vasiljevic, V. Guizilini, A. Gaidon, R. Ambrus. Robust Self-Supervised Extrinsic Self-Calibration. IROS 2023, 1932–1939, [arXiv 2308.02153](https://arxiv.org/abs/2308.02153), page 7. DDAD issue: [no. 20](https://github.com/TRI-ML/DDAD/issues/20).
- [P] K. Khoshelham, S. Oude Elberink. Accuracy and Resolution of Kinect Depth Data for Indoor Mapping Applications. Sensors 12(2), 1437–1454, 2012, [PMC3304120](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3304120/), sec. 4.2, Table 4.
- [Q] O. Wasenmüller, D. Stricker. Comparison of Kinect v1 and v2 Depth Images in Terms of Accuracy and Precision. ACCV 2016 Workshops, 34–45, Fig. 5.
- [R] A. Teichman, S. Miller, S. Thrun. Unsupervised Intrinsic Calibration of Depth Sensors via SLAM. RSS 2013, [paper 27](https://www.roboticsproceedings.org/rss09/p27.html), sec. V-C, Fig. 9.
- [S] D. Fiedler, H. Müller. Impact of Thermal and Environmental Conditions on the Kinect Sensor. WDIA 2012, LNCS, 21–31, sec. 4.1.
- HAMMER, ZEDD, iBims-1: their own papers (part 2 and [36]); [1], App. A.
- Makers: [TruckScenes issue 27](https://github.com/TUMFTM/truckscenes-devkit/issues/27); Wanderland commits [cf0c12fc](https://github.com/ai4ce/wanderland/commit/cf0c12fc), [b2da831f](https://github.com/ai4ce/wanderland/commit/b2da831f), [fe66f614](https://github.com/ai4ce/wanderland/commit/fe66f614), [issue 7](https://github.com/ai4ce/wanderland/issues/7), [data card](https://huggingface.co/datasets/ai4ce/wanderland). [Livox manual](https://terra-1-g.djicdn.com/851d20f7b9f64838a34cd02351370894/Livox/Livox_Mid-360_User_Manual_EN.pdf).
- Licences: repositories microsoft/MoGe, lpiccinelli-eth/UniDepth, lpiccinelli-eth/UniK3D and their model pages, read 2026-12-24.

## Second reading
2026-12-24. One fresh agent opened the sources of nine points without seeing the notes above. The first reader then checked at the source what changed our text. **No number was wrong. Four statements lacked a condition that changes how they may be cited, and six references lacked a venue or pages. All are corrected above.**

**Not right as we had put it**

1. **Kinect [P], sec. 4.1–4.3, Tables 3 and 4: partly.** The authors calibrated the Kinect first, in one scene, and conclude that there is *no* scale difference; 1.01 lies within the noise. It must not be cited as "off by 1%". 4 cm at 5 m is right, as a standard deviation.
2. **KITTI's cameras [L], [N]: partly.** [L] calibrated only the two grey cameras anew: focal length, centre, distortion, and their place and turn to each other. It gives new values only (focal length 975 pixels, distance .539 m), no table against the old ones; focal length and centre were tuned on the driving-path error of KITTI's own training drives. [N], sec. 5.2, Table 2: what is inconsistent is the turn between cameras in all four pairs tested (.12 to .49 degrees), in five drives of 3 October 2011; the colour pair is the best. In both, the laser is not in doubt; in [N] it is the yardstick.
3. **DDAD [O], p. 7, sec. IV-C: right, but weak.** One sentence of conjecture, to explain why their model beats another on some cameras. Three of its authors also made DDAD [3D Packing].
4. **Wanderland, version 2: partly.** A maker promised it in issue 7, but in answer to a wish for other scenes, not as a repair. A part, 42 preview scenes, is public already.
5. **References.** Venue or pages added: MetricScenes, PanoInfinigen, ZEDD, [L], [N], [P]. Also: [C] was shown at a NeurIPS 2020 workshop; [R] has the doi 10.15607/RSS.2013.IX.027. CVF prints other pages than IEEE for TESO (28819–28827) and Hypersim (10912–10922); we give IEEE's.

**Right**

- **[A], sec. IV-E, Table VI, p. 7.** One factor for all photos (.88071), not one per photo. The three numbers can be compared: same first weights, inputs and test photos. "Photos" was wrong for the 1,024: they are samples of six views. One training run only.
- **[C], Table 1:** .125 with one factor from the training photos, .113 for the new method. **[31], Table 3:** scale and shift from NYUv2, tested on VOID, for three models.
- **KITTI [G], sec. II:** 2 cm, called accuracy, a line in the list of devices without a range. **DDAD paper, App. B, p. 9:** under 1 cm, called *precision*; no range is given for it. The two are not the same quantity.
- **Three Kinects [R], Fig. 9, sec. V-C:** colours only; the authors call the differences significant. The second reading of the colours gives factors of about 1.00, .97 and .98 (± .01), against 1.00, .97 and .99 in the first.
- **TruckScenes issue 27; Wanderland notice** (30 April to 30 June 2026, no fault named): right.
- **All other entries** of the reference list: authors, titles, venues and numbers right.

**Still closed:** [F]. The publisher refuses, the French archive HAL holds only a notice, and no preprint was found. The abstract speaks of rescaling by area and does not answer the question. **Not read a second time:** [B], [D], [E], [H] to [K], [Q], [S], part 5, part 6, and HAMMER, ZEDD and iBims-1 in the table of part 3.

## HAMMER, 24 December 2026
Two look-ups, all pages read on 24 December 2026 by the first reader; no second reader. [calc] and letters as above.

**1. What does [1] report about the size of objects? Partly answered: it tests HAMMER only, and it gives no signed error.**

- **Where:** arXiv 2611.20518 v2, appendix A, "Checks of the HAMMER ground truth", p. 17. In the text only; no table or figure shows it. Page 9 sums it up in one sentence.
- **Quantity:** for 260 object regions (6 frames of each path, 6 scenes, camera .39 to .99 m away) the height above the table and the largest width, computed from the measured depth and the focal length of the benchmark. Object pixels are those at least 1 cm nearer than in the empty-table photo from the same robot position.
- **Result:** height, median 8.4 cm (5th to 95th percentile .9 to 16.2); width, median 16.2 cm (6.6 to 39.7).
- **Sign and spread of an error: not given.** The objects' true sizes are *not* used. The authors only say that these are sizes of household objects, not of objects 4.2 times larger. The percentiles are the spread of the objects' sizes, not of an error. So the check speaks against a fault of the order of 4 times; in our reading it cannot show one of some percent, or its direction.
- **Second check there:** 111 pairs of near-perpendicular planes in 40 photos; median deviation from 90 degrees .2 degrees; best factor for the focal length 1.00 in all 40. The authors say themselves that this cannot see a common scale error.
- **Control set: not found.** We found no size check of NYUv2 or iBims-1 in the paper, and no set called a control for it. The nearest things are other data: DIODE, named as a second, independent case because of its laser scanner (error about 1 mm, p. 9 and 17), and four TUM RGB-D sequences (p. 44), where depth carried from one photo to the next fits best at a scale of 1.00, with a median log error of .004 to .010. The second tests whether depth and camera path agree, not object sizes.

**2. What do the makers [42] say? .80 mm, but for the placing of objects by the robot arm, not for the depth map as a whole. We found no mention of an offset or scale fault in the depth that the benchmark uses.**

- **How it was made:** not measured by a depth sensor. Every object, table, chair and background was scanned beforehand (EinScan-SP for small things, hand-held Artec Eva for large ones), placed in the scene, and the depth was *rendered* from the camera position that the robot arm gives (arXiv 2205.04565, sec. 3, p. 7 to 9; arXiv 2303.14840, sec. 3, p. 4, and p. 25).
- **Robot arm:** position accuracy given as ± .1 mm; in the authors' own test the tool tip varied from −.158 to .125 mm (2303.14840, sec. 3.1, p. 4).
- **.80 mm:** a point RMSE, *taken over* from an earlier data set of the same group, PhoCaL (arXiv 2205.08811, sec. 3.7 and Table 2, p. 7). There it comes from a simulation with the measured errors of object placing and camera placing: .84 mm for one camera, .76 mm for the polarization camera; .80 is their mean [calc]. It was not measured anew on HAMMER.
- **Not covered by it:** things out of the arm's reach, large objects and the background. They were fitted to a partial hand scan and then moved by hand until they looked right in the photos. The makers write that this is "not as accurate" as the robot's way (2205.04565, p. 9) and give no figure. They count tables among the large objects. So in the empty-table photos of the benchmark, in our reading, the .80 mm covers little or nothing of the depth.
- **Offset or scale fault:** none mentioned in the two papers (with the appendix in arXiv 2303.14840), on the [project page](http://www.campar.in.tum.de/public_datasets/2022_arxiv_jung/), in the readme and its history, or in the nine [issues](https://github.com/Junggy/HAMMER-dataset/issues) with their replies. Issue 5 gives the unit, 1 step = 1 mm. Issue 9 (14 August 2026, no reply) asks about units and camera conventions; it reports no fault. The errors that the papers do show are those of the *sensors* (time of flight, stereo), and those of moving sensor depth into the photo.
- **The benchmark's copy:** the [data card](https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation) has no remark on HAMMER (775 photos), while it lists changes for other sets.

**Could not be found or not opened:** any test of HAMMER's rendered depth against an independent measurement, by the makers or by others (one web search); the separate supplements of the CVPR version and of PhoCaL (the second describes the .80 mm simulation); the data themselves.

## Q-X23
24 December 2026, first reader only. Question: at which shapes, sizes, token counts and views are MoGe and MoGe-2 trained, and do they crop or pad? Code lines: [microsoft/MoGe](https://github.com/microsoft/MoGe/tree/7ff472ddecc2f05fa2efc5396337b3e0de5f7247) at commit 7ff472d. "Shape" is width divided by height.

**Shape .5 to 2.0, drawn evenly, by cropping, never padding. KITTI's cut frames (750 x 375, shape 2.0) lie exactly on the upper edge, not outside. The whole KITTI photo (1242 x 375, shape 3.31) lies outside. So the range alone does not point to shape as the cause.**

| | MoGe | MoGe-2 |
|---|---|---|
| Shape | 1:2 to 2:1, evenly (arXiv 2410.19115, sec. 4, p. 6; `configs/train/v1.json`) | same (`configs/train/v2.json`, lines 3 to 6; the paper only says that it takes over MoGe's cropping, arXiv 2507.02546, p. 7) |
| Pixels | paper: 250,000 to 500,000; code: to 1,000,000 | code: 250,000 to 1,000,000 |
| Tokens | code: 1,200 to 2,500 | 1,200 to 3,600 (paper, B.1, p. 17; `v2.json`, line 627) |
| View | makers, in [issue 38](https://github.com/microsoft/MoGe/issues/38) (22 Feb. 2025): typically 30 to 100 degrees, best at 45 to 90 | not stated in degrees; that reply announces a wider range for a later model |

- **How it is cropped:** one shape and size is drawn for each batch (`moge/train/dataloader.py`, lines 220 to 225). Each photo is then turned and cropped to it around a new middle, and the crop is shrunk until it lies inside the photo (`moge/utils/data_augmentation.py`, lines 23 to 71). In MoGe-2 the view is 50 to 100% of the widest one that fits, for most sets (33, 70 or 75% as the lower end for some); the limits in degrees (1 to 179) hardly bind.
- **KITTI in the makers' own words:** the full size does not fit their training shapes, so they cut it to 750 x 375 for the test (2410.19115, supplement, p. 17).
- **Rare, though inside:** shapes of 1.9 to 2.0 are 7% of the draws [calc]. The cut frames' 281,250 pixels and true view of 54.9 degrees lie inside the ranges above.

**What this means for X23 (our reading).**

- By our X17 the view is nearly right on the whole photo (84.4 against 81.4 degrees), outside the training shapes, and too wide on the cut one (66.5 against 54.9), inside them. "Outside the range" therefore does not explain the error.
- Shape can still matter inside the range. In training the crop keeps the full width of a 3:2 photo at shape 2.0, but only part of it at shape 1 or less: from a photo 60 degrees wide at most 60 degrees at 2.0, 42 at 1.0 and 22 at .5 [calc]. A model could learn that wide frames see wide. This is a guess, not a finding.
- **A public report of the opposite sign.** In issue 38 a user cut the *height* of Cambridge Landmarks photos. The more was cut, the longer MoGe's focal length came out against the truth, so the view came out too *narrow* (figure only, no numbers). Our cut takes the *sides* and gives a view too *wide*. "Less content" with one fixed direction does not fit both; shape, or which part is lost, could. It was the first MoGe, on other photos and partly outside the training shapes. So X23 should cut height and width separately.

**Not found:** the distribution of views in degrees for MoGe-2; a statement that the released weights were trained with exactly these config files (the makers call `v1.json` an example). **Not checked:** the views of the single training sets.

## Q-X23b
24 December 2026, first reader only. Question: how wide do the cameras of MoGe-2's driving training sets see, in which shapes, and is a 2:1 frame of about 55 degrees common there? "View" is horizontal, "shape" is width divided by height.

**A 2:1 frame of 55 degrees does occur but sits at the wide end. At shapes of 1.9 to 2.0 the driving sets give a middle view of about 41 degrees; 12% lie between 50 and 60, and 13% at 54.9 or more [calc]. MoGe-2 errs to the *wide* side on the cut KITTI frames (66.5 against 54.9). A habit learned from these driving sets would pull to the narrow side. So it is not a likely cause.**

Nine driving sets, about 25% of the training draws (arXiv 2507.02546, Table A.1, p. 16):

| Set (share) | Own view | Own shape | Source |
|---|---|---|---|
| Argoverse 2 (7.1%) | front 47, the other ring cameras 63 [calc from focal lengths of one example drive] | .76 front, 1.32 others | [user guide](https://argoverse.github.io/user-guide/datasets/sensor.html) |
| Waymo (6.2%) | 50.4, all five cameras | 1.5 (three), 1.85 (two) | arXiv 1912.04838, Table 3, p. 3 |
| Apollo Synthetic (3.8%) | 51 [calc]; the page gives 30 vertical | 1.78 | [makers' page](https://developer.apollo.auto/synthetic.html) |
| Synscapes (1.9%) | 49 [calc] | **2.0** | arXiv 1810.08705, sec. 3.1 and A.1 |
| Synthia (1.1%) | 100 | 1.33 | CVPR 2016 paper, p. 4 |
| A2D2 (.8%) | front 60, five others 120 | 1.6 | arXiv 2004.06320, Table 3, p. 4 |
| UrbanSyn (2.0%) | not found | **2.0** | arXiv 2312.12176, p. 8 |
| MatrixCity (1.3%), MVS-Synth (1.2%) | not found | 1.78 | arXiv 2309.16553, p. 11; 1804.00650, p. 5 |

**What the crop makes of it [calc].** We rebuilt the crop rule of the training code (see Q-X23) and drew 40,000 crops per set at shapes of 1.9 to 2.0, for the six sets with a known view (about 82% of the driving share). It is our own rewriting, not a run of the makers' program.

| Sets | Middle view (5th to 95th percentile) | 50 to 60 degrees | 54.9 or more | 66.5 or more |
|---|---|---:|---:|---:|
| All six | 41 (27 to 77) | 12% | 13% | 5.5%, all from Synthia |
| Waymo, Argoverse 2, A2D2 (real photos) | 42 (28 to 59) | 16% | 12% | 0% |

- Waymo, Apollo Synthetic and Synscapes never reach 54.9 degrees: their cameras are narrower than that to begin with.
- **This weakens the guess in Q-X23** that MoGe-2 could have learned "wide frames see wide". For the driving sets, wide frames are mostly narrow views.
- **What stays open:** the other 75% of the training draws (indoor, rendered and mixed scenes) were not looked at. Some of them may see much wider, so a habit from *all* sets together is not ruled out.

**Assumptions:** all cameras of a set are drawn equally often; from A2D2 only the front camera (with all six, the share at 54.9 or more would rise by 3 points at most); Argoverse 2 without its stereo pair; Synthia as in its paper. **Not found:** which cameras MoGe-2 really used, and the views of the three sets above. No data set was downloaded.

## Q-X28 HAMMER ruler
24 December 2026, first reader only. Sources: the two papers below with their supplements, the [readme and issues](https://github.com/Junggy/HAMMER-dataset), the [project page](https://www.campar.in.tum.de/public_datasets/2022_arxiv_jung/). [colour] = read by us off a printed error map with its colour bar, good to about 1 cm; not a number the makers print.

- **P1:** H. Jung et al., "Is my Depth Ground-Truth Good Enough? HAMMER - Highly Accurate Multi-Modal Dataset for DEnse 3D Scene Regression", arXiv 2205.04565, 2022; supplement from p. 19.
- **P2:** H. Jung, P. Ruhkamp et al., "On the Importance of Accurate Geometry Data for Dense 3D Vision Tasks", arXiv 2303.14840, CVPR 2023; supplement from p. 13. Full author lists: part 2.

### (i) Sensors against the rendered truth
**No table compares a raw sensor with the rendered truth. Only error *maps* do, in metres and with a sign. In them, most walls and table fronts agree with both time-of-flight sensors to about 2 cm. Whether the sensor depth was aligned before the maps were made is not stated.**

**1. The maps:** P1 Fig. 6 (p. 10), Fig. 17 to 22 (p. 31 to 34); P2 Fig. 3 (p. 4) and Fig. 9 to 14 (p. 22 to 24). The bar runs from -.5 to +.5 m. Region: whole frame. Distance range: not stated.

**2. Sign:** no sentence defines it, but Fig. 17 does. The spot labelled "Depth measured as further distance" is blue, which is the negative side. **Negative = the sensor reads farther than the truth.**

**3. Values [colour], in cm: median (10th to 90th percentile)**

| Region, same room without objects | D-ToF, Fig. 17 | I-ToF, Fig. 19 | Active stereo, Fig. 21 |
|---|---|---|---|
| Left wall | -2.1 (-2.1 to -2.1) | not read | -1.3 (-2.4 to -.4) |
| Yellow wall, middle | -.5 (-.8 to -.5) | -.3 (-.5 to .0) | -3.9 (-6.7 to -2.1) |
| Right wall, farthest | .5 (.0 to 1.3) | 1.3 (1.0 to 2.1) | -11.9 (-17.9 to -6.2) |
| Front of the table | .0 (-.3 to 1.0) | 1.6 (1.3 to 2.3) | -1.0 (-1.3 to -.7) |
| Table top | far part -11.9 (-18.7 to -6.5); near part .0 (-.3 to .0) | -6.2 (-8.8 to -4.1) | left part -2.1 (-3.6 to .1) |

Second scene, with objects (P2 Fig. 3, lower part of each map): D-ToF -.3 (-2.6 to .3), I-ToF -2.6 (-10.9 to .3), stereo -1.6 (-4.6 to .0).

- The makers explain the table-top error by light that bounces several times (P1, sec. 5.1, p. 30 to 31) and the stereo error by distance (sec. 5.3, p. 33).
- **Our reading:** if the truth were too near by .17 ln or more, a surface it puts at 1 m would show -19 cm or a larger negative value, everywhere [calc]. The walls and table fronts do not. The table tops do lean that way, by 2 to 12 cm.
- **Three limits:** two scenes only; alignment not stated; and the two scenes are probably *not* in the benchmark copy (see ii).

**4. The tables compare networks, not sensors.** A network is *trained* on one sensor and tested against the truth. RMSE in mm; the metric has no sign; alignment not stated in either paper (searched: align, scale, median).

| Trained on | P1 Table 2 (p. 14) = P2 Table 2 (p. 6): Full / BG / Obj / Text. / Refl. / Transp. | P2 suppl. Table 1 (p. 14), "T. Seen": Full / BG / All objects |
|---|---|---|
| I-ToF | 113.29 / 111.13 / 119.72 / 54.45 / 87.84 / 207.89 | 77.99 / 57.10 / 133.46 |
| D-ToF | 77.97 / 69.87 / 112.83 / 37.88 / 71.59 / 207.85 | 93.31 / 79.89 / 123.97 |
| Active stereo | 72.20 / 71.94 / 61.13 / 50.90 / 52.43 / 87.24 | 88.30 / 88.24 / 75.21 |
| Rendered truth (P1 only) | 20.70 / 17.13 / 34.08 / 27.94 / 36.75 / 44.53 | 28.81 / 24.41 / 40.41 (P1, p. 39) |

Not copied: test scenes 1 to 3 and the Sq.Rel. columns (P1 p. 39, P2 p. 14); training and testing on the same sensor (P1 Table 3, p. 14); NeRF (P2 Table 3, p. 8). None of them scores a raw sensor.

**5. Was a rig sensor used to place the meshes? None is named.**
- Small objects: touched with a tool tip on the robot arm (P1, sec. 3.3, p. 8 to 9).
- Tables, chairs, background: "we use the handheld scanner to annotate the unreachable objects or background" (P1, p. 9). That is the Artec Eva, which is not on the camera rig. The fit ran in Artec Studio 10 (P1, p. 23).
- **One gap:** the poses were then "manually adjusted" until the rendering fitted "on each camera's image" (P1, p. 9). Whether depth images were among these is not stated.
- Camera poses come from the robot arm and its calibration (P2, Fig. 2 and sec. 3.1). No depth sensor is mentioned.

### (ii) Camera and scenes
**The camera is not settled. The release's only colour photos come from the polarization camera, but at another width.**

- **Camera:** Lucid Phoenix PHX050S1-QC (P2, sec. 3.1, p. 4). The makers say they aligned depth to it instead of to the sensors' own colour cameras (issue 7).
- **Size:** the makers state none. A user who opened the archive reports 832 high and **1088** wide for its rendered depth (issue 9, 14 August 2026, no reply). The benchmark's 1856x832 has the same height but not the same width. 1856x832 is not mentioned by the makers. MoGe's loader then resizes to 1664x832 ([hammer.json](https://github.com/microsoft/MoGe/blob/7ff472ddecc2f05fa2efc5396337b3e0de5f7247/configs/eval/benchmarks/hammer.json)).
- **Scenes (readme):** 13 scenes. scene2 to scene11 are for training, scene12 to scene14 for testing. **All 7 benchmark scenes are thus training scenes**; 6, 7 and 11 are missing.
- **Recordings (readme):** each scene has two trajectories (`sceneXX_trajX`), cut into "few continous sequences" (`sceneXX_trajX_X`), plus the same views without objects (`sceneXX_trajX_naked_X`). The number of sequences per scene is not stated, so 29 cannot be checked from the pages.
- **Paper numbering [our inference]:** Training Scene 1 to 10 would be scene2 to scene11, in order. One check fits: P1 Fig. 10 calls the kitchen of Test Scene 2 and 3 "scene 13". Then Fig. 17 to 21 show scene6 and P2 Fig. 3 shows scene7, judged by the objects in P1 Fig. 7 and 8. **Neither is in the benchmark copy.** Compare the photos before relying on this.
- **Set-ups:** 7 indoor areas, 6 tables, 4 chairs (P2, sec. 3.2, p. 5). Backgrounds are shared: by the pictures, the same kitchen appears in Training Scene 1 and 9 and in Test Scene 2 and 3 (P1, Fig. 6, 8, 9). In our numbering that ties scene2 to scene10.

### (iii) The release
**One zip of 170.5 GB, MIT licence, direct download, no login. No smaller parts are offered.**

- **File:** [_dataset_processed.zip](https://www.campar.in.tum.de/public_datasets/2022_arxiv_jung/_dataset_processed.zip), 170,457,339,555 bytes, last changed 9 May 2025 (server header only; nothing was downloaded). The server says it accepts byte ranges, so fetching single files out of the zip may work; not tried. Sizes per scene: not stated. A request for parts (issue 4) was closed without a reply.
- **Licence:** "published under MIT license and is free to use for commercial purposes" (project page). The code repository has no licence file.

| Item | In the release? |
|---|---|
| Camera pose per frame | Yes, 4x4 matrix from the robot arm (P1, p. 23 and 28). **Unit: not stated.** Hand-eye matrix as a file of its own: not mentioned |
| Raw sensor depth | Yes, for all three, each in its own view with its own rendered truth (P1, sec. 4.2 to 4.4), as 16-bit images, 1 step = 1 mm (issue 5) |
| The same, moved into the polarization view | Yes, ready-made, e.g. `polarization/depth_tof` (P1, Fig. 12 and 13; issue 9) |
| Intrinsics, extrinsics | Yes, per camera, e.g. `extrinsics/tof_to_pol.txt` (issue 9). Its direction and the pose convention are open questions there |
| Masks per frame | Yes. Codes in issue 8: table 180, wall 200, chair 220, glass 160 and so on |
| Meshes of objects, tables, rooms | **Not confirmed.** P2 Table 1 (p. 6) counts a "Dense Scene Mesh" among the truth data, but no file list names one |
| Empty-table frames | Yes, the `naked` recordings, same viewpoints |

**For a small fetch:** the zip's own file list would give every size and settle meshes, camera and recordings at once. It sits at the end of the file and is usually small. That is a download from the data archive, so it needs its own yes.

## Q-X29 feeding novelty
24 December 2026, first reader only. "Found none" means: not in the searches listed at the end. It does not mean new.

### Q1. Has anyone shown that the feeding flips verdicts between models?
**Partly. Published tables show the order of models changing with the input *size* and with a *wrong camera number* after cropping. We found nobody who shows it for crop, rotation or cut against whole photo with the camera handled correctly, and nobody who tests whether a baseline control flips.**

| Source | What it shows | What it does not show |
|---|---|---|
| L. Jiang, "Which Depth Estimator for Jetson AGX Orin?", arXiv 2610.27199, Oct 2026, sec. 6.1 and Table 3 (p. 5 to 6) | **Closest.** Metric error with the true camera, 10 Middlebury scenes. Smallest input: Depth Anything 3 12.3%, MoGe-2-L 19.2%. Full size: 54.9% and 24.4%. The order flips. The author names the cause: "the metric scale" | Size only, no crop. The author does not call it a change of ranking; that is our reading of the table |
| H. Kim, D. Lee, "Robust Monocular Depth Estimation Under Crop-Resize-Induced Intrinsics Mismatch", Electronics 15(10), 2180, May 2026, Table 5 | Crop and resize. UniDepth is best of seven when the camera is updated (.098) and last when it is not (.142). Depth Anything V2 goes from fifth to first | The flip comes from an outdated camera number, not from the picture. Models that take no camera are aligned first. The authors say the goal is not "a new leaderboard ranking" |
| "What the Averages Hide" [1], arXiv 2611.20518, sec. 4.1 (p. 5) | "The ranking depends on whether intrinsics are given": Depth Pro 2 leads with them, MA-PointMap without | About giving the camera, not about the crop |
| Same, App. C (p. 20) | Depth Pro 2 scores higher on original sizes than on the loader's: .950 to .958 (KITTI), .771 to .783 (HAMMER) | One model; no change of order reported |
| Depth Pro, arXiv 2410.02073, ICLR 2025, sec. 4 (p. 8) and App. C (p. 33) | For Metric3D "the crop size parameter strongly affects metric scale accuracy" | No table of it, no change of order |
| FoundationGeo, arXiv 2607.11588, App. D.1 (p. 25) | Says that one model can give "noticeably different results" depending on how papers crop, shrink or filter | No numbers |

**Safe wording:** "Input size and camera handling are known to change the order of models [Jiang; Kim and Lee; 1]. We found no study that does this for the crop and the rotation of the benchmark loader."

### Q2. Has anyone pointed out that loaders use the true camera in "unknown camera" runs?
**Partly. The code shows it openly and [1] describes the step. We found nobody who names it as a problem or measures its effect on runs without a camera.**

- **MoGe's loader, code** ([dataloader.py](https://github.com/microsoft/MoGe/blob/7ff472ddecc2f05fa2efc5396337b3e0de5f7247/moge/test/dataloader.py), commit 7ff472d): it reads the true camera (line 109), sets the crop from the true view (151 to 158), turns the photo to the true viewing axis (161 to 163) and re-samples it (198 to 204). [eval_baseline.py](https://github.com/microsoft/MoGe/blob/7ff472ddecc2f05fa2efc5396337b3e0de5f7247/moge/scripts/eval_baseline.py), lines 74 to 77: `--oracle` only decides whether the *model* also gets the camera. **So photos are prepared with the true camera in both kinds of run.** The guide (docs/eval.md) does not mention this.
- **MoGe paper**, arXiv 2410.19115, sec. 4.1 (p. 6), on its test of the viewing angle: "All input images are undistorted with a centered principal point." Stated as a fact, not as a limit.
- **[1]**, p. 17: the loader "reprojects every image to a view with the principal point at the centre"; p. 19: so every model gets a centred one. The paper uses this loader for its runs with *and* without a camera. We found no remark that the true camera thereby enters the second kind.
- **FoundationGeo**, p. 25: takes over the MoGe protocol. No remark on this found.
- **Other loaders:** DUSt3R crops around the true principal point ([base_stereo_view_dataset.py](https://github.com/naver/dust3r/blob/4c24a6ebf04809f2cfe59915e51779c8984aaa40/dust3r/datasets/base/base_stereo_view_dataset.py), lines 137 to 157). MapAnything has the same step as an option, off by default (`principal_point_centered`).
- **Counter-example:** Depth Pro (p. 33) feeds ETH3D as "raw images without any post-processing" and says this fits the zero-shot idea best. It thinks this is why its ETH3D numbers differ from UniDepth's.
- **Not checked:** the loaders of UniDepth, Metric3D and Depth Anything 3. UniK3D was only looked at in part: its KITTI crop is a fixed window that uses no camera.

### What was searched
- **Nine web searches**, no limit on year or venue: benchmark protocol and preprocessing against ranking; cropping robustness and shift of the principal point; true camera in loaders and unfair comparison; test-time size against ranking; view change by crop or zoom; loader that centres the principal point; Eigen and Garg crop against ranking; cropped against full KITTI photos (the thorough mode); critique of "calibration-free" tests.
- **MoGe's GitHub issues** for "principal point" and "evaluation intrinsics": no title on this topic; the threads were not opened.
- **Also searched by keyword, nothing on this found:** BenchDepth (2507.15321), the survey 2609.01172, AerialMetric (2606.29716), Spencer et al. (2208.01489), Metric3D v2 (2404.15506).
- **Not done:** papers behind a paywall, theses, blogs, and papers that cite the ones above.

## Q-NYU-scenes
24 December 2026, first reader only. The files below were read in memory to check them; none was saved. The official `nyu_depth_v2_labeled.mat` (about 2.8 GB) was not opened.

**Found: two small files with plain links and no form. One gives the scene name of all 1,449 photos, the other is NYU's own test split. Their order fits the labelled set in every check we could make. The scene list is a third party's copy and has no licence.**

| File | What it holds | Bytes | sha256 |
|---|---|---|---|
| [scenes.csv](https://raw.githubusercontent.com/JonasFrey96/ASL/c8a71049515072b7287ff4c5270d7a7389d32ace/cfg/dataset/nyu/scenes.csv) (GitHub, JonasFrey96/ASL, commit c8a7104) | One header line, then 1,449 scene names | 21,194 | `ca2e03f935e2caab41db8ff8bc657012aae6b6acaa98b6b519a1069ae54a18b7` |
| [splits.mat](https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat) (NYU server) | `trainNdxs` (795) and `testNdxs` (654) | 2,626 | `6e081404491a8bfba2f066beaa9713ef6046f9007aa5f799f2a350506a580cee` |
| [rawRgbFilenames.csv](https://raw.githubusercontent.com/JonasFrey96/ASL/c8a71049515072b7287ff4c5270d7a7389d32ace/cfg/dataset/nyu/rawRgbFilenames.csv) (same commit; optional) | Raw folder and file name of each photo | 71,779 | `cd2ae023634cc25feaea9061cc7e8690c3bce7fedec25c59f82e16ecfadf86e0` |

### How to join them
- **The official split counts from 1** (1 to 1449). Index *i* is data row *i* of scenes.csv, the header not counted.
- **The benchmark's photo names count from 0.** `NYUv2/00357` is official index 358. Checked on the 64 different photo numbers that appear in our own result files: all 64 are test photos when counted from 0, only 30 when counted from 1.
- So with the header removed and rows counted from 0, **the photo number is the row number**.

### How sure is the order?
**Very sure, but by checks from outside, not by reading the official file.**
1. The list has 464 different scene names. The [official page](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) says 464 scenes.
2. With the official split, no scene is in both train and test. Shift the list by one row and 220 scenes are in both.
3. An independent list ([STD2P](https://github.com/SSAW14/STD2P/blob/HEAD/config/nyud2_folder.txt), 1,449 raw folder names) agrees with rawRgbFilenames.csv on all 1,449 rows.
4. The test list of [BTS](https://github.com/cleinc/bts), whose script reads the official file, gives a room type per photo. It agrees with sceneTypes.csv, from the same folder as scenes.csv, on all 654 photos. In that folder, type and scene name fit together on all 1,449 rows.
5. BTS also carries a copy of `splits.mat` that is identical byte for byte.

### What it means for place units
- **The 654 test photos come from 215 scenes**: 1 to 11 photos per scene, median 3.
- **Use the scene name, not the raw folder.** One scene can be filmed in several parts (`living_room_0086a`, `living_room_0086b`), so the test photos come from 234 raw folders but only 215 scenes.
- **A scene is a room, not a building.** The page does not say which rooms belong to the same home or office. Nothing found that does.
- **One shop may be on both sides of the split.** Test scene `bookstore_0001` and train scenes `bookstore_0000` and `bookstore_0002` all come from raw folders named `bookstore_0001` plus a letter. This matters only if train photos are used too.

### Licence
- **Scene list:** the repository has no licence file, so there is no permission to republish it. Counts and groupings made from it can be reported; do not put the file itself into a release.
- **NYU page:** no licence line found. It asks users to cite N. Silberman, D. Hoiem, P. Kohli, R. Fergus, "Indoor Segmentation and Support Inference from RGBD Images", ECCV 2012.
- **For the paper:** cite NYU for the scene names and the split. If the official file is on the cluster, its `scenes` field gives the same names from the source, and comparing it with this list would settle the order for good.
- A small copy *with* a licence was not found (GitHub code search and one web search).

## Q-ML1 Datasets as the unit of evaluation
25 December 2026. One reader and one checker per part, all sources opened. The tables of part 3 and the passages of Agarwal, Kornblith and Ranario were read a third time. Pages are those of the version named.

### 1. Citations for datasets as the sampling unit
**Yes, the point is well established and citable. Two of the three remembered papers need care: Agarwal et al. keep the tasks fixed in their main method, and "The Benchmark Lottery" gives no statistical model.**

| Source | What it supports | Limit |
|---|---|---|
| **J. Demšar**, "Statistical Comparisons of Classifiers over Multiple Data Sets", JMLR 7:1-30, 2006 | The sample size is the number of datasets, not of examples (sec. 3, p. 5; p. 26 to 27). Prefers Wilcoxon and Friedman tests to a t-test over datasets (p. 6 to 11) | Assumes independent datasets; does not say what population they come from |
| **A.-L. Boulesteix, R. Hable, S. Lauer, M. J. A. Eugster**, "A Statistical Framework for Hypothesis Testing in Real Data Comparison Studies", The American Statistician 69(3):201-212, 2015 | **Closest to a t interval over sets.** Datasets are random draws from a field of application; paired t-test with J-1 degrees of freedom for J datasets (report version, sec. 3, p. 13 to 17) | Read as Technical Report 136, LMU Munich, 2013. The authors admit that random drawing is questionable in practice |
| **G. Corani, A. Benavoli, J. Demšar, F. Mangili, M. Zaffalon**, "Statistical comparison of classifiers through Bayesian hierarchical modelling", Machine Learning 106(11):1817-1837, 2017 | A model of datasets as a population; asks who wins on the *next* dataset (arXiv 1609.08905v3, p. 3 to 6) | Needs per-dataset uncertainty as well |
| **A. Benavoli, G. Corani, J. Demšar, M. Zaffalon**, "Time for a Change", JMLR 18(77):1-36, 2017 | The same idea as a tutorial (sec. 4.3, p. 27 to 29) | As above |
| **S. Kornblith, J. Shlens, Q. V. Le**, "Do Better ImageNet Models Transfer Better?", CVPR 2019 | **Computer vision.** 16 networks on 12 datasets, error bars over datasets, t-test over datasets (sec. 3) | Image classification, not depth |
| **E. Ranario et al.**, "Open-weight vision-language models remain unreliable for agricultural image understanding across 372 datasets", arXiv 2512.15977v4, 2026 | **Computer vision.** Bootstrap over datasets, meant for "a different set of datasets of the same kind" (p. 8) | Preprint |
| **M. Dehghani et al.**, "The Benchmark Lottery", arXiv 2107.07002, 2021 | The choice of tasks changes the winner: 6 different top models over the 70 ways to take 4 of 8 SuperGLUE tasks (p. 6) | arXiv only. Descriptive, no interval over datasets |
| **R. Agarwal et al.**, "Deep Reinforcement Learning at the Edge of the Statistical Precipice", NeurIPS 2021 | Only App. A.5 (arXiv v4, p. 22) resamples tasks, and finds much wider intervals | **The main method resamples runs with the tasks fixed (p. 5 to 6). Do not cite it for tasks as units without naming the appendix** |

- **The objection to name:** C. Drummond, "Machine Learning as an Experimental Science (Revisited)", AAAI Workshop 2006, says that the usual benchmark sets are not a random sample of anything.
- **A trap with few sets [calc]:** with 5 datasets an exact two-sided sign or Wilcoxon test cannot go below p = .0625, with 7 sets not below .0156.

### 2. Does any metric-depth paper report an interval or a rank over datasets?
**Rank: yes, it is common. Interval or test with the datasets as the sample: found in none, for metric or for relative depth.**

- **Average rank over datasets, metric depth:** Depth Pro (Table 1, p. 8), Depth Pro 2 (Tables 2 and 3, p. 9), MetricAnything (Tables 3, 5, 6), MoGe-2 (Table 2), MoGe-3 (2607.17967, Table C.1), FoundationGeo (Table 2), IntriAdapt (2610.24607, Table III). For relative depth it is older, e.g. MiDaS (Table 11).
- **None of them prints a spread, an interval or a test for that rank.** In MoGe-2 the rank averages dataset-and-metric pairs, not datasets.
- **Closest interval:** "What the Averages Hide" (2611.20518, p. 5 and 18) gives a 95% interval for a mean over 7 datasets, e.g. MoGe-3 with the camera 7.7% [4.4, 11.3] failures. It redraws scenes or photos *inside* the 7 fixed datasets, so it does not say what a new dataset would give.
- **Safe wording:** "Metric-depth papers average scores or ranks over datasets; we found none that gives an interval with the datasets as the sample." Based on more than 40 opened papers and general web searches, not on a full search of arXiv.

### 3. How many datasets with raw-metre scores?
**Main papers together: 16 datasets, 10 of them outside the seven benchmarks. Only 7 of those 10 are real recordings, and 5 or 6 are independent of the seven. That is far below 15.**

| Paper | Sets | Main-paper tables | Which |
|---|---|---|---|
| UniDepthV2 (2502.20110) | 10 | I to III, p. 7 to 8 | SUN RGB-D, iBims-1, TUM RGB-D, ETH3D, Sintel, DDAD, nuScenes, HAMMER, Booster, FLSea. NYUv2 and KITTI only after training on them |
| UniK3D (2503.16591) | 1 | 1, p. 6 | Stanford-2D3D, by a point-cloud score. The other sets appear only as group averages, and its depth score is aligned to the truth first |
| Depth Pro (2410.02073) | 6 | 1, p. 8 | Booster, ETH3D, Middlebury, nuScenes, Sintel, SUN RGB-D |
| MetricAnything (2601.22054) | 9 | 3 to 6, p. 11 and 15 | Depth Pro's six, plus KITTI, iBims-1, DIODE |
| Depth Pro 2 (2611.26603) | 11 | 2, p. 9 | iBims-1, Middlebury, Booster, HAMMER, ETH3D, DIODE, KITTI, nuScenes, Sintel, Spring, DyDToF |

- **Outside the seven, real (7):** nuScenes, Booster, Middlebury, FLSea, Stanford-2D3D, TUM RGB-D, SUN RGB-D.
- **Outside the seven, synthetic (3):** Sintel, Spring, DyDToF.
- **Not independent:** 654 of the 5,050 SUN RGB-D test photos are NYUv2 photos. TUM RGB-D uses the same kind of sensor as NYUv2.
- **With the supplements:** 26 sets, 19 outside the seven, 14 of these real. The added real ones are ScanNet++, ADT, KITTI-360 (sister set of KITTI), ApolloScape, Waymo, ARKitScenes and ScanNet. Several appear only in ablations or with the true camera given.
- **"Raw metres" is our reading** for UniDepthV2, Depth Pro and MetricAnything: none says in one sentence that nothing was aligned; the column names and the size of the errors show it.
- **The papers do not agree on models, camera input or test photos.** The numbers cannot simply be pooled across papers.

## Q-ML2 NYUv2 labels and object heights
25 December 2026. **Dropped by the team lead while running. This is what was already found; the heights had one reader and no checker.**

- **Labels:** yes, all 1,449 photos (so all 654 test photos) have class and object maps, in `nyu_depth_v2_labeled.mat`, fields `labels` and `instances` ([NYU page](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)); 2,972,037,809 bytes. Not every photo *shows* a table, counter or door; no published count was found.
- **Class names:** `table`, `desk`, `counter`, `door` and `floor` exist. **There is no "dining table"**: `table` mixes kinds, only `coffee table` and a few others are separate ([classMapping40.mat](https://github.com/ankurhanda/nyuv2-meta-data)).
- **Smaller file:** `labels40.mat` in the same repository, 14.5 MB, 40 classes, no separate objects, no licence. The benchmark's own NYUv2 copy has no labels.
- **Heights:** measured spreads are scarce. Kitchen counters 36 in and dining tables 28 to 30 in are conventions. Home doors are 80 in, with 84 and 96 in also sold. Only office desks had a US survey (mean 27.8 in, SD 1.7 in, 1990s).

## Q-X18S1
25 December 2026. One reader and one checker per part. The checkers confirmed 93 of 109 statements, corrected 14 and could not check 2. The corrections are used below. "Not found" means our searches did not show it, not that it does not exist. [calc] marks our own arithmetic.

### 1. Error against k metric points per frame
**Yes, many papers sweep k down to 1–5 points. A frozen *metric* model corrected by exactly one scale from 64 or fewer measured points was not found, and neither was that set-up against both a known-intrinsics and a calibrated baseline.**

| What is corrected | Paper | k and result |
|---|---|---|
| Trained completion network | Depth Prompting, CVPR 2024, [2405.11867](https://arxiv.org/abs/2405.11867), Table 1 p. 6 | NYUv2, k = 200/100/32/8/4/1: RMSE .144/.178/.247/.367/.383/.404 m |
| Trained completion network | Huynh et al., ICCV 2021, [2012.10296](https://arxiv.org/abs/2012.10296), Table 1 p. 5, Fig. 5 p. 6 | NYUv2, k = 0/2/32/200: REL .128/.109/.057/.015; plot starts at k = 1 |
| Trained completion network | Also k = 5: SpAgNet [2212.00790](https://arxiv.org/abs/2212.00790), SparseDC [2312.00097](https://arxiv.org/abs/2312.00097), OGNI-DC [2406.11711](https://arxiv.org/abs/2406.11711) | k = 5 to 500 |
| Frozen **relative** model, scale and shift per frame | OMNI-DC, [2411.19278](https://arxiv.org/abs/2411.19278), supplement Table f p. 16 | Depth Anything V2 on NYUv2, k = 500/200/100/50/5: REL .061/.061/.062/.063/.136 |
| Frozen **relative** model, underwater | SPADE, [2510.25463](https://arxiv.org/abs/2510.25463) | k = 4, AbsRel .086; one scale only, from two lasers of known spacing, .171 |
| Frozen **metric** model, scale **and shift** per frame | Jeong et al., ICCV 2025, Table 3 p. 9449 | UniDepthV2, NYUv2, k = 500 only: MAE .123, RMSE .216 m |
| Frozen **metric** model, aligned per frame | CAPA, [2602.14751](https://arxiv.org/abs/2602.14751), Table 1 p. 5 | k = 100 (10 % corrupted): UniDepthV2 2.7 % and MoGe-2 3.3 % AbsRel on ScanNet |
| Frozen **metric** model, rescaled per frame | TanDepth, [2409.05142](https://arxiv.org/abs/2409.05142), Table IV p. 12 | UniDepth with given intrinsics against about 335 elevation-map points, aerial: AbsRel .581→.047, .513→.046, .353→.159 |

- **Closest to a known-intrinsics baseline:** TanDepth. It has no k sweep, and its points come from a terrain map, not a sensor.
- **Closest to a fixed-calibration baseline (relative models only):** Marsal et al., [2412.14103](https://arxiv.org/abs/2412.14103), Table IX p. 7. NYUv2 AbsRel is .142 with fixed parameters, .063 with 1 LiDAR beam and .039 with 16. **On KITTI one beam is worse than the fixed parameters** (.152 against .106). RadarCam-Depth, [2401.04325](https://arxiv.org/abs/2401.04325), Table V, also compares per-frame with constant.
- **A metric model can beat few points.** In the OMNI-DC table, Depth Pro without any points has REL .062, better than every point-using method at k = 5. The paper contradicts itself on whether Depth Pro was aligned (main text p. 6 against supplement p. 19); the constant numbers fit "not aligned".
- **Neighbour:** in CAPA (Table S5 p. 15) plain alignment of the multi-view model VGGT stays at 2.1 % from 50 to 2,500 points.

### 2. Phones and photo metadata
**Yes: iPhone Pro photos usually store an autofocus distance that uses the range sensor. No accuracy study of that value was found, and its unit is not documented.**

| Sensor | Devices | Stated or measured accuracy |
|---|---|---|
| Apple LiDAR | iPhone 12 Pro to 18 Pro (and Pro Max); iPad Pro 11-inch from 2nd and 12.9-inch from 4th generation, 13-inch M4 and M5 ([iPhone list](https://support.apple.com/en-us/guide/iphone/aside/iphc07537a89/ios), [iPad list](https://support.apple.com/en-gb/guide/ipad/aside/ipad8a95fdc0/ipados)) | Flat target, iPad Pro 2021: 0.5–2 % too short at 1–5 m, noise 1–2 mm (Zea and Hanebeck, JAIF 17(2), 2022, Fig. 8, read off the plot). Real rooms: median error 1–5 cm to 3 m, 20–54 cm at 5–7 m ([2611.30166](https://arxiv.org/abs/2611.30166), Table 1 p. 5) |
| Laser autofocus, several zones | Pixel 8 Pro and later Pro and Pro Fold models ([Google](https://support.google.com/pixelphone/answer/7158570)); part not named | ST's 8×8 parts: ±5–6 % in the dark, ±5–14 % in bright light (5 klx); white target to 2–4 m dark, 0.5–1.55 m bright (VL53L5CX, L7CX and L8CX datasheets) |
| Laser autofocus, one zone | Pixel 8 and 9; Galaxy S21 Ultra lists laser autofocus, zones not given | ST VL53L3CX: ±2.5–5 % indoors, ±7–10 % outdoors; white target to 3.1 m indoors, 1 m outdoors |

- **At 10 m, none of the phone-class sensors above gives a usable reading.** iPad LiDAR depth beyond 5 m is filled in by a learned model (Zea and Hanebeck).
- **The tag is Apple MakerNote 0x0038, `AFMeasuredDepth`**, with a confidence in 0x003D. ExifTool's own table says "from the time-of-flight-assisted auto-focus estimator" ([source](https://github.com/exiftool/exiftool/blob/master/lib/Image/ExifTool/Apple.pm), read by us).
- **Our small tally of public photo pages** (a convenience sample): all 35 iPhone Pro photos that had MakerNotes carried it, and none of 43 non-Pro did. Eleven more Pro photos had no MakerNotes. Four of the 35 were front-camera photos, so it is not only the rear LiDAR.
- **Do not use the value as a true distance yet.** Centimetres is only our inference. Two confident readings of about 7,415 look impossible.
- **The standard EXIF `SubjectDistance` is normally a lens-focus estimate.** Android's reference code writes 1 / focus distance in dioptres. The EXIF standard does not say how it must be measured.
- ExifTool decodes no laser or ToF distance for Google, Samsung, Canon, Nikon or Sony. Most social sites strip metadata; downloads of the original file keep it.

### 3. Multizone sensors: which echo, and pointing error
**ST's VL53L5CX, L7CX and L8CX report one distance per zone by default, the *strongest* echo, not the nearest.** Closest-first and up to 4 echoes are options, and two echoes must be at least 600 mm apart ([UM2884](https://www.st.com/resource/en/user_manual/um2884-a-guide-to-using-the-vl53l5cx-multizone-timeofflight-ranging-sensor-with-a-wide-field-of-view-ultra-lite-driver-uld-stmicroelectronics.pdf) §4.9–4.10 p. 11, UM3038, UM3109; the driver's default bytes agree).

| Part | Default output | Histogram |
|---|---|---|
| ST VL53L7CH, L8CH | as above | yes, compressed, per zone (TN1527, DS14310) |
| ST VL53L3CX, L4CX (one zone) | up to 4 echoes, nearest first, 80 cm apart | L4CX driver has a histogram structure |
| ST VL53L1X, L4CD (one zone) | one distance | none found |
| ams TMF8820/21/28 | closest and second closest per zone | yes, 128 bins (DS000693, AN001015) |

- **At a depth edge inside a zone the VL53L5CX blends.** Boards 200–350 mm apart gave a smooth mix of the two distances; 500 mm or more gave a sharp jump (Kalvodova and Zalud, CDSR 2026, paper 148, Table 1, Figs. 4–5).
- **Typical pointing error between a cheap ToF module and a phone camera: not found.** The nearest numbers:
  - VL53L1X optical centre ±2 SPADs, about ±2.4° per axis [calc]; the value is stored in each part (DS12385 Table 6 p. 12).
  - Repeatability after calibration: 0.61° and 3.2 mm for a VL53L3CX on a robot arm (Sifferman et al., RA-L 2022, Table II p. 7).
- **Size of the effect [calc]:** 1° moves the spot 1.7/5.2/17.5 cm at 1/3/10 m, about 9 px in a 640 px wide photo with a 65° view. Calibrate each device.

## Q-X31a DIODE: axis depth or range along the ray?
25 December 2026, one reader; paper, website, devkit code and its 20 public issues.

1. **Not stated by the makers.** The only line about the file is "Depth ground truth with the same resolution as the images." ([devkit README, line 36](https://github.com/diode-dataset/diode-devkit/blob/8b1765b7d801a5f5e2877c434ffe164e62ce8c90/README.md#L36); same on [diode-dataset.org](https://diode-dataset.org/)). The devkit loads the file with no conversion (`diode.py`, lines 116–117), and none of the 20 issues or the makers' replies settles it. One reply says camera and LiDAR share one centre ([issue 4](https://github.com/diode-dataset/diode-devkit/issues/4)), so only the camera matrix is needed to convert between the two.
2. **The paper leaves it open.** [1908.00463](https://arxiv.org/abs/1908.00463) §3.2 p. 4 gives each pixel a robust mean of the "depth" of the scan points whose rays lie closest to the pixel's ray. It never defines that depth and mentions no projection onto the camera axis. That *hints* at range along the ray, but this is our inference, not a statement.

## Q-X31b Did MoGe convert DIODE depth for its benchmark files?
25 December 2026, one reader; MoGe repository at [7ff472d](https://github.com/microsoft/MoGe/tree/7ff472ddecc2f05fa2efc5396337b3e0de5f7247) with its full history, both papers, data card. `DIODE.zip` was not opened.

1. **Unknown: the code that wrote the DIODE files is not public.** In the repository and its history DIODE appears only in evaluation config files. The stated steps are: 771 validation images (325 indoor, 446 outdoor) at the original 1024×768, and depth removed near object edges ([2410.19115](https://arxiv.org/abs/2410.19115), suppl. B.2, pp. 17–18); and the field of view corrected ([data card](https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation), which points to [DIODE issue 20](https://github.com/diode-dataset/diode-devkit/issues/20): 42.3°×32.4° instead of 60°×45°). No axis/ray conversion, crop or unit change is mentioned for DIODE.
2. **MoGe reads the file as axis depth (z).** The loader turns `depth.png` into points with the camera matrix ([dataloader.py](https://github.com/microsoft/MoGe/blob/7ff472ddecc2f05fa2efc5396337b3e0de5f7247/moge/test/dataloader.py#L190), lines 89 and 190), and the paper defines depth as the Z-coordinate (p. 18). So if DIODE's files hold ray range and were not converted, MoGe's DIODE truth is too large away from the image centre (inferred). Issue 20 fitted the new field of view by making room corners square and does not say which depth convention it assumed.
