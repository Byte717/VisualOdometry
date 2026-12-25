# Data, ground-truth quality, benchmark comparability

Reader digest for the team lead, written 2026-12-24 from repo files plus the dataset-scout transcript (`tx_a38c4b9b`, timestamps there are UTC; converted to EST below). Read-only digest: nothing was run apart from counting set and place labels in `research_autonomy/results/dimed_errors/errors_44runs.npz` (no scores read). Paths are repo-relative unless absolute. "Owner" = human owner; "lead" = lead session `local_94896277…` (an agent); "scout" = dataset session (an agent). `notes/` = side-session notes folder `/Users/<owner>/Library/Application Support/Claude/side-session-notes/local_94896277-747d-4bbe-b614-4a9377ad4f58/` (outside the repo).

Tags: [ESTABLISHED] measured + reviewed/recounted; [MEASURED] single pass; [HYPOTHESIS]; [OPEN]; [STOPPED-not-negative]; [PARKED-not-tested]; [KILLED].

## 1. Bottom line
All public benchmarks we score on are exposed and few-place (HAMMER 7, DIODE 6 scenes, ETH3D 10 usable places), so on the 7-set average no model gap under 10% stands out from chance; only KITTI+NYUv2+DDAD resolve gaps down to 5.4% (X15, "in between") [ESTABLISHED]. Ground-truth checks: DIODE's true lens is ~1336x1321 px, not the makers' 887x927 (X15, measured on MoGe's copy of the photos; makers' files holding the same pictures not checked) [ESTABLISHED]; a two-reader overlay check passed only NYUv2, iBims-1, DIODE and could not judge the other seven sets, and is blind to errors along the ray (X14) [ESTABLISHED]. The only two open, fresh, laser sets with 70+ places (MAN TruckScenes, Wanderland) have photo-to-laser misregistration in the makers' own data, so the main fresh-data test (claim 1) was stopped by the owner and is NOT TESTED (D112, D131) [STOPPED-not-negative]. No open fresh set currently has 70+ places AND proven photo-laser fit; best replacement is SYNS (needs owner account; places already public as the MDEC challenge test set) + New England forest scans (on disk), ~112-125 places, mostly outdoor/green; fit only claimed in documents, must be measured on sacrificed scenes (`notes/FIT_FROM_DOCUMENTS.md`, `DATASET_CANDIDATES.md` SYNS entry). Separating truth error from shared model error needs sets with two independent metric sources on the same images; the archive records few (MuSHRoom, ARKitScenes, EgoWalk, Pumpire-6k, OctoSense, TruckScenes-vs-photo-geometry) and has measured the disagreement only for EgoWalk (3-15%), MuSHRoom device-vs-laser scale (up to 2.08%) and TruckScenes height (4.4 cm) (Appendix B).

## 2. Timeline (EST)
| When | What | Id / source |
|---|---|---|
| 2026-12-22 | iLab ilab3 env; parity vs DIMED published runs (R1.0) | `research_autonomy/RESOURCE_LEDGER.md`, `DATASET_PROVENANCE.md` |
| 2026-12-23 | Gate 1 scored once on ZEDD, RELLIS-3D, FIORD (fresh then, now spent): PASS | `research_autonomy/experiments/R2/GATE1_RESULT.md` |
| 2026-12-23 | Gate 2 (ETH3D, ARKitScenes, Argoverse 2 multi-view pooling): not passed | `experiments/R2/G2_RESULT.md` |
| 2026-12-23 | Scout session started (brief `context/DATASET_SESSION_BRIEF.md`); batches 1-3 accepted | D27, D28, D36, D41 |
| 2026-12-23 | SANPO out of training (may meet Wanderland, NYC); EgoWalk scale disagreement found | D31 |
| 2026-12-23 | Wanderland = 105 60-min groups; Ropedia Xperience 2 kept closed (56 groups) | D49 |
| 2026-12-23 13:16-13:31 | Ruler (truth-error) scenes fixed; "seen before registration leaves the list" rule; 75 truck places in 55 cells | D55, D57, D59 |
| 2026-12-23 15:19 | `DATASET_CANDIDATES.md` final (scout); entries for TruckScenes/Wanderland corrected 22:28 | file header, D112 |
| 2026-12-23 21:27 | Locked ETH3D scenes: averages containing them were seen; no single-scene score seen | D104, `notes/EXPOSURE_benchmark_check.md` |
| 2026-12-23 22:06 | Owner approves benchmark check "Yes, after those" (after main + multilevel tests) | `experiments/X15_benchmark_check/PLAN.md` |
| 2026-12-23 22:26 | Dry run of main test: misfit is in makers' data of both fresh sets; no repair without owner | D112 |
| 2026-12-23 22:40 | Scout: documents-only search for sets with provable fit -> SYNS + New England | `notes/FIT_FROM_DOCUMENTS.md` |
| 2026-12-23 23:15 | Lead advises stopping main test; TruckScenes laser ~4.4 cm too low | D117 |
| 2026-12-24 ~11:41 | Owner: "One repair trial" (one measured repair, scenes never scored, 5-15 GB) | D129, `context/driver/OWNER_2026-12-24.md` |
| 2026-12-24 12:42 | Repair trial halted before any new scene | D130 |
| 2026-12-24 ~13:31 | Owner: "Stop the test" -> claim 1 NOT TESTED; both fresh sets closed to depth models | D131, `context/driver/OWNER_2026-12-24.md` |
| 2026-12-24 14:43-14:53 | X14 (old truth overlay check) counted twice + lead recount | D134-D136, `experiments/X14_old_truth/RESULT.md` |
| 2026-12-24 15:29 | Owner to scout: "Yes, start" (re-asked because main test ended without result) | scout transcript |
| 2026-12-24 15:32 | Questions posted to makers (TruckScenes issue 32, Wanderland issue 10), owner: "Post them" | D138 |
| 2026-12-24 15:55 | X15 rules frozen; lens + gaps run; blind recount agrees | `experiments/X15_benchmark_check/FROZEN.txt`, `RESULT.md` |
| 2026-12-24 16:39-16:44 | Paper draft 6: DIODE lens fixed; 10.0% known-K gain "on the edge", not claimed | D139, D140 |

## 3. Established / measured results
| Claim | Number (protocol as stated) | n | Tag | Source |
|---|---|---|---|---|
| DIODE true lens | photos give fx 1336 (1337 by 2nd method), fy 1321 px (~42x32 deg); makers' 887x927 px: 0% of pairs within 5%; MoGe-copy 1321x1322: 100% within 5%; median miss sideways 153 vs 5.3 px, up-down 138 vs 0.2 px | 607 usable of 675 rotation pairs, 6 scenes, 771 photos (68 pairs dropped for too few matches, all indoor) | [ESTABLISHED] (blind recount, lead recount) | `experiments/X15_benchmark_check/RESULT.md` §1, D139 |
| Verdict wording | "L1321, within 5%", not "exact" (sideways miss 5.3 > 3 px); 3rd candidate EVEN fails (0.3%) | same | [ESTABLISHED] | X15 `RESULT.md`, scout fact-check |
| New DIODE work uses fx 1336, fy 1321; old code/results not edited | rule | - | lead decision | D139 |
| Paper's known-K gain | 7 exposed sets, raw size error, photos equal within a set: "avg of five beats MoGe-2 by 10.0% [0.8, 17.4], camera known" (paper now prints [.6, 17.4], newer draws, N525/D140); not shown without DIODE (5.9% [-5.8, 14.7]) nor without ETH3D, iBims-1 or DDAD; after 1.2% width fix single-seed lower ends -.05 to .96 -> "on the edge", not claimed. Unknown-K gain 33.3% [27.2, 38.9] survives dropping any one set. Fitted constant (4.2%) not shown without KITTI, iBims-1, DDAD, DIODE or HAMMER | 7 sets, place bootstrap; width fix 10 seeds | [ESTABLISHED] | X15 `RESULT.md`, D139, D140, `reports/PAPER_DRAFT.md` |
| DIODE scenes as places | 20 scans = 6 scenes; with scenes as places "five of 18 runs become four" | 6 | [ESTABLISHED] | D139 |
| Gap resolution, 7 exposed sets | size error (photo-level ln scale), camera unknown, raw, DIMED published runs: median smallest visible gap 13.7%; pairs resolvable <5%: 0/28; <10%: 5/28; gaps > chance 19; smallest > chance 10.4% | 8 models, 4,325 photos, place bootstrap | [ESTABLISHED] | X15 `RESULT.md` §2, `pairs.csv` |
| Gap resolution, KITTI+NYUv2+DDAD | same protocol: median 7.3%; <5%: 1/28; <10%: 27/28; > chance 25; smallest 5.4% | 3 sets | [ESTABLISHED] | same |
| X15 verdict | "in between". Solid 9 pairs (MetricAnything > MoGe-2, MoGe-3; all 7 others > Depth Pro); likely 7 (scout fact-check: 17 survive both runs; FoundationGeo vs UniDepthV2 sorted out by NYUv2 flip); not shown 12; UniDepthV2 7th on 7 sets, 3rd on 3 sets | 28 pairs | [ESTABLISHED] | X15 `RESULT.md`, scout transcript (fact-check) |
| Where the uncertainty comes from | HAMMER, DIODE, ETH3D (7, 6, 10 places) cause ~80% of 7-set-average uncertainty | - | [MEASURED] post hoc, not in rules | X15 `RESULT.md`, `after.py` |
| Wrong metres flip ranks? | doubts KITTI 1% (own reading), NYUv2 3.5% (published, other sensors of type), DIODE 4% (if ray, at 1321; 8% at 887): 0 of 19 gaps flip (7 sets; KITTI would need >=9%); 1 of 25 flips on 3 sets (FoundationGeo vs UniDepthV2 at NYUv2 3.0%) | - | [ESTABLISHED] | X15 `RESULT.md` §3, `RULES.md` |
| Sets with no truth-doubt figure | DDAD, iBims-1, ETH3D, HAMMER: 7 sets, first likely pair flips if all four wrong by 7%, first solid pair at 23%; 3 sets: DDAD 9% | - | [ESTABLISHED] "cannot be judged" | X15 `RESULT.md` §3 |
| X14 overlay check (does filed depth lie on the photo?) | fits: NYUv2, iBims-1, DIODE; cannot be judged: KITTI, DDAD, RELLIS-3D, ETH3D, HAMMER, ZEDD, FIORD; does not fit: none | 80 photos + 40 planted + 10 made-up; 2 readers x 130 drawings | [ESTABLISHED] (2 counts + lead recount) | `experiments/X14_old_truth/RESULT.md`, `result/table.txt`, D135 |
| X14 power | planted size-1 faults found 24/40 readings, double size 35/40; readers agree 123/130; both missed same 8/40 -> "close to one witness"; KITTI/DDAD size 1 (~6 px) found 2 of 4 | - | [ESTABLISHED] | X14 `RESULT.md`, `table.txt` |
| X14 sizes that matter | truth scatter S that alone explains the place part, and up-down px giving S: KITTI .046/5.9 px; DDAD .034/5.5; RELLIS .039/8.5; ETH3D .041/36; FIORD .076/50; NYUv2 .053/55; DIODE .047/>96; HAMMER .15/>96; iBims .13/>96; ZEDD .29/>96 | 24 left-out photos per set | [MEASURED] | `experiments/X14_old_truth/SPEC.md` §1 |
| X14 blind spots | cannot see wrong distance along the ray (range error, ray-vs-axis, our FIORD scale), nor misfit where no edge | - | [ESTABLISHED] by design | X14 `SPEC.md` §1, `RESULT.md` |
| RELLIS-3D near fail | 3/13 photos wrong by both readers (2 in 2nd count); share 1.86 (2nd count .31; border .25); only 1/4 planted found each | 13 | [MEASURED] | X14 `RESULT.md` |
| TruckScenes misfit | photo later than stamp: +30, +20, 0 ms (judge), lead +47, +15, +2 ms; sideways misfit 3-6 px mean, max 31 px near things in the two late scenes (0.5 px in the 0-ms one) | 3 scenes | [ESTABLISHED] for these scenes | D112, `experiments/X6_claim1/fault_hunt/trucks_judge.md` |
| TruckScenes laser height | laser ~4.39 [3.84, 4.97] cm too low (or tilt .19 [.15, .21] deg) -> truth .010-.019 too far; nothing separate confirms the height (paint 5-6 cm, two photos 2-5.5 cm, one picture against, D130) | 6 photos, 3 open scenes | [MEASURED] (reviewer + lead fit) | D117, `code/x6_height_lead_check.py` |
| Wanderland misfit | filed camera places 55-68 mm off vs makers' cloud (fixed to scanner) + ~10 ms + ~29 ms read-out; on foot truth .02-.036 too near vs tau limit .025 | 1 scene | [ESTABLISHED] for that scene | D112, D117, `fault_hunt/walk_judge.md` |
| Extent of both faults | unknown beyond 3 + 1 scenes; truck lateness constant within a scene to 1-4 ms; walk shift measurable from photos alone (walk halves 6 mm apart) | - | [OPEN] | D112, D130, D131 |
| Gate 1 (fresh then) | raw metric, no intrinsics given, MoGe eval geometry, median abs ln per image, site->family mean: ensemble .164 vs MetricAnything .196, 16.5% [5.2, 27.6]; ZEDD 13.6% [-2.3, 27.3], RELLIS 20.5% [9.8, 32.6], FIORD 17.7% [-13.5, 51.9]; vs UniK3D 8.1% [-8.2, 21.1]; without the 4 FIORD views 8-10 px off: 16.5% [5.3, 27.6] (D136) | 338 images / 70 sites (46+20+4) | [ESTABLISHED] | `experiments/R2/GATE1_RESULT.md` |
| True focal can hurt | known-K ensemble 28% worse [11, 49] overall, driven by RELLIS-3D 152% worse [130, 181]; ZEDD +18% better [-14, 42], FIORD +23% [8, 27] | 3 families | [MEASURED] post hoc | same, "corrected wording" |
| Multi-view SfM as 2nd geometric source | SfM focal within 0.5% of truth on all ETH3D scenes; on Argoverse 2 ~half drives off >15% | 10 / 20 scenes | [MEASURED] | `experiments/R2/G2_RESULT.md` |
| Locked ETH3D exposure | averages containing delivery_area/pipes/terrace seen (e.g. Metric3D ETH3D .117 over 454 photos; a checker's 5-model average over all 454, D52 fault 9; two older stored averages with 9 locked photos, D137); no single-scene score seen; ETH3D = 10 usable places | - | [ESTABLISHED] | D52, D104, D137, `notes/EXPOSURE_benchmark_check.md` |
| Data volume (scout) | ~360.7 GB stored on ilab3 `/freespace/local/$USER/` (my sum of ledger "actual bytes", incl. TruckScenes metadata at expected bytes; traffic higher; +0.49 GB repair-trial truck fetch not in ledger, D130); cap 1.5 TB / 300 GB per set; no paid compute | 24 ledger rows | [MEASURED] (arithmetic) | `DATASET_CANDIDATES.md` DOWNLOAD LEDGER, `RESOURCE_LEDGER.md` |
| Candidate counts | 105 training (80 open), 71 fresh test (46 open, 1,961 counted places in open ones), 46 need owner, 83 rejected | - | [MEASURED] | `DATASET_CANDIDATES.md` Summary |
| Eye-level training supply | 24 camera lines from 16 open sets with measured depth; only 6 sets ~10+ places | - | [MEASURED] | `DATASET_CANDIDATES.md`, D51 |

## 4. Negative / killed / stopped (reason class in brackets)
- Main test (claim 1) on Wanderland + TruckScenes: NOT TESTED, never registered or run [STOPPED-not-negative; data: makers' misregistration + rule tau<=.025 meant even a perfect repair would rarely let the run start (~1.5%, judge)] (D112, D117, D130, D131).
- Repair trial of fresh-set truth: halted before any new scene; perfect repair would run in ~1.5% (.1-8) by judge [STOPPED-not-negative; scheduling/rules] (D130).
- Ropedia Xperience 2 as third primary set: refused, 56 groups < 70, no stated scan accuracy, ~32% graded partial/defective [data] (D41, D49).
- Lens blur with known aperture as scale source (K7 on ZEDD): log-scale spread .252 [.149, .328] vs limit .20, 23 scenes [KILLED; idea measured, weak ensemble shape, one camera] (`FAILED_HYPOTHESES.md`).
- Multi-view labels (Gate 2, exposed data, mean |ln|, vs single-image ensemble): registered L3 (shared size + SfM focal) ARKit video 11.2% [-0.8, 21.7], Argoverse 2 -439% [-1005, -53], only the two 5-scene ETH3D halves met the 15% bar; size pooling alone (L2) ARKit -1.6% [-10.7, 4.3], AV2 -414% [-964, -45] [KILLED as general claim, driver ruling NOT PASSED; data: SfM focal unreliable, shared bias] (`experiments/R2/G2_RESULT.md`, `gate2_arkv.json`, `gate2_av2.json`).
- Block D scale backbone on 849 sites / 2 cameras: -40.1% [-58.1, -22.6] on 7 sets [KILLED as control; data: too few sites/cameras, learns dataset offsets] (`FAILED_HYPOTHESES.md`).
- EgoWalk K10c blind test: lost blindness (statistic seen before freeze), then parked, never run [PARKED-not-tested; process] (D31, D43).
- SANPO real: out of training (may overlap Wanderland in NYC, no place per walk) [data/overlap] (D31).
- Middlebury far rooms: excluded, labels likely 2.835x too large (points vs mm) [data; HYPOTHESIS] (`experiments/X12_reasoned_ideas/lit_E29.md`, SUMMARY).
- Scout's first "passed" fit checks on TruckScenes/Wanderland (8-px cells; eye overlays): wrong [weak proxy] (`DATASET_CANDIDATES.md` entries 1-2).
- X15 hoped-for "gaps hold": not reached; paper-of-its-own odds 10-15% [idea; data too few places] (X15 `PLAN.md`, `RESULT.md`).
- Rejected sets (examples): KITTI-360 (same city as KITTI), LaMAR (Zurich overlap, no licence), Make3D (misaligned), Nutrition5k (one fixed distance), ScanNet/ScanNet++/Matterport/HM3D/Taskonomy/Structured3D (models trained on them), CA-1M/SceneFun3D (ARKitScenes rooms), SUN3D (207/209 in SUN RGB-D), Homes of New York (no camera data), Skoltech3D (sanctions, on hold) [data/legal] (`DATASET_CANDIDATES.md` REJECTED).

## 5. Open questions (ranked by importance)
| # | Question | What settles it | Cost |
|---|---|---|---|
| 1 | How much of the place-level shared scale error ("place part") is truth error vs model error? X14 could not judge 7/10 sets and cannot see along-ray errors [OPEN] | Truth-vs-truth comparison (no depth model) on sets with two independent metric sources (Appendix B), then model errors against each truth on exposed sets only. Cheapest: MuSHRoom Faro vs iPhone/Kinect device-tracking scale (open, ~6.5 GB iPhone-only minimum, Kinect rooms +20.8 GB; scale factors already 0.999-1.021); ARKitScenes iPad vs Faro (partly on ilab1; whether both depth kinds copied: not found); Pumpire tape vs D435 (on ilab3) | CPU hours, <=10 GB; MuSHRoom is in the fresh group, so truth-only use must be ruled first |
| 2 | DIODE depth: along the ray or the camera axis? (doubt 4% vs 8%; one outside test disagrees; MetricAnything harm under B hangs on it) [OPEN] | Plane test on flat walls (code exists `research_reset` `real_adapters.py:156`, never run on DIODE) on MoGe copy (on cluster) and makers' `*_depth.npy` | <1 h CPU; makers' val 2.77 GB download needs a yes |
| 3 | Do makers' DIODE files hold the same pictures as MoGe's copy? If yes, archive + V2-V5 DIODE results with 887 are wrong [OPEN] | Hash/feature match on a sample | same download as #2 |
| 4 | Replacement fresh test with proven fit [OPEN] | SYNS (56 places stereo product, no fit figure / ~70 panorama, ~1 arcmin alignment printed for panorama; SYNS-Patches panorama crops are the public MDEC challenge test set, places publicly known: exposure to rule on) + New England (56 places, 27.9 GB on ilab3); sacrifice 3-5 scenes/set, pass mark median shift <=1 px, no direction >2 px, no near-growth, planted 1-2 px controls | owner: free SYNS account + terms; CPU |
| 5 | KITTI/DDAD up-down misfit of ~6 px (enough to explain the whole place part on road sets) is below reader detection [OPEN] | Automated alignment with more photos (program's common move right in >=.98 of draws on non-RELLIS sets), or a second metric source on KITTI (stereo; not in archive) | CPU |
| 6 | Truth doubt for DDAD, iBims-1, ETH3D, HAMMER (no figure) [OPEN] | Published accuracy or a two-source check; HAMMER has DIMED object-size check (260 regions) per scout readers, number not in repo | reading + CPU |
| 7 | Will makers correct TruckScenes/Wanderland? [OPEN] | Documented correction on issues 32/10 + new owner yes; nobody watches the pages | wait |
| 8 | Middlebury 2021 far-room unit (2.835x) [HYPOTHESIS] | Read baseline from a door/stool (two readings differ 2.8x), rules first; or ask makers (owner's name -> owner yes) | small |
| 9 | Narrow lens -> sizes too large? (from Gate 1 RELLIS/ZEDD) [HYPOTHESIS] | Narrow-lens data not ZEDD/RELLIS, or controlled crops | GPU-free crops possible |
| 10 | Close-range (0.1-3 m) laser test with 70+ places: none open; own capture cohort (several phones, 40+ sites, rangefinder) never done [OPEN] | Owner-run capture | owner time |
| 11 | X15 on AbsRel/delta1 (only size error stored) [OPEN, low] | Refetch DIMED @4e0fb8cb (~170 MB); cannot change verdict per plan | small |
| 12 | Training-set blockers: EgoWalk scale (ZED vs heights), THAB unit, GND calibration, DROID licence [OPEN] | per-set checks / owner licence call | small |

## 6. Owner decisions vs agent rules constraining this track
Owner (own words):
- Dataset brief (word for word): many diverse sets with true metric depth and known cameras; variety of places/cameras over frames; two separate groups, training vs fresh test, never both; sample before download; list gated sets for the owner (`context/DATASET_SESSION_BRIEF.md`).
- "Write the plan" (2026-12-23 ~21:09), "Yes, after those" (22:06), "Yes, start" (2026-12-24 ~15:29): benchmark check, CPU only, no download (scout transcript; X15 `PLAN.md`).
- "One repair trial" (2026-12-24 ~11:41): one measured repair on never-scored scenes, 5-15 GB, one failed mark ends it; superseded by the stop (D129, D130).
- "Stop the test" (2026-12-24 ~13:31): claim 1 NOT TESTED; Wanderland/TruckScenes closed to every depth model unless makers publish a documented correction AND a new owner yes (D131).
- "Post them": makers' questions posted, no numbers of ours (D138).
- Standing: no online search in research chats (D132); nothing on GPU without an approved plan; `origin` public, ask before each push (memory). (Agent rule, not owner: DIMED npz "local use only; do not push", `results/dimed_errors/README.md`.)
- Not yet asked/answered: SYNS account, ZOD e-mail, Realsee3D agreement (scout's wording in `DATASET_CANDIDATES.md` Summary: "if the owner does only three things"; not owner words); scout advised NOT creating SYNS account yet (scout transcript).
Agent / lead rules (not owner):
- AGENTS.md §10 exposed, diagnostic-only: KITTI, GSO, HAMMER, DDAD, iBims-1, ETH3D, NYU (train+test), DIODE (train+val), Hypersim, Virtual KITTI 2, TartanAir; confirmation cohort may gate, never rank; record provenance (VKITTI2->KITTI); exact-RGB hashes don't detect clones.
- Never open: Oxford Spires, RealX3D/ZüriPano, Holo360D, ETH3D delivery_area/pipes/terrace; drop locked rows by name before any step; quote containing averages as such (D104).
- A dataset is in one group for good; no depth model on a fresh candidate; places, not frames, are the unit; 70-500 independent places to confirm a 5% gain (`DATASET_CANDIDATES.md` "How to read", brief).
- Seen-before-registration => leaves the scored list (D57). No repair by fitted number without owner (D112).
- Storage: data only on iLab node-local `/freespace/local/$USER/` (prefer ilab3, keep 30% free), never on the Mac, never `/common/users` for downloads; scout cap 1.5 TB, 300 GB/set; never accept licences/forms (brief).
- Slurm: one node at a time per account (ilab3), <=4 GPUs/job (`RESOURCE_LEDGER.md`, `MACHINE_INVENTORY.md`).

## 7. Key files
- `research_autonomy/DATASET_CANDIDATES.md`: master list (2,491 lines): summary, ranked fresh/training tables, per-set details, eye-level source table, 3D-box sets, NEEDS THE OWNER, REJECTED, DOWNLOAD LEDGER.
- `research_autonomy/DATASET_PROVENANCE.md`: short provenance of used/exposed sets (DIMED, MoGe eval, ZEDD, RELLIS, FIORD, ARKit, AV2).
- `research_autonomy/code/train_overlap.md`: which model trained on what; place overlaps (DDAD in MetricAnything; AV2/DDAD cities; MetricScenes York Minster etc.).
- `research_autonomy/experiments/X15_benchmark_check/{PLAN,RULES,FROZEN.txt,RESULT,REVIEW}.md`, `lens.py`, `gaps.py`, `pairs.csv`, `recount/`: benchmark check.
- `research_autonomy/experiments/X14_old_truth/{SPEC,RESULT,READER.txt,CHANGES}.md`, `result/table.txt`, `size.json`, `along.json`: overlay check of old truth.
- `research_autonomy/experiments/X12_reasoned_ideas/E28_trace.md`, `RESULTS.md`, `lit_E29.md`, `lit_E61.md`: DIODE focal/axis trace; Middlebury unit; far-indoor sets.
- `research_autonomy/experiments/X6_claim1/fault_hunt/`, `after_misfit/`, `repair_trial/`, `OWNER_PAGE.md`: fresh-set fault evidence and stop.
- `research_autonomy/experiments/R2/{PANEL,GATE1_RESULT,G2_RESULT}.md`: Gate 1/2 panels, hashes, results.
- `research_autonomy/results/dimed_errors/errors_44runs.npz` (+README): size error ln(pred/truth), 44 runs x 4,325 photos, locked ETH3D removed; no AbsRel.
- `research_autonomy/DECISIONS.md`: D27-D59 (data batches, rules), D104, D112, D117, D130, D131, D134-D140.
- `notes/FIT_FROM_DOCUMENTS.md`, `notes/EXPOSURE_benchmark_check.md`, `notes/PLAN_benchmark_check.md`, `notes/xperience2_groups.csv`, `notes/wanderland_groups60.json`: scout side notes.
- `research_autonomy/MACHINE_INVENTORY.md`, `RESOURCE_LEDGER.md`: iLab hosts, quotas, Slurm limits.
- Cluster: ilab3 `/common/users/$USER/vo/data` (exposed eval sets used by X14, per `X14_old_truth/run.sh`); ilab3 `/freespace/local/$USER/{fresh_test,datasets,claim1}`; ilab1 `/freespace/local/$USER/train/src/{ark,av2,hs,pi,ta,ms1}`; refetch scripts ilab3 `/freespace/local/$USER/datasets/_scripts`.

## 8. Pitfalls for a newcomer
- DIODE has two lenses in circulation: makers' 886.81x927.06 (archive; most likely V2-V5 training) vs MoGe copy 1321.38x1321.74; true ~1336x1321. Two depth files too: makers' `*_depth.npy` vs MoGe `depth.png` with borders removed; axis vs ray NOT SETTLED (E28_trace.md, X15).
- DIMED raw files contain the three locked ETH3D scenes (4,406 photos; 4,325 after dropping 81); published ETH3D/7-set averages contain them (D104).
- Places != photos: the npz stores photo-level place ids for NYUv2 (654), DDAD (1000), iBims-1 (100); X15 used stand-ins (157 NYUv2 groups, 50 DDAD clips; rooms unknown for iBims). DIODE "20 places" are scans of 6 scenes (D139). Intervals with stand-ins may be too narrow.
- "Not listed in a paper" != unseen. MetricAnything trained on DDAD and Virtual KITTI; all four ensemble members trained on Argoverse 2, >=3 on ARKitScenes; AV2 and DDAD share Detroit/Bay Area (`code/train_overlap.md`, `R2/PANEL.md`).
- Makers' alignment claims are not evidence: TruckScenes ("pixel level") and Wanderland ("millimetre level") both misfit. Coarse 8-px-cell or eye overlays missed it. Demand a measured figure or a single-device-at-rest design, then test on sacrificed scenes.
- RELLIS-3D (our motion compensation) and FIORD (our scale fit to scan; 4 views 8-10 px off kept) truth was modified by us: a misfit there may be ours (D136, D137, `R2/PANEL.md`).
- MuSHRoom rendered depth is in DEVICE scale; multiply by ICP scale (`icp_iphone.json`/`icp_kinect.json`). Wanderland: use `sparse/0` poses not `transforms.json`; lens table says 3040x4032 but photos come in 3 sizes; world y points down, so our `lean` sign was wrong (W6, D112; harmless to truth). TruckScenes: principal point (960, 520) not centre.
- Known-K vs unknown-K changes conclusions (true focal hurt on RELLIS-3D by 152%); "gains over MoGe-2 vanish with the true camera" is already published (2611.20518 Table 3; D50, D56) and too broad (UniK3D, UniDepthV2 stay ahead on the Gate 1 sets, D56); always label protocol (raw/aligned, K known/unknown, which sets).
- iLab `/freespace/local` has no backup and "may be wiped between semesters, which is now"; refetch commands kept. Scout download exit codes were always 0 and meaningless (`ACTIVE_JOBS.md`). ilab3 is shared: limit threads (X15 slip). The Mac is overloaded; no data on it.
- X14's two readers are ~one witness; "fits" only excludes large up-down misfits (55+ px on NYUv2), never range or along-ray errors.
- Transcript times are UTC; DECISIONS.md times are EST.

## Appendix A. Every dataset in play
Exposure: EXP = exposed/diagnostic-only; SPENT = fresh, scored once (now exposed); TRAIN = used for training (also exposed); CLOSED = fresh, closed to depth models; FRESH = fresh, unscored; TRAIN-DL = downloaded for training, no training run using it found; RES = reserved, never open; OWNER = needs owner action.
| Dataset | Licence / access | Exposure | Size / count we hold | Where | Known truth problems |
|---|---|---|---|---|---|
| KITTI | MoGe eval copy, "per set" (licence not found) | EXP | 652 photos / 28 drives | ilab3 `/common/users/$USER/vo/data` | doubt 1% (own reading); X14 cannot be judged (~6 px matters, found 2/4); VKITTI in MetricAnything training |
| NYUv2 | same | EXP | 654 photos / 157 groups (stand-in) | same | structured light; doubt 3.5% (other sensors of type); X14 fits; program common move -4 px vs limit 4.8 |
| DDAD | same | EXP; in MetricAnything training | 1,000 photos / 50 clips (stand-in) | same | no figure; X14 cannot be judged; truth scatter .034 would alone give place part (D117); stray near laser points in one photo (DIMED App. E, per scout readers) |
| iBims-1 | same | EXP | 100 photos; rooms unknown | same | scanner; no figure; X14 fits |
| ETH3D | same | EXP; 3 scenes RES | 373 photos / 10 places (454 / 13 with locked) | same | scanner; no figure; X14 cannot be judged; UniDepthV2 config lists ETH3D as train (not verified) |
| DIODE | same | EXP | 771 photos, 20 scans / 6 scenes | same (+80 small copies on Mac, X12) | lens 1336x1321 not 887; axis vs ray open; doubt 4% (ray, 1321) / 8% (887); bare branches vs sky outdoor (DIMED note); X14 fits |
| HAMMER | same | EXP | 775 photos / 7 places | same | rendered from scanned models, walls/tables placed by hand; no figure; X14 cannot be judged |
| ZEDD | CC BY 4.0, HF | SPENT (Gate 1) | 46 images / 46 scenes (4 viewed + removed) | ilab3 `/common/users/$USER/vo/data` (X14 drew all ten old sets from it) | dense laser, z fits better than range on 33/37 flat patches; X14 cannot be judged |
| RELLIS-3D | CC BY-NC-SA 3.0 | SPENT | 200 images / 20 time blocks, 1 campus | same | sparse Ouster ~1% px, motion comp by us; X14 near "does not fit" |
| FIORD | CC BY 4.0, Zenodo | SPENT | 92 images / 4 scenes, 1 campus | same | SfM scale fitted by us to Faro (2 ways agree 0.4%, not independent); 4 views 8-10 px off; X14 1/4 photos ~5 px off |
| TUM RGB-D (TUM-Ref) | DIMED CC BY 4.0 | EXP (parity) | DIMED results | Mac/repo | DIMED frame-overlap check (App. J, per scout readers) |
| GSO, VKITTI2, SPECTRA-type, Boreas, SUN RGB-D, Booster | various | EXP (earlier campaigns) | not found | not found | not checked |
| Hypersim, TartanAir V2, PanoInfinigen, MetricScenes, CARLA | Hypersim CC BY-SA 3.0; others not found | TRAIN (+EXP for Hypersim, TartanAir) | not found | ilab1 `train/src/{hs,ta,pi,ms1}` | MetricScenes AerialMegaDepth part = MegaDepth photos (seen by MoGe-2 w/o scale); York Minster overlap with SpatialArena |
| ARKitScenes | Apple terms, accepted earlier by owner | TRAIN + EXP (Gate 2: 20 dev visits; Block D: 453) | 1,798 frames, 4.2 GB | ilab1 `train/src/ark` | iPad laser + Faro scans (two sources, not compared) |
| Argoverse 2 | CC BY-NC-SA 4.0 + terms (owner) | TRAIN + EXP (20 dev logs; 396 train) | 2,361 frames, 4.2 GB | ilab1 `train/src/av2` | SfM focal off >15% on ~half drives (Gate 2) |
| MAN TruckScenes | CC BY-NC-SA 4.0, open | CLOSED (D131); 3 places seen (D57) | 330 places (252 motorway), 75 scorable; 1.78 + 0.94 + 0.93 GB | ilab3 `fresh_test/truckscenes`, `ruler_only/truckscenes` | photo late 0-30 ms per scene; laser 4.4 cm low; extent unknown |
| Wanderland | Apache-2.0, open | CLOSED (D131); g008 + 1 scene seen | 169 scenes / 105 60-min groups; 145.4 + 31.3 + 10.5 + 0.6 + 0.3 GB | ilab3 `fresh_test/wanderland`, `ruler_only/wanderland`, `claim1/fault/walk_docs` | camera places 55-68 mm off (1 scene); NYC/Jersey City only |
| Ropedia Xperience 2 | CC BY-NC 4.0, open | FRESH, kept closed (D49); 1 scan seen | 404 scans / 56 groups; 90.5 GB | ilab3 `fresh_test/ropedia_x2` | no stated scan accuracy; ~32% graded partial/defective (unlabelled); head-camera clock wrong 199/419 |
| New England TLS (WFSI) | CC BY 4.0, open | FRESH | 56 places (2 viewed removed), 27.9 GB | ilab3 `fresh_test/new_england_tls` | one device on tripod; panorama lens-laser offset uncorrected? (up to ~6 px at 2 m, reader estimate); ray distance |
| EgoDepth-Bench | CC BY-SA 4.0, open | FRESH | 37 sites, 11.3 GB | ilab3 `fresh_test/egodepth_bench` | learned stereo, not laser; ball-bar 9.79 mm median at 1.2-2 m; one rig, 5 people |
| Pumpire-6k | Apache-2.0, open | FRESH | 100 set-ups (few sites), 0.53 GB | ilab3 `fresh_test/pumpire6k` | 1 tape distance/scene, tape error not stated; D435 unreliable in 24 scenes |
| SNAPMe | CC BY-SA 4.0, open | FRESH | 95 people, 2.03 GB (not unpacked) | ilab3 `fresh_test/snapme` | marker size only, table plane |
| Q-Spatial++ | Apache-2.0, open | FRESH | 87 photos / 45 places, 0.13 GB | ilab3 `fresh_test/qspatial_plus` | one measured distance per question |
| InSpaceType | CC BY-SA 4.0, open | FRESH | 88 places; sample 0.17 GB only | ilab3 `fresh_test/inspacetype/_sample` | ZED stereo: ~0.8% at 3 m, 4.2% at 15 m (authors) |
| GOOSELoc | CC BY-SA 4.0 (ground) | FRESH, blocked | 256 traverses on paper; metadata 7.9 MB | ilab3 `fresh_test/gooseloc/meta` | calibration marked 'preliminary'; blocked until authors release final camera alignment |
| Infinigen2 Flying Indoors | BSD-3 | TRAIN-DL | 4,000 rooms, 7.3 GB | ilab3 `datasets/infinigen2` | rendered, exact |
| OctoSense | MIT | TRAIN-DL (training for good, D27) | 371 recordings / 205 areas, 3.1 GB; 20 excluded (NYC/no GPS) | ilab3 `datasets/octosense` | 61 laser scans summed, movers removed |
| ORAD-3D | README text | TRAIN-DL | 145 sequences, 0.44 GB | ilab3 `datasets/orad3d` | ~1% px; don't use interpolated dense_depth |
| KUCL | CC BY 4.0 | TRAIN-DL | 2 places, 4.8 GB | ilab3 `datasets/kucl` | VLP-16 sparse |
| THAB | CC BY-NC 4.0 | TRAIN-DL, blocked | 2 places, 3.97 GB | ilab3 `datasets/thab` | unit not confirmed |
| EgoWalk | MIT | TRAIN-DL, blocked | 238 walks, 1.47 GB | ilab3 `datasets/egowalk` | ZED depth 3-15% below stated heights (D31) |
| SANPO real | CC BY 4.0 | not to be used (D31) | 701 walks, 15.0 GB | ilab3 `datasets/sanpo` | stereo only; two stereo methods differ on head cam by 5% at 6-12 m, 34% at 12-25 m |
| SYNS | own terms; free account (reCAPTCHA, e-mail) | OWNER, FRESH (but SYNS-Patches panorama crops = public MDEC test set: places publicly known) | 56 places (stereo product, 6.1 GB); ~70 via panorama + cloud | not downloaded | Leica P20 ~1 mm RMS; ~1 arcmin alignment printed for panorama only; stereo product: no fit figure, false matches admitted; photo minutes after scan; all within ~40 km |
| ZOD Frames | CC BY-SA 4.0; access e-mail | OWNER, FRESH | 500 places | not downloaded | lidar range accuracy unknown |
| Realsee3D (real) | signed agreement | OWNER, FRESH | 1,000 homes | not downloaded | makers name camera calibration errors; ray distance, sparse |
| MuSHRoom | CC BY 4.0, open | FRESH (candidate) | 10 rooms, ~6.5 GB min | not downloaded | device-scale render; iPhone scale up to 1.0208 |
| Oxford Spires, RealX3D/ZüriPano, Holo360D | - | RES | - | - | never open |

## Appendix B. Same images, two depth/scale sources (for truth error vs shared model error)
"Independent" = different physical measurement of metric scale. The archive records few comparisons; where it is silent it says so.
| Set | Source 1 | Source 2 (same images?) | Independent? | Measured disagreement | Status / access | Tag |
|---|---|---|---|---|---|---|
| MuSHRoom | Faro X130 laser rendered at photo pose | iPhone / Kinect device-tracking poses (yes; device depth files not stated in entry) | yes | ICP scale device vs laser: iPhone 0.9990-1.0208, Kinect 1.0006-1.0045 (20 matrices) | open, not on disk; fresh group | [MEASURED] from makers' files |
| ARKitScenes | iPad LiDAR | Faro laser scans | yes | not compared in archive | TRAIN/EXP; on ilab1 (which depth kind copied: not found) | [OPEN] |
| EgoWalk | ZED stereo depth | stated camera height per walk | yes | ground fit 3-15% (median 8%) below stated, 182 walks; steady within walk, differs by group | ilab3, blocked | [MEASURED] D31 |
| MAN TruckScenes | 6 lasers (2 Hesai Pandar64, 4 Ouster OS0) | photo geometry (road/height, edges) | yes | laser 4.39 [3.84, 4.97] cm low; photos late 0-30 ms; Hesai vs Ouster: not compared | CLOSED | [MEASURED] D112, D117 |
| Wanderland | Livox+IMU+RTK cloud | photos + filed poses, 2 fisheyes | partly (poses from makers' fusion) | 55-68 mm pose shift; truth .02-.036 too near | CLOSED | [ESTABLISHED] 1 scene |
| Pumpire-6k | tape distance, 1/scene (0.22-1.49 m) | aligned D435 depth | yes (sparse) | not compared | ilab3, FRESH | [OPEN] |
| OctoSense | Ouster OS1-64 (61 sweeps summed) | rectified stereo colour pair | yes (if baseline metric) | not compared; right images downloaded: not found | ilab3, TRAIN-DL | [OPEN] |
| Helvipad, M3ED | Ouster lidar | 360 stereo pair / stereo colour | yes | not compared | open, TRAIN, not on disk | [OPEN] |
| EgoDepth-Bench | FoundationStereo on IR pairs | onboard depth; ball-bar (499.99 mm) | partly | ball-bar median 1.27 mm (9.79 mm at 1.2-2 m), makers' figure | ilab3, FRESH | [MEASURED] by makers |
| SYNS | Leica P20 laser | stereo photo pair 688x1032; panorama | stereo scale independence not known | panorama-to-cloud alignment ~1 arcmin (makers); stereo product no figure | OWNER | [OPEN] |
| FIORD | Faro scan | SfM reconstruction, scaled 2 ways | NO (share scan + intrinsics) | 0.4% between the two fits | SPENT | [MEASURED] |
| HAMMER | rendered scanned models | object sizes (260 regions); right angles (40 imgs) | yes for scale | DIMED App. A: focal factor 1.00; scale result not in repo | EXP | [OPEN] number not found |
| ETH3D | laser scanner | multi-view SfM | geometry/focal only, no metric | SfM focal within 0.5% of truth | EXP | [MEASURED] Gate 2 |
| DIODE | Faro scanner | photo-pair rotation geometry | lens only, not metres | 1336x1321 px | EXP | [ESTABLISHED] X15 |
| SpatialArena | sparse LiDAR (cm) | dense Gaussian-splat render | not known (splat scale source unstated) | within 25% on 98.3% px, AbsRel .036 | OWNER (gated) | makers' figure |
| OutcropDepth | SfM-MVS | FARO S350 survey | yes, maybe 1 site | ~5 mm mean | access unknown | makers' figure |
| TUM Downtown | drone laser | photo reconstruction | yes | mean 1.7 cm, sd 22.8 cm | open, TRAIN | makers' figure |
| Ropedia X2 | handheld LiDAR mesh | head-rig stereo+IMU SLAM (public, not downloaded); floor tiles | yes | proposed, not run | CLOSED fresh | [OPEN] |
| Insta360 surveys, OverMaps-1K | LiDAR | photo models+IMU / multi-view depth | yes | not known | OWNER (gated) | [OPEN] |
| GrandTour, ZOD, G-LiHT | 2-3 lidar instruments | each other | instruments yes, same physics | not compared | GrandTour open; ZOD owner | [OPEN] |
| XYZ-IBD, GraspClutter6D, YCB-M | structured light / ToF / active stereo | each other, object poses | yes, 1 lab each | GraspClutter6D mean error after correction D415 5.0, D435 7.0, Azure 15.8 mm | open | makers' figure |
| SANPO, LingBot-Depth | stereo SDK / raw sensor | learned stereo on same pair | NO (same baseline) | SANPO px agreement chest 93%, head 64% | out / TRAIN | [MEASURED] |
| KITTI, Argoverse 2, RELLIS-3D | lidar | stereo / multi-camera rigs | likely yes | archive does not record a second source for these sets | EXP/TRAIN | [HYPOTHESIS] (lead's general knowledge; verify in makers' docs) |
- Archive does not know: whether ARKitScenes' two depth kinds were both copied; whether OctoSense right images exist on disk; HAMMER's raw multi-sensor depth; a second metric source for NYUv2, iBims-1, DDAD, ZEDD.
- Best cheap two-source candidates for the lead's question, by cost: MuSHRoom (open, ~6.5 GB, already shows ~1-2% device scale drift), Pumpire-6k (on disk), ARKitScenes (exposed, partly on disk), OctoSense (on disk, training group); all need a written rule first because MuSHRoom/Pumpire are fresh-group.

Verified by checker 2026-12-24: 47 claims checked, 22 fixed (errors: Gate 2 L2/L3 mix, K10c tag KILLED->PARKED, owner stop time, W6 set, SYNS 1-arcmin scope, MuSHRoom device depth/6.5 GB, known-K n and current [.6] bound, npz rule labelled owner; rest omissions/caveats). Not verifiable from repo (scout transcript only): owner "Write the plan" ~21:09 and "Yes, start" ~15:29 times, HAMMER 260-region/DIMED App. A/E/J notes, ~170 MB refetch size, scout advice on SYNS account.
