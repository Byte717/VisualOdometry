# X_compliance: data, compute and rules audit of drafts D1-D6 (2026-12-25)

This is a read-only audit. Nothing was run, downloaded or searched. The only figures taken from stored files are job runtimes in X22's Slurm log. They are resource facts, not outcomes. [ESTIMATE] marks my own arithmetic, shown in full. [MEMORY] marks unchecked recollection.

## Verdict
- **What every draft gets right.** No draft touches a VO-Depth folder or E007/GPA-K. Each keeps D131's sets and the Oxford Spires places out, lists the KITTI forms as owner-only, and asks the lead for scope.
- **The main error is the speed reference.** The drafts take MoGe-2 at about 19,300 frames per GPU h. X22 measured about 8,300. At that rate D3 and D4 go over the 8 GPU h cap, and D1's margin shrinks to about 1.8 h.
- **Other issues.** D5 spends a set that RULES keeps fresh. D1 calls KITTI-360 fresh, though the scout rejected it.
- **D6 is the most compliant draft.**

## A. Errors

| Draft | Claim | Problem | Correct source |
|---|---|---|---|
| D1, D3, D4 (D2, D5, D6 use the same rate) | X22 gives ≈ 19,300 MoGe-2 inferences per GPU h (5.37/s) | **The 35,540 count is of camera settings, not network passes.** For MoGe-like models "the network runs once per picture". MoGe-2's own jobs took 383 s + 1,164 s for 3,554 photos, at 3,600 tokens, on rlab7 A6000s (not ilab3 Ada cards). That is ≈ .435 s per frame, ≈ 8,300 per GPU h [ESTIMATE: 1,547/3,554]. **Corrected [ESTIMATE]:** D1 23,201 × .435 s = 2.8 h, total ≈ 6.2 h. D3 36,000 × .435 s = 4.35 h; with its other terms and ×1.4, (4.35 + 3.12) × 1.4 ≈ 10.5 h, **over the cap**. D4 24,000 × .435 s = 2.9 h; 2.9 + 4.67 + .5 ≈ 8.1 h, **over the cap**. D2, D5 and D6 stay inside, because their camera variants share one pass. | `code/x22/run.py` l.33; `results/x22/log.txt` l.19-20, 69-70 |
| D4 | "260 runs × ~60 s" | The arms give 280 runs (80 mono, 80 A1, 80 S, 40 control). The 60 s has no source. | D4 §5 |
| D4 | "2 jobs × 4 GPUs" | This is the whole account (8 GPUs, one node, about 2 jobs). It blocks every other session. | RESOURCE_LEDGER; RULES §4 |
| D1 | KITTI-360 "fresh" | The scout rejected it: "not fresh, same city as KITTI". | DATASET_CANDIDATES l.2365 |
| D1 | EuRoC and 4Seasons "fresh" | Neither has a scout entry or a row in train_overlap.md. Their group is unassigned. | DATASET_CANDIDATES (no hit) |
| D1 | GPU step on rlab7, with ~65 GB of KITTI | `/freespace` is node-local. `/common/users` has a 100 GB quota and already holds the vo code and the exposed sets. Where the data sits fixes the node, and the draft names neither. | MACHINE_INVENTORY; data_and_benchmarks l.126 |
| D4 | σ_n = .06 is the "upper end of sd .044-.063" | Those values are KITTI only (MetricAnything → ensemble, U). DIODE is .175/.155, HAMMER .233/.178, ETH3D .107/.112. The file has no value for MoGe-2, ARKit or K. | R2/A_RESULT.md l.19 |
| D4 | From X18: sessions on one camera "should agree" | X18's marks miss a spread of ±.03 ln or less. That is D4's own range. | X18 RESULT, power control |
| D6 | MuSHRoom is 3.85 GB | 3.85 GB is the reference-depth archive alone. The smallest useful set is about 6.5 GB. | DATASET_CANDIDATES #25; data_and_benchmarks l.180 |
| D6 vs D4 | 7-Scenes is open (D6) or has terms (D4) | Both claims are [MEMORY], and they contradict each other. See Q-VO-20. | none |
| D5 | The first test spends MuSHRoom on a "label-free" VIO arm | RULES §3 keeps MuSHRoom fresh. The arm rests on the 20 ICP scales, which the scout has already read, so it is not blind and not [F]. | RULES §3; #25 |
| D5 | "Both sets are open with no click-through" | ARKitScenes needed the owner's licence acceptance on 12-20. | DATASET_PROVENANCE; COLLECTIVE_KNOWLEDGE l.218 |
| D3 | The owner gives "nothing for the first test" | The GPU step needs a live `ilab login`, which only the owner can do. The login lapsed once, around 22:58. Its "CPU step 0" includes a download, a DROID build and a GPU smoke test, and GPUs are visible only in Slurm. | RULES §1, §4; NUDGES_LOG l.47 |
| D2, D6 | The owner may need to rule on the scope in row 9 | DELEGATION.md already gives the lead "research scope (including whether visual odometry enters the goal)". | DELEGATION l.9; D146 |
| D2 | The estimator "uses no truth"; one stored e was printed | k_d is a laser constant from the same car, so it needs a calibration label. The drafter has seen a stored outcome, so they must not build or review D2. | RULES §2; brief rules |
| D1, D3, D4, D6 | Size [ESTIMATE]s with no arithmetic | Boreas "~100 GB/seq", TUM "~10 GB", EuRoC "~20 GB", "~0.4 GB/video", ARKit "< 5 GB". | brief rules |
| C_D1, C_D3, C_D4 | The ticket ends 12-25 18:52 | A lapse was logged around 22:58 on 12-24. Treat the end time as unknown. | NUDGES_LOG l.47 |

**Checked and correct:**
- X18: R7 +.0073 cut, +.0061 whole; R4c-LODO .0363; +61.5; R5\* +13.1; .1029 vs .0980; .086.
- X22: −6.7, +38.1 and the per-set signs. X17: +38.4 and −50.2.
- Gate 2: .109 → .111, 418/800, 9%. og R18: 62-80%, ICC .13-.26.
- ANSWERS.md l.83. The rows of train_overlap.md. DATASET_CANDIDATES #25, #27, l.1436, l.2367 and l.2390.
- Every other product, half-width and odds figure (recomputed).

## B. Facts all drafts missed

1. **Record the approval before anything runs.** Under D146, each lead approval must be noted in `research_autonomy/DECISIONS.md` with scope and budget before anything runs. Only the main lead writes that file. The approval also goes in NUDGES_LOG.
2. **Get the X-number from the main lead.** The lead's X26-X30 are used up. X31 onward belongs to the main lead (D151, RULES §6).
3. **The GPU budget is not a slot.**
   - Account limits: 8 GPUs, 768 GB, one node, about 2 jobs.
   - At 23:39 the cluster was full. X25 (≤ 3.83 GPU h), X24 and X23 were queued.
   - Lab desktops outside Slurm (beyond python and perl) wait on an owner answer.
   - So a VO job queues behind the paper jobs, on the team's current node (NUDGES_LOG l.56-71).
   - Every GPU step needs a fresh owner `ilab login`. If it lapses, wait 30 minutes, then move to CPU (RULES §4).
4. **Storage and toolchain.**
   - `/freespace` has no backup and "may be cleared between semesters, which is now" (DATASET_CANDIDATES l.2477).
   - `/tmp` holds 3 GB.
   - Outside Slurm, a process stops after 24 CPU-hours unless `keep-job` is used, and memory is capped at 87.4 GB.
   - The system is Ubuntu 24.04 with Python 3.12. Anaconda is not allowed for non-course work. nvcc is not inventoried.
   - Data never goes on the Mac, so every data-reading "CPU step" runs on iLab (MACHINE_INVENTORY, RULES §3).
   - The exposed sets sit in `/common/users/$USER/vo/data`, not `/freespace` (data_and_benchmarks l.126).
5. **Name tokens and hardware in the feeding.**
   - X22 ran MoGe-2 at 3,600 tokens.
   - VO-Depth E003 found MoGe-2 better at 1,200 tokens than 3,600 under U on ARKit and AV2 (vo_depth.md l.102).
   - C1's 17 img/s is a training rate at 1,200 tokens.
6. **Confirmation needs 70-500 independent places for a 5% gain** (COLLECTIVE_KNOWLEDGE l.128).
   - No open VO set with trajectory truth is close.
   - KITTI odometry is 11 sequences from one city and 3 days [MEMORY], and it is exposed.
   - Every "fresh step" in D1-D5 is a case study.
7. **Integrity plumbing.** Use DEPTH_GUARD (`models.load`, `require_saved`). Record the code digest (`code_identity()`). Run no uncommitted source (RULES §2, §4). Only D1 cites DEPTH_GUARD.
8. **.0407 is not "fitted elsewhere" on ARKitScenes or AV2.** It was fitted on C1 stop places that include both (COLLECTIVE_KNOWLEDGE l.26).
9. **ARKitScenes and AV2 are VO-Depth's home-field families,** and VO-Depth's ARKit truth is the Faro mesh (vo_depth.md l.79, l.136).
   - Using them is allowed.
   - Send a note to `FOR_VO_DEPTH.md` for the owner to relay.
   - Do not reuse their cohort IDs.
10. **RULES §7: no test that cannot change a claim.** Five drafts say they change no paper sentence; D1 changes one only on a KILL. This rule, not cost, is what binds "after the paper".
11. **Log every download in the scout's DOWNLOAD LEDGER.** Caps: 1.5 TB in total, 300 GB per set. The ledger already sums to about .36 TB [ESTIMATE: TruckScenes 3.7 + Wanderland 188.4 + 15 other rows 168.7 GB], so ≤ 70 GB fits.
12. **Renumber the Q-VO questions before routing.** The numbers collide across the 6 drafts and 6 critiques.

## C. Owner-only asks
- `ilab login`, for every GPU step.
- KITTI odometry and raw registration, and whether agents may use the link.
- Any click-through: SpatialArena, 4Seasons, RobotCar, Map-free, ScanNet; 7-Scenes and NYU raw if they are gated.
- Confirmation that the 12-20 ARKitScenes acceptance covers raw video, depth and trajectories.
- The pending answer on lab desktops.
- **Not owner asks:** the scope yes, open downloads and the GPU budget belong to the team lead (DELEGATION.md).

## D. New lookups
- **Q-VO-20:** Access terms (open, click-through or form) for 7-Scenes, EuRoC, TUM RGB-D, 4Seasons and Boreas.
- **Q-VO-21:** Does the ARKitScenes licence accepted on 12-20 cover raw `vga_wide`, `lowres_depth` and trajectory files?
- **Q-VO-22:** DROID-SLAM's peak GPU memory on KITTI sequence 00 (4,541 frames [MEMORY]): does it fit in 24 GB, or does it need rlab7's 48 GB?
