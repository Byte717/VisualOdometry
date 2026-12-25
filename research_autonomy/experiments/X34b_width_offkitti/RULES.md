# X34b: does X34's no-training W-F keep MoGe-2's error off KITTI? (frozen mask, six other sets, whole photos)

Written 2026-12-25 before any X34b number on a test photo. It is frozen at the commit that adds this folder, after one fresh reviewer (`review/REVIEW.md`). The lead's brief is kept verbatim in `BRIEF.md`.

The code lives in `code/`:
- `x34b.py` is the job;
- `analyze_b.py` computes the mark;
- `selftest_b.py` runs the CPU checks;
- `sample_b.py` makes the photo list;
- `job_b.sbatch` runs it on the cluster;
- `x34_copy.py` and `x32_copy.py` are X34's and X32's frozen job files (44cfde4, 6fd4461), verbatim (sha checked by the selftest);
- `sample.json` is X32's photo split, used for X34's calibration and gate photos.

## 0. Why, and what is known before the run
- **What X34 found, as description only:** on KITTI, W-F at −24.8 % of the backbone with no training is 0.98× the full model's AbsRel_K [0.87, 1.10]. W-F is Fisher block allocation, per-unit gate-Fisher saliency and mean compensation, all from 64 KITTI calibration photos. It is post hoc and on one set; this run is the confirmation the lead asked for.
- **This is not a fresh held-out test.** The six sets are exposed and have been seen before by the project (development use, AGENTS.md §10). Neither W-F's mask nor its compensation saw them.
- **No X34b number exists yet.** The smoke runs (§6) read 3 test photos per set and print no metric of them. Gate G3 compares the full model's errors on 10 test photos with X22's records. The gates print only differences.

## 1. Arms (every test photo, every arm)
| arm | what | role |
|---|---|---|
| full | MoGe-2 ViT-L (`microsoft/moge-2-vitl`, sha256 3eefd4ab…) | reference |
| **W-F** | X34's W-F exactly as built: `wf_mask.npz` (sha256 c26a1c89…), taken from X34's `results/main1/plan.json` and `saliency.npz` (commit a427779). It keeps 288 of 384 heads and 73,704 of 98,304 MLP units, with the mean compensation from the 64 KITTI calibration photos. No recalibration, no training. | **verdict** |
| ViT-B | MoGe-2 ViT-B as released (`microsoft/moge-2-vitb-normal`, sha256 16b8110e…) | beside, per set |
| W-F-mix | W-F's rule recalibrated on a mixed indoor and outdoor dev pool (§2). The same counts (288 heads, 73,704 units), Fisher allocation, centred saliency and mean compensation, through X34's own functions. The pool is 64 whole photos, with X32's depth loss and the true camera. | description |
| CORP-code | CORP's own code (below), at X32's cut, calibrated on the backbone inputs of X34's 64 KITTI calibration photos | description |

**CORP-code in detail:**
- **Source:** github.com/BOX-LEO/CORP at commit **c3f2a57**. Only `pruning/`, `config/` and `LICENSE` are copied, to the cluster outside the repository (`$VO/code/third_party/corp_c3f2a57`; per-file sha256 in `corp_files.sha256`, 14 files, matching the clone).
- **Licence line:** "Apache License Version 2.0, January 2004" (the file's first lines; the copyright line is the blank template). The owner allowed running it because the licence is permissive ("Yes, if permissive", relayed by the lead).
- **Settings:** CORP's `PruneRunner` with its own DINOv2 example configuration (`configs/dinov2_base.yaml`): target `mlp`, ranker `active_energy`, λ = 1e-3, min_channels 128. The code's defaults stand otherwise (auto shrinkage on, exact covariance, fp32). The job seeds torch with 42 just before CORP runs, because CORP's own seed field is unused by its code and `subsample_tokens` draws from torch's generator. CORP-code is built first after pass 1, from the untouched model, so a failure of W-F-mix cannot change it.
  - **One change:** schedule `global` (one collection pass, the paper's setting per the lookup) instead of the example file's `layerwise`.
  - **Why:** layerwise re-collects fp64 statistics of every block after each block is pruned (24 rounds). In the first smoke run that took over 5 minutes on 4 photos without finishing, so 64 photos would need hours, beyond the cap. The smoke run was stopped (6 min).
- **Size:** sparsity 36,891/98,304 of the MLP units, i.e. X32's cut with MLP units only. CORP's code cuts int(4096 × 0.37528) = 1,537 units in every block, so 36,888 units are removed: 75,583,512 parameters, 6,108 fewer than X32's cut (−0.002 % of the backbone). The parameter count is printed.
- **Calibration:** the backbone inputs MoGe-2 builds for X34's 64 KITTI calibration photos (85 × 42 tokens), in batches of 8, calib_samples 64. CORP's own option `subsample_tokens` is set to 1,369 tokens per image, the token count of CORP's DINOv2 calibration at 518 × 518, to keep the fp64 collection inside the time cap.
- **Logging:** CORP's own log goes to `corp.log`. The λ used and the condition number per block are printed.
- **Departures from the paper:**
  - the score is `active_energy`, not E·‖W‖;
  - the ridge is max(1e-3, automatic shrinkage), not a fixed 1e-3;
  - MLP units only, no query/key cut;
  - 64 KITTI photos, not 6,000 NYUv2 and ADE20K images at 518².

## 2. Photos (fixed before any number)
- **List:** `sample_b.json` (sha256 b4acc0c2…), made by `sample_b.py` with seed 20261226.
- **Source:**
  - X22's photo list (`code/x22/list.json`) for NYUv2, ETH3D, iBims-1, DDAD and HAMMER, with ETH3D's three refused scenes already left out;
  - for DIODE, which X22 did not run, the shared photo list (`errors_44runs.npz`; place = scan).
- **Frame:** X22's W frame: the photo as the benchmark stores it, its stored depth, and the true camera in pixels (K) or none (U).
- **Test:** at most 200 photos per set, spread over places as evenly as possible (round robin over places in seeded order; seeded order inside a place). `sample_b.json` stores each set sorted by file name. The job runs each set in round robin over its places (seeded place order [20261226, 34, k]), and the sets in round robin, so a run cut by time keeps both the sets and the places within each set in step (review round 1, finding 1; selftest):

  | set | photos | places |
  |---|---|---|
  | NYUv2 | 200 | 141 |
  | ETH3D | 200 | 10 |
  | iBims-1 | 100 | 100 |
  | DDAD | 200 | 42 |
  | HAMMER | 200 | 7 |
  | DIODE | 200 | 16 |
  | total | 1,100 | |

  The cap of 200 comes from the GPU cap.
- **Dev pool (W-F-mix only):** 64 photos.
  - 16 of X34's 64 KITTI calibration photos;
  - 16 NYUv2 photos, 1 from each of 16 places;
  - 16 DIODE photos, 4 from each of 2 indoor and 2 outdoor places;
  - 16 DDAD photos, 2 from each of 8 places.
  - These 28 places are kept out of the test (checked).

## 3. Metrics (protocol beside every number)
- **Per test photo, arm and camera (K, U):**
  - AbsRel and e = median ln(d/d*), from X32's metrics over the pixels with stored truth;
  - a prediction that is not finite or is ≤ 0 is set to 1e-3 m and counted;
  - raw metric depth, no alignment, 3600 tokens, fp32 with TF32 off;
  - one network pass per photo, then MoGe's own `infer()` for U and K (as X22 and X32).
- **Pooled value of an arm:** per set, the mean over places of the place means. Pooled = the mean of the six set values (sets equal, places equal within a set).
- **Interval:** 10,000 redraws of the places within every set, seed 20261226, percentile 95 %.

## 4. Mark (primary: AbsRel with the true camera, K; `analyze_b.py`)
- r_s = AbsRel_s(W-F) / AbsRel_s(full) in each set, where AbsRel_s is the mean over places of the place means.
- **Primary r = the mean of the six r_s** (sets equal), with the interval of the same mean over the paired place redraws.
- Settled before the freeze (review round 1, finding 6). The ratio of the set-equal means would weight each set by the full model's error, so the high-error sets would count more. It is printed beside r as description.
- **LITTLE LOSS:** r ≤ 1.05, the interval's upper end ≤ 1.10, and every r_s ≤ 1.20.
- **KILL:** the interval's lower end > 1.10.
- **NOT SHOWN:** anything else.
- **NOT DECIDED** in any of these cases:
  - full or W-F missing;
  - `done.json` missing, i.e. the job did not end normally;
  - a set with less than half of its photos done (time);
  - a non-finite AbsRel on a photo that has truth.
- **Photos with no stored truth pixel** are left out for every arm and listed.
- **A smoke run** is never analysed.
- **U-mode AbsRel** goes through the same computation as description.
- **Printed per set:** full, W-F, r_s with its interval, and ViT-B, W-F-mix and CORP-code beside them.
- **Description:** W-F/ViT-B, W-F-mix/full, CORP-code/full and W-F/CORP-code, pooled, with intervals.

## 5. Gates (in the job; a failure stops the run unless stated)
- **G0:** the frozen inputs' sha256 (sample_b.json, wf_mask.npz, X32's sample.json, x22_ref.json, x34_wf_ref.json), and the 14 CORP files against `corp_files.sha256`; the weights' sha (ViT-L in X32's loader, ViT-B checked).
- **G1:** the rebuilt W-F zeroes exactly 75,589,656 entries (otherwise the run stops). W-F-mix must zero the same number, or the arm is dropped and named.
- **G2 (control for the frozen mask):** the rebuilt W-F reproduces X34's own W-F records on 4 KITTI held-out photos (`x34_wf_ref.json`) in U and K.
  - The limit is |Δ AbsRel| ≤ 1e-6 on X34's card (RTX 4500 Ada) and ≤ 1e-4 on any other card, whose arithmetic differs in the last digits.
  - It fails if the compensation or its application is rebuilt wrongly. The mask itself is checked exactly by G1 and by the selftest (against X34's plan).
- **G3 (control for the frame and the scoring):** the full model on whole photos reproduces X22's MoGe-2 errors (`x22_ref.json`, median ln ratio, U and K) on the first 2 test photos of the five sets X22 ran: at least 16 values, |Δ e| ≤ 1e-3.
  - **Why 1e-3:** it is X22's own C2 tolerance. X22 ran on rlab7 with cuDNN TF32 on by default, and here it is off; the smoke runs found 8.9e-5. A wrong frame, camera or score moves e by 1e-2 or more, so G3 still fails on those.
- **Description arms cannot stop or delay the verdict.**
  - Pass 1 evaluates full, W-F and ViT-B on every test photo, and `done.json` is written (atomically) right after it. Only then are CORP-code and W-F-mix built, and evaluated in pass 2. Pass 2 is guarded too, and rewrites `done.json` when it ends. The verdict needs only pass 1's entry.
  - Each description arm is built inside its own guard: on any error it is dropped and named.
  - Neither is started after 50 min. CORP-code must report success.
  - Pass 2 is cut by the same hard stop, and its coverage is printed.
- **Time:** the run stops at the hard stop of 60 min; records are flushed after every photo.
- **Selftest (CPU, before the freeze):** `selftest_b.py`, all checks pass. It covers:
  - the frozen files and the mask against X34's plan;
  - the GPU metrics against X32's;
  - the order of photos;
  - the mark on made-up records;
  - NOT DECIDED.

## 6. Compute, storage, records
- **Compute:** iLab Slurm, one GPU.
  - The group may hold one node at a time, and another session's job held rlab3 (RTX A4000, 16 GB) when this was written. So the job is not pinned to a node; the card is printed. Every comparison in the mark is paired within the run, so the card does not enter the verdict; only G2's limit depends on it.
  - **Smoke runs:** limit 10 min, `--smoke` = 3 test photos per set, a dev pool of one photo per set, and 4 CORP calibration photos. They are never analysed; only gates and timing are looked at.
    - smoke1 (layerwise CORP) was stopped after 6 min;
    - smoke2 ran 2.3 min; its accidental analysis output was deleted unread (review finding 3);
    - smoke3 (old code) was cancelled before it started;
    - smoke4 runs the frozen code.
  - **Main run:** limit 65 min, hard stop 60 (the lead's decision of 2026-12-25, `RUN_LOG.md`).
    - On the A4000, pass 1 (1,100 photos × 3 arms) is expected to end near 41 min.
    - The description arms are then built (about 4 min) and evaluated until the hard stop. They are expected to cover about half of the photos, in round robin, so every set and place is in step; their coverage is printed.
  - Expected about 35 min: 1,100 photos × 5 arms × about 0.3 s, plus calibration.
  - **Budget:** the lead raised X34b's cap to **1.3 GPU h** (78 min) on 2026-12-25 so that the run fits the slower card (`RUN_LOG.md`).
    - Used before the freeze: smoke1 6.0 min, smoke2 2.3 min, smoke4 2.7 min = 11.0 min.
    - The main run's limit is 65 min, so the worst case is 76 min, inside the cap.
  - (The recipe diagnostic, 2.8 min, is counted under X34.)
- **Storage:** records.jsonl, mix_mask.npz, run log, verdict; well under 2 GB. No depth map or weight is kept.
- **Login name:** remote outputs are scrubbed on the cluster (GNU sed) or with `perl -pe 's/\bva\d{3}\b/\$USER/g'` on the Mac. `git grep -lwE 'va[0-9][0-9][0-9]'` lists none of X34b's files at each commit.
- **Blocked actions** stay blocked (team rule §12).

## 7. Review and recount
- **Before the freeze:** one fresh reviewer.
- **After the run:** a blind recount of the mark numbers (r and its interval, every r_s, the verdict) by an agent with its own code, from records.jsonl.

## 8. Limits, stated before the result
- **Exposed sets,** development use: this can confirm or limit X34's KITTI description, not establish a claim on fresh data.
- **At most 200 photos per set.** HAMMER has 7 places and ETH3D 10, so their set intervals are wide.
- **The camera axis** lies off the middle on whole DDAD and iBims-1 photos (6.8° and 4.3°; X22), and MoGe assumes a centred axis. This is the same for every arm.
- **W-F's compensation means come from KITTI** (outdoor driving). Indoor sets test whether they transfer; W-F-mix is the description that shows what recalibrating would change.
- **W-F-mix is partly in-domain:**
  - it is calibrated on 3 of the 6 test sets;
  - its DIODE dev scans share scenes 00020–00022 with test scans, since DIODE places are scans.
  - So it is an upper-side description, not a fair transfer test.
- **CORP-code** is CORP's DINOv2 example (MLP only, its default score), run with the paper's global schedule, not the paper's exact setting (CORP_METHOD in the literature map). It is calibrated on KITTI photos at MoGe's resolution, not on NYUv2/ADE20K at 518².
- **ViT-B** has 104.7 M parameters against the pruned ViT-L's 250.6 M. It is the lead's yardstick, not an equal-size comparison.
