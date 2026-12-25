# X33 result: which per-block signal predicts the cost of removing or compressing a block of MoGe-2 ViT-L?

**Removal (primary): NEITHER.** Block influence (d) comes closest: ρ = +0.61, but its 95 % interval [+0.20, +0.84] does not exclude 0.3. **SVD compression (secondary): KILL**: no signal predicts it.

The rules were frozen at c97e3f2 before any X33 number (`RULES.md`, one fresh reviewer: `review/REVIEW.md`). One run: job 2109696.

## Protocol (beside every number below)
- **Model and inputs:** MoGe-2 ViT-L, frozen, 3600 tokens, fp32.
- **Photos:**
  - KITTI 750×375: X32's 64 calibration photos (7 drives not recorded on 2011-09-26);
  - NYUv2 640×480: 64 photos from 64 places (`sample_nyu.json`).
- **Ground truth:** cost = AbsRel(arm) − AbsRel(full), mean over photos; raw metric depth, no alignment; **K** = true camera given. Arms:
  - removal = block i replaced by the identity;
  - SVD = block i's four matrices at ranks 576/384/614/614, which removes 25.002 % of the block's parameters.
- **Statistics:** ρ = Spearman over the 24 blocks. Intervals: 95 % percentile, 10,000 redraws of blocks *and* places (drives; each NYUv2 photo is its own place). p = one-sided permutation test against random orderings.
- **(f)** = 23 − block index, read as "later = less important" (the lead's baseline). "− (f)" is the paired lead of a signal's ρ over the ρ of (f).

## 1. Removal cost on KITTI calibration (primary; AbsRel K)

| signal | ρ | 95 % | p | partial ρ given (f) | − (f) |
|---|---|---|---|---|---|
| (a) Fisher (X32's) | +0.416 | [−0.045, +0.765] | .022 | +0.261 [−0.057, +0.601] | +0.711 [−0.196, +1.477] |
| (b) OBD, Σ F·w² | +0.454 | [−0.025, +0.798] | .014 | +0.381 [−0.038, +0.684] | +0.740 [−0.171, +1.507] |
| (c) fine-tuning delta vs DINOv2 | +0.163 | [−0.324, +0.572] | .23 | −0.137 [−0.427, +0.368] | +0.452 [−0.408, +1.218] |
| **(d) block influence, 1 − cos** | **+0.612** | **[+0.199, +0.835]** | .0005 | +0.541 [+0.022, +0.816] | +0.881 [+0.196, +1.454] |
| (e) random | −0.269 | [−0.621, +0.206] | .90 | | |
| (f) block index, later = less important | **−0.342** | [−0.725, +0.166] | .95 | | |
| planted control, built at ρ ≈ .70 | +0.683 | [+0.322, +0.891] | .0003 | | |
| planted control, built at ρ ≈ .40 | +0.399 | [−0.022, +0.712] | .029 | | |

**Marks (RULES §5):**
- **Brief's bar.** No candidate clears it. (d) has ρ ≥ 0.6 and beats random, but its lower bound 0.199 ≤ 0.3. The planted signal at ρ = .68 does clear it (lower bound .32), so the bar is reachable with 24 blocks, just barely.
- **Kill.** (d)'s interval excludes 0, so this is not a KILL. Outcome: **NEITHER**.

**Controls:**
- **Planted control:** recovered exactly (ρ .6835 by the job's own arithmetic and by the analysis).
- **Ground-truth reliability:** split-half .990 (Spearman–Brown .995).
- **Gradient pass vs X32's `fisher.json`:** block scores agree to 2.1e-6 relative, Spearman 1.000.
- **Failures:** no arm failed, and no pixel was non-finite or ≤ 0 in any arm.

**Where the costs sit.**
- **Costliest:** removing block 1 costs +0.510 AbsRel K, and block 23 costs +0.327. Next come 22 (+0.107), 18 (+0.087), 17 (+0.075) and 7 (+0.072).
- **Cheapest:** five removals *lower* raw AbsRel K slightly (blocks 0, 10, 11, 13, 14; between −0.012 and −0.004). Blocks 2, 5 and 15 cost ≤ 0.011.
- **What each signal sees:**
  - Fisher and OBD rank block 1 21st of 24, and block 23 first.
  - (d) ranks block 1 third and block 23 first.
  - The fine-tuning delta ranks block 1 23rd and block 23 21st.
  - This is the concrete reason Fisher "runs the wrong way" at the early end (X32): it misses block 1, the single costliest removal.

**The lead's baseline points the other way.** For single-block removal, later blocks are on the whole *costlier*: ρ(f) = −0.342. Every candidate therefore "beats (f)" in point estimate; only (d)'s lead is outside noise.

**Other protocols, removal (description):**

| protocol | (a) | (b) | (c) | (d) | (f) |
|---|---|---|---|---|---|
| U (no camera) | +.40 [−.04, +.76] | +.44 [−.03, +.79] | +.36 [−.13, +.76] | +.46 [+.05, +.78] | −.47 [−.80, +.01] |
| K, \|ln scale\| | +.25 | +.32 | +.00 | +.58 [+.14, +.85] | −.20 |
| K, AbsRel with each photo's scale removed | +.56 [+.17, +.80] | +.57 [+.17, +.81] | +.38 | +.59 [+.20, +.79] | −.46 [−.74, −.06] |

Once the metric scale is factored out, Fisher and OBD rise to the level of (d). Part of what they miss in raw AbsRel is the scale damage. Block 1's removal is mostly scale damage: +0.510 raw against +0.042 with the scale removed.

**Description-only signals (removal, K):**
- Full-Fisher quadratic for zeroing the matrices: +.26.
- Exact-removal quadratic via the LayerScales: +.28.
- First-order Taylor terms: matrices +.32, LayerScales +.37 [−.08, +.72].
- SVD-residual OBD: +.38.
- Tap indicator (blocks 5, 11, 17, 23): +.08.
- None is better than (d).

## 2. SVD cost on KITTI calibration (secondary; AbsRel K)
- **Candidates:** (a) +.210, (b) +.310, (c) +.227, (d) +.312, each with an interval that includes 0 (widest: (b) [−.298, +.778]). (e) +.061; (f) −.380 [−.762, +.205].
- **Outcome:** **KILL**. No candidate's interval excludes 0.
- **The theory-matched signals** do no better: SVD-residual OBD +.330 [−.251, +.766]; its full quadratic +.203.
- **The costs are small:** |cost| < 0.01 for 21 blocks, block 21 +0.027, block 23 +0.074. Split-half .977 (Spearman–Brown .988), so they are measured reliably, yet nothing predicts them.

## 3. Predictions written before the run (RULES §6)

| | prediction | outcome |
|---|---|---|
| P1 | (b) OBD beats (a) Fisher on removal (second-order theory) | **NOT SHOWN.** ρ_b − ρ_a = +0.029 [−0.073, +0.152]. The full-quadratic versions do *worse* (+.26, +.28). |
| P2 | (d) block influence is the best of a–d | **Held on the point estimate.** Its lead over the runner-up (b) is +0.141 [−0.227, +0.587], not shown. |
| P3 | (c) fine-tuning delta has a negative ρ (the lead's prior from language models) | **Did not hold:** +0.163 [−0.324, +0.572]. The delta carries no usable signal either way. All 24 blocks moved 9–13 % from DINOv2 (median cosine .994), with no ordering that tracks cost. |
| P4 | KITTI and indoor removal rankings agree, ρ ≥ 0.8 | **Did not hold:** ρ = 0.752 (§4). |

## 4. Domain: KITTI against indoor (NYUv2), RULES §4
- **Removal:** ρ(KITTI cost, indoor cost) = **+0.752 [+0.449, +0.861]** → **UNRESOLVED** under the frozen classes. MODEL needs ρ ≥ .8 with lower bound ≥ .6; DOMAIN needs upper bound < .6.
  - Both rankings are highly reliable (Spearman–Brown .995 KITTI, .988 indoor), so the gap from 1 is not noise: disattenuated ρ = 0.759.
  - Most of the ranking is shared. Blocks 1 and 23 are costly in both domains.
  - Parts are domain-specific: block 21 costs +0.223 indoors against +0.035 on KITTI; block 1 costs +0.127 indoors against +0.510 on KITTI.
- **SVD:** ρ = +0.190 [−0.496, +0.688] → UNRESOLVED. The indoor SVD costs are less reliable (Spearman–Brown .656).
- **The signals are more stable across domains than the costs.** KITTI-vs-indoor ρ: Fisher .939 [.749, .991], OBD .970 [.849, .995], block influence .859 [.573, .978].
  - So the signals do not follow the domain-specific part of the cost.
  - The KITTI block-influence ranking predicts the *indoor* removal cost at +0.630 [+0.251, +0.866]; Fisher at +0.376 and OBD at +0.415, both with intervals that include 0.
- **Within indoor (removal, K):** (d) +0.497 [+0.096, +0.802]; (a) +0.337; (b) +0.353; (c) +0.001; (f) −0.236.

## 5. Held-out check (KITTI 2011-09-26 drives; description)
- **Coverage:** 66 of 200 held-out photos, covering all 21 drives (round-robin). The run stopped there at its hard stop; RULES §8 requires at least 21.
- **Removal:** calibration vs held-out ranking ρ = **+0.994 [+0.897, +0.997]**. The removal-cost ranking is a property of the model on KITTI driving, across drives and recording days.
- **SVD:** ρ = +0.992. Its interval [+0.500, +0.991] lies *below* the point estimate, a known downward bias of the redraws when the noisier set is redrawn (see the limits).
- **Calibration signals against the held-out removal cost:** (a) +.419, (b) +.453, (c) +.158, (d) +.623, (f) −.336. These are the calibration values again, to within .02.

## 6. What this means for the compression line
- **Which signal predicts single-block removal?**
  - None of the gradient signals predicts it well enough to pass. Block influence (1 − cos) is the best, at about ρ = .6. It is the only candidate that beats the block index and catches block 1, and the only one whose KITTI ranking predicts the indoor cost.
  - Fisher and OBD mostly track depth, rank late blocks high, and miss block 1. The theory-preferred OBD is no better than Fisher.
  - The fine-tuning delta, "where learning happened" in the most literal sense, carries no usable signal.
- **What about compression by truncated SVD?** No signal predicts its per-block cost.
- **Model or domain?** The removal ranking is stable across KITTI drives (ρ .99) and largely, but not fully, shared with indoor scenes (ρ .75, reliably below 1). Part of it is a property of the model; part depends on the scene domain.
- **For X34/X35 (description only):** if a per-block signal is to choose blocks, block influence is the one the data support. The measured calibration costs (`out/cost_cal.json`) are better still for KITTI, since they are the target itself. Single-block costs do not say what removing *several* blocks at once costs (X32: six at once wrecks the model).

## 7. Limits
- **Single blocks only.** Costs of block sets are not sums; this was not tested.
- **24 blocks.** Even the planted ρ = .68 barely clears the bar. An interval excludes 0 only from about ρ ≈ .4 (planted .40: [−.02, +.71]), so KILL means "no signal reaches about .4".
- **Downward bias of the intervals.** Where a ground truth is noisy, its redraws are noisier than the full-sample estimate, so the interval sits low relative to ρ. This is mild for the primary removal table (reliability .995): the planted and (d) intervals are near-symmetric in Fisher-z. It is visible for the indoor SVD and held-out SVD rows; their intervals should not be read at face value.
- **Raw AbsRel mixes scale with structure.** Five removals lower raw AbsRel K. The scale-removed protocol changes the ordering of the signals (§1).
- **Two domains, one model.** NYUv2 places are the //8 convention; each indoor photo is its own cluster, so the indoor intervals may be too narrow.
- **Known before the freeze:** X32's Fisher-depth result and the lead's literature prior. Both are stated in RULES §0.

## 8. Run, budget, files
- **Freeze:** c97e3f2. Calibration costs for X35: `out/cost_cal.json` (sha256 41bc8494…102e99, commit 9ca59f2), sent to the lead before any held-out number was read.
- **Run:** job 2109696 on ilab3 (RTX 4500 Ada), 40 min 19 s. A first job (2109680, 30-min limit) was cancelled after 34 s, at the lead's 45-min yes. It was still loading weights and wrote no record (`out/run1_aborted.run.out.txt`).
  - GPU total 0.68 h, of the 0.75 h the lead approved.
  - Downloads: 1.22 GB (DINOv2 ViT-L/14, Apache 2.0; `DOWNLOADS.md`), of 3 GB.
- **Phases:** `cal`, `nyu`, `cal_svd` and `nyu_svd` complete (64/64 each, 64 gradient passes per domain); `held` 66/200 photos at the hard stop.
- **Gates:** G1 0.0, G1c 0.0, G1d 0.0, G2 25.002 %, G3 median cosine .994 (so (c) is measured).
- **Verdict of record:** `out/verdict_of_record.json` and `out/analyze_of_record.out.txt` (`analyze.py` with X32's `fisher.json`). The in-job first look (`out/verdict.json`) gives the same marks.
- **Records:** `out/records.jsonl` (9,634 lines, sha256 cc3ec03e…), `out/signals_*.json`, `out/cost_cal*.json`, `out/dino.json`, `out/planted.json`, `out/status.json`, and the logs.

## 9. Blind recount (verdict numbers only; `review/blind_recount/`)
- **Method:** an agent with its own code read only `RULES.md` and the records and signal files. It did not see `analyze.py` or any output.
- **Point estimates:** all agree exactly (3 decimals):
  - ρ: (a) .416, (b) .454, (c) .163, (d) .612, (e) −.269, (f) −.342, planted .683;
  - split-half .990 (Spearman–Brown .995);
  - KITTI vs indoor .752.
- **Intervals** (own bootstrap, another seed): within .01 of mine.
  - (d) [.207, .834]; (a) [−.042, .766]; (b) [−.016, .795]; (c) [−.327, .570]; (f) [−.725, .160]; planted [.319, .889];
  - (d) − (f) [.205, 1.444].
- **Its own reading of the marks:** **NEITHER**, the same as mine.
- **Not in its scope:** the X32 Fisher cross-check (the file was not on its list); that check is in §1.
