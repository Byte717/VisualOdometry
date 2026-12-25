# X33: which per-block signal predicts the real cost of removing or compressing a block? (MoGe-2 ViT-L, frozen)

Written 2026-12-25 before any X33 model number; frozen at the commit that adds this folder, after one fresh reviewer (13 findings, all taken in or answered: `review/REVIEW.md`) and two notes from the team lead (signal (f), the prior for (c)). The brief from the team lead is kept verbatim in `BRIEF.md`. This is one branch of the owner's reopened "backward threading" deep dive; the sibling X32 (frozen 6fd4461) supplies the photos, metrics and Fisher definition, copied here and never edited there.

Code in `code/`:
- `x33.py` is the job (parts copied from X32 are marked [X32]);
- `analyze.py` computes the verdict and all tables from the job's files;
- `selftest.py` runs the CPU checks (48, all pass before the freeze). They include an integration run of the job's own passes on a toy stand-in for MoGe-2;
- `sample_nyu.py` and `sample_nyu.json` fix the indoor photos; `sample.json` is X32's file, copied byte for byte;
- `job.sbatch` runs it on the cluster.

## 0. What the closed record says (read before design)
- **12-24 record** (`research_ideas/partition_gradient/REPORT.md` §1, §4): per-layer usefulness scores "mostly re-discover layer depth and size"; within depth they said almost nothing, and the layers that helped most were the *least* compressible. Where recorded gradients did pay was as a metric *inside* each layer (K-FAC), not as one score per layer. That line was closed by the owner and is now reopened.
- **What this changes here.** All 24 blocks have the same size, so size cannot confound. Depth can: every table also gives the block index as a signal and each signal's partial Spearman given the block index (description).
- **Owner's loop** (`research_ideas/backward_threading/REPORT.md`): threading a later layer back into an earlier one damaged trained nets without retraining. X33 tests no threading; it only asks which signal ranks the blocks.
- **Known before this freeze (stated so the predictions can be read fairly):**
  - X32's result (db6c70f, same model and the same 64 calibration photos): its Fisher score tracks block depth (Spearman .89 with the block index; split-half .975). The lowest-Fisher blocks are the earliest, and removing them (six at once, threaded) was worse than random by +.073 AbsRel. Signal (a)'s ranking is therefore known, and it probably runs the wrong way for removal cost.
  - The lead's literature note (`research_autonomy/context/online/COMPRESSION_LIT.md`, b84a6b2), on language models: the fine-tuning change points the wrong way (layers that change most are cheaper to remove; rank correlation −.21 to −.76 on 8 transformers); Fisher has the right sign but varies (+.74, +.25); block influence is weak there (−.15 to −.46) but above .90 in the VGGT geometry models. No such test on a vision transformer was found.

## 1. Model and photos (fixed before any number)
- **Model:** MoGe-2 ViT-L (`microsoft/moge-2-vitl`, sha256 3eefd4ab…cd5), frozen. Its backbone is DINOv2 ViT-L/14 without registers (24 blocks), as the checkpoint's `model_config` says (`dinov2_vitl14`). MoGe-2 reads the outputs of blocks 5, 11, 17, 23; block 23 also gives the class token behind the metric scale.
- **Settings ([X32]):** 3600 tokens, fp32 with TF32 off, MoGe's own `infer()` for both cameras: U (camera not given) and K (true camera given, `fov_x` from the loader's intrinsics).
- **KITTI:** X32's `sample.json` (sha256 47679ab07683e25a80208e8a2c9e38f09ceac4c99fb8161d8710e6dd53dcfd18), cut by MoGe's benchmark loader at 750×375.
  - Calibration: 64 photos from the 7 drives *not* recorded on 2011-09-26. **All signals and the verdict use these.**
  - Held-out: 200 photos from the 21 drives of 2011-09-26, a check only.
- **Indoor:** NYUv2 at MoGe's benchmark size 640×480 (`sample_nyu.json`, sha256 6d75a979985df27a19c3b1bb97941b29aa447db83b30df691d9d5fc9d4421251).
  - **Places:** the project's convention, place = photo number // 8 (X18 RULES, Table 5), 157 places.
  - **Draw:** 64 places drawn at random (seed [20261225, 33]), one photo from each. The other 93 places are unused.
  - **Why it qualifies:** NYUv2 is exposed (RULES §3), so this is a development use. No NYUv2 place is held out anywhere in the project, so "disjoint from anything held out" holds trivially; the 64 places are disjoint from each other by construction.
  - **Why NYUv2 rather than iBims-1:** NYUv2 has a place convention; iBims-1's rooms are unknown (X15), so its places could not be checked.

## 2. Ground truth (per block i = 0..23, one block at a time)
- **skip_i (removal):** position i returns its input unchanged (identity); the other 23 blocks run as usual.
- **svd_i (compression):** block i's four matrices (qkv, proj, fc1, fc2) are replaced by their truncated SVD at ranks qkv 576, proj 384, fc1 614, fc2 614.
  - That removes 3,149,824 of the block's 12,598,272 parameters = 25.002 % (gate G2).
  - Biases, norms and LayerScales stay.
  - The factors are multiplied back into a dense matrix, which computes the same function ([X32]).
- **Metrics per photo ([X32] `metrics`):** AbsRel = mean over valid pixels of |d − d*|/d*; e = median of ln(d/d*), reported as |e| ("|ln scale|"). Raw metric depth, no alignment; a non-finite or ≤ 0 prediction is set to 1e-3 m and counted, never dropped.
- **Cost of an arm:** the mean over photos of [metric(arm) − metric(full)], paired per photo.
- **Primary ground truth:** removal cost in AbsRel with the true camera (K), on the 64 calibration photos. Secondary: the SVD cost in AbsRel K. Description: U and |ln scale| for both, and `absrel_med`, AbsRel after removing each photo's median scale (prediction × e^(−e)), which separates structural damage from a shift of the metric scale.
- **Failures are kept, never dropped (review point 3):**
  - an arm whose `infer()` raises (for example MoGe's scipy solver on a wrecked prediction) is written with its error and takes the phase's worst finite value of that metric, as a catastrophic arm;
  - a photo whose full pass fails is left out of every arm and counted;
  - failure counts per arm, and the share of non-finite or ≤ 0 pixels per arm, are printed.
- **Speed-up that changes nothing:** for arm i, positions before i replay the full pass's cached block outputs instead of recomputing them. Gates G1c and G1d check that this is exact on the real model; the selftest checks it on a toy stack.

## 3. Signals (on the same 64 calibration photos)
**Verdict-bearing:**

| | signal | per block b |
|---|---|---|
| a | Fisher, X32's definition | mean over photos of the mean, over the 12,582,912 weights of the four matrices, of the squared gradient of X32's depth loss |
| b | OBD saliency | Σ_w F_w·w² over the four matrices, F_w = mean over photos of g_w² |
| c | fine-tuning delta | ‖W_MoGe − W_DINOv2‖ / ‖W_DINOv2‖, the four matrices taken together |
| d | block influence | mean over photos and all tokens (class token included) of 1 − cos(block input, block output), from the full pass |
| e | random | a fixed seeded draw, U(0,1) per block (seed [20261225, 33, 5]): the negative control row |
| f | block index (the lead's baseline) | 23 − b: later means less important. Not a candidate: every candidate must beat it (§5) |

- **Depth loss ([X32]):** the mean over valid pixels of (ln d_K − ln d*)², with d_K MoGe-2's K-mode depth written out. Its shift gradient goes through MoGe's own shift solve by the implicit function theorem (`implicit_shift`). One backward pass per photo (batch 1, so the per-photo squared gradient is the empirical Fisher).
- **DINOv2 weights for (c):** the public `dinov2_vitl14_pretrain.pth`, the exact file MoGe-2's `init_weights()` loads. Apache 2.0; 1.22 GB; logged in `DOWNLOADS.md`.

**Description only** (computed in the same passes, never verdict):
- `b_full` = ½·mean over photos of (Σ_w g_w·w)²: the brief's ½·ΔwᵀFΔw for Δw = −w with the empirical Fisher, *without* the diagonal approximation.
- `g_gate` = ½·mean over photos of (Σ g_γ·γ)² over both LayerScales: the same quadratic for the exact removal. Skipping block i is exactly setting its two LayerScale vectors γ to 0; zeroing the four matrices is not, because the proj and fc2 biases stay.
- `h_svd_obd` = Σ_w F_w·(W − W_r)², and `h_svd_full` = ½·mean (Σ g·(W − W_r))²: the theory-matched signals for the SVD cost.
- `t1_w` = −mean over photos of Σ_w g_w·w and `t1_gate` = −mean of Σ g_γ·γ: the signed first-order Taylor terms of the same removals. The model is not at a minimum of the KITTI loss, so the linear term may matter more than the quadratic.
- `taps` = 1 for the blocks MoGe-2 reads (5, 11, 17, 23), else 0.
- `planted_04`: a second planted signal at ρ = 0.40 (§5), which shows the power behind the KILL mark.
- Each signal's partial Spearman with the cost given (f), raw and partialled, as the lead asked. If a signal is a monotone function of the block index, the partial value is undefined; it is printed as such, and that signal is "depth" by construction.

## 4. Domain (indoor)
The same ground truth (skip and SVD, all 24 blocks) and the photo-based signals (a, b, d and the description signals) are recomputed on the 64 NYUv2 photos. (c) and (e) do not depend on photos.

Reported:
- **Ranking agreement:** Spearman between the KITTI and indoor cost rankings (removal primary, SVD secondary), with an interval. Its split-half reliabilities and the disattenuated value are given beside it.
- **Signal agreement:** each photo-based signal's KITTI-vs-indoor Spearman, and how well the KITTI signal predicts the indoor cost.
- **The in-domain table on indoor photos:** the same signals against the indoor costs.

**Outcome, fixed now:**
- **MODEL** (the ranking is a property of the model): ρ ≥ 0.8 and the interval's lower bound ≥ 0.6.
- **DOMAIN:** the interval's upper bound < 0.6, while both sets' Spearman–Brown split-half reliabilities are ≥ 0.8, so the disagreement is not noise.
- **UNRESOLVED:** anything else.
- **NOT MEASURED:** fewer than 48 indoor photos completed (review point 1). From 48 to 64, the result is reported with its count.

## 5. Verdict (primary: removal cost, AbsRel K, calibration photos; `analyze.py`)
- **Correlation:** for each signal, the Spearman ρ over the 24 blocks between the signal and the cost (expected sign positive: a larger signal means a costlier block).
- **Interval:** 10,000 paired redraws, percentile 95 %, at two levels at once:
  - the 24 blocks are drawn with replacement, so the blocks are treated as a sample;
  - the places are drawn with replacement (the 7 calibration drives; each indoor photo is its own place), and both cost and signal are recomputed from the drawn photos.
  - Seeds are fixed in `analyze.py`. The same redraws serve every signal, so differences are paired.
  - The selftest shows 76 of 80 synthetic intervals covering a population ρ of 0.70 (95 %).
- **Beats random:** a one-sided permutation test, 10,000 permutations of the signal over the blocks, p < 0.05.

**Marks over the verdict-bearing signals a–d:**
- **The brief's bar:** ρ ≥ 0.6, a lower bound > 0.3, and a permutation p < 0.05 (beats random).
- **Beats (f) (the lead's baseline):** the paired interval of ρ_signal − ρ_(f), over the same redraws, lies above 0.
- **PASS:** some signal meets the brief's bar and beats (f).
  - Four signals are tried, so the pass must also hold at a Bonferroni level (98.75 % interval, lower bound > 0.3). If it does not, it is written "PASS (95 %), not robust to testing four signals".
- **DEPTH ONLY:** some signal meets the brief's bar, but none of those beats (f). The signal then adds nothing that the block index does not already give.
- **KILL:** every measured signal's interval includes 0.
- **NEITHER:** anything else. For example, a signal clearly negative: it blocks a kill and cannot pass, and the write-up names it.

**Before the mark:**
1. **NOT DECIDED** if any of these holds:
   - the calibration phase is incomplete (64 photos × 49 arms, and 64 gradient passes);
   - the random row (e) would meet the brief's bar;
   - the planted control is not recovered;
   - a verdict signal is not finite (review point 7);
   - the gradient pass disagrees with X32's `fisher.json` on the same photos: max relative difference of the block Fisher scores > 1e-2, or their Spearman < 0.99 (review point 4). The verdict of record is `analyze.py` rerun on the Mac with that file; the in-job analysis is a first look.
2. **UNINFORMATIVE** if the ground truth's Spearman–Brown-corrected split-half reliability is < 0.36 (= 0.6²). A perfect signal's ρ is then capped below about √0.36 = 0.6 (review point 9). The halves are even and odd photos in sample order, so each half spans all 7 drives.

**Planted positive control:**
- **Built by the job** with its own arithmetic (`job_costs`, separate from `analyze.py`) from the calibration removal records: the normal scores of the cost ranking plus seeded noise sized for ρ = 0.70. The first seed whose realised ρ lies within 0.02 of 0.70 is kept.
- **Saved** to `planted.json` along with the realised ρ.
- **Recovered** means `analyze.py` gets the same ρ to 1e-6 and lies within 0.02 of 0.70.
- **What it tests (review point 8):** the alignment of blocks, signs and photos in `analyze.py`, not the measurements (gates G1c, G1d and the X32 cross-check do that).
- **Its interval shows the power:** whether a true ρ of 0.70 can clear the "excludes 0.3" bar with 24 blocks. A planted signal has no photo noise, so it slightly overstates the power the real signals have.
- **A second planted signal at ρ = 0.40** (description) shows the power behind KILL. With 24 blocks an interval excludes 0 only from about ρ ≈ 0.4, so KILL means "no signal reaches about 0.4", not "no information".
- **If (c) fails gate G3,** it is NOT MEASURED, and the marks use a, b and d.

**Other outputs:**
- **Secondary verdict:** the same rule on the SVD cost (no planted control of its own; its own split-half).
- **Best signal:** the highest ρ among a–d, with the paired interval of its lead over the runner-up (description).
- **Held-out check (description):** the Spearman between the calibration and held-out cost rankings, with an interval; and each calibration signal against the held-out cost. The coverage (photos, drives) is printed.

## 6. Predictions (written before any data)
- **P1 (the brief's, second-order theory):** for removal cost, (b) beats (a).
  - Test: the paired interval of ρ_b − ρ_a.
  - Outcomes: HOLDS (lower bound > 0), NOT SHOWN (interval includes 0) or REVERSED (upper bound < 0).
  - I also record whether `b_full` and `g_gate` (the theory without the diagonal approximation, and on the exact removal) do better still: description.
- **P2 (mine):** block influence (d) is the best of a–d for removal cost, because it measures how much the block actually changes the stream.
- **P3 (the lead's prior from language models):** the fine-tuning delta (c) has a negative ρ with the removal cost: the blocks MoGe-2's training changed most are the cheaper ones to remove. Held if the point estimate is < 0; the interval is printed.
- **Expected, not a prediction (X32 is known):** (a) Fisher has a negative ρ with the removal cost.
- **P4 (mine):** the removal ranking is mostly a property of the model: KITTI vs indoor ρ ≥ 0.8.

The analysis prints each as held or not; none changes the marks.

## 7. Gates (in the job; a failure stops the run unless said otherwise)
- **G0:** the weights' sha256; both sample files' sha256; the output folder must hold no records yet.
- **G0b:** the taps must be (5, 11, 17, 23); no register tokens; every block has two LayerScales.
- **G1 ([X32]):** the written-out K depth equals `infer()`'s on calibration photo 1, max relative difference ≤ 1e-4.
- **G1c:** replaying the positions before i (i = 1, 12, 23) reproduces the full model's AbsRel U and K on calibration photo 1 to ≤ 1e-7.
- **G1d:** skip_12 with replay equals skip_12 run in full, to ≤ 1e-7.
- **G2:** the SVD arm removes between 25.00 % and 25.10 % of the block's parameters (25.002 %).
- **G3 (does not stop):**
  - checks: the DINOv2 file's sha256; all 96 matrix keys present with MoGe-2's shapes; the median cosine between MoGe-2's and DINOv2's matrices ≥ 0.5 (they share a lineage);
  - otherwise (c) is NOT MEASURED;
  - the all-parameter delta is description.
- **G4:** after each phase, the original weights (sums of all 96 matrices and the LayerScales) and the block list are unchanged.
- **Out of GPU memory in a gradient pass ([X32]):** one restart with checkpointed blocks (same values), logged.

## 8. Compute, storage, records
- **GPU:** ilab3 Slurm, one GPU (RTX 4500 Ada), limit 30 min = **0.5 GPU h**, hard stop 26 min. If the lead says yes before the launch, the limit is 45 min (0.75 GPU h) with a hard stop of 41 min, passed on the command line (`job.sbatch`). The analysis runs on CPU afterwards. `#SBATCH -c` is not used: iLab's Slurm rejects it (TOOLS.md).
- **Phases, in priority order (review point 1: removal first in both domains):**

  | phase | photos | what runs |
  |---|---|---|
  | `cal` | 64 calibration | gradient pass, then the full pass plus 24 removal arms |
  | `nyu` | 64 indoor | the same |
  | `cal_svd` | 64 calibration | the full pass plus 24 SVD arms |
  | `nyu_svd` | 64 indoor | the same |
  | `held` | up to 200 held-out | the full pass plus 24 removal and 24 SVD arms |

  - **Timing, from X32's run on this GPU:** 0.325 s per full pass with U and K; an arm replays about half the encoder, so about 0.2–0.26 s. A removal phase of 64 photos takes about 6–7 min, setup about 2–3 min, a gradient pass about 1 min. The job logs a projected end time after each phase's first photo.
  - **Expected at 30 min:** `cal`, `nyu` and `cal_svd` complete; `nyu_svd` is cut (domain SVD NOT MEASURED if under 48 photos); `held` does not start. At 45 min: all four complete, plus about 50 held-out photos.
  - **Held-out check (review point 2):** the brief's 200 photos do not fit in either budget. Held-out photos run round-robin over the 21 drives, so a cut pass still covers every drive about equally; at least 21 photos (one per drive) are needed to report it, otherwise it is NOT MEASURED.
  - The stop never interrupts a photo; a photo's lines are written together.
- **For X35 (the lead's request):** after `cal`, the job writes `cost_cal.json`, the per-block calibration removal costs (all metrics, photo ids, failures); after `cal_svd`, `cost_cal_svd.json`. I send their path and sha256 to the lead before I read any held-out number.
- **Download:** the DINOv2 file only, 1.22 GB of the 3 GB cap (`DOWNLOADS.md`).
- **Records** (`out/`):
  - `records.jsonl`, one line per phase, arm and photo;
  - `signals_<phase>.json` (per-photo gradient statistics, block influence);
  - `cost_cal.json`, `cost_cal_svd.json`, `dino.json`, `planted.json`, `status.json`;
  - `verdict.json`, `run.out.txt`, `analyze.out.txt` and the Slurm log.
  - No depth maps are kept. A few MB in all.
- **Login name (§11):** every remote output is piped through `sed -E 's/\bva[0-9]{3}\b/$USER/g'` *on the cluster* (the Mac's sed has no `\b`). Before each commit, `git grep -lwE 'va[0-9][0-9][0-9]'` must list none of X33's files.
- **Blocked actions** stay blocked (§12).

## 9. Review and recount
- **Before the freeze:** one fresh reviewer reads these rules and the code. Findings and replies go in `review/REVIEW.md`.
- **After the run:** a blind recount of the verdict numbers only, by an agent with its own code reading `records.jsonl`, `signals_cal.json`, `dino.json` and `planted.json`. Recounted:
  - ρ of a–f and of the planted signal with the removal cost, and the a–d leads over (f);
  - the split-half reliability;
  - the KITTI-vs-indoor ρ.
- **Write-up:** `RESULT.md` gets the marks, the signal-vs-ground-truth tables with their protocol, the domain result, the predictions and the limits. X34 and X35 may cite the table as description only.

## 10. Limits, stated before the result
- **Single-block costs only.** Removing or compressing six blocks at once (X32) is not the sum of six single-block costs. A signal that ranks single blocks well may still choose a poor *set*. X33 does not test sets.
- **24 blocks are few.** The intervals are wide; the planted control shows how wide at ρ = 0.70.
- **One model, two domains.** KITTI (driving) and NYUv2 (indoor) only. NYUv2's places are the //8 convention, which approximates scenes and is not verified.
- **The Fisher signals use the K-mode loss on KITTI-cut photos ([X32]).** The U-mode costs are description.
- **Depth.** A signal that only tracks depth cannot pass: it must beat (f). The partial Spearman given (f) shows what is left.
- **KILL's power.** With 24 blocks an interval excludes 0 only from about ρ ≈ 0.4 (see `planted_04`).
- **Indoor places.** NYUv2's //8 places may split one room into several places; each indoor photo is its own cluster, so the indoor intervals may be too narrow.

## 11. Known prior work (from memory, unverified; novelty questions go to the team lead)
- Optimal Brain Damage / Surgeon, the diagonal and full second-order saliencies (LeCun et al. 1990; Hassibi & Stork 1993).
- Fisher pruning.
- Fisher-weighted SVD (Hsu et al. 2022).
- Block-influence layer removal in large language models ("1 − cos", e.g. ShortGPT).
- Layer and block dropping in ViTs.
- Delta-based views of fine-tuning (task vectors, delta compression).

X33 claims no novelty. It measures which of these signals ranks this model's blocks.
