# X31: does DIODE's truth hold depth along the axis or range along the ray? Rules written before any DIODE depth value is opened
Session X31 ("x31-diode-axis-ray"), 2026-12-25. Spec: idea **X28-I3** in `PROJECT_CONTEXT/inbox/ideas/IDEAS_x28.md` (binding; this file only makes it exact). Approved by the team lead (D146 delegation). The team lead's ruling: the E28 / X12 SPEC 4 restriction on opening DIODE depth is **lifted for this convention check only**. DIODE is an exposed benchmark; this tests how its truth is stored, not a method. Every number of this check is labelled **[E]**.

## 0. What was known before writing
- X15 (`../X15_benchmark_check/RESULT.md`): the 771 DIODE validation photos of MoGe's copy are pure turns of one camera per scan; the photos give fx 1336 and fy 1321 px (the copy stores 1321.38 / 1321.74; the makers' file says 886.81 / 927.06). 607 of the 675 decisive pairs were usable; free-fit miss 0.14 px.
- E28 (`../X12_reasoned_ideas/E28_trace.md` and its second and third draws): all our code reads DIODE depth as depth along the axis; whether the file holds that is NOT SETTLED; the plane test was never run on DIODE. MoGe's loader (`moge/test/dataloader.py:189-208`, pinned) reads `depth.png` as axis depth, turns it into range with the stored lens, crops, then divides by the target ray length.
- On the cluster DIODE exists only as MoGe's copy (`vo/data/moge_eval/DIODE`: `image.jpg`, `depth.png` log-encoded 16 bit, `meta.json`, `segmentation.png`). There is no makers' `*_depth.npy`, so "raw" below means a direct decode of `depth.png`.
- Seen while checking the file format: the text fields of **one** `depth.png` (near 3.715, far 10.459 m). No depth value was read.
- Pure geometry, no data: with the measured lens, ½ ln(1+ρ²) averages **.0366** over the 1024 x 768 frame and reaches **.1039** in the corners (.0371 / .1051 with the stored lens).
- The program was tested on made-up scans and rooms on the Mac before this file was frozen (section 7). No DIODE, HAMMER, ETH3D or iBims-1 depth was opened for it.
- Read on the cluster before the freeze, with no depth values:
  - DIODE's entry in `all_benchmarks.json` (md5 d201d76f…, as X24 recorded): width 1024, height 768, split `.index.txt`, include_segmentation true, depth_unit 1.0.
  - The sizes of the photos and maps from their headers: HAMMER 1856 x 832, ETH3D 2048 x 1365, iBims-1 640 x 480, DIODE 1024 x 768.
  - X15's SIFT and matching timed on 12 photos each of three scans (photos only):
    - indoor scan 00183: about 740 points per photo, SIFT .18 s, matching .04 s per pair;
    - outdoor scans 00197 and 00201: 8,000 points (the cap), SIFT .4 s, matching about 2.9 s per pair.
- Changes after the two reviews are listed in `REVIEW.md`.

## 1. The question and the model
For a pixel whose ray makes angle φ with the optical axis, ρ² = ((u − 511.5)/1336)² + ((v − 383.5)/1321)² (u column, v row, pixel-centre coordinates), cos φ = (1+ρ²)^(−1/2). The model: **stored = z_axis · (1+ρ²)^(γ/2)**.
- γ = 0: depth along the axis (what all our code assumes).
- γ = 1: range along the ray.
- γ = −1: axis depth "converted" the wrong way.

Two photos of one scan differ only by a turn, so a point seen in both has the same range r. Then stored = r · (cos φ)^(1−γ), and for each matched point **ln(stored_B / stored_A) = (1 − γ) · ln(cos φ_B / cos φ_A)**. The right side's factor comes from pixel positions and the lens alone. No plane, no segmentation and no model are needed.

## 2. The pairs and the two readers
**Pairs:** X15's code, imported unchanged: `../X15_benchmark_check/lens.py` (sha256 must equal X15's FROZEN value 9a42834f…; the program stops otherwise). It gives the 675 decisive pairs (same scan; sideways 20° or tilt codes 20 apart) and SIFT matches with RANSAC (seed 20261224). A pair is **usable by X15** under X15's own rules (≥ 50 inliers, ≥ 40% of matches, ≥ 6 cells). Expected: 607. A different count is reported and does not stop the run. Only RANSAC inliers are used. If a pair has more than 1,500, a fixed random 1,500 are kept (seed = crc32 of "nameA|nameB"); the same points serve every reader and every copy.

**Regressor:** x = ln cos φ_B − ln cos φ_A, from the inlier positions in the raw photos, the measured lens (fx 1336, fy 1321) and the axis at (511.5, 383.5).

**Reader "raw":** `depth.png` decoded by this program's own code (1…65534 log-spaced between the PNG's near and far; 0 unknown; 65535 infinite; a legacy `unit` multiplied in). On every file it is compared with MoGe's `read_depth`; the share that agrees (same valid pixels, relative difference ≤ 1e-5) is printed.

**Reader "loader" (the scored truth):** the pinned MoGe loader `EvalDataLoaderPipeline` (`vo/code/third_party/moge_pinned`, threading helper stubbed as in `code/prep_mogeeval.py`). It runs `_load_instance` and then `_process_instance`, with DIODE's size from its entry in `vo/code/FoundationGeo/configs/eval/all_benchmarks.json` (1024 x 768). Only the options that touch depth are passed (depth_unit, drop_max_depth, has_sharp_boundary). Options that only read extra files (segmentation, normal, split) are not passed. For DIODE this means depth_unit 1.0. A match point is carried into the loader's frame through the loader's own rotation (axis to the middle) and its target lens: raw uv → ray → R → target lens → target pixel. The regressor stays the same.

**Truth at a match (both readers):** the 3 x 3 pixels around the nearest pixel. All nine must be valid (finite, > 0) and (max − min) ≤ 2% of their median. The value is the median of the nine. DEPTH_GUARD: every map must have exactly its photo's size, or the run stops. There is no other rule for a bad map.

## 3. Per pair, per scene, and the marks
**Per pair and reader:** keep matches with truth in both photos; y = ln(truth_B / truth_A). Theil-Sen slope b of y on x (median of all pairwise slopes, |Δx| > 1e-9); intercept a = median(y − b x); **γ = 1 − b**. Drop the pair, in this order, if: fewer than 30 matches with truth; the spread of x (95th − 5th percentile) is under .02; or the median |y − a − b x| exceeds **.005** (parallax). Every drop is counted with its reason.

**Pooled and per scene:** this file reads the spec's "per scene: the median; a scene bootstrap" as follows. The headline is the median of the per-pair γ over all usable pairs, and its 95% range from 10,000 scene redraws: X15's `rng95` (whole scenes redrawn with all their pairs, seed 20261224; 6 scenes, so the range is rough). Scene 00022 holds about 39% of X15's usable pairs. So the **median of the six scene medians**, with the same scene redraws, is printed beside the headline; it has no vote. Only MISCODED, which has no range condition, could depend on this choice. Also printed per scene (n, median), by kind (sideways, tilt), indoor vs outdoor, the median intercept by kind (0 is expected for a pure turn), the median residual, and the median number of matches with truth.

**Marks (from the spec, fixed before any number):**
- **AXIS:** median in [−.1, .1] and range inside [−.2, .2].
- **RAY:** median in [.9, 1.1] and range inside [.8, 1.2].
- **MISCODED:** median in [−1.1, −.9]. The spec sets no range condition here.
- Otherwise **UNCLEAR**. Also UNCLEAR if fewer than 100 usable pairs or fewer than 4 scenes.

**The verdict** is the loader reader's mark, the truth as scored. It counts only if the made-up gate (section 5) and the controls (section 4.1 and 4.3) pass; otherwise it is UNCLEAR, with the failed control named. The raw mark is printed beside it.
- **Locating a fault:** for DIODE the pinned loader cannot change γ. It keeps the axis in the middle (R = I), its target lens differs from the stored one by .03%, and a reviewer measured max |ln(loader/raw)| ≈ 3e-5 on made-up maps. So the comparison checks resampling and the mapping only. The loader is blamed only if, per pair, the median |γ_loader − γ_raw| exceeds .05 or fewer than 90% of pairs agree within .02. If the marks differ while the pairs agree, the result reads "marks differ at a boundary". If both readers say RAY or MISCODED, the stored file itself carries it.
- **Which mechanism (addition to the spec, declared here):** range turned into axis depth with the makers' lens (886.81 / 927.06) instead of the true one gives about γ = −1.09 for sideways pairs, −.88 for tilt pairs and −1.08 pooled. A reviewer computed this on X15's geometry; the made-up plant gives −1.094 pooled and side − tilt = −.21. That would read MISCODED by the marks, but the cause differs, and so does the correction (ln cos φ_makers − ln cos φ, not ½ ln(1+ρ²)). So the by-kind medians decide how a result is named. The mark itself does not change.
  - **side − tilt ≤ −.15:** "range turned into axis depth with the makers' lens". This is reported whatever the mark.
  - **MISCODED with both kinds in [−1.1, −.9] and |side − tilt| ≤ .1:** "wrong-way conversion".
  - **Any other MISCODED:** "mechanism not identified".

**Printed, no vote:**
- γ on raw with the stored lens (1321.38 / 1321.74) and with the makers' lens (886.81 / 927.06).
- Raw vs loader per pair: the median difference and the share within .02.
- The median grey-level difference between the raw photo at a match and the loader's photo at the mapped point (a check of the mapping).
- The median of the scene medians, and side − tilt (see the mechanism rule above).

## 4. Controls on the real run
What each control can and cannot catch. Theil-Sen is exactly equivariant: adding c·x to y moves every slope by c. So the copies (4.1) and × .9 (4.3) can fail only through a fault in the code: a sign, the lens, the pixel grid or lost pairs. They are **mechanics checks**. The protection against plumbing errors with a realistic cause comes from the made-up gate (section 5), especially its makers'-lens plant. A k1 of ±.05 moves γ by only ∓.015 (reviewer's simulation), so 4.2 shows robustness and cannot fail at the planted size.
1. **Copies:** both maps of every pair multiplied by (1+ρ²)^(+1/2), then by (1+ρ²)^(−1/2) (measured lens, every pixel centre), before the whole pipeline. For the loader reader, the decoded map is multiplied before `_process_instance`. Among pairs usable in both the original and the copy, γ must move by +1 ± .1 (or −1 ± .1) in **≥ 95%**, for both signs and both readers. Pairs lost in a copy are counted.
2. **Planted k1, γ = 0** (made-up; it is part of the gate, section 5). Photos and truth are rendered through a lens with radial distortion k1 = +.05 and −.05 (x_u = x_d (1 + k1 r_d²)). The truth is axis depth of the true geometry; the program assumes a pinhole. It must stay AXIS, with per-pair γ in [−.1, .1] in **≥ 95%** of usable pairs, on both readers. A k1 of .05 moves a corner by about 7 px, far beyond what X15's 0.14 px pinhole fit allows.
3. **Blind spot, documented and run (raw reader):** both maps × .9 must leave γ unchanged (|Δγ| ≤ .001) in ≥ 95%. This test cannot see any error that is a function of range alone: a global factor, a range-dependent bias, or a ×c on one photo of a pair, which moves only the intercept. It also says nothing about the makers' own files (not on the cluster) or about the truth's units. One more limit: a depth map shifted against its photo biases γ while the residual stays small. In a reviewer's made-up test, 6 px gave −.025 and 25 px gave −.099. This check cannot see such a shift; X15's sub-pixel fit concerns the photos only.

## 5. Made-up gate (before the real truth is opened)
Made-up scans like DIODE's: the names, turns and photo sizes of scans 00186, 00188 and 00200 (one each from scenes 20, 21 and 23; 113 photos). Texture: X15's made-up round picture (`lens.pano`, 26 px per degree). Depth: a box room around the scanner, 1–5 m to each wall, with 0.1% noise, written with MoGe's `write_depth`. Lens 1336 / 1321; `meta.json` stores 1321.38 / 1321.74 as the real copy does. Cases:
- k1 = 0, with four truth files from the same photos:
  - γ = 0 (must be AXIS);
  - γ = 1 (RAY);
  - γ = −1 (MISCODED);
  - the makers'-lens plant, range turned into axis depth with 886.81 / 927.06. It must show side − tilt ≤ −.15 on both readers, with ≥ 50 usable pairs.
- k1 = +.05 and k1 = −.05, with γ = 0 (AXIS).

**Pass:** every exact case gets its mark on both readers, with ≥ 50 usable pairs (the minimum is 50 pairs from 3 scenes here), per-pair γ within .1 of the planted value in ≥ 95%, and |side − tilt| ≤ .1 (no false signature). The makers'-lens plant must show its signature. The ±1 copies on the k1 = 0, γ = 0 case must pass as in section 4.1. **If anything fails, the real DIODE truth is not opened** and the run stops (exit 8).

## 6. Plane rows: HAMMER, ETH3D, iBims-1 (secondary, no vote on DIODE)
- **Photos:** 30 per set, evenly spaced over X22's list (`code/x22/list.json`, with its places): HAMMER (7 scenes), ETH3D (10 sites; the closed scenes delivery_area, pipes and terrace are not in the list and the program stops if one appears), iBims-1 (a place is one photo). DIODE gets a plane row too, 30 photos with scenes as places, **as a cross-check of the plane method against the turn result**.
- **Readers:** raw decode with the stored lens (DIODE: the measured lens), and the pinned loader at the set's size and options from the same benchmark file (X22's sizes if a set has no entry).
- **Estimator, per photo:**
  - Windows of a fifth of the short side, half overlapping, sampled to about 20 x 20 pixels.
  - A window counts if ≥ 95% of its pixels are valid and, at γ = −1, 0 or 1 (k1 = 0), a plane explains it with a trimmed relative rms ≤ .004. The plane is 1/z affine in the image coordinates, and the rms is taken over the best 90% of its pixels. Its inliers (|miss| ≤ max(3 × 1.4826 × MAD, .002)) are then fixed.
  - The summed squared relative miss over the counted windows is profiled over k1 ∈ {−.1, −.05, 0, .05, .1} (the radial nuisance) on a γ grid from −2 to 2 in steps of .1, then refined by a parabola.
  - A photo is dropped with fewer than 3 counted windows or a minimum at the grid's end.
- A window also needs ≥ 20 inlier pixels.
- **Per set:** the median over photos and its 95% range from 10,000 place redraws, with the same marks. Fewer than 10 photos or fewer than 3 places gives UNCLEAR (too few).
- **The row's mark is the raw reader's** (the stored file's convention). The loader row is printed only: when the axis is off-centre (HAMMER, ETH3D, iBims-1) the loader rotates the camera, and for γ ≠ 0 its output carries (1+ρ_original²)^(γ/2), which the target lens does not undo.
- **Validation:** if the DIODE plane row (raw) differs from the DIODE turn median by more than .2, or its mark differs, every plane row reads NOT VALIDATED and nothing is forwarded to X28.
- **Plane checks:**
  - Made-up box rooms at each set's size and lens: 8 photos for each of γ = −1, 0, 1 and for γ = 0 with k1 = .05, 0.2% noise. At least 6 must be usable and ≥ 90% within .1 of the planted value. Otherwise that set's row reads NOT READ.
  - Copies ×(1+ρ²)^(±1/2) on the raw reader: the share that moves by ±1 ± .1 is printed.
- **Meaning:** a plane row limits or flags a set; it never changes the DIODE verdict. A HAMMER row of MISCODED would point to X28's global TOO NEAR branch, and goes to X28 and the team lead.

## 7. Tests before the freeze (made-up only, on the Mac)
- `python axray.py selftest`:
  - the per-pair fit recovers γ = −1, 0, 1, .37 within .02;
  - Theil-Sen ignores an outlier;
  - the 3 x 3 rule refuses a 4% jump, an invalid pixel and the border;
  - the marks behave as written;
  - the mean and corner of ½ ln(1+ρ²) are right;
  - the plane estimator recovers γ on made-up rooms.
- One made-up scan (00188; 25 photos, 21 pairs, texture at 14 px per degree to save memory), end to end with both readers:
  - γ = 0 → AXIS (raw −.0009, loader −.0007);
  - γ = 1 → RAY (.9993 / .9999);
  - γ = −1 → MISCODED (−1.001 / −1.0013);
  - copies moved γ by +1.0001 / −1.0002 (raw) and +1.0005 / −1.0004 (loader) in 100% of pairs;
  - × .9 moved it by at most 2e-14.
- Plane plumbing on a fake folder (box rooms, an off-centre axis for the HAMMER-like set so that the loader rotates): γ within .05 of 0 on both readers.
- After the review, the same scan again with a config that names a segmentation file (it was not passed, and nothing crashed):
  - every exact case got its mark with side − tilt within .001;
  - the makers'-lens plant gave −1.094 pooled, side − tilt −.209 (raw) and −.210 (loader);
  - the gate logic failed only on the 50-pair minimum, as it must with one scan.

## 8. Budget, place, once
- iLab CPU only, on the logged-in host, under `nice -n 19`, 1 thread per process, at most 4 processes. No GPU, no download, no internet, no model.
- **≤ 1.0 CPU h**, if the team lead approves; the spec's .5 h is too little. Estimate from the iLab timings in section 0:
  - real turn pairs about .5 h (matching the outdoor scans alone is about 20 minutes);
  - gate about .15 h;
  - plane rows about .15 h.
- **Order and guards:**
  1. The made-up gate. If it alone uses more than 15 CPU minutes, the run stops before the DIODE truth is opened (exit 6).
  2. The real turn pairs and the verdict.
  3. The plane rows, only if the CPU spent so far is under 45 minutes; otherwise they are reported as not run.
- **Memory:** maps are kept as float32, about 10 GB peak with 4 processes, against the 80 GB per user on ilab hosts.
- Rows are written to a partial file as each scan finishes, so a crash keeps what was done.
- Made-up files (about 0.8 GB) go to `/freespace/local/$USER/x31` and are deleted at the end, also when the run stops early. Results go to `/common/users/$USER/x31`.
- `run.sh` checks the sha256 of every file against `FROZEN.sha256` before it starts (exit 9 on a difference).
- One run. No rule, mark, threshold or program changes after the run; a fault found afterwards is written down with both numbers.

## 9. Blind recount
Under the team lead's token rule (`PROJECT_CONTEXT/RULES.md` §10; message of 2026-12-25), the blind recount runs **only if the verdict is RAY or MISCODED, or the mechanism rule names the makers' lens**. Those results would change paper numbers. For AXIS or UNCLEAR, the run's own checks, the gate and the single reviewer pass stand. When it runs: a fresh agent gets this file, the run's saved match points (`real_points.npz`: the inlier positions used per pair) and read access to the DIODE copy and the pinned loader. It does not get my program or my results. It writes its own code for the decode, the 3 x 3 rule, the fit, the drops, the scene redraws, the marks and copy 4.1, on both readers. **Tolerances:**
- pooled medians within .01, range ends within .02, the same marks;
- per-pair γ within .01 in ≥ 95% of the pairs both keep;
- the usable counts within 2%;
- the copy shares within 2 points.

A miss is explained and written down before any verdict is reported. The plane rows are recounted only if time allows (secondary).

## 10. What each result means
| Verdict | Meaning |
|---|---|
| AXIS | The caveat "axis or ray NOT SETTLED" (CK §4 #6, E28) is dropped for MoGe's copy as the loader delivers it. |
| RAY | The scored truth is larger than axis depth by √(1+ρ²). Every DIODE e = ln(pred / true) of a model that predicts axis depth is biased by about **−.037** on average (−.104 in the corners). That is about the size of the paper's constant (.0407). To re-read: the K 5-model gain "on the edge", the constant fitted elsewhere (lost without DIODE), Table 4's DIODE row, and every DIODE-dependent number in `E28_DEPENDENT.csv`. The list goes to the main lead. |
| MISCODED | The same with the opposite sign (+.037). The list goes to the main lead. |
| UNCLEAR | The caveat stays, now with the measured numbers and the failed condition named. |

The verdict covers MoGe's copy as the pinned loader delivers it, at DIODE's benchmark size, cut = the loader (for DIODE the whole photo, axis in the middle). It does not cover the makers' own files.

## 11. Literature questions (routed through the team lead; not used for any mark)
- ONLINE: do DIODE's makers (paper arXiv 1908.00463 or devkit) state whether `*_depth.npy` holds depth along the axis (z) or range along the ray?
- ONLINE: did MoGe's builders convert DIODE's depth (axis/ray, crop, mask) when they wrote the benchmark copy's `depth.png`?
