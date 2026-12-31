# X39 stage 0: how far the teachers' focal is from EXIF on Commons photos, and whether H4 earns a P3 arm (rules, written before any number)

**Status:** pre-registration by designer Y7, 2026-12-29, **v2**: revised after `REVIEW.md` (F1 to F4 required, F5 to F9 recommended) with the lead's decisions. CPU only, stored labels, no depth truth, no model run. Nothing has run on real data. Not committed. **Frozen** once the lead records the sha256 of this file and of `stage0.py`. v2 hashes: `stage0.py` sha256 is given on the line below; the sha256 of this file cannot be written inside it and is in the lead note. The run prints the code sha256 in `summary.json`, so the run can be matched to the frozen code.
**Code sha256 (v2):** `stage0.py` = `f752a0f7882973ae95f8eff6a94814410488b762b4baaafc32752532c59391c6`; `test_x39.py` = `a30bfc8ca94a68c3c5558b7ce855067f651890cb611ed091c167fd0c6e91b9c1`; `bench_stage0.py` = `95f91192783d42942b90dc513cc6131c63ae74c17f273dc568a124df5fb756aa`.
**Sources:** `PROJECT_CONTEXT/plans/NEXTGEN/PLAN.md` (H2, H4), `REVIEW_PLAN_v1.md` §3 (H2 × H4 crossed on the same photos), `SHARD_FORMAT.md` (labels v1.2), `code/nextgen/ACQUISITION.md` §4 and §6, `experiments/X40_focal_rescale/RESULT.md` and `analyze.out.txt`, `experiments/X37_teacher_ceiling/RESULT.md`, `experiments/X38a_scale_transfer/RULES.md` §9 (the 5% PASS margin), `code/nextgen/configs/p3x_exif_*.json`, `code/nextgen/targets.py` (`_focal`), `train_student.py` (focal loss), `COLLECTIVE_KNOWLEDGE.md` (focal elasticity .74–.87; open question #4), `REVIEW.md` (this folder).
**Code:** `research_autonomy/code/nextgen/x39/stage0.py` (analysis), `test_x39.py` (17 tests on made-up shards), `bench_stage0.py` (runtime check).

## 1. Question, and the decision it serves
- **H4** (PLAN §3): EXIF focal supervision beats teacher-only focal supervision. The review crosses it with H2 (K-mode labels) on the same EXIF photos: `p3x_exif_consensus` (U, U-focal), `p3x_exif_focal` (U, EXIF focal), `p3x_exif_priv` (K, U-focal), `p3x_exif_priv_focal` (K, EXIF focal).
- **Stage 0 asks, before any training:**
  - (a) How far is each teacher's U focal, and the equal-log ensemble's, from the EXIF focal on real consumer photos, by camera class and focal range?
  - (b) How much would each teacher's depth scale move if its focal were replaced by EXIF? This is a hypothetical K-mode response, used to put the focal threshold in depth units (§3, §9).
  - (c) Which EXIF is untrustworthy, and what share is flagged?
- **Decision:** the mark (§9) decides whether H4's cells run in P3, and whether a constant per-class recalibration is all that EXIF offers.
- **Not asked here:** whether a student can learn focal from EXIF (needs training), and who is right, EXIF or the teachers (needs truth). Stage 0 measures *disagreement*, which is teacher error **plus EXIF error**.
  - F bounds H4's signal from above only up to EXIF error. EXIF error (rounding, the 35 mm convention, focus breathing, close focus, undetected crops) **raises** F, so F overstates the signal by an unknown amount. The de-biased mark removes the part of EXIF error that is constant within a camera class; §5 reports a floor for the rest.

## 2. Data; fresh vs exposed
- **Photos:** about 40k Wikimedia Commons photos, 3:2 and 4:3, upright, long side 1024, one per uploader, licences CC0/PD/BY/BY-SA (ACQUISITION §4). `fov_x_exif` exists only where the acquisition rules pass (§7). 16:9 photos have `fov_x_exif` null: they are outside stage 0 and are counted in the funnel.
- **Labels:** U mode, SHARD_FORMAT v1.2, `fov_x` = the model's own estimate for the stored photo. Teachers: `moge2`, `metricanything_pointmap`, `foundationgeo`, `unik3d`, `unidepth_v2` (the pool of `p3x_exif_*.json`), plus `moge2_vitb` (the student's start, reported apart, never in the ensemble). The precision of each set is read from its `done.jsonl` (brief: FoundationGeo bf16, the Uni models fp32) and recorded, not assumed.
- **Fresh vs exposed:**
  - Commons photos are **training-pool photos**, not evaluation photos. Stage 0 reads teacher outputs and EXIF on them; it has no depth truth.
  - **Nothing here is a test result.** It is a planning description of the training pool, and it spends no evaluation set.
  - The `dev_holdout` split (2% of uploaders) is **not read**. It stays unseen for a later in-family focal check, which is H4's direct measure.
  - The teachers may have trained on web or Commons photos (unknown). If so, their agreement with EXIF here is optimistic, which biases the result against GO.
- **Licence:** the outputs hold keys, camera make/model, lens names and numbers. They contain no pixels and no maps. They stay on `/common`; nothing goes to the public repo.

## 3. Variables, formulas, worked example
- w, h: size of the stored photo (px). Focal f = w / (2 tan(fov/2)) px.
- `fov_x_exif` (degrees): the acquisition's diagonal convention, tan(fov/2) = 21.63 mm · (w / √(w² + h²)) / f35 (ACQUISITION §6).
- **Width convention** (review F1): some vendors may write f35 for a 36 mm long side. Then tan(fov/2) = 18 mm · (w / max(w, h)) / f35. On 3:2 the two agree exactly. On 4:3 the width angle is wider: lt rises by ln(18 / 17.307) = **.0392**, so ρ_t falls by .0392. It applies only to photos whose f35 was written by the camera (`focal35_source` = exif); table-based f35 is the acquisition's own diagonal computation and is exact.
- fov_t (degrees): teacher t's U label for the same stored photo.
- lt(fov) = ln tan(fov/2).
- **ρ_t = lt(fov_t) − lt(fov_exif) = ln(f_exif / f_t).**
  - |ρ_t| is the focal error in ln units.
  - ρ > 0: the teacher's focal is too short (its field of view is too wide), so its depth is too small.
- **Ensemble:** ρ_ens = (1/5) Σ_pool ρ_t. This is the trainer's consensus focal target (`targets._focal`, equal-log mean of tan(fov/2)) minus EXIF. It needs all five labels.
- **Class bias and residual** (review F2): for camera class c (§4), b_c = the lower median of signed ρ_ens over the photos of class c **in the set being scored** (fitted on the same photos). **r = ρ_ens − b_c.** |r| is the part of the disagreement that one constant per class cannot remove.
- **Movement** (X40: K mode ≈ partial rescale, e_K ≈ e_U + a·ρ):
  - m_t = a_t ρ_t: the change in t's ln depth scale if its focal were EXIF.
  - Ensemble target: m_ens = (1/5) Σ a_t ρ_t.
  - m_H4 = a_s ρ_ens. **This is a hypothetical depth equivalent, not the trained mechanism** (review F2): in `p3x_exif_focal`, EXIF replaces only the focal target, which enters a focal loss of weight 0.1 (`train_student.py:614-619`); the depth targets stay U labels. m_H4 says how much depth scale a focal change of that size would move *if* depth followed the focal as in the teachers' K mode.
  - "≥ 5%" means |m| ≥ ln 1.05 = .0488.
- **Elasticity a** (X40 `analyze.out.txt`; pooled six-set slope of e_K − e_U on ρ, with the range from the lowest to the highest per-set slope):

  | Model | a | range |
  |---|---|---|
  | moge2 | .76 | .62–.92 |
  | metricanything_pointmap | .73 | .56–.86 |
  | foundationgeo | .75 | .57–.88 |
  | unik3d | .64 | .48–.70 |
  | unidepth_v2 | .63 | .33–.78 |

  - `moge2_vitb` and the student a_s: not measured. Assumed MoGe-type .75 [.56, .92].
  - a = 1 (pure rescale) is reported as a reference.
  - All of these were measured on exposed benchmarks [E].
- **Worked example** (pinned by `test_worked_example`):
  - 3:2 photo, 1024×683, EXIF f35 = 50 mm → fov_x_exif = 39.592°, f_exif = 1422 px (the same under both conventions: 3:2).
  - Teacher U fovs 45, 48, 44, 42, 40° → ρ = .1404, .2126, .1155, .0643, .0111.
  - ρ_ens = .1088: the ensemble focal is e^−.1088 = .897 of EXIF's.
  - MoGe-2 (45°, f = 1236 px): m = .76 × .1404 = .1067, so depth ×1.113.
  - Student: m_H4 = .75 × .1088 = .0816 (×1.085); at a = .56 it is .0609.
  - If this photo's class has b_c = +.03, then r = .0788: it counts toward the raw share (|ρ_ens| ≥ .087) but not toward the de-biased share (|r| < .087).
  - The same photo at 4:3 (1024×768) with a camera-written f35 would have ρ_ens .0392 lower under the width convention.

## 4. Sets and counting
- **E** (EXIF pool): manifest photos with source `commons`, split `train`, not in `excluded_after_shard.txt`, and `fov_x_exif` non-null.
- **L:** E with a usable U label from all five pool teachers.
  - Only shards listed complete in `done.jsonl` count.
  - The label's (w, h) must equal the manifest's.
  - The label contract is checked on the scalars and the map headers; `--full-check` also checks every pixel and the shard sha256.
- **T (primary):** L minus every photo with a hard flag (§7). Photos flagged by the consensus outlier flag **stay in T**.
- **T−M10:** T minus the close-focus flag (§7 M10). It is **part of the mark** (§9), not a sensitivity: GO must survive it.
- **Sensitivities** (reported, never used for the mark):
  - T−C: the consensus outliers removed.
  - T ∩ 3:2: no ambiguity between 35 mm conventions.
  - T − M12: f35 < 20 mm excluded (fisheye range, review F6).
  - The width convention on 4:3 **phones** only.
  - T minus only the EXIF part of M10 (no teacher-depth fallback).
  - Camera-model-equal weights: each model counts 1.
- **Unit:** photos, each photo of T counts once, because the student trains on photos. A median means the lower median, the smallest x whose cumulative weight is ≥ half.
- **Clusters = camera models:** normalised `make|model` (`stage0.camera_id`). A photo without make and model is a cluster of its own. With one photo per uploader, uploader clusters are singletons anyway.
- **Intervals:**
  - 95% percentile intervals from **2,000 cluster-bootstrap replicates** (seed 20261228).
  - Each replicate draws as many camera models as there are, with replacement. A photo weighs the number of times its model was drawn.
  - The de-biased mark's interval refits the class biases b_c in every replicate.
  - All statistics share the same draws.
  - Also reported: the number of models in T, the largest model's share and the effective number of models, 1/Σp².
- **Camera class** (`stage0.camera_class`):
  - `phone`;
  - `ilc` (DSLR and mirrorless, plus every sensor-table body);
  - `compact_other` (other cameras of known makers: compacts, bridge, action, drones);
  - `unknown` (no make/model, or not recognised).
- **Class mix** (review F8): the share of each class in E and in T is reported with the mark.
- **Crop factor:** *known* = the camera wrote FocalLengthIn35mmFilm (`focal35_source` = exif). *Inferred* = from the sensor table.
- **Focal buckets** on f35:
  - wide < 35 mm, normal 35 to < 70 mm, tele ≥ 70 mm;
  - fine bins with edges 14/20/24/28/35/50/70/105/150/200/300 mm.

## 5. (a) Focal error readout
- **Estimators:** the five teachers, the ensemble, `moge2_vitb` (on L ∩ its own labels), and on T the residual r (`ens_resid`).
- **Statistics:**
  - median |ρ| with interval;
  - mean |ρ|;
  - median signed ρ (the bias);
  - shares of |ρ| above ln 1.1, ln 1.25 and ln 1.5.
- **Strata:**
  - on T: all, class, crop-factor source, bucket, aspect, and ILC × source;
  - also all of L and all of T−C.
  - Intervals: for the ensemble, r and vitb in every stratum, and for every estimator in "all".
- **Context only:** X37's ensemble error against the true focal was a mean of .070 on exposed benchmarks [E], counted with places and sets equal, and with Depth Pro 2 in that ensemble (not in this pool). It is comparable only loosely.
- **Fine bins:** median signed and median |ρ| for each estimator and for r, as description. A pull toward a typical focal would show as ρ > 0 at tele and ρ < 0 at wide.
- **EXIF noise floor** (description, review F4):
  - Repeated settings: within groups of the same camera model, lens (if known) and focal_mm (≥ 2 photos of T with a camera-written f35), the written f35 should be identical. Reported: groups, photos, groups with any spread, and the median, mean and 90th percentile of |ln f35 − group median|. At a fixed aspect this equals the spread of lt(fov_exif). It sees only *inconsistent* writing, never a consistent error, so it is a lower bound on EXIF noise.
  - Rounding: f35 is written in whole mm, so its ln error is at most .5/f35 and typically .25/f35; the median of .25/f35 is reported.
  - The convention offset on 4:3, .0392, is handled by the mark itself (§9).
  - **F − floor** (de-biased F minus the median repeated-settings deviation) is reported next to F. It is context, not a mark.

## 6. (b) Depth-scale movement
- **Per teacher:** m_t at a central, low, high and 1.
  - Reported: median |m| in ln and as % (e^|m| − 1), and the shares with |m| ≥ ln 1.05 and ≥ ln 1.10. The central share has an interval.
- **`ens_target`:** m_ens at the three levels. This is how much the consensus depth target would move if each teacher's K mode acted as X40's partial rescale, i.e. the size of H2's target change.
- **`h4_student`:** m_H4 at a_s = .75, .56 and .92 (hypothetical, §3).
- **K-direct check** (optional, not part of the mark):
  - Runs if `labels/<t>_K` exist.
  - For up to 2,000 photos of T per teacher, taken in hash order: δ = median, over pixels valid in both labels, of (logd_K − logd_U). Fit OLS of δ on ρ_t, with an intercept and a cluster-bootstrap interval.
  - The result is reported against X40's range.
  - If the median slope of the three MoGe-type teachers lies outside [.56, .92], the RESULT must say that the elasticity used in (b) and in the justification of §9 is contradicted on Commons, and must give (b) at the measured slope. The mark is not recomputed.

## 7. (c) EXIF trust
- **Before download** (ACQUISITION §6; Commons dump scan). A photo gets no `fov_x_exif` if:
  - a crop key is true;
  - Software matches an editor (`EDIT_SW`);
  - DigitalZoomRatio > 1;
  - there is no focal35 tag and no sensor-table body;
  - f35 is outside [14, 300] mm;
  - the aspect is not 3:2, 4:3 or 16:9, not the table sensor's native aspect, or differs from the EXIF pixel dimensions.

  16:9 photos get no `fov_x_exif` either (the lead's aspect choice). The funnel is reported from `selection.json`. Stage 0 re-checks these rules on `candidates.jsonl` (rule M1).
- **Stage-0 metadata rules.** Camera-model groups are formed over E. Hard rules exclude from T. Soft rules are reported and the photos kept. M10 is a survival rule: the photos stay in T, and the mark must also pass without them.

| Rule | Kind | Definition | Targets |
|---|---|---|---|
| M1 `acq_breach` | hard | `fov_rule` ≠ ok; or, in the candidates file: Software matches `EDIT_SW`, a crop key is true, DigitalZoomRatio > 1.001, or **the candidates' focal35 differs from the manifest's** (camera-written f35 only; review F7) | acquisition leaks; a manifest that disagrees with the EXIF the trust rules read |
| M2 `ratio_outlier` | hard | Applies to photos with a focal35 tag and focal_mm > 0, in camera models with ≥ 5 such photos. c = ln(f35 / focal_mm). Support = the number of other photos of the model with \|c_j − c_i\| ≤ .03 + .5/f35_i. Flag if support < max(2, ⌈.03(n − 1)⌉) | f35 written for a digital zoom or crop, crop modes, wrong tags (rarely used real modules are flagged too: conservative) |
| M3 `phone_f35_not_module` | hard | Phones, in models with ≥ 5 phone photos. Support counted within \|Δ ln f35\| ≤ .05; same threshold as M2 | **smartphone multi-camera ambiguity**: an f35 that is none of the phone's recurring modules means digital zoom between modules or a crop |
| M4 `aspect_not_native` | hard | Native aspect = the model's modal aspect, if it has ≥ 5 photos and the mode holds ≥ 60%. Otherwise the class default: phone 4:3; ILC 3:2 (4:3 for Four Thirds and medium format). Compacts and unknowns without a mode are unchecked. Flag if the stored aspect differs | aspect crops (in camera or by editing) where f35 may refer to the full sensor |
| M5 `software_other` | hard | Software/ProcessingSoftware is present and is neither firmware-like nor an editor (that is M1). Firmware-like: version strings, build ids, HDR+, a phone OS name, "Google Camera" or "MediaTek Camera", or the photo's own maker or model name. **A bare "camera" is not firmware** (review F5): "Open Camera", "Camera+", "ProCamera", "Camera FV-5", Halide, Moment, FiLMiC and similar apps count as other | **edited or re-processed** files, and third-party camera apps that may zoom or crop |
| M6 `downsized_after_capture` | soft | file long side < .98 × EXIF pixel long side | **resized** files (the field of view is unchanged unless also cropped) |
| M7 `exif_dims_missing` | soft | no EXIF pixel dimensions | the capture-aspect check was impossible |
| M8 `inferred_crop_factor` | soft | f35 from the sensor table | **35 mm equivalent missing**: the crop factor is inferred; crop modes cannot be detected |
| M9 `small_camera_group` | soft | camera model with < 5 photos in E, or no make/model | M2–M4 could not use the camera's own photos |
| M10 `close_focus` | survival | EXIF part: a SubjectDistance / FocusDistance / ApproximateFocusDistance < 1 m, SubjectDistanceRange = macro, a lens name matching /macro\|micro/ (not "Micro Four Thirds"), a magnification ≥ .1, or a macro/close-up mode. **Fallback, only for photos without any EXIF distance:** the five pool teachers' mean of per-label median ln depth < ln 1.5 m (teacher-informed by depth, not by ρ). Unknown or absent fields never flag | **close focus and macro** (review F3): the effective focal grows as f(1 + magnification), so a correct teacher shows ρ < 0 (about −.41 at 1:2) |
| M11 `fisheye_lens` | hard | a lens name matching /fish-eye/ (or a fisheye tag) | fisheye lenses: the pinhole field of view is undefined (review F6) |
| M12 `ultrawide_lt20` | soft | f35 < 20 mm | the fisheye range without a lens name; the mark is also reported without these photos |

- **Where M10 and M11 get their fields.** `acquire.EXIF_KEYS` (`acquire.py:108-112`) keeps no SubjectDistance, FocusDistance, lens or magnification tags, so `candidates.jsonl` lacks them for the staged photos. `stage0.py extract-exif` reads them once from the Commons image dump (§11) into `$NG/manifests/x39_exif_extra.jsonl`; the run then uses them.
  - Whether to run that pass (it needs the 18.9 GB dump on disk; no re-download without the lead's approval), or to extend `EXIF_KEYS` in the acquisition, is a **lead decision**. `acquire.py` is not edited here.
  - Without the file, M10 rests on the depth fallback alone and M11 is unchecked; `summary.json` (`close_focus_sources`, the unchecked counts) shows which source covered how many photos of T.
- **Consensus outlier flag C:** |ρ_ens| > ln 1.5, and at least 4 of the 5 teachers individually have |ρ_t| > ln 1.25 on the same side. It is a **flag only**.
- **Reported for each rule:** the flagged share of L (overall, by class, by bucket) and the unchecked count.
- **Test of each rule** (description; the rules are fixed now, and the test cannot change T):
  - Question: does the rule pick photos where teachers and EXIF disagree more?
  - Within L, use strata class × bucket with ≥ 5 flagged and ≥ 5 unflagged photos.
  - D = Σ_s n_flag,s · (median |ρ_ens|_flagged − median |ρ_ens|_unflagged) / Σ_s n_flag,s.
  - Interval from the cluster bootstrap. The rule is "supported" if the interval's lower bound is > 0.
  - Run only with ≥ 30 flagged photos in L.
- **Why the consensus never corrects EXIF (circularity):**
  1. Moving EXIF toward the consensus makes the EXIF target a function of the teachers' focal. The EXIF cells of the 2×2 would then partly receive the consensus cells' target, so the H4 contrast would shrink toward zero by construction. Readout (a) would also compare the teachers with a reference pulled toward themselves, and understate their error.
  2. Excluding flagged photos selects on the outcome. It removes exactly the photos where the teachers are furthest from EXIF, and these include real teacher failures (long tele, unusual scenes) as well as bad EXIF. That biases (a) and (b) downward, and in training it would delete the photos where EXIF adds the most. So T keeps them, and T−C is only a sensitivity.
  3. The rule test uses teacher disagreement only to *describe* rules fixed beforehand. If a later P3 filter is chosen from it, that choice must be labelled teacher-informed.
  4. The M10 depth fallback uses the teachers' U depth, which carries their focal error: at ρ = +.1 (focal too short) depth is about 7% too small, so such photos are slightly more likely to fall below 1.5 m. Excluding them can therefore remove a few more ρ > 0 photos. The EXIF-only part of M10 is reported as a sensitivity for this reason.

  PC3 (§8) measures how sensitive the flag is.

## 8. Controls (a failed control means INVALID)
- **C0 (manifest consistency):** `fov_x_exif` equals the acquisition formula applied to (focal35_mm, w, h) within .01°, for ≥ 99.9% of E.
- **C1 (convention shift):** the width-convention angles lower ρ_ens by exactly ln(36 √(w² + h²) / (43.27 max(w, h))) (= .0392 on 4:3) on every 4:3 photo with a camera-written f35, within 1e-4, and leave every other photo unchanged.
- **PC1, planted teacher error** (positive control, on the real data):
  - For a seeded 10% of T, add +.20 to every teacher's lt(fov).
  - The readout must return ρ_t and ρ_ens shifted by exactly .20 (|deviation| ≤ 1e-9), leave the other photos exactly unchanged, and move m_H4 by .75 × .20.
- **PC2, synthetic recovery and the three-way mark** (on T's real EXIF, classes and clusters; every teacher's lt(fov) replaced by lt(fov_exif) + a planted error, hash-seeded per photo):
  1. Scatter U(−.3, .3) → de-biased F ≈ .15 (within .6/√|T| + .01: four standard errors plus the class-bias fit) → GO.
  2. A constant per class only (phone +.15, ilc −.12, compact_other +.10, unknown +.20) → every r = 0 (≤ 1e-9), the biases are recovered (≤ 1e-5) → **BIAS ONLY**.
  3. The same constants plus scatter U(−.3, .3) → F ≈ .15 → GO.
  4. Small scatter U(−.08, .08) → F ≈ .04 → DROP.
  5. Within each class by hash rank: 45% at 0, 55% at ±.085 (class median exactly 0) → F = .085 passes (i), S = 0 fails (ii), the raw marks fail likewise → DROP.
  6. ρ_t = s + n_t with s ~ N(0, .14656²) and n_t ~ N(0, .05²): the expected de-biased median is .100. It must be recovered within .467/√|T| + .005 (four standard errors plus the class-bias fit; .0116 at 5,000 photos).
- **PC3** (description): plant EXIF errors of ×1.6 and ×1.25 on a seeded 5% of T. Report how often the consensus flag catches them, and its rate on unplanted photos.
- **Guards** (INVALID, or PREVIEW with `--allow-partial`):
  - coverage |L|/|E| ≥ .95;
  - |T| ≥ 5,000 photos and ≥ 200 camera models;
  - contract violations ≤ .1% of labels;
  - the candidates file covers ≥ 99% of E;
  - the candidates' focal35 differs from the manifest's on ≤ .1% of E (those photos are also M1 flags).
- **The controls have teeth:** `test_controls_catch_a_broken_readout` shows they fail on a sign error and on ln(fov) used in place of ln tan(fov/2) (PC1, PC2 and C1).

## 9. Pre-set marks and what they decide
- **Marks on a set of photos** (lead's decision after review F2):
  - **(i)** de-biased F = median |r| **≥ .08** (ln units);
  - **(ii)** de-biased S = the share with |r| **≥ .087** is **≥ .30**. .087 ≈ ln 1.05 / .56: a focal residual that would move depth by ≥ 5% even at the low end of the MoGe-type elasticity. This replaces v1's (ii) (|.56 ρ_ens| ≥ ln 1.05), which a constant offset passed.
  - The **raw** marks are the same two marks on ρ_ens instead of r (median |ρ_ens| ≥ .08, share |ρ_ens| ≥ .087 ≥ .30).
- **Why .08** (review F4): at X40's central elasticity .75, a focal error of .08 ln corresponds to .75 × .08 = .06 ln of depth scale, e^.06 − 1 = **6.2%**, above X38a's PASS margin of 5% in size error. A smaller focal signal could not move the student's size error by the margin that the program counts as a gain, even in the hypothetical where depth follows the focal (§3). X37's .070 ensemble error against true focal [E] is context, not the basis.
- **Status of one scenario:** GO if (i) and (ii) pass de-biased; else **BIAS ONLY** if they pass raw; else DROP.
- **Scenarios:** {diagonal, width} convention (§3) × {T, T−M10} (§4). In each, the class biases are refitted on that scenario's photos.
- **Verdict = the lowest status over the four scenarios** (DROP < BIAS ONLY < GO). GO therefore needs GO under both conventions and without the close-focus photos.
  - **GO:** H4 earns its arm: P3 runs the 2×2 as configured.
  - **BIAS ONLY:** "a constant per-class focal recalibration suffices, no EXIF arm". That is the decision. P3 runs as for DROP. The class biases b_c (diagonal, T) are handed to the lead as a constant recalibration of the consensus focal target; a recalibrated-consensus control arm needs its own config and is the lead's decision.
  - **DROP:** **H4 is dropped from P3.** On the EXIF photos, P3 runs only `p3x_exif_consensus` against `p3x_exif_priv` (H2 with the consensus focal target). `p3x_exif_focal`, `p3x_exif_priv_focal` and `p3_consensus_exif` are not run.
  - **INVALID** (a control failed, or a guard): no verdict. H4 is not run until a valid stage 0 exists. A PREVIEW never decides anything.
- **Reported with the verdict** (the mark block): the four scenarios with their de-biased and raw F and S; the primary (diagonal, T) intervals; "robust" if both de-biased interval lower bounds also pass; **the per-class median signed ρ_ens (= b_c)**; the class mix of E and T with each class's raw and de-biased F; F − floor (§5); the sensitivities of §4.
- **ILC-driven** (review F8): if the de-biased F passes overall but F_phone < .08, the RESULT must say that the signal is ILC-driven (the student's deployment is mostly phones). The mark is unchanged.
- **Circularity of the de-biasing:** b_c is fitted on the same photos it is subtracted from. Four constants fitted to thousands of photos remove almost no per-photo spread by chance, and the bootstrap refits them in every replicate. It does mean that r is defined relative to the pool's own class medians: a class bias that is real teacher error is removed along with EXIF bias, which is the point (one scalar per class can fix either).
- The mark is never recomputed on a sensitivity, on another elasticity, or after seeing results. A DROP or BIAS ONLY can be appealed only with new data (e.g. another EXIF source) under a new pre-registration, and only after reading the fine-bin signed table (§12).

## 10. Outputs (all in one directory, written atomically)
- `summary.json`:
  - inputs with sha256 (including the optional `x39_exif_extra.jsonl`);
  - the sha256 of `stage0.py`, `shards.py` and `acquire.py`;
  - the label provenance from each `done.jsonl` (dtype, code digest, weights, tokens_arg, smoke_fov);
  - the funnel, the sets, the mark block (§9), the close-focus sources, the EXIF floor, the controls and every table.
- `photos.csv`: one row per photo of E, with every ρ, r, ρ_ens under the width convention, the ensemble median ln depth, and every flag.
- `scenarios.csv` (the four mark scenarios), `focal.csv`, `movement.csv`, `trust.csv`, `bins.csv`, `k_direct.csv`, `REPORT.md`.
- A `RESULT.md` in this folder then reports the readout, with facts kept apart from interpretation.

## 11. Run
- **Tests (Mac):** `OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -m pytest -q research_autonomy/code/nextgen/x39/` → `17 passed` (42 to 59 s).
- **Runtime** (`bench_stage0.py`, this Mac, 1 thread, made-up data):
  - The analysis for 40,000 photos and 4,695 camera models with B = 2,000 takes **27.8 s**.
  - Reading labels takes 0.34 ms per label from a warm cache (242 KB labels), so the 240k labels take ≈ 1.4 min. The M10 depth fallback decodes the depth map: 2.1 ms per label, so if no photo has an EXIF distance the run reads ≈ 7.3 min. `--full-check` costs 1.8 ms per label, ≈ 7 min.
  - A cold node-local disk was **not measured**. Reads only move forward within each shard, so the worst case is about one sequential pass over the U label shards (≈ 58 GB [EST]).
- **When to run:** after all six U label sets are complete for every Commons shard (`shards.py check`). K labels are optional.
- **Optional, before the run (lead decision, §7):** if the Commons image dump is still at `$NG/meta/commons/commonswiki-latest-image.sql.gz`, extract the focus and lens fields once (one CPU pass over the dump; its time was not measured here):

```
ilab run ilab3 'export VO=/common/users/$USER/vo NG=/freespace/local/$USER/ng; . $VO/env/bin/activate; cd $VO/code/ra/nextgen && mkdir -p /common/users/$USER/ng/x39 && OMP_NUM_THREADS=1 nice -n 15 python x39/stage0.py extract-exif --dump $NG/meta/commons/commonswiki-latest-image.sql.gz --manifest $NG/manifests/images.jsonl --out $NG/manifests/x39_exif_extra.jsonl > /common/users/$USER/ng/x39/extract.log 2>&1; echo exit=$?'
```

- **Command** (ilab3, where `$NG` lives). First copy `research_autonomy/code/nextgen/x39/` to `$VO/code/ra/nextgen/x39/`. It runs in the foreground; expect minutes [EST], and rerunning it is safe:

```
ilab run ilab3 'export VO=/common/users/$USER/vo NG=/freespace/local/$USER/ng; . $VO/env/bin/activate; cd $VO/code/ra/nextgen && mkdir -p /common/users/$USER/ng/x39 && OMP_NUM_THREADS=4 nice -n 15 python x39/stage0.py --root $NG --out /common/users/$USER/ng/x39/stage0 > /common/users/$USER/ng/x39/stage0.log 2>&1; echo exit=$?'
```

- **Exit codes:** 0 = GO, BIAS ONLY or DROP; 4 = INVALID or PREVIEW (`summary.json` gives the reasons); 2 = input error.

## 12. Caveats and what is not measured
- **No truth.** All numbers are teacher–EXIF disagreement. EXIF error raises F; the de-biased mark removes only its class-constant part, and the repeated-settings floor is a lower bound on the rest (§5). With X37's .070 [E] near the mark, per-photo EXIF error can still decide a close verdict.
- **Elasticity.** It comes from exposed benchmarks (X40 [E]). It is unmeasured for ViT-B. The K-direct check covers it only where K labels exist. The .08 justification (§9) assumes depth follows the focal as in the teachers' K mode; the trainer does not do that (§3), so whether the student's depth follows its focal output is a P3 question.
- **Representativeness.** Commons is heavy in landmarks and interchangeable-lens cameras, and M4/M5 remove raw-processed enthusiast files unevenly. The class mix of E and T is reported; the student's deployment is mostly phones (§9, ILC-driven).
- **Clusters.** Camera-model clusters ignore other correlation: the same lens, and **shared landmarks and scenes photographed by different uploaders** (review F9). The intervals are therefore too narrow by an unknown amount.
- **A median can miss a tele-only pull** (review F9). A DROP or BIAS ONLY from the median and the share can hide a systematic pull confined to long focals, which is what H4 is designed to fix. **The fine-bin signed table (`bins.csv`, ρ_ens and r by f35 bin) must be read before any appeal** under a new pre-registration.
- **Close focus.** The EXIF fields of M10 exist only if `extract-exif` ran; otherwise M10 is the teacher-depth fallback (§7 item 4). Close-focus photos whose EXIF and scene depth both fail to show it are not detected.
- **Conventions.** Only the diagonal and the width convention are covered. A vendor using another rule (e.g. a 4:3 crop of a 3:2 reference) is not modelled.
- **Heuristic regexes.** The class, firmware, macro and fisheye regexes are heuristics with unknown error rates. `photos.csv` allows an audit.
- **bf16.** FoundationGeo's bf16 effect on its focal is not measured here.
