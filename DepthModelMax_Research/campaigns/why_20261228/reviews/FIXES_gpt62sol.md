# 1. Diagnosis

**Size — measured.** A single ground-truth-derived multiplier takes ARKit AbsRel from .312 to .130 for
`detail_depth` and .261 to .092 for `moge_s`; on Hypersim the drops are smaller (.225→.184 and .193→.133).
On ARKit, mean absolute log-size errors are .235 and .216; signed errors correlate .71 and have reported
slopes of −.33 and −.23 against true distance (`analysis/*__long.json`, `ANALYSIS.md`). This looks like
regression toward typical distances: both oversize visit `482134` (0.54 m, signed log errors +.337/+.273)
and undersize `484715` (2.56 m, −.281/−.266). The overall development raw gap is .042; the size-fixed gap
is .045. Size dominates the real-room error *within* each model; relative shape is the larger opportunity
for closing the gap *between* them. Those differences are descriptive, not an additive error decomposition.

**Size — hypothesis.** A single image has ambiguous metric scale even with known focal length. Both models
see a small set of real rooms repeatedly (47 visits; frame-uniform 6:2 real/rendered batches, `data.py:82–104`).
Train and dev depth percentiles within each source are fairly similar; the scarcity is independent room
layouts, not a demonstrated shift in the marginal dev range. The 396 new ARKit visits are the cleanest lever.
Ours puts the whole log-field mean in an MLP fed by the class token and a spatial average, then adds
`log(fx/W)`; its two metric terms train the same shape with estimated and given focal (`candidates.py:85–98,
170–211`). The pooled scale readout may learn a prior rather than use spatial evidence such as floor extent
or familiar object sizes. Label/sampling bias, calibration error and irreducible ambiguity are all plausible;
the correlation and slope cannot distinguish them, and log-size itself contains the true depth in its denominator.

**Shape — measured.** The copy wins after size alignment on 85%/89% of ARKit/Hypersim photos (reported) and
all 30 ARKit visits and all five Hypersim scenes in `per_scene.csv`. It still leads after an affine fit
(.106 vs .076; .151 vs .107). On Hypersim the gaps are .051 off edges and .053 at edges, and the edge band
covers only 6.7% of valid pixels (2.3% on ARKit). “Flat” means outside a dilated depth-jump mask
(`diagnose.py:71–81`); it includes slopes, clutter and missed boundaries, so it cannot prove a plane-normal
deficit. The under-1.5 m Hypersim bin has .703 vs .493 aligned AbsRel on qualifying photos, while the mean
log-depth spread ratios are almost identical (.877 vs .871; the Depth Pro copies are at .714–.729).
The candidate's shape gap is more than a uniform compression.

**Shape — hypothesis.** Late semantic features and supervision of broad geometry are better bets than
finer sampling alone: tile and ray variants barely change aligned scores, and our convex upsampler only
mixes neighbouring depth values (`candidates.py:240–254`). Our base truncates four pretrained blocks and
compresses four same-grid taps to 128 channels; the copy uses the full encoder, a much wider neck, axial-shift
recovery and 3D global/local supervision even on LiDAR (`moge_s.py:44–59,87–127`). Our gradient loss
only sees rendered labels. At 63 vs 351 inference GFLOP (`cost.json`), the contribution of each difference is unknown.

**Where `ANALYSIS.md` overreaches.** Better mean focal accuracy does not prove the camera is irrelevant.
For our base, true-fx substitution changes only scale (away from the output clamps). Its .047 mean absolute
log-focal error bounds the possible drop in mean absolute log-size error to .047 on ARKit, far below .235.
The copy's focal fit also changes an additive shift; test known fx on the same weights (the fit still assumes a centred camera).
For example, ARKit frame `41098046/815.559` has raw .093 vs 2.312 and size-fixed .093 vs .011 (ours vs copy),
with the copy's log-focal error +.957 (`analysis/detail_depth__long.csv:2`, `analysis/moge_s__long.csv:2`).
The average hides severe failures; this example alone cannot establish whether focal caused the size error.
“A tenth of photos” needs a definition of the tail (hardest for ours, or largest paired gain?) and a signed
contribution. At scene level, leaving out `ai_023_010` cuts the Hypersim raw gap from .032 to .017 while the
aligned gap stays about .050; leaving out our three worst ARKit visits leaves about .047 of the .052 raw gap.

**What the running ablations can tell us.** W1 also replaces tap 8 with 12 (`variants.py:54–71`); W2 changes
taps, UVs, output head and scale readout as well as the decoder (`variants_arch.py:28–29,80–104,113–141`).
W5 matches the *evaluation* readout, but the original training loss never used it. The new fit is unmasked,
ridge-regularized and centred with tied focal lengths (`variants_loss.py:261–291`; native `moge_s.py:139–153`);
the simple arm also removes normal/mask supervision. Report native-vs-fit on the same saved weights first.

# 2. Fixes, ranked

Rank on the two scene-averaged dev splits with camera unknown; report raw, median-aligned and absolute
log-size errors plus per-scene deltas and leave-one-scene-out sensitivity. Seed 0 needs ≥5% relative raw
improvement and gains on both splits; confirm with seeds 1/2 and the paired scene rules in `PREREG_study.md`.
NYU, iBims and DIODE are report-only.
Time estimates are solo on the RTX 4080. The measured `detail12` rate of .196 s/step is ~26 min/8k before scoring.

1. **Learn a small residual metric-scale readout on frozen predictions.** Add an offline probe and a multiplier
   in `candidates.py:_MetricMixin.predict`: a regularized linear model on predicted log scale, focal, fixed-grid
   log-shape means and near/far quantiles. Freeze the depth field and fit the image-only multiplier against
   raw AbsRel on labelled training-side visits. This tests whether the pooled head missed useful spatial evidence.
   **Decide:** Cache frozen predictions on a fixed subset of the newly downloaded train-only scenes, fit on
   disjoint scenes with balanced sources (use extra Hypersim when available), and compare on dev with identity
   and a single fitted constant. Score a true-fx substitution separately as a diagnostic. Refute the useful
   readout signal if it cannot beat the constant and reduce ARKit log-size error, especially on shallow visits.
   **Cost/risk:** Minutes to cache a modest subset and score; CPU fit is cheap. A gain can be a dataset shortcut
   or a shrinkage bias; require raw gains on both splits before adoption. Aligned maps should be identical.

2. **Spend the same number of updates on more independent ARKit rooms.** Extend `data.py:rows`/`Stream` to
   accept a frozen train manifest with separate roots; draw visits uniformly, then frames within visits.
   Compare old-only and old+new ARKit with that same sampler; fix Hypersim IDs, mix, augmentations and loss.
   This targets .71 shared size-error correlation and many repeated views per visit. Verify old/dev/held-out
   visit exclusions as in `more_data.py:73–84`. Snapshot by ID and root before running: the supposedly
   resumable downloader starts with `rows=[]` and writes an empty manifest on startup (`more_data.py:99–107,
   157–164`); recover/merge manifests before reuse. `train.py:113–125,165–168` also logs a code digest without
   checking it on resume; use new run IDs and pin code and manifest for this comparison.
   **Decide:** One matched 8k pair; measure ARKit raw, absolute log-size and signed error by depth/visit.
   Refute the coverage hypothesis at this budget if the new pool leaves ARKit size error and shallow-room
   failures unchanged. **Cost/risk:** ~46 min total on the base; fewer exposures per room and different
   label quality could hurt. Keep additional Hypersim out of this contrast.

3. **Supervise broad surface orientation directly from our depth.** Add a loss in `candidates.py:_MetricMixin.loss`
   that lifts depth along training K rays and compares normals from widely spaced triplets (e.g. 8 and 16 px)
   on locally planar GT support. Use valid, non-discontinuous rendered regions first, with a scale-invariant
   angular residual and no new prediction head. This targets the large off-edge gap; the existing log-gradient
   loss, affine tiles and point-position alignment all use different residuals.
   **Decide:** First compare frozen predictions on the same GT-planar Hypersim patches, using true K for
   lifting both. If the base has no angle deficit, deprioritize. Otherwise do a matched 2k continuation,
   same checkpoint and batches, with/without the term. Drop it if normal angle and non-edge aligned AbsRel
   fail to improve jointly; if they do, screen from DINO at 8k. **Cost/risk:** Minutes for the probe, ~12–15 min
   for the continuation pair; ~50–60 min for a full base pair. Bad triplets or too much weight can flatten
   clutter or trade away raw accuracy; do not treat LiDAR edges as accurate normals.

4. **Make the sharp-gradient weight independent of microbatch packing.** `candidates.py:125–146,204–211`
   averages over supported sharp photos separately per direction/stride; `train.py:145–150` then weights
   by *all* photos in each microbatch. At 6+2 with micro=2, putting both sharp photos together gives effective
   edge coefficient .125; splitting them gives .25, assuming valid support, versus .5 for a full-batch
   sharp-only mean. Pass full-batch supported counts into the reduction, accumulate eligible numerators,
   and pick an explicit weight; first test the packing-independent version at the old expected weight (~.232).
   **Decide:** Same 8 photos, two packings, edge gradient alone: require numerical agreement after the fix.
   Then use a matched short continuation versus legacy reduction; if edge and non-edge aligned errors are
   unchanged, demote it as a performance fix. Test .5 separately if warranted. **Cost/risk:** Seconds for
   the gradient check, ~12 min for a 2k base pair. Accidentally changing mean weight would confound the test.

5. **Make the alignment and camera diagnostics comparable.** In `diagnose.py:56–86`, keep legacy columns,
   add the exact AbsRel-optimal positive scale (weighted median of `d/p`, weights `p/d`), then fit a
   positive-slope affine using the same L1 relative objective and positivity constraint. Report the paired
   scene results, score/failure counts, and true-K vs unknown-K readout deltas. The existing median scale
   optimizes a different criterion, “best scale and shift” is relative least squares followed by clipping,
   and invalid predictions disappear in `diagnose.py:58–59,113–122` but count as failures in `bench.py:90–112`.
   **Decide:** Use the same saved predictions and masks; check that the L1 optima nest and whether the shape
   gap and scene wins survive. For W5, native vs fit on `moge_s__long` is the control: a large change refutes
   treating `.227` as W5's baseline. **Cost/risk:** Minutes to rescore cached maps, plus inference if
   only CSVs are available. Keep oracle metrics out of ranking; they use ground truth.

6. **Check the pixel-centre transform before interpreting camera/ray runs.** `data.py:53,69–73` scales K
   without a half-pixel translation and uses `W-cx` on flip, while `candidates.py:101–122` uses zero-based pixel
   centres. Confirm the manifests' coordinate convention and convert once at ingest. In zero-based centres,
   resize via `c' = s(c+.5)-.5`, then crop/shift and flip via `W-1-cx`; use the same convention in
   `train.py:65–71` and check label resampling against RGB.
   **Decide:** Compare projected rays before/after crop, resize and flip on an analytical grid and a couple
   of real frames, legacy vs corrected. Subpixel discrepancies justify a consistency fix, not an 8k
   performance rerun; the mechanism is refuted if the actual coordinates already agree. **Cost/risk:**
   Minutes on CPU; a double half-pixel correction is worse. This is too small to explain .235 log-size error.

# 3. Predictions

These are pre-result guesses for seed 0 at 8k, raw development AbsRel; “yes” means ≥5% relative vs the
listed control. `reference_fit` is a rescore; its row compares with the original readout on the same weights.

| Run | Control | ≥5% better? | Expected AbsRel | Why |
|---|---|:---:|---:|---|
| `detail12` | `detail_depth__long` (.269) | Yes | .253 | Late features should help broad layout as well as scale. |
| `detail_pyramid` | `detail12` | No | .249 | Some shape gain; decoder changes leave the hardest size errors. |
| `detail_patches` | `detail_depth__long` | No | .257 | Coarse LiDAR supervision should help shape; scale and the first-eight-block encoder remain. |
| `detail12_affine` | `detail12` | No | .245 | The auxiliary may improve aligned shape more than raw metres. |
| `reference_fit` | `moge_s__long` (.227) | No | .234 | Unmasked ridge changes the axial shift; no learnt improvement. |
| `reference_simple` | `reference_fit` | No | .251 | Expect the original supervision to win the reverse comparison by ≥5%; its advantage need not be all loss. |
| `detail_vitb` | `detail12` | Yes | .238 | Better backbone features could help both splits; ~88 M parameters makes it a diagnostic. |

# 4. First action

Freeze `detail_depth__long` and run the residual-scale probe on training-side scenes, with identity and constant controls.  
Score camera-unknown dev raw AbsRel and scene log-size, including shallow ARKit visits; use true fx only as a diagnostic.  
If the probe cannot beat the constant, spend the first full training pair on adding ARKit visits at fixed compute.
