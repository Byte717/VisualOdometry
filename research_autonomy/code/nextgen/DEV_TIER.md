# X38 dev tier: what ranks training arms, what is only reported, and how finely it can tell arms apart

Owner: Y3 (evaluation layer). Written 2026-12-28. Code: `evaluate.py` (scores a model), `judge.py` (marks, intervals, power, transfer slope),
`prep_dev.py` (manifest and power analysis), `test_eval.py` (tests). Rules come from `PROJECT_CONTEXT/plans/NEXTGEN/REVIEW_PLAN_v1.md` §3.
All numbers below come from stored records (C1, Gate 1, X22) through `prep_dev.py power`, unless a line says "projection" or "proxy". No model was run for this file.

## 1. Rules

1. **Only the ranking tier ranks arms.** It holds whole data families that no teacher lists in its training data and that the student never sees.
   Held-out sites of training families are reported, never used to rank or select. Reason (C1): the transfer slope was .48 on held-out sites
   of its own families and .11 on the benchmarks. Teacher labels there reward memory of the family.
2. **Training exclusion.** Every ranking family is excluded from student training and from pseudo-labelling as a whole family:
   no photo, crop or frame of it. The manifest field `exclude_from_training.families` lists them.
   The report-only sites are excluded by site (`exclude_from_training.sites`). The trainer must check both lists.
   The student must not start from a C1 checkpoint while PanoInfinigen or CARLA rank, because C1 trained on both.
3. **InSpaceType is the indoor dev set.** Lead's instruction, recorded here: InSpaceType (88 environments, CC BY-SA 4.0) is the indoor
   ranking family of the X38 dev tier. Consequences:
   - It is never trained on or pseudo-labelled.
   - UniSIN stays out of training (DATA_SUPPLY.md lists it as out of training because of InSpaceType's places).
   - It is not used as a final test, since a set used for selection cannot test the choice.
4. **Each arm has at least 2 seeds; 3 is recommended.** Give an arm as `run_s0+run_s1+run_s2`. The judge averages the seeds per photo (C1's rule) and
   redraws seeds with places, so the interval includes training-seed noise. Evidence: C1 seed 0 vs seed 1 of one recipe gives
   +7.0% [4.0, 10.2], "ahead", on ZEDD + RELLIS-3D + FIORD + PanoInfinigen when only places are redrawn. That is a false win.
   (s0 vs s2: −7.4%; s1 vs s2: −15.4%.)
5. **Words.** "ahead" means the 95% interval of the gain is above 0, "behind" below 0, otherwise "not shown" (x22/judge.py).
   - Counting: photos equal within a place, places equal within a set, sets equal. Intervals use 10,000 redraws of whole places, seed 20261223
     (code/x12/e28_without_diode.py).
   - A set enters a mark only if both arms have a valid map for at least 99% of its photos (90% for boundary F1). A lost map
     (X22 rule: under 99% of measured points) counts as invalid.
6. **A ranking call** needs three things:
   - "ahead" on the primary mark;
   - no set whose removal turns the word into "behind" (the `hangs_on` list in the output);
   - a planted power control printed with the mark.
   "Sets as the sample" (X29b) is printed as a check on generalisation. With seven sets it is expected to say "not shown"; it is not a gate.

## 2. The ranking tier (role `rank`)

Place = the unit that is redrawn. Exposure "SPENT" means scored before (Gate 1, 2026-12-23). Such a set can rank, but it is not fresh evidence for a final claim.

| Family | Places | Photos | Truth | Known problems | Status |
|---|---|---|---|---|---|
| ZEDD | 46 scenes | 46 | dense laser scan, z-depth; panel from code/prep_zedd.py | Consecutive scene IDs may share a site (grouping test p .04 / .018). 4 viewed scenes removed. SPENT | frozen manifest; `$VO/data/zedd/panel` checked |
| RELLIS-3D | 5 drives | 200 | Ouster lidar, sparse (~1% of pixels) | Motion compensation done by the team: `$VO/data/rellis/panel` is the compensated one (`panel_nocomp` = sensitivity). The 20 time blocks are not independent; ranking uses drives, blocks are a sensitivity (`--regroup=<manifest>:blocks`). No boundary F1 (sparse). SPENT | frozen manifest; checked |
| FIORD | 4 scenes | 92 | Faro scan rendered into 70° pinhole views | SfM scale fitted by the team to the scan (two ways, 0.4% apart, not independent). Only 4 places. SPENT | frozen manifest; checked |
| Infinigen (PanoInfinigen + Infinigen2, one family) | 300: 150 PanoInfinigen scenes + 150 Infinigen2 generator seeds, by hash | 591 (2 per place; 9 scenes have 1) | rendered, exact; Infinigen2 16-bit PNG mm, K 600 px | Synthetic. C1 trained on PanoInfinigen (see rule 2). Infinigen2 place = seed; whether one seed is one house is not known (`--regroup=<manifest>:room`, 295 rooms) | frozen manifest; ilab3 |
| CARLA | 8 towns | 480 (60 per town) | rendered, exact | Synthetic; only 8 towns, so the interval is wide. C1 trained on it (120 of the 480 are from its held-out Town03/04). | frozen manifest; ilab3 |
| ORAD-3D | 9 recording days (145 sequences) | 360 (40 per day) | sparse lidar ~1%, 16-bit PNG value/256 m; never the interpolated `dense_depth` | Day from the sequence name ([a-z][2021_]MMDD_HHMM[_k]); `--regroup=<manifest>:seq` is the sensitivity. No boundary F1. | frozen manifest; ilab3 |
| InSpaceType | 74 type runs (proxy, §2a) | all 1,260 | ZED stereo, metres, kept in (.01, 10] m as the makers do (maker: 0.8% at 3 m to 4.2% at 15 m) | No intrinsics: frame W, camera U only (no K, L or focal mark) until confirmed. No environment list (§2a). FRESH | frozen manifest; ilab3 (`ist_check` passed) |

Cost of rule 2: these families leave the training pool. That is all of Infinigen2 (8,000 photos) and ORAD-3D (1,160), plus C1's PanoInfinigen (6,104 views) and CARLA (3,949 views).
If the lead wants Infinigen back for training, the fallback is "real only" (ZEDD, RELLIS-3D, FIORD, ORAD-3D, InSpaceType). Its resolution is in §4.
The frozen manifest, its sha256, hosts and checks: `DEV_MANIFEST.md`. Ranking tier as built: 446 places, 3,029 photos.
OctoSense is training-only (D27), not dev. EgoDepth-Bench was considered as an on-disk indoor set and is set aside in favour of InSpaceType.

### 2a. InSpaceType: files, places, camera
- **Files** (makers' README): `NNNN_L.jpg` (left photo) + `NNNN.pfm` (depth), 1,260 pairs, on ilab3 at `/freespace/local/$USER/fresh_test/inspacetype/eval/`.
  The makers' own scripts (`Unidepth/demo.py`, `DistDepth/demo.py`) read the depth with `cv2.imread(pfm, -1)`, resize it (nearest) to 2208×1242, and keep .01 < d ≤ 10 m.
  `evaluate.py` reads the PFM itself (same orientation as cv2; tested), keeps the same range, and scores at the depth's own size (X22's rule: the prediction is resized to the truth).
- **Places: environment is not derivable.** `space_type_def.yml` defines only space types (H0 4 groups, H1 12 types, H2 26 subtypes).
  `InSpaceType_meta.csv` gives, per eval id, only H0, H1, H2 and a range bin. The 88 environments and the `<seq_num>` folders belong to the 40K full set, and the eval set lists neither.
  **Proxy used for ranking:** a *type run*, i.e. a maximal run of consecutive ids with the same (H0, H1, H2). That gives 74 places, median ~10 photos, largest 119.
  Ids follow capture order closely (rooms of one home alternate: bedroom, living room, ...). So a run is usually one room or area, sometimes several of the same type.
  Both errors are possible: rooms of one building are separate runs, which makes the interval too narrow; two same-type areas in a row merge, which makes it too wide.
  **Sensitivity:** `judge.py --regroup=<manifest>:h2` (26 H2 types) or `:h1` (12). A ranking word that changes under `h2` is reported as hanging on the place proxy.
  The meta file is embedded in `prep_dev.py` (run-length coded; rebuilt byte for byte and checked against its sha256 `8f84b223…`).
- **Camera:** none in the eval set or the sample. ZED 2i nominal values are not used. With `--K=fx,fy,cx,cy` (if the lead finds the calibration), K, L and focal marks follow.

## 3. Report-only tier (role `report`, never ranks)

C1's gate (10%) and stop (6%) sites (`results/r4_C1/runs/b0/gate.jsonl`, full views) from families the teachers trained on, written by `prep_dev.py heldout`:

| Set | Photos (gate / stop) | Sites | Teacher overlap |
|---|---|---|---|
| ARKitScenes | 285 (177 / 108) | 72 | all five teachers |
| Argoverse2 | 381 (238 / 143) | 64 | all five |
| Hypersim | 170 (105 / 65) | 34 | MoGe-2, MetricAnything, FoundationGeo |
| TartanAirV2 | 312 (210 / 102) | 9 | all five (V1 worlds) |
| MetricScenes-photo | 334 (211 / 123) | 40 | MegaDepth part: MoGe-2, UniDepthV2, UniK3D |
| MetricScenes-video | 480 (332 / 148) | 86 | Stereo4D part (filtered by MoGe-2's own scale) |

The sites above are excluded from training by site. These sets are reported next to the ranking tier, in the same marks, and give the "home" transfer slope of §5.

## 4. Marks and resolution

**Primary mark:** size error |e|, e = median over measured pixels of ln(pred/truth) (X22's `score`, called as is).
Frame W (whole photo), camera U (no intrinsics given). The gain in % = 100 (1 − cand/ref), positive when the candidate is better.
References: public MoGe-2 (`moge2`) and `const` = MoGe-2 + .0407 ln.
**Secondary marks:**
- camera K and frame L;
- AbsRel;
- δ1 (difference in points);
- boundary F1, on dense truth only;
- focal error |ln f/f_true| on camera U (H4's direct measure). Check: on the six X22 benchmarks it gives MetricAnything .0775 vs MoGe-2 .0951, which matches the review's .077.
**Diagnostic only:** aligned AbsRel, which uses the truth's median.

**Planted power control** (`judge.power`, printed with every size-error mark). The candidate's per-photo values are rescaled so that its gain on
these photos is exactly g. The same 10,000 redraws stand in for new tiers. A redraw counts as a detection when its gain minus the interval's lower half-width is above 0.
power(g) is the share of detections; MDE80 is the smallest g with power ≥ .8. Check: analytic 2.80 × the redraw SD.

Templates (stored records, size error, camera U):
- T1 = C1 (mean of its 3 seeds) over its frozen MoGe-2. This is a real arm-sized difference.
- T2 = C1 seed 0 over seed 1. This is two near-identical models: the floor.

| Tier (stored records) | T1, places only | T1, places + 3 seeds redrawn | T2 | false alarm at g = 0 |
|---|---|---|---|---|
| Gate-1 three (RELLIS-3D by drive) | 11.2% (analytic 10.3) | 15.0% (14.5) | 5.6% (5.6) | .02–.03 |
| Gate-1 three (RELLIS-3D by 20 blocks) | 9.7% (8.9) | 14.0% (13.6) | 5.1% (5.1) | .02–.03 |
| Gate-1 three + PanoInfinigen | 9.3% (7.8) | 12.5% (10.9) | 4.6% (4.5) | .02–.03 |

**Projection to the planned seven-family tier.** Delta method: SE = 100·sqrt(Σ_s A_s² r_s² / P_s) / Σ_s A_s, where:
- A_s = reference score of set s;
- r_s = SD over places of the paired residual, divided by A_s;
- P_s = places.
Proxies: ORAD-3D ← RELLIS-3D drives; InSpaceType ← iBims-1 (74 places); Infinigen ← PanoInfinigen; CARLA r ← median of the other sets.
On the three stored tiers the projection is 1.6–2.0 points below the planted MDE for T1, and 0.1–0.5 points above it for T2. Read the T1 projections as lower ends: 6.0% may be about 7–8%.

| Planned tier | T1 MDE80 (places only) | T2 MDE80 |
|---|---|---|
| all seven families | **6.0%** (SE 2.16) | 3.8% |
| without InSpaceType | 6.5% | 4.1% |
| real only (no Infinigen, no CARLA) | 7.5% | 4.5% |
| Gate-1 three only | 9.6% | 6.1% |

**Training-seed noise.** C1's seed term on Gate-1 three + PanoInfinigen is SE 2.71%, from sqrt(SE with seeds² − SE places only²). The bootstrap of 3 seeds understates
a seed SE by sqrt(2/3), so the corrected value is 3.32%. That is about 5.8% for one seed. Added to the seven-family tier, the range below runs from "seed effects independent across sets" to "shared":

| Comparison, all seven families | MDE80 (as measured) | MDE80 (seed SE corrected) |
|---|---|---|
| 3-seed arm vs a fixed public model | 8.3–9.7% | **9.3–11.1%** |
| 3-seed arm vs another 3-seed arm | 10.1–12.3% | **11.6–14.5%** |

For k seeds per arm, two arms: MDE80 ≈ 2.80·sqrt(2.16² + 2·σ²/k), with σ ≈ 4.4% (independent) to 5.8% (shared) per seed. These are C1's seeds.
NEXTGEN's seed noise is not measured; re-read it from the first two seeds.

**Resolution in one line.** The planned tier detects a 6–8% size-error gain at 80% power when only places vary (projection 6.0%, plus the T1 gap above). With C1-sized seed noise and 3 seeds per arm,
it detects ~9–11% against MoGe-2 and ~12–15% between two trained arms (both from the projected SE, so likely somewhat larger).
Gate-1 alone (measured, planted): ~10–11% with places only, ~15% with seeds.
H2's expected 2–5% cannot be resolved by any tier here. The review (§3) reached the same conclusion.
Re-measure everything on the real tier with `judge.py`: each size-error mark prints its own planted MDE80.

**Negative result: nested power simulation, dropped.** The first version redrew places 200 times and judged each new tier with its own 1,000 redraws.
With 4–5 places per set, a redrawn tier has fewer distinct places. Its own interval is then too narrow (replicate SD .090 vs inner SD .069), and the slope is biased
(planted .30, replicate mean .254). Its power curve was too steep. The shift method above stays within 1.6 points of the analytic check for gains (0–0.1 for T2), with a false-alarm rate of .02–.03 (nominal .025).

**Draws.** Set s is always redrawn from rng [20261223, its place in e28's SEVEN] (other sets: a fixed number from the name), whatever sets are judged and in whatever order.
On the seven benchmarks the judge's intervals therefore equal e28's printed ones, in both its seven-set and six-set columns (tested on the 44 public runs).
X22's and X25's own subset tables numbered the sets by their place in the subset, so their 'without DIODE' lines differ in HAMMER's draws (Monte Carlo only).
The numbers above were recomputed after this change and moved by at most 0.3 points.

## 5. Transfer slope (X38a readout)

This is C1's definition (`code/c1_audit.py`, imported unchanged). Per photo i of set s:
- e_old,i = size error of the base (the public model the student starts from);
- e_new,i = the student's, averaged over seeds;
- applied a_i = e_new,i − e_old,i;
- needed n_i = −e_old,i.

The slope of a on n is weighted (sites equal within a set, photos equal within a site), with each set centred on its own means and then pooled ("within family").
1 means the student moves each photo by exactly what it needed; 0 means nothing transferred.
Example: a photo with e_old = +.20 (20% too far) needs n = −.20. If the student gives e_new = +.10, then a = −.10, which is half of what was needed.
`judge.py --slope=<base>:<student>` adds:
- 10,000 place redraws for an interval;
- planted slopes (the within slope set to b, residuals kept; recovered exactly);
- the smallest slope told apart from C1's .11 at 80% power.

| Set group (C1 stored records) | Within slope [95%] | SE | Told apart from .11 at 80% |
|---|---|---|---|
| C1 benchmarks (away) | 0.114 [0.052, 0.221]; c1_audit 0.114 | .043 | 0.20 (analytic 0.23) |
| C1 gate sites (home) | 0.483 (test reproduces c1_audit) | — | — |
| Gate-1 three | 0.284 [0.090, 0.406] | .096 | 0.44 (analytic 0.38) |
| Gate-1 three + PanoInfinigen | 0.420 [0.349, 0.477] | .033 | 0.21 (analytic 0.20) |

Readout: the slope on the ranking tier (away) and on the report tier (home), base = MoGe-2 of the student's size.
On the full tier, a slope of about .2 or more can be told from C1's .11. Gate-1 alone resolves only about .44, so it cannot carry this readout.
Check: X22 records, MetricAnything over MoGe-2, six benchmarks, gives 0.165 [0.107, 0.238].

## 6. How to run

```sh
# Mac, stored records only (seconds):
python prep_dev.py gate1 <manifest> && python prep_dev.py heldout <manifest>   # ranking Gate-1 sets + report sites
python prep_dev.py power [<out.json>]                                          # every number in section 4 and 5
# cluster:
python prep_dev.py rawindex infinigen2|orad3d /freespace/local/$USER/datasets/<name> $VO/ng_dev/panels/<name>   # on ilab3: index of the files (no copy)
python prep_dev.py family <manifest> Infinigen '/freespace/local/$USER/train/pi,$VO/ng_dev/panels/infinigen2' --places=150,150 --per=2
python prep_dev.py family <manifest> CARLA '/freespace/local/$USER/train/ca' --per=60;   python prep_dev.py family <manifest> ORAD-3D '$VO/ng_dev/panels/orad3d' --per=40
python prep_dev.py ist_check /freespace/local/$USER/fresh_test/inspacetype/eval                   # on ilab3: format and units (read only)
python prep_dev.py inspacetype <manifest> /freespace/local/$USER/fresh_test/inspacetype/eval $VO/data/inspacetype/panel   # index only; evaluate it on ilab3
python prep_dev.py resolve <manifest> /freespace/local/$USER/train/src                            # on ilab1
python prep_dev.py check <manifest> --out=<c_host>.json                                          # on each host: sets whose files are elsewhere are marked absent
python prep_dev.py finish <manifest> <c_ilab1>.json <c_ilab3>.json                                # host per set, training exclusions, <manifest>.sha256
python evaluate.py student:<workspace> dev:<manifest>:all <out> --frames=W,L --cams=U,K --key=ema --name=<arm>_s0     # see the note below
python evaluate.py moge2 dev:<manifest>:all <out>;   python evaluate.py moge2 bench:$VO/code/x25/list7.json <out> --cams=U,K,J
python judge.py <out> --cand=<arm>_s0+<arm>_s1+<arm>_s2 --ref=moge2,const --sets=<rank sets>      # ranks; then --sets=<report sets> to report
python judge.py <out> --slope=moge2:<arm>_s0+<arm>_s1+<arm>_s2 --sets=<rank sets> --home=<report sets>
```

Student files (train_student.py):
- **`<workspace>`, `<workspace>/checkpoints/latest` or `checkpoints/NNNNNNNN.pt`.** `--key=ema` reads `ema.shadow`, and `--key=model` reads the raw weights.
- **`<workspace>/ema_model.pt`.** Use `--key=ema` only: the file holds no raw weights, so `--key=model` stops.
- **Every run** writes `read` and `weights` (EMA or raw) into `<name>.meta.json`.
- **Code layout.** `evaluate.py` must sit in `<code>/nextgen/` next to `x22/`, `x25/`, `x16/` and `models.py`: `research_autonomy/code/` in the repo, `$VO/code/ra/` on the cluster.
  It never loads `$VO/code/x22`, and any other layout stops with a message.
- **Judge location.** `judge.py` needs a checkout of the repo (it reads `results/r4_C1`), so run it on the Mac with the records copied back.

## 7. To verify on the cluster (not possible from the Mac)

Done on 2026-12-28 (`DEV_MANIFEST.md`): the Gate-1 whole-photo panels and the compensated RELLIS panel, `resolve` and `check` of C1's sources, the Infinigen2 and ORAD-3D formats
and ORAD-3D's day map, CARLA, the InSpaceType family (the lead's `ist_check` passed: 1,260 pairs, metres, upright, RGB and depth 2208×1242), the MoGe copy
and the models.py names. Still open:
- InSpaceType intrinsics and the environment of each id; Infinigen2 seed = house or not; ORAD-3D's x/y/c prefixes.
- X38a `dev_score.py` reads npz rows only, so InSpaceType, ORAD-3D and Infinigen2 rows need `evaluate.read_raw` there (its owner's file).
- GPU: `evaluate.py <spec> --smoke`, one student checkpoint from the trainer, and timings.
