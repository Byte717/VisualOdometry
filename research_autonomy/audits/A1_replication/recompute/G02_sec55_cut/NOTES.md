# G02_sec55_cut: blind replication notes

All 80 rows were recomputed from raw per-photo files and the paper's stated method. No row has status "cannot". The values are in `recomputed.json`. The intermediate outputs are `raw_results.json`, `raw_results2.json`, `raw_results3.json`, `raw_results4.json` and `x15_width.json`. The scripts are `engine.py`, `compute.py`, `compute2.py`, `compute3.py`, `compute4.py`, `x15_width.py`, `assemble.py` and `finalize.py`, all CPU-only and all in this folder.

## Method (primary reading)
- **Per-photo error.** e is the stored median ln(pred/true). For the published runs it comes from `results/dimed_errors/errors_44runs.npz`. For whole photos it is field `e` of `results/x22/records.jsonl.gz` (model moge2, frame W). For ZEDD, RELLIS-3D and FIORD it is field `e_med` of `experiments/R2/gate1_records/*.jsonl.gz` (arm moge2/U or moge2/K).
- **Gain.** Gain = 100·(1 − M_a/M_ref). M is the mean over sets of the mean over places of the mean |e| of the photos in each place.
- **Places.**
  - NYUv2: blocks of 8 photo numbers (157).
  - KITTI: drives (28).
  - ETH3D: scenes (10).
  - iBims-1: one photo per place (100).
  - DDAD: blocks of 80 frame numbers (50).
  - DIODE: scans (20).
  - HAMMER: scenes (7).

  These counts equal Table 4. The three later sets also match Table 4: ZEDD 46, RELLIS-3D 20, FIORD 4.
- **DIODE scenes.** The stored label is `<indoors|outdoor>/scene_x/scan_y`. Dropping the scan part leaves 6 scenes: indoors 19, 20, 21 and outdoor 22, 23, 24.
- **Intervals.**
  - Whole places are redrawn with replacement within each set. The same draws serve every model in a comparison and every subset of sets.
  - Percentile 95%. 10 seeds × B = 1000. lo/hi are means over seeds, and lo_sd/hi_sd are the standard deviations over seeds.
  - A count uses the lower end averaged over seeds; the per-seed counts are given in the method text.
- **The 18 runs.** These are all runs with an unknown-camera and a true-camera file, MoGe-2 excluded: the 6 of Table 5, plus the four large ones (MoGe-2 with normals, MoGe-3, MoGe-3 ViT-G, Depth Pro), plus 8 smaller sizes.
- **Constant.** e + .0407 on every photo.
- **Average of five.** The mean of the members' per-photo signed e. Photos count equally within a set. Redraw units follow S5: every photo of NYUv2, DDAD and iBims-1 is its own place.
- **Constants fitted on other benchmarks.** These are rows L291.w6, L374.w9 and L522.w2. The constant is the weighted median of −e, which minimises the weighted mean |e+k|, with places equal within a set and sets equal. It is refitted in every draw. The paper is silent on both points: the refit comes from `experiments/X4/K42/AMENDMENT_1.md` and the "by mean |e|" criterion from `R4_final/PROTOCOL.md`.
- **Width correction (S6).** On DIODE only, e becomes e + λ·ln(1336/1321), with one common λ ∈ {0, .1, …, 1} for all models. The average is built from its members' corrected e.

## Ambiguities and border cases
- **L291.w3 / L374.w8 (without DIODE).** UniK3D-L's lower end is 0.14 (sd .69). The mechanical count is 4; it is 3 if this border case is excluded.
- **L291.w6 / L374.w9 (own constants).** UniK3D-L's lower end is 0.01 (sd .53). The mechanical count is 3; it is 2 if this border case is excluded. A least-squares constant also gives 2.
- **L294.6 (ETH3D).** Primary reading: cut photos and the published run, with the interval from redraws. As alternatives I give the exact enumeration and the whole photos.
- **L536.7–14.** The mapping of a share to e, the sign, a common versus a per-model share, and the draws per run are not stated. As alternatives I give one share per model and the opposite sign. The single-run ranges depend on B and on the number of runs.
- **L536.2 / L536.3 / L536.w1.** The paper does not name the "two ways of measuring". I read them, from X15 `RULES.md` A4, as:
  - the median free-fit focal length of the usable sideways pairs, 1336.34 px, which gives a shortfall of 1.148%;
  - the median scale of the stored lens × 1321.38, 1336.74 px, which gives 1.178%.

  Both programs give the same medians.
- **L351.7 / L351.8.** I take the minimum and maximum of the measures mean(ratio)−1, mean ln ratio and 1−mean(1/ratio), at focal lengths 1321×1321 and 1336×1321. The range is 3.57 to 3.81%.
- **L294.w\*.** The MoGe-2 run behind the three later sets is not named. I used our runs in R2/gate1_records (rellis.jsonl.gz). Using rellis_nocomp gives the same verdict.

## Files read
- The paper, lines 1–130, 140–169, 208–304, 340–379, 440–499, 505–549 and 576–649.
- LIST.json (the group's rows), LIST.md (lines 1–60) and TASKS.json.
- `results/dimed_errors/README.md` and `errors_44runs.npz`.
- `results/x22/records.jsonl.gz`, plus the first 600 bytes of `moge2_1.jsonl` and `.gitignore`.
- `experiments/X22_table5_uncut/SPEC.md`.
- `experiments/R2/gate1_records/*.jsonl.gz`, and a grep of `R2/PROTOCOL.md`.
- Grep lines only: `R4_final/PROTOCOL.md`; `X4/K42/AMENDMENT_1.md` (head and grep lines); `context/driver/X4_ideas.md` (lines 236–250).
- `X15_benchmark_check/RULES.md` (head and grep lines).
- `X15_benchmark_check/lens_result.json` and `recount_lens.json`. I used only their per-pair rows; the aggregate blocks ("judge", "V") were listed by key name only, with no values printed.

Not opened: NUMBERS.md, code/, any *.out.txt, any repository *.py, any RESULT, RULING, judge, verdict or summary file, and other replicators' folders.
