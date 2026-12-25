# X19 recount plan: blind recount of TB1 (truth bound), written before any value is computed

**Written:** 2026-12-24, about 21:00 EST, in the X19 session that the team lead started (local_01a59c2b). The rule is `reasonedIdeas/other_directions_checks/truth_bound/PREREG.md`, sha256 985910bb1c089bea1aca03ab3f1e0e3a892dc18f37cf5a8f145bbbdef0472f02. I checked that hash at 20:56.

**Plan.** I write `recount.py` from PREREG.md alone. It reads only three inputs:
- `results/dimed_errors/errors_44runs.npz`;
- `experiments/X6_claim1/odds_exposed_errors.json.gz`, the Table 4 file;
- `experiments/R2/gate1_records/{zedd,rellis,fiord}.jsonl.gz`.

The run goes in this order:
1. It records each input's sha256.
2. It runs the Table 4 positive control. It ends at once if that fails.
3. It works out SD_r, B_s, the second-smallest run, U_s, B²/V, U²/V and the mark for every set and group.
4. It runs PREREG's planted-truth and null controls.
5. It prints, under a separate heading, the two figures described afterwards that the team lead's brief asks for. Neither is registered:
   - ρ_min = sqrt(1 − U²/S²);
   - U and B with families dropped: UniDepthV2 and UniK3D on DDAD and KITTI, and DepthVLM on NYUv2 with the true camera.

The program runs once. I repeat it only for a program error, and I record any repeat here.

Two more blind programs come from a multi-agent workflow, which the team lead's brief asks for. Their agents get PREREG.md only. They must not see this program, TB1's files or each other's work. Each program runs once.

After that I write FORECAST.md and commit everything. Only then do I open TB1's `out.txt`, `per_run_sd.csv` and `controls.csv`, and also its `RESULT.md` and `verification/`. Neither of the last two is named in the brief, but both exist (time stamps 20:52 and 20:53) and would break blindness. Nothing in `scratch_unreviewed/` is opened.

**What I saw beforehand, so the recount is blind to TB1's code and per-run values only:**
- PREREG.md;
- `paper_numbers_3.py` and its section A output;
- the paper's section 5.3;
- the brief. The brief quotes TB1's headline numbers: DDAD U .050 against S .034, NYUv2 .062 against .053, KITTI .043 against .046, ZEDD at most .64 of .71, KITTI .61 of .69, and HAMMER's control at 184 of 200.

I also looked at the file structure (keys, shapes, run and arm names). I computed no SD.

**Readings fixed now, where PREREG leaves a choice:**
- **Errors.** e is the stored photo error.
  - Place mean: the mean over the run's photos in a place.
  - SD_r: ddof 0 over places, places counting equally.
  - S, V and c_place: as in `truth()`.
- **Places** are the labels in the Table 4 file.
- **DIMED runs** are the columns of the npz, in the rows of each set in stored order.
- **Gate1 arms** are matched to the Table 4 rows one to one by moge2/U `e_med`, within 1e-6. A failed or non-unique match ends the program. The other four /U arms must then also equal their Table 4 rows within 1e-6.
- **Combinations** are per-photo means of rows of the Table 4 file, and belong to camera unknown only.
- **Bootstrap.**
  - Each (set, group) gets a fresh `numpy.random.default_rng(20261224)`.
  - All predictors of the group share one 20,000 × n matrix of place indices.
  - The quantile is `numpy.quantile` with its default (linear) method, at 1 − .05/R_s.
- **Plants.**
  - The plants are on the headline group (camera unknown) of the six headline sets.
  - Each set gets its own `default_rng(20261225)`. For each plant, δ (n values, N(0, S²)) is drawn first, then a fresh 2,000 × n index matrix.
  - δ is subtracted from every photo error of every eligible predictor in its place.
  - A plant passes if U ≥ SD(δ), with ddof 0.
- **Null control.** The same path with δ = 0 must give B_s bit for bit.
- **Marks.** PASS means U_s < S. They are printed for all ten sets, with a flag for the six headline sets. A set with n < 10 reads "too few places to read". The KILL line reads U ≥ S on both DDAD and NYUv2.
- **"Verified five"** can be read two ways, so I print three versions:
  - pooled: the five models' runs in both camera forms, plus the combinations;
  - five-only within camera unknown;
  - five-only within true camera.

  I do not choose one. I compare with whichever version TB1 printed.

**Pass and fail marks.**
- **Table 4 positive control.** For all ten sets, n, S (3 decimals) and the steadier line (3 decimals) must equal the strings printed in `paper_numbers_3.out.txt` section A. The npz columns moge2, metricanything_pointmap, unidepth_v2, unik3d and foundationgeo must equal the Table 4 file within 1e-6 on all seven DIMED sets. If either fails, I stop and report.
- **PREREG controls.**
  - The plants pass on a set at 190 or more of 200. The number is reported per set, whatever it is.
  - The null control reproduces B_s exactly.
- **TB1 confirmed (PASS)** needs all of these:
  - every point SD_r and every eligible-run count is identical at TB1's printed precision;
  - each U_s agrees within ±.002;
  - the marks and the KILL line are identical;
  - each set's plant count is within ±3 of TB1's.
- **FAIL** means any point mismatch, or eligibility applied differently. I then report both values and which one PREREG supports. TB1's files are never edited.
- **The two agent programs** are cross-checks only. A disagreement between them and mine is reported and traced. It does not change the PASS rule above.
