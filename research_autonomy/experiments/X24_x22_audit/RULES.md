# X24: do X22's errors on whole photos come back from code of its own? Rules, written before any run (2026-12-24)

**Question.** X22 (`experiments/X22_table5_uncut/`) ran five models on whole photos. The team lead's second evaluation (EVALUATION_2026-12-24b) says its whole-photo verdicts hang on HAMMER and KITTI. A blind recount of X22's counting already agrees (58/58, D155). That recount used X22's own per-photo errors. Nobody has yet made those errors again with another program. This test does that on a sample, HAMMER and KITTI first.

**Allowed by.** The team lead, for X24 only. The owner said "Yes, lead decides" for X23 and X24 in the research_ideas chat. Limits: at most 0.3 GPU hours, iLab Slurm, no download. No blind recount (narrowed by the lead). HAMMER's ruler is X28's question, not this one.

## What I have seen before writing this
- X22's `SPEC.md`, `SHARED_RULES.md` and `RESULT.md`: its verdicts, and what they hang on.
- The identity fields of two X22 records, `set id place frame model cam fed tokens n n_truth last`. Also how many of X22's errors are below 0 per frame, and the list of X22's 179 cut photos, by identity. No single error value was looked at.
- G3 has been run on X22's real records before the freeze. It prints only the plants' pass or fail, and all passed.
- Shared code: `code/models.py` and `code/depth_guard.py`.
- Third-party code: MoGe's loader (`moge/test/dataloader.py`), the `infer` of the three MoGe-like packages, and the benchmark settings in `FoundationGeo/configs/eval/all_benchmarks.json`. The settings are: NYUv2 640x480, KITTI 750x375, ETH3D 2048x1365, iBims-1 640x480, DDAD 1400x700, HAMMER 1664x832, every `depth_unit` 1.
- **Not read:** `code/x22/*.py` and `results/x22/log.txt`. These are read only after `compare.out.txt` is written, and only to explain a difference. That reading is labelled as done after the result.

## What is shared with X22 and what is my own
- **Shared, not tested here.** The weights, checked by SHA-256 against `reports/weights.csv` at the start. `models.load(name).predict(rgb, K)`: it repairs UniDepthV2 (D79), runs the depth guard, takes the angle of view from K and the photo's width, and sets level 9 for the Uni models. Also the third-party packages and iLab GPUs. X22's control C1 tested this path on cut photos against the DIMED authors' errors. Gate G1 below tests it again with my code.
- **My own.**
  - The sample.
  - Reading the stored photo, depth and camera, with my own decoder for the stored depth PNG.
  - The camera given on whole photos: the stored normalised matrix in pixels, with `cx = u*W - 0.5` and `cy = v*H - 0.5`.
  - Tokens for the MoGe-like models: `resolution_level=9`, the packages' own rule. That gives 3,600 for MoGe-2 and MetricAnything and 2,500 for FoundationGeo-1.1. X22's number is not used as an input.
  - The score, and the join with X22's records.
- So this test can find a fault in the part of X22 that is its own: which photo, depth and camera it fed, the tokens, the score and the bookkeeping. It cannot find one in the shared wrapper or the weights. It also cannot find one in the padding the Uni models' own code applies to wide photos (X22 "Not covered").

## Sample (`code/sample.py`, seed 20261225, drawn from `results/dimed_errors/errors_44runs.npz`)
- **Main sample, frame W (the photo as the benchmark stores it):**
  - HAMMER: 10 photos from each of its 7 places (70).
  - KITTI: 2 from each of its 28 drives (56).
  - NYUv2, iBims-1 and DDAD: 8 each, drawn from the set as a whole. Table 5 and X22 group NYUv2 by id//8 and DDAD by scene//80.
  - ETH3D: one photo each from 6 of its 10 scenes.
  - Total 156 photos, drawn without replacement inside each place.
- **Gate sample, frame L (the loader's cut photo).** Drawn from X22's 179 cut photos, read by their identity fields only, with seed [20261225, 1]. Each is run on L only.
  - 2 from each HAMMER place (14).
  - 1 from every second KITTI drive, in sorted order (14).
  - 3 from each of the other four sets (12).
  - Total 40; 2 of them are also in the main sample.
  - Because X22 ran the same photos on L, these photos also give the noise floor on identical inputs (see Description).
- Cameras **U** (none) and **K** (the true one) for every model, frame and photo. Models: `moge2`, `metricanything_pointmap`, `foundationgeo`, `unik3d`, `unidepth_v2`. That makes 1,560 maps on W and 400 on L.
- `sample.json` is committed with these rules. A photo X22 has no W record for is a G4 failure. It is not swapped for another.

## Truth and score
- **W.** Truth is the stored depth on the stored photo. Measured points are those where it is finite and above 0. The loader's far cut (1000 times the 1st percentile) is not applied, as in X22's SPEC ("no mask"). For each photo I also print how many points that cut would remove.
- **L.** The truth and mask are what MoGe's loader returns for the set's settings.
- **Error** `e` is the median of `ln(pred) - ln(truth)` over the measured points where the prediction is finite and above 0. It is signed and counted in float64.
- **Cover** is the number of points scored over the number measured. Below .99 the map is **lost**. It is written with `e` = null and counts as missing in G4.
- A `BadDepth` from the depth guard, or a GPU out-of-memory error, is caught for that map, written as lost, and the run goes on.

## Gates
- **G0, reading.** My reader against MoGe's own `read_image` and `read_depth` on every sampled photo:
  - the photo is equal bit for bit, also to what `_load_instance` returns;
  - the measured points are exactly the same;
  - depth agrees within a relative 1e-5;
  - the camera matrix is equal.
  The intrinsics are also compared with what `_load_instance` returns. Those two camera checks read the same JSON twice, so they check the reading path only.
  A G0 failure on a photo removes only its group's mark (HAMMER, KITTI, or the other four).
- **G1, my code on cut photos gives the DIMED authors' published errors back.** These are X22's C1 limits.
  - Over the 40 photos, for each model and camera, the middle |difference| is at most .002, and no cut photo is missing. This 40-photo limit is global: if it fails, there is no mark at all.
  - In each set, the middle |difference| is at most .005. If a set fails this, only its group loses its mark. The other four sets have only 3 cut photos each.
- **G2, weights.** All five SHA-256 values match `reports/weights.csv`.
- **G3, the comparing program.** Without a GPU, on copies of X22's records only (global). Each plant must give these marks:
  - X22's own errors as "mine": all three groups REPRODUCED.
  - +.05 on HAMMER `moge2` K: HAMMER NOT REPRODUCED, the other two REPRODUCED.
  - +.005 on KITTI `unik3d` U: KITTI CLOSE, the other two REPRODUCED.
  - +.05 on DDAD `unidepth_v2` K only: the other four NOT REPRODUCED, HAMMER and KITTI REPRODUCED.
  - +.05 on every map of one HAMMER place: HAMMER NOT REPRODUCED.
  - +.005 on DDAD `unidepth_v2` K only: the other four CLOSE (cells are per set, not pooled).
  - KITTI photos joined to the next photo's errors: KITTI not REPRODUCED, the other two REPRODUCED.
  - U and K swapped for the Uni models: HAMMER and KITTI not REPRODUCED.
- **Code identity (global).**
  - Each model has exactly one start record.
  - Each carries the committed SHA-256 of `run.py` and `x24_io.py`.
  - Each carries the SHA-256 of `models.py` and `depth_guard.py` as X22 ran them. These are unchanged since 7ea9672, before X22's freeze. X22's records carry no code hashes, so this rests on git history. `prep.py` checks the cluster's copies before the GPU job and stops if they differ.
  - Each carries the cache index from prep.
  - X22's records match `results/x22/SHA256.txt`.
  - The prep summary holds 156 photos and 40 gate photos.
- **G4, nothing missing.** Every sampled photo has an error for every model and camera, both from me and in X22's records. This is judged per group; a group with a gap gets no mark. Its rows are still printed.

## Marks (`code/compare.py`)
For each photo, model and camera on W, `d = e_mine - e_X22`. A cell is one set, one model and one camera, with 6 to 70 photos. The marks are given for HAMMER (10 cells), for KITTI (10 cells), and for the other four sets together (40 cells, all of which must be "same" for REPRODUCED).
- **Cell "same":** all of the following hold.
  - The middle |d| is at most .002 and the largest |d| at most .02.
  - `n_truth` is equal on every photo.
  - The size fed is equal on every photo.
  - For the MoGe-like models, the tokens are equal.
- **Cell "differs":** any of the following.
  - The middle |d| is above .01.
  - Two or more photos have |d| above .02.
  - `n_truth` or the size fed differs on any photo.
- **Cell "close":** any other case, including a single photo with |d| above .02.
- **REPRODUCED:** all cells of the group are "same".
- **NOT REPRODUCED:** any cell "differs".
- **CLOSE, NOT EXACT:** any other case, with the cells named.

These limits are fixed before the run. The middle limit is 4 to 10 times X22's C1 middle differences (.0002 to .0005, two programs on different machines). The largest-|d| limit has no measured basis. The noise floor on L is printed beside it.

## Also printed (description, no mark)
- Per cell: the middle and mean of d, the largest |d| and the photo it belongs to, the number of photos above .02, and the share of photos with |d| above .002. Also whether `n` is equal.
- **Noise floor on identical inputs.** X24-L against X22-L on the 40 gate photos, per model and camera: the middle and largest |d|, and how many photos exceed .02. Both runs feed MoGe's own cut photo there.
- Per place, for HAMMER and KITTI: the middle and largest |d| over every model and camera.
- X22's place labels against the sample's.
- The camera's effect `(e_K - e_U)`, mine against X22's, per group and model.
- My `fov_true` against X22's.
- The far cut's count per photo (in `prep.out.txt`).
- The time per map.

## What the marks mean for the paper
- **HAMMER and KITTI REPRODUCED.** X22's per-photo errors come back on the sampled photos from independent reading, camera and score.
  - Every HAMMER place and every KITTI drive is sampled, so a fault confined to one of them would show.
  - A fault scattered over photos that touches under about 4% (HAMMER) or 5% (KITTI) of a set could be missed (95%).
  - Together with the blind recount of the counting, this supports X22's numbers as numbers.
  - It says nothing about whether HAMMER's truth is right (that is X28), and nothing about the shared wrapper.
- **NOT REPRODUCED or CLOSE on a set.**
  - The verdicts that hang on that set are "not confirmed by X24" until the cause is named.
  - I then read `code/x22/run.py`, find the step that differs, and write it under "after the result".
  - The team lead and the main lead decide what changes. I write no paper text.
- No mark becomes "X22 is right" beyond the sampled sets, models, cameras and frame W. R, X and the two counts of DIODE are not touched.

## Forecast (not blind: X22's aggregates are known; blind to every per-photo value)
- G1 passes: 85%.
- HAMMER REPRODUCED: 80%. KITTI REPRODUCED: 85%. Other four: 75%.
- If something differs, the most likely causes are:
  - which points count as measured (`n_truth`);
  - the principal point given to the Uni models on DDAD or iBims-1, where the axis lies far from the middle;
  - the float precision of the median.

## Run and limits
- **Step A, CPU on ilab1, no model** (`code/prep.py`). It reads the sample with my reader and with MoGe's. It makes the 40 cut photos through MoGe's loader and runs G0. It writes a cache of inputs, at most 3 GB, to `/common/users/$USER/vo/tmp/x24_cache/`. That cache is deleted after `compare.out.txt` is written, and the deletion is logged.
- **Step B, one Slurm job with 1 GPU on ilab3 (the team lead's routing) and a hard limit of 17 minutes** (0.28 GPU hours; `code/job.sbatch`).
  - It runs five processes, one model each, in this order: `moge2`, `metricanything_pointmap`, `foundationgeo`, `unik3d`, `unidepth_v2`. Their packages clash.
  - In each process, the 40 cut photos come first, then HAMMER, KITTI, and the other sets.
  - Each map writes a line that is flushed at once.
  - Model i (1 to 5) starts no map after the job's start + i x (limit - 30 s)/5, that is 198 s steps for 17 minutes. At X22's speed a model needs about 60 s, so every model reaches its cut photos, HAMMER and KITTI unless the GPU is more than about 3 times slower.
  - A G0 failure does not stop step B; it removes its group's mark only.
  - The job is run once. It is repeated only for a fault in my program, which is then named.
    - A repeat writes to a new records folder; the job script refuses an existing one.
    - Its time limit is 18 minutes minus the time already used, so the total stays at 0.3 GPU hours. After a full 17-minute job no repeat is possible.
  - If a time limit cuts the run, the missing cells fail G4 and are reported.
- **Step C, on the Mac** (`code/compare.py`). It prints the SHA-256 of every input file and the git HEAD. It writes `compare.out.txt`, which is read once.
- Before the run, `code/selftest.py` runs without models or GPU:
  - a round trip of the depth PNG through MoGe's `write_depth`, then my reader;
  - the score on maps with a known answer;
  - G3.
- A second fresh agent checked the fixes (`review2/REVIEW.md`): no blocking point; its notes 1 to 7 are taken over.
- A fresh agent reviewed the first version (`review/REVIEW.md`). It found 5 blocking points, all taken over above:
  - cells pooled over the four other sets;
  - a fault on under half the photos could not reach "differs";
  - one failed gate removed every mark;
  - no check of which code wrote the records;
  - no measured noise floor.
- Then rules, code and `sample.json` are committed by path, and the SHA-256 of this file and the commit go to the team lead.

## Files
`sample.json`, `code/`, `records/x24_<model>.jsonl` (one line per map), `prep.out.txt`, `job.log` (copied from `slurm/x24_<job>.log`), `compare.out.txt`, `RESULT.md`, `review/` and `review2/` (the two reviews).
