# X38 dev manifest (frozen)

Owner: Y3. Built and frozen on iLab on 2026-12-28 (20:24 EST). Rules are in `DEV_TIER.md`. This file is a scrubbed summary; the manifest itself stays on the cluster.

- **File:** `/common/users/$USER/vo/ng_dev/manifest.json`, the trainer's default `NG_DEV_MANIFEST` (493,552 bytes).
- **sha256:** `0c64d07b9aaae55a197d1da6afb9d0b8e7d2eb706c6b2bc4fd8863798c4c2174`. It is also in `manifest.json.sha256`, and `sha256sum -c` passes.
- **Builder:** `prep_dev.py` sha256 `b6898566…` and `evaluate.py` `b2fbd40f…`, copied to `$VO/ng_dev/tools/`.
  - These are this tree's versions, newer than the deployed 191fba2f. The deployed `evaluate.py` cannot read 16-bit PNG depth (ORAD-3D, Infinigen2).
- **Build record:** `$VO/ng_dev/build/`:
  - `build.json`, the manifest before freezing;
  - `log_ilab1.txt` and `log_ilab3.txt`;
  - `check_ilab1.json` and `check_ilab3.json`, plus the Slurm log of job 2133089;
  - `ident_ilab{1,3}.json`;
  - `finish.log`.
- **Indexes written** (rows name the files; nothing was copied):
  - `$VO/ng_dev/panels/infinigen2/index.jsonl`, `f139f48c…`;
  - `$VO/ng_dev/panels/orad3d/index.jsonl`, `4177b249…`;
  - `$VO/ng_dev/panels/inspacetype/index.jsonl`, `f0de65cb…`.
- **No login name** appears in the manifest or the indexes: paths use `$USER` and `$VO`.

## Sets

Every number below comes from `prep_dev.py check`, which opened every listed photo on the host that holds it.

| Set | Role | Places | Photos | Files on | Truth share (min / median) | Median depth, m (min / med / max) | f/W | RGB size |
|---|---|---:|---:|---|---|---|---|---|
| ZEDD | rank | 46 | 46 | /common (both) | .365 / .994 | 1.16 / 2.52 / 12.85 | 1.45 | 683×1024 |
| RELLIS-3D | rank | 5 drives | 200 | /common (both) | .005 / .009 | 5.02 / 8.46 / 13.79 | 1.46 | 640×1024 |
| FIORD | rank | 4 | 92 | /common (both) | .544 / .943 | 1.00 / 4.90 / 15.31 | 0.71 | 768×1024 |
| InSpaceType | rank | 74 type runs | 1,260 | ilab3 | .574 / 1.000 | 0.90 / 2.34 / 5.68 | no camera | 1242×2208 |
| CARLA | rank | 8 towns | 480 | ilab3 | .462 / .976 | 1.07 / 11.72 / 154.46 | 0.42–1.37 | 320×1024 |
| Infinigen | rank | 300 (150 + 150) | 591 | ilab3 | .601 / 1.000 | 0.40 / 2.11 / 30.31 | 0.42–1.58 | 720×1280 and PanoInfinigen sizes |
| ORAD-3D | rank | 9 days | 360 | ilab3 | .006 / .010 | 6.59 / 11.90 / 21.70 | 1.15–1.16 | 720×1280 |
| ARKitScenes | report | 72 | 285 | ilab1 | .602 / .915 | 0.39 / 1.31 / 3.12 | 0.82–1.13 | 768×1024, 1024×768 |
| Argoverse2 | report | 64 | 381 | ilab1 | .008 / .012 | 8.90 / 26.12 / 56.69 | 1.14–1.15 | 1024×775 |
| Hypersim | report | 34 | 170 | ilab1 | .673 / 1.000 | 1.06 / 4.52 / 40.95 | 0.87 | 768×1024 |
| MetricScenes-photo | report | 40 | 334 | ilab1 | .050 / .263 | 2.46 / 46.80 / 504.52 | 0.44–8.69 | various |
| MetricScenes-video | report | 86 | 480 | ilab1 | .091 / .619 | 0.33 / 3.95 / 10.00 | 0.68–1.20 | 504×504 |
| TartanAirV2 | report | 9 | 312 | ilab1 | .268 / .995 | 0.43 / 5.00 / 29.11 | 0.50–1.37 | various |

- **Ranking tier:** 446 places and 3,029 photos. The power projection of `DEV_TIER.md` §4 and X38a RULES assumed 446 places and about 3,040 photos.
- **Report tier:** 305 places and 1,962 photos.
- No photo has an empty truth map.
- **Training exclusion** (`exclude_from_training`):
  - `families`: the 8 ranking families (ZEDD, RELLIS-3D, FIORD, PanoInfinigen, Infinigen2, CARLA, ORAD-3D, InSpaceType).
  - Also the other names the same photos carry, because the trainer matches names exactly: Infinigen, FIORD-indoor, FIORD-outdoor, zedd, rellis, fiord, infinigen2, orad3d, inspacetype.
  - Also UniSIN (DEV_TIER rule 3).
  - `sites`: the C1 gate and stop sites of the six report sets.
- **Each set** records `host`, `check` (counts, sizes and one sha256 over its index and photo files), `report_only` and `excluded_from_training`.

## Hosts and the X38a copy (RUN_ORDER 1.3 / 1.5)

- **Ranking tier: nothing to copy.**
  - The three Gate-1 panels are on `/common`.
  - InSpaceType, ORAD-3D and Infinigen2 are on ilab3's local disk. Their indexes are on `/common`.
  - CARLA and PanoInfinigen point at ilab3's `/freespace/local/$USER/train/{ca,pi}`.
    - These are byte-identical to ilab1's `train/src/{ca,pi}`: the same index sha256, and all 480 + 291 chosen npz files are equal (`build/ident_*.json`).
    - The photos chosen are the same under either path, because selection hashes the set and place names, not the path.
- **Report tier: ilab1 only.** Paths: `/freespace/local/$USER/train/src/{ark,av2,hs,ms1,ms,ta}`.
  - **Size:** 1,968 files (index + npz), 6.72 GB. This is what step 1.3 should list.
  - **Expected 1.3 output:** `photos without a panel file under it: 3029`. That count is the ranking tier, which is not under ilab1's `/freespace/local`, so it is not an error.
  - ilab3 already has identical index files for `ark` and `av2`, at `train/ark` and `train/av2`. Its `hs`, `ms` and `ta` indexes differ, so the manifest keeps the ilab1 paths for all six.
- **MetricScenes-video** resolved to `train/src/ms`. Neither `ms1` nor `ms2` alone holds all its ids. `ms1` and `ms2` point to the same `../ms` npz files.

## Checks done (the CPU to-dos of DEV_TIER §7)

1. **Gate-1 whole-photo panels:** `$VO/data/{zedd,rellis,fiord}/panel`. All 46, 200 and 92 Gate-1 ids are present. The ZEDD panel also holds the 4 removed scenes, which are not listed.
   - The cut panels in `$VO/data/g1/` match R2/PANEL.md's hashes exactly: zedd `20ce64e1…` / `3a9c08a0…`, rellis `bc25e7ff…` / `ef85de87…`, rellis_nocomp `bc25e7ff…` / `c016dd9e…`, fiord `00b7ab65…` / `7d7c268c…`.
2. **Motion-compensated RELLIS-3D panel:** `$VO/data/rellis/panel`.
   - In `prep_rellis.py`, `panel` has DELTA 0.0 (compensated), and `panel_nocomp` has None (not compensated).
   - Re-running `recenter.py` on three photos gives depth byte-equal to the scored `g1/rellis` from `panel`, and to `g1/rellis_nocomp` from `panel_nocomp`, never the other way round.
3. **C1 sources:** `resolve` found every id of the six report sets, and `check` opened all 1,962 photos.
4. **CARLA:** C1's source panel, 2,000 photos, 250 per town. 60 per town were chosen by hash. 120 of the 480 are from C1's gate/stop towns (Town03 and Town04), so C1 never trained on them.
5. **Infinigen** (one family, two panels):
   - 150 places drawn by hash from each part (`--places=150,150 --per=2`):
     - PanoInfinigen: 865 scenes; 77 indoor and 73 nature drawn; 291 photos, because 9 scenes have only one view. 34 of these photos are in C1's held-out sites.
     - Infinigen2: 201 generator seeds; 300 photos from 295 rooms.
   - **Infinigen2 format:** `frames/<seed>_<n>/traj{0,2}_0000.{jpg,png,json}` for 4,000 rooms × 2 photos.
     - 1280×720 JPEG; depth is a 16-bit PNG in mm, planar z (json `unit: mm`).
     - K is 600 px at the centre for all 8,000 photos.
     - Place = seed. Rooms of one seed may be one house; I viewed three and cannot tell. Sensitivity: `--regroup=<manifest>:room`.
     - The near-blank photo `3653043_56/traj0` is not among the chosen photos.
6. **ORAD-3D:**
   - **Format:** `frames/<seq>/<timestamp>.{jpg,png,json}`, 145 sequences × 8 photos.
     - 1280×720; depth is a 16-bit PNG of value/256 m (`m256`), planar z, about 1% of pixels.
     - There are two calibrations (fx 1472.9 and 1487.8), and K comes from each photo's json.
   - **Day map:** the day comes from the sequence name `[a-z][2021_]MMDD_HHMM[_k]`. There are 9 days:

     | Day | Sequences | Photos | Chosen (sequences) |
     |---|---:|---:|---|
     | 02-22 | 18 | 144 | 40 (17) |
     | 02-23 | 22 | 176 | 40 (20) |
     | 02-28 | 9 | 72 | 40 (9) |
     | 03-01 | 7 | 56 | 40 (7) |
     | 04-03 | 6 | 48 | 40 (6) |
     | 06-02 | 13 | 104 | 40 (13) |
     | 06-09 | 22 | 176 | 40 (20) |
     | 06-13 | 32 | 256 | 40 (23) |
     | 06-16 | 16 | 128 | 40 (16) |

     The prefixes x, y and c are not explained (`x2021_0222_1744` and `y2021_0222_1744_2` have the same minute). Sensitivity: `--regroup=<manifest>:seq` (145).
7. **InSpaceType:** all 1,260 photos in 74 type runs, with `alt_places` h2 and h1. Your `ist_check` passed. Depth is kept in (.01, 10] m. There is no camera.
8. **MoGe code copy:** `$VO/code/third_party/{moge_pinned,utils3d_moge_pinned}` equals `research_reset/third_party`. Tree sha256 over paths and file hashes: `9c23f202…` (76 files) and `ddd074bf…` (49 files).
9. **Model names:** `moge2_vitb`, `moge2_vits` and `depthpro2_h` are in the cluster's `models.py`. Its sha256 `8a0bc795…` differs from this tree's `4885e86e…`.

## Unresolved

- **X38a `dev_score.py`** (Y5's file) reads npz rows only. It would stop with `KeyError: 'npz'` on InSpaceType, ORAD-3D and the Infinigen2 half of Infinigen.
  - The fix: rows without `npz` should be read with `evaluate.read_raw(row)` after expanding `rgb` and `depth`, as `evaluate.Panels` does.
- **Deploy** this tree's `evaluate.py` and `prep_dev.py` before evaluating ORAD-3D or Infinigen2, because of the PNG depth.
- **Still unknown:**
  - InSpaceType intrinsics and environments;
  - whether the Infinigen2 rooms of one seed are one house;
  - what the ORAD-3D x/y/c prefixes mean.
