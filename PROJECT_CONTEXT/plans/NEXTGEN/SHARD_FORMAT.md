# NEXTGEN shard format v1 (shared contract between acquisition, labeler, trainer)

Root on iLab: `$NG=/freespace/local/$USER/ng` (node-local, no backup; re-creatable from manifests) with a copy of manifests in `/common/users/$USER/ng/manifests`.

## Images (written by acquisition)
- `$NG/images/shard-%06d.tar`, 1,000 photos per shard, WebDataset layout (members grouped by key, key = `<source>_<original id>`, characters `[A-Za-z0-9_-]` only).
  - `<key>.jpg`: RGB, original pixels if the long side ≤ 1024, else resized (area) so the long side = 1024; never cropped. Quality 95 if re-encoded. (v1.1, 2026-12-28: 1024 instead of 1600, for storage.)
  - `<key>.json`: `{"key", "source", "licence", "url", "w0", "h0", "w", "h", "exif": {"focal_mm", "focal35_mm", "make", "model"} or null, "fov_x_exif": degrees or null, "phash": 16-hex, "split": "train"|"dev_holdout"}`. `fov_x_exif` only when the photo is uncropped by the rules of `acquire.py` (focal35 present, aspect ratio of a known sensor format, no crop evidence); it refers to the stored (resized) photo, whose FOV equals the original's.
- `$NG/manifests/images.jsonl`: one line per photo (the json above plus `shard`), sha256 of every shard in `images.sha256`.

## Teacher labels (v1.2, 2026-12-28; written by `label.py`, one teacher and one camera mode per process; read and write with `research_autonomy/code/nextgen/shards.py`)
- `$NG/labels/<teacher>_<cam>/shard-%06d.tar`, same shard numbering and keys as the images; only photos with a usable map have a member. `cam` ∈ {`U`, `K`}; K uses `fov_x_exif` (photos without it are skipped in K mode and counted). K camera = `fov_x_exif` over the stored width, square pixels, principal point at the centre.
  - `<key>.npz` (deflate-compressed, fixed member times; `shards.decode_label` checks every field):
    - `logd` float16 HxW = natural log of metric axial depth (metres); HxW has long side 512 and the photo's aspect (`shards.label_size`, rounded half up; photos smaller than 512 are enlarged). Bilinear on log depth with invalid pixels excluded (normalised convolution; triangle kernel widened to the scale when shrinking, as PIL). **`logd` = 0 wherever `valid` = 0.**
    - `valid` uint8 HxW, 1 = usable. Before resizing: finite, > 0, and the model's own mask where it has one (MoGe-like mask output > .5); for a model without a mask: finite, > 0 and < 1000 m. Resized by nearest (the source pixel under the output pixel's centre). Invalid includes sky and anything the model itself rejects.
    - `own_mask` uint8 0-d (v1.2): 1 if the model's own mask defined `valid`, 0 if the < 1000 m rule did.
    - `fov_x` float32 0-d, degrees (predicted in U, given in K); `teacher`, `cam` 0-d str; `tokens` int32 0-d (MoGe family: base ViT tokens; UniDepthV2/UniK3D: resolution level; Depth Pro 2: 0 = fixed resolution; −1 unknown); `w`, `h` int32 0-d of the photo the model saw (the stored photo).
- `$NG/labels/<teacher>_<cam>/done.jsonl`: one line per finished shard with counts (photos, tried, labelled, failed, skipped_no_exif, own_mask), seconds, s/photo (mean, median), peak GPU memory, GPU name, code digest (sha256 of label.py + models.py + shards.py), weights sha256, image and label shard sha256, `dtype` (fp32 default, bf16 for parity checks), `tokens_arg`, `smoke_fov` (smoke runs only). A shard is done only when its line exists and `complete` is true (`--limit` runs are partial); reruns skip done shards. `tokens_arg`, `dtype` and `smoke_fov` cannot change within one directory.
- `$NG/labels/<teacher>_<cam>/failures.jsonl`: one line per photo without a usable map (shard, key, reason, run); it counts with the done line of the same run. A shard with > 5% failed photos (and ≥ 3) stops the run and is not marked done.
- Teacher names = `models.py` load names (`moge2`, `metricanything_pointmap`, `foundationgeo`, `unik3d`, `unidepth_v2`, `depthpro2_h` only with the owner's yes, `moge2_vitb`, `moge2_vits`).

## Rules
- No photo of any evaluation set enters `images/`. Acquisition checks phash distance ≥ 10 bits against EXPOSED evaluation photos only (seven benchmarks, Gate-1 sets) and drops matches, logging counts. Fresh test sets are protected by name, keyword and GPS exclusion only (hashing them would itself be a look).
- Paths in the repo are written with `$USER`; the cluster login name never appears in committed files (`PROJECT_CONTEXT/RULES.md` §11).
