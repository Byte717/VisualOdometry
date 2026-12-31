# NEXTGEN acquisition: unlabelled RGB photos for pseudo-labelling (X38) and EXIF focal (X39)

Engineer Y4, 2026-12-28. Code: `acquire.py`, `acquire_job.sh`, `test_acquire.py` (this folder).

**Evidence base.** Every source fact below was checked on 2026-12-28 from the Mac. The checks used listing, HEAD and byte-range requests, about 6 MB in total.
- No image was downloaded or decoded.
- To see whether files carry EXIF, I read the first 4 to 16 KB of 15 image files on the servers. I parsed only the JPEG header markers and deleted the bytes at once.
- Nothing ran on iLab. "Not measured" means exactly that.

## 0. Changes adopted from the lead (2026-12-28)
1. **Open Images:** at most one photo per photographer (`--max-per-author 1`), stratified indoor / urban / nature / other by human image labels.
2. **YFCC and Commons place filters:**
   - GPS: drop photos within 40 km of Karlsruhe, ETH Zürich, TUM Munich, New York City, Vienna and Oxford.
   - Southampton uses **80 km**. The SYNS sites lie up to about 40 km from the city, so I added a 40 km buffer on top. This is stricter than the lead's 40 km; the lead may revert it.
   - New England TLS plots: **TODO, coordinates not in the repo.** Until they are added, the code drops the whole of Maine and New Hampshire (a box). The lead should read only the coordinate columns of the plot crosswalk CSV and put the two study-area centroids into `GEO_CIRCLES`.
   - Names: drop photos whose title, description, tags or file name mention a dataset or benchmark name, or the place name of an evaluation set (`KEYWORD_RE`). Open Images titles are filtered the same way.
3. **pHash near-copy check runs only against EXPOSED evaluation photos** (seven benchmarks and Gate-1 sets).
   - `dedupe` refuses any path that looks like a fresh or closed set (`FRESH_GUARD`).
   - Fresh sets are protected by name and GPS only.
   - **`SHARD_FORMAT.md` §Rules still says "all of them". The lead should edit it.**
4. **Stored long side is 1024** (`LONG_SIDE`). `SHARD_FORMAT.md` still says 1600.
5. **Stored pixels are upright.**
   - Open Images `Rotation` or EXIF Orientation is applied, and the re-encoded file has no EXIF at all.
   - `fov_x_exif` is computed for the stored upright width. Test: `test_store_applies_exif_orientation_and_fov_uses_upright_width`.
   - The labeler must not apply Orientation; there is none left to apply.

The per-photo JSON has these fields beyond the contract: `group` (photographer), `stratum`, `fov_rule`, `focal35_source`, `author`, `licence_url`, `landing_url`.

## 1. Bottom line
| Source | Photo list without login | Pixels without login | Size of the stored copy | EXIF focal without login | Licence per photo |
|---|---|---|---|---|---|
| Open Images V7, 1.74 M boxable train | yes (GCS CSV) | yes (CVDF S3, HTTPS) | long side ≤ 1024 (CVDF README; 1 header seen: 1024×768) | **no**: copies are stripped (1/1 checked); no EXIF in metadata | CSV `License` (CC BY 2.0 in 3/3 rows seen; "listed as", no warranty) |
| YFCC100M, 99.2 M photos | yes, but see the Webscope caveat in §3 (65.6 GB SQLite on public S3) | yes: S3 copies ≤ 500 px; Flickr `_b` 1024 px while the photo is still online | 500 px (S3) | **no**: S3 copies stripped (7/7); Flickr serves anonymous clients a 1024 px rendition with a stub EXIF (`_o` = `_b`, 4/4); EXIF pack is Webscope-only | `licensename`/`licenseurl` per photo |
| **Wikimedia Commons** (added) | yes (image-table dump, 18.9 GB gz) | yes (standard-width thumbnails) | requested 1280/960 wide, stored at 1024 | **yes**: full EXIF JSON per file in the dump (Make, Model, FocalLength, FocalLengthIn35mmFilm, Orientation, Software, GPS) | API `extmetadata.LicenseShortName` |

**So without a login, only Commons supplies EXIF focal at scale.** For YFCC, `--require-exif` stops with an explanation unless `--exif-tsv` (the Webscope pack) is given.

awscli on iLab: not checked (no login at the time). It is not needed: every bucket answers plain HTTPS GET, and `acquire.py` uses only `urllib`. The awscli equivalents are listed below for reference.

## 2. Open Images V7
**Files**

| File | URL | Size | Content |
|---|---|---:|---|
| Image info | `https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv` | 638,407,721 B | ImageID, Subset, OriginalURL, OriginalLandingURL, License, AuthorProfileURL, Author, Title, OriginalSize, OriginalMD5, Thumbnail300KURL, Rotation |
| Labels | `https://storage.googleapis.com/openimages/v7/oidv7-train-annotations-human-imagelabels.csv` | 2,735,816,020 B | ImageID, Source, LabelName, Confidence |
| Class names | `.../v7/oidv7-class-descriptions.csv` | 501,178 B | 20,931 classes |
| All 9 M rows of image info | `.../2018_04/image_ids_and_rotation.csv` | 3,348,497,077 B | — |
| v6 image info with labels | `.../v6/oidv6-train-images-with-labels-with-rotation.csv` | 2,684,720,962 B | — |

**Pixels**
- `https://open-images-dataset.s3.amazonaws.com/train/<ImageID>.jpg`. Equivalent: `aws s3 --no-sign-request cp s3://open-images-dataset/train/<id>.jpg .`
- Only the boxable 1,743,042 train photos are there. Two non-boxable IDs gave 404.
- Per the CVDF README the copies are "rescaled to have at most 1024 pixels on their longest side": 561 GB for 1.91 M photos, about 0.29 MB each.
- Packs: `s3://open-images-dataset/tar/train_[0-f].tar.gz`, 30–49 GB each, sizes listed.
- Full-resolution originals for all 9 M exist only through `OriginalURL` on Flickr. One of 3 returned 410. Anonymous `_o` requests get a 1024 px rendition, so there is no gain.

**Labels for strata** (human labels, confidence 1). The MIDs are in `OI_GROUPS`.
- indoor: Room, Living room, Kitchen, Bedroom, Bathroom, Interior design, Floor, Ceiling, Couch, Bed, …
- urban: Building, Street, Road, City, House, …
- nature: Landscape, Mountain, Beach, Forest, …
- excluded: Illustration, Drawing, Cartoon, Clip art, Diagram, Document, Font, Graphics, Logo, Map, Painting, Poster, Screenshot, Sketch, Fisheye lens, Panorama, Underwater, Aerial photography, Macro photography.
- Photos with `Rotation` = nan are dropped. The others are rotated by the given counter-clockwise angle. That rotation is **not verified on pixels**: check 20 rotated photos on the first iLab run.

**Not known**
- How many distinct photographers are among the 1.74 M. One per photographer may cap the pool well below 1 M; `stage/openimages/selection.json` will show it.
- The share of indoor photos.

## 3. YFCC100M (Multimedia Commons, AWS Open Data, us-west-2, `--no-sign-request`)
**Bucket**
- Top level: `data/`, `features/`, `subsets/`, `tools/`.
- `tools/etc/yfcc100m_dataset.sql`: **65,644,027,904 B**, an SQLite database.
  - One table, read from its first 64 KB: `yfcc100m_dataset(photoid, uid, unickname, datetaken, dateuploaded, capturedevice, title, description, usertags, machinetags, longitude, latitude, accuracy, pageurl, downloadurl, licensename, licenseurl, serverid, farmid, secret, secretoriginal, ext, marker)`.
  - **No EXIF table and no hash column.**
- `data/images/` holds 99,171,688 images per the bucket documentation.
  - Object name = md5(`downloadurl`) in hex **without zero padding per byte**, at `data/images/<k[:3]>/<k[3:6]>/<k>.jpg`.
  - I verified this on 5 records: HEAD returned 200 for all 5. A unit test pins one of them.
  - Copies are ≤ 500 px ("maximum size … 500 pixels"). The 7 headers seen had no APP1/EXIF.
  - Mean object size 125 KB over 117 listed objects.
- Flickr link rot is real: 1 of 4 recent photos was gone (404), and 1 of 3 Open Images originals gave 410.

**EXIF.** `yfcc100m_exif.bz2` (9 GB), plus autotags and places, lives in `s3://yahoo-webscope/I3set14/`. That bucket needs a Yahoo Webscope account and an AWS identity. The Multimedia Commons page says Webscope "is not currently offering access to the YFCC100M" (date of that notice unknown). No public mirror was found among 19 Hugging Face datasets matching "yfcc". `capturedevice` (make + model) is present, but the focal length is not.

**Sample of the SQL.** 16 random 64 KB pages: 1,603 rows, of which 1,547 were fully parsed. Rows on a page are consecutive photo IDs, so this is a clustered sample.

| Measure | Count | Share |
|---|---:|---:|
| capture device present | 1,399 of 1,603 | 87% |
| BY-NC-SA | 450 | 29.1% |
| BY-NC-ND | 418 | 27.0% |
| BY | 278 | 18.0% |
| BY-NC | 178 | 11.5% |
| BY-SA | 146 | 9.4% |
| BY-ND | 77 | 5.0% |
| **any ND** | | **32%** |
| any NC | | 68% |

Licence percentages are of the 1,547 fully parsed rows.

**The share of YFCC photos with FocalLengthIn35mmFilm, or with FocalLength plus a camera model: not measurable without the Webscope pack.** The SOTA scan's "Depth Pro 2 used ~92 M Flickr photos with EXIF" suggests most have it. That is unverified.

**Caveat for the lead.** The YFCC README says use of "the original media files and associated metadata are subject to the Webscope agreement". We never signed that agreement. The SQL is publicly hosted on AWS Open Data with no account, but downloading and using it may count as accepting terms. **I did not download it, and the code does not fetch it until someone runs `yfcc`.**

## 4. Wikimedia Commons (added: the only no-login EXIF-focal source found)
**Dump**
- `https://dumps.wikimedia.org/commonswiki/latest/commonswiki-latest-image.sql.gz`: 18,921,390,341 B, Last-Modified 2026-12-06.
- `img_metadata` holds the EXIF as JSON, including GPS.
- In the first 1 MB of the dump: 11,778 rows, 10,836 JPEG. Of the JPEGs:

| Field present | Count | Share |
|---|---:|---:|
| camera model | 2,319 | 21% |
| FocalLength + Model | 2,141 | 19.8% |
| FocalLengthIn35mmFilm | 1,139 | 10.5% |
| editing software | 782 | 7% |

These rows are the alphabetical start of the dump (names beginning with "!"), so the shares are **biased; treat them as rough**. The total number of usable photos was not measured.

**Licence and thumbnail.**
- Action API `prop=imageinfo&iiprop=url|size|extmetadata&iiurlwidth=1280|960`, batches of 50, one request at a time, at most 4 requests per second, `maxlag=5`, gzip.
- One test request (10 random files) returned Make, Model, FocalLength, FocalLengthIn35mmFilm, Software and LicenseShortName without a login.

**Wikimedia rules (Robot policy, edited 2026-03-16)**
- Action API, unauthenticated: concurrency 1, fewer than 5 requests per second.
- Media: concurrency ≤ 2 and ≤ 25 Mbit/s in total. The code uses 2 workers and 2.8 MB/s.
- Only standard thumbnail widths are allowed: 20, 40, 60, 120, 250, 330, 500, 960, 1280, 1920, 3840. Others now get HTTP 400 (T414805).
- Identify the client with a User-Agent and honour 429 Retry-After. The code does both.

**Selection filters**
- JPEG, short side ≥ 1000 and long side ≥ 1300 (so a thumbnail, not the original, is always served).
- Sensor aspect.
- The EXIF rules of §6 must pass on the file's own dimensions.
- Name and GPS filters; one photo per uploader.
- Licences: CC0, PD, CC BY*, CC BY-SA*. Anything else ("other") is always dropped.

**Risk:** Commons is landmark-heavy. The name and GPS filters reduce place leakage; they cannot remove it.

## 5. Other sources checked and not used
| Source | Finding | Why not used |
|---|---|---|
| Unsplash Lite | 25k photos with an EXIF focal column; zip of 320,024,071 B, no login | Its terms say downloading means accepting them, and they include an indemnity and a ban on publishing comparisons with other datasets. Owner decision |
| CTU-OU/FlickrExif (HF) | CC BY 4.0, 356,459 rows, focal in mm plus make/model | Page URLs only, no image URL and no per-photo licence |
| Flickr API | — | Needs a key |
| Open Images and YFCC | — | No EXIF reachable (§2, §3) |

## 6. EXIF rule for `fov_x_exif` (`fov_from_exif`, `store_photo`)
Rules are applied in order. The first rule that fails sets `fov_rule`; `ok` means `fov_x_exif` is written.
1. **EXIF present.**
2. **No crop or edit evidence.**
   - Any key containing "crop" with a true value (XMP `HasCrop`, `CropLeft` ≠ 0, …).
   - `Software` matching an editor: Photoshop, Lightroom, GIMP, Snapseed, Picasa, darktable, Capture One, Photos, Photo Viewer, … (`EDIT_SW`).
   - `DigitalZoomRatio` > 1.
3. **A 35 mm-equivalent focal length.**
   - Taken from `FocalLengthIn35mmFilm`.
   - Otherwise from `FocalLength` × 43.27 / sensor diagonal, using a small table (`SENSORS`) of unambiguous body families: Canon full frame and APS-C, Nikon FX and DX, Sony full frame and APS-C, Fujifilm X APS-C, Olympus and Panasonic Micro Four Thirds.
   - The table leaves out APS-H, 5DS, compacts and multi-aspect bodies. Its sizes are maker specifications.
   - Table-based photos must also have the sensor's native aspect.
   - Residual risk: crop modes, for example a full-frame body in DX mode.
4. **14 mm ≤ f35 ≤ 300 mm.** Rejects fisheye, very wide and extreme tele.
5. **The stored aspect matches a sensor format** (3:2, 4:3 or 16:9 within 1%). It must also match the EXIF pixel dimensions (`PixelX/YDimension` or `ImageWidth/Length`), compared long side over short side so that rotation does not matter.
6. **Rotation.** The stored photo is upright (Orientation applied, tag dropped), and `fov_x_exif` is computed with its width w and height h.

**Convention.** CIPA practice, and iPhone EXIF (26 mm for a 4.2 mm lens on a ~7.0 mm-diagonal sensor), use the **diagonal**: f35 = f · 43.27 / d.

The code therefore uses tan(fov_x/2) = 21.63 mm · (w/√(w²+h²)) / f35. For a 3:2 landscape photo this equals the brief's 2·atan(36/(2·f35)).

Error of the width-based formula 2·atan(36/(2·f35)), as a ratio of tan(fov/2) (pinned by `test_35mm_conversion_conventions`):

| Stored aspect | Width-based vs diagonal |
|---|---|
| 3:2 | 0 |
| 4:3 | +4.0% (too wide) |
| 16:9 | −4.5% (too narrow) |
| portrait | use the short side; the diagonal formula does this automatically |

Extra risk for 16:9: if a camera writes the f35 of its full 4:3 sensor in a 16:9 crop mode, the error is up to +8.9%. That is why 16:9 is a lead decision (`--aspects`). Cameras that use a width-based f35 carry ±4% on 4:3 photos; how many do so is unknown.

## 7. Leak protection
**Exposed sets: pHash.**
- `dedupe --eval-lists <dirs or path lists>` hashes every RGB image. Files whose relative path contains depth, mask, normal, conf, … and non-RGB modes are skipped.
- Each image is hashed both as is and mirrored. Hashes are cached in `$NG/manifests/eval_phash/`.
- A staged photo is dropped when its distance to any of them is **≤ 10 of 64 bits**. Exact pHash duplicates inside the pool are dropped too.
- On made-up images: resize (300–1024 px) and JPEG (q50–95) changed at most 2 bits (mean 0.39), while different images were ≥ 22 bits apart (mean 31.2).
- pHash does not catch crops or other views of the same place. That is the residual risk.

**Fresh and closed sets:** names and GPS only (§0).

**Teacher training families.** Open Images and YFCC contain web photos of anything, so report the families apart as planned.

**If an evaluation list is added after sharding:** the newly matching keys go to `manifests/excluded_after_shard.txt`. The trainer must skip them.

## 8. Licences: what to accept (lead decision)
- **Open Images:** CC BY 2.0 as listed. Record author and URL for attribution.
- **YFCC:** six CC 2.0 variants. Commons: BY, BY-SA, CC0, PD.
- **`--licence-policy`:** `all` (default), `no-nd`, `no-nc-nd`, `permissive`. The licence is recorded for every photo whatever the policy.
- **Does ND matter?**
  - CC ND forbids *sharing* adapted material.
  - Downloading, resizing and pseudo-labelling inside a research cluster shares nothing.
  - Whether trained weights are an "adaptation" of a training photo is legally unsettled.
  - The practical risk is publication. ND (and SA) photos, and depth maps made from them, must never appear in figures, released shards or released labels.
  - My recommendation for Path A (research only, release at most CC BY-NC-SA):
    - train on all licences;
    - publish examples only from BY, CC0 and PD photos;
    - filter by `licence` before any release.
  - Path B (permissive release) would use `--licence-policy permissive`.

## 9. Throughput, time and disk (estimates; nothing measured on iLab)
Rates are the code defaults.

| Source | Polite rate | 100k photos | 1M photos | Disk per 100k (stored copies) |
|---|---|---|---|---|
| Open Images (CVDF S3) | 16 workers, ≤ 40 req/s (~12 MB/s) | ~45 min | ~7 h, if the one-per-photographer pool allows | 29 GB, + 3.4 GB metadata |
| YFCC (S3, 500 px) | ≤ 40 req/s (~5 MB/s) | ~45 min, + SQL download 65.6 GB and a scan (~1 CPU-h, est.) | ~7 h | 12.5 GB |
| YFCC (Flickr `_b`, 1024 px) | ≤ 3 req/s, 4 workers | ~9 h | ~4 days | ~35 GB |
| Commons (thumbnails) | 2 concurrent, ≤ 2.8 MB/s | ~4.5 h, + 2,000 API calls (~9 min), + dump 18.9 GB and a scan (1–2 CPU-h, est.) | ~45 h (several reruns) | 30–45 GB |

**Disk**
- Staged copies plus shards double the figure above. `shard --prune-stage` (job: `PRUNE=1`) removes staged JPEGs once they are in a shard.
- `check_disk` refuses to start when less than 30% of the disk would stay free.

**CPU**
- About 15–30 ms per photo for decode, pHash and an occasional re-encode, so about 4–8 CPU-h per 1M (estimate).
- `--cpu-budget-h 20` stops cleanly before iLab's 24 CPU-hour kill. A rerun resumes.

**Expected failures:** dead Flickr links (YFCC `_b`), missing files, and photos below 256 px or wider than 2.5:1. All are logged in `stage/<source>/failures.jsonl`. `--oversample 1.25` compensates.

## 10. Running on iLab (the lead runs it; I ran nothing there)
- **Environment:** `$VO/env`, which needs numpy and Pillow ≥ 9.1.
- **Root:** `$NG=/freespace/local/$USER/ng`. This is node-local, so pick the host the labeler will use.
- **Start detached, with keep-job in the same call:**
  `ilab run ilab3 'keep-job 72; cd /common/users/$USER/vo/code/ra/nextgen && nohup bash acquire_job.sh openimages --n 60000 --seed 0 >/dev/null 2>&1 &'`
- **Chain:** source → `dedupe` (EVAL_LISTS default `$VO/data/moge_eval $VO/data/g1`; **confirm that these paths hold only exposed sets**, and add the DIODE val archive and the DDAD val part) → `shard` (manifests copied to `/common/users/$USER/ng/manifests`).
- **Status:** `$NG/logs/STATUS`.
- **Exit codes:**

| Code | Meaning |
|---:|---|
| 2 | refused or usage error |
| 3 | CPU budget reached; rerun |
| 4 | candidates exhausted; rerun with a larger `--oversample` |

- **Tests (Mac):** `.venv/bin/python research_autonomy/code/nextgen/test_acquire.py`. 14 tests on made-up images pass, also under pytest with `~/.venvs/orin/bin/python -I`.

## 11. Decisions for the lead or owner
1. **YFCC metadata:** use the public SQL despite its Webscope wording, yes or no. Without it, YFCC is out.
2. **YFCC EXIF:** blocked without a Yahoo/Webscope account, so X39 needs another source. My recommendation is **Commons** for EXIF-focal photos.
3. **Licence policy:** `all`, recorded per photo, with publish-only-BY/CC0/PD (recommended), or `no-nd`.
4. **YFCC pixels:** 500 px from S3 (fast, stable), or 1024 px from Flickr (link rot; Flickr's terms for bulk anonymous fetching not checked).
5. **Pilot mix (P3, ~100k):** my suggestion is Open Images 60k (one per photographer, strata 45/25/15/15) + Commons 40k (all with `fov_x_exif`) + YFCC 0–50k, depending on decision 1.
6. **16:9 for `fov_x_exif`:** accept or not.
7. **Southampton radius** (80 km vs 40 km) and the **New England centroids** (TODO).
8. **Edit `SHARD_FORMAT.md`:** long side 1024; pHash against exposed sets only; upright pixels with no EXIF; the extra JSON fields.
9. **Split:** `--dev-frac 0.02` of photographers go to `dev_holdout`, keyed by photographer and independent of the seed. Confirm, or set 0.
