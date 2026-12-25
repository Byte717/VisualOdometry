# X28 downloads (all on iLab, /common/users/$USER/x28/downloads/; never deleted; listed for the owner)

Source: https://www.campar.in.tum.de/public_datasets/2022_arxiv_jung/_dataset_processed.zip
- Size 170,457,339,555 bytes. Server header: Accept-Ranges bytes; Last-Modified Fri, 09 May 2025 11:45:26 GMT.
- MIT licence, no login, per the lookup answer (ANSWERS.md, Q-X28).
- Fetched with `code/fetch_zip_index.py` (sha256 5d18a838…), which uses HTTP byte ranges and a hard byte cap.

| When (EST) | Approval | What | Bytes | sha256 | Status |
|---|---|---|---|---|---|
| 2026-12-25 00:33 | Team lead, written yes for fetch 1 (cap 50 MB) | `tail.bin`: the last 65,557 bytes of the zip (end-of-central-directory record and zip64 locator) | 65,557 | 784add7e06a7057b8f9c52b693408b142aa75e39b2f6a813498f878163ac1d3d | kept |
| 2026-12-25 00:33 | (same) | Central directory: 434,911 entries, 60,004,968 bytes at offset 170,397,334,489 | 0 | none | **not fetched**: the script stopped at the cap (65,557 + 60,004,968 > 50,000,000) |
| 2026-12-25 00:34 | Team lead, written yes for a 61 MB cap for this one read | `tail.bin` again (65,557 bytes, same sha256), then `central_directory.bin` (434,911 entries) | 60,070,525 | central_directory.bin d2aaa7ce9f47b23ca2f9b667cacb0a3660986cb0df22498fb0d1418ca646f027; members.jsonl (a parsed list, not downloaded) fb190502cba3239d8125d961391f6f90ed6809df3c540196daac39fa93fc0d68 | kept |

| 2026-12-25 00:36 | Team lead, written yes for fetch 2 (cap 400 MB), first member list (polarization view) | the first 101 members of that list, all calibration and intrinsics files (`polarization/intrinsics.txt`, `extrinsics/*`, `tof|l515_depth|d435/intrinsics.txt`); list `fetch2_list.txt` sha256 7863d6fe… | 20,749 | per file in `release/fetched.jsonl` | kept; **stopped by X28**, because the benchmark camera turned out to be the L515 RGB camera, not the polarization camera |
| 2026-12-25 00:38 | (same yes, part (a): intrinsics) | `l515_rgb/intrinsics.txt` of the 29 benchmark recordings (`fetch2b_list.txt`) | 3,393 | per file in `release/fetched.jsonl` | kept |

| 2026-12-25 00:53-01:21 | Team lead, written yes for the swapped fetch 2 (L515 RGB camera; cap 400 MB) | 2,958 members (`fetch2c_list.txt` sha256 e704f7c9…): `l515_rgb/_pose` and `l515_rgb/_gt` for 775 frames; `l515_depth/depth`, `l515_depth/_gt`, `l515_depth/_pose` and `l515_rgb/_instance` for the 352 frames of scene2, scene5 and scene10 | 214,053,976 | per file in `release/fetched.jsonl` | kept |
| 2026-12-25 01:24 | (same yes, calibration) | 24 calibration files the stopped first list had not reached (`l515_depth/intrinsics.txt`, `extrinsics/l515_depth_to_rgb.txt`; `fetch2d_list.txt`) | 3,696 | per file in `release/fetched.jsonl` | kept |

Total downloaded: 274,217,896 bytes (274.2 MB): fetch 1, 60.1 MB; fetch 2, 214.1 MB (cap 400 MB). Everything is on iLab under /common/users/$USER/x28/downloads/ (release/ holds 3,112 members, about 346 MB uncompressed). Nothing has been deleted. The file list was parsed into members.jsonl (names, sizes, offsets). The release files were compared only after RULES_STEP2.md was committed (e5ebacb).
