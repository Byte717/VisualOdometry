# K18, step 0: how many dev photos show a repeat at all?
**GO ON. The share is .344; the stop line is .12.** Step 0 does not stop the test. It says nothing yet about marks 1 to 3.

## What was counted
- 330 dev-half photos, 198 sites, ten families. The judge half stayed closed. No depth, no model.
- Two readers marked every photo with at least 5 repeats on one flat surface: tile or paving, ceiling panel, brick or block. In doubt, mark it. A photo counts if either reader marked it.
- Share: photos equal within a site, sites equal within a family, ten families equal, driving families included.

## Result
| Marks | Photos | Share |
|---|---|---|
| **Either reader (this decides)** | **105** | **.344** |
| Reader 1 alone (report only) | 99 | .323 |
| Reader 2 alone (report only) | 101 | .335 |

| Family | Photos | Sites | Marked by either | Share, either | Reader 1 | Reader 2 |
|---|---|---|---|---|---|---|
| iBims-1 | 50 | 50 | 6 | .120 | .120 | .120 |
| ZEDD | 23 | 23 | 6 | .261 | .217 | .261 |
| NYUv2 | 55 | 55 | 23 | .418 | .400 | .418 |
| DDAD | 50 | 25 | 13 | .260 | .240 | .200 |
| KITTI | 28 | 14 | 14 | .500 | .500 | .500 |
| DIODE | 30 | 10 | 16 | .533 | .500 | .500 |
| RELLIS-3D | 30 | 10 | 0 | 0 | 0 | 0 |
| ETH3D | 20 | 5 | 12 | .600 | .600 | .600 |
| FIORD | 20 | 2 | 15 | .750 | .650 | .750 |
| HAMMER | 24 | 4 | 0 | 0 | 0 | 0 |

## Checks, all passed
- The picture sheets of both readers hold exactly the 330 dev ids, each once. That the readers opened every sheet is their own statement (both report 330 seen).
- Every marked id is in the index; none is double. The marks handed to this step equal the files the readers left on the cluster, kinds included.
- 198 sites, ten families; no site is in both halves; no closed ETH3D scene is among them.
- The share was computed in two ways (means of means, and one weight per photo) with the same result.

## How far the readers agree
Both marked 95 photos, neither marked 225, and 10 were marked by one only. On 2 of the 95 the kind differs (marked * below).

## Not in the amendment, decides nothing
Same marks, stricter counts, to see how much hangs on "in doubt, mark it" (24 doubtful marks of reader 1, 23 of reader 2):

| Count | Photos | Share |
|---|---|---|
| Marked by both | 95 | .313 |
| Marked without doubt by at least one | 81 | .270 |
| Marked without doubt by both | 72 | .246 |

All stay above .12.

## Limits
- **Both readers saw more than the pictures.** Their search in the amendment also printed the marks. Reader 2 says this was before the photos and included the 12% line; reader 1 knew the line but does not say when it was seen. The amendment wanted them to see only pictures. The strictest count above is still twice the line, so I do not think it changes the answer, but it is a departure.
- **A few sites weigh a lot.** FIORD (2 sites) and ETH3D (5 sites) give .135 of the .344. With their marks set to 0 the share would be .209.
- **This is an upper view of mark 1, not mark 1.** The eye does not check the pitch range (.06 to 1.25 m), the plane size or 8 pixels per repeat. Reader 2 thinks three marked DDAD sidewalks have slabs longer than 1.25 m, and the FIORD kitchen ceilings are strips, not square panels.

## Marked photos
r1 = only reader 1, r2 = only reader 2, * = the readers name different kinds (reader 1's is given). Weights, kinds and doubts for each photo are in `step0.json`.

- **iBims-1, tile or paving (5):** `kitchen_01`, `kitchen_02`, `kitchen_03`, `kitchen_07`, `restroom_02`
- **iBims-1, ceiling panel (1):** `lectureroom_06`
- **ZEDD, tile or paving (1):** `val_0040`
- **ZEDD, ceiling panel (1):** `val_0009`
- **ZEDD, brick or block (4):** `val_0035`, `val_0046` r2, `val_0049`, `val_0050`
- **NYUv2, tile or paving (18):** `00432`, `00464`, `00656`, `00667`, `00705`, `00712`, `00723`, `00758`, `00776`, `00799`, `00800`, `00832`, `00868`, `01256`, `01288` r2, `01336`, `01346`, `01440`
- **NYUv2, ceiling panel (3):** `00000`, `00295`, `00632`
- **NYUv2, brick or block (2):** `00520`, `01225`
- **DDAD, tile or paving (10):** `val/001520/CAMERA_06`, `val/001598/CAMERA_06`, `val/001999/CAMERA_05` r1, `val/002798/CAMERA_01` r2, `val/002950/CAMERA_05`, `val/002960/CAMERA_06`, `val/003042/CAMERA_09` r1, `val/003353/CAMERA_09`, `val/003361/CAMERA_06` r1, `val/003682/CAMERA_01`
- **DDAD, brick or block (3):** `val/000639/CAMERA_06`, `val/000642/CAMERA_01`, `val/002718/CAMERA_06`
- **KITTI, tile or paving (11):** `2011_09_26_drive_0002/image_02/0000000006`*, `2011_09_26_drive_0009/image_02/0000000016`, `2011_09_26_drive_0009/image_02/0000000388`, `2011_09_26_drive_0023/image_02/0000000018`, `2011_09_26_drive_0023/image_02/0000000468`, `2011_09_26_drive_0059/image_02/0000000014`, `2011_09_26_drive_0059/image_02/0000000358`, `2011_09_26_drive_0093/image_02/0000000016`, `2011_09_26_drive_0093/image_02/0000000417`, `2011_09_29_drive_0071/image_02/0000000036`, `2011_09_29_drive_0071/image_02/0000000951`
- **KITTI, brick or block (3):** `2011_09_26_drive_0002/image_02/0000000069`, `2011_09_26_drive_0086/image_02/0000000007`, `2011_09_26_drive_0106/image_02/0000000015`
- **DIODE, tile or paving (6):** `val/outdoor/scene_00022/scan_00193/00022_00193_outdoor_000_000`, `val/outdoor/scene_00022/scan_00196/00022_00196_outdoor_000_010`*, `val/outdoor/scene_00022/scan_00196/00022_00196_outdoor_120_000`, `val/outdoor/scene_00022/scan_00197/00022_00197_outdoor_000_000`, `val/outdoor/scene_00022/scan_00197/00022_00197_outdoor_350_020` r1, `val/outdoor/scene_00024/scan_00202/00024_00202_outdoor_170_000`
- **DIODE, brick or block (10):** `val/indoors/scene_00021/scan_00189/00021_00189_indoors_000_000`, `val/indoors/scene_00021/scan_00189/00021_00189_indoors_350_030`, `val/indoors/scene_00021/scan_00190/00021_00190_indoors_300_020`, `val/outdoor/scene_00022/scan_00193/00022_00193_outdoor_140_000`, `val/outdoor/scene_00022/scan_00193/00022_00193_outdoor_350_030`, `val/outdoor/scene_00022/scan_00197/00022_00197_outdoor_220_040` r2, `val/outdoor/scene_00023/scan_00200/00023_00200_outdoor_000_010`, `val/outdoor/scene_00023/scan_00200/00023_00200_outdoor_350_030`, `val/outdoor/scene_00024/scan_00202/00024_00202_outdoor_000_030`, `val/outdoor/scene_00024/scan_00202/00024_00202_outdoor_340_030`
- **ETH3D, tile or paving (8):** `relief/DSC_0427`, `relief/DSC_0437`, `relief/DSC_0447`, `relief/DSC_0457`, `relief_2/DSC_0458`, `relief_2/DSC_0468`, `relief_2/DSC_0478`, `relief_2/DSC_0489`
- **ETH3D, ceiling panel (4):** `kicker/DSC_6487`, `kicker/DSC_6499`, `kicker/DSC_6510`, `kicker/DSC_6520`
- **FIORD, tile or paving (10):** `Hall_In_00`, `Hall_In_02`, `Hall_In_04`, `Hall_In_07`, `Hall_In_09`, `Hall_In_11`, `Hall_In_13`, `Hall_In_17`, `Hall_In_19`, `Hall_In_21`
- **FIORD, ceiling panel (5):** `Kitchen_In_00`, `Kitchen_In_05` r2, `Kitchen_In_08`, `Kitchen_In_13`, `Kitchen_In_20` r2

## Files
- `step0.json`: ids, weights, shares, verdict.
- Script and input: cluster, `/common/users/$USER/vo/results/x2/K18/` (`step0.py`, md5 471644af2ea07333a7819291c26823c9; `task.txt`). Run on ilab2, CPU, 2026-12-23.
