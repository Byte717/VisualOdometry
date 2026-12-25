# Blind recount, last X20 pilot (registration only)

**Word: "X20 ends: gate 4. No verdict on DDAD's laser."** Gate 4 fails on its scene count only.

**1. Choice.** Scenes 000182, 000198, 000171, 000193, 000181, 000191, 000192, 000163; photos 16, 16, 16, 12, 16, 8, 6, 16 = 106. All files agree with the folders, and all could be read.

**2. Gates**
| Gate | Numbers | Result |
|---|---|---|
| 1 | 100% | passes |
| 2 | .030 and .413 degrees; 475 of 553 pairs fitted | passes |
| 3 | 70 of 106 = 66.0%; 8 scenes with 3 | passes |
| 4 | .0014, but only 5 scenes (6 needed) | **fails** |
| 5a | .937, 8 scenes | passes |
| 5b | .789, .945, .955 (upper to lower), 8 scenes each | passes |

In 000193, 000191 and 000192 only 2 photos have both halves: one short each.

**3. Scenes**
| Scene | Value | Slope | Usable | Steady | Scored |
|---|---:|---:|---:|---:|---:|
| 000182 | -.0134 | .801 | 9/16 | .342 | .032 |
| 000198 | -.0197 | .930 | 13/16 | .275 | .051 |
| 000171 | -.0084 | .943 | 15/16 | .139 | .047 |
| 000193 | -.0525 | .883 | 3/12 | .056 | 0 |
| 000181 | .0030 | .958 | 13/16 | .125 | .038 |
| 000191 | -.0119 | .946 | 3/8 | .177 | 0 |
| 000192 | -.0403 | .803 | 6/6 | .216 | .039 |
| 000163 | -.0479 | .961 | 8/16 | .228 | .016 |

Scatter .0203; 95% ends .0126 and .0366 (the wider of chi-square and redrawn scenes).

**4. Notes**
- Error after the freeze: OpenCV stopped on val/003631/CAMERA_05 (000193). I fixed that and measured this photo again; it is still not usable. As first run: gate 1 99.1%, gate 2 .030 and .411, steady share of 000193 .058. All else is the same.
- My readings: each place takes its own farthest accepting neighbour; the edge rule of the old gate 5 also holds for "steady"; "scoring pixels" in the scored share include fifths under 10.
- No second draw and no other readings: no gate is within 5% of its limit.
- I saw no first result.
- Processor time: about .4 hours.
- One line per photo: /freespace/local/$USER/x20_recount2_out/fixed2_photos.jsonl (first run: main_photos.jsonl). Ignore the folder fixed: that rerun still used the old program.
