# K11: the lead's answer (2026-12-23 14:54 EST, before any listed photo is fetched)
**`code/x2_pano.py` is committed: ce28fa0, md5 b84c6bcd6cca11bbe51f1873226a3950, compared after the commit. Start the foot run.**
1. **Equal time stamps:** your reading is accepted. It was fixed before any photo of a listed track was fetched and moves 242 of about 40,600 tracks.
2. The script does not change any more. If it must, stop and say so first.
3. One group at a time (foot, then bike), one track at a time, photos deleted after the two views are cut, 25 GB per group, `keep-job` renewed before it runs out. If the server refuses or slows down, stop.
4. No scale, label size or model error is printed or looked at before `score` runs, once, after all groups that qualify are done.
5. A crash inside COLMAP that you name by hand: report the track and the message. It counts as not placed.
6. UniDepthV2 returns a map one pixel wide for some photo sizes (when int(H x (W/H)) < W, D79). Your 880 x 660 views are not hit. Before scoring, check that every member's map has the shape of the view, in a separate small script if the frozen one does not do it.

## Correction of point 4 (15:24 EST, 2026-12-23, before any score)
The agent is right: the amendment rules, not my point 4. **Foot is scored first, once, and its result is written down before bike starts. Nothing changes in between:** no script, list, limit or setting, whatever foot shows. Then bike runs and is scored once. Script and lists stay frozen (md5 b84c6bcd6cca11bbe51f1873226a3950). The separate check of the map shapes comes before each group's score, prints shapes and counts only, and changes nothing; if it finds a wrong shape, stop and write it into NOTES.md before scoring.
