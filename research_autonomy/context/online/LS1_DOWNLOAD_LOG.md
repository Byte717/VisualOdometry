# Download log for LS1 (DIODE val archive)

One download, approved by the team lead on 2026-12-25 for LS1 Appendix C (hard cap 3.0 GB). Fetched on ilab3 with `curl --max-filesize 3000000000`.

| Field | Value |
|---|---|
| Source | http://diode-dataset.s3.amazonaws.com/val.tar.gz (the makers' link on diode-dataset.org and in diode-devkit README) |
| Licence | MIT. diode-dataset.org: "The DIODE dataset and the code is released using the MIT license." No click-through, form or terms page. |
| Date | 2026-12-25, about 01:00 EST |
| Expected size | 2,774,625,282 bytes (HTTP Content-Length; the page says 2.6 GB) |
| Actual size | 2,774,625,282 bytes |
| MD5 | 5c895d09201b88973c8fe4552a67dd85, equal to the devkit README's value |
| sha256 | 8e847e0923c57c221533c0040a49fc37a547af08f0a78ab235fdbf91dc362374 |
| Destination | ilab3 `/freespace/local/$USER/diode_val/val.tar.gz` (local disk of ilab3, outside the repo) |
| Extracted | Only `val/indoors/**/*_depth.npy` and `*_depth_mask.npy`: 325 + 325 files, 882 MB, in the same folder |
| Purpose | LS1 Appendix C: the valid-pixel masks the UniK3D-style ρA is scored on |
| Retention | **Kept** (archive and extracted indoor files) at the team lead's request, for a possible X31 follow-up (DIODE axis or ray). Nothing was deleted. |
| Download total for this work | 2.77 GB (this file only) |
