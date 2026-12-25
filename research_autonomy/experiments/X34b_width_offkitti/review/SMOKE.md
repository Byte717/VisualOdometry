# X34b smoke runs (before the freeze)

With `--smoke`:
- 3 test photos per set (18 photos);
- a dev pool of one photo per set (from smoke4 on; before that, 4 KITTI photos);
- 4 CORP calibration photos.

Smoke runs are never analysed. Only the gates and the timings are read. The logs (`smoke1.out.txt`, `smoke2.out.txt`, `smoke4.out.txt`) were scrubbed on the cluster; their only "AbsRel" is G2's difference.

| run | Slurm job, card | x34b.py | what happened |
|---|---|---|---|
| smoke1 | 2110043, ilab3 (RTX 4500 Ada), 6.0 min | a7ec35d1… | G0, G1 (75,589,656), G2 (0.0) and G3 (8.9e-5 on 20 values) passed; W-F-mix was built. CORP with the `layerwise` schedule had not finished after more than 5 min on 4 photos (fp64 statistics re-collected 24 times), so the run was stopped and CORP moved to `global`. |
| smoke2 | 2110070, ilab3, 2.3 min | bb8713a8… | Every gate passed. CORP-code (global) took 76 s on 4 photos and removed 75,583,512 parameters (1,537 units per block). The job ran the analysis by mistake (review finding 3); those two files were deleted unread. |
| smoke3 | 2110098 | (old code) | Cancelled before it started. |
| smoke4 | 2110103, rlab3 (RTX A4000), 2.7 min | 1b5c86d5… (the frozen file differs only in two constants; see below) | G2 4.8e-7 (limit 1e-4 on this card), G3 8.9e-5. Pass 1: 18 photos with 3 arms in 51 s. CORP-code 65 s on 4 photos (1,369 tokens per image), success; λ per block printed. W-F-mix was built from 4 whole photos (KITTI, NYUv2, DDAD, DIODE). Pass 2: 18 photos with 2 arms in 23 s. done.json was written after each pass; the analysis was skipped. |

**Timing on the A4000:** about 0.5–1.3 s per photo per arm. ETH3D's whole photos (6048×4032) are the slow ones. The full sample needs about 41 min for pass 1 and about 15 min more for pass 2; the RTX 4500 Ada is about 2× faster.

**GPU time of the smoke runs:** 11.0 min.

**The frozen file against smoke4:** x34b.py differs from smoke4's 1b5c86d5… only in two constants, set after the lead's cap decision: `DESC_START_MAX` 30 → 50 min and the default hard stop 43 → 60 min. job_b.sbatch sets the limit to 65 min and the hard stop to 60.
