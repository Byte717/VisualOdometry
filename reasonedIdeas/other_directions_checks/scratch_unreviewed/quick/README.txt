Quick looks by the evaluation-science strategist, 2026-12-24. Read-only on research_autonomy/results/dimed_errors/errors_44runs.npz (sha256 starts 3a4c1fb5 per its README). One agent, not reviewed, not recounted. Python: ~/.venvs/orin (shared globalEnv absent on this Mac).
corr.py -> corr_out.txt      correlation of per-photo errors by index gap (NYUv2, DDAD, KITTI)
ceiling.py -> ceiling_out.txt  place-level SD of each run's per-place mean error vs the paper's S column
offsets.py -> offsets_out.txt  set-level signed mean of all known-camera and unknown-camera runs
kdate.py -> kdate_out.txt      KITTI errors by calibration date (21 of 28 drives are 2011_09_26)
hetero.py -> hetero_out.txt    across-set SD of signed gap vs |e| gap for 28 model pairs
