# X34c smoke run (before the freeze)

**smoke1:** Slurm 2112064, rlab3, NVIDIA RTX A4000 (14.6 GiB), 3:37 elapsed, exit 0. It ran the code as listed in `code/frozen.sha256` at the time (x34c.py b33c5f1a…), and `sha256sum -c` passed. The full log is `smoke1.out.txt`, scrubbed.

It printed no loss, probe value, gate outcome or metric. Its records went to /dev/null, and the smoke is never analysed.

## Gates (all pass)
| gate | measured | limit |
|---|---|---|
| G0, G0d | frozen files, 48-photo pool with no DIODE photo and no test place | |
| G1 | 75,589,656 entries zeroed | 75,589,656 |
| G2 | 24 values against X34b's records, max \|Δ AbsRel\| 0.0 | 1e-4 |
| G1k | max relative difference: K 4.1e-7, U 0 | 1e-4 |
| G1b | F 0, W-F 0 | 1e-5 |
| G4 (after W-F's 20 steps) | 75,589,656 removed entries, all 0; residual frozen and zero; export difference 0 | 1e-5 |

- **Gradients at step 1:** all 240 small tensors have a nonzero gradient, in both F and W-F. No residual factor has a gradient.
- **G2 is 0.0** because the run used the same card as X34b's main run (RTX A4000), with the same frames and code.

## Timings (RTX A4000) and projection for the main run
- **Setup:** loading and G1, G2 and the pool took about 24 s from the job's start. The teacher targets for 20 + 96 inputs took 76 s.
- **Training:**
  - F's 50 steps plus one probe took 39 s, so one probe is about 14 s;
  - W-F's 20 steps took 10 s, about 0.50 s a step;
  - peak memory 10.30 GiB.
  - The photo sizes run up to 1,216 × 1,936 (DDAD).
- **Pass 1:** 18 photos × 2 arms took 25 s, about 1.4 s a photo. These were the first photos of each set, including ETH3D's large ones. X34b's pass 1 ran at about 0.58 s per photo-arm, which gives about 1.2 s.
- **Main projection:**

  | part | time |
  |---|---|
  | setup | 2 min |
  | F | 1 min |
  | W-F, 1,300 steps plus 3 probes | 11.5 min |
  | G4 and export | 0.5 min |
  | pass 1, 1,100 photos | 21–26 min |
  | **total** | **36–41 min** |

**smoke2, on the frozen code:** Slurm 2112108, rlab3, RTX A4000, 3:36 elapsed, exit 0. It ran the code after the review's fixes (x34c.py d21ee40c…, analyze_c.py 5df64d85…), with `sha256sum -c` passing. The log is `smoke2.out.txt`, scrubbed.
- **Gates and timings:** every gate and every timing equal smoke1's. Compute capability (8, 6) passes G0c.
- **The time guard ran:** F step 0.50 s, probe 14.3 s.

**Launch rule (RULES §6), applied to the main run:**

| part | time |
|---|---|
| elapsed when the guard runs | 2.7 min |
| W-F training: 1,300 × 0.50 s + 3 probes | 11.6 min |
| half of pass 1: 550 photos × 2.8 × 0.50 s | 12.8 min |
| **end of training plus half of pass 1** | **27.1 min** |

That is 17.9 min inside the 45-min hard stop, more than the rule's 10 min, so the run is launched.

## Budget (the lead's cap: 1.0 GPU h for X34c)
- **Used:** 3.6 min (smoke1) + 3.6 min (smoke2) = 7.2 min.
- **Main run:** Slurm limit 48 min, program hard stop 45 min from the job's start. The worst case is 55.2 min in all.
- These are recorded in `RUN_LOG.md`.
