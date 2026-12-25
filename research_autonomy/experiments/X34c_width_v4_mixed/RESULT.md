# X34c result: KILL. Recipe v4 on a mixed pool moves W-F from 1.22× to 1.17× the full model's AbsRel_K off KITTI; "little loss" needs ≤ 1.05

**Verdict (the mark frozen at 99e3b70, before any X34c number):** **KILL.** W-F+v4 / full AbsRel_K is r = **1.173 [1.124, 1.234]**. This is the mean of the six set ratios, with an interval of 10,000 paired place redraws. The lower end, 1.124, is above 1.10. The worst set is ETH3D at 1.290.

**Protocol:**
- six exposed sets other than KITTI, 1,100 whole photos as in X22 (X34b's list and order);
- MoGe-2 ViT-L at 3,600 tokens, fp32 with TF32 off;
- raw metric depth, no alignment; K = true camera given;
- sets equal, and places equal within a set.

**Run:**
- Slurm 2112125 on ilab2 (NVIDIA RTX A4500, 18.3 GiB, compute capability 8.6); 28:48 elapsed, exit 0; all 1,100 photos done.
- `sha256sum -c frozen.sha256` passed: x34c.py d21ee40c…, analyze_c.py 5df64d85….
- records.jsonl sha256 7999cff7…; trained_small_tensors.pt sha256 23753519… (kept on the cluster).

## 1. Gates (all pass)
| gate | measured | limit |
|---|---|---|
| G0, G0c, G0d | frozen files; bf16 card; 48-photo pool with no DIODE photo and no test place | |
| G1 | 75,589,656 entries zeroed | 75,589,656 |
| G2 | max \|Δ AbsRel\| 2.8e-17 (24 values against X34b's records) | 1e-4 |
| G1k | max relative difference: K 4.1e-7, U 0 | 1e-4 |
| G1b | F 0, W-F 0 | 1e-5 |
| **F control** (full model, 50 v4 steps) | probe 0 → **0.000100** | ≤ 1e-3 |
| **W-F+v4's own gate** | probe 0.02098 → **0.01479** after step 50 | ≤ step 0 |
| G4 | 75,589,656 removed entries, all 0; residual frozen and zero; export difference 0 | 1e-5 |
| time guard | projected 18.2 min after 2.0 min | 45 |

- **Training:** 1,300 of 1,300 steps, 481 s (0.36 s a step); none skipped, non-finite or with one head missing; peak memory 10.3 GiB.
- **Probe:** 0.02098 at step 0, 0.01479 at step 50, **0.00578 at the end**.
- **Training loss, last 50 steps:** 0.0048 (K 0.0048, U 0.0048).
- **The full model in this run reproduces X34b's** on all 1,100 photos: max |Δ AbsRel| 4.4e-16 for K and 1.1e-16 for U.

## 2. The mark (K, primary)
Columns: AbsRel_K of full and W-F+v4 (this run, paired); r_s with its interval; the rows beside it (X34b's records, on the same photos).

| set | full | W-F+v4 | r_s | interval | W-F untrained (X34b) | ViT-B (X34b) |
|---|---|---|---|---|---|---|
| NYUv2 | 0.0671 | 0.0755 | 1.124 | [1.077, 1.176] | 0.0796 | 0.0767 |
| ETH3D | 0.1051 | 0.1356 | **1.290** | [1.061, 1.526] | 0.1367 | 0.1520 |
| iBims-1 | 0.0949 | 0.1111 | 1.170 | [1.061, 1.290] | 0.1121 | 0.1088 |
| DDAD | 0.1284 | 0.1554 | **1.210** | [1.164, 1.261] | 0.1831 | 0.1509 |
| HAMMER | 0.2410 | 0.2643 | 1.097 | [1.013, 1.344] | 0.2580 | 0.1733 |
| DIODE | 0.1641 | 0.1885 | 1.149 | [1.045, 1.267] | 0.1935 | 0.2078 |
| **r (mean of r_s)** | | | **1.173** | **[1.124, 1.234]** | | |

- Ratio of the set-equal means: 1.162 [1.107, 1.233].
- Two sets are above 1.20 (ETH3D and DDAD), and the lower end is above 1.10, so the verdict is **KILL**.
- It would fail "little loss" on every one of its three conditions.

## 3. Beside it (description, pre-registered in RULES §4)
| comparison | K (true camera) | U (camera not given) |
|---|---|---|
| untrained W-F / full, both from X34b | 1.224 [1.178, 1.280] | 1.271 [1.194, 1.342] |
| ViT-B / full, both from X34b | 1.149 [1.072, 1.277] | 1.108 [1.021, 1.258] |
| **W-F+v4 / untrained W-F** (across runs, paired by photo) | **0.963 [0.939, 0.988]** | **0.911 [0.878, 0.960]** |
| W-F+v4 / ViT-B (across runs, paired by photo) | 1.060 [0.948, 1.171] | 1.030 [0.913, 1.179] |
| W-F+v4 / full, in-pool datasets (NYUv2, DDAD) | 1.167 [1.134, 1.203] | 1.184 [1.144, 1.227] |
| W-F+v4 / full, the other four sets | 1.177 [1.102, 1.266] | 1.101 [1.032, 1.166] |
| **W-F+v4 / full, all six (U)** | | 1.129 [1.081, 1.175] (the mark's rule would say NOT SHOWN) |

- **U per set (W-F+v4 / full):**

  | NYUv2 | ETH3D | iBims-1 | DDAD | HAMMER | DIODE |
  |---|---|---|---|---|---|
  | 1.217 | 1.363 | 1.038 | 1.151 | 1.021 | 0.983 |

## 4. Recount (blind)
A separate agent wrote its own code (`recount/recount_c.py`, output `recount/recount.out.txt`). It read only RULES.md, sample_b.json, records.jsonl and done.json, none of the job's or analysis code, and no output. It found:
- **Coverage:** 1,100 photos with both arms; none excluded; all values finite.
- **Gates:** F True and W-F+v4 True (from done.json).
- **K:** r = 1.173455 [1.123577, 1.234283] → **KILL**. The six r_s: NYUv2 1.1243, ETH3D 1.2904, iBims-1 1.1702, DDAD 1.2101, HAMMER 1.0968, DIODE 1.1489, with intervals equal to the analysis's to three decimals.
- **U:** r = 1.128660 [1.081221, 1.175007]. The mark's rule would read NOT SHOWN, but U is description only.

It agrees with `analyze_c.py` on every point value, every interval and the verdict.

## 5. Reading (observed, one seed; the reading is post hoc where marked)
- **v4 did no harm and helped a little:**
  - The full model stayed at a probe of 0.000100, a tenth of the limit, on whole photos of three datasets.
  - W-F's probe fell 3.6× over 1,300 steps.
  - On the test, W-F+v4 is 0.963× the untrained W-F for K (interval below 1) and 0.911× for U.
- **That is far from enough.** The gap to the full model shrinks from 1.224 to 1.173 for K. That is about a fifth of the excess (0.224 → 0.173), against a "little loss" mark of 1.05.
  - Trained, the pruned ViT-L is still not better than the released ViT-B: 1.060× [0.948, 1.171] for K.
  - ViT-B also has 104.7 M parameters against the pruned model's 228.8 M in the backbone.
- **The repair falls mostly on the pool's datasets** (post hoc: per-set ratios of means across the two runs, no interval).
  - W-F+v4 / untrained W-F for K, in the pool's datasets: NYUv2 0.948, DDAD 0.849.
  - The same ratio elsewhere: ETH3D 0.992, iBims-1 0.991, HAMMER 1.024, DIODE 0.974.
  - The pre-registered in-pool and other-four means of r_s are close now (1.167 and 1.177), but only because DDAD started worst (1.43).
  - **Hypothesis, not tested:** v4 mostly re-fits dataset statistics (norms and biases) to the photos it saw, rather than repairing what the removed heads and units carried.
- **For the paper:** neither a new calibration (X34b's W-F-mix, 1.18×) nor v4 training (1.17×) brings −24.8 % width pruning to "little loss" off KITTI. KITTI's 0.98× (X34) remains a single-set, post-hoc description that does not transfer.

## 6. Compute
- **GPU time:** smoke1 3.6 min + smoke2 3.6 min + main 28.8 min = **36.0 GPU min**, against the lead's cap of 60.
- **Storage kept in the repository:** records, train.jsonl, done.json, logs and the verdict, about 0.8 MB. The trained tensors (1.5 MB) stay on the cluster.

## 7. Limits (as RULES §8)
- One seed.
- Exposed sets.
- The training frame (whole photos) differs from v4's certification frame (750 × 375 cuts). This run's F control covers it.
- 48 pool photos.
- The probe is in the pool.
- The rows beside the result come from X34b's run (cross-run ratios are description). The full model reproduces X34b's to 4e-16.
