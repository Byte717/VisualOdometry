# X11: review of the formulas in the code

2026-12-23. Independent reviewer; I wrote none of the plan or the code. Reviewed: `code/x11/`, MD5 of the `md5sum *.py` list a764ea62f607abd95993524d4fcc9d29 (the builders' final code), against `SPEC.md` (sha256 20523eab145b124b, the approved file).

**Verdict: ready as far as the formulas go. Nothing blocking.** The formulas of sections 3 to 5 are right in the code. The builders' checks have holes, though: 12 of the 16 faults I planted passed every check I ran on them. The code does not have these faults, but a later repair could bring one in unseen.

**Not on the cluster.** The cluster login had run out (only the owner can renew it), so I worked in a private copy on the Mac with tiny 64-bit nets and made-up images. No Fashion-MNIST file was opened and no GPU was used.

## 1. Whole runs against my own reference

My reference is written from the SPEC text: units stay in their first order, a group is a mask, and every gradient is automatic differentiation of the loss as written in 5.4. Adam, leader system, pooling, averages, scoring and the count of work and bytes are my own. It takes from the code under test only the start weights, the features and labels of the images, the numbers behind each seed, the group labels, and the work and bytes charged for coupling and grouping (checked separately in section 3).

18 whole runs, net of 4 x 12 units, budgets of 100 to 1,600 u:

| Runs | Largest relative gap |
|---|---:|
| OR with batch 128, 512, 2,048; LS with 128, 512 and with outer momentum | weights 5e-15 |
| R1 in V1, V2, V3 (H = 2, 8, 32), R2 in V3, R0 | weights 1.2e-14, Adam states 1e-13 |
| CP in V2 and V3, with real coupling and four regroupings | weights 5e-15, Adam states 4e-14 |
| LY in V1, V2, V3 | weights 3e-14, Adam states 3e-13 |

In all 18 runs these also agree:
- the averaged weights (3e-14), the number of updates, the scoring times and every accuracy;
- the counted work (2e-12 u) and the bytes (no gap);
- the leader factors, within the 4 digits the code keeps.

This covers: the exact and the cut step with output weights and correction term, the reuse of the pool, the early and late part, A, b, ridge, clip, pooling and renaming, the pass-down, Adam's averages of units that change group, and the start phase.

## 2. Coupling

| Test | Result |
|---|---|
| q, both halves and the values before max(0, .), built again from per-image gradients for the same draws | block 1e-15, move 2e-15 |
| Their exact values against explicit Gauss-Newton blocks (Jacobian and C) | block 2e-16, move 6e-16 |
| Drawn against explicit, 400 / 1,600 / 6,400 draws (block) | error 0.29 / 0.16 / 0.08 |
| The same, 1,000 / 4,000 / 16,000 draws (move) | error 0.25 / 0.13 / 0.06 |
| Images in both halves | 0 |
| Two classifiers: chances of all label pairs; weighted errors against C | largest gap 2.6 spreads; 0.3% |

The error halves with 4 times more draws and shows no floor, so the draw weight (point R1 of `REVIEW_repair.md`) is right.

**Grouping** (320 made-up units): group sizes are always equal, the shares equal mine, hidden groups were found completely in both cases, and at most 0.006% of the coupling was left to gain by any single swap. The search for eigenvectors agrees with the full solution (1,200 units).

## 3. Work and bytes at the real width (arithmetic)

- Every row of the section 4 table is met within 0.8%, bytes within 0.4%.
- One coupling measurement: I count about 17.4 u (block) and 15.4 u (move); the code charges 17.5 and 15.5. SPEC's "about 19" and "about 16" are rounded up; the code is right.

## 4. Do their checks notice faults?

One change at a time in a copy. I ran checks 1, 2, 3, 6, `heads`, `books`, 4 and `stage1_test.py rounds` where they could matter. I did not run 5, 7 and `chain`. By reading, 7 and `chain` cannot see these faults, because they compare the code with itself, and 5 only counts work.

| Planted fault | Their checks | My reference |
|---|---|---|
| Ridge pulls to 0 instead of 1/G | **not noticed** | noticed |
| Ridge 10 times too large | **not noticed** | noticed |
| b not divided by the pooled weight | **not noticed** | noticed |
| A and b keep the old group names after a regrouping | **not noticed** | noticed |
| Early part is H/2 instead of H/4 | **not noticed** | noticed |
| Adam's averages summed, not averaged, after the start | **not noticed** | noticed |
| Outer momentum in another form than DiLoCo's | **not noticed** | noticed |
| Leader images used again for training | **not noticed** | noticed |
| Cut step: all GPUs train on the images of GPU 0 | **not noticed** | noticed |
| Move measure: chance level left out, or halved (2 faults) | **not noticed** | noticed |
| Swap gain counts inner pairs once | **not noticed** | not tried |
| Clip at 1 instead of 1.25 | noticed | noticed |
| Adam's step count one too low | noticed | noticed |
| Own changes not passed to the next layer | noticed | noticed |
| Wrong weight in the averages | noticed | noticed |

Why the leader faults slip through: check 3 never calls `solve()`, and in `rounds` all four factors sit on the clip (1.25), so the solution itself is not seen.

## Blocking

None.

## Minor

1. **`checks.py`, `check_3`: test the solution.** Put these lines before its last `tell`, and add `leader` to the numbers. I ran exactly these lines in a copy: the right code passes, with 5 factors free and 3 clipped; the first three faults of the table and the clip fault fail (gaps 0.02 to 0.26, limit 1e-10).
   ```python
   R = torch.randn(8, 8, generator=data.rng(12, 'solve'), dtype=DOUBLE); S = R@R.T+torch.eye(8, dtype=DOUBLE); r = S@torch.linspace(-.6, 3., 8, dtype=DOUBLE); Q = leaders.Pool(4, 2); Q.add(S, r, 2048); Q.add(2*S, r, 2048)
   T = 2.75*S/1.75; rho = .05*T.diagonal().mean(); free = torch.linalg.inv(T+rho*torch.eye(8, dtype=DOUBLE))@(r+rho/4); leader = ('leader factors against the formula of 5.6', apart(Q.solve().flatten(), free.clamp(0, 1.25)), 1e-10, 'below')
   ```
2. **Run a whole-run reference after every later repair of the engine.** Cases V2, V3, CP3 and LSouter of `ref_run.py`, and `ref_coup.py literal`, notice all the other faults above except the swap. Both files lie only in my temporary folder (see below); the lead must copy them if he wants them.
3. **The groups do a little more work than needed.** Both places follow the SPEC table and treat CP and random alike, so no mark on grouping is touched. In the race it costs the groups real seconds.
   - Cut step: the pool pass also computes the signal of the lowest layer, which nobody uses (`local.py`, line 25, l = 1): 4.5% of the counted work of cut groups (calc). The builder reports it as 0.07 u per 512 images.
   - Exact step: the signal of the lowest layer is computed for all units, though only the group's own quarter is needed (`net.py`, line 106): about 9% (calc). This one is not in the notes.
   - Changing it means changing the charged table, so it needs a dated note. I would leave it and name it in the report.
4. **Many leader factors sit on the clip** (31% to 100% of them in my tiny runs; at H = 2, 94%). That is the SPEC's rule, not a fault. If the real net does the same, the leader step is close to one fixed factor. Report the share of clipped factors beside `alpha`.

## Not tested by me

- Four processes (`Processes` in `team.py`): read only. I found no fault, but did not run it. NCCL on real GPUs is untested by everybody.
- 32-bit numbers, the real width (apart from arithmetic), anything on a GPU, the real images.
- Verdicts, statistics and records of Stage 1. The planted net only through the two-classifier draw.
- Checks 5 and 7, `chain` and the builders' result files on the cluster: not run or seen by me. Checks 1, 2, 3, 4, 6, `heads`, `books` and `rounds`, `planted`, `words` I ran on the Mac; all pass.
- Shared readings: where SPEC is open I followed the builders' readings, so my reference cannot say whether another reading is better.

**House rules I did not fully keep:** the Mac was at load 27 to 50. At least three runs took 22 to 27 s and at least five hung until they were stopped at 60 s, against the 20 s rule, and for some minutes two of my runs overlapped.

GPU hours used: 0. My scripts (temporary folder, may be cleared): `/private/tmp/claude-501/s/926784174036/scratchpad/x11review/` (`ref_run.py`, `ref_coup.py`, `ref_group.py`, `ref_cost.py`, `mutate.py`).
