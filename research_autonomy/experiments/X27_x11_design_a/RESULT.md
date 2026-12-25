# X27 RESULT: kill test of X11's Design A, "real levels". VOID: the narrow net alone reaches the target. Design and coupling UNCLEAR.

**Date:** 2026-12-24.
**Rules:** `RULES.md`, commit 6b25963, sha256 df5160eb64eac344c5a22c243ab00e944e45a157fbb6c891f422c0e586b880ae. Reviewed twice before any GPU job.
**Program:** `x27.py`, sha256 d38c809b…e72df.
**Run:** one run, no repeat.
- Host `python.cs.rutgers.edu`, an iLab lab desktop with an NVIDIA RTX 4060, outside Slurm, as the team lead allowed; under `nice -n 10` with `timeout 58m`.
- Checked idle at launch: GPU 15 MiB and 0%, no compute process, load 0.00.
- Started 21:57:29 EST, end row 22:20:26 EST, so **0.38 GPU h** (wall-clock).
- Self-checks passed: R P = I exact; adjoint 7.6e-12; copy logits 7.4e-7; τ on a copy 4.9e-7; ordinary step and restore bit for bit.
- Rows complete: 9 void, 12 save, 12 reference, 36 groups, 114 arms, an end row. No Traceback in `run.log`.

**Exposure:** Fashion-MNIST dev-A only. The test images and dev-B were never opened. No depth model is involved.
**Blind recount: PASS.** A fresh agent wrote its own program from RULES.md alone (`recount/`, run once). It opened only RULES.md and rows.jsonl. It agrees on every mark and control, and on every e* within .0005 (the bar was .005).

## 1. Registered verdict (RULES section 5)

| Mark | Word | Why |
|---|---|---|
| **Void check** | **VOID** | The 392-wide net alone, rate 5e-4, reaches T_A = .908 on 2 of 3 seeds, with averaged weights at τ = 30 and at τ = 100. Best dev-A accuracy of each run: .906 to .911. |
| **Mark 1, the design** (e* ≥ .11 at a point; dead if below at both) | **UNCLEAR** | The positive control PC1 fails at the 20% point: on the planted copy the best e* is .406, against a bar of .5. At 50% it passes with .506. By RULES, a failed PC1 makes Mark 1 unclear, whatever the real bed shows. |
| **Mark 2, the owner's coupling** (e(coupling) ≥ 1.1 e(random)) | **UNCLEAR** | It follows Mark 1. PC2 passed at both points. |
| e* ≥ .26 (seconds on one GPU, reported only) | no, at both points | |

**In plain words:** on this bed a 392-wide net trained alone already reaches ordinary training's target. So "train a narrow copy, then pass its moves up" cannot be judged here, as LATER foresaw ("the bed is void"). The test's own check that it could see a saving passed at only one of its two points.

## 2. What was measured (the registered numbers)

**Yardstick: probe loss at all four points.** dev-A loss turns up (overfitting) within 64 to 1,392 ordinary steps of every save point. So it was unreadable everywhere: the e = .26 position needs the curve to keep falling to step 2,060 on the real bed, and to step 3,220 on the planted bed. Probe loss (training loss on 8,192 fixed training images) keeps falling to the end of the window: its lowest point lies at steps 5,008 to 6,000. This is the fallback that RULES section 3 registered. It is not LATER's dev-A loss.

**e*: best narrow rate per grouping, median of 3 seeds, probe loss. All values exact (none censored).**

| Bed, point | Coupling | Random | Similar | Best rate |
|---|---:|---:|---:|---|
| real, 20% | .012 | −.010 | −.007 | 2.5e-4, the bottom edge of the grid |
| real, 50% | .102 | −.031 | .103 | 2.5e-4, the bottom edge |
| planted, 20% | .406 | .009 | .404 | 1e-3 |
| planted, 50% | .506 | .051 | .487 | 1e-3 (random: 2.5e-4) |

Best cells on the real bed, per seed:
- **20%, coupling:** −.007, .045 and .013.
- **50%, similar:** .103, .113 and .063.

**Null control (narrow rate 0), real bed.** It passes: the median is −.029 at 20% and −.031 at 50%, against a tolerance of ±.05.
- **Its seeds:** at 20% −.029, .045 and −.074 (spread .12); at 50% .103, −.105 and −.031 (spread .21).
- **So one seed's e is noisy by about ±.1 here.** That is as large as the .11 line. The best real cell minus the same seed's null e is .022 at 20% and .095 at 50%.

**Controls on the planted copy.**
- **PC1** passes at 50% (.506) and fails at 20% (.406 below .5).
- **PC2** passes at both points: coupling .406 against random .009, and .506 against .051.

## 3. Described afterwards, not registered

- **The narrow move was almost never kept on the real net.** α = 1 (the join lowers the loss on 128 fresh images) happened in a median of 0 to 2 of 151 cycles in every real arm, and in at most 20 cycles in any one arm. On the planted copy the coupling and similar groups kept it in 112 to 121 cycles at rate 2.5e-4, and in 61 to 74 cycles at 1e-3. Random groups kept it in 0 or 1.
  - So on the real net the cycles were almost all ordinary steps with skipped images. That fits e* close to 0 and the null arm.
- **The machinery works where levels must help.**
  - On the planted copy, coupling groups recovered 91 to 93% of the planted groups; dead copies are the misses. Similar groups recovered 100%.
  - The same arms gained clearly over random groups.
  - But a narrow step there was worth about .4 to .5 of an ordinary step, not about 1.
- **The real-bed numbers lie below the kill line,** e* ≤ .103 at both points. Had PC1 also passed at the 20% point, Mark 1 would have read **FAILS** (the void verdict stands on its own beside the marks). They are given here as facts, not as a mark.
  - Two things weaken that reading. The best rate lies at the bottom edge of the grid at both points. And the yardstick's per-seed noise (±.1) is as large as the line.
- **dev-A accuracy after the arms (real bed)** was .878 to .893. Ordinary training after the same 804 big steps had .881 to .891. No arm reached the target.
- **Grouping cost:** coupling 66.1 u per measurement (4 times the plain size), similar 2.2 u, random 0. None of it is inside the 300 u.

## 4. Limits

- **One bed** (Fashion-MNIST, one MLP), one batch size (128), 3 seeds, 3 narrow rates, one level.
- **The void shows that the bed is too easy for this design:** the narrow net alone reaches the target. It says nothing about a net whose narrow copy falls clearly short.
- **The yardstick is training loss, not dev-A loss,** because dev-A loss overfits almost at once from these save points. Narrow steps that lower training loss need not help dev-A accuracy, so a WORKS would have needed care. That did not arise.
- **The planted control reached only about half of the e it should.** So it is not shown that the measure gives full credit to a true saving. That is why Mark 1 is UNCLEAR, not FAILS.
- **One build of Design A.** Different choices could change e: the α rule (all or nothing), γ = .125, Adam state carried across levels, 32 narrow steps per cycle.

## 5. Consequence

**By LATER and RULES:** on this bed Design A can be neither killed nor passed. The bed is void, and the positive control failed at one of its two points.

**The cheapest next form** would be a bed whose 392-wide copy clearly misses the target, for example a harder data set, or a narrower copy (1,568 to 196). This is not proposed here and needs its own yes.

**What this does not change:** X11's FAILS for grouping-based designs stands (D127, D128). Nothing here concerns the paper or the depth work.

## 6. Files

- `RULES.md`, `x27.py` (committed before the run).
- `rows.jsonl` (sha256 445caad1…6af6, 394 KB): every row of the run.
- `run_start.txt`; `run.log` (the printed rows, no Traceback) stays beside them uncommitted, because the repository ignores `*.log`; `rows.jsonl` holds the same rows.
- `judge.out.txt`, `rows.judge.json`: the judge of `x27.py`, run once.
- `recount/`: the blind recount.
- No weights were kept. The iLab copy is in `/common/users/$USER/vo/results/x27/`, with one probe file `nfs_probe.txt` from the access test, left there; deletions stay with the owner.

## 7. Blind recount

`recount/recount.py` (sha256 47233ebe…4989) was written from RULES.md sections 3 to 5 alone, run once on `rows.jsonl`, with its readings set down in `recount/NOTES.md` before the run.

| | x27.py judge | Recount |
|---|---|---|
| Yardstick, all four points | probe loss | probe loss |
| dev-A cuts | 64 to 1,392 steps | the same |
| real 20%: coupling, random, similar | .012, −.010, −.007 | .0125, −.0098, −.0072 |
| real 50%: coupling, random, similar | .102, −.031, .103 | .1018, −.0314, .1027 |
| planted 20%: coupling, random, similar | .406, .009, .404 | .4060, .0091, .4042 |
| planted 50%: coupling, random, similar | .506, .051, .487 | .5058, .0507, .4866 |
| Null control (median, spread) | −.029 (.12); −.031 (.21) | −.0293 (.1187); −.0314 (.2076) |
| PC1, PC2 | fails at 20%, passes at 50%; passes | the same |
| Void | yes; rate 5e-4 at τ 30 and 100, 2 of 3 | the same (hits at 334.6 to 434.3 u) |
| Mark 1, Mark 2 | UNCLEAR, UNCLEAR | UNCLEAR, UNCLEAR |

**One reading differs, with no effect:** the centred running mean over 5 scorings at the curve's two ends.
- `x27.py` averages the shorter window at the ends; the recount uses only full windows.
- So the probe-loss cut lands at the last scoring (6,000) in three seeds for `x27.py`, and at 5,968, 5,296 and 5,472 in the recount.
- All of these lie far above the readability positions (2,060 and 3,220). No marked arm is censored. No e or mark changes.
