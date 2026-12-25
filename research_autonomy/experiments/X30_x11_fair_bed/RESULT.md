# X30 RESULT: Design A ("real levels") with groups of 32 on a fair bed FAILS. Coupling FAILS with it. The planted control passed at both points.

**Date:** 2026-12-24/25.

**Rules:** `RULES.md` (commit cecca0f, sha256 4b3d4802…f6; sections 8 and 9 hold the review changes, all made before any gate number was read) and `x30.py` (sha256 b2708585…6da). Approved in advance by the team lead.

**Run:** one stage-0 ladder and one main stage, on two iLab lab desktops with an RTX 4060 each (`python`, `perl`), outside Slurm, under `nice`. Both were checked idle with `nvidia-smi` and `who` before each launch.

**Blind recount:** see section 7.

**Exposure:** Fashion-MNIST dev-A only. The test images were never opened. No depth model is involved.

## 1. Registered verdict

| Mark | Word |
|---|---|
| Void gate | **fair at groups of 32.** Groups of 16 were void: the 98-wide copy alone reached .904. The 49-wide copy alone peaks at .8948, 1.35 points under the target, over 23 runs with every guard met. |
| **Mark 1, the design** (dead if the best e* < .11 at both points) | **FAILS.** Best paired e* is .000 at 20% and .030 at 50%. Both are exact. |
| **Mark 2, coupling** | **FAILS** (it follows from Mark 1). At both points coupling beat random by less than the resolution, so it was not readable on its own. |

**The words fixed by RULES section 9:** "Kills Design A with groups of 32 on Fashion-MNIST (this build: planted credit κ = .39 < .5). Groups of 4 on a bed where the quarter-width copy falls short stay untested."

- The judge printed "groups of 16" in that sentence, because the text was hard-coded. The run used G = 32, and the verdict line says so. This page states it correctly.
- The FAILS excludes the following, judged at the noise of each point:
  - at 20%, e ≥ about .13 (duplicate sd .013);
  - at 50%, e ≥ about .2 (duplicate sd .080).

## 2. Controls (all registered)

| Control | Result |
|---|---|
| Self-checks at full width (R P = I, adjoint, copy logits, τ on a copy, similar groups find a copy, ordinary step bit for bit, restore) | pass, in every job |
| **PC1:** planted copy (49-wide net, each unit copied 32 times); the larger of e*(coupling) and e*(similar) ≥ .22 at both points | **pass:** .425 (20%) and .394 (50%). κ = .39. |
| **PC2:** planted coupling ≥ 1.1 × random | **pass:** .327 against .038; .364 against .051 |
| **Rate-0 check:** the move-0 arms equal the reference exactly (common random numbers) | **pass**, 20 of 20 arms |
| **Noise gate per point:** sd of 6 paired duplicates | 20%: .013; 50%: .080. **A FAILS is readable** (≤ .11). A WORKS would not have been at 50% (> .075). |
| **Bias test:** median paired duplicate e | −.002 and .017: **pass** (≤ .05) |
| Zero points (unpaired e of the move-0 arm, per seed) | 20%: −.005 to .040; 50%: −.059 to .088. The paired reading removed these. |

## 3. What was measured (probe loss decided every point, as foreseen; dev-A loss turns up within 0 to 2,144 steps)

**Best move per grouping, median over seeds, paired e** (real: 6 seeds; planted: 4):

| Bed, point | Coupling | Random | Similar |
|---|---:|---:|---:|
| real, 20% | .000 | .000 | .000 |
| real, 50% | .030 | .001 | .002 |
| planted, 20% | .327 | .038 | .425 |
| planted, 50% | .364 | .051 | .394 |

- **Real-net best cell at 50%:** coupling at move 6.25e-5. Its seeds give .001, .094, .000, .047, .014 and .065.

## 4. Described afterwards, not registered

- **On the real net, narrow steps are worth nothing at every move.**
  - At the smallest move (1/16 of an ordinary step), the join kept the narrow move in a median of 8 to 48 of 166 cycles, with no gain.
  - At larger moves it kept almost none: 0 or 1 of 166.
  - This repeats X27 (groups of 4, a void bed): there the move was kept in 0 to 2 of 151 cycles.
- **The machinery works where levels must help.**
  - On the planted copy, similar groups recover the copies 100%, coupling groups 86 to 90% (the misses are dead copies).
  - At the matched move (2.5e-4) they keep about 65 of 166 moves and reach e* .33 to .43. At 1e-3 they keep none.
  - The narrow step is worth about .4 of an ordinary step there, not about 1. That is the build's credit factor κ.
- **The narrow copy alone reaches .895;** the cycles do not help the big net beyond it. Together with X27, this supports later_levels section 9's "weakest point": moving merged units together is a direction Adam already settles, and what the coarse level cannot see is what training still needs.

## 5. Limits

- **One bed** (Fashion-MNIST, X11's MLP), one coarsening (groups of 32, one level), one build: the α rule, γ = .125, Adam state across levels, and 32 narrow steps per cycle.
- **κ = .39.** The measure gives the planted copy only 39% of a step's worth, so a real e of up to about .11/.39 in "true" units could hide behind the line. The words say "kills this build" for that reason.
- **The yardstick is training (probe) loss,** not LATER's dev-A loss, which turns up almost at once.
- **Untested:**
  - LATER's groups of 4 on a bed where a quarter-width copy clearly falls short (for example a 392-wide big net with a 98-wide copy, or a harder data set);
  - nested levels.

## 6. Run record and GPU hours (wall-clock of each process)

| Job | Host | Minutes |
|---|---|---:|
| Stage 0, groups of 16 | python | 5.3 |
| Stage 0, groups of 32: base (2 parts), extensions (2 parts, perl), 4e-3 and its extensions | python, perl | 18.7 |
| Main, rows_a (seeds 1–3, 201–202): 23:46:37 to 00:02:54, resumed 00:08:29 to 00:13:00 | python | 20.8 |
| Main, rows_b (seeds 4–6, 203–204): 23:46:39 to 00:03:00, resumed 00:08:32 to 00:12:58 | perl | 20.8 |
| **Total** | | **65.6 min = 1.09 GPU h** (cap 1.5) |

**Incidents.** Twice, jobs stopped silently, without an end row and with no error in their NFS logs: two gate jobs at 23:33, and both main jobs at 00:03, about 20 s after new sessions opened on those hosts.
- **Likely cause:** detached jobs lose their NFS (Kerberos) write access when the credentials of their launch session change. Not proven.
- **Recovery:** each was continued by the same command, as RULES section 6 allows. Finished items were skipped, and every save point was re-checked by sha256 (all matched).
- **The final resume** wrote to the desktops' local `/tmp` and copied back.
- The iLab login also lapsed once (about 00:00 to 00:01); the jobs ran on through it.
- Files: `*_start.txt`, `*.log`, `rows_*_resume.log`.

## 7. Blind recount

**PASS.** A fresh agent wrote `recount/recount.py` from RULES.md and X27's RULES.md alone and ran it once (exit 0). Its readings are in `recount/NOTES.md`.

**It agrees with the judge on every mark and control:** void gate fair at G = 32 (G = 16 failed), PC1, PC2, the rate-0 check (20 of 20, largest difference 0.0), the noise gate (.0132 and .0802), the bias test, Mark 1 FAILS and Mark 2 FAILS.

**It agrees on every e* within .0005.**

| Point | Coupling | Random | Similar |
|---|---|---|---|
| real 20% | .0000 | .0000 | .0000 |
| real 50% | .0302 | .0005 | .0020 |
| planted 20% | .3266 | .0380 | .4250 |
| planted 50% | .3643 | .0507 | .3938 |

**Open reading (no effect):**
- If guard G1 is read strictly per column, the run at seed 1 and rate 4e-3 might have needed a 300-epoch extension.
- Its best was .8868. No run reached the .898 bar; the closest was .8948 at 300 epochs.

The recount also names the rung actually used (G = 32) in the verdict words.

## 8. Files

- Rules and plan: `RULES.md`, `PLAN.md`, `power.py`, `power.out.txt`.
- Program: `x30.py`.
- Rows: `gate16.jsonl`, `gate32*.jsonl`, `rows_a.jsonl`, `rows_b.jsonl`.
- Judge output: `judge.out.txt`, `judge.json`.
- Logs and start files.
- The recount, in `recount/`.
