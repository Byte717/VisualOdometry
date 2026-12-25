# X11 code review: is any arm favoured?

2026-12-23. Independent reviewer; I wrote none of the code. Code digest 60a90a636c7853ca (13 files), SPEC sha256 20523eab145b124b. Made-up images only. I saw no accuracy and no work ratio on Fashion-MNIST.

**The cluster login had expired during the whole review**, so nothing ran there or on a GPU (0 GPU hours). All tests ran on the Mac, on a copy, with small nets and at most 20 seconds each. What this leaves open is listed at the end.

## Verdict

**Parts `shuffled`, `planted`, `gain` and `measure`: no blocking point from my side.** The two rulings the builder asks the lead for (minor 1) come first.
**Part `mechanism` (Stage 1b): not ready, one blocking point.** The code does what the SPEC says, but its random arm does not control for one thing that helps coupling groups without any coupling. It must be cured before the first real run, because that part is looked at once.

## Blocking

**B1. The coupling groups collect the silent units in one group; random groups cannot. That alone can give the word PRESENT.**
`grouping.py` line 68 (`swap`), `rounds.py` line 114, `stage1.py` line 312.

A unit without signal in the draws has q = 0. Raising the q inside groups therefore pushes such units together. The builder saw this at the real width on made-up images: 850 to 1,900 of 6,272 units, nearly all in one or two groups. The other groups then hold more live units each, so fewer live units are split apart. That helps whoever the partners are.

My toy: made-up images, width 64, 25% of the units silenced by hand at the save point, one round. "Same idle" = CP's groups with the live units of every layer shuffled among the live places: random partners, silent units placed as in CP. Difference in retained progress to R1, one-sided 95% limits:

| | CP - R1 | same idle - R1 | CP - same idle |
|---|---|---|---|
| exact steps, H 32, 11 seeds | +0.098 [0.035, 0.161] | **+0.069 [0.030, 0.108]** | +0.029 [-0.004, 0.061] |
| cut steps, H 8, 8 seeds | +0.035 [0.008, 0.061] | -0.003 [-0.017, 0.011] | +0.038 [0.017, 0.059] |

- With exact steps, random partners meet both number limits of PRESENT (0.05, lower limit above 0). About 70% of the lead of CP is not coupling.
- With cut steps at H 8 there is no such effect. So it does not always happen.
- One exact seed is missing (stopped by my time limit). Exact steps at H 8 were not tried. Cut steps at H 32 (3 seeds) were too erratic to read.
- This is a toy with silent units made by hand. How many Fashion-MNIST will have is unknown.

**Repair (report only; no mark, threshold or word changes; needs a dated amendment by the lead before the run).** I tried it in a copy: it runs, and all 640 results of the other arms stay exactly the same.
1. `grouping.py`, new function:
```python
def same_idle(labels, idle, g):
    """Random partners, but as many units without signal in every group as in `labels`: the live units of each layer change places among themselves."""
    out = labels.clone()
    for l, still in enumerate(idle):
        live = torch.nonzero(~still).flatten(); out[l, live] = labels[l, live[torch.randperm(len(live), generator=g).to(live.device)]]
    return out
```
2. `rounds.py`: `MATCHED_DRAWS = 2`. At the end of line 114 add
```python
idle = (c.q.sum(1) == 0).view(L, n); new |= {f'RI.{kind}.{k}': grouping.same_idle(found, idle, rng(self.seed, f'same idle units {p} {kind} {H} {k}')) for k in range(MATCHED_DRAWS)}
```
   In line 116 leave the `RI` arms out of `between`, and replace the total `idle` by the count per group, which SPEC 5.2 asks for: `'idle_per_group': [int((idle & (found == k)).sum()) for k in range(GPUS)]`.
3. `stage1.py` line 312: add `'RI': [f'RI.{kind}.{k}' for k in range(rounds.MATCHED_DRAWS)]` to `arms`. Line 316: print mean e(RI) - e(R1) beside the word, with "no mark; what this explains is not coupling".
4. `stage1_test.py` line 49: add the `RI` arms to the made-up rows.

Cost: 4 more arms beside 10, so about 17 minutes become at most 24 (calculated).
For later: the same question touches the final word "grouping WORKS" (R1, R1b, R2). The lead should decide before the first freeze whether one matched random arm is reported there too.

## Minor

1. **Two rulings are really needed, as the builder says.** The code follows the SPEC in both.
   - *Planted check at 95%:* it sits on its limit at 2% of the budget. My advice is a dated amendment before the run: if the plain size misses, the 4-times size decides. Reason: this is a code check, and Stage 0 check 4 already says "so many draws that their noise is small".
   - *Stage 1c:* leave the rule as it is. It can end the test, but in the honest direction (UNCLEAR).
2. **A later part accepts an earlier part made with other code** (`records.py` line 92; tried: allowed, only written down). `gain` would then use a target from other code, and `mechanism` a judgement of other coupling code. Repair: `needs(self, name, same_code=False)`; if `same_code and old['code'] != self.code`, raise `Refused`. Use `same_code=True` in `stage1.py` lines 172 (`planted`) and 272 (`measure`). Not for `quadratic`, which is already done.
3. **Two jobs of one part at once** give no wrong number, but if neither finishes, the file is refused and must be mended by hand (tried). Repair in `Part.do`: remember the file size after each write, and raise `Refused` before writing if it has changed.
4. **The GPU type is not in the rows,** only in the log. After a resume on another type nobody can tell. Add it to every row.
5. **`beyond_strength` is saved but not printed** (`stage1.py` line 322). Print it beside the clumpiness. In my toy, random partners with the silent units collected already show an extra share of 0.29 to 0.37. So "clumpiness below 1.1", which triggers the sentence "too even", can be missed although the coupling is even.
6. **No permanent test that the arms start and train alike.** It holds today (below), but Stage 2 will change this code. Put my first two tests into `checks.py`.
7. **Wording in `gain`:** "perfect groups save" describes groups that were found, with about 95% of the units right. Say "found groups".

## What I tried in order to break it, and what held

**Same conditions for all arms (my own tests)**
- Start phase: start weights, weights after it, both Adam averages, images and work are bit for bit alike for CP, R1, R2, LY, AN, CP0 and R0 in V1, V2 and V3.
- **CP forced to use R1's own groups trains exactly like R1:** weights after each of 8 rounds with 3 regroupings, leader factors and images are bit for bit equal in V1, V2 and V3. The only differences are the work of coupling and grouping and the bytes of coupling. So nothing hidden helps or hurts CP, and measuring is charged to CP alone.
- Whole runs (V2): CP, R1 and LY walk along the same image order.
- Random groups: always equal sizes. Chance of sharing a group 0.2258 in the same layer (expected 0.2258) and 0.2499 across layers (0.25). Renaming keeps the partition.
- Work formulas read against section 4: exact, cut, pool, leaders and layer groups agree. The leader step costs the same for coupling, random and layer groups.

**Verdicts.** I wrote the SPEC's rules a second time and compared: 20,000 cases of the 1b word, 20,000 of the 1c rule, all 256 ladders, 20,000 works to target. No disagreement. By reading: order of the parts, seeds (1 to 5; 201 to 205; 1 to 3 for 1c), planted runs (91 plus one for the code check), target, budget, second target and fixed sentences are as in section 8.

**Resume and one look**
- Whole chain in a small size, once stopped by its own time limit and once killed hard at random moments: all rows and summaries of the six parts are identical.
- Other code inside a part: refused. A finished part: refused. All 13 files that `stage1.py` loads are in the digest. Real, random and tiny runs have separate folders.

**Test images.** The loader refuses both t10k files. The code names them only in the loader's list and in the check that tries the refusal. `check_files` asks for the two training files only.

**Their own tests, run by me.** Pass: `checks.py` 1, 2, 3, 4, 6, `heads`, `books`; `stage1_test.py` `words`, `records`, `rounds`, `planted`, `check_files`. `quadratic` gives the reported numbers again (1.762 and 4; 37.00 and 86; 87 to 97).

**Hours.** From the builder's measured times: `gain` at most about 0.65 h, `mechanism` 0.3 h (0.4 h with B1), the others together about 0.1 h. That is at most about 1.2 h. With 0.35 h used and 0.07 h for check 8, Stages 0 and 1 stay well below 4 h, and each part fits into one job. I did not time anything myself.

## Not tested by me
- Anything on the cluster, on a GPU, at the real width or on the real files.
- Check 7 (four processes): stopped by my 20 second limit both times; this is not a failure. Check 5 (needs the real width) and `faults.py`: not run.
- The builder's own `stage1_test.py chain`. My small chain covers the same six parts on the final code, but **run it once on the cluster before the real runs**, as the builder says.
- In my small chain the block coupling was dropped, so V1 and V2 got no word in 1b there. Their verdicts are covered only by made-up numbers.
- The Mac stalled at times (starting Python once took 15 seconds). Several of my runs were killed and repeated for that reason.
