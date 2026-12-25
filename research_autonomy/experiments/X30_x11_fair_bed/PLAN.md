# X30a PLAN: a fair bed for X11's Design A ("real levels"). Design and CPU power check only; nothing has run on a GPU

**2026-12-24, after X27 (D154: VOID; Marks 1 and 2 UNCLEAR).** Asked by the team lead. CPU only, no internet, no new data.
**Power check:** `power.py` reads only X27's `rows.jsonl`. Its output, `power.out.txt`, is the source of every number marked [P].
**What stays fixed:** LATER's marks (dead if e < .11 at 20% and at 50% of ordinary training, median over seeds; coupling dead if e(coupling) < 1.1 × e(random)), X27's definition of e, and X27's code path, with the changes listed below. Every RULES item of X27 not changed below carries over.

## 1. The bed: the same net, data and save points; a narrower copy (groups of 16, 98 wide)

- **Why this bed.**
  - In X27 the 392-wide copy alone reached .906 to .911 against a target of .908, so the bed was void.
  - Fashion-MNIST accuracy hardly grows with width, so the copy must be narrower to clearly fall short.
  - `later_levels.md` section 1 already allows a further level (392 → 98).
  - Everything else is X27's: X11's tuned ordinary training, T_A, W_OR, the save points, the reference curves and their noise. So X27's measured noise transfers directly [P].
  - No new data is needed; Fashion-MNIST is on iLab.
- **Groups of 16** are made by pairing four times (heavy-edge matching, as X27). Narrow rates are per tensor (as X27), and the grid moves down, because X27's best real rate sat at the bottom edge.
  - The grid holds four big-weight moves per step: 1.6e-5, 6.25e-5, 2.5e-4 and 1e-3. 2.5e-4 equals one ordinary step.
- **The join, as later_levels section 3 specifies.** α ∈ {0, 1} is chosen on 512 fresh images (X27 used 128).
  - A cycle then costs 1.849 u, so 300 u buys 162 cycles and 5,184 narrow steps.
  - Break-even in work is e = .106, about LATER's .11 [P].
- **Alternative, not chosen:** a harder data set (CIFAR-10, if it is on iLab; not checked, the login has lapsed). It would need a newly tuned ordinary baseline (target, W_OR) and its own noise data. That costs more and is less certain.

## 2. Void gate with margin (shown first, as its own small job)

- **Stage 0.** The 98-wide net alone (He initialisation, batch 128), 3 seeds × rates 5e-4, 1e-3 and 2e-3, 150 epochs each. Averaged weights with τ of 30, 100 and 300 u, dev-A accuracy scored 200 times, X11's two-in-a-row rule.
- **The bed is fair only if no run and no τ ever reaches T_A − 1 point (.898).** That is a margin of 1 point below the target, on every seed and setting.
- **Ladder, fixed now.** If groups of 16 fail the gate, try groups of 32 (49 wide) with the same gate. If that fails too, stop: Fashion-MNIST cannot host a fair test, and the next step would be a harder data set (new plan).
- **Cost:** about 0.1 GPU h, or 0.2 with the ladder. Nothing else runs if the gate fails.

## 3. Positive control that passes at BOTH points

- **The planted case mirrors the test:** a 98-wide net with each unit copied 16 times, on 4 seeds; groupings and rates as in the real bed.
- **PC1 bar = .22,** the e the test claims it can see; X27's bar of .5 had no basis.
  - X27's planted best cells (12 seed values) have mean .47 and sd .13.
  - In that model, X27's .5 bar with 3 seeds passes at both points with p = .14. That fits what happened: it failed at 20%.
  - The .22 bar passes at both points with p = .995 (3 seeds) and .999 (4 seeds) [P].
- **Risk:** the planted e with copies of 16 is not yet measured. If it falls well below .47, PC1 can still fail. Then Mark 1 reads UNCLEAR, as in X27.
- **PC2** (coupling ≥ 1.1 × random on the planted copy) is kept as in X27.

## 4. Noise model from X27's null seeds, and the seeds needed [P]

- **Where the noise comes from.**
  - X27's null seeds spread .12 (20%) and .21 (50%), so σ = .070 and .123 (range/1.693).
  - The jitter of one probe-loss reading (sd .010 to .014 around the trend) divided by its slope near step 800 (−7e-6 to −8e-5 per step) gives the same size.
  - So **the noise is the jitter of one reading,** turned into steps by a flat curve.
- **Three cuts in noise, none needing more GPU:**
  1. **Window mean.** Read the arm's loss, and the reference, as the mean of 8 scorings over the last 128 steps. On all 12 X27 references this cuts the jitter to ×.27 to ×.45 (estimated, not yet measured on a null).
  2. **More narrow steps per arm.** σ ∝ 1/32C: 5,184 narrow steps instead of 4,832.
  3. **Common random numbers.** The cycle arms' big steps use the reference's own image stream; narrow steps, α and τ draw from a second stream. A rate-0 arm then equals the reference exactly (a code check), and the image order no longer adds noise. No credit is taken for this in the numbers.
- **Mark 1, simulated** (12 cells per point: 3 groupings × 4 rates; best rate by median; 40,000 simulations each):

| Noise | σ at 20% / 50% | Seeds | Power to see e = .22 at one point | False WORKS when e = 0 everywhere |
|---|---|---|---|---|
| X27 as run | .070 / .123 | 3 | .97 | **.71** |
| planned bed, no window | .065 / .114 | 6 | .98 | .21 (ρ 0), .15 (ρ .5) |
| planned bed, no window | .065 / .114 | 10 | .995 | .06 |
| planned bed + window of 8 | .025 / .037 | 3 to 6 | 1.00 | .000 |

- **So power to see .22 was never short; false WORKS was.** X27's noise and its 12 cells per point would have given a WORKS 50 to 71% of the time with no effect at all. The window mean removes that, if its estimated gain holds.
- **Noise gate, so the estimate is not trusted blindly.**
  - In each real seed and point, one duplicate ordinary arm runs with a different image order and is read like a cycle arm (window mean).
  - Its e is pure noise, the same kind as X27's null.
  - If the duplicates' σ exceeds .05, a WORKS is reported as unreadable. A FAILS stays readable, because power is above .97 at every σ above.
- **Seeds: 6 on the real bed, 4 on the planted bed.**
- **Mark 2 cannot be read at e near .22:** a 10% difference (.022) is below the noise even with the window (sd of a difference .015 at 20 seeds) [P]. It becomes readable only if e(coupling) is large (about .4 or more). The plan says so beforehand; Mark 2 will most likely read UNCLEAR unless the effect is large.

## 5. Cost (RTX 4060 desktop or Slurm A4500; X27 timings: 5.9 s per arm, 26 s per reference)

| Stage | Items | GPU h |
|---|---|---|
| 0 void gate (+ ladder) | 9 (+9) runs of the narrow net alone | .09 (.17) |
| real bed | 6 seeds × 2 points × (12 arms + 1 rate-0 check + 1 duplicate), 12 references, 12 couplings | .42 |
| planted bed | 4 seeds × 2 points × 12 arms, 8 references | .25 |
| self-checks, data, save points | | .05 |
| **Total** | | **.81 (.89 with the ladder)**, within the 1.5 cap |

**Order:** stage 0 alone first. If it passes, one job runs the real bed, then the planted bed. Rules are frozen, reviewed twice, and committed before stage 0. A blind recount follows, as in X27.

## 6. Odds and what each outcome would mean (judgement)

- **Gate passes with groups of 16:** about 3 in 5. With groups of 32: about 4 in 5.
- **Mark 1 WORKS:** about 1 in 8. On the real net X27 kept the narrow move in only 0 to 2 of 151 cycles, so coarser groups are unlikely to do better.
- **PC1 passes at both points:** about 3 in 4.
- **The most likely outcome is a clean FAILS** with a passing control. That would be the first readable kill of real levels on a bed where the narrow copy alone falls short: a fair test of the owner's idea, either way.

**Not done here:** no GPU, no RULES yet, no data check on iLab (the login has lapsed). The next step is RULES and two reviews, then stage 0, all after the team lead's yes.
