# Idea track, batch 5 (X5). Research driver, 2026-12-23

# 1. What C1's verdict will mean, written before I know it

**State of knowledge when this was written:** C1's stop-site errors (a0 .1059, b0 .1036, c0 .1053, b1 .1021, b2 .1020; frozen MoGe-2 .1641) and the winner, (b). No gate-site score, no benchmark score, no audit.

## 1.1 Three things to read, in this order
1. **Outcome** (the registered rule). Take the first line that fits:

| | Outcome | Definition |
|---|---|---|
| C | **Fails on families** | Mark 1 fails: better in fewer than 5 of 6 families |
| D | **Fails on 8%** | Mark 1 holds, mark 2 fails |
| E | **Fails against the constant** | Marks 1 and 2 hold, mark 3 fails |
| B | **Passes, concentrated** | All hold, but the gain is under 8% without KITTI or without HAMMER |
| A | **Passes, broad** | All hold, and ≥ 8% without KITTI and without HAMMER |

2. **Audit pattern on the seven sets.** F = slope of applied on needed correction between set averages. W = the same within sets.

| | Pattern | Cut |
|---|---|---|
| P1 | Both parts | F ≥ .30 and W ≥ .20 |
| P2 | Family averages only | F ≥ .30 and W ≤ .10 |
| P3 | Within families only | F < .30 and W ≥ .20 |
| P4 | Right at home, wrong elsewhere | F < .30 and W ≤ .10, while W on the *gate* sites is ≥ .20 |
| P5 | Nothing learned | F < .30, W ≤ .10, W on gate sites < .20 |

   W between .10 and .20 counts as the *lower* reading until K23 says more. F rests on seven points and MoGe-2's KITTI bias is −.198, so also print F without KITTI. If the two disagree, use the one without KITTI.

3. **Fifth-member line** (printed, never deciding). G5 = gain of ensemble + C1 over the ensemble. **This matters more for mark F than the verdict itself.**

## 1.2 What each outcome teaches, and what runs first

| Outcome | What it teaches | Rise | Fall | First |
|---|---|---|---|---|
| **A broad** | Open data and a small recipe can move size in places never seen | New metres: X3.1, X1.12, X4.1, X2.2. Then X2.8, X3.4 | X2.12, X3.12, X3.13 | **C2** (protocol). Beside it K25, K38 |
| **B concentrated** | One kind of photo was repaired. MoGe-2 is .199 off on KITTI, the ensemble only .045. Repairing KITTI to .075 gives MoGe-2 12% alone and gives the ensemble nothing | X1.11; near-range ideas *if HAMMER* carries the gain | Every outdoor and driving source: X2.2, X3.10, X2.4 | **C2** (protocol), and read it without KITTI too |
| **C families** | The recipe helps some families at the cost of others | X3.4, X1.11 | All prototypes on the same mix, until the cause is known | **K23, part A by family.** Failures in the four families MoGe-2 knows: a floor there, so drop them (X4.1). Failures in new families: check labels first |
| **D not 8%** | Size was learned for the training places and does not travel, as in WildMoGe | X3.2 (midpoint), X3.1, X1.12, X2.2, X1.9 | All ideas that only read the same places better: X2.8, X2.9, X3.3, X3.4, X1.4, X1.14 | **K23 A**, then K24 with the rendered arm. K25 at once, it is free |
| **E constant** | The network learned "everything is a bit farther". Claim 2 (one constant is worth a method) gets stronger | X1.11, X2.13, X3.12, X3.13, X4.4 | X3.1, X4.1, X2.2, X3.2, X3.3 | **K42** (the same control on published models), then K5 |

## 1.3 First job for each pair
C2 stays first after any pass, because the protocol says so. The cell names what comes **right after** it, or first if C1 fails.

| | P1 both | P2 averages only | P3 within only | P4 home only | P5 nothing |
|---|---|---|---|---|---|
| **A** | K38, then X3.1 | K5, then X1.11 | X2.8 (K16) | hardly possible: check the code | same |
| **B** | K38 without KITTI | K5, then X1.11 | X2.8 (K16) | K25, K24 | check the code |
| **C** | K23 A by family | X1.11 | K26, then X3.4 | K23 A, then X4.1 | label check |
| **D** | X3.2: right direction, too small a step | X1.11, then X4.4 | X3.2, then X3.12 | **K24, X3.1** | **stop C1-type training**; X1.9, X4.3 |
| **E** | K42; look at which sets the constant wins | **K42, K5, X1.11** | K42, then X3.12 | K42, K24 | K42; stop C1-type training |

**The fifth-member line overrules the order for mark F:**
- **G5 ≥ 3% and better than adding MoGe-2:** training from MoGe-2 can still pay. Keep the order above.
- **G5 between 0 and 3%:** no change.
- **G5 ≤ 0, or no better than adding MoGe-2:** a better MoGe-2 does not help the ensemble. Then every idea that starts from MoGe-2's weights is halved, X1.9 and X4.3 go to the top, and prototypes print G5 beside P2s.

## 1.4 My chance of mark F for each idea, after each outcome (in %)

| Idea | Now | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|---:|
| X4.3 borrowed focal | 5 | 5 | 5 | 5 | 5 | 5 |
| X3.1 many places | 3 | 4 | 2 | 2 | 3 | 1 |
| X1.12 phone-AR metres | 3 | 4 | 3 | 2 | 3 | 2 |
| X4.1 outsider places | 3 | 4 | 2 | 3 | 2 | 1 |
| X4.4 edge-cut swaps | 2 | 2 | 2 | 2 | 2 | 3 |
| X2.2 street walks | 2 | 3 | 1 | 1 | 3 | 1 |
| X1.9 outside start | 2 | 2 | 2 | 2 | 3 | 2 |
| X1.11 throw-away offsets | 1 | 1 | 2 | 2 | 1 | 3 |
| X2.8 metre loop | 1 | 2 | 1 | <1 | <1 | 1 |
| X3.4 hard photos | 1 | 2 | 1 | 2 | <1 | 1 |
| X3.2 averaged weights | 1 | 1 | 1 | 1 | 2 | <1 |
| X3.12, X3.13 anchors, pairs | 1 | <1 | 1 | 1 | 1 | 2 |

## 1.5 My prediction

| Quantity | My guess | 80% range |
|---|---:|---|
| Outcome | D 35%, B 18%, A 17%, C 15%, E 15% | - |
| So C1 passes | 35% | - |
| Gain on the seven sets | 9% | 0 to 17% |
| MoGe-2 plus the stop-site constant, same sets | 7% | 5 to 9% |
| Gain on KITTI | 40% | 15 to 65% |
| Gain on NYUv2 | −10% | −35 to +5% |
| Gain on HAMMER | 5% | −15 to +25% |
| W on the seven sets | .12 | .00 to .25 |
| W on the gate sites | .35 | .20 to .55 |
| Pattern | P2 40%, P4 25%, P1 20%, P5 10%, P3 5% | - |
| G5, ensemble + C1 | −1% | −6 to +4% |
| Correlation of C1's site errors with the ensemble's | .80 | .65 to .92 |

**Why D first:** stop places come from the same seven families as training, so −37% there says little about other cameras. WildMoGe saw −26% at home and nothing on standard sets. **Why not lower:** the largest benchmark errors are biases in one direction (KITTI −.20, DIODE −.15), and C1's training pushes that way.

**How to score me:** count how many of the nine ranges hold (7 of 9 would be right) and the chance I gave to the true outcome and pattern. If fewer than 5 ranges hold, discount my chances in the queue.
