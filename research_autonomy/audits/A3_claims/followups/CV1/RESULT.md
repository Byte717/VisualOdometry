# A3-CV1 result: every model as the baseline

**Class: NARROW.** Of the eight models of X15 used as baselines (camera unknown, cut photos, seven sets), **MoGe-2 is the only one over which a baseline-only constant absorbs any shown lead**: 1 of its 4. Over the five other baselines that have shown leads (25 leads in all), none is absorbed. Only the two MoGe models are clearly helped by a constant of their own. For most other models it makes things worse. The absorption controls hold live (true 1.00, false 0.00), and the class survives every border flip. Status: [E], post hoc, one seed. The D163 rule applies before any front-matter use.

- Rules and program frozen in commit 0658bdc (one review with 9 points; the filed power plant was replaced with the team lead's two answers, and the margin of 6.85 is half of X15's 13.7%). Run once: `run.out.txt` (exit 0, 98 s CPU). Blind recount from the rules alone: `recount/r.py`, `recount/out.txt`. It agrees on every set, share, control rate and the class.

## Numbers (camera unknown, cut photos, seven sets, paper places, 10,000 paired draws)
| Baseline b | Own-constant gain | Leads shown over b | Absorbed over b plus its constant (≤ 6.85 left) | Unresolved (> 6.85 left, not shown) |
|---|---|---|---|---|
| MoGe-3 | +5.0 [+.6, +9.9] | 4 | 0 | 0 |
| **MoGe-2** | **+4.2 [+.6, +8.5]** | **4** | **1: Depth Pro 2 L (5.1 [−3.6, 12.5] left; point only, not firm)** | **2: FoundationGeo-1.1 (7.4 [−4.1, 16.9]), UniK3D-L (8.0 [−2.6, 17.2])** |
| UniK3D-L | +2.4 [−.6, +5.3] | 1 | 0 | 1: MetricAnything (lower end −.5) |
| MetricAnything | +.5 [−2.3, +3.7] | 0 | – | – |
| Depth Pro 2 L | −.8 [−2.2, +.4] | 1 | 0 | 0 |
| FoundationGeo-1.1 | −1.7 [−3.3, −.7] | 0 (MetricAnything becomes shown over it plus its constant) | – | – |
| UniDepthV2-L | −2.6 [−5.9, .0] | 5 | 0 | 0 |
| Depth Pro | −5.1 [−8.2, −2.8] | 7 | 0 | 0 |

- **Class arithmetic:** 6 of 8 baselines have a shown lead. MoGe-2's share is .25, rank 1; no other baseline has an absorbed lead. Both NARROW conditions hold (MoGe-2 is first, and fewer than 3 baselines lose any lead). The GENERALIZES condition is far off: no baseline loses half. By chance alone MoGe-2 would rank first or second about 1 time in 3.
- **Gates and controls:**
  - G1: X15's 28 raw gaps are reproduced to within .050 (the bar is .051; the published gaps are rounded to .1).
  - G2: L05 is 4.21 and L12 is 10.23.
  - C1: holds (4e−14).
  - Absorption controls on the real errors, 200 plants per baseline: a real 13.7% lead was never absorbed (0.00), and an offset-only challenger always was (1.00).
- **Border memberships (within ±1 point):** MoGe-2 over MoGe-3, raw (−.77); FoundationGeo over MoGe-3 plus its constant (+.62); MoGe-2 over UniDepthV2-L, raw (+.88); MetricAnything over UniK3D-L plus its constant (−.50). If all four flip, at most one more baseline loses a lead. NARROW stays.
- **Description:**
  - With the first approved rule ("≤ 0"), no lead is absorbed anywhere. "Firm" absorptions (upper end ≤ 6.85): none. MoGe-2's one absorption is point-only.
  - With "not shown" as the basis, MoGe-2 loses 3 of 4 and UniK3D-L 1 of 1; still NARROW.
  - With the largest runs (Depth Pro 2 H+, MoGe-3 g): NARROW, and MoGe-3 g is the only baseline with an absorbed lead.
  - With the true camera: NOT ANSWERED, because no lead is shown over MoGe-2.
  - A copy of each baseline 20% better on every photo stays clearly ahead of the baseline plus its constant, for all eight baselines (+15.8 to +23.9).

## What the main lead may do with it (in words)
- **For the title and contribution 1 (F024, F090):** the evidence that a one-constant control changes conclusions exists only for a MoGe baseline. MoGe-2 and MoGe-3 carry a systematic offset that a constant fitted elsewhere removes (+4.2 and +5.0). Over the other six models, a constant of their own does not help or makes things worse, and no lead over them is absorbed. Scoping the question and the claim to "over MoGe-2" (or "over a baseline with a systematic offset") is backed by this count. Whether the title says so stays the owner's decision, alongside X29's memo.
- **For "We suggest showing both controls":** the suggestion still stands as a check. But this count shows that the constant control moved verdicts only over the MoGe baselines among these eight. The paper should not imply that it does so in general.
- **Every use carries:**
  - [E], seven sets, cut photos, camera unknown, post hoc;
  - one seed, so the D163 rule applies before the front matter;
  - "absorbed" means less than 6.85 points of lead remain, which is half of what these sets can resolve. Unresolved leads may be real but too small to see.
  - Only the baseline gets a constant. This one-sided count leans toward absorbing leads, and it still finds almost none outside MoGe-2.

## Files
`RULES.md`, `cv1.py` (frozen, 0658bdc), `run.out.txt`, `run.err.txt`, `recount/r.py`, `recount/out.txt`, this page.

## D163 edge check (added 2026-12-25, at the team lead's request; no new review)
`edge.py` reran the primary table under 20 seeds of the place redraws (20261223 + k, k = 0..19; k = 0 is the registered run), each with CV1's 10,000 draws, in both `means` and `own_constant`; output `edge.out.txt` (exit 0, 8.8 CPU minutes). A direct check confirms that the seed changes the redraws: MoGe-2's own-constant gain is [.608, 8.527] at seed 20261223 and [.627, 8.506] at seed 20261230.
- **NARROW in 20 of 20 seeds: not on the edge** (D163: on the edge if fewer than 19).
- In every seed MoGe-2 has 4 shown leads, Depth Pro 2 L absorbed and FoundationGeo-1.1 and UniK3D-L unresolved, and MoGe-2 is the only baseline with an absorbed lead. The absorption controls use point values only and do not depend on the seed.
- So the class may enter the front matter under D163. Every use still carries [E], seven sets, cut photos, camera unknown, post hoc, and the meaning of "absorbed".
