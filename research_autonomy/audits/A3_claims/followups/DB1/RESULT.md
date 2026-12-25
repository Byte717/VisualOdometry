# A3-DB1 result: is part of MetricAnything's lead specific to DDAD, a set it trained on?

**Class: KILLED by its placebo control (K1).** The three clean challengers do not share one change when DDAD is left out, so the difference in differences has no valid reference. **By the frozen rule nothing is read: keep A3's disclosure wording for F004 and claim neither an exposure effect nor its absence.** [E], post hoc.

- Rules and program frozen in commit 7488255 (one review, 10 points taken over: log-ratio form, a power control instead of a plant that could not fail, placebo spread) before any real error was read. Run once: `run.out.txt` (exit 0, 16.4 s CPU). Blind recount from the rules alone: `recount/rc.py`, `recount/out.txt`; it agrees on every number to the second decimal and on the class.

## Numbers (cut photos, camera unknown, seven sets, DDAD as 23 drive groups; log-points = 100·ln of the error ratio)
| | Value |
|---|---|
| Reproduction gate: MetricAnything over MoGe-2 plus .0407, paper places | 13.8 [8.4, 19.0] (Table 5: 13.8) |
| Δ′ when DDAD is left out: MetricAnything / FoundationGeo-1.1 / UniDepthV2-L / UniK3D-L | −5.5 [−7.0, −4.2] / +3.2 [+.5, +5.7] / −1.8 [−4.0, +.4] / +3.0 [+.8, +5.3] |
| D′ (MetricAnything minus the clean mean) | −7.0 [−8.9, −5.1], width 3.9 |
| **K1 placebos** (each clean run against the other two) | FoundationGeo +2.6 [−.1, +5.1]; **UniDepthV2-L −4.9 [−6.5, −3.3]; UniK3D-L +2.3 [+.3, +4.7]**: two of three exclude 0 → **FAILS** |
| K2 power (a 4.5-point home gain planted on each clean run) | −2.2 [−4.7, −.1], −8.6 [−10.2, −7.2], −2.5 [−4.1, −.8]: all below 0 → holds (FoundationGeo only just) |
| K3 width ≤ 14 | 3.9 → holds |

## What it shows, as description only
- Leaving DDAD out lowers MetricAnything's lead over MoGe-2 plus the constant more than it lowers any other model's: its error ratio worsens by 5.5 log-points.
- But UniDepthV2-L, whose documented list has DDAD only as a test set, also loses ground without DDAD (−1.8). Treated as if exposed, it gives a placebo of −4.9, clearly below 0. FoundationGeo-1.1 and UniK3D-L gain ground without DDAD.
- So a model's relative strength on DDAD varies among models with no listed DDAD training, by about as much as MetricAnything's gap. **The data cannot tell MetricAnything's DDAD advantage apart from the ordinary model-to-model spread.** Its training on DDAD is neither shown to matter nor shown not to.
- On the paper's 50 DDAD blocks and on whole photos the pattern is the same: MetricAnything's Δ′ is −5.2 and −6.9; the UniDepthV2-L placebo is −5.2 and −5.1.
- KITTI masks (description; the clean runs' Virtual KITTI exposure is unknown): without KITTI, MetricAnything loses *less* than the clean runs (D′ +3.7 [+1.6, +6.3]). Its lead does not lean on KITTI more than theirs do.
- Had K1 not killed it, the reading rule would have said "shown". The recount notes this too. It may not be read that way.

## What the main lead may do with it (in words)
- Keep A3's F004 fix as disclosure:
  - MetricAnything lists DDAD and Virtual KITTI for training;
  - its lead over MoGe-2 plus the constant is not shown without them (on whole photos, without DDAD);
  - and the paper has no way to say how much of that lead is exposure.
- Do not write that the DDAD part is "explained by exposure". Do not write that exposure "does not matter" either.
- If one sentence of description is wanted: leaving DDAD out lowers MetricAnything's lead more than any other model's. But a model whose training list does not name DDAD also loses ground there, so the size of an exposure effect cannot be separated from model-to-model spread [E, post hoc].

## Files
`RULES.md`, `db1.py` (frozen, 7488255), `run.out.txt`, `run.err.txt`, `recount/rc.py`, `recount/out.txt`, this page.
