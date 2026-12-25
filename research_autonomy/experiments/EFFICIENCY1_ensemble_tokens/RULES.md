# EFFICIENCY-1: does the frozen 4-model ensemble keep its accuracy at the fewest tokens? Rules, written 2026-12-25 before any ratio is computed

**Approved** by the team lead's triage of cycle 1 (2026-12-25), to start after X25's RESULT (9b4047c, D168).
- CPU only, rules first, one reviewer, and a blind recount of the final ratio only.
- X29's read-once rule: the final program runs once, and its output is read once. Anything counted afterwards is labelled "after the result".
- Files stay in `research_ideas/` and uncommitted until the owner answers the scope question.

**Known before writing this.**
- X25's headline, from the team lead: at about 1,200 tokens three firm results fall to "not shown", and none turns round.
- X25's SPEC and its timing table.
- The identity fields of X25's records.
- No ensemble at few tokens and no ratio has been computed or seen.

## Question
The equal-log ensemble of R2.A has four members: MetricAnything PointMap, FoundationGeo-1.1, UniDepthV2-L and UniK3D-L. The ensemble's error on a photo is e_ens = the mean of the four members' e.
- If every member runs at X25's fewest tokens (`level` "low"), does the ensemble keep its accuracy without the camera (U)?
- At that level its cost is about 1.2 single models.

## Data (all already stored; no model is run)
- **Few tokens:** `results/x25/records.jsonl.gz`, level "low", camera U.
  - Frame L (cut) has six sets.
  - Frame W (whole) has the same six sets plus DIODE. DIODE's one frame stands for both W and L, as in X25.
- **Most tokens:**
  - Cut photos (L): the DIMED published errors, `results/dimed_errors/errors_44runs.npz`. The run names are the model's own, U.
  - Whole photos (W): X22's records, `results/x22/records.jsonl.gz`, frame W, U, six sets. DIODE takes the published errors, because the loader changes nothing there (X22's SPEC).
- **Photos:** the 4,325 published photos. For each frame, only photos where every needed model has a finite e at both levels; lost photos are counted and printed.
- **Places and counting:** `read_public`'s rule (NYUv2 by id//8, DDAD by scene//80, otherwise the published place). The counting uses `means` and `gain` of `code/x12/e28_without_diode.py`: places equal within a set, sets equal, 10,000 redraws of places with that program's seeds.

## Quantities, per frame (seven sets)
- A(x) = the set-equal average of each set's place-equal mean |x|.
- **R** = A(e_ens at few) / A(e_ens at most). It is paired: the same photos and the same redraws for both.
- **G** = 100 x (1 - A(e_ens at few) / A(e_MA at most)): the few-token ensemble's gain over MetricAnything at most tokens, its best member.
- **Secondary (offset).** Each member gets a cross-fitted offset c_k = mean(e_k at most - e_k at few).
  - c_k is fitted on the photos of half the places and added to e_k at few on the other half, and the other way round.
  - The halves are a fixed split of places within each set, seed 20261225.
  - The offset uses only the difference of two predictions, so it is roughly truth-free.
  - This gives R_off.

## Marks, fixed now (main frames: W and L; camera U)
1. **Gate P1** (the most-token cut ensemble repeats R2.A): A(e_ens at most, L) = .101 ± .001, and its gain over MoGe-2 at most tokens = 12.3 ± .3 points. If P1 fails: no mark.
2. **Power P2.** Into a copy of the most-token ensemble plant a 5% rise of |e|. Add per-photo noise with an sd equal to the observed sd of (e_ens at few - e_ens at most) in that frame, then scale the copy so that R's point value is exactly 1.05. (Changed before the run, at the reviewer's note: the noise alone raises |e|, so without the scaling P2 could hardly fail.) R's lower end must be above 1.00 in at least 160 of 200 plants (seeds 0 to 199), in both frames. Otherwise the result is **unreadable at its bar**.
3. **Negative control.** few := most must give R = 1 with zero width.
4. **Unreadable** if, in either frame, ln(R upper) - ln(R lower) > .06 (wider than ±.03 in ln).
5. **KILL** if either of these holds:
   - in either frame, R's lower end is above 1.03 even with the offset (R_off lower > 1.03; the offset form alone decides this, and KILL takes precedence over PASS);
   - on cut photos, G's interval includes 0 or lies below it.
6. **PASS** if both of these hold:
   - in both frames, R's upper end is at most 1.03 with no offset;
   - on cut photos, G's interval lies above 0.
7. **Otherwise: not shown.**

**Description only:**
- R and G per set.
- R_off.
- The hybrid: MetricAnything at most, the other three at few.
- Each member's own few/most ratio.
- MoGe-2 on cut KITTI, few against most (mean e): is its sign that of X17's -.028 (more tokens give lower e)?
- G on whole photos.
- The cost from X25's A4000 table, for the whole list without reading the photos:
  - few ensemble .52 + .56 + .41 + .41 = 1.90 h;
  - most ensemble 4.34 h;
  - MetricAnything at most 1.64 h;
  - so 1.16x and 2.65x of MetricAnything at most.

## What the marks may say
- **PASS:** "On the seven exposed sets, the 4-model ensemble at the fewest tokens keeps its accuracy within 3%, and stays ahead of its best member at full tokens, at about 1.2 times one model's cost (A4000 timing)." [E] only.
- **KILL:** "The ensemble's lead needs full tokens: about 2.65 model-equivalents."
- "Not shown" never becomes "no loss".
- **Limits:**
  - The seven sets are exposed, and Gate 1's fresh 16.5% has no few-token runs.
  - With sets as units, ML-1's desk count already finds the ensemble's lead does not hold (-.30 ± .42).
  - Few tokens means each model's own lower end, not one shared number.

## Forecast (not blind: X25's headline is known)
PASS 25%, KILL 40%, not shown or unreadable 35%.

## Files
`RULES.md`, `eff1.py` (the one program; it prints the SHA-256 of every input), `selftest.py` (planted cases), `eff1.out.txt` (read once), `RESULT.md`, `review/` (one reviewer: one blocking point, the per-set G print, fixed; the P2 scaling and the KILL wording clarified before the run), `recount/`.
