# A1 diagnosis, group G10_x17 (paper draft 10, S8 "What does it", X17)

Seven rows that the blind comparison classed DIFFERS. Paths are relative to `research_autonomy/` unless they start with `DepthModelMax_Research/` or `research_reset/`, which sit at the repository root.

Checks I ran (CPU, `~/.venvs/orin/bin/python -I`, read-only on the data):
- `diagnose/G10_x17/check_gate_and_steps.py` -> `check_gate_and_steps.out.txt`. It compares X17 A0 `old` with both stored old runs and gives the token and turn steps, each single comparison and the mean of four, drives counted equally.
- `code/x17/after.py`, the source program itself, rerun on the 40 point files -> `after_rerun.out.txt`. It is byte-identical to `experiments/X17_feeding_steps/after.out.txt`. The point files are the read-only iLab copies in the session scratchpad. Their sha256 values all match the cluster list, and `results/x17/records.jsonl` matches the cluster sha256 `de0e6850...`.
- `diagnose/G10_x17/check_constant_by_depth.py` -> `check_constant_by_depth.out.txt`. It applies the constant by depth, using the source's criterion at the source's bands, at 1-m bands, at 2-m bands and at cumulative bands.

## L609.2: ".0001", X17 gives back the errors of our old runs

- **Source.** `experiments/X17_feeding_steps/judge.out.txt:2-3`, and NUMBERS.md N567/N568 (`reports/NUMBERS.md:731-732`). It reads "G2 middle size of the difference to the old runs 0.0000 (largest 0.0001)" for both cameras.
- **Source method.** `code/x17/judge.py:26`, with the old runs read at lines 75-77. It takes |A0 `old` − stored old error| per photo, then the median and the maximum over the 40 photos. The stored old errors are `research_reset/experiments/E020_camera_consistency/records_moge2_vitl.jsonl`, field `full_U/full_K.log_scale`. E020 is the run behind Table S6 "uncut (ours)": `code/x16/same_photos.py:14` reads the same file. Its 191 records match the paper's 191 photos, and its model file has sha256 280741fd..., 1,800 tokens, MPS fp32.
- **Replicator.** It compared against a different stored run, `DepthModelMax_Research/.../D001_main/per_image.csv` (`log_ratio_median_of_medians`). It said this was "the only stored 1,800-token/384-px run of this model file on these 40 photos". That is not so: E020 is another one, and it is the run the paper means.
- **Verification.** Against E020 the median |diff| is .000014 (U) and .000014 (K); the maximum is .000078 (U) and .000058 (K). Against D001_main I reproduce the replicator: median .000576 / .000464, maximum .0061 / .0035. E020 and D001_main themselves differ by a median of .00058.
- **Cause: REPLICATOR_ERROR.** The replicator used the wrong stored old run.
- **Secondary point.** The paper's ".0001" is the source's *largest* value, not its middle (.0000). The sentence ends with "(middle photo)", so a reader may take ".0001" to be the middle value. Either way the bound "within .0001" is true, for the middle photo and for every photo.
- **Correction.** Optional clarification only: "back to within .0001 and the published ones to within .0005 (middle photo)" -> "back to within .0001 on every photo and the published ones to within .0005 on the middle photo".
- **Matters.** No. Gate G2 holds with a wide margin: its rule was a middle value of at most .01.

## L611.11 / L611.12: "3,600 instead of 1,800 tokens give −.028 and −.012"

- **Source.** `judge.out.txt:13` gives "chain, tokens (W18 new to W36 new): -0.028 [-0.033, -0.023]" and `judge.out.txt:28` gives -0.012 [-0.016, -0.008]. These are N584/N585 (`NUMBERS.md:748-749`). RESULT.md has the same in its "other steps (chain)" table.
- **Source method.** `code/x17/judge.py:10` (CHAIN) and line 39. This is one step of the SPEC chain from the old feeding to the published one: W36 new − W18 new. That is the whole photo, no turn, the score of section 3.1, drives counted equally. It is not a mean of four comparisons.
- **Replicator.** It took the mean of four comparisons (W, T, C and L at 3,600 minus 1,800), by analogy with the cut. That gives −.0198 and −.0041. Its own alternative "SPEC chain" (−.0282 and −.0124) equals the source.
- **Verification.** Drives-equal point values:

  | Camera | W36−W18 | T36−T18 | C36−C18 | L36−L18 | Mean of four |
  |---|---:|---:|---:|---:|---:|
  | Unknown | −.0282 | −.0171 | −.0155 | −.0182 | −.0198 |
  | True | −.0124 | −.0113 | +.0053 | +.0018 | −.0041 |

  The paper's −.028 and −.012 are W36−W18.
- **Cause: AMBIGUOUS_TEXT.** The paper defines "mean of four comparisons" only for the cut. It never says that the "other steps" are the single steps of the chain (whole photo, no turn). Both readings are admissible.
- **Nuance hidden by the text.** With the true camera the token effect holds only on whole photos. On cut photos it is about 0 or slightly positive.
- **Correction.** "3,600 instead of 1,800 tokens give −.028 and −.012, the turn +.016 and −.002" -> "3,600 instead of 1,800 tokens give −.028 and −.012 (whole photo, no turn), the turn +.016 and −.002 (cut photo, 3,600 tokens)". An alternative is to say that these are the single steps of the chain from the old to the published feeding.
- **Matters.** No. Under either reading these steps are much smaller than the cut (−.071 / +.083), so "most of the difference comes from the cut" stands.

## L611.13 / L611.14: "the turn +.016 and −.002"

- **Source.** `judge.out.txt:16` gives "chain, turn (C36 new to L36 new): +0.016 [+0.011, +0.021]" and `judge.out.txt:31` gives -0.002 [-0.005, +0.002]. These are N586/N587 (`NUMBERS.md:750-751`).
- **Source method.** `judge.py:10` and line 39. This is the last chain step: L36 new − C36 new, the cut photo at 3,600 tokens, turned against not turned, drives counted equally.
- **Replicator.** It took the mean of T18−W18, T36−W36, L18−C18 and L36−C36, which gives +.0118 and +.0006. Its alternative "SPEC chain" (+.0161 and −.0015) equals the source.
- **Verification.** Drives-equal point values:

  | Camera | T18−W18 | T36−W36 | L18−C18 | L36−C36 | Mean of four |
  |---|---:|---:|---:|---:|---:|
  | Unknown | +.0005 | +.0117 | +.0188 | +.0161 | +.0118 |
  | True | +.0005 | +.0015 | +.0020 | −.0015 | +.0006 |

  The paper's +.016 and −.002 are L36−C36 (−.00151 rounds to −.002).
- **Cause: AMBIGUOUS_TEXT**, for the same reason as L611.11.
- **Correction.** The same sentence as for L611.11/12: add "(cut photo, 3,600 tokens)" after the turn values.
- **Matters.** No. The turn is small under either reading, and its true-camera sign (−.002 against +.001) is within noise: the source interval is [−.005, +.002].

## L613.22: "The constant harms points nearer than 12 m"

- **Source.** `experiments/X17_feeding_steps/after.out.txt:14-15`, true camera, C36. In the band 0 to 8 m the constant helps on 0 of 40 photos (error +.106). In the band 8 to 12 m it helps on 4 of 40 (error +.041). In the band 12 to 18 m (line 16) it helps on 20 of 40. These are N580 to N582 (`NUMBERS.md:744-746`; "about half" is N582, a mean share of .51 nearer than 12 m).
- **Source method.** `code/x17/after.py:9` and line 23 use five fixed bands of true depth: 0–8, 8–12, 12–18, 18–30 and beyond 30 m. Per photo it takes the median of ln(d̂/d) over the band's points on C36_K. The constant "helps" a photo if |med + .0407| < |med|, and the program counts the photos it helps. The 12 m is the edge of a band chosen when the program was written (post hoc), not a threshold estimated from the data.
- **Replicator.** It used the first 1-m bin, counting from near, where the drives-equal mean of |e+c|−|e| is ≤ 0. That gives 14 m.
- **Verification.** The rerun of after.py reproduces the source exactly (0/40, 4/40, 20/40, 31/40, 36/40). Drives-equal mean harm per band: 0–8 m +.040, 8–12 m +.032, 12–18 m −.001.
  - With 1-m bins and the same criterion, the harm is +.016 (11–12 m), +.010 (12–13 m) and +.003 (13–14 m). It turns negative only at 14–15 m (−.005), so the replicator's 14 is confirmed. Photos helped: 14, 16, 19, then 23 of 40.
  - Every 1-m bin below 12 m is harmed, and the cumulative band nearer than 12 m is helped on 1 of 40 photos. So the statement in the paper is true.
  - It is not a tight edge: points from 12 to 14 m are still mildly harmed. The share of points nearer than 14 m is .60, against .51 for 12 m.
- **Cause: AMBIGUOUS_TEXT.** Read as a summary of the source's fixed bands, 12 is the edge between the harmed bands and the neutral band. Read as a threshold, the crossover is near 14 m at 1-m resolution. The text does not name the bands.
- **Correction.** "The constant harms points nearer than 12 m, about half of all, and helps on most of the photos beyond 18 m." -> "In bands of 0–8, 8–12, 12–18, 18–30 m and beyond, the constant harms the points nearer than 12 m, about half of all (it helps on 0 and 4 of the 40 photos there), changes little from 12 to 18 m (20 of 40), and helps on most of the photos beyond 18 m (31 and 36 of 40); in 1-m bands its harm ends near 14 m." A shorter alternative: "harms points nearer than about 12 to 14 m".
- **Matters.** No. This is post-hoc description. Verdict 2 ("the cut turns the sign", −50.2% on C36) does not depend on it.

## L613.23: "helps on most of the photos beyond 18 m"

- **Source.** `after.out.txt:17-18`: the constant helps on 31 of 40 photos at 18 to 30 m and on 36 of 40 beyond 30 m. Line 16, 12 to 18 m, has 20 of 40, which is not more than half. These are N580/N581.
- **Source method.** The same fixed bands and per-photo criterion as for L613.22. The 18 m is the lower edge of the first source band where the constant helps on more than half of the photos.
- **Replicator.** It used the smallest D for which the cumulative band "beyond D" is helped on more than 20 of 40 photos. That gives 8 m (22 of 40).
- **Verification.** Reproduced: cumulative beyond D gives 22 of 40 at D = 8, 31 at D = 12, 33 at D = 18 and 36 at D = 19. The replicator's note "true under it (36/40)" should read 33/40 at D = 18. With the source's criterion in 1-m bins, the first bin helped on more than half of the photos is 14–15 m (23 of 40), and every 1-m bin beyond 14 m is helped on 23 to 34 of 40. So "helps on most photos beyond 18 m" is true under every reading tried: source bands, 1-m bins and cumulative bands. The 18 is a conservative band edge, not a smallest D. The cumulative reading mixes harmed points at 8–12 m into a band dominated by far points, so its 8 m does not contradict the claim.
- **Cause: AMBIGUOUS_TEXT.** The paper's number is the source's band edge. It does not claim to be the smallest such depth.
- **Correction.** The same sentence as for L613.22, which names the bands and the counts.
- **Matters.** No. The statement holds under every reading, and it is description.

## Summary

| Row | Printed | Source value | Cause | Changes a claim? |
|---|---|---|---|---|
| L609.2 | .0001 | middle .0000, largest .0001 (.000014 / .000078 vs E020) | REPLICATOR_ERROR: wrong stored old run, D001_main instead of E020; optional wording fix | no |
| L611.11 | −.028 | −.028 (W36−W18) | AMBIGUOUS_TEXT: the step is not defined in the text | no |
| L611.12 | −.012 | −.012 (W36−W18) | AMBIGUOUS_TEXT | no |
| L611.13 | +.016 | +.016 (L36−C36) | AMBIGUOUS_TEXT | no |
| L611.14 | −.002 | −.002 (L36−C36, −.0015) | AMBIGUOUS_TEXT | no |
| L613.22 | 12 | 12 (band edge; 1-m crossover 14) | AMBIGUOUS_TEXT: bands not stated | no |
| L613.23 | 18 | 18 (band edge; true under all readings) | AMBIGUOUS_TEXT: bands not stated | no |

No printed number in this group is wrong against its source, and no verdict changes. Two sentences of S8 should name the comparison or the bands behind the numbers.
