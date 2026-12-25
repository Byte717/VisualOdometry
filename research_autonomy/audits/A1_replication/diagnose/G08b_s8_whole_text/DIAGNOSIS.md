# A1 diagnosis, group G08b_s8_whole_text (rows L16.8, L353.w2, L298.9, L621.w1)

Check program: `check.py` in this folder, output `check.out.txt`. It imports the source's own functions read-only (`code/x22/judge.py` and `code/x12/e28_without_diode.py`) and runs on the stored raw records. CPU only, `python -I -B`, about 5 s.

**Data check.** All 12 raw files `results/x22/*.jsonl` (the judge's input) match `results/x22/SHA256.txt`. `records.jsonl.gz` (the replicator's input) holds the same 40,916 records with identical `e`, so no row below is DATA_DIFFERS.

## L16.8 and L353.w2: "uncropped, 1 of 3 rerun leads is clear" / "one of the three leads that we ran again is shown"

- **Source value:** 1. `experiments/X22_table5_uncut/judge.out.txt:271,274,277` (verdict lines): MetricAnything "ahead 14.9 [9.5, 20.2]", UniK3D-L "not shown 9.5 [-0.0, 18.1]", FoundationGeo-1.1 "not shown 4.2 [-6.8, 13.7]". NUMBERS N595, N598, N600.
- **Source method:** `judge.py::table()` calls `e28_without_diode.means()`. Places are redrawn within each set by multinomial counts, one fixed generator per set (`default_rng([20261223, i])`), with B = 10,000 and the same draws for every column. Place means are averaged with places equal and sets equal, and the gain is 100(1 − M_model/M_MoGe-2). The interval is the 2.5/97.5 percentiles of one run. SPEC.md fixed this one run before the data were read ("One run"), and a lead counts if its lower end is > 0.
- **Verification:** I re-ran `table()` on the raw records. Lower ends: MetricAnything +9.5203, **UniK3D-L −0.0068**, FoundationGeo-1.1 −6.7919, so the count is 1, which reproduces the paper. I then redrew with other seeds. With after.py's draw scheme over 420 seeds, UniK3D-L's lower end averages +0.113 (sd .138) and is above 0 in 79.8%. With judge.py's own multinomial scheme over 100 other base seeds it averages +0.107 and is above 0 in 82%. The replicator's B = 10,000 runs agree (+0.093 and 73.5% over 200 seeds).
- **Cause: REDRAW_NOISE.** The point values are identical (9.5). The only difference is the sign of one lower end that sits at 0. The frozen draw gave −0.007, while the replicator's rule (mean of the end over seeds) gives about +0.1. Neither the paper nor the replicator has a bug. The paper's 1 is what its pre-registered single run gives. Over repeated draws the count would be 2 about four times in five.
- **Correction (advisory, wording only):** section 5.5 (L298) already says UniK3D-L is "not shown either, but only just". The abstract and section 7 do not. Suggested changes:
  - L16: "uncropped, 1 of 3 rerun leads is clear." → "uncropped, 1 of 3 rerun leads is clear and a second lies on the border."
  - L353: "one of the three leads that we ran again is shown, which hangs on one set too" → "one of the three leads that we ran again is shown and a second (UniK3D-L) just misses, which hangs on one set too".
- **Matters:** no for the verdict. The pre-registered single-run rule gives 1, and D152 and RESULT.md keep that frozen verdict. The abstract's "1 of 3" is a property of one draw, though; most other draws give 2 of 3, and the abstract does not say so.

## L298.9: "was above it in 18 of 20 repeats of the draws"

- **Source value:** 18 of 20. `experiments/X22_table5_uncut/after.out.txt:196` reads "above 0 for 18 of 20 seeds, from -0.07 to 0.27". NUMBERS N641.
- **Source method:** `code/x22/after.py`, section 3. For seeds 1000–1019 it uses `default_rng(seed)`. In each set it draws places uniformly with replacement (`r.integers`, B = 10,000 per seed), averages the place means of |e| for UniK3D-L and MoGe-2 (places equal, sets equal), and counts the seeds whose 2.5% percentile of the gain is > 0. The 20 seeds are the first 20 that were run, not a selection.
- **Verification:** I re-ran section 3 exactly as written and got **18 of 20** with the same lows (−0.005 and −0.075 are the two below 0). The paper transcribes its source correctly. Over 400 fresh seeds (2000–2399), the same method gives a lower end above 0 in 79.2% of seeds, so a batch of 20 averages 15.8. P(count ≥ 18) = .18 and P(count ≤ 15) = .40. The replicator's 15 (from its own multinomial stream with seeds 1000–1019, an equivalent distribution but different random numbers) and the source's 18 are both ordinary outcomes of the same random variable.
- **Cause: REDRAW_NOISE.** The count is a random variable. The paper gives neither the seeds nor B, so no reader can reproduce 18 exactly without the source program.
- **Correction (advisory):** "was above it in 18 of 20 repeats of the draws" → "was above it in about four of five repeats of the draws (18 of 20 here; 335 of 420 with more seeds)". The rate over many seeds describes the border better than one batch of 20, which ran slightly on the high side.
- **Matters:** no. The verdict ("not shown, but only just") and the frozen rule are unchanged. 18 of 20 slightly overstates how often the end is above 0 (about 80%, not 90%), which in fact strengthens the paper's "only just".

## L621.w1: "our runs give the published errors of all five models back to within .0005 (middle photo)"

- **Source value:** 0.0005, printed to 4 decimals. `judge.out.txt:7` (C1 for MetricAnything U, "middle difference 0.0005") and `judge.out.txt:13` (FoundationGeo-1.1 U, 0.0005). Also `after.out.txt:207,211`. NUMBERS N612 and N613 ("largest ... 0.0005").
- **Source method:** `judge.py::controls()` (C1) takes, for each model and camera, the median over the 179 every-20th photos of |e(frame L, loader cut) − e(published)|. It prints this with `:.4f`. The pre-registered pass bound was ≤ .002 for the whole sample and ≤ .005 in each set.
- **Verification:** exact medians, unknown and true camera:

  | Model | Unknown camera | True camera |
  |---|---|---|
  | MoGe-2 | .000443 | .000316 |
  | MetricAnything | **.000515** | .000295 |
  | UniK3D-L | .000470 | .000293 |
  | FoundationGeo-1.1 | **.000515** | .000355 |
  | UniDepthV2-L | .000425 | .000243 |

  Strictly ≤ .0005, three of five models pass; rounded to the 4 decimals printed, all five do. The replicator's .000515 and its strict count of 3 are both right.
- **Cause: PAPER_TRANSCRIPTION** (wrong rounding). The source's 4-decimal print rounds .000515 down to 0.0005. The paper then used that rounded maximum as an upper bound ("to within .0005"), which is strictly false for two models, by .000015.
- **Correction:** L621 "back to within .0005 (middle photo)" → "back to within .0006 (middle photo)", or "within .00052". The same sentence at L354, "to within .0005 on the middle photo", needs the same change. N613's cut-photo value should read ".000515". N613 also names FoundationGeo U as largest; at full precision MetricAnything U is larger by about 1e-7 (.00051484 against .00051471). That is immaterial.
- **Matters:** no. Every model passes the pre-registered C1 bound of .002 by a factor of almost 4. The conclusion that the published runs were fed cut photos, and every verdict built on it, stand.
