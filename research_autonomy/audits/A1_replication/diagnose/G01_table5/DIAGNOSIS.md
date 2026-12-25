# A1 diagnosis, G01_table5: rows L279.3, L287.11, L287.13

These three rows were classed DIFFERS in the blind comparison. All three are Table 5's "each with its own constant" gains, and in all three only interval ends failed. The cause is the same for all three. The source fits each model's constants again inside every bootstrap draw. The replicator's primary reading (O) fitted the constants once and held them fixed. The paper never says which of the two it does. The source's printed values reproduce exactly, and the replicator's primary values reproduce when the constants are held fixed on the source's own draws.

Files in this folder: `verify.py` (the check), `verify.out.txt` (its output), `verify.err.txt` (empty stderr).
Command: `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I verify.py <repo>/research_autonomy > verify.out.txt` (CPU, about 45 s; it reads only).

## How the source computes it

- `code/paper_numbers_2.py` part B5 (lines 156-178; `fitted`, `own`, `B5`) is the source of L279.3.
- `code/x12/e28_without_diode_2.py` part 3 (lines 5, 21-35 and 54-56; `own_constant`) is the source of L287.11 and L287.13.

Both work the same way. Per photo, e = median ln(pred/true). A model's constant for a held-out set is k = −(weighted median of e over the other sets). That is the k with the lowest mean |e + k| there, with photos equal within a place, places equal within a set and sets equal. The weights of each bootstrap draw (places redrawn within sets, sets fixed) are also used to fit the constants, so **k is fitted again in every draw**. Model and MoGe-2 share the draws. The sources use 4,000 draws, and the interval is the 2.5 and 97.5 percentiles. Both programs say so in their own text: B5's header reads "fitted on the other six benchmarks and again in every draw (4,000)", and the docstring of e28_without_diode_2.py says "fitted again in every draw".

The paper's text (PAPER_DRAFT.md line 285) says only "Own constants are fitted on the other six benchmarks". Line 287 says "with constants from the other five benchmarks". Line 79 says "Brackets are 95% intervals from redrawing whole places". The paper names neither the fitting criterion nor whether the fit is repeated in the draws.

## Row L279.3: MetricAnything, own constants, seven sets, 17.5 [10.9, 24.1]

- **Source value:** 17.5 [10.9, 24.1]. This is NUMBERS.md line 521 (N357), which comes from `code/paper_numbers_2.out.txt` line 68 ("MetricAnything: 17.5 [10.9, 24.1]"). The paper prints the same value, so there is no transcription error.
- **Replicator (primary O, constants fixed):** 17.48 [11.92, 23.13]. The hi end failed: 23.13 against 24.1, with a tolerance of .92.
- **Verification:**
  - I ran B5 of `paper_numbers_2.py` as written, with its reader fed straight from `errors_44runs.npz` (sha checked) instead of an unpacked folder. Its whole B5 block is identical, line for line, to the stored out.txt (diff empty). MetricAnything is 17.48 [10.88, 24.11].
  - On exactly the same draws with the constants held fixed at their row-0 values, I get 17.48 [11.93, 23.23]. This is the replicator's 11.92 / 23.13.
  - The replicator's own "refit in every draw" alternative gave [10.88, 24.01]. That is within tolerance of the printed value.
- **Cause: AMBIGUOUS_TEXT.**
- **verified_value:** 24.11 (the hi end with the source method).

## Row L287.11: MetricAnything, own constants, six sets without DIODE, 20.2 [11.7, 28.8]

- **Source value:** 20.2 [11.7, 28.8]. This is NUMBERS.md line 584 (N420), which comes from `code/x12/e28_without_diode_2.out.txt` line 20 (six-set column). The paper prints the same value.
- **Replicator (O):** 20.16 [13.47, 27.11]. Both ends failed.
- **Verification:**
  - With the source's `own_constant` and its draws (MoGe-2 base with 10,000 draws, sliced to 4,001 rows as in the source), I get 20.157 [11.668, 28.817], which prints as 20.2 [11.7, 28.8].
  - With the constants held fixed on the same draws, I get 20.16 [13.16, 27.34].
  - The replicator's refit alternative gave [11.98, 28.50], within tolerance.
- **Cause: AMBIGUOUS_TEXT.**
- **verified_value:** 11.67 (the lo end; the hi end is 28.82).

## Row L287.13: Depth Pro 2 L, own constants, six sets without DIODE, 4.5 [−5.4, 13.2]

- **Source value:** 4.5 [−5.4, 13.2]. This is NUMBERS.md line 587 (N423), which comes from `code/x12/e28_without_diode_2.out.txt` line 23 (six-set column). The paper prints the same value.
- **Replicator (O):** 4.50 [−4.78, 12.44]. The hi end failed: 12.44 against 13.2, with a tolerance of .73.
- **Verification:**
  - The source method gives 4.496 [−5.352, 13.237], which prints as 4.5 [−5.4, 13.2].
  - With the constants held fixed on the same draws, I get 4.50 [−4.82, 12.59].
  - The replicator's refit alternative gave [−5.61, 13.30], within tolerance.
- **Cause: AMBIGUOUS_TEXT.**
- **verified_value:** 13.24 (the hi end).

## Why AMBIGUOUS_TEXT and not another class

- **Not PAPER_TRANSCRIPTION.** All three printed values equal their source lines, and both source programs reproduce exactly from the stored npz.
- **Not SOURCE_ERROR.** The source's code does what its own text says. The fitting criterion it uses, a weighted median that minimises the paper's own weighted mean |e + k|, is the natural one, and the replicator independently chose the same one: all three points agree to .01.
- **Not DATA_DIFFERS.** The source and the replicator use the same file and the same places: 157, 28, 10, 100, 50, 20, 7.
- **Not REDRAW_NOISE.** With identical draws, the fixed and refit readings differ by .5 to 1.5 points at the ends. That is a difference of method, not of random draws.
- **Why AMBIGUOUS_TEXT.** The paper's text admits both readings.
  - The case for the source's reading: a bootstrap interval normally recomputes the whole estimator in each resample, including constants fitted on the same benchmarks. Refitting therefore carries the uncertainty of the constants, and holding them fixed narrows every interval here.
  - The case for the replicator's reading: the text never says "fitted again in every draw". In section 5.4 the outside constant .0407 is rightly held fixed, so a literal reader could treat these constants the same way. The replicator flagged exactly this ambiguity before comparing, and its alternative matches the paper.
  - So the replicator made no error. The paper's method description is incomplete.

## Correction (method sentence to add)

In the Table 5 note (line 285), change:

> "Own constants are fitted on the other six benchmarks; for UniK3D-L the lower end lies at 0 within the noise of the draws."

to:

> "Own constants are fitted on the other six benchmarks (the value k with the lowest mean |e + k| there, places and sets counted as for the gain) and fitted again in every draw of the interval; for UniK3D-L the lower end lies at 0 within the noise of the draws."

Optionally, in line 287, change "with constants from the other five benchmarks," to "with constants from the other five benchmarks, again fitted anew in every draw,".

The same convention also lies behind section 5.4's "Fitted on the other six benchmarks instead, a constant brings 4.2% [.6, 8.5]" (PN2 part B4, "fitted again in every draw") and its without-DIODE value 2.5% [−1.5, 6.3] (ND2 part 2). Those rows were not given to me. If the sentence is added once in section 5.4, or in the definition of the intervals at line 79, it covers all of them.

## Does it matter?

No. With fixed constants the intervals are narrower, but the clear/open status does not change for any row:
- MetricAnything excludes 0 under both readings, with seven sets (11.9 or 10.9) and with six (13.2 or 11.7). "Stays ahead" holds.
- Depth Pro 2 L includes 0 under both readings (−4.8 or −5.4). "Stays open" holds.

No count, claim or verdict of the paper changes. The only change is the missing method sentence.
