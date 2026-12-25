# A1-I2 RULES: a pinned blind twin as a freeze gate (frozen before the refactor is run)

Approved by the team lead (2026-12-25). Goal: one cold command re-derives every in-scope number of the paper from raw files with A1's blind programs, and compares the results with a draft. The target is draft 11, as soon as the main lead freezes it.

## What is built
- **`I2_twin/groups/<task>/`:** one per A1 task (21 tasks, the second-chance rows and the HAMMER fix). Each holds the task's own recompute programs and an entry `run.py`. The programs are made:
  - **root-relative:** paths come from `--root` and `--bundle`;
  - **input-pinned:** every input is listed in `inputs.json`;
  - **deterministic:** fixed seeds, and no `hash()` or time.

  `run.py --root R --bundle B --out O` writes `O/recomputed.json` in A1's format. It reads only raw inputs, never a stored A1 output (`recomputed.json`, `items.json`, `*_out.json`, `raw_results.json`).
- **`I2_twin/MANIFEST.json`:** the sha256 of every input.
  - Inputs that git does not track (the copies from iLab, untracked raw files) go into a bundle: a local copy (not committed) and a copy on iLab, listed with hashes.
  - The network is not used.
- **`I2_twin/run_twin.py`:** checks every hash and stops loudly at the first missing or changed input. It runs every group into a fresh output folder and then applies `tools/compare.py` to a list of printed values.
- **`I2_twin/rebind.py`:** builds that list from any draft.
  - It extracts the draft's numbers with `tools/extract_numbers.py` and maps each frozen A1 row to the new draft. Table cells map by table, row and column; prose maps by surrounding text; number words map by the word near the old anchor.
  - Rows it cannot map are listed and are never guessed.
- **Blindness:** the refactor follows A1's blindness rules (no NUMBERS.md, no `code/`, no `*.out.txt`, no result files). Where a stored value came from an unsaved inline computation, the refactor writes the missing step from the replicator's NOTES.md and the row's recorded method, and lists it in `GAPS.md`. The twin stays an independent derivation.

## Test (draft 10 and a planted copy of it)
1. **Reproduction:** `run_twin.py` on draft 10 gives the class of `COMPARE_FINAL.json` for at least 99% of the 1,305 in-scope rows. Interval rows are compared within A1's tolerance. L651.3 and L651.4 still differ.
2. **Determinism:** a second run gives byte-identical `recomputed.json` files.
3. **Fail loud:** deleting or changing one input makes the run stop with that input named. It never falls back to a stored file.
4. **Planted edits:** in a scratch copy of draft 10, 12 printed values are changed. The twin must classify all 12 as expected:
   - 5 corrections from A1 part A (DDAD 81→84 in Table S5, NYUv2 55→57 in Table S4, ".0005"→".0006" at line 621, Table S6 −.182→−.179, S3 "7"→"4"): each must move from DIFFERS to AGREES;
   - 3 digit swaps in agreeing rows: each must move to DIFFERS;
   - 2 number-word changes in agreeing rows: each must move to DIFFERS;
   - 2 interval ends moved by at least 5 seed SD in agreeing rows: each must move to DIFFERS.

## Verdict
- **PASS:** all four tests hold. The twin then becomes the freeze gate: for draft 11, `rebind.py` + `run_twin.py`, with the A1 part A fixes expected to agree.
- **KILL:** more than 2% class drift, any plant missed, more than 5% of rows needing an input outside the manifest, or runs that are not byte-identical.

The time per run is recorded. It is CPU only: `OMP_NUM_THREADS=1 nice -n 15`.

## Amendment 1 (2026-12-25, before any twin run on draft 10 or on the planted copy)
**(a) Test 1 runs on the frozen LIST.json directly.** It measures the derivation, not the rebinding.
- `rebind.py` is tested on its own, mapping draft 10 to itself.
- Result: 1,274 of 1,305 in-scope rows mapped, with 0 wrong values. The 31 unmapped are number-word rows whose word it cannot locate ("all", "most", "half", fractions). They are listed for a hand check at each redraft.

**(b) Two of the five planted corrections are replaced, because they cannot change a class.**
- At line 621 the bound ".0005" already agrees as a bound (.000515 ≤ .0005 + tolerance), and the count row L621.w1 was computed against .0005.
- For S3 "7→4", the twin's value for L478.4 is .4, because the replicator counted CARLA.
- Replacements: Table S5 iBims-1 90→91 (L585.4) and S3 "11→8" (L478.5).
- The five corrections are therefore L585.5, L585.4, L554.9, L604.1 and L478.5.

**(c) All plants are placed on rows that the rebinding maps.**
