# A1-I2 RESULT: the pinned blind twin. PASS on draft 10; first run on draft 11

2026-12-25. Rules: `RULES.md`, frozen at 7666b2c, with amendment 1 at ba301da written before any twin run. CPU only, no network.

## On draft 10: PASS (all four tests of the rules)
- **The command:** `python -I run_twin.py --root ROOT --bundle BUNDLE --list LIST.json --out OUT`.
  - It re-derives all 1,305 in-scope rows from 352 hashed inputs, with A1's blind programs made root-relative and seed-fixed, in 22 groups.
  - One run takes about 17 minutes. Most of that is the S4 odds simulation (9 min) and the DIODE and HAMMER camera fits (3 min).
- **Test 1, reproduction:** classes equal `COMPARE_FINAL.json` for **1,305 of 1,305** rows (100%). L651.3 and L651.4 still differ.
- **Test 2, determinism:** two runs give **byte-identical** outputs in all 22 groups.
- **Test 3, fail loud:** with one input removed, then changed, the run stops and names it ("STOP: input missing" / "input changed: bundle:G06…/arms.jsonl"). It never falls back to a stored file.
- **Test 4, planted edits:** in a copy of draft 10 with 12 planted values (`PLANTS.json`), **12 of 12** classes move as expected, and 0 other rows change:
  - the 5 corrections move from DIFFERS to AGREES;
  - 3 digit swaps, 2 word counts and 2 interval ends, each moved by 5 SD or more, move to DIFFERS.
- **Inputs:**
  - Inputs that git does not track are in the bundle: 199 files, 272 MB. There is a local copy (`I2_twin/bundle/`, not committed) and an iLab copy (`/common/users/<user>/A1_twin_bundle/`).
  - The paper and endings files the twin reads are pinned as draft-10 copies.
  - `run_twin.py` takes each hash from the group's `inputs.json`, so a changed file in the repository cannot slip in.
- **Limits:**
  - 15 DIODE rows rest on pinned SIFT-match intermediates (`match/*.npz`); the photos are only on iLab.
  - 31 number-word rows are not rebound automatically.
  - `GAPS.md` in each group lists the steps that were written from the replicator's notes, because no saved script held them.

## On draft 11 (1af8118, "draft 11 done"): first run, mapped rows only
- **Rebinding:** `rebind.py` maps **921 of 1,305** rows to draft 11. The other 384 sit in rewritten text (new front, S9) and are listed in `reports/LIST_draft11.json` (kind U).
- **Of the 921 mapped rows:**

  | Draft 10 → draft 11 | Rows |
  |---|---:|
  | AGREES → AGREES | 800 |
  | CANNOT → CANNOT | 77 |
  | DIFFERS → AGREES | 9 |
  | DIFFERS → DIFFERS | 28 |
  | AGREES → DIFFERS | 7 |

  - **The 9 fixes now agree:** Table S5 (2 cells) and line 99; Table S4 (5 cells); and line 639, 50.1 → 50.0.
  - **About line 639:** A1's diagnosis had found 50.1 right with the unrounded constant .04074. Draft 11 now prints 50.0, which is what the rounded .0407 gives. Its interval ends moved as well (88.2 → 88.0, 44.7 → 44.6). Please confirm which constant draft 11 means.
  - **The 28 still differing** are mostly rows where draft 10's value was right and a method sentence was the fix (A1 part C), so the twin's other reading still differs by design. Also still differing: line 621 ("within .0005", count) and the 2,295 rows (replicator error).
- **The 7 new differences:**
  - 5 are rebinding errors on rewritten sentences: L93.w2, L287.10, L292.4, L292.5, L505.w4. They are not paper errors.
  - 1 is the HAMMER count. Draft 11 prints **25** runs (all true-camera runs, A2's reading); the twin's primary reading is 23. Consistent.
  - **1 is real, to check:** S1 (draft 11 line 475), "Without DIODE these two become **1.2% [.8, 1.7]**". Draft 10 had 1.1% [.7, 1.7], and the twin gives 1.14 [.74, 1.68].
- **Before the twin can gate draft 11:** the 384 unmapped rows need binding by hand or by an agent (about 1 agent hour), and the numbers that are new in draft 11 need a blind pass of their own.

## Files

| File | What it holds |
|---|---|
| `RULES.md` | The frozen rules, with amendment 1. |
| `groups/*/` | `run.py`, `inputs.json`, `GAPS.md` and the sources of each group. |
| `MANIFEST.json` | The sha256 of every input. |
| `run_twin.py` | The one-command run. |
| `rebind.py` | Maps the frozen rows to another draft. |
| `make_plants.py`, `PLANTS.json` | The planted copy. |
| `check_controls.py`, `reports/CONTROLS.json` | The controls and their result. |
| `reports/TWIN_REPORT_*.json` | The two runs on draft 10. |
| `reports/COMPARE_draft11.json`, `reports/LIST_draft11.json` | The first run on draft 11. |
