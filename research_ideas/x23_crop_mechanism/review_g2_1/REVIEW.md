# Review g2_1: the G2 in-job reference change (X23)

Fresh adversarial review, 2026-12-24. Mac, CPU, `~/.venvs/orin/bin/python` with `PYTHONDONTWRITEBYTECODE=1`, the cv2 stand-in, synthetic data and the fake model only. No git, no cluster, no weights, no downloads. I wrote only into this folder. Nothing else in `x23_crop_mechanism/` was edited.

## What was reviewed
- The changed programs, read in full: `x23_run.py`, `x23_analyze.py`, `x23_selftest.py` and `x23_frames.py` (two comment lines). I also read the diffs against `repair_g2/before/`.
- The read-only references, also read: X17's `steps.py`, `models.py`, and MoGe-2's pinned `forward` and `infer`.
- Hashes:
  - The SHA256 values of the programs I tested match `repair_g2/SHA256SUMS_after`. The `before/` copies match `repair_g2/before/SHA256SUMS`.
  - Before the change, `x23_run.py` and `x23_frames.py` are the files review round 2 hashed.
  - My copies are in `code/`. Their SHA256 values are in `code_SHA256SUMS` and are identical to the folder's `x23_*.py`.
- Tests:
  - `tests/g2_review_tests.py` has 54 checks in groups A to H. It imports the copies and writes to a scratch `work/` folder, which I deleted afterwards.
  - Its log is `logs/review_tests_all.log`.

## Verdict
**No blocking issue.** The change does what the team lead and the lead author asked. Every point of the task holds when tested. The notes below do not block.

## Answers to the seven questions

**1. Does the reference follow X17's own code path, with the same network and no second load? Yes.**
- `X17Ref` builds `steps.Model` with `object.__new__`. Its fields are:
  - `g`: X23's loaded wrapper.
  - `net`: the original bound forward, captured before `Net` replaced it.
  - `kept`: None.
- It calls `steps.Model.__call__` with `control=False`, so `infer()` runs for U and K only, with `apply_mask=False` and `use_fp16=False`.
- `x17_ref_setting` uses `steps.settings` on the X17 frames that `build()` made, then `models.fov_from_K(K, g.shape[1])` and `steps.line(d, ok, g)` with no window, as X17's `main` does.
- A1: with `steps.Model.__init__` and `models.load` both patched to raise, a dry run still exits 0.
- A4: on the non-fake `Net` path, with `models.load` patched to a counting fake, there is one load for the whole run.
- A2: an independent rerun matches the in-job reference rows exactly, in every field. The rerun used:
  - a fresh `steps.frames` on a fresh reading;
  - `steps.settings`, so Lp gets X17's own tokens;
  - a separate `Model` on a separate fake;
  - `line`.
- A3: T36 and Lp as fed are X23's T and L inputs, bit for bit, with the same tokens.
- Against X17's stored records on disk:
  - The kitti40 ids equal the ids in X17's records.
  - X17's stored Lp tokens equal `round(3600 x 375 x 750 / (H x W))` on all 40 photos.
  - So in a real run the cross-GPU description will find its matches.

**2. Can the forward swap or the mask-head hook contaminate the arms or the reference? No. X23's wrapper is always restored.**
- D1: reference passes put before, between and after X23's arms (Lp between T and L; T36 and Lp before HC) leave every arm record and map equal to those of a reference-free `Net`.
- D2: I made the reference call raise at three points:
  - in forward;
  - in `depth_guard.check` on the K camera, after the forward output was kept;
  - with a `KeyboardInterrupt` inside `infer()`.
- In all three cases afterwards:
  - the model's forward is `Net.once` again;
  - `Net.kept`, `kept_low` and `low` and X17's `kept` are all None;
  - X23's next T pass is unchanged, record and map.
- D3: an exception in `steps.line`, after the call, comes when the swap is already undone.
- D6: the network still has one hook; X17Ref adds none.
- The hook only writes `Net.low`. `Net.once` clears `low` before X23's own forward and asserts that it fired. The `finally` block clears it again after the reference.
- MoGe-2's `forward` makes new tensors from the head output (`interpolate`, `sigmoid`), so nothing that is stored gets changed in place.

**3. Can G2 fail? Yes. It does not depend on the GPU name.**

The selftest already plants faults in the records: T 'new' U .001 off, L fov U .1 degree off, L 'new' K .0006 off, a missing line, and no lines at all. My tests add faults planted in the code, each in a 3-photo dry run:

| Planted fault | G2 |
|---|---|
| None | holds; every gate holds |
| L fed with Lp tokens + 1 | fails (6 pairs of another tokens) |
| T + 1 grey level | fails |
| T given the photo's K instead of the turned frame's K | fails (T 'new' K, every photo) |
| `infer()` with `apply_mask=True` in X23's Net | fails (L 'new' K .00065) |
| L made from T resampled on L's grid, not the loader's turn | fails on 2 of 3 photos |
| a fake whose map moves by a relative 2e-3 from pass to pass | fails |
| the same at 1e-6 | holds |
| T rolled by 1 pixel | **holds** ('new' .00031 U, .00041 K); see note 2 |

- Record-level edge cases (group H) also behave:
  - fov U +.051 degree on one photo fails; +.049 degree on every photo holds;
  - a NaN on either side fails;
  - Lp tokens -1, or T36 fed at another size, fails as a missing pair;
  - K's fov is not compared, as specified;
  - duplicated reference lines are counted once.
- C8: with every GPU field and the run start record renamed to A6000, RTX 4500 Ada or cpu, G2 gives the same verdict and the same text.
- C9: the source of `gates()` holds no GPU condition.

**4. Is the cross-GPU description correct and clearly not a gate? Yes. Nothing functional depends on rlab7 or the A6000.**

I tested it against X17's real stored records file (E1 to E4: 40 photos, 160 T36 and Lp rows):
- With planted in-job rows .0002 away in 'new' and .0001 degree in fov: all rows match; the middle and the largest equal the planted value; 0 of 40 photos are beyond.
- With one photo .0007 away in 'new' and .06 degree in fov: 1 of 40 is beyond in each quantity.
- A NaN is shown and counted as beyond.
- A row with other tokens is counted as missing.

It is never a gate:
- E5: with the stored records absent, equal, or off by 5 in 'new' and 30 degrees in fov, the gate results are the same.
- It prints after G6, under a heading that says "a description, not a gate", with the tolerances, the GPU name and the torch and CUDA versions.
- E6: `run()`'s exit code is `all(G)`.

`X17_GPU` appears only in that heading and as a label in the selftest.

**5. ID. Yes: no model pass, G3 is judged on the input, and nothing still expects ID maps or ID records. 12 passes per photo, 480 in all.**
- F1: ID has no map and one input-only line per photo.
- F2: no estimand has an ID entry, and `WIN_ARMS` and `TGRID` (in both files) have no ID.
- F4: with ID's input planted one bit off, G3 fails and G2 holds.
- F5: `--verify` exits 0. With a planted `00_ID.npz` it exits 5 (a map without a record).
- F6: the analysis CLI runs and prints no "ID - T".
- F7: `complete()` treats a photo as incomplete when its ID line or one reference line is missing.
- F3 and F8: the DONE record and the log give 12 per photo. The constants give 10 arms + 2 = 12, 480 for 40 photos, and a default hard stop of 240 s.
- One stale count, in NOTES only: see note 7.

**6. Hard stop and atomic photo completion: both hold, and `--verify` works after a hard stop.**
- G1 used fixed times of 1 s per arm pass and 30 s per reference pass, with a limit of 85 s:
  - the run stops before "X17 reference Lp" of photo 1, with exit 3;
  - 110 s were used, 90 s of them reference, in 23 passes.
- G2: only photo 0 is written (11 arm lines, 4 reference lines and 10 final maps), and no `.part` file is left.
- G3: `--verify` exits 0 and reads 10 maps.
- G4 and G5, the resume:
  - it finishes;
  - each photo has exactly 15 lines, with no duplicates;
  - G2 holds, and there are 2 start records;
  - `--verify` exits 0 on 30 maps.
- G6: a stop at an arm writes nothing.
- D4 and D5: a reference that raises inside `run()` leaves no line and no final map. The next start removes the `.part` files and finishes.

**7. Full self-test, rerun from a copy.**
- Command, run in `review_g2_1/code`: `PYTHONDONTWRITEBYTECODE=1 ~/.venvs/orin/bin/python x23_selftest.py`.
- Result: **158 of 158 checks pass, exit 0, 276 s.** Log: `logs/selftest_full.log`.
- I matched the check lines before and after on their first 60 characters, with digits masked. 125 of the 127 checks from before the change are still there; only numbers changed, for example 110 to 100 maps. The 2 that are gone are the A6000 / H100 G2 pair. As the task asked, the A6000 / RTX 4500 Ada pair replaced it, and that pair now fails on both GPU names.
- The count works out: 127 - 2 + 33 new = 158.

## Notes (not blocking)
1. **What G2 can still see.** X23's T and L arms and the reference use the same arrays (B2), the same network and the same `line`.
   - So G2 checks two things: that X23's `Net` wrapper matches X17's Model call, and that the network gives the same result twice.
   - It cannot see a fault shared by both paths: the loader or `steps.frames`, the weights, or MoGe's code. Those are covered elsewhere: G1 checks the photo's sha, `Net` asserts the weights' sha, and the code is pinned.
   - The only comparison with X17's published numbers is now the cross-GPU description, and RULES gives it no consequence. If the lead author wants to say in advance how a large cross-GPU difference will be read, RULES is the place. The design was decided; this only names its reach.
   - B1 shows that `build()` and the 10 passes do not change the frames the reference uses.
2. **Sensitivity.** On the fake, rolling T by one pixel moves 'new' by .00031 in U and .00041 in K, below .0005, so G2 holds.
   - This cannot happen without a code change, because T is X17's own array.
   - How sensitive the real network is: not measured.
3. **Self-test coverage.** The selftest plants G2 faults in the records only. Code-level faults are worth adding:
   - wrong Lp tokens;
   - `apply_mask=True`;
   - the wrong K;
   - a non-deterministic fake.
   Each takes a 3-photo dry run (about 10 s). A resume after a hard stop inside the reference is also not in the selftest; my G1 to G5 cover it.
4. **`--verify` and records without a map.** `--verify` prints the number of records of model-fed arms that have no map, but does not fail on them. This follows the RULES text.
   - Such records arise if the process is killed between the one write of a photo's lines and the renaming of its `.part` files. That window existed before the change.
5. **A truncated last line in `records.jsonl`** makes `complete()` and `x23_analyze._rows` raise.
   - This can happen if the job is killed during a photo's write.
   - It was there before the change; the 4 extra lines per photo make the write a little longer.
   - The 240 s hard stop is well inside the 9-minute Slurm limit, so the risk is small.
6. **`gates()` raises instead of reporting a failure** in two cases (both there before the change):
   - an arm line missing for a photo raises `KeyError` in G5 and G6;
   - zero photos raises `ZeroDivisionError` in G6.
   - `complete()` prevents partial photos in a normal run.
   - Separately, when pairs are missing, G2's text says "0 of N photos fail" next to "k pairs missing" while G2 fails. Clear enough, but the wording could mislead.
7. **Small stale or cosmetic items.**
   - In NOTES, the Files table still says the selftest has "119 checks"; it now has 158.
   - Choices 9-11 and 14 are left as history, marked replaced in the header.
   - The dry run's cross-GPU heading names "rlab7, NVIDIA RTX A6000", although the records it stands in for come from the fake.
   - The cross-GPU "middle" pools the T36 and Lp lines (2 per photo); the counts are also given by setting. A NaN makes the middle NaN, which keeps it visible.
8. **The 240 s hard stop has not been measured on ilab3's RTX 4500 Ada.**
   - X17's log on the A6000 shows 0.36 s for a 3,600-token forward pass with both cameras, after warm-up. X17 ran 440 settings in 152 s by the clock.
   - X23 now has 480 passes, 7 of 12 per photo at 3,600 tokens, with 3 `infer()` calls per arm pass. P2 and P43 have up to 2.5 times T's pixels.
   - RULES expects 175 s. If the hard stop trips, RULES section 7 already says what happens.

## Files
- `REVIEW.md`: this file.
- `tests/g2_review_tests.py`: the 54 review checks (`python g2_review_tests.py [A..H]`, with `X23_RA`, `X23_MOGE` and `X23_UTILS3D` set, because the copies live one folder deeper).
- `code/`: the copies of the programs. `code_SHA256SUMS` holds their hashes. `code/selftest_out/` holds the self-test's dry-run logs.
- `logs/selftest_full.log`: the full self-test, 158 of 158 checks.
- `logs/review_tests_all.log`: 54 of 54 checks.
- `logs/cli_dry_shape.log`: a CLI dry run, with the printed gates and both descriptions.
- `logs/selftest_dry_shape.log`: the shape dry run inside the self-test.
