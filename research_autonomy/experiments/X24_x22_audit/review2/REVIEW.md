# X24, second review (fresh reviewer, 2026-12-24), after the author applied B1 to B5

No git, cluster, GPU or download. `code/x22/*.py` and `results/x22/log.txt` not opened. No X22 error value printed: only marks, pass/fail, counts and identity fields.

Files here:
- `selftest.log`: `code/selftest.py` without `--io`. ALL PASS (26 checks).
- `sample_redraw.*`: `sample.py` redraws `sample.json` exactly (photos, gate, seeds and sources all equal).
- `check_fixes.*`: G3 on X22's real records, the gate sample against X22's L list, NaN count of the published errors at the gate rows, and extra plants.
- `check_main_scoping.*`: `compare.main` end to end on synthetic errors (real sample identities), one case per gate failure.
- `x22_start_records.log`, `torch_oom.log`.

## The five fixes

**B1. Right and complete.** Cells are keyed `(set, model, cam)`, and OTHER takes all 40 cells. Extra plant on the real records: +.005 on DDAD `unidepth_v2` K only gives OTHER "CLOSE: DDAD/unidepth_v2/K". With pooled cells this was REPRODUCED. ETH3D gives the same. None of the 7 G3 plants tells pooled cells from per-set cells, because with B2 the DDAD +.05 plant would also be "differs" if pooled. Non-blocking: add the +.005 DDAD plant to G3, expecting OTHER CLOSE.

**B2. Right.** `over >= 2` gives "differs". One KITTI drive (2 photos) at +.05 gives NOT REPRODUCED. One photo at +.05 gives CLOSE. A transposed `fed` gives NOT REPRODUCED.

**B3. Right.** I ran `check_main_scoping.log` on synthetic data:

| What fails | Result |
|---|---|
| G0 on one iBims-1 photo | only OTHER loses its mark |
| G0 on one KITTI photo (the id contains '/') | only KITTI loses its mark |
| G1 per-set limit, 2 of 3 iBims-1 cut photos | only OTHER loses its mark |
| G1 per-set limit, HAMMER | only HAMMER loses its mark |
| one cut map missing | every mark is removed |
| a second start record | every mark is removed |
| X22 sha mismatch | every mark is removed |
| summary gate = 39 | every mark is removed |

**B4. Right as code.** `identity()` checks:
- exactly one start record per model;
- the sha of `run.py` and `x24_io.py` against the files beside `compare.py`;
- the two shared files against the pinned SHARED values;
- the index sha.

The pins equal the current repository `code/models.py` and `code/depth_guard.py`. X22's records carry no start records or code hashes (`x22_start_records.log`). So "as X22 ran them" rests on git history alone, and nothing in X22's own output shows it. The RULES should say so.

**B5. Right.** The checks:
- All 40 gate photos are among X22's 179 L photos.
- Each has all 10 X22 L maps, with no `e` null.
- Strata: HAMMER has 7 of 7 places with 2 each. KITTI has 14 photos, exactly every second of X22's 28 sorted drives. The four other sets have 3 each. 2 gate photos are also in the main sample.
- The published errors have no NaN at the gate rows.
- Gate places equal X22's labels.

**G3 on the real X22 records: PASS for all 7 plants.** Each plant can fail:
- "no plant" fails if any X22 W record is missing (G4).
- The shift plants fail if `judge` is wrong.
- The join plants are weak ("not REPRODUCED" also accepts CLOSE) but can still fail.

## BLOCKING

None.

## Non-blocking (in order of value)

1. **Check the cluster's shared code before any GPU time is spent.** `run.py` writes the sha of `$VO/code/ra/models.py` and `depth_guard.py`. If either differs from the pins (a stray edit or a line-ending change), every mark is lost only at compare time, after the 17 minutes, which cannot be repeated. In `prep.py`, hash those two files plus `code/x24/run.py` and `x24_io.py`, and stop on a mismatch.
2. **The deadline stride is fixed at 200 s.** The last deadline is T0 + 1000 s. The kill comes at about job start + 1020 s, and T0 is taken a few seconds after the start, so the margin is about 15 to 18 s. That is enough for one map. For a repeat with a shorter `-t`, models 4 and 5 would be killed by Slurm before their deadlines. *Fix:* pass the budget in seconds as `$3` and use `step = ($3 - 30)/5`.
3. **job.sbatch does not refuse an existing records folder.** A repeat into the same folder writes a second start record, and every mark is then lost. Add `[ -e "$2" ] && { echo "records dir exists"; exit 1; }` before `mkdir`.
4. **The X22 SHA256 check is optional in `compare.py`** (argc 6 skips it). RULES makes it a global gate. Require the 7th argument.
5. **`prep.py` returns 1 on any G0 failure.** Under the scoped G0, one bad photo should not stop step B. Exit non-zero only for G2 or the cap. Otherwise RULES must say that step B goes on when only G0 fails.
6. **Noise-floor lines print only the median and largest |d|.** Also print the count of |d| > .02, since B2 judges W cells on that count.
7. **RULES and code differ in small places:**
   - The camera effect is printed per group; RULES says per set.
   - iBims-1 is left out of the place-label check, though X22 uses the npz place there.
   - G0's `loader_image` check is in the code but not in RULES.
   - RULES names `job.log`, but the job writes `slurm/x24_%j.log`.
   - "even if the job runs slow" assumes 200 s covers a load plus 332 maps. That is about 60 s at X22's rate, so it holds unless the GPU is more than 3 times slower.
8. **OOM path.** `torch.cuda.OutOfMemoryError` exists in torch 2.x as a subclass of RuntimeError (checked on 2.14.1), and `empty_cache()` is safe. Inside the `except` block the traceback still holds the tensors, so the call frees little. That is harmless: they are freed when the block exits. Other CUDA RuntimeErrors (cuBLAS allocation failures) still end that model's process. In that case the job goes on to the next model.
9. `run.py`'s token check runs before the start record. A failure leaves that model with no start record, so every mark is removed through the identity check and G4. That is correct, but it costs one load. A CPU check in prep, as the first review suggested, would catch it earlier.
