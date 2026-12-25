# A1b RESULT: the paper's base data equals its public source. PASS

2026-12-25, approved by the team lead (A1b brief). CPU only. The download is on iLab only.

**Verdict: PASS.** I recomputed all 44 × 4,325 per-photo size errors from the public DIMED files with the stored program's definition. Every one equals the value in `research_autonomy/results/dimed_errors/errors_44runs.npz` (sha256 `3a4c1fb5…ce04e`), after the locked-ETH3D exclusion.

- Largest absolute difference: 2.2e-16. That is float rounding; the tolerance was 1e-6.
- Mismatches: 0 of 190,300 values.

## Source
- **Dataset:** Hugging Face `hljiang/DIMED`, the per-image release named by [1] (arXiv 2611.20518). It is public and not gated (`gated: false`), licence CC BY 4.0, so there was no form, account or click-through.
- **Revision:** pinned at `4e0fb8cb6f5b54ff21c3d92fbbaa3e3c1471870c`. This is the commit named in the npz README, and it is also the dataset's current head (last modified 2026-12-09).
- **Downloaded:** only `results/main/<run>/<set>.jsonl`. That is 308 files and 167,819,820 bytes, against a cap of 5 GB, and every size matches the listing.
- **Location:** iLab, `/common/users/<ilab user>/A1b_dimed/4e0fb8cb…/results/main/`. It is left in place.
- **Log:** `DOWNLOAD_LOG.json` gives the URL, size, sha256 and git oid of every file. A copy is here; the iLab copy has sha256 `fd0a9e38…dec3f`.

## Method (`fetch_dimed.py`, `compare_public.py`, run on iLab with Python 3.12 and numpy 1.26)
1. **Definition**, as in `code/dimed_store.py` (unpack writes `metric_scale = exp(-e)`) and in `X6_claim1/LINES_SPEC.md`:
   - e = −ln(metric_scale), per photo;
   - photos keyed by set and file name;
   - the three locked ETH3D scenes (delivery_area, pipes, terrace) dropped by name.
2. **Checks before comparing:**
   - Runs: the public set has the same 44 runs as the npz.
   - Records: 190,300 after dropping the locked scenes, with no duplicates; 3,564 locked records were dropped (81 photos × 44 runs).
   - Photos: the public set after the lock has 4,325, the npz has 4,325, and the two sets are identical.
   - Locked photos in the npz: 0. Missing cells: 0. NaN in the npz: 0.
3. **Comparison:** stored against recomputed, cell by cell, with tolerance 1e-6, a NaN counting as a mismatch. Result: 0 mismatches, largest difference 2.2e-16.
4. **Positive control** (planted in a copy of the stored matrix, compared by the same function): UniK3D-L shifted by +2e-6 on all 4,325 photos, and MoGe-2 with true camera shifted by +1e-3 on one HAMMER photo (scene10_traj1_1/000170). The comparison flagged exactly those 4,326 cells and no others. Passed.

## Files

| File | What it holds |
|---|---|
| `fetch_dimed.py` | Downloads the files and writes the log. |
| `compare_public.py` | Recomputes the errors, compares them and runs the positive control. |
| `DOWNLOAD_LOG.json` | URL, size and sha256 of every file. |
| `compare_report.json` | Counts, per-run largest differences and the positive control. |

## Limits
- **One field only.** This checks the stored size errors against the public `metric_scale` field. It does not check DIMED's own computation of `metric_scale` from its predictions, which are not public in this release, nor the AbsRel and delta1 fields, which the npz does not keep.
- **Naming.** As the A1 audit found (L651), two of the 44 public runs that exist only with the true camera carry no `_withK` suffix: `metric3d_v2` and `metricanything_depthmap`. The npz keeps DIMED's names as they are; programs must not infer the camera from the suffix.
