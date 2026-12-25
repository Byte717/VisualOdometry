# X31b: X31's frozen method on the makers' own DIODE files. Amendment, written before any makers' depth value is opened
2026-12-25. **Approved by the team lead** (message of 2026-12-25 after X31's result): "APPROVED, X31b: run your frozen method on the makers' `*_depth.npy` (indoor val)". The conditions: ≤ .7 CPU h, no new download, the amendment committed first, then one run. A blind recount runs only if the answer is RAY, MISCODED or the makers'-lens signature. All numbers [E].

X31's `RULES.md` (sha256 f8944380…4367) stays binding for everything not changed here:
- the model stored = z_axis·(1+ρ²)^(γ/2);
- X15's pairs and matching;
- the per-pair estimator: cap 1,500, 3 x 3 rule, Theil-Sen, the drops (n < 30, x spread < .02, residual > .005);
- the scene redraws, the marks, the mechanism rule, and the controls 4.1 and 4.3.

`axray.py` is imported unchanged by `x31b.py`.

## What was known before writing
- X31: MoGe's copy (`depth.png` through the pinned loader) is AXIS, γ .0008 [.0006, .0009].
- The online answers, read after X31's result:
  - the makers never state axis or ray (their recipe hints at ray; inference);
  - MoGe never published its DIODE writer, and says only "edge depth removed, field of view corrected to 42.3° x 32.4°".
- The makers' archive: `val.tar.gz`, MIT, fetched by LS1 on ilab3. It is 2,774,625,282 bytes, md5 5c895d09… (the devkit's value), sha256 8e847e09… (`context/online/LS1_DOWNLOAD_LOG.md`).
- Read from headers and names only:
  - per photo `<name>.png` (RGB), `<name>_depth.npy` (768 x 1024 x 1, float32) and `<name>_depth_mask.npy` (768 x 1024, float32);
  - indoor val: 325 photos, 3 scenes (19, 20, 21), 291 decisive pairs (183 sideways, 108 tilt);
  - outdoor val: 446 photos, 3 scenes.
- `x31b.py` was tested on the Mac on made-up data only (one scan rewritten in the makers' layout):
  - γ = 0 / 1 / −1 → AXIS / RAY / MISCODED;
  - the makers'-lens plant: −1.091 pooled, side − tilt −.205;
  - the free fit gave 1336.8 / 1322.0, so the measured lens was chosen;
  - against the same truth written as a MoGe PNG, the ratio slope was 0.

## Changes for X31b
1. **Input and reader.** `run_b.sh` extracts `val/` from LS1's archive (md5 checked first) into this run's own scratch, `ilab3:/freespace/local/$USER/x31b`, and deletes it at the end. The reader is the makers' file as stored:
   - depth = `*_depth.npy` squeezed to 768 x 1024;
   - valid = `*_depth_mask.npy` > 0, finite and > 0;
   - DEPTH_GUARD on the photo's size.

   No MoGe loader reads the npy, so **the verdict is the raw reader's mark**. A sha256 digest of the per-file hashes (photo, depth and mask of every name) is printed.
2. **Pairs and matches.** X15's rule on the 325 indoor names of X15's `names.txt`. The matches use X15's code (`lens.feats`, `lens.match`) on the **makers' PNG photos**.
3. **Lens.** X15's free fit (`lens.free`: one f and the turn, no names used) on every matched pair.
   - If the median f of the sideways pairs is within 2% of 1336 and that of the tilt pairs within 2% of 1321, the regressor and the copies use the measured lens 1336 / 1321.
   - Otherwise they use the two free-fit medians.
   - **Printed both ways**, with a mark each: γ with the makers' lens 886.81 / 927.06 and with MoGe's stored 1321.38 / 1321.74. Expected under AXIS: about .52 and .02 (X31); under RAY: 1 with any lens, since y = 0.
4. **Minimum for a mark:** 100 usable pairs from **3** scenes. Indoor val has only 3; X31 asked for 4.
5. **Made-up gate (npy reader), before the makers' truth is opened.** X31's made-up k0 scans (3 scans, 96 pairs), rewritten in the makers' layout (PNG photo, npy depth, npy mask). Pass, as X31 §5:
   - γ = 0, 1, −1 give AXIS, RAY, MISCODED, with ≥ 50 pairs, ≥ 95% within .1 and |side − tilt| ≤ .1;
   - the makers'-lens plant shows side − tilt ≤ −.15;
   - the ±1 copies pass at ≥ 95%;
   - the lens rule picks the measured lens.

   The made-up MoGe-layout copy is passed as the "MoGe root", so the side comparison (item 6) also runs once on made-up data before the real truth; its expected slope is 0. X31's k1 cases are not repeated: they test the estimator, which is unchanged and passed in X31. On failure the run stops (exit 8). If the gate uses more than 10 CPU minutes, the run stops before the makers' truth (exit 6).
6. **Printed beside the verdict, no vote: the makers' files against MoGe's copy**, per photo, on the same pixel grid:
   - the median grey difference of the two photos (a check that they are the same pictures);
   - counts of pixels valid in only one of the two;
   - the median of ln(npy / png) and its slope against ½ ln(1+ρ²), from the medians of 20 quantile bins.

   Slope 1 would mean MoGe turned range into axis depth; 0 means it did not. An error in this comparison is recorded and never stops the run. **Consistency check:** the npy's turn γ should equal .0008 + the median slope within .1; a miss is flagged.
7. **Outdoor val (446 photos), secondary, no vote.** Same method. It runs only if the CPU used so far plus its projected cost fits in .7 h. The projection is 1,500 CPU s, from X31's outdoor scans with the loader reads replaced by the free fit and the comparison.

## What each result means
| Verdict (indoor npy) | Meaning |
|---|---|
| AXIS | The makers' files hold axis depth, as MoGe's copy does. Code that reads the npy as z-depth (the V2–V5 archive, other groups' loaders) is right on this point. Its lens is a separate matter (X15, LS1). |
| RAY | The makers store range along the ray; MoGe's copy must have converted it. Any evaluation that reads the npy as z-depth scores truth that is too far by √(1+ρ²), so e is about −.037 on average for a model that predicts axis depth (with the true lens). This is a benchmark-practice finding, and the list of affected code goes to the team lead and the main lead. |
| MISCODED, or the makers'-lens signature | Reported with the mechanism rule, and sent on as for RAY. |
| UNCLEAR | Reported with the failed condition. |

## Budget and process
- ilab3 CPU, `nice -n 19`, 1 thread per process, at most 4 processes. **≤ .7 CPU h**, estimated at about .1 h for the gate and indoor, plus about .35 h for outdoor.
- No download. Scratch: about 6 GB, deleted at the end, also on an early exit.
- One reviewer, per the token rule. It found no blocker and six minor points, all applied before the freeze:
  - the tar exit code and the count of 771 depth files are checked;
  - the run refuses to start over old outputs;
  - the verdict runs only if the indoor run succeeded;
  - the gate exercises the comparison;
  - the outdoor CPU projection;
  - `done.txt` is written on every exit;
  - the full freeze list.
- One run; no change after it. Exit codes: 3 indoor failed, 4 old outputs, 5 wrong host, 6 gate over 10 min, 7 extraction, 8 gate failed, 9 hashes.
- Files: `x31b.py`, `run_b.sh`, `FROZEN_b.sha256` (with `axray.py` and X15's `lens.py` and `names.txt`), outputs in `out_b/`.
