# X34c pre-freeze review

- **Date:** 2026-12-25. **Reviewer:** a fresh agent. Read-only, apart from this file.
- **Read:** BRIEF.md, RULES.md, code/x34c.py (sha256 b33c5f1ab62f7cbd35c5b474d70b7b622c2fea0d1fbe78e02900c401723356f7), code/analyze_c.py (sha256 8d51f4cad7e7ebde5c9408bd5b2f18fc6c2be281559b686369a8ca6c46637b43), selftest_c.py, job_c.sbatch, frozen.sha256. I also read the parts of x32b.py, x34b.py, analyze_b.py, x34_copy.py, x32.py, x35.py and diag.py that X34c uses. Background: DISTILL_RECIPE_v3.md, the X32b addendum RESULT.md, X34b RULES §3–5 and RESULT, and the X34b and X32b run logs (timings only).
- **Selftest:** ran locally with `~/.venvs/orin`. All 27 checks passed.

## Checked, no defect found
- **v4 loop:** `distil_v4` is the same as `diag.distil_diag` variant (ii). It has the same groups, AdamW (0.9, 0.999), eps 1e-8, no decay, lr 3e-5 × `lr_factor(t, len(order))`, clip over the small tensors only, and bf16 autocast. The only additions are probes, which change no state. The selftest shows the two are equal bit for bit.
- **What trains:** only the 240 small tensors (368,640 numbers). A, B, the W buffers and everything outside the blocks stay frozen, and this is checked.
- **Removed entries:** the removed qkv-bias and fc1-bias rows are trainable. Their gradient is exactly 0, because the matching proj and fc2 columns are zero and B is 0. With zero gradient and no decay, AdamW leaves them at 0, and G4 re-counts them.
- **Photos:** the pool, probe and test set are disjoint by place ID, and DIODE is dropped (verified on sample_b.json). The teacher is the fp32 full model with the original blocks. Mirrored inputs use the photo's own fov. The depth truth is dropped right after loading.
- **Mark:** it uses `analyze_b`'s own load, Pool, mark and MIN_DONE, with the same seed, thresholds and NOT DECIDED cases. NOT READ is decided before the completion check. The smoke run is excluded.
- **Records:** done.json is written atomically. The smoke run is quiet and writes no records.

## Findings
1. **should fix: the GPU is not pinned, and nothing checks that the card supports bf16.** (x34c.py:190-198; job_c.sbatch; RULES §6 l.184-192)
   - **What is wrong:**
     - The Slurm limit and the hard stop are set from the smoke's timings, but the main run may land on another card.
     - This repo's runs used an RTX A4000 (X34b) and an RTX 4500 Ada (X32b, pinned with `-w ilab3`). That is where variant (ii) was certified. These cards differ in speed by roughly a factor of two.
     - On a card without native bf16 (compute capability < 8.0), `torch.autocast(bfloat16)` will, depending on the PyTorch version, either stop with a RuntimeError or run bf16 through slow emulation. Recipe v4's precision and timing would then no longer be the ones certified.
   - **Fix:**
     - In G0, stop unless `torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()`.
     - Run the main job on the smoke's node (`sbatch -w <node>`), or add `--expect-gpu "<name>"` and stop if `get_device_name` differs.
     - Say this in RULES §6.
2. **minor: training is outside the hard stop, and there is no rule for when the smoke shows the run will not fit.** (x34c.py:297-318 vs 350; RULES §6 l.192-194)
   - **What is wrong:**
     - The hard stop is checked only in pass 1.
     - Measured rates suggest the run is tight:
       - X34b ran two ViT-L arms at 608 photos in 805 s on the A4000 (pass 2), so about 24 min for all 1,100 photos.
       - X32b took 21-22 s per 50 steps on a 4500 Ada, on 750×375 frames.
     - So 1,300 steps plus teacher caching plus pass 1 could come close to a limit of ≤ 50 min on an A4000.
     - If training overruns, pass 1 does 0 photos, the verdict is NOT DECIDED, and the budget is spent.
   - **Fix:** add a launch rule to RULES §6, decided before the smoke result. From the smoke, project when training ends plus the time for half of every set in pass 1. Launch only if that fits inside the hard stop with a margin. Otherwise report to the lead and do not launch.
3. **minor (disclosure): the training frame differs from the one v4 was certified on.** (RULES §3 l.120-121, §8)
   - **What is wrong:**
     - v3 and the F-diagnosis trained and probed on MoGe-loader 750×375 KITTI cuts (DISTILL_RECIPE_v3.md l.31).
     - X34c uses whole stored photos of three datasets at mixed sizes.
     - The addendum's 0.000021 and τ's anchor (X34's 0.0133) were measured on the cut frame.
   - **Fix:** add this under "Difference from v3" and in §8. Here v4 is certified by this run's own F control, not by the addendum's number.
4. **minor: a non-zero removed entry crashes the job instead of stopping it at G4.** (x34c.py:81, 330)
   - **What is wrong:**
     - `zero_count` raises an AssertionError on a non-zero removed entry.
     - So G4 never reaches its `write_done(stopped='G4')` path, which RULES §5 describes.
     - The verdict is still NOT DECIDED, but the reason appears only in a traceback.
   - **Fix:** around the line-330 call, catch AssertionError, set `nz2 = -1`, and continue into the existing STOP G4 branch.
5. **minor: the X34b rows printed beside the result change if this run is cut by time.** (analyze_c.py:64-74)
   - **What is wrong:**
     - These rows include 'W-F (untrained, X34b) / full (X34b)' and 'ViT-B (X34b) / full (X34b)'.
     - They are computed on the photos common to X34b's records and this run's records.
     - If pass 1 is cut by time, they no longer equal X34b's published 1.224 and 1.149.
   - **Fix:** label them "on the photos done in this run", or also print X34b's full-coverage values. The verdict is not affected.
6. **minor (disclosure): NYUv2 places are separated by ID only.** (RULES §2 l.85, §8 l.209)
   - **What is wrong:**
     - NYUv2 places are X22's numeric place IDs, which group consecutive test images.
     - Nobody has checked whether one physical room can appear under two IDs (NYU revisits).
     - The 8 DDAD dev scenes share cities and the camera rig with the test scenes.
   - **Fix:** add to §8 that the in-pool r_s may be flattered by more than "different places". The in-pool versus other-four split is the check.
7. **minor (wording): two sentences in the rules do not match the code.** (RULES §3 l.116; §6 l.188)
   - **What is wrong:**
     - The warm-up does not start at 0. `lr_factor` gives (t+1)/50, so the first step already uses 1/50 of the rate.
     - The smoke run does not exercise "every gate". W-F's own step-50 gate is never reached, because W-F runs only 20 steps there. Only F's gate runs.
   - **Fix:** correct both sentences.
8. **minor: the teacher targets stay in GPU memory through pass 1.** (x34c.py:274-275, 345)
   - **What is wrong:** `cache` and `probe_set`, about 1 GB of whole-photo targets, are kept on the GPU during pass 1.
   - **Fix:** run `del cache, probe_set; torch.cuda.empty_cache()` before pass 1, for headroom on a 16 GB card.

**freeze: yes after fixes** (finding 1; findings 2-8 are small wording or code changes and do not change the design or the mark).
