# X35 pre-freeze review (one fresh reviewer, 2026-12-25) and what was done

The reviewer read RULES.md, the code, the x32 functions X35 uses, X32 RULES §0/4/5/8 and the DINOv2 block/attention code. They ran `selftest.py` once (44/44 then). No GPU, no number.

- **Verdict:** "freeze: yes after fixes".
- **Found sound:**
  - LPos with functional_call matches DINOv2's Block eval branch; G1b and G3 were 0.0 on the GPU.
  - feedback_seq always maps to a kept block; stacking equals the sum; the counts give 25.018 %.
  - Every arm gets the same training order, steps, initialization, learning rate, schedule and precision.
  - No held-out or 09-26 drive is used in training, and the training depth is deleted.
  - Gradients reach the deltas and scalars.
  - The mark order and interval directions are right; NOT DECIDED is given on cut-off runs.
  - Memory is about 11 of 22 GiB.

Each finding (severity) and what was done:
1. **(major) S-F stacked all 7 deltas on block 0 (one rank-735 delta).** This departs from the brief's "neighbouring blocks", and with Adam it gives that block about 7× the per-step change, so S-F could train badly. That would favour PASS.
   Done: each removed position's delta goes on its own nearest kept block (L-F's 1–7 → 0, 8–13; a single j → j−1). `skip_targets`; RULES §2; selftest.
2. **(major) The control's distance counted M′'s own bad pixels at 1e-3 m**, which would give it a floor training cannot remove, so CONTROL FAILED could void the run.
   Done: `log_disc` leaves out the reference's bad pixels, for the control and for d_ref alike. M′'s bad fraction is reported. RULES §4; selftest.
3. **(minor) The loss dropped the pixels where the student's depth is ≤ 0**, which evaluation scores at 1e-3 m.
   Done: soft log (ln above 0.1 m, its tangent below). The fraction below 0.1 m is logged. Shared recipe updated. Selftest checks values and gradients.
4. **(minor) Skipped steps were not used in the marks; a skipped step on a multiple of 50 dropped its log line.**
   Done: NOT DECIDED if a verdict arm or the control skips more than 2 % of N (`analyze.py --plan plan.json`). Logging now runs every 50 steps regardless. Selftest case added.
5. **(minor) The control's bar (distance halved) was weaker than "recover the error".**
   Done: it must also recover ≥ 0.5 of M′'s error gap with its interval above 0, or reach an upper bound of after/M′ AbsRel_K ≤ 1.10. Selftest cases for both outcomes.
6. **(minor) Nothing showed that the skip arms' deltas moved.**
   Done: ‖B A‖_F per position goes into plan.json, and a toy distillation of a skip arm is in the selftest.
7. **(minor) restore() checked only the 96 matrices.** Done: the whole state dict is compared bit for bit after every arm.
8. **(minor) G0c was silently skipped without --x32-fisher.** Done: it is required in the main run.
9. **(minor) The probe ran an earlier x35.py, and only x32.py and sample.json were pinned.**
   Done:
   - both probes' x35 hashes are recorded in RULES §3a;
   - probe2 ran the post-review code;
   - `job.sbatch` checks the frozen sha256 of x35.py and analyze.py before it starts.
10. **(minor) The 165/200 counts were not asserted.** Done: gate G0d.
11. **(minor) K2's interval covers drive noise only, not the spread between random draws.** Done: said in RULES §5 beside K2, with the seeds' values printed.

**Added at the same time, at the team lead's request** (after X32's result, before any X35 number):
- the description arm L-C, blocks chosen by X33's removal cost on the 64 calibration photos. The pass uses a replayed prefix, with gate G4 checking it is exact;
- the shared recipe `DISTILL_RECIPE.md`, with N = 1300.

probe2 (gates and timings only) ran this code: G4 = 0.0.

Selftest after the repairs: 54 checks, all pass.

## Round 2 (same reviewer, after the repairs)
- **Verdict:** "freeze: yes, once code/frozen.sha256 is added in the freeze commit". The reviewer checked:
  - fixes 1–11;
  - L-C and G4;
  - the timing (≈ 77 min against the 82/86 min limits);
  - that the recipe matches the code;
  - that x35.py is the file probe2 ran.
  The selftest passed 54/54.
- **What was done for each point:**
  1. **(blocker, fails safe)** frozen.sha256 was missing. Done: added in the freeze commit and copied to the cluster with the code.
  2. **(minor)** A run that stops after the last verdict records but before plan.json is written could still be given a mark. Done: NOT DECIDED unless CTRL and all 6 verdict arms are in plan.json's `arms_done`.
  3. **(minor)** The control's ratio branch was empty when M′ is worse than the student's start. Done: it is two-sided, so the interval of after/M′ must lie inside [0.90, 1.10].
  4. **(wording)** RULES §3a: x35.py is unchanged since probe2. Done.
- **Selftest:** 57 checks, all pass.
