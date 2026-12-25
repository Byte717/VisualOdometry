# X32 pre-freeze review (one fresh reviewer, 2026-12-25) and what was done

The reviewer read RULES.md, BRIEF.md and all of code/, plus the pinned MoGe code. They ran only selftest.py (36/36 then).
- **Verdict:** "freeze: yes after fixes (1–3 must land before the run; 4–14 are cheap)".
- **Checked and found sound:** the step-0 reading (loop = tie; B is the owner's loop, B′ description only); own-family controls; condition 3; the drive/day split; the parameter counts; the model plumbing (`Once`, inference tensors, in-place ops, `k_depth` against `infer()`'s K path).

Each finding (severity) and what was done:
1. **(major) Uniform SVD at this cut may wreck the model, so A vs C would only compare broken models, and a KILL from it would say nothing.**
   Done: an "informative" floor. A family whose uniform arm has AbsRel_K ≥ 3× full, or > 1 % bad K pixels, can neither pass nor count toward a kill; KILL needs both families informative. New outcome UNINFORMATIVE. RULES §5.
   I chose 3× rather than the suggested 2×, so that a moderately degraded loop family stays informative; the reason is stated in §5.
2. **(major) The taps (5, 11, 17, 23) confound B: the old C_B (3, 7, …, 23) removed taps 11 and 23.**
   Done:
   - C_B = (2, 6, 10, 14, 18, 22), which removes no tap;
   - gate G0b checks `intermediate_layers` = (5, 11, 17, 23);
   - the taps removed by each arm, and the taps' low-rank fractions, are printed;
   - the limit is stated in §5. E_B stays random over 1–23 (the owner's "random"), with its tap hits printed.
3. **(major) A run cut off by Slurm would crash `analyze.py`.**
   Done:
   - `load` skips lines that do not parse;
   - `complete` drops and names arms whose photo ids differ from full's;
   - x32.py flushes after every photo, and stops before an arm when the elapsed time plus 1.2 × the last arm's time would pass the hard stop. Selftest case added.
4. **(minor) The Fisher pass detached the shift, so a uniform z change counted as gradient.**
   Done: `implicit_shift` keeps MoGe's solver value and adds the implicit-function gradient of MoGe's own objective on the same downsampled points. Selftest checks it against finite differences of an exact solve (agrees to about 1e-6), against MoGe's solver value, and against the exact −1 response to a uniform z change.
5. **(minor) A, D_A and E_A share one concentrated profile, while C spreads the cut.**
   Done: D − mean(E) with its interval is printed for both families, and the confound is stated in §5.
6. **(minor) KILL counted "below mean(E) but above one seed" as within noise; X falls below all 3 seeds by chance with probability 1/4.**
   Done: KILL now needs the X − mean(E) interval to include 0 or lie above it, for both families; anything in between is NEITHER. The 1/4 is stated. Selftest case added.
7. **(minor) "≥ 25 %" wording.**
   Done: cuts are printed against the backbone, the encoder module and the whole model, and §3 says the write-up will not claim ≥ 25 %.
8. **(minor) "Little loss" was untested.**
   Done: a descriptive X/full ratio with its interval; it is called little loss only if the upper bound is ≤ 1.10.
9. **(minor) G0 did not check the sample sha.** Done: it is asserted.
10. **(minor) Append mode could mix runs.** Done: a folder that already holds records.jsonl is refused, and the file is opened with 'w'.
11. **(minor) No check that restore worked.** Done: the weights and block list are checked bit-identical after every arm.
12. **(minor) Possible out-of-memory in the Fisher pass.** Done: the job runs on ilab3 (RTX 4500 Ada, 24 GB; the size is printed). On out-of-memory the pass restarts once with checkpointed blocks (same values), and this is logged.
13. **(minor) The table had no protocol label.** Done: the protocol line is printed with the table and with each verdict block.
14. **(minor) The files must move to research_autonomy/experiments/X32_backward_threading/ and be committed before the run.** Done at the freeze.

Selftest after the repairs: 44 checks, all pass.

## Round 2 (same reviewer, after the repairs)
- **Verdict:** "the 14 fixes are correct, match RULES … freeze: yes". The selftest ran 44/44 ok on their side.
- **Implicit shift:** confirmed. The value is unchanged; only the gradient gains the shift path.
- **Verdict logic:** no hole found.
- **Minor, done:** a family whose X and all three E seeds are ≥ 3× full is also uninformative, because then the profile wrecks every ordering (RULES §5; selftest case added, 45 checks).
- **Minor, done at the freeze:** the files are moved to research_autonomy/experiments/X32_backward_threading/. The job runs from the cluster's $VO/code/x32, where the code files are copied.
