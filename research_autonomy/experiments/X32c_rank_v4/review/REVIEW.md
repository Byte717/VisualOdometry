# X32c review (one reviewer, before the freeze)

The reviewer read RULES, BRIEF, DIFF.txt, x32c.py, the selftest, both sbatch files and the diagnosis's RULES, RESULT and diag.py. It did not read X32b's results. Verdict: **freeze: yes**, after the smoke and three to-do items. Nothing in the code blocks the freeze. Selftest at review: 57 of 57.

| point | reviewer | done |
|---|---|---|
| 1 | The Q = 0 paths are correct: exact zeros forward and backward; count, G2, G1b, groups, save, residual_fro, nonzero grads and plan.json all hold. CUDA foreach AdamW and `_foreach_norm` on empty tensors are covered only by the smoke, which must show non-finite 0. | Checked in SMOKE.md |
| 2 | Effectively (ii). On the GPU the clip's norm runs over 432 entries against 240, so the last bit may differ while clipping. Scope "bit for bit" to the CPU toy. Nits: `lr_new` logged for the empty group; old comments. | RULES §4 updated |
| 3 | Dropping the residual is faithful and not hidden. The arm counts are right. | Lead approved the choice (BRIEF) |
| 4 | Marks, gates and order match X32b's; analyze.py differs only in its docstring. No claim in RULES that the code does not do. | — |
| 5 | Time is tight (about 14 % margin on X32b's projection). Project the six arms from the smoke's measured step time; if the margin is under ~15 %, raise it with the lead. | SMOKE.md |
| 6 | Add to the limits what UNINFORMATIVE, PASS and KILL would and would not say, and that the gate reads step 50 only. | RULES §9 updated |
| 7 | Selftest 57/57. To do: set `-t` and the hard stop from the smoke; create frozen.sha256; write SMOKE.md. | At the freeze |

**After the review:** the lead asked for the post-hoc description arm A_iii (RULES §4b). The code changes are `distil_v3`'s `lr_new` parameter (default unchanged), G2 at each arm's own q, and the A_iii block after the untrained evaluations. analyze.py prints A_iii's probe. Three selftest checks were added, for 60 of 60. A second smoke covers the new G2 entry. One delta check reads these changes (below).

**Delta check of A_iii (one agent): freeze yes.**
- The verdict arms, F, `harmed`, the untrained evaluations, the other arms' records and the mark are unchanged. Every verdict call uses the default `lr_new`.
- A_iii's plan, G2, build, learning rate, gate-conditional evaluation, save and the hard-stop rule are as RULES §4b says.
- `dump()` after every verdict arm means a crash or kill in A_iii loses nothing already recorded.
- analyze.py uses A_iii only in the table and the description.
- Nit, no change: A_iii's time estimate comes from the Q = 0 arms; the 1.2 factor and the 4-min Slurm margin cover it.
- Selftest 60 of 60.
