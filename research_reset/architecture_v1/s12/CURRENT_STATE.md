# Session 12 status — complete

[Owner brief](RULES.md) · [protocol](PROTOCOL.md) · [data plan and caps](DATA_PLAN.md) · [journal](RESEARCH_JOURNAL.md) · [Codex handoff](CODEX_HANDOFF.md)

All six source stages completed and the training corpus passed validation: 400 distinct files including the eight locked development groups. Four local MPS runs and both frozen evaluations exited zero. `R158@320` was selected on development only. [Session 12 report](SESSION12_REPORT.md) and [held scores](results/summary.csv) record the mixed geometry and absolute-depth result.

Booster staged 10 confirmation and 14 final cases. All 18 frozen SPECTRA timestamps remain in the final manifest; 17 have usable references and one has no measured or filled depth despite a source table indicating `ok`. Treat it as a missing reference without substituting a timestamp. SPECTRA is final only and comprises two conservative route blocks. No additional outdoor confirmation family is eligible.

At validation, the cumulative transfer ledger charged **2,637,550,355 bytes** and scratch held **978,028,127 file bytes**. The applicable limits are 4.80 GB and 18 GB. The four MPS jobs and evaluation each acquire the independent queue lock.

Numerical worker logs: `DepthModelMax_Research/.scratch/research_reset_s12/numerical.log` and `logs/<phase>.{log,exit}`. The complete source snapshot, optimizer checkpoints, and per-sample manifests are retained. Post-hoc inspection of route, material, distance, edge threshold and actual optimization traces is complete. The separate DSEC/TUM replay completed: TUM reproduced accuracy gains versus R50, DSEC did not. There is no numerical worker remaining. Keep the 158-group real mixture as a reference; the joint criterion did not pass.
