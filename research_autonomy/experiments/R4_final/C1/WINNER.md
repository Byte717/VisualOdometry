# C1 winner, written down 2026-12-23 11:25 EST, before any gate-site or benchmark score was computed or read
Rule (Amendment 4): lowest family-equal |e| on stop sites at each run's own best checkpoint, seed 0 only.

| Configuration, seed 0 | Best step | Stop-site macro abs(e) | Frozen MoGe-2 |
|---|---:|---:|---:|
| a (lr 1.12e-6) | 1,700 | .1059 | .1641 |
| **b (lr 4.5e-6)** | 1,700 | **.1036** | .1641 |
| c (lr 1.12e-6, half new sites) | 1,020 | .1053 | .1641 |

**Winner: (b).** Seeds 1 and 2 of (b) were started early at 08:28 and are therefore the ones used. Configurations a and c are logged and set aside.
The differences between the three (.002) are smaller than the differences between seeds seen during training (about .01), so (b) is the winner by the rule, not a proven best setting. Best steps at the very end (a, b) mean training had not clearly finished.
These are held-out places of the training families, and some share posters or streets with training places (Amendment 6). They say nothing about the benchmarks.
