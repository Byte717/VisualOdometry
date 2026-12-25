# X25, run log (hosts, cards, times; EST)
| Model, half | Host, card | Start | End | Exit | T1 to T3 on this half |
|---|---|---|---|---|---|
| MoGe-2, 0 | ilab3, Slurm 2108445 | 12-24 23:18:09 | 23:31:32 | 0 | hold |
| MetricAnything, 0 | ilab3, Slurm 2108446 | 23:31:33 | 23:44:50 | 0 | hold |
| FoundationGeo-1.1, 0 | ilab3, Slurm 2108447 | 23:54:17 | 12-25 00:06:57 | 0 | hold |
| UniDepthV2-L, 0 | frost, RTX 4060 | 12-24 23:58:57 | 12-25 00:16:20 | 0 | hold (96 control photos) |
| UniK3D-L, 0 | crayon, RTX 4060 | 00:03:03 | 00:20:56 | 0 | hold (112) |
| MoGe-2, 1 | assembly, RTX 4060 | 00:03:03 | 00:21:47 | 0 | hold (106) |
| MetricAnything, 1 | candle, RTX 4060 | 00:06:58 | 00:25:42 | 0 | hold (106) |
| UniDepthV2-L, 1 | frost, RTX 4060 | 00:16:28 | 00:32:41 | 0 | hold (106) |
| UniK3D-L, 1 | crayon, RTX 4060 | 00:20:56 | 00:37:10 | 0 | hold (106) |
| FoundationGeo-1.1, 1 | assembly, RTX 4060 | 00:21:47 | 00:39:41 | 0 | hold (106) |

GPU hours: 2.71 for the ten jobs, .08 for the timing before, 2.79 in all.

- **Login gap.** The login to the lab was away from about midnight to 00:01. Both running jobs went on; no line was lost.
- **Shared card.** The follow-up of X24 used crayon's card for about a minute when it started (told by the team lead). `desk.sh` looks for programs of OTHER users only, so it did not see a program of another session of ours. The values do not depend on it: T1 and T2 hold on that half.
- The waiting Slurm twins 2108448, 2108449, 2108450, 2108451, 2108452, 2108453 and 2108454 were cancelled after the desktop job had started.
