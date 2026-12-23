# Resource ledger
No paid compute used. External spend: 0.

| Date | Resource | Use |
|---|---|---|
| 2026-12-22 | iLab ilab3 | Python environment install |
| 2026-12-22 to 23 | iLab ilab3, one node, single-GPU jobs | parity, Gate 1, Gate 2, Block D, GPU sweep, narrow lens |

## 2026-12-23, limits and speed found for the final round
- Slurm account limit: 8 GPUs, 768 GB memory and **one node at a time**. Jobs on a second node wait with `AssocGrpNodeLimit`. All campaign jobs therefore stay on ilab3, where another user holds four of eight GPUs.
- C1 training speed at 1,200 tokens on an RTX 4500 Ada: 13.6 images/s with gradient checkpointing (7.1 GB), **17.2 images/s without** (15.8 GB). A run of 163,200 samples takes about 2.7 hours plus scoring of stop sites. Five runs: about 14 GPU hours.
