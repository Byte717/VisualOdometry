# iLab inventory (measured 2026-12-22 22:56, load changes constantly)
All run Ubuntu 24.04 with Python 3.12. Per-user memory outside Slurm is capped at 87.4 GB on every server checked. GPUs on these servers are visible only inside Slurm jobs.

| Host | CPU threads | RAM GB | GPUs in Slurm | GPUs free then | /freespace/local free |
|---|---:|---:|---|---:|---|
| ilab1 | 64 | 1003 | 8x A4500 20 GB | 0 | 776 GB |
| ilab2 | 64 | 1003 | 8x A4500 20 GB | 0 | 853 GB |
| ilab3 | 96 | 1003 | 8x RTX 4500 Ada 24 GB | 8 | 3.7 TB |
| ilab4 | 96 | 1003 | 8x RTX PRO 5000 Blackwell | 2 | 785 GB |
| rlab1 | 96 | 1507 | 3x RTX 4500 Ada | 0 | 3.8 TB |
| rlab2 | 96 | 1003 | 4x A100 | 0 | 4.3 TB |
| rlab3 | 96 | 1003 | 8x A4000 16 GB | 0 | 6.0 TB |
| rlab4 | 96 | 1999 | 8x A4000 16 GB | 8 (about 11 GB Slurm memory left) | 5.7 TB |
| rlab5 | 80 | 1003 | none | - | 2.8 TB |
| rlab6 | 48 | 215 | 4x A5000 | 0 | none listed |
| rlab7 | 256 | 511 (Slurm) | 7x A6000 48 GB | 5 | 9.8 TB |
| ilabu | - | 247 | 8x A4000 16 GB, no Slurm, at most 4 per user, small jobs only | not checked | - |

57 further desktops are allowed; most were only checked for being online. `python` has one RTX 4060, usable without Slurm for small jobs.

## Rules that shape the plan (resources.cs.rutgers.edu, read 2026-12-22)
- Large or long GPU work must use Slurm: at most 4 GPUs per job, 7 days, default 40 GB memory. Use separate jobs, not multi-machine jobs. Slurm nodes are for GPU jobs.
- Outside Slurm, processes stop after 24 CPU-hours unless `keep-job` is used.
- Home 50 GB, `/common/users` 100 GB by `quota`. `/freespace/local` has no quota or backup and may be wiped between semesters. `/tmp` is limited to 3 GB per user.
- Do not use Anaconda for non-course work.
- Acceptable use: primarily Department of Computer Science work.
- Login uses a Kerberos ticket that the user creates; it lasts about 24 hours. Agents never handle the password.
