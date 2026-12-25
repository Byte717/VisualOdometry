# X34c run log

- **2026-12-25, smoke1:** Slurm 2112064, rlab3 (RTX A4000), 3:37, exit 0. All gates pass; no metric printed.
- **Review:** freeze yes after fixes. All eight findings were taken over (RULES §9).
- **smoke2,** on the frozen code: Slurm 2112108, rlab3, 3:36, exit 0. All gates pass.
  - The launch rule passes: training plus half of pass 1 ends at 27.1 min, 17.9 min inside the hard stop (`review/SMOKE.md`).
- **Main run (set before launch):** `sbatch -t 00:48:00 job_c.sbatch $VO/x34c_runs/main1 --hard-stop-min 45`.
  - Slurm limit 48 min; the program's hard stop is 45 min from the job's start.
  - Projected 36–41 min on an RTX A4000.
  - Budget: 7.2 + 48 = 55.2 min worst case, inside the lead's 1.0 GPU h.
- **Main run:** Slurm 2112125, ilab2 (RTX A4500, not rlab3: not pinned, RULES §6), 28:48, exit 0. All gates pass; verdict KILL (RESULT.md). GPU in all: 36.0 min of 60.
