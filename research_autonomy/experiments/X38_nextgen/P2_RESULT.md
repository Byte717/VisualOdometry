# X38 P2 result: the two trainer safety checks (running record)

**Status:** running. Last update 2026-12-30T22:03:29-05:00. Written by `code/nextgen/p2_chain.py` (Y2); the rules are `P2_RULES.md` v3.1 (sha256 fa74a15d…, frozen at commit `2de64ed1`). Nothing here is committed by the waiter.

## Lead rulings during the run
- 2026-12-30 (after 16:44) lead ruling: while X38a runs, our total may go up to 6 GPUs (group limit 8); P2 stays <= 2 GPUs. Release p2b1 now and proceed. Implemented in p2_chain.py as our limit = 6 while any X38a job is running or may start, else 4 (P2_RULES v3.1 said <= 4 in total)

## Jobs and GPU-hours
Ledger: {'spent': 8.902, 'finished': 8.534, 'cap': 18.0, 'projected_total': 15.047}. Our GPUs at the last poll: 2 running, X38a/labelling may hold up to 1 at once (GPUs by dependency level {0: 1}); our limit 6 (6 while X38a runs, else 4; P2 <= 2). Held jobs wait for: {'EVA': 'waiting for J3', 'EVB0': 'waiting for J3', 'EVB1': 'waiting for J3'}.

| job | Slurm id | role | GPUs | state | exit | GPU-h | projection |
|---|---|---|---:|---|---|---:|---:|
| E1 | 2134916 | vitb_init evaluation (U + K) | 1 | COMPLETED | 0:0 | 0.38 | 0.376 |
| E2 | 2134917 | moge2 evaluation (U) | 1 | COMPLETED | 0:0 | 0.55 | 0.8 |
| E3 | 2134918 | parity evaluation (5%, U + K) | 1 | COMPLETED | 0:0 | 0.07 | 0.05 |
| PRE | 2134919 | preflight (online, batch 2) | 1 | COMPLETED | 0:0 | 0.01 | 0.2 |
| J1 | 2134920 | p2a_s0 training, 500 steps + identity | 2 | COMPLETED | 0:0 | 1.81 | 1.621 |
| J2 | 2134921 | p2b_s0 training | 2 | COMPLETED | 0:0 | 5.71 | 5.8 |
| J3 | 2134922 | p2b_s1 training | 2 | RUNNING |  | 0.37 | 5.711 |
| EVA | 2134923 | p2a_s0 evaluation (5%, U + K) | 1 | PENDING (held) |  | 0.00 | 0.05 |
| EVB0 | 2134924 | p2b_s0 evaluation (U + K) | 1 | PENDING (held) |  | 0.00 | 0.376 |
| EVB1 | 2134925 | p2b_s1 evaluation (U + K) | 1 | PENDING (held) |  | 0.00 | 0.376 |

## Step 1
- Labels check: `moge2_U 40 0; moge2_vitb_U 40 0; JOBS 0` (launch condition met 2026-12-29T09:16:32-05:00)
- k = -0.015869140625 (median of 24998 per-photo offsets of moge2_U over moge2_vitb_U on the training pool of 25000; skipped {'too_few_common_pixels': 2}; mean 0.0025923912303811485, SD 0.28837153988804226; quantiles 5/25/50/75/95 [-0.38222045898437496, -0.134765625, -0.015869140625, 0.111328125, 0.47900390625]; pool digest `5d93ad93e5f8666e685289011b7878f41e8245cc5c76f824c232928126648585`; 221.0 s)
- Preflight (1 GPU, online teacher, batch 2, no checkpointing): 3.142645718436887 views/s; worst-view peak 16.193535804748535 GiB; random-view peak 11.601327419281006 GiB
- PC2: E_B+k − E_L = +0.0223 [+0.0084, +0.0351]: (b1) **readable**. Raw L over B (camera U, size error): +7.27 [+0.85, +12.97] % (ahead)
- PC3 (design check of (b1), 3029 photos): P(PASS) by planted f {'0.0': 0.0221, '0.25': 0.1688, '0.5': 0.513, '0.75': 0.8414, '1.0': 0.9706}; design_ok True
- PC4 (student-loader parity): {'U': {'photos': 240, 'max': 0.0, 'median': 0.0}, 'K': {'photos': 160, 'max': 0.0, 'median': 0.0}}: pass

## Run checks
- p2a_s0: pool digest `5d93ad93e5f8666e`; steps 500; done True; skipped 0.0; world 2; code {'train_student.py': '2c9d0e4681ed8974', 'targets.py': '96c48e49a0385c85', 'augment.py': '01e5568172a9f725', 'fastloss.py': '1bedfedf571c40d8', 'moge.train.losses': '2867fa9bfeeb71a5', 'moge.model.v2': 'd70c1be8c7c62770'}; online zero-weight max 0.0, stored max 0.0
- p2b_s0: pool digest `5d93ad93e5f8666e`; steps 2000; done True; skipped 0.0; world 2; code {'train_student.py': '2c9d0e4681ed8974', 'targets.py': '96c48e49a0385c85', 'augment.py': '01e5568172a9f725', 'fastloss.py': '1bedfedf571c40d8', 'moge.train.losses': '2867fa9bfeeb71a5', 'moge.model.v2': 'd70c1be8c7c62770'}

## Dev reads
- 2026-12-29T09:41:38-05:00 step 1: vitb_init, moge2, moge2_vitb_parity records (PC2-PC4)

## Deployment and deviations
- Code: commit `2de64ed1e75f903e41176b4c20db654bea01bf80` deployed to `$VO/code/ra_y2` (git archive 2de64ed1:research_autonomy/code, tgz sha256 60d6fdaa…; train_student.code_digest train_student.py 2c9d0e46…, targets.py 96c48e49…, augment.py 01e55681…, fastloss.py 1bedfedf…, moge.train.losses 2867fa9b…, moge.model.v2 d70c1be8…; the 20 frozen file sha256 equal the commit (SHA256_P2.txt); previous ra_y2 kept as ra_y2_prev_7c334d38).
- Deviations from P2_RULES §10, by the lead's launch instruction (2026-12-29): code copy `$VO/code/ra_y2` instead of `ra_p2`; every P2 job submitted at once with `--nice=10` (X38a keeps priority), all but the first held and released by this waiter when the rules allow; preflight output in `$VO/ng_runs/x38_p2_preflight`.

## Timeline
- 2026-12-29T08:10:03-05:00 deployed commit 2de64ed1 to $VO/code/ra_y2 (DEPLOYED_Y2.txt, SHA256_P2.txt, CODE_DIGEST_P2.json)
- 2026-12-29T08:10:42-05:00 submitted the ten P2 jobs (E1 queued; the other nine held), --nice=10, -w ilab3: {"E1": 2134916, "E2": 2134917, "E3": 2134918, "PRE": 2134919, "J1": 2134920, "J2": 2134921, "J3": 2134922, "EVA": 2134923, "EVB0": 2134924, "EVB1": 2134925}
- 2026-12-29T08:56:18-05:00 released E2 (2134917): moge2 evaluation (U); our GPUs 3; projected total 17.25 GPU-h
- 2026-12-29T09:16:32-05:00 launch condition met: moge2_U and moge2_vitb_U have 40/40 Commons shards, no .part file, no ng_label_moge2* job
- 2026-12-29T09:16:33-05:00 k (p2_offset.py) started on ilab3 (CPU, nice 15)
- 2026-12-29T09:19:03-05:00 released E3 (2134918): parity evaluation (5%, U + K); our GPUs 1; projected total 15.83 GPU-h
- 2026-12-29T09:21:34-05:00 k = -0.01587 from 24998 pool photos (pool digest 5d93ad93e5f8666e)
- 2026-12-29T09:24:05-05:00 released PRE (2134919): preflight (online, batch 2); our GPUs 1; projected total 15.85 GPU-h
- 2026-12-29T09:26:35-05:00 preflight: 3.14 views/s, worst-view peak 16.19 GiB; P2(a) projection 1.621 GPU-h
- 2026-12-29T09:41:42-05:00 step 1 written: (b1) readable (E_B+k - E_L [0.02227658070755892, 0.008449064153408988, 0.03512264849691859]), design_ok True, PC4 pass
- 2026-12-29T09:41:42-05:00 released J1 (2134920): p2a_s0 training, 500 steps + identity; our GPUs 0; projected total 15.03 GPU-h
- 2026-12-29T10:36:47-05:00 p2a_s0 run check passed; identity PASS (max relative 1.04e-10 raw, 0.00e+00 EMA)
- 2026-12-29T10:36:47-05:00 released J2 (2134921): p2b_s0 training; our GPUs 0; projected total 15.23 GPU-h
- 2026-12-30T16:37:33-05:00 p2b_s0 run check passed
- 2026-12-30T16:37:33-05:00 released J3 (2134922): p2b_s1 training; our GPUs 0; projected total 15.05 GPU-h
- 2026-12-30T16:40:12-05:00 J3 (2134922, p2b_s1) held again by Y2 before it started: X38a was resubmitted (dev array 2152585 of 2 tasks -> validity -> four parallel fit lanes), so X38a alone may hold 4 GPUs and p2b_s1 (2 GPUs) would take our total to 6 > 4; the waiter (stopped 16:40, SIGTERM) now counts that peak and releases J3 when X38a + P2 fit in 4
- 2026-12-30T16:41:00-05:00 waiter code updated (peak demand of X38a/labelling by dependency level, array tasks expanded; re-hold of released unstarted P2 jobs; clean exit 4 after 3 consecutive NOT LOGGED IN polls; failed copies retried instead of stopping)
- 2026-12-30T16:46:00-05:00 waiter stopped (SIGTERM) for the lead ruling (our limit 6 while X38a runs); code updated, restarting
- 2026-12-30T16:45:20-05:00 released J3 (2134922): p2b_s1 training; our GPUs 0 running, X38a/labelling peak 4; projected total 15.05 GPU-h
