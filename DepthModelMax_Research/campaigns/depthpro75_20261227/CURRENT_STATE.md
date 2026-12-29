# State, 2026-12-27 22:30

Running (all started by the agent):
- originals scoring (moge2 vitb/vitl, depthpro; then vits separately): logs .scratch/depthpro75_20261227/orig_*.log, results
  experiments/ORIG_*/result.json.  After it: run each original on --splits hypersim_dev (results merge).
- Hypersim fetched: 2,400 train (40 scenes) + 300 dev (5 other scenes), one focal length (554 px).
- training queue: nohup, pid .scratch/depthpro75_20261227/queue.pid, jobs manifests/jobs.json (7 runs), events.jsonl,
  logs/.  It waits while originals are scored or memory is short.  A chained pass then scores the originals on hypersim_dev.  Restart: python -m research_reset.match.queue <jobs.json>.
- The JEPA screen was stopped at about 22:37 with the owner's OK (resume notes in its CURRENT_STATE.md).

Committed (not pushed): b74a9e9 research_reset/match + third_party/depth_pro_s.  Do not edit them mid-queue without a new
commit (each run records the code digest).

Seconds per training photo, measured with three other GPU jobs running: moge_s 2.5, depthpro_s 1.3, challengers 0.6.

NYUv2 so far (native size, camera unknown, raw AbsRel): released MoGe-2 ViT-B .0915.
Rules: PREREG.md.  Outside-model notes: external_*.md.

## Originals, protocol U, raw AbsRel, mean / median per photo (experiments/ORIG_*)
| | NYU | iBims | DIODE indoor | ARKit dev |
|---|---|---|---|---|
| MoGe-2 ViT-S | .116 / .101 | .170 / .143 | .235 / .215 | .237 / .176 |
| MoGe-2 ViT-B | .092 / .077 | .137 / .124 | .186 / .172 | .175 / .117 |
| MoGe-2 ViT-L | .076 / .065 | .127 / .102 | .197 / .189 | .151 / .096 |
| Depth Pro | .100 / .081 | .162 / .109 | .181 / .149 | 2112 / 5.56 |

Depth Pro on ARKit dev, checked 2026-12-28: 218/300 photos over 1.0, in 30/30 rooms.  Same numbers on MPS half, MPS float
and CPU float.  It draws parts of top-down and close-up video frames at near-zero inverse depth (up to the 10,000 m
ceiling); its focal guess there is 1.25-1.36x ours.  Our K is right (MoGe-2 ViT-L focal / ours: median 1.02 over 20
photos).  So this is the released model's behaviour on these frames, not the scorer.

Rendered dev rooms (hypersim_dev, 300 frames), mean / median: ViT-S .142 / .111, ViT-B .111 / .098, ViT-L .083 / .064,
Depth Pro .098 / .071.

## 02:35, first trained copy (depthpro_s__s0, 2,000 steps, 66 min): mean raw AbsRel, U
NYU .238, iBims .220, DIODE indoor .296, ARKit dev .397, rendered dev .313 (K: NYU .189, ARKit .337, rendered .292).
On 150 of its own training frames each: ARKit .245, rendered .373.  Overfit check on 8 frames: .95 -> .068 in 400 steps
(still falling), so the code learns; the budget is too short.  => second pass at 8,000 steps (PREREG), queued behind the
first: queue_long.pid, manifests/jobs_long.json, logs/queue_long.log.
Measured step time on the free Mac: depthpro_s 1.85 s, moge_s 5.4 s (batch 8).  First pass ends about 09:00 on the 28th,
second about 30 h later (estimate; five of the seven not yet timed on a free machine).
Still pending: ARKit laser test frames need the 'wide' assets (frames.py) -- after the queues, before the one test read.

## 05:20: MoGe copy run 1 void (collapsed), solver fixed (0b53306)
Detached stand-in solver -> steady push on the point map's size -> map at 1e-23 -> garbage alignment -> scale head
collapsed.  Fixed; unit tests reproduce it on the old code.  Check running: 300 steps on 8 photos, fixed vs old solver,
logging ln(median point z) (.scratch... scratchpad diag/drift.py).  Rerun moge_s__s0b is first in jobs_long.json.
First queue carries on: depthpro_s_nofov, detail_depth, ray_range, tile_depth, depthpro_s_one (none use that solver).

## 05:40: fix confirmed in the model
8 photos, fixed vs old solver: ln(median point z) .16 -> .17 at step 100 (fixed) but -3.12 (old), -12.2 at step 300 (old,
AbsRel .12 -> .59).  The fixed run then ran out of memory in the check script's 8-photo forward; training-shaped steps
hold 8.4 GiB (cap was 10): queue.py now sets 15 GiB for queues started from here (the second round).  moge_s__s0b is its
first job and is the full-length test; watch its metric_scale term (collapse showed as tens to thousands).

## 10:15: first round finished (2,000 steps, one seed; a short-budget screen, it does not rank)
Raw AbsRel, camera unknown, mean per photo.  dev = mean of ARKit dev and Hypersim dev.
| run | params | dev | ARKit dev | Hypersim dev | NYU | iBims | DIODE indoor | dev, K given |
|---|---|---|---|---|---|---|---|---|
| depthpro_s_one | 24.4 M | .321 | .345 | .297 | .193 | .225 | .341 | .318 |
| detail_depth | 15.8 M | .323 | .377 | .269 | .254 | .281 | .334 | .320 |
| depthpro_s_nofov | 46.0 M | .324 | .346 | .302 | .182 | .230 | .371 | .323 |
| tile_depth | 16.0 M | .334 | .399 | .268 | .248 | .264 | .342 | .320 |
| ray_range | 16.0 M | .342 | .404 | .281 | .311 | .319 | .346 | .340 |
| depthpro_s | 67.7 M | .355 | .397 | .313 | .238 | .220 | .296 | .315 |
| released MoGe-2 ViT-S | 35.1 M | .190 | .237 | .142 | .116 | .170 | .235 | - |
All failed=0, skipped steps=0.  depthpro_s is last with the camera unknown and level with the rest when K is given: its
focal network is the difference.  Code digests differ (e6db48b9 / ce81ef76) only through fast_align.py, queue.py and a
test; of the models only moge_s uses fast_align.

moge_s__s0b (started 09:31): healthy at step 420 (metric_scale median .072, max .149).  Ends about 12:35; second round
then about 33 h (first-round minutes x 4), i.e. about 22:00 on the 29th.

## 2026-12-28 12:00
- Finished runs' checkpoints in scratch were cut down to weights (optimiser state dropped; complete runs are never
  resumed), 2.9 GB to about 1.2 GB.  The snapshot watcher now does this for each run that completes.
- A second study waits behind this queue: ../recurrent_depth_20261228 (see its CURRENT_STATE.md).

## 2026-12-28 13:00: MoGe rerun finished (first round, screen: 2,000 steps, one seed)
| design | dev raw AbsRel, camera unknown | camera given | aligned | NYUv2 | iBims-1 | DIODE indoor |
|---|---|---|---|---|---|---|
| moge_s (rerun s0b) | 0.244 | 0.225 | 0.124 | 0.147 | 0.208 | 0.280 |
| depthpro_s_one | 0.321 | 0.318 | 0.182 | 0.197 | 0.225 | 0.372 |
| detail_depth | 0.323 | 0.319 | 0.175 | 0.256 | 0.281 | 0.357 |
| depthpro_s | 0.355 | 0.314 | 0.190 | 0.242 | 0.220 | 0.323 |
No failed photos.  Development = mean of ARKit dev and Hypersim dev.  NYUv2, iBims-1 and DIODE are report-only.
Crop response at 1.6x: 1.006 (focal_test.py); focal error 5-14 %.

## The long pass also runs on an RTX 4080 (2026-12-28)
Started 16:22, records in `rtx4080/`.  By the amendment in PREREG.md that set ranks; the Mac's runs are the repeat.
Details of the machine: `../recurrent_depth_20261228/CURRENT_STATE.md`.

## 2026-12-28 evening: Mac repeat stopped
The owner had the Mac side-by-side queue stopped. `depthpro_s__long` finished and stays as a repeat. `moge_s__long` stopped at step 240 and the five jobs after it never ran here. The ranking set is the RTX 4080's, as the amendment in PREREG.md already says.
