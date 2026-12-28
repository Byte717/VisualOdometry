# State, 2026-12-27 22:30

Running (all started by the agent):
- originals scoring (moge2 vitb/vitl, depthpro; then vits separately): logs .scratch/depthpro75_20261227/orig_*.log, results
  experiments/ORIG_*/result.json.  After it: run each original on --splits hypersim_dev (results merge).
- Hypersim fetch, 45 scenes (last 5 = dev): .scratch/.../hypersim_fetch.log.  Training needs its frames.jsonl.
- training queue: nohup, pid .scratch/depthpro75_20261227/queue.pid, jobs manifests/jobs.json (7 runs), events.jsonl,
  logs/.  It waits while originals are scored or memory is short.  Restart: python -m research_reset.match.queue <jobs.json>.
- The JEPA screen (campaign jepa_mac_20261227, two processes, ~15 GB) is still running; owner asked whether to stop it.

Committed (not pushed): b74a9e9 research_reset/match + third_party/depth_pro_s.  Do not edit them mid-queue without a new
commit (each run records the code digest).

Seconds per training photo, measured with three other GPU jobs running: moge_s 2.5, depthpro_s 1.3, challengers 0.6.

NYUv2 so far (native size, camera unknown, raw AbsRel): released MoGe-2 ViT-B .0915.
Rules: PREREG.md.  Outside-model notes: external_*.md.
