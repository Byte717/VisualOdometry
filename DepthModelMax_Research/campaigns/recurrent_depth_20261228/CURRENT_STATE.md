# State, 2026-12-28 12:00

Read RULES.md (the brief), ASSESSMENT.md, PREREG.md, SPEC.md, LITERATURE.md.  No run of this study has finished.

## Running
- The level field's long queue (../depthpro75_20261227, process 11535) is untouched.  Expected end about 2026-12-29 22:00.
- This study's queue waits for it: `manifests/run_queue.sh 11535`, jobs in manifests/jobs.json, events in events.jsonl,
  output in logs/.  Expected to need about 37 h (estimate from the first round's run times), so about 2026-12-31 around midday.
  Order: probe, detail12, detail_local, then the camera, core, loop and JEPA runs (PREREG.md amendment).
- Do not start other graphics-chip work beside them.

## After the runs
1. `python -m research_reset.match.extras --curves <run>` and `... extras <run>` (boundaries, normals, outdoor).
2. `python -m research_reset.match.focal_test <run...>` for the camera arms.
3. Error per pass for detail_shared (set `rollout` to 1, 2, 4, 8).
4. Judge by PREREG.md only; seeds 1 and 2 for whatever passes the screen.
Set MATCH_CAMPAIGN=DepthModelMax_Research/campaigns/recurrent_depth_20261228 for these.

## Checked so far (no accuracy results)
- 24 tests pass; every variant trains a few steps on synthetic data on the graphics chip; recurrent variants are
  bit-identical to the reference at the start.
- Pretraining and probe ran end to end on a few photos; the probe dry run is not a result.
- Storage: scratch about 12 GB after finished checkpoints were cut to weights; projected peak about 21 GB (cap 30,
  target 25).  No new downloads.
