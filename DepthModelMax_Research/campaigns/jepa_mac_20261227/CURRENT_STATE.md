# Current state (2026-12-27)

Bench in research_reset/jepa/.  Nothing trained yet; no results.

Done: trainer / scorer / comparer (hardened after external_review findings), shared model (DINOv2-S + small DPT, 22.5 M),
geometry (4 tests), arms gpt.py (match_scale, affinity_pred; known-answer test passes) and gpt3.py (extent_vote,
plane_transfer, analogue_ratios; CPU + MPS smoke), gate.py (overfit gate, not run yet), PREREG.md.

In progress: data.py (split being rebalanced to train 47 / dev 30 / test 40 visits, scarce 12; 117 visits usable under the
VOD-E038 and V6 exclusions, 55 with laser depth); arms/jepa.py; arms/structures.py; encoder_vjepa.py; second round of
outside JEPA ideas.

Next: tests -> G1 data geometry -> G2 overfit gate -> commit -> queue.

## Update (same day)
All 23 arms written; 94 tests pass (V-JEPA tests pending).  Data frozen: manifest 1010b958e1eb12ad (train 47 visits / 7,200
photos, scarce 12 / 1,838, dev 30 / 300, test 40 / 400 laser, NYU 654, iBims 100); G1 geometry and laser registration pass.
Running: gate G2 (overfit) on all arms.
**Constraint created:** these splits use ARKitScenes bucket 80-89, the vodepth dev_select bucket.  Models trained in this
campaign must never be scored on vodepth dev_select.

## Before the screen (same day)
27 arms, 38 jobs (manifests/jobs.json): 27 scarce-label screen, 7 all-label (plain + established designs), 4 encoder runs
(DINOv2-B and V-JEPA 2.1 B, raw and '+balanced').  All arms pass G2; G3 weights set (16 pair arms measured, jepa_dir shares
jepa_motion's); CPU/MPS predictions agree within 1e-5.  Outside reviews' correctness findings fixed (external_*.md).
Measured: two concurrent runs take twice as long per step each, so the queue runs one at a time (~1.0 s/step pair arms).
Queue log: logs/queue.log; per-run logs: logs/<name>.log; events.jsonl.
