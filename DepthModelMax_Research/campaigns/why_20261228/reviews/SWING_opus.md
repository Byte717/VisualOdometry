# Checkpoint 8 — Opus review (saved by the lead from the reviewer's report)

Checked by the lead: the copy's close-up blow-ups, the fixed-readout differences and that "matches" is already excluded.

- The copy's own-readout swing with camera guessed (ARKit 0.216 -> 0.294) is mostly three close-up photos (focal solve
  blow-up; the lead's count: more than half).  Ours is a broad shift over all 30 rooms: +0.054 log, about +0.024 from
  the focal guess and +0.031 from scene size.  NYU and DIODE sizes barely move.
- "Matches" and "beats" are already impossible: seed 1's difference is above the bound.
- Difference with a fixed copy readout: fitted +0.0125, own -0.0049.  Report all three.
- Swing: likely the pooled scene/focal head wandering with the last batches.  One change: a running average of the
  weights, both models, control = last weights of the same run, adopt for both or neither.  Averaging will not fix the
  copy's blow-ups; use the fitted readout as its fixed readout in later protocols.
- Rank on shape; a 5 % raw gain would need about 25 seeds a side at this noise (crude).
- Hold the confirmation set, by a dated amendment before seed 2 is read.
- Queue: finish seed 2; averaged-weight seeds; 16,000-step runs of ours; keep the old study paused and do not discard it;
  if trimmed, put the wide-zoom runs last (without blur they teach "soft photo = long lens").
- For full-scale training, supported: more rooms; MoGe-2's shape terms x5; blur augmentation; shape level with the copy
  at 22.9 M / 89 GFLOP against 35.1 M / 351.  Not supported: matching or beating the copy on raw; ranking single runs.
