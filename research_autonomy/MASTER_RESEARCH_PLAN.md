# Master research plan

**Question 1 (round 1, decisive):** is the per-image scale error reducible from a single RGB image on unseen families, or is it posterior ambiguity? Every earlier scale method assumed the first without testing it.

1. Round 1: frontier check, multi-view panel, variance split, consensus curve, predictability of the within-scene term. Protocol: `experiments/R1/PROTOCOL.md`.
2. If reducible: train on scene-centred scale differences, which need no metric labels.
3. If not reducible: stop single-image scale correction as a line; pursue new information sources or calibrated ambiguity.

Ranked queue is kept in the latest file under `context/driver/`.
