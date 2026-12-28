# Registered experiments, first round (written 2026-12-28, before any run of this study)

Seen before writing: the level field's first round (2,000 steps) and its focal test, which uses NYUv2 and iBims-1
photos among others.  Nothing from this study.

Common to every run: the level field's data (6,649 ARKit + 2,400 Hypersim frames), batch 8 (6+2), micro-batch 2, AdamW
encoder 1e-5 / new 2e-4, warmup 200, cosine to 0.1, seed 0, 8,000 steps unless stated, DINOv2 ViT-S start.
Development: ARKit dev (300 photos, 30 visits), Hypersim dev (300, 5 scenes).  Only these decide.  NYUv2, iBims-1, DIODE
indoor/outdoor are reported, never used to choose.  Runner: manifests/jobs.json, after the level field's second round.

## Comparisons (A against its control B)
| id | A | B | differs in |
|---|---|---|---|
| R1 | detail_shared | detail_untied | weight sharing, equal compute |
| R2 | detail_shared | detail_once | passes 4 against 1, equal parameters |
| R3 | detail_shared | detail_depth__long (level field) | the whole core |
| L1 | detail_loop | detail12 | replayed against real blocks, equal compute |
| L2 | detail_loop | detail_depth__long | replay |
| C1 | detail_depth_wide | detail_depth_narrow | crop-only zoom 1-2 against 1-1.25 |
| C2 | detail_ray_wide | detail_depth_wide | ray conditioning |
| C3 | detail_focal_wide | detail_depth_wide | separate focal branch (and no depth gradient to focal) |
| J1 | depth from jepa_mask encoder | detail_depth_8700 | adaptation against the same compute on labels |
| J2 | depth from jepa_dense encoder | depth from jepa_mask encoder | V-JEPA 2.1 dense + block-4 loss |
(4,000 JEPA steps cost about 680 depth steps, hence the control's 8,700.)

## Primary measure and rules
Raw metric AbsRel, camera unknown, averaged within a visit or scene, then over scenes, then over the two development
sets.  Also reported: aligned AbsRel, absolute global log-scale error, RMSE, delta1, K-given scores, boundary F1 and
normal angle (rendered set), focal error and crop response (focal_test.py), error per pass for detail_shared (1, 2, 4,
8), learning curves at 1k/2k/4k/6k/8k steps, parameters, operations, time.

- Screen (one seed): A is worth seeds 1 and 2 if it beats B by at least 5 % relative in the primary measure and improves
  on both development sets.  Anything smaller is reported as not distinguished.
- Pass (three seeds): the same, with a paired scene-level bootstrap 95 % interval excluding zero, and aligned AbsRel and
  boundary F1 not more than 2 % worse.
- detail_shared matching detail_untied within 5 % counts as parameter saving only.  A tie with detail_once rejects
  extra passes.
- C1 also passes if the crop response at 1.6x rises to at least 1.3 without the primary measure getting more than 2 % worse.

## Geometry probe (PROBE_geometry)
Informative only if the depth-blank predictor beats the position-only mean on both sets (otherwise: inconclusive, no
conclusion drawn).  Depth carries a usable signal only if, on both sets, the true-depth predictor beats the blank one by
at least 2 % relative, its error rises with smooth distortion (mean rank correlation at least 0.5), and among global
multipliers 0.5-2 its error is lowest at 1.  If informative and it fails, mechanism 2D is dropped.

## Second round, not registered yet
Combinations only from mechanisms that pass; seeds; detail_metric; joint JEPA+depth; a from-scratch pair; random pass
counts; a two-view training-time loss with ARKit poses.

## Amendment, 2026-12-28 13:00 (still before any run of this study)
Seen since writing: the level field's MoGe rerun (2,000 steps, one seed): development raw AbsRel 0.244 against 0.321 for
the next design, aligned 0.124 against 0.175; its predicted focal length rises 1.006 times for a 1.6 times crop.
Added: detail_local__long (variants.DetailLocal).  New comparisons, same screen and pass rules:
| id | A | B | differs in |
|---|---|---|---|
| M1 | detail_local | detail_depth__long | loss on depth shape inside tiles, as MoGe supervises it |
| M2 | detail12 | detail_depth__long | four more encoder blocks |
detail12 and detail_local moved to run right after the probe: they ask why the MoGe design is ahead.

## Amendment, 2026-12-28 13:15 (only the probe had finished)
At the owner's request the study runs beside the level field's queue (graphics memory capped at about 8 GiB), ideas
first, each followed by its comparison: shared core, once; focal branch, plain wide; JEPA mask, plain on JEPA; loop,
12 blocks; then the rest (manifests/jobs.json).  No comparison or rule changed.  Wall times of overlapping runs are not
comparable with solo ones.

## Amendment, 2026-12-28 13:45: an NVIDIA machine may become available (prepared, not used; no depth run finished)
There it runs every comparison and the plain reference with seeds 1 and 2, then 0 (rtx4080/manifests/jobs.json), whatever
the screen says.  Comparisons are paired within one machine and seed, never across machines.  The pass rule is unchanged;
its three seeds are then the Mac's seed 0 and that machine's seeds 1 and 2.  Seed 0 there only shows how far machines
differ.  The Mac runs continue.
