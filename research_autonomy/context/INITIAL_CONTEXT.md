# Initial context (2026-12-22)

Synthesis of the two user handoffs, `research_reset/`, its `extended/` campaign and `research_pmcn/`. Numbers are historical claims from those reports, not re-measured here. U = RGB only, unknown intrinsics. K = intrinsics supplied.

## Where the project stands
- Baseline: official MoGe-2 ViT-L (`280741fd…`). No RGB-only candidate has passed a joint raw-metric plus geometry test.
- Raw error is mostly one scale factor per image. Oracle per-image scale: composite .118 -> .041 (exposed data).
- Supplying K removes only part of it (about 15% for the V6 ensemble); most scale variance remains.
- V6 reported 62-80% of scale-error variance between views of one scene, 19-28% between scenes, 3-12% between camera families. The archive holding that analysis is not on this Mac.
- Scale errors of different models correlate at about .84. This fits either a shared bias or shared irreducible ambiguity.
- Ordinary fine-tuning helps some families (SPECTRA .3007 -> .2816) and not others (Booster .2201 -> .2208), and lowers boundary F1 (Booster .570 -> .496).

## Tried and rejected (details in FAILED_HYPOTHESES.md)
Fusion with DA3/Depth Pro, dense consensus, zoom consistency, relational and ratio supervision, PMCN spectral transport, chart decoders, camera solvers from lines, normal integration, pair readouts, RL/preference objectives.

## Integrity constraints carried forward
- Never read V6 confirm/final groups; nine ETH3D images stay excluded (`research_reset/manifests/LOCKED_PARTITION_DISCLOSURE.md`).
- Reserved and unscored: 50 RealX3D/ZüriPano inputs (confirmation), 52 Holo360D crops (final). Do not score without a frozen candidate.
- Exposed families are diagnostic only: AGENTS.md section 10 list plus SUN, Middlebury, Boreas, TUM, DSEC, T-LESS, Booster, SPECTRA, ARKitScenes, Argoverse 2, Taskonomy.

## Differences between the handoffs and this machine
- This Mac has 16 GB of memory; the earlier campaign ran on a 32 GB M5. The shared environment named in AGENTS.md is absent; `.venv` (torch 2.13, MPS) works.
- Only S7 scratch (5.8 GB) is here. S9-S12 weights, including R158, are not on this Mac.
