# S5 | 1d2bf3d

Local only. Verified existing ViT-B/L SHA-256 against deploy/checksums.txt. Session 2 scratch absent; no DA3, Depth Pro or independent real dev corpus staged. No downloads of weights/data. Architecture candidates: overlapping dense-view feature routing and distribution-guided point decoding. See RULES.md.

Precommitment for local feasibility (not model selection): new procedural pinhole scenes, train IDs 100–111, dev 200–207, alternating enclosed/open; one image per scene. B global at 192 tokens, local L at twice linear density; 12 updates each, batch 1, seed 51, fixed features, new modules only. B, L, fixed geometric ensemble, concat, gated, attention, distribution with and without transport. Common raw U metric AbsRel, median-scale aligned U shape diagnostic, depth jump F1, counts and coverage. No tuning, no generalization claim. Cap 15 min total learning job; abort on nonfinite gradients or memory pressure. Smoke checks first.

S5_01 complete at 3d5c2e2 (exit 0; 69.56 s MPS, fp32; upstream loss subset on CPU). Common raw U AbsRel on 8 synthetic dev scenes: B .27655, fixed B/L .22085, five adapters .27380–.27529. None beat the ensemble; all trade worse open scenes for better enclosed ones. No variant selected. Next: verify trainer/full-size forward-backward, prepare stage-specific timings and matched eval. No additional data access.

S5_02 planned: scene 96, one 1,200-token checkpointed forward/backward per B1, attention and ordered; stage thaw, upstream synthetic losses on CPU; 300 s, 10 GB sampled MPS, no updates. Tests include upstream loader/EMA integration (corrected synthetic fixture provenance tag).

S5_02 complete at 72cabee (exit 0): both adapters passed exact parity, finite gradients on geometry, scale, thawed block, none in frozen branches; process peak RSS 5.47 GB. S5_03 precommit: on new 672×896 procedural scenes 300–311, compare projected patch feature cosine contrast for detecting raw log-z jumps >0.1 at adjacent 60×80 cell centres. Factorial B/L × bilinear-expanded 30×40 vs tiled 60×80. Per-scene AP, exclude tile joins, finite GT pairs only. Primary: does L tiled improve over B global AND B tiled? Fixed features, no tuning. MPS batch 1, 180 s, 10 GB sampled driver cap.

S5_03 at 846229a exit 0, 12 scenes, AP B .3385, dense B .4272, L .3113, dense L .4323. NumPy emitted matmul warnings in the AP reduction despite finite values. S5_03v verification required with independent mean-of-precisions implementation, identical settings, no tuning.

Closeout: S5_03v at 8f93fd3 exit 0, max discrepancy 1.11e−16; frozen B tiles added to the first comparison. 12 architecture tests and two targeted existing tests passed. B, conditional on data, weights and CUDA preflight. See ARCHITECTURE_REPORT.md. No jobs active. No new weight/data downloads, staged images or temporary checkpoints; renders and feature caches existed only in process memory.
