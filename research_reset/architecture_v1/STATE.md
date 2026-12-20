# S5 | 1d2bf3d

Local only. Verified existing ViT-B/L SHA-256 against deploy/checksums.txt. Session 2 scratch absent; no DA3, Depth Pro or independent real dev corpus staged. No downloads of weights/data. Architecture candidates: overlapping dense-view feature routing and distribution-guided point decoding. See RULES.md.

Precommitment for local feasibility (not model selection): new procedural pinhole scenes, train IDs 100–111, dev 200–207, alternating enclosed/open; one image per scene. B global at 192 tokens, local L at twice linear density; 12 updates each, batch 1, seed 51, fixed features, new modules only. B, L, fixed geometric ensemble, concat, gated, attention, distribution with and without transport. Common raw U metric AbsRel, median-scale aligned U shape diagnostic, depth jump F1, counts and coverage. No tuning, no generalization claim. Cap 15 min total learning job; abort on nonfinite gradients or memory pressure. Smoke checks first.

S5_01 complete at 3d5c2e2 (exit 0; 69.56 s MPS, fp32; upstream loss subset on CPU). Common raw U AbsRel on 8 synthetic dev scenes: B .27655, fixed B/L .22085, five adapters .27380–.27529. None beat the ensemble; all trade worse open scenes for better enclosed ones. No variant selected. Next: verify trainer/full-size forward-backward, prepare stage-specific timings and matched eval. No additional data access.

S5_02 planned: scene 96, one 1,200-token checkpointed forward/backward per B1, attention and ordered; stage thaw, upstream synthetic losses on CPU; 300 s, 10 GB sampled MPS, no updates. Tests include upstream loader/EMA integration (corrected synthetic fixture provenance tag).
