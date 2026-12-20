# S5 | 1d2bf3d

Local only. Verified existing ViT-B/L SHA-256 against deploy/checksums.txt. Session 2 scratch absent; no DA3, Depth Pro or independent real dev corpus staged. No downloads of weights/data. Architecture candidates: overlapping dense-view feature routing and distribution-guided point decoding. See RULES.md.

Precommitment for local feasibility (not model selection): new procedural pinhole scenes, train IDs 100–111, dev 200–207, alternating enclosed/open; one image per scene. B global at 192 tokens, local L at twice linear density; 12 updates each, batch 1, seed 51, fixed features, new modules only. B, L, fixed geometric ensemble, concat, gated, attention, distribution with and without transport. Common raw U metric AbsRel, median-scale aligned U shape diagnostic, depth jump F1, counts and coverage. No tuning, no generalization claim. Cap 15 min total learning job; abort on nonfinite gradients or memory pressure. Smoke checks first.
