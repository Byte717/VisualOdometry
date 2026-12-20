# Research journal

## 2026-12-16 session 1
- Read AGENTS.md / V5_RECONNAISSANCE.md; verified code identity 513aec99a38a1095 (working tree and archived copy). Consolidated AGENTS.md (duplicate blocks merged, MacBook restriction reconciled with the campaign exception) and committed a scoped snapshot (ca4328a). The old and working-tree AGENTS.md copies are in manifests/.
- moge package: pinned MoGe repo is MoGe-3 (requires python>=3.10, heavy deps). moge.model.v2 imports fine on 3.9 from source via PYTHONPATH; no pip install needed. utils3d_moge imports as the fallback name.
- D000: all five local checkpoints run on CPU and MPS (fp32). CPU/MPS agree to <=5.5e-6 relative. SHA-256 of A.vitl, A.vitb, V4-A1, decoder export match the archive registry.
- Downloaded NYUv2/KITTI/DIODE/ETH3D archives (2.43 GB) for the diagnostic cohort. Archive row counts match the historical protocol (654/652/325+446/454).
- Pilot observation (2 KITTI + 2 NYU images): the learned global correction delta_g has the SAME sign as the base's log bias on both domains (KITTI: base under-estimates, delta_g negative; NYU: base over-estimates, delta_g positive), i.e. it moves predictions away from the oracle. To be quantified on the full cohort.
- D003 synthetic: the MoGe LM focal/shift solver fails when the affine shift is large and positive (z_pred<=0 at the t=0 start: non-finite residuals or collapse to f~0 with thousands of z+t<=0 pixels), reproducing the C-11 signature. A feasibility-constrained 1-D global solver (depthModelMax/v5/geometry.py) fixes those cases.
- D001 main sweep (27 min, 200 images x 5 models x 2 cameras, MPS fp32): image-level reproduction of archived KITTI AbsRel (median |diff| 4e-4). Decoder/scale adaptations: aligned error unchanged; delta_g uncorrelated with oracle; baseline under-predicts depth in all domains.
- D002: focal term explains DIODE bias (true K removes it), KITTI bias remains (scale head). Focal -> depth scale elasticity 0.74-0.87 (synthetic 0.88).
- D003: synthetic LM failure reproduced; constrained solver written and tested; real cases parity (<=1e-3 shift).
- D004 tokens: effects small. D005: boundary degradation of decoder is scale-only (KITTI/ETH3D only; other domains have no GT edges at the 0.1 threshold).
- D006: -sigma^2 tilt verified; sparse-mask centering leak up to 0.22*amplitude. D007: probes fail scene-grouped CV (n=200, 5 cameras); within-domain focal explains 12-52 % of scale variance. D008: distribution wide/skewed; decision rule = tilted median. D009: r=0.914 reproduced; shape effect of 439 qualifiers ~0.
- Cleanup: archives and source clones deleted; cohort retained. Wrong turns recorded: first zsh word-splitting bug created stray directories in scratch (removed); an early placeholder file in campaigns/ (removed).
