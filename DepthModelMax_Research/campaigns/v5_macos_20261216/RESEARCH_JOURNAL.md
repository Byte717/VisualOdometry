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

## 2026-12-27 — VOD-E035: copying ViT-L more closely did not make HYB221 more accurate
- Re-budgeted ranks plus a sequential refit of the composed MLPs cut teacher-relative shape variance by about a fifth on dev (a quarter on train), with the parameter count unchanged.
- Against ground truth the primary arm was not better: U oracle +2.49 lp vs H0 (inconclusive, near refuted), U raw +3.84 lp. H0 stays.
- Prediction record: gate pass (predicted 0.8) correct; dev U oracle predicted -1.2 lp, measured +2.49: wrong.
- Reading (hypothesis, one exposed 104-frame split): at H0's level, distance to the teacher no longer tracks ground-truth error; later selection and training should carry ground-truth terms, not teacher distance alone.

## 2026-12-27 — VOD-E037: correcting the teacher's targets with real focal and scale made HYB221 much worse
- Idea: keep the teacher's shape, take focal and metric scale from train-frame GT. 500 updates, frozen neck/heads, 132 train frames.
- Result (dev_select): U raw +20.40 lp [+14.09, +26.54] vs HYB221 (refuted); K raw +9.08; U oracle +2.52 (inconclusive). After per-image median alignment the loss is only +2.6 lp, so it is mostly a per-image scale/level error; ARKitScenes shape also worsened (+8.5 lp).
- The student's focal and scale moved longer/farther on every family and overshot.
- Causes, from records (none isolated by an experiment): (1) the target is teacher + correction, but HYB221's focal error differs from the teacher's (ARKit +0.041, Argo -0.002, Taskonomy -0.005 vs ViT-L +0.009, -0.099, -0.035, on dev full frames): smaller on Argo and Taskonomy, larger on ARKit, where a positive correction pushes the wrong way; (2) the correction was measured on random crops: on the same 132 frames at full size ViT-L needs focal/scale corrections of ARKit +0.009 / -0.016, Argo -0.095 / +0.065, Taskonomy -0.026 / +0.015 (focal log error / needed log scale), while the crops gave ARKit -0.034 / +0.018, Argo -0.139 / +0.099, Taskonomy -0.034 / +0.019; (3) the student ended further above ViT-L than the average correction (focal +0.075 / +0.154 / +0.053 vs +0.034 / +0.139 / +0.034), although from its own start it moved less than the correction on Argo and Taskonomy; unexplained.
- Prediction record: all four registered predictions wrong.
- Method lesson: before using a measured bias as a training target, measure it on the images and the model it will apply to (full frames, the student), not on augmented crops of the teacher.

## 2026-12-27 — VOD-E038 built: training HYB221 on measured depth, for the owner's GPU machine
- Nothing was trained. This entry records the design, the review and what is unverified.
- Design (Amendment 38): ARKitScenes, Argoverse2 and Taskonomy groups from the training side of the vod1 split; a holdout of 80 visits, 80 logs and 32 buildings; arm S upstream losses against measured depth, arm SD with an added ViT-L shape term; same data order and step count; verdicts against untrained HYB221 on the holdout.
- Predictions (guesses): SD beats untrained 0.65 (-3 lp); S beats untrained 0.45 (-1.5 lp); SD better than S 0.6.
- Review before any run found faults that would have spoiled it (Amendment 39): a GPU error during the final read would have been stored as failed frames and still produced a winner; a lost dataset family was silently left out of the three-family mean; the loader's redraw rule would have zoomed Argoverse2 training crops onto the LiDAR band (median view area about a third smaller); a lost GPU would have left the run waiting for ever. All fixed with tests.
- Method lesson: an augmentation default that counts labelled pixels changes meaning when the labels change from completed to raw sparse depth.
- Data shortfall recorded before the run: 78 Taskonomy training buildings, not 90.
