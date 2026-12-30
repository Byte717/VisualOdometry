# Where next: Opus review (effort max, ran tests on the Mac; condensed by the lead from its report)

- Untouched photos work, but give the same gain as centring, not a second one (centred 0.1943, untouched 0.1911, both
  0.1908).  DIODE worsens under centring alone too.  With untouched photos the grey frame moves raw by only +0.004.
- Per-photo size is an unseen-rooms problem: in training rooms ours matches a strong MoGe-2 descendant kept on the Mac
  (hyb221, 247 M).  Each doubling of Hypersim scenes cut size error 11-17 %, of ARKit rooms 4-5 %.
- Shape, ranked: rooms and training steps; encoder size; resolution; fine detail (perfect detail below 16 px would gain
  only 2 % / 5 %, so the dead patch_64 is not worth a run); decoder; run-to-run noise.
- "1.6x behind released ViT-S on shape" is not like for like (their training sets include ARKitScenes and Hypersim, and
  they were scored at 3,600 tokens).  By set: 1.2x ARKit, 2.2x Hypersim.
- Plan: encoder learning rate 3e-5 and 1e-4 (never varied); no-border base; 32,000 steps; ViT-B; faster loss and loader;
  hold the paused study.
- Ask the owner: more Hypersim scenes; which MoGe-2 is the target; whether hyb221 may teach our model (non-commercial
  weights).
