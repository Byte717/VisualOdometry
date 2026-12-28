# State, 2026-12-27 night
- Depth Pro weights: .scratch/depthpro75_20261227/weights/depth_pro.pt, 1,904,446,787 bytes, sha256 3eb35ca6...0ce (matches
  the publisher's LFS record).  Code: .scratch/.../code (ml-depth-pro 9e65e4d, hashes match research_reset's earlier audit).
- Parameters (MEASURED from the state dict, fp16): 951.99 M = patch ViT-L 303.74 + image ViT-L 303.74 + FOV ViT-L 303.74
  + decoder 19.67 + rest 21.10.  Without the FOV ViT: 648.3 M = 68.1 %.
- research_reset/match/base.py: interface.  Outside jobs building moge_s, depthpro_s, protocol, challengers.
- Pending: benchmarks at native resolution (MoGe eval archive: NYUv2 246 MB, iBims-1 41 MB, DIODE 573 MB), ARKit VGA frames
  (vga_wide matches about half of the lowres stamps: pick frames that have both).
- The JEPA screen (campaign jepa_mac_20261227) is still training and holds the GPU; owner not yet asked to stop it.

## Later the same night
- research_reset/match/: base.py (interface), bench.py (NYUv2 654 / iBims-1 100 / DIODE indoor 325 at native size; tested),
  frames.py (640x480 ARKit frames, trial aligned: corr 0.999, depth within 3 mm; full fetch running, ~3.5 GB), originals.py
  (released MoGe-2 / Depth Pro on bench.py; written, not yet run: needs the GPU).
- Protocol draft: external_protocol_gpt62sol.md (adopt after review; its tuning + 3-seed budget needs step times first).
- Jobs running: moge_s (Astra), depthpro_s (Astra Pro), challengers (Astra), hypersim fetcher (Sol Pro).  h5py 3.12.1 is in
  .scratch/depthpro75_20261227/pydeps (not installed into globalEnv).
- Old small-image reference (not the level field): MoGe-2 ViT-B, U, raw AbsRel dev .1838, NYU .1041; one size factor fitted
  on 230 training photos gives .1882 / .0918 (jepa campaign experiments/BIG_moge2_vitb_t1200).
