# Next steps (ordered; nothing below is authorised yet) - updated session 3

1. **Stage 0-1 on a GPU (<= 5 GPU-h; owner decision on hardware):** `bash research_reset/scripts/s3_gpu_stage0.sh start`, then `... status`. Produces CUDA parity, bf16, throughput/memory tables. Replaces the scenario column of COMPUTE_BUDGET.md.
2. **Data decisions (owner):** accept or decline the ARKitScenes, Taskonomy and Argoverse 2 terms; manual IRS download (`manifests/real_data_access_s3.json`, sub-GB samples). Then validate the four adapters on real files with `scripts/s3_validate_real.py` extended per dataset (same checks as Hypersim/TartanAir).
3. **Budget decision for Stage 2** using the measured images/s (E-test as proposed needs >= ~8 supervised B1 images/s to fit 30 GPU-h; otherwise E-lite/E-short or a larger budget).
4. **Stage 2-3 (separate authorisation):** B1 / B1x / E arms, preregistered gates unchanged (EXPERIMENTAL_PROTOCOL.md). Needs the dev-family downloads (SUN RGB-D non-NYU, TUM, nuScenes val).
5. Only after a positive Stage 3: ViT-L confirmation, FoundationGeo transfer, parameter-matched architecture tests with the same trainer.

Not to repeat: small-data learned scale corrections; GLX-type re-routing modules without a mechanism; multi-teacher committees for scale; running the training loss on MPS (segfault).
