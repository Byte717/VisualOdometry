# Next experiments (ordered; nothing below is authorised yet)

1. **E020 — camera-consistency audit of frontier models** (inference only, MacBook, ≈ 5–7 GB weight downloads → owner approval). Protocol and gate: FINAL_RECOMMENDATION.md §20.
2. **Novelty search** (no compute): consistency/equivariance losses for metric depth 2024–2026; UniDepthV2 invariance loss details; whether MoGe-3 / MetricAnything / Depth Pro 2 report zoom consistency.
3. **Trainer integration smoke** (GPU machine, minutes): port `models/losses.py` into the upstream `train_moge12.py` loop; fake-data run of B1 and E for 50 steps; measure images/s and memory; record parity of B0 evaluation with E001.
4. **Pilot P-1 (ViT-B)** only if E020 passes: arms B1, B1x, E, E-sym, E-scaleonly × 2 seeds (EXPERIMENTAL_PROTOCOL.md, `configs/pilot_P1.json`).
5. Gate G1 → P-2 (ViT-L) → P-3 (FoundationGeo transfer) → request for larger-scale fine-tuning.

Not to repeat: small-data learned scale corrections; GLX-type re-routing modules without a mechanism; multi-teacher committees for scale; sparse-view consensus labels.
