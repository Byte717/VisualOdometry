# X34b run log

- **2026-12-25, before the freeze.** The group may hold one node at a time, and another session's job (x36b, limit 2 h) held rlab3 (RTX A4000, 16 GB). On that card, smoke4 put pass 1 alone at about 41 min, so under the original 1.0 GPU h cap the description arms would be cut. I asked the lead to choose between (a) waiting for ilab3 (RTX 4500 Ada) at the 1.0 h cap and (b) running now on rlab3 with the cap raised.
- **The lead's answer (relayed, 2026-12-25):** "(b). Run now on rlab3 with X34b's cap raised to 1.3 GPU h (limit 65 min, hard stop 60). The verdict doesn't depend on the card, and the description arms (CORP code, W-F-mix) are worth having. Note the card change and the raised cap in RUN_LOG."
- **Applied before the freeze:**
  - Slurm limit 65 min, hard stop 60 min;
  - the description arms may start until 50 min, since pass 1 ends near 41 min on the A4000;
  - the job is not pinned to a node;
  - G2's limit depends on the card: 1e-6 on X34's RTX 4500 Ada, 1e-4 elsewhere (RULES §5).
