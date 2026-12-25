"""VO-Depth build (REASONED_IDEAS.md Round 15 plan of record; Round 17 test sequence).

Single-image metric depth only.  No module here imports anything at package import time; entry points import
`research_reset.vodepth.assets` first (scratch paths, caps, ledger, RR_CKPT_* defaults) and call `assets.setup()`.
"""
