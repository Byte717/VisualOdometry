# Diagnosis runs: current state (2026-12-28 evening)

**Queued on the RTX 4080 at 21:40 on the owner's word ("run them first").**  They start when the level field's long
pass ends (about 22:13) and should end about 04:00; the paused study then continues by itself.

Checked before queueing: all seven designs took training steps and predicted on the graphics card (peak 4.9 GB); the
three new module entry points each did a two-step run with scoring on the real 9,049 photos (same data digest
6d2a85dbcf15 as the controls; the trial runs were deleted); `detail_vitb`'s weights are downloaded
(`manifests/downloads_20261228.json`).

Source: three outside reviews (GPT-6.3-astra, GPT-6.2-astra-pro, GPT-6.2-sol-pro, via a sandboxed OpenCode job) given our
code, the MoGe-2 copy's code and the finished results.  Their code is in `research_reset/match/variants_{loss,arch,scale}.py`
(22 designs; all built and took two training steps on the 4080's processor; the ViT-B ones without pretrained weights).

Their claims, checked against the code:
- Right: the base design loads only encoder blocks 1-8 of 12 (`candidates.py`, `load_encoder`).
- Wrong: the reported constructor bug in `variants.py` (`ds` does have a bias).
- Right but intended: `detail_ray` trains half of its unknown-camera photos with the true camera's rays; test time always
  uses estimated rays.  Read the study's ray comparison with that in mind.
- Not checked against the photo convention: a half-pixel offset in the augmented intrinsics (`data.py`).  It applies to
  every model alike.

Runs: `rtx4080/manifests/jobs.json` (7, hypotheses in `PREREG.md`), about 6 h.

If the machine restarts: start them again with
`nohup setsid sh DepthModelMax_Research/campaigns/why_20261228/rtx4080/run_after.sh > /dev/null 2>&1 &` (finished runs
are skipped), and start the study with `run.sh` once they are over.

## Check-ins and analysis (22:15-22:30)

The new set started at 22:12.  A recurring check every 30 minutes was set in the owner's Claude session (session-only):
progress, failures, `diagnose.py` on newly finished runs, findings in `ANALYSIS.md`.
