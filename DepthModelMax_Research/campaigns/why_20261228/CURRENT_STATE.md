# Diagnosis runs: current state (2026-12-28 evening)

**Staged on the RTX 4080, not started.**  Starting them before the study finishes postpones the study, so it is the owner's
call.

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

Runs: `rtx4080/manifests/jobs.json` (7, hypotheses in `PREREG.md`), about 6 h.  `detail_vitb__long` needs
`dinov2_vitb14_pretrain.pth` (346,378,731 bytes, dl.fbaipublicfiles.com) in the level field's `weights/` folder first:
fetch it, add it to the download ledger, delete it at cleanup.

To start them next (on the machine, from the study folder): stop the helper that would resume the study when the level
field ends (its command begins `sh -c while kill -0`), then
`nohup setsid sh DepthModelMax_Research/campaigns/why_20261228/rtx4080/run_after.sh PID_OF_RUNNING_WRAPPER > /dev/null 2>&1 &`.
The script continues the paused study when its own queue ends.
