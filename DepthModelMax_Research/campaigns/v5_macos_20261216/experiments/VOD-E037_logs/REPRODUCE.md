# VOD-E037: how to reproduce

The run folder's `command.txt` names plain `python -m research_reset.vodepth.heal`. **Re-running that line would heal with
uncorrected teacher targets, not E037.** The real command is in `../VOD-E037_hyb221_heal_gt/gt_invocations.jsonl`
(driver `heal_gt.py`, sha256 ee540914bb6d66fad02905a03bc3f44abb1b26937711956cab96a852eae84f0c); `run_e037.sh` launches it.
Never resume this folder with plain `heal run --resume`.

`score_u500.json` is the registered scoring; `verification_workflow.json` holds the independent recompute, the run audit
and the attempt to refute the proposed cause; `verify_*.py` are the independent recompute scripts.
