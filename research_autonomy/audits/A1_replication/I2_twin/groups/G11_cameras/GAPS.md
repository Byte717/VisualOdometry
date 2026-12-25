# Gaps
- All DIODE rows (L75.4, L351.2, L351.3, L512.2, L534.*): the SIFT matching and RANSAC step is not rerun. It ran on iLab on the 771 DIODE photos (match_remote_body.py via run_match.py), which are not on this Mac, and the twin uses no network. Its per-scan outputs match/*.json and match/*.npz are pinned as bundle inputs; this is an intermediate of the replicator, not a raw file. Pairing, fitting and aggregation are recomputed.
- diode_names.txt: the leading "./" is stripped from diode_names_raw.txt and its last line (a meta.json, not a photo name) is dropped inside run.py (was done inline).
- L651.1, L651.3, L651.4, L651.w1: build_return.py edited to read hammer_runs_fixed.py output (reading A) instead of the suffix selector; method and ambiguity text rewritten.
