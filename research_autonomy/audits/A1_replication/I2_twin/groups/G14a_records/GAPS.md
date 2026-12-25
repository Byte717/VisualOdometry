# G14a_records: values that the saved scripts held as typed constants

The original assemble.py typed these in. The twin derives them as below.

| Row | What was written |
|---|---|
| L313.w2, L314.w1 | number of scene labels in the Gate 2 ETH3D labels (gate2 eth3d_scenes) |
| L317.2 | number of lens_<model>.jsonl files |
| L319.1 | number of rows of x1K1_counts.jsonl |
| L319.w1 | rows with donors5 >= 1 in counts.jsonl and counts_tight.jsonl |
| L323.7, L323.11, L323.13 | 100 x informative / units; informative - proxy; units - informative (from the PA1 recount) |
| L327.4, L327.5 | parsed from the forecast table of X5_ideas.md (rows "Outcome", "So C1 passes") |
| L329.w1 | number of b[0-9]_stage1.jsonl files |
| L331.1, L331.w1 | rows and distinct families of b1_stage1.jsonl |
| L359.1, L505.2 | ETH3D photos in scenes delivery_area, pipes, terrace. SUBSTITUTE INPUT: the iLab .index.txt was not saved, so recompute/G09_s8_cuts__a/ilab/moge_eval_meta.tsv (another replicator's raw iLab copy, 454 ETH3D meta.json paths) is used; unlocked count checked against errors_44runs.npz |

Still typed constants (judgements or a structural count, no computation possible from a record):
L49.w1, L49.w3, L320.w1, L320.w2, L321.w1, L323.w3. The row ids named in method texts are also fixed text.
