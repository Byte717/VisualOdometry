# Confirmed items, script group C08_r1_r2_gate1 (verifier)

## 1. Common-origin label test: Depth Pro and Depth Pro 2 are two families in the code, one line in the paper
- File: `experiments/R2/a_dimed.py:14-16` (FAM: `'depthpro': ['depth_pro']`, `'depthpro2': [...]`), used at `:52-53`.
- The paper (S1, PAPER_DRAFT.md line 455) names the two variants only as "UniDepthV2, UniK3D and FoundationGeo are three families of their own" and "FoundationGeo counted with MoGe", against "the line table". The line table (section 3.2 definition, Table 3 caption, LINES_SPEC) puts Depth Pro and Depth Pro 2 in one line. The code also splits them, which the paper does not say.
- Printed -> corrected, with only the two Depth Pro families merged (same run order, same seed and draws):
  - N025: -1.1 [-3.6, .8] -> -1.5 [-3.6, .5]
  - N189: -2.3 [-4.5, -.3] -> -2.5 [-4.5, -.8]
- Verdict change: none (the first interval still includes 0, the second still excludes it). The paper draws no conclusion. The fix could be wording instead: say that Depth Pro and Depth Pro 2 are also two families in these two variants.
- Repro: `repro/C08_r1_r2_gate1_1.py`, output `repro/C08_r1_r2_gate1_1.out.txt`. Part (a) matches the stored `experiments/R2/a_dimed.json` exactly.
