# Overnight results (seed 0 unless said; dev AbsRel raw, camera unknown)

## Run 1: detail12 with MoGe-2's shape terms x 5 (`detail12_moge5`, old photos, 03:30)
0.224 against `detail12` 0.234: -0.010 (95 % -0.019 to -0.001), 4.3 %: under the 5 % bar.  Shape 0.099 / 0.136 against
0.107 / 0.149 (-7.4 % / -8.8 %; -0.0105, -0.015 to -0.006): under the 8 % bar on ARKit, over it on Hypersim, so not a
"shape gain" by the rule.  Against the MoGe-2 copy read its best way (0.217): +0.007 (-0.007 to +0.022), neither beaten
nor matched; shape still behind (+0.006, +0.002 to +0.009).  Hypersim raw 0.184 against the copy's 0.192, ARKit 0.264
against 0.242.  22.9 M weights against 35.1 M.  Opus predicted .225.

Where the rest is (ARKit dev, raw / signed log size bias; after the result, so a hint, not a test):
photos under 1 m (91 of 300): ours 0.430 / +0.27, copy (own readout) 0.394 / +0.15; photos over 1 m: ours 0.191 / -0.01,
copy 0.203 / -0.07.  Our design is ahead on the farther photos and loses on close-ups, which it sizes too big.
