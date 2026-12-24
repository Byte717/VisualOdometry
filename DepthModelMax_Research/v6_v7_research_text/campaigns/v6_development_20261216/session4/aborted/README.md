S1v0 (aborted 19:05, 76 of 150 steps, no held-out evaluation was run): the first decoder emitted ONE global/local log-scale pair shared by the unknown-camera (U) and known-camera (K) solves.
Monitor at step 50 (fit-family groups withheld from fitting, NOT the held-out family): rel_U -11.3 %, rel_K +8.7 % - U and K need systematically different corrections (the U solver focal is biased,
session 2), so a single regime-blind output is a design error, not a finding about representation learning. Fixed before any held-out result existed: the decoder now has separate U and K
output channels (regime is a flag selecting the output, NOT an input feature; no camera numbers enter the decoder). The partial run is kept here as evidence.
