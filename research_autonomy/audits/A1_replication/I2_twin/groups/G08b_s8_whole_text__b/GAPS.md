# Gaps

The returned values were cut to fewer digits than the saved scripts write, by a step that no script holds.
Written in run.py (write_rounded): point, lo, hi to 5 significant digits; lo_sd, hi_sd to 3.

Rows whose point, lo or hi change under this step (35): L621.3, L621.4, L621.5, L643.1, L645.1, L645.2, L645.3, L645.12, L645.13, L647.1, L647.2, L647.3, L647.4, L647.5, L647.11, L647.12, L647.13, L647.14, L647.15, L647.17, L647.19, L647.20, L649.1, L649.2, L649.3, L649.7, L649.8, L649.9, L649.10, L649.11, L649.12, L649.13, L649.14, L649.15, L649.16

Text fields (method, ambiguity, alternatives labels) are the scripts' own wording, not the shorter returned wording.

Still not equal within 1e-9 (last digit of the returned value differs from any single rounding rule; same class): L621.5, L647.14, L649.2, L649.7.
