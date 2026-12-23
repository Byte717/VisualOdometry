# architecture-2: focal error from MoGe-2's normal head (written 2026-12-23, before any judge-half score)
Kill rule as written with the idea. What it leaves open is fixed here.
- Data: `code/normals.py`, 400 exposed images, moge-2-vitl-normal at 1,200 tokens, saved at 256 px by nearest pixel. The idea asked for about 250.
- Point-map normals n: cross product of central differences, 2 pixels each side. Dropped: pixels whose neighbours differ in depth by more than 5%, outside the validity mask, or where m and n differ in image-plane direction by more than 15 degrees.
- r = ln tan(angle of m) - ln tan(angle of n), weight sin^2(2 x angle of n), weighted median = raw reading. Information I = sum over 16x16 blocks of the mean weight.
- Fusion: ln a = reading x I/(I+k) - offset. k and offset are fitted on the other families' dev scenes, minimising mean |ln focal error|.
- Truth: ln a_true = ln(f_true/f_own). New depth error = own error + ln a. Truth depth comes from the pack's samples.
- Controls: normals taken from another image of the same size; offset alone.
- Oracle: stretching the point map by a_true and reading its own normals must give a_true back. This checks the formula and the sign only.
- Families: ETH3D (both halves pooled), ARKit, Argoverse. Tuned on dev, judge scored once.
