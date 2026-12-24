# K53: how much of the size error inside a data set is a lens guess that jumps from photo to photo? (14:37 EST, 2026-12-23, written before any run)
**Explanation only. No mark, no method, no prototype follows from it.** It needs other photos of the same camera, so it is outside the goal "one photo". It repeats the idea of camera-1, Test A (4.8% [-0.6, 9.6], bar 5, not reached), in a direct way. Origin: `context/driver/X10_fresh_ideas.md`, with the judge's amended test.
**Seen before:** on ten exposed sets an estimate from stored runs gives 13.5% [9.5, 17.2]; without KITTI and DDAD 8.5% [3.9, 13.0]; true lens -2.9% [-10.3, 4.0] on ten sets, 25.2% [17.2, 32.3] without HAMMER and RELLIS-3D. This run can only confirm or correct these numbers; it is no fresh evidence.

**Data.** Block B's dev half: 330 exposed photos, ten sets, places as in `b_panel.py`. The judge half stays closed. A "camera" is one set, split where a set holds several cameras or image sizes with a different true focal (rule: true horizontal field of view apart by more than 2%, or another image shape). A camera with fewer than 3 places is not pooled; its photos keep their own guess, and their number is printed.
**Models.** The four members of the frozen ensemble, equal weights in ln.
**Arms**, each member with its own lens guess (`fov` of its no-camera run):
- **U:** no camera (stored).
- **own:** the photo's OWN guess given back as if it were the known focal. This is the control for the change of mode.
- **pool:** the mean of ln focal (in units of image width) over photos of OTHER places of the same camera, places equal, given as the known focal.
- **K:** the true focal (stored).
**A0** (no model run): new error = e_U + .65 x (pooled ln f - own ln f), per member, then the ensemble. **A1:** `own` and `pool` really run, `predict.py`, regime S. A1 runs whatever A0 gives, because it costs about .2 GPU hours.
**Print.** Mean |e| of the ensemble, sets equal, places equal inside a set, and the gain over U of own, pool (A0 and A1) and K: on ten sets, without KITTI and DDAD, and each set alone. 95% intervals from 2,000 draws over places inside sets; the sets stay fixed. Also pool against own, pool against K, and the same after each arm has lost its own set average (signed mean of places).
**How it may be told.** If `own` differs from U by more than .01 in mean |e| or in any set by more than .02, the change of mode matters, and only pool against own is told, with this reason. Otherwise pool against U. If A1's gain on ten sets is under 5% or its interval touches 0: "not shown in the direct run". It is never called a new method, a result on new cameras, or a single-photo gain.
**Check.** Independent reading of the code before the one scoring run; the lead commits it first (D47).
