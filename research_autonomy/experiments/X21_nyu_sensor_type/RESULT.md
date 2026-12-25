# X21, first step: result
2026-12-25. One room (Redwood bedroom, Asus Xtion Live against a FARO laser scan), 200 depth pictures, frozen rules (`SPEC.md`, commit e0c8c16) and amendment 1 (`CHANGES.md`, commit 8819764, before any depth was read). One run, one blind recount with its own programs, one fresh reader. No depth model, no GPU.

## Result
**"Method works; one room, no verdict on the type of sensor."** All five gates pass in both counts. The counts agree by section 7 of the rules: same word, b within .01.

**This says nothing about NYUv2's truth.** X21 asked how much the error of such a sensor changes from room to room. One room cannot answer that; **the question stays open.**

| Gate | Needed | Frozen run | Blind recount |
|---|---|---|---|
| 1 Pictures on the scan | 30, and 15 per half | 110; 54 and 56 | 123; 60 and 63 |
| 2 Size of b | at most .15 | at most .025 | at most .025 |
| 3 Planted 3.5% stretch comes back | 80 to 120% | 99.4 to 100.1% | 99.9 to 100.0% |
| 4 Halves of the walk apart | at most .01 | at most .0035 | at most .0033 |
| 5 Range without one quarter of the room | at most .01 | at most .0056 | at most .0050 |

**b = ln(true / camera depth).** Below 0 the camera reads too far.

| Distance | .66 m | 1.5 m | 2.8 m | *3 m* | *4.5 m* | Focal factor |
|---|---:|---:|---:|---:|---:|---:|
| Frozen run | -.002 | -.0071 | -.015 | *-.0159* | *-.0247* | 1.023 |
| Recount | -.007 | -.0112 | -.017 | *-.0179* | *-.0246* | 1.018 |

In this room this camera reads about .7 to 1.1% too far at 1.5 m. The makers' own scale factor for the room is .978 (ln: -.022).

## What limits these numbers
1. **3 m and 4.5 m are not measured.** 99% of the kept pixels are nearer than 2.86 m (recount 2.79 m), half of them nearer than 1.3 m. Beyond that, b is the straight line carried on, and gates 2 to 5 test only this line there.
2. **b holds only together with its focal factor.** The two trade against each other: b less ln(focal factor) at 1.28 m is -.0287 and -.0285, while b itself differs by .004.
3. **An honest uncertainty at 1.5 m is about .004** (gap between the counts, fits without a quarter of the room). The formal spread of .0001 in `RESULT.json` is far too small. Errors that both counts share (same scan, same pictures, things moved between scan and walk; SPEC section 5) are not in it.
4. **The word leans on a setting that the SPEC does not name:** at the end of the fit a pixel may be at most 4 cm from the scan. Both counts used 4 cm, chosen before the real room. In the recount's stages with all pictures, the halves came within .01 only at 4 cm (at 7 cm .0108, at 12 to 30 cm about .025, all at 4.5 m). With the badly fitting pictures dropped, 7 cm passes too.
5. **90 of 200 pictures were left out** by the 60% rule (recount 77), and many lie near that limit. In the recount, leaving them out moved b by about .002 at most.
6. **The frozen fit stopped at its cap of 40 rounds,** not by its own stop rule. The SPEC does not name the cap. The recount did reach its stop rule and agrees.
7. **Gate 3 shows that the fit finds a planted factor again.** It does not show that b is right.
8. **That the recount was blind is its own statement.** Its programs show no trace of the frozen results.

## Cost
Redwood 4.46 GB; X20 and X21 together about 7.5 of 10 GB. Processor time of the two real runs: about .1 h, so about 4.1 of 10 h with X20.

## What next
**My advice: stop here.** The run over five rooms is not approved (24.4 GB). Even a good outcome would rest on an assumption that cannot be tested: that NYU's own calibration is no worse than the maker's default. And this room ends below 3 m; whether the other four reach farther is not known.

Files: `RESULT.json` (frozen run), `RECOUNT.json`, `recount_rc.py` (the recount's program), `amend_columns.py`.
