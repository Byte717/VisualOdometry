# X19 RESULT: blind recount of TB1 (truth bound). PASS: TB1 confirmed, and its KILL holds

**Date:** 2026-12-24, about 21:20 EST. Session X19, started by the team lead (local_01a59c2b).
**Rule:** `reasonedIdeas/other_directions_checks/truth_bound/PREREG.md`, sha256 985910bb…0472f02.
**Scope:** bookkeeping only. No GPU, no model, no map read, nothing downloaded. About 6 CPU seconds in all.
**Exposure:** all ten sets are exposed [E]. The camera is unknown (the headline) unless a line says otherwise.

## Order of work, as committed

- **6f21b3b:** `RECOUNT_PLAN.md`. The plan, its readings and its pass/fail marks were committed before any value was computed.
- **2af39ea:** `recount.py`, written from PREREG.md alone and run once (exit 0), with its outputs and `FORECAST.md`. Up to this commit no TB1 output had been opened.
- **This commit:** `compare.py` and `compare.out.txt`, which compare the committed recount with TB1's `out.txt`, `per_run_sd.csv` and `controls.csv`; and this page.

TB1's files were only read, never edited.

Two more blind recounts were started as a workflow and stopped at the team lead's request before they ran anything. Only their `READINGS.md` files exist, in `blind_agent_1/` and `blind_agent_2/`. They are left uncommitted.

`recount.out.txt` also prints two figures described afterwards, ρ_min and the drop of model families. By the team lead's decision they are not reported here; TB1's own RESULT.md covers them.

## 1. Registered verdicts

The Table 4 positive control passed before any comparison:
- n, c, c_place, S and the steadier line equal the printed values on all ten sets;
- the npz columns equal the Table 4 file within 5e-7;
- the gate1 arms match the Table 4 rows one to one, within 5e-7.

| Set (places) | R | B (run) | U, TB1 / X19 | S | Plants passed, TB1 / X19 | Mark |
|---|---:|---|---|---:|---|---|
| DDAD (50) | 19 | .038 (Depth Pro 2 H) | .050 / .050 | .034 | 200 / 200 | **no pass** |
| NYUv2 (157) | 22 | .051 (MoGe-2 L normal) | .062 / .063 | .053 | 200 / 200 | **no pass** |
| KITTI (28) | 19 | .034 (UniDepthV2 B) | .043 / .044 | .046 | 200 / 200 | PASS: at most .61 (TB1) / .62 (X19) of c_place .69 |
| iBims-1 (100) | 22 | .096 (FoundationGeo) | .114 / .114 | .129 | 200 / 200 | PASS: at most .56 / .57 of .73 |
| ZEDD (46) | 8 | .212 (FoundationGeo /U) | .271 / .273 | .286 | 200 / 200 | PASS: at most .64 / .65 of .71 |
| HAMMER (7) | 22 | .077 (Depth Pro 2 H) | .114 / .115 | .149 | **184 / 187** | too few places; positive control **fails** |
| FIORD (4) | 8 | .054 (MoGe-2 /U) | .071 / .071 | .076 | not planted (not a headline set) | too few places |

What this means:
- **KILL:** U ≥ S on both DDAD and NYUv2, in TB1 and in X19. By PREREG the direction is killed.
- **Passes:** KITTI, iBims-1 and ZEDD.
- **HAMMER:** its plant control failed (184 of 200 in TB1, 187 in X19), so by PREREG it reads "bound not reliable", besides having too few places.
- **Other sets:** DIODE, ETH3D and RELLIS-3D give no pass, but their place part is not above 0, so the doubt does not count there.
- **Null control:** δ = 0 gives B exactly on all six headline sets, in both counts.

## 2. Comparison with TB1, against the marks fixed in the plan

| Mark | Result |
|---|---|
| Every point SD_r identical at TB1's precision (5 decimals) | **368 of 368** |
| Every camera group, eligibility and "verified five" flag identical | 368 of 368 each |
| Every eligible count R identical | 30 of 30 (ten sets × camera unknown, true camera, verified five) |
| B, second-smallest and their runs identical (3 decimals) | 30 of 30 |
| Each U within ±.002 | 30 of 30. Largest difference .002 (ZEDD .271 against .273, twice) |
| Headline marks and the KILL line identical | yes |
| Plant counts within ±3 | 6 of 6. HAMMER 184 against 187, at the edge |

**Verdict: PASS.** TB1 is confirmed, with no mismatch against the marks.

Notes, none a mismatch:
- **"Verified five".** TB1 read it as the five models within camera unknown. That is one of the three readings I printed, and it agrees in full. The pooled reading and the true-camera reading are in `recount.out.txt` only.
- **U on DIODE, verified five.** TB1's U came from moge2 and mine from moge2_vitl_normal. The value agrees (.098). The quantiles of two runs lie close, and the random streams differ.
- **Capping.** TB1 caps "the truth can give at most" at c_place (for example 0.49 on DDAD). My table prints B²/V and U²/V uncapped (for example U²/V 1.05 on DDAD). The numbers are the same.
- **Two values sit on their tolerance:** ZEDD's U (±.002) and HAMMER's plant count (±3). The KITTI pass has a margin of .002 to .003 (U .043 or .044 against S .046), about as large as the difference between two random streams. It is the line most likely to change under another seed, as forecast.

## 3. Limits

- **The assumption.** The bound needs the run's place error g to be unrelated to the truth's place error t, so that var(ē) ≥ var(t̄). The plant control draws δ independently of every run, so it cannot test this assumption. A run that reproduces the truth's error, by training there or by chance, breaks the bound without any sign.
- **Places on NYUv2 and DDAD.** The Table 4 file holds only integer place labels: 157 for 654 NYUv2 photos and 50 for 1,000 DDAD photos. The brief describes them as blocks of photo numbers. They were never checked against rooms or drives.
- **A common offset.** The bound cannot see a push common to a whole set: such an offset does not enter c_place.
- **The cut (X17) does not invalidate it.** S, c_place and every SD_r come from the same stored per-photo errors of the same cut photos. The cut can change what the errors are, but not the comparison between them.

## 4. Registered consequence

Per PREREG, after the KILL the question goes to direction 5 of `reasonedIdeas/OTHER_DIRECTIONS_2026-12-24.md`: a set with two kinds of truth. As written, direction 5 needs the owner's time and a purchase, so it is the owner's decision. X19 does not act on it. The team lead is separately asking the dataset session about two-truth sets that are already open or on iLab.

For the paper, section 5.3's "how large the scatter really is on these sets we do not know" stands. The team lead decided that no paper sentence is proposed from X19.

## 5. Record, facts only, for the main lead to reconcile in DECISIONS.md

| Time | What | Where |
|---|---|---|
| ~20:25 EST | Owner's "Run direction 1", in an unnamed session | PREREG.md |
| 20:33 | PREREG written and hashed | PREREG.sha256.txt |
| 20:34 | TB1 ran | TB1 out.txt |
| 20:32 | Direction 1 "waits for the owner's own answer" | D145 |
| ~20:55 | Owner's "Approve 1 and 2" | team_lead/OWNER_DECISIONS.md |
| 20:52 to 20:53 | TB1's `verification/` and `RESULT.md` written | file times |
| 20:57 | TB1 folder committed by the directions-review session | 5096682 |
| 20:58 | TB1 filed "killed by its own mark; nothing in the paper changes" | D148, 3b294c3 |
| 20:58 | "X19 stopped as redundant" | team lead's log |
| after D146 | "held by the team lead" | CURRENT_STATE |

Discrepancies:
- The brief for X19 said the folder was untracked and had no RESULT page, no blind recount and no D-number. When X19 started (about 20:55), RESULT.md and the two recounts already existed. The commit and D148 followed two to three minutes later.
- The team lead's stop was queued and reached X19 after the recount was committed. The team lead then asked X19 to finish short.
- D148 and this page agree on every value. D148 quotes DDAD .038 (U .050) and NYUv2 .051 (U .062).
- Still untracked under `reasonedIdeas/`, outside TB1's folder:
  - `REASONED_IDEAS.md`;
  - `other_directions_checks/power_audit/classify.py`;
  - `other_directions_checks/power_audit/units.json`.
