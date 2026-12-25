# TB1, result: KILLED by its own mark. Stored runs cannot rule out that wrong truth makes up the whole shared place part on DDAD and NYUv2

2026-12-24, 20:55 EST. This is direction 1 of `reasonedIdeas/OTHER_DIRECTIONS_2026-12-24.md`, run with the owner's yes in this session ("Run direction 1").

Status: **exploratory**. I had seen the scratch spreads before writing the rules (see `PREREG.md`). Everything is on exposed sets.

## In one paragraph

The paper bounds the truth's place-to-place error only by the steadier of its two model lines. That leaves DDAD and NYUv2 at "a truth error could give all of it" (reports/PAPER_DRAFT.md, section 5.3). TB1 asked whether any of the 44 stored runs, or the five Gate 1 models, scatters less from place to place than the truth error S that would produce all of the shared place part.

The rule was fixed beforehand: runs that see no camera, minus those that may have trained on the set, with an upper end valid over the choice of run. **On DDAD and NYUv2 the answer is no, so the direction's kill mark fires.**
- DDAD: S = .034. The steadiest eligible run scatters .038 (Depth Pro 2 H), with an upper end of .050.
- NYUv2: S = .053. The steadiest scatters .051 (MoGe-2 ViT-L normal), with an upper end of .062.

This verdict holds under every variant that was tried (below).

**Nothing in the paper changes.** Its sentence "How large the scatter really is on these sets we do not know" stands, and the reason is now sharper: every stored run that sees no camera and did not train on DDAD scatters at least as much as S there. Separating truth error from shared model error on these two sets needs a second, independent truth (direction 5), not more stored runs.

## Numbers (camera unknown; places as in Table 4; e = ln(predicted / measured))

| Set (places) | c_place | S | Steadiest eligible run: SD | Second | Upper end U (Bonferroni over R runs) | Mark |
|---|---|---|---|---|---|---|
| DDAD (50) | .49 | .034 | .038, Depth Pro 2 H | .048, FoundationGeo | .050 (R = 19) | no pass |
| NYUv2 (157) | .77 | .053 | .051, MoGe-2 ViT-L normal | .051, MoGe-3 | .062 (R = 22) | no pass |
| KITTI (28) | .69 | .046 | .034, UniDepthV2 ViT-B | .036, Depth Pro 2 H | .043 (R = 19) | pass, weak (below) |
| iBims-1 (100) | .73 | .129 | .096, FoundationGeo | .113, Uni line | .114 (R = 22) | pass, weak (below) |
| ZEDD (46) | .71 | .286 | .212, FoundationGeo | .314, four-model average | .271 (R = 8) | pass, fragile (below) |
| HAMMER (7) | .77 | .149 | .077, Depth Pro 2 H | .134, FoundationGeo | .114 | too few places; control failed (184 of 200), so bound not reliable |

The full output, including the true-camera group, the "verified five" group and the four other sets, is in `out.txt`. Per-run spreads are in `per_run_sd.csv` and the control draws in `controls.csv`.

**Kill mark (PREREG):** U ≥ S on both DDAD and NYUv2, camera unknown. **It fires.**

## Checks

- **Two blind recounts,** written from `PREREG.md` alone without opening the program (`verification/recounts.json` and the folders `tb1_recount_A`, `tb1_recount_B`). Both agree on every point value and on the run that gives it. Their U agrees within .0005 (one used another seed). Both say the kill fires.
- **An adversarial review** (`verification/review_findings.json`, `verification/tb1_review/`). A copy of the program reproduced `out.txt` and both CSV files byte for byte. The review found the bound's algebra sound: it holds if and only if cov(ḡ, t̄) ≤ var(ḡ)/2, so a run that reproduces the truth's error breaks it. The kill holds under:
  - redraws of clusters of neighbouring places (DDAD U .046 to .049, NYUv2 .063 to .066);
  - a normal-theory upper end (DDAD .053, NYUv2 .061);
  - leaving out each model family in turn (NYUv2 U .062 to .063 for every family, DDAD .049 to .059);
  - the eligibility variants.

  On DDAD even the point value is above S.

## What the review corrected (accepted; the frozen program and its output are left as they ran)

1. **The three passes are weak, and none is claimed.**
   - KITTI rests on UniDepthV2 alone: without it, U is .051 against S .046. A normal-theory upper end gives .054, no pass. Its upper end allows .61 of .69, no tighter than the paper's existing point statement (.56).
   - iBims-1 rests on FoundationGeo alone: without it, U is .158. It allows .56 of .73, the same as the paper.
   - ZEDD has a 5% margin and rests on FoundationGeo: without it, U is .408. It flips under a normal-theory upper end (.288 against .286) and under redraws of 3 or 5 consecutive photo ids (.297, .289). FoundationGeo was released after ZEDD and names unlisted training sets. Like all Gate 1 photos, its "camera unknown" arm was recentred with the true principal point (experiments/R2/PROTOCOL.md).
2. **The upper end is not a 95% bound over a population of places.** The percentile bootstrap at Bonferroni levels misses 6 to 23 times more often than nominal: for one run with n = 28 normal places, .060 against .0026 (`verification/tb1_review/alt_bounds_out.txt`). The marks hold only as statements about these very places, which is what c_place uses. Read that way, sharper controls covered the realised planted error in 200 of 200 plants.
3. **The registered check that the bound works was close to trivial.**
   - It planted a truth error on top of runs that already scatter .75 to 1.1 times S, so it could almost never reach the pass region. Even the bare point value passes it.
   - It gave no evidence. The review's sharper versions do reach the pass region and do cover: model part shrunk to .5 and .25 of its size, planted errors clustered or heavy-tailed (`controls_sharp_out.txt`).
   - **Lesson:** such a check must be shown to reach the decision region before it counts.
4. **Undeclared deviation.** PREREG defines "verified five" as both camera forms, but the program used only camera unknown. Read literally, it passes on DDAD (U .031, from UniK3D with the true camera) and on NYUv2 (.052). Those are true-camera runs (point 6). The kill is defined on the camera-unknown group and is not affected.
5. **An eligibility inconsistency, with no change in any verdict.** UniK3D's shipped config names KITTI, the same kind of evidence that excluded UniDepthV2 on ETH3D. Excluding it moves KITTI's U from .0437 to .0433 (camera unknown) and from .024 to .025 (true camera).
6. **The output says more than the rules allow.**
   - Its per-set lines print "at most (point)" for a minimum over many noisy runs. That point is biased low and carries no confidence level.
   - They print "PASS" for true-camera rows, which the rules only describe.
   - The cap at c_place hides values above it (DDAD camera unknown: B²/V = .62).
   - HAMMER's mark should also read "bound not reliable".
7. **A wrong count in PREREG.** "The 39 runs outside the five models" is wrong: 19 of the 44 runs belong to no family of the five models. The computation is not affected.

## Two points raised by the main lead (from reasoning alone), answered

1. **"The bound needs var(m) ≥ 2·cov(m, t); runs trained on the set or given the true camera can break it."** Yes, and both cases are handled. The bound holds if and only if cov(ḡ, t̄) ≤ var(ḡ)/2 (review, above). Runs listed as trained on the set are excluded by the rules. True-camera runs are kept out of the marks for this reason (below). The 19 runs whose exposure is not verified remain an assumption.
2. **"Picking the smallest spread among many runs biases the bound low unless the choice is repeated inside each redraw."** Partly answered by the rules, and the bias can only help a pass.
   - U is the smallest of each run's own upper end at level 1 − .05/R, a union (Bonferroni) bound, so the choice of run does not have to be repeated inside each redraw.
   - The point value B is biased low (correction 6), and the percentile upper end under-covers (correction 2).
   - All three errors push toward passing. So they make the KILL on DDAD and NYUv2 stronger, and weaken the three passes, which are not claimed.

## Described only, not claimed

- **True-camera runs** scatter below S on DDAD (UniK3D with the true camera, .025; U .031) and on NYUv2 (DepthVLM with the true camera, .040; U .046). Taken at face value, they would allow the truth at most .40 of DDAD's .49 and .57 of NYUv2's .77.
- These runs get the set's own camera file, which comes from the same calibration chain as the truth. The rules ranked them second for that reason.
- So whether the true-camera runs' errors are unrelated to the truth's error per place is the single open assumption. If someone can argue it set by set, the DDAD and NYUv2 doubt shrinks. TB1 cannot settle it.

## Record

- **Command:** `~/.venvs/orin/bin/python -I reasonedIdeas/other_directions_checks/truth_bound/truth_bound.py > …/out.txt`. Exit 0, 14 s of CPU.
- **Machine:** MacBook, arm64, Python 3.11.17, NumPy 2.4.6. No GPU, model, cluster, download or online search.
- **Identities:**
  - repository commit 4884f93a;
  - PREREG sha256 985910bb1c089bea, frozen 20:33:23 EST;
  - program sha256 20c2dfeec744cc8a;
  - inputs: odds_exposed_errors.json.gz 5f013beec5279fd2, errors_44runs.npz 3a4c1fb53e95c176, gate1 zedd d3313343e7c9d797, rellis 294ebf45de9632ce, fiord 1033e01ddba46060.
- **Data:** the ten exposed sets of Table 4, at Table 4's places and photos (NYUv2 654, KITTI 652, ETH3D 373, iBims-1 100, DDAD 1000, DIODE 771, HAMMER 775, ZEDD 46, RELLIS-3D 200, FIORD 92). Rows were matched to the DIMED file and the Gate 1 records by value, with a largest difference of 5e-7 and a check on all five model columns. `rellis_nocomp.jsonl.gz` is not used: it does not match Table 4.
- **Not committed:** `reasonedIdeas/` is untracked, and nothing was registered in DECISIONS.md or the ledger. That is for the team lead.
