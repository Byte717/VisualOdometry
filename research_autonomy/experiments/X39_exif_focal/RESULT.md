# X39 stage 0 result (2026-12-30, ilab3 CPU, 903 s; rules frozen f22b9155)

**Verdict: GO** under every pre-registered scenario (diagonal and width-based 35 mm conventions × with/without close-focus photos). Data: 38,757 Wikimedia Commons photos in the EXIF pool (4,852 camera clusters); trusted set T = 32,917 photos (4,328 camera models). Commons photos are training-pool photos: this is a description of teacher focal error, not a test result. Outputs: `research_autonomy/results/x39/stage0/` (REPORT.md, summary.json, CSVs, per-photo `photos.csv.gz`).

| Mark (T, diagonal) | Value [95% CI, camera-model clusters] | Needed |
|---|---|---|
| De-biased median \|ρ_ens\| (ln focal error after removing each camera class's median) | .0988 [.0892, .1094] | ≥ .08 |
| Share with de-biased \|ρ\| ≥ .087 | .537 [.507, .566] | ≥ .30 |
| Raw median \|ρ_ens\| | .0878 [.0806, .0958] | (context) |

ρ = ln(tan(fov_pred/2) / tan(fov_exif/2)), horizontal field of view; ens = equal-log mean of the 5 teachers.

**Where the signal is (lead reading, not a mark):**
- Interchangeable-lens cameras (28% of T): de-biased error .236, bias +.229 (teachers think the lens is ≈ 26% wider than it is; telephoto lenses). Compacts/other (9%): .133. **Phones (58%): .061, below the .08 bar.**
- Excluding consensus-flagged photos (15%, where ≥ 4 of 5 teachers disagree with EXIF by > ln 1.25 the same way) gives DROP (.071): a sensitivity only, by the frozen rules, but it says much of the signal sits in gross teacher–EXIF disagreements (telephoto, or EXIF/crop errors).
- Per teacher, median \|ρ\|: MoGe-2 L .110, MetricAnything .104, FoundationGeo .139, UniK3D .108, UniDepthV2 .096; **MoGe-2 ViT-B (the student's start) .145, signed +.113** (fov too wide → depth too small), consistent with X38a's mean web correction +.12.
- Implied depth-scale movement if the focal were EXIF: ensemble target 6.4% median, ≥ 5% on 57% of photos.

**Consequences (P3_RULES v1 branch "X39 GO"):** the H2×H4 factorial runs on the EXIF pool (X39's T − close-focus key list), 4 cells at 2,000 × 32 steps. Caveat for the claim: the gain is expected on interchangeable-lens/telephoto photos, not phones; the final-test sets (fixed-lens rigs) may not show it, so P3 should also report the H4 effect by camera class on a held-out EXIF split.
