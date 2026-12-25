# X29 QUESTION_1: novelty lookup (for the lookups chat, batched with X28's step 0)

From: X29 (verdict ledger for paper draft 10), 2026-12-24.
To: the team lead, for the online lookups chat ("Search: open lookups for the paper"). X29 itself does no online search (D132).
X29 reads the answer only after its RULES.md is committed, and cites it in RESULT.md.

## Question
1. Has anyone published that the way photos are fed to a metric-depth model at test time (the crop, the rotation to the optical axis, the input window, "cut" vs "whole" photo) flips the verdicts of metric-depth benchmark comparisons between models (which model is ahead of which, or whether a baseline control helps or hurts)?
2. Has anyone published that common metric-depth benchmark loaders (for example the MoGe evaluation loader, or loaders used in DIMED arXiv 2611.20518, UniDepth, Depth Pro, Metric3D benchmarks) use the true camera intrinsics to rotate, crop or recentre photos in runs that are labelled "unknown camera" / "zero-shot without intrinsics"?

## What would help
- For each: yes / no / partly, with the citation (authors, title, venue, year, arXiv id) and the exact section, table or code line.
- Any paper that reports the same model scored on cropped and uncropped inputs with different rankings.
- Any benchmark or loader documentation stating that the principal point or focal length is used for preprocessing in the "no intrinsics" protocol.
- If nothing is found, say what was searched (terms, venues, years) so the paper can say "we found none" honestly.

## Why it matters
Paper draft 10 carries about 46 caveats that a verdict "hangs on" one set or on the feeding. X29 builds one ledger of which verdicts change class under the feeding, set-drops, DIODE, weighting and bootstrap seeds. The owner's title and frame decision (OWNER_DECISIONS row 4) may turn on whether "the feeding flips verdicts" is new.
