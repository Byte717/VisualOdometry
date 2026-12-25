# Brief for the editors of paper draft 11

Repository folder: `/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy` (all paths below start there). Work folder: `/private/tmp/claude-501/s/926784174036/scratchpad/d11` (`$S`).
Python: `source ../.venv/bin/activate` from the repository folder.

**What this is.** Draft 10 of a paper on size errors of metric depth models, `reports/PAPER_DRAFT.md`, has been audited. Draft 11 is ONE consolidated pass. Six editors each revise one part, at the same time. You write edits as JSON; you never change a file of the repository. The main lead puts the parts together and writes the title, abstract, section 1 and section 7.

| Part | Lines of the draft (`$S/base.md`, a frozen copy) | New number ids |
|---|---|---|
| P1 | 53 to 147: sections 2, 3, 4 | N790 to N814 |
| P2 | 148 to 268: 5.1 to 5.4 with Tables 1 to 4 | N815 to N849 |
| P3 | 269 to 364: 5.5, 5.6, 6 with Tables 5 to 7 | N850 to N889 |
| P4 | 449 to 529: S1 to S5 with Tables S1 to S3 | N890 to N919 |
| P5 | 530 to 700: S6 to S8 with Tables S4 to S7 | N920 to N959 |
| P6 | a new section S9, "What each statement hangs on", with Tables S8 and S9 | N960 to N989 |

## Read, in this order (targeted, not everything)
1. Your lines of `$S/base.md`.
2. `reports/draft_check/EDITS.md` from line 378 to the end: the main lead's notes. **Later notes win over earlier ones; notes marked settled, final or MUST win over everything.**
3. `audits/A2_code_audit/FOR_MAIN_LEAD.md` and `audits/A1_replication/FOR_MAIN_LEAD.md`: whole, take the items for your lines.
4. `audits/A3_claims/RESULT.md`: table at lines 23 to 110; take EVERY finding whose place lies in your lines (also those that name your lines second), then read only those entries further down ("Proposed minimal fix" and "Verifiers on the fix": the verifiers' smaller fix wins).
5. `audits/A1_replication/I1_method_fields/CARD.md` (P1 most of all).
6. The result pages that a note names, before you print a number from them. Never print a number that you did not see in its source file.

## Settled, do not reopen
- **Marks:** [F] new photos, rule fixed first; [P] photos of an [F] test, counted after its score; [E] photos used before. Everything new in this pass is [E] unless its page says [P].
- **Edge rule (D163):** a verdict is "on the edge" if fewer than 19 of 20 seeds give it. Registered tests keep their registered verdict.
- **Two kinds of interval:** over places (what holds on these sets) and over sets (t interval over the seven benchmarks, 6 degrees of freedom; D179). With the sets as the sample none of the leads over MoGe-2 holds, nor the constant's gain with unknown camera (5.4 [-4.8, 14.7]). Two results hold: the constant's harm with the true camera on CUT photos (-17.0 [-28.6, -6.4], worse on all seven) and the pooled place part (.54 [.29, .79] cut, .50 [.26, .73] whole; D177, computed after the single values were known; range for one more set [-.31, .93]). Say it ONCE in full (P1 defines it in 3.1, P3 states it in 5.5, P2 the place part in 5.3), not 61 times. "Not shown" is never "equal" or "no gain".
- **Intervals over places are probably too narrow** on these sets: NYUv2 and DDAD because neighbouring places are related (PU1: worth about 10 and 15 independent places if that is shared chance; a bound for that reading, not a measurement), and in general (X29c: 17.2% false alarms where 5% were meant, for one band over 18 runs, no reading of that test). One sentence in 3.1, one in 6, the table in S9.
- **HAMMER (D176, D180):** 25 published runs with the true camera, 24 too far, middle +.242, smallest -.144. Its measured depth: "could not decide"; what was measured agrees with it.
- **DDAD:** 50 scenes from only 23 drives; one photo is in the set twice. Its laser: no verdict (D184), no scene value.
- **DIODE (D183):** its depth runs along the axis, measured; its camera file is wrong for the makers' own photos too; credit for the wrong focal length goes to issue 20 of its devkit and to the data card of the MoGe benchmark.
- **MetricAnything (D178):** lists DDAD and Virtual KITTI as training data and starts from MoGe-2's weights: disclosure, no claim of an effect, none of its absence.
- **The constant as a control (D185):** it changed a comparison almost only with MoGe-2 as the older model. The class holds in 20 more seeds.
- **Tokens (D168):** the words of Table 5 hold for the tokens of the published runs.
- **Table 2** and everything on TruckScenes and Wanderland: change only A2's B11 and B12. The numbers were not recounted (closed sets).
- **Not to be used at all:** EFFICIENCY-1, X23, X18 and X18-S1, the largest Depth Pro 2 "20.2 [6.7, 31.6]", "Table 1's four over MoGe-2 with K over sets".
- **Never write** that the ranking is inverted, that a cause is proven, that a truth is right, that a lead is caused by training data, or anything that reads as an accusation. The words "whole photo" mean the photo as the benchmark stores it. "The cut" may stand as a cause only for MoGe-2 on KITTI.
- The published plan and the older endings are not published yet and that is open: write "can be published with the paper", not "are published".
- The title is the owner's choice. The frame of the text stays; do not restructure the paper.

## How to write
- The paper's own plain style: short sentences, common words, "we", present names and terms (size error, place part, line, constant, cut, whole photo, true camera, unknown camera). Copy its number style: no zero before the point (.54), a real minus sign (−), intervals in square brackets. No long dashes. No new abbreviations.
- **Shorter where you can.** The main text (P1, P2, P3) may not grow by more than 4% in printed characters; replace scattered warnings by one pointer to S9. The supplement may grow by 12%. Put detail into the supplement or drop it.
- Say what is known before what is doubtful. One reservation per fact is enough.
- Forbidden words: the list FORBIDDEN in `$S/validate.py`.
- Every printed number carries a tag comment `<!-- N123 -->` as in the present text. A number that is new or changed needs a row (new id from your range, or a changed row). Keep the old row's id when only its value is corrected, and say in its text where the corrected value comes from. Frozen experiment files are never changed.
- Keys in number rows: `text "exact words of the file"` is the simplest; the words must stand in the file and hold the numbers at the precision printed. Look at the head and the last rows of `reports/NUMBERS.md`.
- If two notes conflict, or a note seems wrong when you look at its source, trust the source, and list it under `open`.

## What you hand in
`$S/PX.json` (X = your part) with:
- `edits`: list of `{"old": exact text that stands once in the draft, "new": replacement, "why": "note or finding id"}`. Keep `old` as short as is unique, never across two paragraphs, no overlaps. To rewrite a paragraph, give its whole text as `old`.
- `numbers`: list of `{"id","text","value","file","key"}` (key with its backticks as in the file, file in backticks).
- `changed_numbers`: list of `{"old_row": full row, "new_row": full row}`.
- `dispositions`: one entry per finding or note for your lines: `{"id": "F007", "done": "yes" | "partly" | "no", "how": at most 20 words}`.
- `open`: what the main lead must decide or what belongs to another part (short).
- P6 gives `section` (the whole text of S9 in Markdown) and `edits: []`.

Test with `python $S/validate.py PX` until it reports 0 faults, then read `$S/PX.preview.md` once from start to end as a reader who knows none of this, and mend what is hard to follow.

**Token-efficient:** read targeted lines, no subagents, no online search, no model runs. Your final answer is short: number of edits, printed length before and after, the open points.
