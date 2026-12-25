# A3: red team of the claims of paper draft 10

**What this is.** Audit A3 attacks the *claims* of `research_autonomy/reports/PAPER_DRAFT.md`: its reasoning, wording, marks ([F]/[P]/[E]), scope and agreement with the records. It does not recompute numbers (audit A1) or audit code (audit A2). It writes no paper text: every fix below is described in words for the main lead, who alone edits the paper. NOT A RESULT of the research; a review.

**Draft audited.** Draft 10, file sha256 `bd938390f18cdf3d774272b7f47bfa2662a8a87254d9a0eb234aba2bda18b6c3`, last changed in commit 8089f15 (2026-12-24 22:38 EST); unchanged in the working tree when the audit started. Records read as of 2026-12-24/25 (DECISIONS to D160).

**Who and how.** Session A3 (started by the team lead, `local_01a59c2b…`, NUDGES_LOG 2026-12-24 23:12). One multi-agent workflow (`a3-claims-redteam`, run wf_18b1f422-86d; 93 agents), all agents read-only, no internet:
1. **Attack, round 1:** seven lens attackers (1 multiple comparisons and post hoc selection; 2 exposure and leakage; 3 units and dependence; 4 causal overreach; 5 scope and generality; 6a front matter against body; 6b body against supplement against DECISIONS D139 to D160 and the team lead's recorded instructions) and three venue reviewer simulations (CV main track; datasets and benchmarks track; a statistics-minded reviewer), each writing its top 5 objections.
2. **Further rounds until dry:** round 2 added a marks audit, supplement-versus-body, related work and novelty, negative results and power, in-flight dependence (X18, X20, X21, X25, X26, X27, X28, X29, X30, place units), and a completeness critic; later rounds a completeness critic and two fresh-eyes readers. Each round saw the list of findings already seen. The loop was to stop when a round produced no new critical or major finding, or after four rounds. **It did not go dry:** before verification the four rounds raised 30, 26, 8 and 10 new critical or major findings, so it stopped at its cap. After verification and ranking, the later rounds still contribute majors (round 1: 8, round 2: 3, round 3: 2, round 4: 2), so more rounds would probably find more, mostly minor. The team lead's pacing rule (RULES §10, received during the run) was already the stopping rule of the running script.
3. **Deduplication** after each round, against everything seen before (a duplicate is never verified twice).
4. **Adversarial verification:** every deduplicated finding went to two verifiers in batches of four, one checking it against the paper's own text (is the quote verbatim, is the caveat already at the quoted place, is it a misreading, is it out of scope), one against the records (do the cited files, N-rows, D-entries and dates say what the finding claims). Where they split, or one gave no verdict, a third verifier decided. A finding survives only if a majority of its verifiers did not refute it; "when unsure, refute" was the rule for all verifiers.
5. **Ranking:** one agent merged residual duplicates across rounds, set the final severity (never above the attacker's unless a verifier raised it) and ranked by severity and by how central the claim is to title, abstract and contributions.
6. **Mechanical check by this session:** every surviving quote was checked by script against the draft's text; the result is printed with each quote.

**Severity.** *Critical*: a title, abstract, contribution or conclusion claim is wrong, unsupported or mislabelled as worded, or a reviewer would reject on it. *Major*: a body claim overreaches, lacks a needed mark or caveat, or contradicts the records. *Minor*: a low-risk wording or consistency point.

**Limits of this audit.** All attackers and verifiers are agents of one model family (Claude), so they can share blind spots, as the paper itself says of its readers. Verifiers were told to refute when unsure, so some real problems may have been dropped (Appendix A lists them). The attackers read the records up to D160. X25 (D168) and LS2 (D169) were filed after the run; a later read-only pass over D161 to D169 and the draft-11 list in EDITS.md marks, per finding, what is already planned or changed (column "Queued", and "Queue and later records" in the entries). X28, X29 and the place-unit check had not reported. Line numbers refer to draft 10 as committed in 8089f15.

**For the main lead.** Per the team lead (NUDGES_LOG 23:12), A1, A2 and A3 findings queue for one consolidated pass after X28 and X29. Findings are ranked; the "Top findings at a glance" table is the order in which to read them.

**Outcome.** 81 surviving findings after merging: 0 critical, 15 major, 66 minor. 100 deduplicated findings were verified; 14 were refuted (Appendix A); 5 survivors were merged into others. Quotes checked by script against the draft: 86 of 86 verbatim.

## Top findings at a glance

"Queued" says whether the draft-11 list in `reports/draft_check/EDITS.md` or a decision D161 to D169 already plans the fix (full or partial); "–" means nothing does.

| Rank | Id | Severity | Finding | Where | Queued |
|---|---|---|---|---|---|
| 1 | F004 | major | MetricAnything, one of the 'two still' survivors and the only clear whole-photo lead, trained on DDAD and Virtual KITTI; its leads are not shown without both sets, and the front matter never says so | Abstract (line 16); contribution 1 (line 38); 4.2 (line 141); 5.5 (lines 291, 298); [...] | – |
| 2 | F001, F029 | major | Abstract's whole-photo count '1 of 3 rerun leads is clear' lacks the ETH3D and seed qualifiers, and 'uncropped' implies the crop caused the lost leads | Abstract, line 16. [...] | partial, partial (F029) |
| 3 | F015, F009, F091 | major | Cut-photo counts (five / two / none) appear in the abstract and contribution 1 without the cut-photo label or their single-set fragility, while other results get 'hanging on' qualifiers | Abstract (line 16); contribution 1 (line 38); 5.5 (lines 291-292, 296); [...] | partial, partial (F091) |
| 4 | F007 | major | NYUv2 and DDAD 'places' are blocks of photo or frame numbers that were measured to be dependent; the paper still says 'never checked', and its narrow-interval warning covers only per-photo places | Section 3.1 (lines 77, 79); [...] | partial |
| 5 | F003 | major | 'Five of seven' uses a bar chosen after the data, laxer than the rule fixed for this claim; HAMMER's 7-place 'exact' interval is counted as shown | Abstract (line 16); comment line 18; 5.3 (lines 245, 251); [...] | – |
| 6 | F013 | major | The only [F] result appears in the abstract and conclusion without 'unknown camera' and without its prepared-with-the-true-camera scope (D144(3)) | Abstract (line 16); contribution 2 (line 39); conclusion (lines 372, [...] | – |
| 7 | F012 | major | '70 places new to us' counts 20 time blocks from 5 RELLIS-3D drives and overstates how broad the only fresh test was | Abstract (line 16); [...] | – |
| 8 | F096 | major | The true-camera 'control' is never said to control for anything; by section 1 it removes part of the skill being compared | Section 5.5, 'The camera' bullet (line 292) and 'We suggest' (line [...] | – |
| 9 | F088 | major | The conclusion says averaging never clearly beat the better line, but that holds only without the camera; with the true camera it clearly did on NYUv2 and KITTI | Section 7 Conclusion, line 374. [...] | – |
| 10 | F039 | major | The truth-scatter safeguard is stated more firmly than the records allow: a wrong truth can explain the † sets in 21-30% of redraws, and HAMMER's needed scatter (.149 [.020, .182]) is plausible for its hand-fitted truth, which X28 is testing | Table 4 caption (line 229) and HAMMER row (line 235); 5.3 'What a [...] | – |
| 11 | F057 | major | HAMMER's seven 'places' may share tables and rooms, but the exact intervals treat them as separate | Table 4 caption, line 229, and HAMMER row, line 235; 3.1, definition of a place, line 77; [...] | – |
| 12 | F055 | major | HAMMER: 'all true-camera runs come out too far' is false by a recount filed after the draft (24 of 25) | S8 'The camera of HAMMER', line 651; also 5.5, bullet 'The constant with the true camera', line 297 [...] | full |
| 13 | F081 | major | The seven benchmarks silently drop 3 of ETH3D's 13 scenes, yet 5.5 calls the averages those of [1] | Section 5.5, bullet 'The camera', line 292; [...] | – |
| 14 | F075 | major | Table 6's first-row counts are a checker's verdicts that overrule the pre-written reject rules, which the caption does not say | Section 5.6, Table 6 caption (line 308) and first row (line 312); same framing in section 1, line 49; [...] | – |
| 15 | F025 | major | The token and resolution setting is never stated, though the paper's own data show it moves size by about the constant | Section 3.2 'Settings', line 97; section 6 'Settings', line 354 ('matter for small photos'); [...] | partial |
| 16 | F002, F010 | minor | Headline counts '5 of 18 / two / none' are unadjusted vote counts over 18 correlated runs; the project's own multiplicity check was left out, and 'none' is absence of evidence | Abstract (line 16); contribution 1 (line 38); [...] | partial, partial (F010) |
| 17 | F005 | minor | The recommended controls are underspecified (fitting set, feeding, camera information per model); their effect is shown only on cut photos and mostly disappears on whole ones, and the abstract drops the feeding condition | Abstract (line 16); contribution 1 (line 38); 5.4 (line 261); 5.5 (lines 285, 291-304); [...] | – |
| 18 | F014 | minor | The [F] gain's interval above 0 needs RELLIS-3D, whose laser points the evaluators motion-corrected, and FIORD's scale was fitted by the authors; the abstract says neither | Abstract (line 16); contribution 2 (line 39); 4.2 (line 142); [...] | – |
| 19 | F028, F092 | minor | An agent-judged, unverified claim about two public datasets is stated as fact in the abstract and listed as a contribution | Abstract (line 16); contribution 4 (line 42); section 5.2 (lines 182-200), Table 2 (line 194) [...] | – |
| 20 | F089 | minor | The abstract's co-movement count gives no camera; with the true camera, DIODE's place part is clearly negative | Abstract, line 16. Conclusion, line 368. Source: 5.3 line 255. [...] | – |
| 21 | F097 | minor | The constant is never fitted with the true camera, so its 15.3% 'harm' compares across protocols | Section 5.4, end of the first paragraph (line 261); [...] | – |
| 22 | F008 | minor | The place part's value depends on the chosen unit and on photos per place; '.46 to .78' is neither a unit-free measure nor a share of variance | Abstract (line 16); section 2 (line 55); 3.3 (lines 103-115); 5.3 (line 227); [...] | – |
| 23 | F095 | minor | DDAD is counted among the 'five of seven' although its place part rests on one of the four models | Abstract (line 16) and conclusion (line 368); source in 5.3 (line [...] | – |
| 24 | F024 | minor | The title asks a general question that only one baseline, cut photos and one setting answer | Title, line 8 (echoed by the abstract's question at line 16, 'what a claimed gain in size is worth') [...] | partial |
| 25 | F090 | minor | Only the one-sided constant control is recommended and counted; the conclusion drops UniK3D-L's lead with its own constant and applies 'without DIODE' only where it weakens leads | Section 7 Conclusion (line 374); contribution 1 (line 38) and [...] | – |
| 26 | F099 | minor | The conclusion says all gains in this section are on cut photos, then gives whole-photo gains | Section 7 Conclusion, line 374 | – |
| 27 | F098 | minor | The abstract's 'four models' (the tested average) are not the four models of the two lines named in the next sentence | Abstract (line 16); also section 4.2 (line 143), 5.1 (line 154), 5.3 (line 255) [...] | – |
| 28 | F046 | minor | The abstract and conclusion do not credit [1] for the true-camera result and recommendation | Abstract, line 16 (counts and 'We suggest showing both controls'); conclusion, line 374. [...] | – |
| 29 | F037 | minor | Abstract and section 6 call the size network's test a failure, though its interval reaches about 8%, no power check exists, the bar was added after early errors were seen, and training had not clearly finished | Abstract, line 16; section 2 'Better size from one photo', line 59; [...] | – |
| 30 | F093 | minor | The stop is blamed on counting a repair in full, but on foot the error allowance blocked most data with no fault at all | Abstract (line 16); section 5.2 (lines 182, 204, 206); S4 (line 508) | – |
| 31 | F027 | minor | The front matter describes the stop without the odds that S4 says a reader should know, and names a different decider | Section 7, line 368; abstract, line 16; section 6 'Departures', line 359 (compare 5.2, line 182; [...] | – |
| 32 | F042 | minor | Contribution 1 ends with one [E, P] that does not say which claim is [P]; 'our own result' is never named and its outcome never given | Section 1, contribution 1, line 38 | – |
| 33 | F061 | minor | Contribution 2's true-camera result comes wholly from RELLIS-3D, which has an unexplained anomaly that the paper never checked | Section 1, contribution 2, line 39; source 5.1, line 171; 5.5 third bullet, line 293; [...] | – |
| 34 | F041 | minor | The conclusion limits the evidence for its true-camera control to photos seen before and leaves out the [P] result that goes against it | Section 7, Conclusion, line 374. [...] | – |
| 35 | F019 | minor | The conclusion's averaging advice rests on a same-line versus other-line comparison added after the results were seen ([E], description only) | Conclusion (line 374); source 5.3 (line 225); intervals S5 (line 518) | – |
| 36 | F030 | minor | HAMMER's unexplained true-camera bias is not treated as a doubtful set, although key verdicts hang on it | 5.5, line 297 (also lines 292, 299; section 6 lines 351-353; [...] | partial |
| 37 | F018 | minor | The true-camera column (−15.3%, 'none with the true camera') was found after looking at many cuts, and this is not flagged where it is used | Abstract (line 16); contribution 1 (line 38); 5.5 'The camera' (line [...] | – |
| 38 | F022 | minor | 'One reason came back' turns a post hoc reading, partly built into the measurement, into a recurring finding that the body never states | Section 1, 'How we came to this question', line 49 (compare section 5.6, lines 314, 323 and 343) [...] | – |
| 39 | F049 | minor | Open question 1 understates what [1] already reports, and contradicts 'already known' in 5.3 | Section 1, first open question, line 30; section 2 'We add', line 55; 5.3, line 245 [...] | – |
| 40 | F033 | minor | The introduction cites a post hoc [P] subgroup as a 'hint' without its mark | Section 1, after the contributions (line 45); source 5.3 'Sets that no list names' (line 247) [...] | – |
| 41 | F066 | minor | A share we computed from [1]'s table without DIODE carries no mark and reads as [1]'s own finding | Section 1, line 26 (same pattern in section 2, line 55) | – |
| 42 | F094 | minor | The plan and older endings are said to be published with the paper, but whether to publish them is still an open owner decision | Section 4.1, line 137. Section 5.2, line 182. S4, line 510. [...] | – |
| 43 | F074 | minor | The half-cell map-reader fault is described as a shared offset in 'some' tests, but its own check found that it reverses comparisons, it touches most first-row tests, and the affected rejections still count without being scored again | Section 5.6, paragraph after Table 6, line 323. [...] | – |
| 44 | F058 | minor | The trained network's failure is checked by leaving out KITTI (which hurts it) but not HAMMER (which would let it pass) | Section 5.4, line 265; [...] | – |
| 45 | F040 | minor | The loader's centring with the true camera is presented as the authors' inference, though [1] and the MoGe paper state it; prior work showing that feeding changes metric scale and model order is not cited | Abstract, line 16; contribution 1, line 38; 3.2, line 99; 5.5, lines 296-304; [...] | partial |
| 46 | F047 | minor | Related work leaves out published evidence that leads survive the true camera and that the camera does not help every model | Section 2, 'Failures of metric depth models', line 55; 5.5 'The camera', line 292; [...] | – |
| 47 | F048 | minor | Known averaging of depth models is not cited, and the novelty search for the averages is unfinished | Section 2, last paragraph, line 63 (also 'We add ... what averaging [...] | – |
| 48 | F017 | minor | Table 4's DDAD and KITTI place parts include a line member trained on that set; 5.3 does not say so | Section 5.3, line 255. [...] | – |
| 49 | F016 | minor | The comparator 'named in advance' for the only [F] test was picked on a set it was trained on | Section 5.1, lines 152-154. [...] | – |
| 50 | F032 | minor | The exposure list for the benchmarks and the three later sets is incomplete | Section 4.2, lines 141-142. [...] | – |
| 51 | F031 | minor | The constant 'fitted elsewhere' comes mostly from MoGe-2's own training families, and MoGe-2 is left out of the overlap note | Section 5.4, line 261. [...] | – |
| 52 | F064 | minor | The constant .0407 was fitted on MoGe-2 errors at a reduced setting and applied to runs at the normal setting; only S3 says so, and the matched value is .0469 | 5.4, definition of the constant, line 261; [...] | – |
| 53 | F043 | minor | The evidence for how the other 14 published runs were fed covers only the five models already checked, not the largest Depth Pro 2 | S8, 'Were the published runs fed like this?', line 590; relied on by [...] | partial |
| 54 | F044 | minor | Benchmark 'averages of models' are means of per-photo signed errors, not averaged depth maps; only S8 says so, and only for itself | S8, 'The place part is there on whole photos too', line 649; body 5.1 line 152 (beside line 154); [...] | – |
| 55 | F086 | minor | 5.1 motivates the [F] test with a different average; the tested average's own benchmark result and how its members were picked are missing | Section 5.1, lines 152-154 (compare S4 line 507 and S8 line 649) | – |
| 56 | F063 | minor | 5.1's comparison of cut and uncut photos on TUM-Ref is one room, compared afterwards, with changed masks; the seven-benchmark comparison in S8 is not cited | Section 5.1, 'How these photos were cut', line 169 (compare S8 lines 578, 592, 645, 649) [...] | – |
| 57 | F080 | minor | 5.1 gives the whole-drive interval only for the member comparison that loses its significance | Section 5.1, line 173. [...] | – |
| 58 | F011 | minor | Table 3 and the pair comparisons count single photos as places without saying so, yet draw firm conclusions | 5.3, Table 3 (lines 212-221) and line 225; also 5.1 (line 152). [...] | partial |
| 59 | F076 | minor | The averaging gains in Table 3 and for pairs are measured against the members' mean, so they can never be negative; the registered better-member test is not reported | Section 5.3, Table 3 (lines 212-221) and line 225. [...] | – |
| 60 | F062 | minor | Table 3 leaves the best single model out of its maker's line, and omits that four lines are not shown to beat it | Section 5.3, Table 3 caption, line 221; line definition in 3.2, line 83; text under Table 3, line 225 [...] | – |
| 61 | F045 | minor | Table 3 uses a line table changed after the numbers were seen; the table fixed first, which its spec said stays the main one, is relabelled 'our first count'; S4 omits this departure | 5.3 Table 3 caption (line 221) and line 225; [...] | – |
| 62 | F054 | minor | 'This is no general rule' infers absence from wide intervals on four small sets | Section 5.3, paragraph after Table 4, line 245 (data in Table 4, lines 235-241) [...] | – |
| 63 | F077 | minor | The truth-scatter limit and the † marks assume a truth error unrelated to the models' own errors, and the paper does not argue this | Section 5.3, 'What a wrong truth could explain', line 249. [...] | – |
| 64 | F056 | minor | The account of the published doubts on DDAD leaves out the makers' statements on recalibration between scenes and on inaccurate poses | 5.3 'What a wrong truth could explain', line 251; section 6, [...] | – |
| 65 | F034 | minor | Section 6 seems to say MetricAnything's whole-photo lead hangs on one set; the body says it holds without any one set | Section 6, 'Unknown camera' limit, line 353 (compare S8, line 647; [...] | – |
| 66 | F087 | minor | Section 6 says averages that hold locked ETH3D photos were not used; S4 says the shares quoted from [1] hold them | Section 6, 'Departures from our own rules', line 359; compare S4 'Locked photos', line 505 [...] | – |
| 67 | F021 | minor | Lists of sources of shared error are incomplete (no shared photo preparation; 3.2 also omits a wrong measured depth), and section 6 calls two model-side factors 'causes', against 'We claim no cause' | Section 3.2, line 95; section 1, line 28; section 6, bullet 'Two lines are two lines', line 350 [...] | – |
| 68 | F023 | minor | The 'likely reason' given for the painted ruler is not the one its own record finds | Section 5.6, paragraph after Table 7, line 343 | – |
| 69 | F053 | minor | Table 6 answers the narrow-lens question 'No', though a crop effect was found and the test used a stand-in | Section 5.6, Table 6 row 'Do narrow lenses explain the errors with known camera?', line 317 [...] | – |
| 70 | F070 | minor | The smaller network is called 'failed' without its record's caveat that it is no test of the idea | Section 5.4, line 263; [...] | – |
| 71 | F072 | minor | S5 reports the multilevel try as 'failed' and leaves out its registered UNCLEAR | Supplement S5, 'Two tries that say nothing about depth from photos', line 528 [...] | – |
| 72 | F071 | minor | True-camera results that are not significant are called 'small losses' | Section 5.5, 'The camera' bullet, line 292 (values in Table 5 lines 280, 282; [...] | – |
| 73 | F083 | minor | 'Clearly worse on FIORD' rests on a percentile interval from four places, which cannot support a clear verdict | Section 5.4, line 265 ('clearly worse on FIORD', twice) and Table S3 (lines 493-494). [...] | – |
| 74 | F082 | minor | 'The shape did not suffer' is marked [F], but it had no rule, no bar and no interval | Section 5.1, paragraph after Table 1, line 167 (the [F] mark at the end of the sentence). [...] | – |
| 75 | F065 | minor | In section 6, observations made afterwards on the [F] photos follow the [F] mark and carry no [P] | Section 6, 'Table 1 rests on few places', line 356 (same pattern in 'Settings', line 354) [...] | – |
| 76 | F035 | minor | The title of Table S7 reads as if Table 5 itself had been redone | S8, title of Table S7 (line 623) | partial |
| 77 | F036 | minor | Section 3.2 lists the ARKitScenes and Argoverse 2 runs as free of true-camera preparation; 5.4 says the constant's photos were centred with it | Section 3.2 'How the photos were cut' (line 99) against section 5.4 (line 261) and 4.2 (line 143) [...] | – |
| 78 | F079 | minor | The published plan's 'camera unknown' input was a true-camera cut to a fixed 65° view; 4.1's warnings omit this and the 28 truck recordings | Section 4.1, lines 133-137. [...] | – |
| 79 | F073 | minor | S3's 'stayed at home' conclusion overlooks confounds listed just above it | S3, bullet after Table S3, line 499 (confounds listed at line 478) | – |
| 80 | F069 | minor | Two cited findings lack the qualifiers that the related-work check recorded | Section 2, 'Errors in common', line 57 | – |
| 81 | F067 | minor | In 5.6 and Table 6, 'mark' also means a pass bar, which clashes with the evidence marks | Section 5.6, Table 6 caption (line 308) and row 'Later search' (line 320); text at line 323 [...] | – |

## Cross-cutting themes

- The front matter is hedged less than the body: the abstract, contributions and conclusion drop the single-set, borderline and unit qualifiers that 5.5, S5 and S8 print (F001, F003, F012, F013, F015, F089, F095)
- HAMMER decides many verdicts with only seven possibly non-independent places, an unresolved truth and a miscounted true-camera bias (F003, F030, F039, F055, F057)
- Resampling units and small-cluster intervals: block, photo and few-place units make the intervals narrower than stated and the place part depend on the unit (F002, F007, F008, F010, F011, F083)
- Protocol labels (camera, feeding, tokens, the constant's fitting setting) are missing where numbers and recommendations are stated (F005, F013, F025, F064, F088, F089, F097, F099)
- Training exposure and benchmark coverage are under-disclosed: MetricAnything's DDAD and Virtual KITTI training and other unmapped overlaps shape the surviving leads, the comparator and the place parts, and ETH3D's dropped scenes are never stated (F004, F016, F017, F031, F032, F081)
- The meaning of the controls is under-argued: what the true camera isolates, under which camera the constant is fitted, and that the control can break the baseline (F041, F096, F097)
- Post hoc choices and checker verdicts are not disclosed where the results are used (F018, F019, F045, F058, F074, F075)

## Surviving findings, ranked

Major findings are given in full. Minor ones are shortened to whole sentences (marked [...]); `FINDINGS_FULL.md` has every finding in full, with both verifiers' reasons, under the same rank.

### 1. [major] MetricAnything, one of the 'two still' survivors and the only clear whole-photo lead, trained on DDAD and Virtual KITTI; its leads are not shown without both sets, and the front matter never says so (F004)

- **Where:** Abstract (line 16); contribution 1 (line 38); 4.2 (line 141); 5.5 (lines 291, 298); Table 5 header (line 275); S5 (line 522); S8 (line 647); section 6 (line 353); conclusion (line 374)
- **Quote** (verbatim): "Two still do if MoGe-2 gets one constant fitted elsewhere"
- **Problem:** MetricAnything is half of the 'two still do' headline, the only rerun lead that is clear on whole photos, and the named comparison of the [F] test. It starts from MoGe-2's weights. It lists DDAD (one of the seven benchmarks) and Virtual KITTI (a synthetic copy of KITTI drives) as training data. In the records, its lead over MoGe-2 plus the constant comes from those two sets together. Leaving out both DDAD and KITTI gives −1.2 [−8.5, 5.5] on cut photos and −3.0 [−9.6, 2.8] on whole photos, so the point value turns negative. Over plain MoGe-2 the lead falls from 20.6 to 4.8 [−3.4, 12.5] on cut photos and 4.8 [−2.1, 11.6] on whole photos. The paper reports only one-set-out checks, which never remove both exposed sets. S5 says MetricAnything 'always' stays ahead over the constant, and S8 says it 'stays ahead whichever set is left out'. On whole photos its lead over the constant (7.7 [2.9, 12.4]) is not shown without DDAD (1.5 [−4.5, 7.0]) and sits on the border without KITTI (5.0 [−.1, 9.9]). The 5.5 bullet names DDAD as training data but gives the KITTI leave-out without saying that KITTI is exposed through Virtual KITTI. The abstract, contribution 1, the cut-photo bullet, section 6 and the conclusion carry no exposure caveat. Section 4.2 mentions this training only in a data list, and the front matter reports the whole-photo rerun only against plain MoGe-2. Exposure is also unmapped for the other 17 runs (Depth Pro 2 sizes, MoGe-3, Depth Pro), and DINOv2's data retrieval was seeded with NYUv2 and KITTI images. The counts also come from photos rotated and cropped with the true camera, though Table 5 heads these columns 'Unknown camera'. The other survivor, the largest Depth Pro 2, was never rerun on whole photos. So for one of the two survivors, a real gain cannot be told apart from training exposure. Two caveats: the joint leave-out was counted after the results, and dropping two sets widens intervals. But here the point value itself turns negative.
- **Evidence:** research_autonomy/code/train_overlap.md lines 3-9, 24, 31-46 (DDAD and Virtual KITTI listed; student starts from MoGe-2's weights; Argoverse 2 and DDAD share cities; exposure table covers only five models; DINOv2 seeds at l.46). research_autonomy/experiments/X22_table5_uncut/after.out.txt lines 28-40 (metricanything over MoGe-2; l.40 'without DDAD and KITTI: 4.8 [-3.4, 12.5] | 4.8 [-2.1, 11.6]') and lines 80-92 (over MoGe-2 plus the constant; l.92 'without DDAD and KITTI: -1.2 [-8.5, 5.5] | -3.0 [-9.6, 2.8]'). PAPER_DRAFT.md lines 16, 38, 87, 99, 141, 275, 285, 291, 296, 298 ('the latter not without DDAD, which it lists as training data (1.5% [−4.5, 7.0]), nor without KITTI, there on the border (5.0% [−.1, 9.9])'), 353, 374, 522, 647. N393, N394, N595, N596, N597, N625, N640, N641, N652, N653. reports/draft_check/R10_new_sentences.md lines 26-28 (KITTI leave-out requested, not its exposure).
- **Proposed minimal fix (in words, for the main lead):** Wherever the 'two still do' count and the whole-photo lead appear (abstract, contribution 1, 5.5, section 6, conclusion), say that MetricAnything was trained on DDAD and Virtual KITTI and starts from MoGe-2's weights. Say also that without these two sets its lead over MoGe-2 plus the constant is not shown, with a point value below 0. In 5.5, S5 and S8, add the joint DDAD-and-KITTI leave-out beside the one-set leave-outs, marked as counted afterwards. In the 5.5 bullet, say that KITTI is exposed through Virtual KITTI. Do the same for the 'own constants' claim, or say it was not counted. Report the whole-photo outcome of the constant control, not only the outcome against plain MoGe-2. Add per-run exposure for all 18 runs, or say per run that it is unknown. Rename the cut 'unknown camera' columns so that they say the true camera was used in preprocessing. Otherwise, call the survivors one held-out lead plus one lead on exposed sets.
- **Verifiers on the fix:** The fix belongs in the body: the 5.5 cut-photo bullet, S5's 'always' sentence and the conclusion's 'same two'. The abstract is covered by [E] and the definition of exposed. If the joint DDAD-and-KITTI leave-out is added, label it as counted afterwards and say that it also removes MoGe-2's worst set, so it does not isolate exposure. [...] / The minimal fix is one clause where 'two still do' stands (at least in the 5.5 cut bullet and in contribution 1) saying that MetricAnything lists DDAD and Virtual KITTI as training data. 5.5 should add the joint DDAD-and-KITTI leave-out, marked as counted afterwards, and note that leaving out KITTI removes every model's lead because MoGe-2 is weak on cut KITTI. [...]
- **Verification:** text weakened (major); records weakened (major).
- **Queue and later records:** none; affected by a later decision (D168: Stronger: MetricAnything's whole-photo lead over the constant also becomes 'not shown' at ~1,200 tokens.)

### 2. [major] Abstract's whole-photo count '1 of 3 rerun leads is clear' lacks the ETH3D and seed qualifiers, and 'uncropped' implies the crop caused the lost leads (F001, F029)

- **Where:** Abstract, line 16. Compare contribution 1 (line 38), 5.5 (line 298), section 6 (line 353), conclusion (line 374), 3.2 (line 99), S8 (lines 578, 619, 647).
- **Quote** (verbatim): "uncropped, 1 of 3 rerun leads is clear"
- **Problem:** The abstract gives the whole-photo, unknown-camera count with no qualifier. In the same paragraph it does hedge the 4.2% ('hanging on single sets') and the 6.7% ('hanging on one set'). The body shows this count is not firm. (1) It hangs on ETH3D, a set of ten places: without ETH3D, FoundationGeo-1.1 (12.6 [3.2, 20.9]) and UniK3D-L (17.1 [7.2, 26.2]) are also ahead, so all three leads hold. (2) UniK3D-L's lower end is −.0 with the frozen seed and above 0 in 18 of 20 other seeds, so most seeds would give 2 of 3. The records add that UniK3D-L is also ahead without NYUv2, DDAD or HAMMER. D155 says 'neither count of leads on whole photos is firm' and names sections 1, 5.5, 6 and 7, not the abstract, as carrying that. The team lead asked for an ETH3D qualifier in the abstract, and EDITS.md queues it for draft 11, so the problem is still present in draft 10. The wording also suggests a cause the body does not support. 'Uncropped' and 'cropped or not' conflict with the paper's own definition: a whole photo is the photo as the benchmark stores it, which can be a crop already (NYUv2 is stored at 624x464; 783 of 1,000 DDAD photos are cropped). Placed right after the remark that photos were cropped with the true camera, 'uncropped, 1 of 3' reads as if the crop produced two of the leads. Yet no change is shown for UniK3D-L (−2.3 [−5.0, .2]), FoundationGeo-1.1's change (−7.1) comes from KITTI (.6 [−1.6, 3.0] without KITTI), and pixel count and tokens per pixel change too. The X22/D152 wording rule allows 'the cut' as a cause only for MoGe-2 on KITTI and asks for 'the feeding' elsewhere. The abstract also says the photos were 'cropped with the true one', but S8 says the step that needs the true camera is the turn.
- **Evidence:** PAPER_DRAFT.md:16, 38, 99 ('A whole or uncut photo ... can be a crop already'), 298 (UniK3D-L 9.5% [−.0, 18.1], 'above it in 18 of 20 repeats'; 'hangs on ETH3D ... without it both models are ahead (12.6% ... and 17.1% ...)'; 'No change is shown (−2.3 points [−5.0, .2])'), 353, 374, 578 ('The turn needs the true camera'), 619 (NYUv2 624x464; DDAD 783 of 1,000 cropped), 647 (FoundationGeo-1.1 change .6 [−1.6, 3.0] without KITTI; 'fed' not 'cut'). DECISIONS.md:211 (D152 wording rule), :214 (D155: 'neither count of leads on whole photos is firm'; abstract not among updated sections). experiments/X22_table5_uncut/RESULT.md:3 ('NYUv2 and most of DDAD are stored as crops already'), :14, :16, :26, :30 (hangs on ETH3D; UniK3D-L also without NYUv2, DDAD or HAMMER), :31 (18 of 20 seeds), :40 (wording rule). PROJECT_CONTEXT/NUDGES_LOG.md:45 ('abstract ETH3D qualifier'), :58 (seed-borderline). reports/draft_check/EDITS.md:379 (queued for draft 11). draft_check/R10_new_sentences.md about l.262-265 ('uncropped' brought in for readability). NUMBERS.md N600.
- **Proposed minimal fix (in words, for the main lead):** Give the abstract's whole-photo clause the qualifier that sections 1, 5.5, 6 and 7 already carry: the count hangs on ETH3D (ten places), and UniK3D-L sits on the border, depending on the bootstrap seed. Free characters elsewhere, as EDITS.md plans. Alternatively, replace the count with what holds without any one set: MetricAnything's lead over plain MoGe-2. Say that a change is shown only for FoundationGeo-1.1 and that it comes from KITTI. Replace 'uncropped' and 'cropped or not' with 'whole photos, as stored'. Use 'fed' or 'the feeding' rather than 'cropped' except for MoGe-2 on KITTI, and describe the preparation as 'turned and cut' with the true camera.
- **Verifiers on the fix:** The minimal fix is to give the clause the same single-set qualifier the abstract already uses ('hanging on one set', ETH3D), as EDITS.md plans; the seed point can stay in 5.5. There is no need to change 'cropped with the true one' to 'turned and cut': 3.2 says the whole loader step uses the true camera. [...] / The minimal fix is the qualifier that EDITS.md:379 already plans: the count hangs on ETH3D, and UniK3D-L sits on the border. Rewriting 'cropped with the true one' as 'turned and cut' is not needed, because section 3.2 says the loader uses the true camera for the whole step, and it costs characters in an abstract that has 1,918 of 1,920. [...]
- **Verification:** text weakened (major); records weakened (major).
- **Queue and later records:** partial (EDITS.md, draft-11 list; D163, D168: ETH3D qualifier queued; seed edge rule general; 'uncropped' wording not. X25 adds token fragility.)
- **Merged here, F029:** UniK3D-L's 'not shown' is blamed on ETH3D alone, but it also flips without NYUv2, DDAD or HAMMER. Quote (verbatim): "That these two leads are not shown hangs on ETH3D, a set with ten places". Section 5.5 puts the whole-photo 'not shown' verdicts on ETH3D alone. Contribution 1 and the conclusion say that both results 'hang on single small sets', and section 6 says 'hangs on one set too'. For UniK3D-L this is incomplete. [...] Queue and later records: partial (EDITS.md, draft-11 list; D161, D163: X29 table may replace 'hangs on' sentences; UniK3D-L on edge. Coverage of every set unchecked.)

### 3. [major] Cut-photo counts (five / two / none) appear in the abstract and contribution 1 without the cut-photo label or their single-set fragility, while other results get 'hanging on' qualifiers (F015, F009, F091)

- **Where:** Abstract (line 16); contribution 1 (line 38); 5.5 (lines 291-292, 296); S5 (lines 520, 522); conclusion (line 374); 5.1 (line 167)
- **Quote** (verbatim): "On seven benchmarks, 5 of 18 published runs have less size error than MoGe-2 with an interval above 0. Two still do if MoGe-2 gets one constant fitted elsewhere, none when both get the true camera."
- **Problem:** The body shows that the cut-photo counts move with single sets. The five become three without DIODE (a set the paper calls doubtful), and four with DIODE's 6 scenes as places. 'None with the true camera' becomes one without KITTI (the largest Depth Pro 2, 16.4% [1.8, 28.5], whose lead the body calls 'neither shown nor ruled out'), and one without HAMMER (a MoGe-2 that also predicts normals, 5.0% [.6, 9.1]). With one set left out, 'two to five' of the five stay. The counts also hold for cut photos only: 14 of the 18 runs were not rerun on whole photos. The abstract's crop remark comes three sentences later, hedged as 'as far as we can tell', and is not tied to these counts. The qualifiers are applied unevenly. The abstract hedges the 4.2% and the 6.7% but not these counts. Contribution 1 says that on whole photos both results 'hang on single small sets', which implies the cut-photo counts do not. The conclusion carries the DIODE qualifier but gives only the HAMMER direction, which supports 'none', and drops the KITTI direction, which breaks it. The leave-one-set-out counts were made after the results (S4, S8) and follow no stated rule. Seven leave-outs per verdict add their own multiplicity, and sets with few places mechanically produce 'hangs on'. The abstract also leaves the [F] 16.5% unqualified, although by the paper's own vocabulary it too hangs on one set (14.8% [−.7, 29.3] without RELLIS-3D). That side analysis was fixed in advance and could not change the verdict, which readers are not told either.
- **Evidence:** PAPER_DRAFT.md:16, 38, 167 (14.8 [−.7, 29.3] without RELLIS-3D), 291 ('Without DIODE the five become three ... with DIODE's 6 scenes as places they become four'), 292 ('16.4% [1.8, 28.5] without KITTI ... neither shown nor ruled out'), 296 (counts hold for cut photos only), 299, 374 (HAMMER direction only; DIODE qualifier), 510 (S4: counts with one set left out written after the halt), 520, 522 (S5: one run ahead without KITTI, one without HAMMER; 'two to five stay'), 647 (S8: 'What the averages hang on we counted afterwards'). NUMBERS.md:119 N047. experiments/R2/PANEL.md:36. experiments/X22_table5_uncut/RESULT.md:40 ('was not redone'). DECISIONS.md:194 (D139: 'hangs on single sets' added for the 4.2%; KITTI/HAMMER exceptions printed), :214 (D155 firmness test for whole photos), D147(8). reports/draft_check/EDITS.md:380, :381.
- **Proposed minimal fix (in words, for the main lead):** State one rule for when single-set dependence is reported, mark those counts as post hoc, and apply the rule the same way in the abstract, contributions and conclusion. Put 'on cut photos' (the loader's true-camera crop) right next to the three counts. Add that the five rest on DIODE (three without it, four with its scenes), and that 'none with the true camera' turns on single sets (KITTI, HAMMER). In the conclusion, give both leave-out directions for the largest Depth Pro 2. The 'two' may stay unhedged on single sets, since it holds with any one set left out. Beside the [F] 16.5%, note that the side analysis without RELLIS-3D, fixed in advance, includes 0, and that by the registered rule it could not change the verdict.
- **Verifiers on the fix:** The cut label is already next to the counts in all three places, so adding it again is redundant. One cross-paper rule for single-set dependence is more than minimal. The abstract has 2 characters spare, so any qualifier there needs equal cuts. [...] / Contribution 1 already carries the cut label, so do not add it again there. Make this change in the planned draft-11 pass, under the one rule and the X29 stability table (D156), not as separate hand edits. The abstract has about 2 characters free, so a short shared qualifier is more realistic than listing DIODE, KITTI and HAMMER. [...]
- **Verification:** text weakened (minor); records weakened (major).
- **Queue and later records:** partial (EDITS.md, draft-11 list: X29 stability table and sets-as-unit cover fragility; cut-photo label and post hoc mark not.)
- **Merged here, F009:** The headline '5 of 18' depends on counting DIODE's 20 scans as places rather than its 6 scenes. Quote (verbatim): "On seven benchmarks, 5 of 18 published runs have less size error than MoGe-2 with an interval above 0". The count of five treats DIODE's 20 scans as independent places, although they come from 6 scenes (1, 4, 5, 5, 3 and 2 scans), and the paper's own definition lists 'a scene' as a place. With scenes as places, FoundationGeo-1.1's lead is no longer clear and the five become four (S5). [...]
- **Merged here, F091:** Depth Pro 2's true-camera lead: 5.5 and the conclusion report only the HAMMER dependence and the leave-out against the lead, not that 'not shown' hangs on KITTI, where the cut favours MoGe-2. Quote (verbatim): "So the lead hangs on HAMMER, a set with seven places, and is neither shown nor ruled out.". The numbers in the 5.5 bullet show two dependences. The point value of the largest Depth Pro 2's lead hangs on HAMMER, but whether the lead is shown hangs on KITTI: without KITTI it is 16.4% [1.8, 28.5], and 18.7% [1.3, 32.4] without DIODE too. [...] Queue and later records: partial (EDITS.md, draft-11 list: HAMMER/X28 revisit of largest Depth Pro 2 lead and X29 table; KITTI dependence not explicit.)

### 4. [major] NYUv2 and DDAD 'places' are blocks of photo or frame numbers that were measured to be dependent; the paper still says 'never checked', and its narrow-interval warning covers only per-photo places (F007)

- **Where:** Section 3.1 (lines 77, 79); Table 4 NYUv2 and DDAD rows (lines 233-238); 5.3 (lines 251, 255); S5 Intervals (line 518); S8 (line 649); abstract 'five of seven' (line 16); conclusion (line 368)
- **Quote** (verbatim): "8 photo numbers on NYUv2, 80 frame numbers on DDAD, never checked against the real rooms and drives"
- **Problem:** Every interval is described as redrawing whole places. But on NYUv2 and DDAD a 'place' is a block of 8 photo numbers or 80 frame numbers, and on iBims-1 every photo is its own place. A TB1 reviewer's finding was committed at 20:57 on 2026-12-24, before draft 10 (22:38). It measured adjacent NYUv2 blocks as strongly related: eta squared .82 to .86 against .55 by chance (p < .001), and .42 to .53 against .14 when grouped by 64 photo numbers. Adjacent DDAD blocks were related for both lines (p .006 to .025). The records also show that NYUv2's 654 test photos come from 215 real rooms, against the 157 blocks used. So 3.1's premise 'where no location is published' is doubtful for NYUv2, and 'never checked' is out of date. Intervals that treat these blocks as independent are therefore probably too narrow. This covers Table 4's c_place for NYUv2 (.77 [.69, .84]) and DDAD (.49 [.30, .63]), the whole-photo DDAD value .46 [.26, .61], the truth-scatter intervals, and the NYUv2 and DDAD share of every seven-set interval behind 5/2/0 and the constant. S5 limits its 'probably too narrow' warning to comparisons that count every photo as a place. The project's own simulation found that a place-bootstrap interval held the truth in only 78 to 90% of made-up worlds. NYUv2 and DDAD are two of the abstract's five place-part sets. DDAD's place part also hangs on UniDepthV2-L (.29 [−.07, .56] without it), and a third set, HAMMER, has 7 places. Neither the abstract nor the conclusion carries any of this. The reviewer's cluster redraws checked only the truth-bound verdict, which held. No record yet gives c_place intervals with real units redrawn, and the approved place-unit check has not reported, so the effect is unknown rather than shown to be fatal.
- **Evidence:** reasonedIdeas/other_directions_checks/truth_bound/verification/tb1_review/icc_out.txt:1 (DDAD p .025/.006), :4-5 (NYUv2 eta2 .86/.82 vs .55), :7-9; verification/review_findings.json:54 ('Place units of Table 4 as redraw units'; committed in 5096682 at 2026-12-24 20:57, before 8089f15 at 22:38); PROJECT_CONTEXT/NUDGES_LOG.md:48 (place-unit check approved, not reported), :55 (654 photos = 215 real rooms); PROJECT_CONTEXT/COLLECTIVE_KNOWLEDGE.md:116; PROJECT_CONTEXT/STATE.md:23 (check in flight); no place_units folder yet under reasonedIdeas/other_directions_checks/; experiments/X15_benchmark_check/RESULT.md:67 ('stand-ins ... ranges may be a little too narrow'); X19_truth_bound_closeout/RESULT.md:67; draft_check/methods.md:12; PAPER_DRAFT.md:16, 77, 79, 233-238, 251, 255 (DDAD hangs on UniDepthV2-L), 368, 457, 518, 649; NUMBERS.md N369 (l.533, 78 to 90%).
- **Proposed minimal fix (in words, for the main lead):** In 3.1, replace 'never checked' with the measured dependence, and reword 'where no location is published' for NYUv2. Extend the S5 warning to the block-based intervals (and to iBims-1's photo-level ones), and say they are probably too narrow, including the c_place intervals behind 'five of seven'. In the abstract and conclusion, qualify 'five of seven': on NYUv2 and DDAD the places are unverified blocks whose neighbours are related, DDAD hangs on one model, and HAMMER has 7 places. Once the place-unit check reports, recompute c_place, the 18-run counts and the constant's gain with real NYUv2 rooms and DDAD scenes as units, adding a coarser-block sensitivity check. Then restate the count as that check finds.
- **Verifiers on the fix:** Do not replace 'never checked' with the measured dependence. The two statements are about different things, and both are true. Add a statement after it instead: a later review found adjacent blocks related on NYUv2 and DDAD, so intervals that redraw these blocks are probably too narrow too. Put the same clause in S5. Do not cite the 78-90% K50 figure as evidence. [...] / Keep 'never checked against the real rooms and drives': it is still true. Add beside it that adjacent blocks were measured to be related. Extend the S5 warning to the block intervals. Do not cite the 78 to 90% figure, which belongs to K50. Recomputing c_place and the counts should wait for the place-unit check, and the 'five of seven' count should not be restated before that check reports.
- **Verification:** text weakened (major); records weakened (major).
- **Queue and later records:** partial (EDITS.md, draft-11 list: DDAD unit and 23-drive verdicts queued; NYUv2 blocks, 3.1 'never checked', iBims-1 not.)

### 5. [major] 'Five of seven' uses a bar chosen after the data, laxer than the rule fixed for this claim; HAMMER's 7-place 'exact' interval is counted as shown (F003)

- **Where:** Abstract (line 16); comment line 18; 5.3 (lines 245, 251); Table 4 caption and rows (lines 229-242); planned rule 4.1 (line 135); S4 (line 510); S8 (line 649); conclusion (line 368)
- **Quote** (verbatim): "Their errors rise and fall together from place to place on five of seven benchmarks, cropped or not"
- **Problem:** Section 4.1 fixed in advance how the claim of shared size error would be decided. It needs lower bounds of at least .15 for the rank correlation, c and c_place, and counts the claim as refuted if the upper bound of c or c_place is below .25. The headline instead counts a set whenever the c_place interval excludes 0, unadjusted over 7 (or 10) sets. Under the planned rule and Table 4's own values, the seven benchmarks split as follows: hold on three (NYUv2, iBims-1, DDAD); refuted on KITTI (c = −.32 [−.71, −.05]), which is the showcase set in 5.3; not shown on three (ETH3D, DIODE, HAMMER). With the true camera the claim was refuted on NYUv2, KITTI, DDAD and DIODE. Draft 3 applied this rule. That paragraph and its Table S5 were removed in draft 4, after the halt, and S4 only says in passing that 'a table that applied the unused rule ... was taken out'. The switch to c_place was urged by a hostile reviewer after the data were seen, so it is a post-data choice of statistic, and this is not labelled where the count is stated. HAMMER (7 places) is counted as shown on cut and whole photos. Yet its lower end of .04 would not pass .15, and its rank-correlation interval includes 0. The caption calls its interval 'exact, from all possible draws', which means only that all 1,716 redraws were listed. It is still a percentile bootstrap over 7 units, and such intervals run narrow; other redraw runs of the same data give −.07, .00, .09, .12 and .19. The earlier review said HAMMER 'stays open either way', and draft 10 took only the first half of that advice. Read as open, HAMMER makes the count four of seven.
- **Evidence:** PAPER_DRAFT.md:135 (planned rule), 229 ('exact'), 235 (HAMMER c_place .77 [.04, .94]), 242 (KITTI c −.32 [−.71, −.05]), 245, 251, 510 (table taken out), 649 (whole .78 [.12, .94]); git show e36201a^:research_autonomy/reports/PAPER_DRAFT.md lines 162 and 436-448 (Table S5 verdicts); commit e36201a = draft 4, D133 (DECISIONS.md:188), after D131's halt; research_autonomy/code/paper_numbers_2.out.txt:106-118 (B8: hold NYUv2, iBims-1, DDAD, ZEDD; refuted KITTI, RELLIS-3D; open ETH3D, DIODE, HAMMER, FIORD), :22 (HAMMER rank correlation .75 [−.12, 1.00]); NUMBERS.md:475 (N310), :501 (N337 'No longer printed since the repair of 2026-12-24'), :507 N343 (exact, 1716 draws), :492 N327, :798 N634; reports/draft_check/hostile.md:20-24 ('Lead with ... c_place'), :57; draft_check/SUMMARY.md:91 (A17 'HAMMER stays open either way'); draft_check/EDITS.md:26; R10_new_sentences.md:52; experiments/X6_claim1/ruler_check/ODDS.md:56-61; X6_claim1/CLAIM2_RULING.md:212 (.77 [−.07, .95]), :232 ('only a rough guide'), :239; X22_table5_uncut/RESULT.md:37, SHARED_RULES.md:12; reasonedIdeas/other_directions_checks/truth_bound/RESULT.md:28.
- **Proposed minimal fix (in words, for the main lead):** In the abstract, 5.3, S8 and the conclusion, choose one of two options. Either state the count by the planned rule (hold on three, KITTI refutes via c, three open; mostly refuted with the true camera), or say clearly that the 'interval above 0' bar was chosen after the data and after the fixed rule had been applied, and give the planned-rule count beside it. Restore the removed table or the rank-correlation column. Count HAMMER as borderline rather than shown (four clear and HAMMER borderline, on cut and whole photos). Stop calling these intervals 'exact': say they list all redraws of 4, 7 or 10 places and that percentile intervals over so few units run narrow, or use a small-sample interval whose coverage has been checked. Note that the per-set intervals are unadjusted.
- **Verifiers on the fix:** Applying the new-place rule to the old benchmarks in the abstract, or restoring the removed table as the headline, is not minimal. It would create a new problem: through c it would call KITTI 'refuted' for a place-to-place claim that the paper carefully separates from the offset. [...] / Do not restate the count under the 4.1 rule as if that rule governed the exposed sets: it was a rule for an unrun test and was itself chosen after exposed photos had been seen. The minimal fix is to call HAMMER borderline (seven places, lower end .04) wherever 'five of seven' appears, and to say that 'exact' means all resamples were enumerated. [...]
- **Verification:** text weakened (major); records weakened (minor).

### 6. [major] The only [F] result appears in the abstract and conclusion without 'unknown camera' and without its prepared-with-the-true-camera scope (D144(3)) (F013)

- **Where:** Abstract (line 16); contribution 2 (line 39); conclusion (lines 372, 374); compare 4.2 (line 142), 5.1 (line 169), section 6 (line 353)
- **Quote** (verbatim): "a fixed average of four models had 16.5% [5.2, 27.6] less size error than the model named in advance [F]"
- **Problem:** D144(3) says the 16.5% holds only for photos prepared with the true camera and was not measured on uncut photos. Section 5.1 says the gain is 'shown for prepared photos only'. Contribution 2 says 'on photos cut with the true camera' but never 'unknown camera', so a reader can take it for a known-camera result. The abstract and the conclusion ('on photos that were then new to us') drop both labels, although the project rules require the protocol next to every number. The labels matter: with the true camera the average is 28.1% worse than without it (all of that from RELLIS-3D) and 26.7% worse than its member UniDepthV2-L. The abstract's 'As far as we can tell ... cropped' sentence comes earlier, is hedged, and concerns the published runs, not this [F] test, so the reader cannot carry it over. The conclusion's later sentence ('As far as we can tell, all gains in this section are for photos that were first cut with the true camera') wrongly hedges something that is certain for Table 1: section 4.2 says the team cut these photos itself with the loader. The paper's central method point is that feeding can flip results (KITTI −38.8% cut vs +38.1% whole; TUM-Ref 25.2% to 29.4%), so leaving the scope off the only [F] claim is inconsistent with that point. The breadth is also unstated: two of the sets are a single campus each, all photos were run at one resolution setting, and the scene types (for example off-road RELLIS-3D) are never named.
- **Evidence:** DECISIONS.md:199 (D144(3): 'The 16.5% stays for photos prepared in this way; on uncut photos it was not measured'; D144(1) lists the abstract and section 7 as places for the disclosure). experiments/X16_benchmark_cutouts/RESULT.md:6 ('so also for the 16.5% of Table 1'), :15. experiments/R2/PROTOCOL.md:25 (MoGe loader crop; resolution level 9); R2/GATE1_RESULT.md:7-8. PAPER_DRAFT.md:39, 142 ('We cut them with the same loader'), 156 (Table 1 caption 'unknown camera'), 169 ('shown for prepared photos only'), 171 (true camera: 26.7% worse than UniDepthV2-L), 302, 353 ('For Table 1 we did not measure it'), 356, 372, 374, 463 (true camera 28.1% worse), 592. PROJECT_CONTEXT/RULES.md:29-30 (U/K and cut/whole label next to every number).
- **Proposed minimal fix (in words, for the main lead):** Next to the 16.5% in the abstract, contribution 2 and the conclusion, add 'unknown camera' and say that the new photos were prepared (turned and cut) with the true camera and that uncut photos were not tested. In the conclusion, remove the 'as far as we can tell' hedge as it applies to Table 1, or limit that sentence to the published benchmark runs. Give one phrase on the scene types. Update PAPER_ENDINGS.md and endings_test.py with the same words.
- **Verifiers on the fix:** The abstract is at 1,918 of 1,920 characters (endings_test.py LONGEST), so any added label needs an equal cut elsewhere in the abstract, plus the PAPER_ENDINGS.md sync. A short protocol label next to the 16.5% is enough. The scene-type phrase is not needed, since units and campuses are already in 4.2 and section 6. [...] / The abstract has only about 2 characters free (EDITS.md, 'For draft 11'), so the labels can go in only if other words come out. Put the scene-type phrase in 4.2 or 5.1, not in the abstract. In the conclusion, put the cut scope at the 16.5% sentence itself, as R8 point 12 proposed. Keep 'as far as we can tell' for the published benchmark runs only; do not drop it from them.
- **Verification:** text weakened (minor); records stands (major).

### 7. [major] '70 places new to us' counts 20 time blocks from 5 RELLIS-3D drives and overstates how broad the only fresh test was (F012)

- **Where:** Abstract (line 16); Table 1 (lines 158-163); 4.2 (line 142); 5.1 (line 173); Table 4 RELLIS-3D row (line 241); section 6 (line 356)
- **Quote** (verbatim): "On 338 photos from 70 places new to us"
- **Problem:** Twenty of the 70 'places' are time blocks cut from 5 known drives on one campus (RELLIS-3D), and 4 are scenes on a second campus (FIORD). Section 3.1 makes the drive the place when the drive is known. By that rule there are 46 + 5 + 4 = 55 units, a figure the records already compute (N455). The distinct locations are 46 ZEDD scenes plus two campuses. ZEDD's location is not verified, and a TB1 reviewer found some grouping of the MoGe line's errors by consecutive ZEDD IDs (p .04 and .018), so even its 46 scenes may not be independent. The panel fixed before the test said the RELLIS-3D blocks 'are not independent places' and that four FIORD sites 'give a poor interval'. With sets weighted equally, two thirds of the weight of the [F] gain rests on 9 independent units. Table 1 and Table 4 also list RELLIS-3D's 20 blocks as places, and Table 4's c of −.24 [−.47, −.04] is computed on blocks. The body itself says '70 units (46 scenes, 20 blocks of time on one campus, 4 scenes on another)', and section 6 says 'Table 1 rests on few places'. An earlier review asked for '46 scenes and two campuses' in the abstract, but draft 10 kept '70 places', which reads as 70 separate new locations. The interval stays above 0 when whole drives are the units (16.5% [4.2, 28.4], computed afterwards), so the risk is to the stated breadth, not the sign.
- **Evidence:** PAPER_DRAFT.md:16, 77 (definition of a place), 142 ('70 units (46 scenes, 20 blocks of time on one campus, 4 scenes on another)'), 160-163, 173 ('The 20 blocks of RELLIS-3D come from only 5 drives'; whole drives 16.5% [4.2, 28.4]), 241, 356 ('RELLIS-3D and FIORD are one campus each'). NUMBERS.md:113 N041 ('images / sites 338 / 70'), :619 N455 ('units 46 + 5 + 4'). research_autonomy/experiments/R2/PANEL.md:7, :10, :34. research_autonomy/code/train_overlap.md:51, 59. reasonedIdeas/other_directions_checks/truth_bound/verification/review_findings.json:6 and tb1_review/icc_out.txt:7-9 (ZEDD grouping p .04, .018). reports/draft_check/hostile.md:45, :47; draft_check/SUMMARY.md:48, :195.
- **Proposed minimal fix (in words, for the main lead):** In the abstract, replace '70 places' with the independent units (46 scenes, plus 5 drives and 4 scenes on two campuses), or give the drive-based count of 55 with its interval (16.5 [4.2, 28.4]). In Table 1 and Table 4, mark RELLIS-3D's units as time blocks from 5 drives. Optionally, print the drive-level interval beside the [F] number.
- **Verifiers on the fix:** The minimal fix is the abstract wording alone: say the photos come from 46 scenes and two campuses, or give the independent units. Marking RELLIS-3D in Table 1 is unnecessary, because the paragraph directly after the table already says it. If the whole-drive interval 16.5 [4.2, 28.4] goes beside the [F] number, it must carry the [P] mark, since it was computed after the score (N455). [...] / Do not put the drive-based 16.5 [4.2, 28.4] in place of the [F] interval. It was computed after the score (N455) and is [P]. Keep the registered number and fix only the descriptor in the abstract and Table 1 (for example, scenes plus two campuses). If the drive interval is added, mark it [P]. Recomputing Table 4's c on drives is optional, not needed for this fix.
- **Verification:** text stands (major); records stands (major).

### 8. [major] The true-camera 'control' is never said to control for anything; by section 1 it removes part of the skill being compared (F096)

- **Where:** Section 5.5, 'The camera' bullet (line 292) and 'We suggest' (line 304); the same framing is in contribution 1 (line 38), the abstract (line 16) and the conclusion (line 374)
- **Quote** (verbatim): "showing a gain in size beside both controls. The true camera is common and recommended in [1]"
- **Problem:** The paper gives a reason only for the constant: a model that moves every scene farther can win without reading size (line 34). It never says what the true camera controls for, or how to read a lead that disappears when it is given. Section 1 (line 26) counts guessing the lens as part of reading size from one photo. The paper's own data show that much of MoGe-2's unknown-camera size error is a lens error: S2 has .141 falling to .092 with the camera; 5.5 says, after [1], that most of MoGe-2's too-near tendency goes away; S8 (line 613) shows MoGe-2 taking the 54.9-degree lens of cut KITTI photos for 66.5 degrees. A rival that guesses the lens better gains with unknown camera and loses that gain once the lens is supplied. So 'none with the true camera' separates lens reading from the rest of size reading. It does not show that the unknown-camera leads are spurious, yet the paper lists it beside the constant as a second 'control for a claimed gain in size'. Also, 'true camera' means different inputs per model: the MoGe line gets only an angle of view and assumes a centred axis, while the Uni models get the whole camera (S8, line 643).
- **Evidence:** PAPER_DRAFT.md line 26 (lens as a size cue), line 34 (motivation for the constant only), lines 38, 292, 294 ('most of MoGe-2's too-near tendency goes away with the true camera'), 304; S2 line 461 (.141 to .092); S8 line 613 (66.5 against 54.9 degrees), line 643 (inputs differ per model); experiments/X22_table5_uncut/RESULT.md ('Who moved: mostly MoGe-2'); experiments/X4/K42/AMENDMENT_1.md, MEANING (the registered reading covers only the constant, on runs without the camera).
- **Proposed minimal fix (in words, for the main lead):** In 5.5, and wherever contribution 1 and the abstract name the controls, say what each one isolates. The constant asks whether a lead is larger than one global offset. The true camera asks whether a lead remains once the lens is given. Add that a lead lost with the true camera can still be a real gain in lens reading under unknown camera, and that 'true camera' is a different input for different models.
- **Verifiers on the fix:** The fix needs only one clause where the controls are defined (5.5) and a matching softening of 'so a real lead is not ruled out' in the conclusion. The clause should say that the true camera asks whether a lead remains once the lens is given, and that a lead lost there can still be real skill at reading the lens with unknown camera. [...] / S8 line 643 already says the camera inputs differ by model, so 5.5 only needs a pointer to it, not a repeat. Keep the hedge 'can' in the new caveat. [...]
- **Verification:** text weakened (major); records stands (major).

### 9. [major] The conclusion says averaging never clearly beat the better line, but that holds only without the camera; with the true camera it clearly did on NYUv2 and KITTI (F088)

- **Where:** Section 7 Conclusion, line 374. Source: 5.3 line 257, where it is labelled 'camera unknown'. Related: 5.3 line 245 (KITTI: 'not better than the Uni line alone'). [...]
- **Quote** (verbatim): "But on none of the ten sets did the average of our two lines clearly beat the better line"
- **Problem:** The conclusion drops the camera protocol that 5.3 states. It does so in a paragraph that elsewhere switches between unknown and true camera ('both models with the true camera', 'With the true camera none is shown ahead'). The same Table 4 analysis with the true camera is in the output file the paper cites for line 255. There the average of the two lines clearly beats the better line on NYUv2 (23.2 [14.3, 28.7]) and KITTI (37.9 [18.4, 50.8]), and beats it by point value on 4 of 10 sets. The paper never reports this. So the summary of what averaging achieves, placed between the averaging advice and the advice to use the true camera, leaves out a clear contrary [E] result. The sentence was added after the halt (S4), while both blocks were in the same output. In 5.3 the KITTI clause 'it is not better than the Uni line alone' turns an interval of [−52.8, 46.3] into a verdict of no gain, and with the true camera the average is clearly better on KITTI.
- **Evidence:** research_autonomy/code/paper_numbers.out.txt lines 13-25: unknown-camera block 'Average better than the better line on 1 of 10'; true-camera block NYUv2 '23.2 [14.3, 28.7]' and KITTI '37.9 [18.4, 50.8]' in the better-line column, 'Average better than the better line on 4 of 10'. NUMBERS.md N310 (unknown camera only, 'No longer printed'), N322 (KITTI −3.3 [−52.8, 46.3]), N398. PAPER_DRAFT line 255 cites 'PN part 1, true camera' (N461), so the authors used this block. PAPER_DRAFT S4 line 510 ('the first paragraph of the conclusion and its sentence on the better line' were written after the halt). PROJECT_CONTEXT/RULES.md line 29 ('state the protocol next to every number. Camera known (K) or unknown (U)').
- **Proposed minimal fix (in words, for the main lead):** Label the conclusion sentence and the KITTI clause in 5.3 'with unknown camera, cut photos'. Next to them, report the true-camera result: the average clearly beat the better line on NYUv2 and KITTI. In 5.3, change 'is not better than the Uni line alone' to 'is not shown better'.
- **Verifiers on the fix:** The conclusion fix is right. The true-camera averaging numbers have no NUMBERS.md row (N310 covers only the unknown camera), so one must be added before they are printed, keeping the 'better line is known only afterwards' caveat. The 5.3 KITTI clause needs no camera label because Table 4's caption already scopes it. [...] / If the true-camera result is reported, give it in both directions. With the true camera the average is also clearly worse than the better line on iBims-1 (-11.7 [-21.9, -6.5]) and RELLIS-3D (-63.3 [-72.6, -56.0]; RELLIS-3D is [P]). Reporting only the NYUv2 and KITTI wins would create a new one-sided summary. Labelling the conclusion sentence 'unknown camera, cut photos' is the minimal part. [...]
- **Verification:** text stands (major); records stands (major).

### 10. [major] The truth-scatter safeguard is stated more firmly than the records allow: a wrong truth can explain the † sets in 21-30% of redraws, and HAMMER's needed scatter (.149 [.020, .182]) is plausible for its hand-fitted truth, which X28 is testing (F039)

- **Where:** Table 4 caption (line 229) and HAMMER row (line 235); 5.3 'What a wrong truth could explain', line 251; section 6, measured-depth limit, line 352; Table S4 caption, line 550; [...]
- **Quote** (verbatim): "on the three sets with † it is larger than a wrong truth alone can be"
- **Problem:** The Table 4 caption, Table S4 and S7 say flatly that on iBims-1, KITTI and FIORD (the † sets) a wrong truth alone cannot give the place part. Section 5.3 itself says this is 'not certain either': in 21 to 30% of redraws a wrong truth could give all of it. For HAMMER the needed scatter is printed only as a point value ('it would take .149'), and HAMMER is grouped with ZEDD as a set where a wrong truth would need a large scatter, against 3 to 5% on DDAD and NYUv2, which get their intervals. The record's interval for HAMMER runs down to .020, about 2%. Section 6's limit on measured depth names only DDAD, NYUv2 and KITTI, so HAMMER enters the 'five of seven' of the abstract and the conclusion with no truth caveat. Yet a scatter of about .15 from scene to scene is plausible on HAMMER. Its depth is rendered, and its tables, large objects and background were moved by hand 'until they looked right', with no accuracy figure. With the true camera, MoGe-2's mean error per HAMMER scene runs from +.040 to +.426. By simple arithmetic that is a spread of about .16 around the mean, which alone would give all of HAMMER's place part. TB1's attempt to bound the truth error could not read HAMMER, because its planted control failed (184 to 187 of 200). X28, started after the draft, tests whether HAMMER's truth is wrong in scale, per scene or overall. Its brief names HAMMER's place part (.77 [.04, .94]) among what a TOO NEAR result would flag. So none of the five benchmarks with a place part is shown to be safe from a ruler error, yet the captions suggest that at least three are, and HAMMER's place part is stated as shown without saying that it depends on an open question.
- **Evidence:** code/paper_numbers_3.out.txt line 15 (iBims-1, FIORD, KITTI: a wrong truth can give all of it in 21, 27 and 30% of redraws) and line 16 ('HAMMER: all of .77 at .149 [.020, .182]'); NUMBERS.md N436, N459; grep finds '.020, .182' nowhere in the paper. PAPER_DRAFT.md line 235 (truth scatter .149, no dagger), line 251 (the 'not certain either' sentence; HAMMER and ZEDD given as point values), line 352, line 651 ('That depth was not taken by a sensor ... moved the large things and the background into place by hand'). research_autonomy/experiments/X22_table5_uncut/after.out.txt line 218 (per-scene MoGe-2 true-camera errors). research_autonomy/context/online/ANSWERS.md line 133 (hand-placed, 'not as accurate', no figure). research_autonomy/experiments/X28_hammer_ruler/BRIEF.md line 25 and lines 150-153. DECISIONS.md D156 (line 215: 'the paper waits for them'). PROJECT_CONTEXT/COLLECTIVE_KNOWLEDGE.md line 55 (TB1 HAMMER plant control failed).
- **Proposed minimal fix (in words, for the main lead):** In the captions of Table 4 and Table S4 and in S7, use 5.3's hedged form: a wrong truth could give the whole place part in 21 to 30% of redraws. Print the needed scatter of HAMMER and ZEDD with its interval, and say that on HAMMER about 2% lies inside it. In 5.3 and section 6, add HAMMER to the sets where a wrong truth could give the place part, citing its hand-fitted truth and the per-scene spread of the true-camera errors. Mark the HAMMER row of Table 4 and the 'five' count as pending X28, and say how the count reads without HAMMER (four).
- **Verifiers on the fix:** The proposed fix is not minimal and would create new problems. Marking HAMMER's row and the 'five' as pending X28, and adding a count without HAMMER, would put an unfinished experiment into the paper, and the per-scene error spread should not be cited as truth error. [...] / Do not mark the HAMMER row or the 'five' as pending X28 in the paper text. X28 is unfinished and mainly tests a scale error over the whole set, which does not move c_place. Do not argue from the spread of model errors that a .15 scatter in the truth is plausible. [...]
- **Verification:** text weakened (major); records weakened (major).

### 11. [major] HAMMER's seven 'places' may share tables and rooms, but the exact intervals treat them as separate (F057)

- **Where:** Table 4 caption, line 229, and HAMMER row, line 235; 3.1, definition of a place, line 77; S8, whole-photo place part, line 649; the verdicts in 5.5 that hang on HAMMER, lines 292, 297 and 299
- **Quote** (verbatim): "HAMMER, ETH3D and FIORD have ten places or fewer; their intervals are exact, from all possible draws."
- **Problem:** The paper treats HAMMER's 7 scenes as 7 separate places ('the smallest unit that we treat as separate') and gives exact intervals from all draws of them. HAMMER's place part (.77 [.04, .94] cut, .78 [.12, .94] whole) is one of the five in the abstract. A lookup answered after the draft reports from the makers' paper that the 13 HAMMER scenes were built from 7 indoor areas, 6 tables and 4 chairs, with backgrounds shared between scenes. It reads the figures as showing the same kitchen in scene2 and scene10, both in the benchmark. The benchmark has 7 scenes and the makers had only 6 tables, so if each scene uses one table, at least two of these scenes share a table. Tables and backgrounds are the hand-fitted part of HAMMER's truth. So a truth error and similar content can be shared across these 'places', and the exact intervals count more separate units than exist; with a lower end of .04 there is no margin. The kitchen tie is the lookup's inference and has not yet been checked against the photos. The paper says nothing on whether HAMMER's scenes are separate.
- **Evidence:** research_autonomy/context/online/ANSWERS.md line 245 (13 scenes; the benchmark's 7 are scene2 to scene11 training scenes), line 248 ('7 indoor areas, 6 tables, 4 chairs (P2, sec. 3.2, p. 5) ... ties scene2 to scene10'; 'Compare the photos before relying on this'), line 133 (tables and background placed by hand); research_autonomy/experiments/X28_hammer_ruler/BRIEF.md line 75 (benchmark scenes scene2, 3, 4, 5, 8, 9, 10); PAPER_DRAFT.md lines 77, 229, 235, 649
- **Proposed minimal fix (in words, for the main lead):** Check the seven HAMMER scenes for shared rooms and tables, from the photos or the makers' release. If any are tied, merge them into one place and redo HAMMER's exact intervals. Until then, say in 3.1 and in the Table 4 caption that HAMMER's scenes may share tables and backgrounds, and that its place part and the verdicts in 5.5 that hang on HAMMER assume they do not.
- **Verifiers on the fix:** Merging scenes and redoing the exact intervals is new analysis. It belongs to a separate check with rules fixed first, labelled post hoc, not to a wording edit. The minimal fix now is a caveat in 3.1, the Table 4 caption and S8 that HAMMER's scenes may share rooms, tables and backgrounds, citing the makers' count of areas and tables. Do not assert the kitchen tie, which is unverified. [...] / The minimal fix is a caveat in 3.1, the Table 4 caption and S8. It should say that the makers built HAMMER's scenes from shared rooms and tables, that the benchmark's seven may therefore not be separate places, and that this has not been checked. It should not state the kitchen tie or a shared truth error as fact. [...]
- **Verification:** text weakened (major); records weakened (major).

### 12. [major] HAMMER: 'all true-camera runs come out too far' is false by a recount filed after the draft (24 of 25) (F055)

- **Where:** S8 'The camera of HAMMER', line 651; also 5.5, bullet 'The constant with the true camera', line 297
- **Quote** (verbatim): "All 23 published runs with the true camera"
- **Problem:** S8 says that all 23 published true-camera runs come out too far on HAMMER (by at least +.104), and 5.5 repeats that all true-camera runs come out too far. After draft 10, audit A2 found, and the main lead recounted on the stored errors, that there are 25 such runs and only 24 come out too far. MetricAnything's depth-map model, which exists only with the true camera, is too NEAR on all seven places (−.144 on average, −.235 to −.027). A selector keyed on '_withK' missed it and Metric3D v2. So both sentences are false as worded, and S8's 'four that we have only with the true camera' disagrees with 3.2. The exception also bears on the question the paper leaves open ('we do not know why'). A MoGe-line model that comes out too near on every HAMMER scene with the true camera weakens a scale error in HAMMER's truth as the explanation. The records say so, and the exception was passed to X28 as a contrast. Draft 10 reflects none of this.
- **Evidence:** research_autonomy/reports/draft_check/EDITS.md line 386 ('There are 25 such runs; 24 come out too far ... It also weakens the thought that HAMMER's truth may be off'); commit a795bba (2026-12-24 23:32), after draft 10's 8089f15 (22:38); PROJECT_CONTEXT/NUDGES_LOG.md line 65; PROJECT_CONTEXT/COLLECTIVE_KNOWLEDGE.md line 63; paper sources N558, N566 (comment at line 651)
- **Proposed minimal fix (in words, for the main lead):** In S8 and in the 5.5 bullet, write 24 of 25 and name the exception: MetricAnything's depth-map model, too near on all seven places. Correct N558/N566 and make the count of true-camera-only runs agree with 3.2. When X28 reports, say beside its result what this exception means for a scale error of the ruler.
- **Verifiers on the fix:** The fix is right, except that 'four that we have only with the true camera' should be made consistent with 3.2 by naming or recounting the models, not just the number. The remark on what the exception means for a ruler error should wait for X28 or be worded as a hint only, because one model too near does not by itself rule out a scale error in HAMMER's truth.
- **Verification:** text stands (major); records stands (major).
- **Queue and later records:** full (EDITS.md, draft-11 list: Queued: 24 of 25, names exception, fixes N558/N566, matches 3.2, notes beside X28.)

### 13. [major] The seven benchmarks silently drop 3 of ETH3D's 13 scenes, yet 5.5 calls the averages those of [1] (F081)

- **Where:** Section 5.5, bullet 'The camera', line 292; S4 'Locked photos', line 505; also 4.2, line 141 ('4,325 photos ... published with [1]'); ETH3D rows of Tables 4, 5, S2 and S7
- **Quote** (verbatim): "The averages behind this are published [1]; we add intervals."
- **Problem:** Every seven-benchmark number uses ETH3D with 10 of its 13 scenes (373 of 454 photos). Three scenes (delivery_area, pipes, terrace) were locked for an unrelated later study and left out. The body never says this. Section 4.2 gives '4,325 photos, with the per-photo results published with [1]', and 5.5 presents the averages as [1]'s with intervals added. They are not [1]'s averages: ETH3D lacks 81 photos, and places rather than photos are weighted equally. S4 mentions the locked scenes only as a broken rule and says 'nothing here uses that average', which a reader cannot connect to the shortened set. Verdicts hang on ETH3D (the whole-photo leads of UniK3D-L and FoundationGeo-1.1, line 298; the constant's −8.6% on ETH3D). So a reader who checks against [1] or reruns the benchmark gets different numbers without knowing why. Earlier reviews asked for exactly this sentence, and draft 10 still lacks it.
- **Evidence:** NUMBERS.md N288 (line 319: 'locked scenes included (373 + 81) | 454') and N006 (4,325); PROJECT_CONTEXT/COLLECTIVE_KNOWLEDGE.md line 247 ('4,325 photos after dropping 81 locked ETH3D'); experiments/X22_table5_uncut/SPEC.md line 9 ('ETH3D 373 (10 scenes; delivery_area, pipes, terrace refused by name)'); research_reset/manifests/LOCKED_PARTITION_DISCLOSURE.md (the lock comes from another study's partition rule); DECISIONS.md D104 (line 155, 'Its plan counts ETH3D as 10 places'); draft_check/results.md line 38 and methods.md line 46 (both asked for the disclosure). Paper lines 141, 292, 298, 505.
- **Proposed minimal fix (in words, for the main lead):** In 4.2 and under Tables 4 and 5, state that ETH3D is used with 10 of 13 scenes (373 of 454 photos) because three scenes are locked, and that the averages therefore differ from [1]'s. Reword the 5.5 sentence so it says that the per-photo values come from [1]. Add that the verdicts that hang on ETH3D cannot be checked on the full set without opening the locked scenes.
- **Verifiers on the fix:** The minimal fix is one sentence in 4.2 (ETH3D 10 of 13 scenes, 373 of 454 photos, three locked scenes left out, so the averages differ from [1]'s) and a rewording of line 292 to say that the per-photo values come from [1]. Repeating the note under every table, and adding a sentence that the ETH3D verdicts cannot be checked without opening the locked scenes, is more than needed. / The proposed fix is sound. The minimal version is one sentence in 4.2 (ETH3D enters with 10 of 13 scenes, 373 of 454 photos, because three are locked; see S4), plus rewording line 292 so it says the per-photo values come from [1]. A separate note under each of Tables 4, 5, S2 and S7 is not needed if 4.2 states it once and the table notes point there.
- **Verification:** text stands (major); records stands (major).

### 14. [major] Table 6's first-row counts are a checker's verdicts that overrule the pre-written reject rules, which the caption does not say (F075)

- **Where:** Section 5.6, Table 6 caption (line 308) and first row (line 312); same framing in section 1, line 49; S4 (lines 503-514) does not mention it
- **Quote** (verbatim): "26 rejected, 5 unclear, 1 test not valid, 1 passed its first test and was dropped later"
- **Problem:** The caption says every rule was set before its test unless section 1 or S4 says otherwise, so the counts read as the outcomes of those rules. They are not. In the records, a checker reran every test and could overrule the written rule, and the counted verdicts are the checker's. In four tests the verdict differs from what the rule gave. driver-5 was not rejected by its rule (it gained 11.8% [7.5, 16.4] over the ensemble) but is counted as rejected. driver-6 met its rule and weak-supervision-1 passed it by .0004, yet both are counted as unclear. distillation-1 was rejected by its rule but is counted as unclear. For physics-1 and driver-15 the numbers are the checker's corrected versions, and driver-15's form was chosen after the tuning half had been seen. No frozen plan file was written for four tests (physics-1, error-model-4, other-fields-4, test-time-1), and for three more the plan was written only after the tuning run. Neither section 1 nor S4 reports any of this, so the caption's exception does not cover it. Some of the '26 rejected' and the single 'passed' are judgments made after the results, not outcomes of rules fixed first.
- **Evidence:** research_autonomy/reports/FINAL_REPORT.md line 447 ('A checker ran every test again and could overrule the rule. The verdicts below are the checker's'); lines 452-490 (section 7.2 table, † rows); lines 493-501 (notes on driver-5, distillation-1, weak-supervision-1, driver-6, weak-supervision-3, physics-1, driver-15, driver-11, architecture-3); line 503 ('Plans': no plan file for four tests, three written after the tuning run); NUMBERS.md N115 (line 327). Paper lines 49, 308, 312 and S4 lines 503-514.
- **Proposed minimal fix (in words, for the main lead):** In the Table 6 first row or its caption, say that the counts are a checker's verdicts. Say that in four tests they differ from the written rule (three of these had passed or met it) and that four tests had no frozen plan. Add the same to S4. Better still, also give the counts as the written rules would decide them, so readers can compare.
- **Verifiers on the fix:** The minimal fix is one sentence in the caption or the row: say the counts are a checker's verdicts, that in four tests they differ from the written rule, and give the count by the rules (about 4 met their rule rather than 1). Adding a line to S4 is reasonable. Do not describe the single pass as a post-hoc judgment; nothing supports that. [...] / The fix should not say that the single pass or the rejected count was decided after the results. Give the counts under the written rules (26 rejected, 2 unclear, 1 not valid, 4 passed) beside the checker's counts, or say that in four tests the checker overruled the rule. Add one line to S4 on the overrulings and on the four tests that had no frozen plan.
- **Verification:** text weakened (major); records weakened (major).

### 15. [major] The token and resolution setting is never stated, though the paper's own data show it moves size by about the constant (F025)

- **Where:** Section 3.2 'Settings', line 97; section 6 'Settings', line 354 ('matter for small photos'); Table 5 and Table 1 captions
- **Quote** (verbatim): "In our own runs UniDepthV2 and UniK3D work at their highest resolution level, the other three in full precision and without their own masks."
- **Problem:** No headline number states the image-token setting. Table 5, X22 and Table 1 ran MoGe-2 and MetricAnything at 3,600 tokens, FoundationGeo at 2,500, and the Uni models at level 9 (about 2,857 to 3,061 tokens), so the models were also compared at unequal token budgets. S8 shows that 3,600 instead of 1,800 tokens moves MoGe-2's error by −.028 on KITTI without the camera. That is about 70% of the constant (.0407) the title is about. S3 says .0407 was fitted on errors stored at a reduced setting and comes out at .0469 at the normal setting. S8 also shows that the constant's true-camera harm grows with its size (1.7% at .02, 14.6% at .06). So the paper's central quantity depends on tokens, and section 6's claim that settings matter only 'for small photos' contradicts this. X25, which tests whether Table 5's verdicts change between 1,200 and 3,600 tokens, has not reported. The records also disagree: X25's SPEC says the constant 'was fitted at the most tokens on cut photos', while S3 and R4 Amendment 5 say it was fitted at a reduced setting.
- **Evidence:** PAPER_DRAFT.md l.97 (no token count), l.354 ('matter for small photos'), l.611 (3,600 vs 1,800 tokens: −.028 and −.012), l.478 (.0407 at a reduced setting; .0469 at normal), l.647 (harm 1.7% at .02, 14.6% at .06). experiments/X25_tokens/SPEC.md (levels table; 'Limits': 'The constant was fitted at the most tokens on cut photos'; top Uni and FoundationGeo levels get fewer tokens than MoGe-2); the X25 folder holds only SPEC.md. experiments/R4_final/PROTOCOL.md l.51 (1,200 tokens), l.106 (Amendment 5.2). DECISIONS.md D147(2) (3,600 tokens), D160. COLLECTIVE_KNOWLEDGE.md l.206 (label every number with its token count).
- **Proposed minimal fix (in words, for the main lead):** State every model's token or resolution setting next to Table 5, Table S7 and Table 1, and in the abstract's protocol words. Note that the models were compared at unequal budgets. Widen the section 6 'Settings' limit to say that tokens move MoGe-2's size on KITTI by about two thirds of the constant. Find out which records are right about the setting at which .0407 was fitted. Keep any statement on tokens open until X25 reports.
- **Verifiers on the fix:** Putting token counts into the abstract is not minimal: section 3.2 and the captions of Table 5, Table S7 and Table 1 are enough. For the published runs, state only the setting of our own runs that reproduce them, labelled as such, since [1]'s settings were not read. [...] / The minimal fix is one clause in section 3.2's Settings paragraph: give each model's token or level setting (3,600 for MoGe-2 and MetricAnything, 2,500 for FoundationGeo-1.1, level 9 for the Uni models), and optionally note that these are each model's published maximum. Adding this to the abstract is not needed. [...]
- **Verification:** text weakened (major); records weakened (minor).
- **Queue and later records:** partial (EDITS.md, draft-11 list; D168: Tokens stated for Table 5, abstract, S8, Limits; not S7/Table 1 or unequal budgets.)

### 16. [minor] Headline counts '5 of 18 / two / none' are unadjusted vote counts over 18 correlated runs; the project's own multiplicity check was left out, and 'none' is absence of evidence (F002, F010)

- **Where:** Abstract (line 16); contribution 1 (line 38); Table 5 (lines 273-285); 5.5 'The constant' and 'The camera' (lines 291-292); S5 (line 522); conclusion (line 374)
- **Quote** (verbatim): "5 of 18 published runs have less size error than MoGe-2 with an interval above 0"
- **Problem:** The counts tally marginal 95% intervals across 18 correlated runs (several are sizes of one model) and 3 to 4 columns, plus many post hoc leave-one-set-out variants, with no multiplicity adjustment. [...]
- **Evidence:** experiments/X4/K42/RESULT.md:2 ('A description. No mark, no PASS, no KILL'), :146 ('18 runs x 4 numbers were looked at, with no correction, because nothing is tested'); X4/K42/AMENDMENT_1.md:9; [...]
- **Proposed minimal fix (in words, for the main lead):** Wherever the counts appear (abstract, contribution 1, 5.5, conclusion), say that they are unadjusted marginal intervals over correlated runs and several columns, and that K42 was a description without a verdict rule. [...]
- **Verification:** text weakened (minor); records weakened (minor).
- **Queue and later records:** partial (EDITS.md, draft-11 list; D163: Edge rule and sets-as-unit queued; unadjusted-count wording, K42 and X15 multiplicity not.)
- **Merged here, F010:** Seven-set intervals are mostly set by three sets with 6 to 10 units; verdicts at the edge are counted as shown without that caveat. Quote (verbatim): "Brackets are 95% intervals from redrawing whole places". The pooled seven-set intervals behind Table 5, the constant and the counts of five, two and none weight the sets equally, so the smallest sets set most of their width. A project count found that HAMMER, DIODE and ETH3D (7, 6 and 10 units) cause about 80% of the uncertainty of the seven-set average. [...] Queue and later records: partial (EDITS.md, draft-11 list; D163: Edge verdicts and sets-as-unit handled; three-sets-with-few-units width caveat not stated.)

### 17. [minor] The recommended controls are underspecified (fitting set, feeding, camera information per model); their effect is shown only on cut photos and mostly disappears on whole ones, and the abstract drops the feeding condition (F005)

- **Where:** Abstract (line 16); contribution 1 (line 38); 5.4 (line 261); 5.5 (lines 285, 291-304); S8 Table S7 and notes (lines 633-647); conclusion (line 374)
- **Quote** (verbatim): "When reporting progress in size, show the baseline with one constant fitted elsewhere, and both models with the true camera."
- **Problem:** The evidence that the controls matter comes from one baseline (MoGe-2), on exposed benchmarks, fed through one loader. That loader rotated and cropped the photos with the true camera, even in 'unknown camera' runs. [...]
- **Evidence:** PAPER_DRAFT.md:16, 20 ([E] can reject, never establish), 38, 99, 143 (comment: 27 and 24 of the 165 places), 261 (4.2%; not shown without DIODE), 285, 296 (14 of 18 not rerun; counts for cut photos [...]
- **Proposed minimal fix (in words, for the main lead):** Make the abstract's suggestion carry the body's condition (the same feeding for all rows, and say which). Keep it a methodological suggestion that rests on the MoGe-2 case on exposed sets. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 18. [minor] The [F] gain's interval above 0 needs RELLIS-3D, whose laser points the evaluators motion-corrected, and FIORD's scale was fitted by the authors; the abstract says neither (F014)

- **Where:** Abstract (line 16); contribution 2 (line 39); 4.2 (line 142); Table 1 and 5.1 (lines 156-173); section 6 (line 356); S5 power (line 524); S7 (line 566); conclusion (line 372)
- **Quote** (verbatim): "a fixed average of four models had 16.5% [5.2, 27.6] less size error than the model named in advance"
- **Problem:** Two of the three new sets have truth or photos made by the evaluators. On RELLIS-3D, an agent motion-compensated the laser points and accepted them on overlays before scoring. FIORD was published without metric units, so the authors fitted its scale. [...]
- **Evidence:** PAPER_DRAFT.md:16, 39, 142, 160-163 (per-set intervals), 167 (side analyses fixed in advance: without RELLIS-3D 14.8 [−.7, 29.3]), 173 (5 drives; average 23.5% and 27.9% worse than two members), 356, 372, 524 (S5 power), 566, 587. [...]
- **Proposed minimal fix (in words, for the main lead):** In the abstract and contribution 2, add a clause saying that the interval above 0 needs RELLIS-3D, whose laser points the authors motion-corrected, and that the authors fitted FIORD's scale. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 19. [minor] An agent-judged, unverified claim about two public datasets is stated as fact in the abstract and listed as a contribution (F028, F092)

- **Where:** Abstract (line 16); contribution 4 (line 42); section 5.2 (lines 182-200), Table 2 (line 194)
- **Quote** (verbatim): "In 3 of 4 trial scenes the published laser points lay beside near things in the photos."
- **Problem:** The abstract states a fault in Wanderland and MAN TruckScenes as an observed fact, and gives it as the reason the central test was abandoned. The body explains where the count comes from. Two readers, both agents of the same model family, judged the drawings, and no person has checked them; [...]
- **Evidence:** PAPER_DRAFT.md:16, 42, 182, 185 ('Two readers, both agents of the same model family ... no person has checked the drawings'; two close calls), 187 ('Measuring later showed the laser too low there as well, with the largest effect of the three scenes (.019). [...]
- **Proposed minimal fix (in words, for the main lead):** In the abstract and contribution 4, say that agent readers of nine photos saw the misfit in 3 of 4 scenes, that measurement later found it in all 4, and that no person has checked it. Add that TruckScenes' makers document misalignment in moving scenes. [...]
- **Verification:** text weakened (minor); records weakened (minor).
- **Merged here, F092:** '3 of 4 trial scenes' counts how the drawings looked, a symptom that on the trucks is mostly a late photo; measurement found the depth fault in all four scenes, largest in the one judged fine. Quote (verbatim): "In 3 of 4 trial scenes the published laser points". The count is the two readers' visual verdict (N442). Contribution 4 and the abstract present this visible misfit as the observation that ended the test ('Because of it we gave up a test at new places that we had planned'). The paper's own body says otherwise. [...]

### 20. [minor] The abstract's co-movement count gives no camera; with the true camera, DIODE's place part is clearly negative (F089)

- **Where:** Abstract, line 16. Conclusion, line 368. Source: 5.3 line 255. Table 4 caption (line 229) says unknown camera.
- **Quote** (verbatim): "1 = full agreement), not clearly on two"
- **Problem:** 'Five of seven ... not clearly on two' is the unknown-camera reading of Table 4 and S8. The abstract and the first paragraph of the conclusion do not say so, though the abstract labels the camera for its other results. With the true camera the record and 5.3 give a different picture. [...]
- **Evidence:** NUMBERS.md N461 ('true camera ... c_place ... below 0 on DIODE (shown)', −.52 [−.78, −.13]). research_autonomy/code/paper_numbers.out.txt line 20 (DIODE true camera row). [...]
- **Proposed minimal fix (in words, for the main lead):** Add 'with unknown camera' to the count in the abstract and in the conclusion. Say in a clause that with the true camera DIODE, a set the paper calls doubtful, shows a clearly negative place part, or cite 5.3 for the true-camera reading.
- **Verification:** text weakened (minor); records weakened (minor).

### 21. [minor] The constant is never fitted with the true camera, so its 15.3% 'harm' compares across protocols (F097)

- **Where:** Section 5.4, end of the first paragraph (line 261); Table 5 row 1 (line 277); 5.5 'What the constant does' (line 294); S8 'What the averages hang on' (line 647); abstract (line 16)
- **Quote** (verbatim): "With the true camera .0407 does harm on average"
- **Problem:** .0407, and every other constant in the paper (the own constants, and the constants refitted on whole photos), was fitted on MoGe-2 errors without the camera. [...]
- **Evidence:** PAPER_DRAFT.md lines 16, 261, 277, 294, 297, 374; [...]
- **Proposed minimal fix (in words, for the main lead):** In 5.4 and the abstract, say that .0407 was fitted without the camera, so its effect with the camera measures a protocol mismatch. Either take the 15.3% out of the abstract or label it as that diagnostic. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 22. [minor] The place part's value depends on the chosen unit and on photos per place; '.46 to .78' is neither a unit-free measure nor a share of variance (F008)

- **Where:** Abstract (line 16); section 2 (line 55); 3.3 (lines 103-115); 5.3 (line 227); Table 4; S8 (line 649); conclusion (line 368)
- **Quote** (verbatim): "Their errors rise and fall together from place to place on five of seven benchmarks, cropped or not (place part .46 to .78, 1 = full agreement)"
- **Problem:** On NYUv2 and DDAD a 'place' is a block of 8 photo numbers or 80 frame numbers, not a room or a drive. Yet the abstract gives the place part as a size of agreement 'from place to place' without saying that it is defined only for a chosen unit. [...]
- **Evidence:** PAPER_DRAFT.md:16, 55 ([1]'s 84%/7%/10%; [...]
- **Proposed minimal fix (in words, for the main lead):** Define c_place explicitly as an agreement coefficient, not a share of variance, and remove the 'split' wording in section 2. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 23. [minor] DDAD is counted among the 'five of seven' although its place part rests on one of the four models (F095)

- **Where:** Abstract (line 16) and conclusion (line 368); source in 5.3 (line 255) and Table 4 DDAD row (line 234); whole-photo value in S8 (line 649)
- **Quote** (verbatim): "so there it hangs on that model"
- **Problem:** The front matter states it as a property of 'the two lines' that their errors rise and fall together on five of seven benchmarks, cropped or not. For DDAD, one of the five, the body says the place part hangs on one member: without UniDepthV2-L it is .29 [−.07, .56]. [...]
- **Evidence:** PAPER_DRAFT.md l.16, l.234, l.255, l.368, l.649. code/paper_numbers_2.out.txt l.136 and l.142 (B9: DDAD c_place .49 [.31, .63], and .29 [−.07, .56] without UniDepthV2-L), l.145-147 (DDAD state 'hold to open' without MoGe-2, without MetricAnything and without UniDepthV2-L). [...]
- **Proposed minimal fix (in words, for the main lead):** In the abstract and conclusion, mark DDAD as resting on one member or count it as not clearly shown. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 24. [minor] The title asks a general question that only one baseline, cut photos and one setting answer (F024)

- **Where:** Title, line 8 (echoed by the abstract's question at line 16, 'what a claimed gain in size is worth')
- **Quote** (verbatim): "How Much of a Size Gain in Metric Depth Is One Constant?"
- **Problem:** The title asks in general about 'a size gain in metric depth', but the evidence is much narrower. The 'one constant fitted elsewhere' exists only for MoGe-2. Every gain in Table 5 is 'over MoGe-2', and the 'own constant' column is fitted on the other benchmarks, not elsewhere. [...]
- **Evidence:** PAPER_DRAFT.md l.8 (title), l.273 (Table 5: 'Gain ... over MoGe-2'), l.261 (constant .0407 fitted for MoGe-2), l.285 ('Own constants are fitted on the other six benchmarks'), l.87-89 (lines table: MetricAnything from MoGe-2 weights; [...]
- **Proposed minimal fix (in words, for the main lead):** Scope the title to what was tested. Name MoGe-2 as the baseline (for example 'a size gain over MoGe-2') and make clear that the controls were run on exposed benchmarks fed through the MoGe loader. Or keep the question and add those limits in the subtitle. [...]
- **Verification:** text refuted (minor); records weakened (minor); tiebreak weakened (minor).
- **Queue and later records:** partial (EDITS.md, draft-11 list: Title decision goes to owner with X29 memo; specific scoping not committed.)

### 25. [minor] Only the one-sided constant control is recommended and counted; the conclusion drops UniK3D-L's lead with its own constant and applies 'without DIODE' only where it weakens leads (F090)

- **Where:** Section 7 Conclusion (line 374); contribution 1 (line 38) and abstract (line 16); source in 5.5 'The constant' bullet (line 291), Table 5 column 3 with its note (lines 275-287), S6 (line 540)
- **Quote** (verbatim): "With a constant of its own for every model, the same two stayed clearly ahead."
- **Problem:** The front matter recommends and counts only the one-sided control: the older model gets the constant, the newer model keeps its own set-wide offset. That control asks whether a published gain is more than a shift of the old model. [...]
- **Evidence:** PAPER_DRAFT.md l.34, l.38, Table 5 l.275-287 (column 3: UniK3D-L 10.2 [.1, 19.0]; note line 287: without DIODE 'UniK3D-L then leads clearly (16.5 [4.7, 26.0])'), l.291 ('UniK3D-L leads by 10.2% [.1, 19.0], on the edge; without DIODE it leads clearly too'), l.374; [...]
- **Proposed minimal fix (in words, for the main lead):** Give the own-constant count next to the one-sided count in the abstract and contribution 1. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 26. [minor] The conclusion says all gains in this section are on cut photos, then gives whole-photo gains (F099)

- **Where:** Section 7 Conclusion, line 374
- **Quote** (verbatim): "As far as we can tell, all gains in this section are for photos that were first cut with the true camera."
- **Problem:** The scope sentence covers 'this section', which is the conclusion. The very next sentences report results on whole photos ('On whole photos we ran three of the five again. With unknown camera only MetricAnything is shown ahead ...'). As worded, the sentence contradicts what follows it. [...]
- **Evidence:** PAPER_DRAFT line 374 (the sentence, followed by 'On whole photos we ran three of the five again'). Compare 5.5 line 296: 'the counts of five, two and none in this section hold for cut photos only'.
- **Proposed minimal fix (in words, for the main lead):** Limit the scope sentence to the counts over 18 published runs, for example by naming the counts as 5.5 does, rather than 'all gains in this section'.
- **Verification:** text stands (minor); records stands (minor).

### 27. [minor] The abstract's 'four models' (the tested average) are not the four models of the two lines named in the next sentence (F098)

- **Where:** Abstract (line 16); also section 4.2 (line 143), 5.1 (line 154), 5.3 (line 255)
- **Quote** (verbatim): "a fixed average of four models"
- **Problem:** The abstract never names the four averaged models (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L) or the comparator named in advance (MetricAnything). The next sentence names four models as 'the two lines', with MoGe-2 in place of FoundationGeo. [...]
- **Evidence:** PAPER_DRAFT.md l.16, l.39, l.89 (FoundationGeo 'In neither line'), l.143, l.154, l.255. experiments/R2/PROTOCOL.md l.6 (one member picked per lineage on the benchmarks, with UniDepthV2 and UniK3D as separate lineages). [...]
- **Proposed minimal fix (in words, for the main lead):** Name the four averaged models and the comparator, MetricAnything, in the abstract. Say that this average is not the average of the two lines, and use distinct names for the two sets of four in 4.2 and 5.3.
- **Verification:** text stands (minor); records stands (minor).

### 28. [minor] The abstract and conclusion do not credit [1] for the true-camera result and recommendation (F046)

- **Where:** Abstract, line 16 (counts and 'We suggest showing both controls'); conclusion, line 374. Credit is given only in the body: 5.5, lines 292 and 304
- **Quote** (verbatim): "We suggest showing both controls."
- **Problem:** The abstract's headline counts ('5 of 18 published runs ... none when both get the true camera') come from per-photo runs that [1] published, and [1] already published the averages. The abstract then suggests 'both controls', half of which [1] already recommends. [...]
- **Evidence:** research_autonomy/experiments/X6_claim1/CLAIM2_RULING.md line 282 ('This is a recount of DIMED's public results, not a discovery'), line 301 (allowed wording: 'The averages behind this were already in DIMED (Table 3); we add paired intervals over places'), lines 251-252 and 276 (DIMED Sec. 4.1, Table 3; [...]
- **Proposed minimal fix (in words, for the main lead):** In the abstract and in the conclusion's advice, say that the 18 runs and their averages without and with the true camera were published by [1], which also recommends the true-camera comparison. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 29. [minor] Abstract and section 6 call the size network's test a failure, though its interval reaches about 8%, no power check exists, the bar was added after early errors were seen, and training had not clearly finished (F037)

- **Where:** Abstract, line 16; section 2 'Better size from one photo', line 59; 5.4, lines 263-265; section 6 DIODE bullet, line 351; Table 6, line 316
- **Quote** (verbatim): "Our size network failed its test: it did not clearly beat the constant."
- **Problem:** The abstract presents an inconclusive test as a negative result and places it beside the constant, so it reads as if the network's gain was the constant. The deciding comparison is 3.8% [−1.3, 8.4], and 3.3% [−2.0, 8.1] with the second constant. [...]
- **Evidence:** PAPER_DRAFT.md:16, :59, :263-265, :323, :351; [...]
- **Proposed minimal fix (in words, for the main lead):** In the abstract, describe the network's result as inconclusive against the constant: give the interval that reaches about 8%, or remove the sentence from the abstract. In section 6, stop listing the network's failure as a result that stays. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 30. [minor] The stop is blamed on counting a repair in full, but on foot the error allowance blocked most data with no fault at all (F093)

- **Where:** Abstract (line 16); section 5.2 (lines 182, 204, 206); S4 (line 508)
- **Quote** (verbatim): "By our rules a repair counts in full as error, so in made-up trials even a perfect one rarely met our limit, and we stopped."
- **Problem:** The abstract and 5.2 say the test could rarely run because a repair counts in full as ruler error. The repair-trial records show that on foot the outcome depends on how part (b) of the plan is read. The judge calls the .012 reading wrong. [...]
- **Evidence:** experiments/X6_claim1/repair_trial/JUDGE.md l.42 (section 4.2: 'Mended it is .021, and then even a set without any fault runs in only .23'), l.41, l.21-28 (chance-of-run table), l.75. [...]
- **Proposed minimal fix (in words, for the main lead):** In 5.2, and in the abstract's reason for stopping, add that with part (b) read correctly the .025 limit would have blocked most walking sets even without any fault. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 31. [minor] The front matter describes the stop without the odds that S4 says a reader should know, and names a different decider (F027)

- **Where:** Section 7, line 368; abstract, line 16; section 6 'Departures', line 359 (compare 5.2, line 182; S4, line 509)
- **Quote** (verbatim): "stopping it was our own choice (section 5.2). There is no result for or against"
- **Problem:** S4 says that when the test was stopped, the authors and the decider knew the rule's odds on old photos: about 1 in 8 that the claim would hold, and about 2 in 3 that it would be refuted on at least one set. S4 adds that 'a reader should know that the odds were known'. [...]
- **Evidence:** PAPER_DRAFT.md line 509 (S4, 'What we knew when we stopped': odds .13 and .68, 'a reader should know that the odds were known'); line 182 ('The person who set our mission then stopped the test, as we had advised (S4)'); line 508 ('On 24 December 2026 they stopped the test'); line 359; line 368. [...]
- **Proposed minimal fix (in words, for the main lead):** Add one clause to section 6 (the departures paragraph or the first limit) and to the conclusion's first paragraph: when the test was stopped, its odds on old photos favoured a refutation, and this was known (S4). [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 32. [minor] Contribution 1 ends with one [E, P] that does not say which claim is [P]; 'our own result' is never named and its outcome never given (F042)

- **Where:** Section 1, contribution 1, line 38
- **Quote** (verbatim): "We apply both to our own result. [E, P]"
- **Problem:** The item mixes [E] counts (18 published runs on seven benchmarks, on cut and whole photos) with an application of both controls to 'our own result' that is never spelled out. [...]
- **Evidence:** PAPER_DRAFT.md line 38 (its source comment cites only N393 and N388, the counts); line 171 (5.1 'Our own controls' [P]: N313, N314, N315); line 263 (5.4, network against the constant [E], N225); line [...]
- **Proposed minimal fix (in words, for the main lead):** Put [E] directly after the counts and after the whole-photo sentence. Name the result the controls were applied to and give its outcome with its own mark: [P] for the average of four on the three later sets, [E] for the network. Otherwise drop the sentence.
- **Verification:** text weakened (minor); records weakened (minor).

### 33. [minor] Contribution 2's true-camera result comes wholly from RELLIS-3D, which has an unexplained anomaly that the paper never checked (F061)

- **Where:** Section 1, contribution 2, line 39; source 5.1, line 171; 5.5 third bullet, line 293; S2, line 463
- **Quote** (verbatim): "and with the true camera one of its members alone is better (section 5.1)"
- **Problem:** The contribution states, for all three later sets, that with the true camera a single member beats the average. The body says this 'comes from RELLIS-3D'. On that set the true camera doubles MoGe-2's error (.234 to .479), and the paper says 'We cannot explain this case'. [...]
- **Evidence:** PAPER_DRAFT.md line 171 ('this comes from RELLIS-3D'), line 293 (.234 to .479), line 463 ('We cannot explain this case'), line 566 (RELLIS-3D laser motion-corrected by us); [...]
- **Proposed minimal fix (in words, for the main lead):** In contribution 2, add that the true-camera result comes from RELLIS-3D alone, where the true camera doubles MoGe-2's error for an unknown reason. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 34. [minor] The conclusion limits the evidence for its true-camera control to photos seen before and leaves out the [P] result that goes against it (F041)

- **Where:** Section 7, Conclusion, line 374. Also 5.5 'We suggest' (line 304) and contribution 1 (line 38)
- **Quote** (verbatim): "Two suggestions rest on photos seen before."
- **Problem:** The conclusion is uneven about what evidence it uses. For the first suggestion it cites ten-set evidence marked [E, P] ('on none of the ten sets'). For the second suggestion ('both models with the true camera') it cites only the 18 published runs on the seven benchmarks. [...]
- **Evidence:** PAPER_DRAFT.md line 293 (5.5 'The camera on our three later sets' [P]; N318 23.7 [12.8, 35.0], N319 37.5 [27.8, 46.5]; [...]
- **Proposed minimal fix (in words, for the main lead):** In the conclusion and in the recommendation of 5.5, add the [P] observation: on the three later sets the true camera made MoGe-2 much worse on RELLIS-3D, for an unknown reason, which put both Uni models ahead. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 35. [minor] The conclusion's averaging advice rests on a same-line versus other-line comparison added after the results were seen ([E], description only) (F019)

- **Where:** Conclusion (line 374); source 5.3 (line 225); intervals S5 (line 518)
- **Quote** (verbatim): "another model of the same line added less over the pair's mean. [E]"
- **Problem:** The conclusion gives practitioners a rule: look for a second model whose errors differ, not one of the same line. It rests on 5.8% versus 16.1%, a comparison that section 5.3 says 'was added after we had seen the results'. [...]
- **Evidence:** PAPER_DRAFT.md:20 (meaning of [E]), 93 ('settles nothing'), 225 ('this comparison was added after we had seen the results'), 374, 455 (S1 'We draw no conclusion'), 518 (photos as places for 'Table 3 [...]
- **Proposed minimal fix (in words, for the main lead):** In the conclusion (and at line 225), mark the same-line comparison as post hoc and descriptive. Say that its intervals treat photos as places and that the pairs share models. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 36. [minor] HAMMER's unexplained true-camera bias is not treated as a doubtful set, although key verdicts hang on it (F030)

- **Where:** 5.5, line 297 (also lines 292, 299; section 6 lines 351-353; S5 line 522; S8 line 651; abstract line 16)
- **Quote** (verbatim): "a set with seven places where all runs with the true camera come out too far and we do not know why"
- **Problem:** All 23 true-camera runs come out too far on HAMMER: the mean signed error is at least +.104, and +.242 for the middle run. HAMMER's focal length checks out, and its depth was not measured by a sensor but assembled from scans placed by a robot arm and by hand. [...]
- **Evidence:** PAPER_DRAFT.md l.16, 235, 245, 292, 297, 299, 351, 374, 522, 651; [...]
- **Proposed minimal fix (in words, for the main lead):** Add a HAMMER item to section 6, parallel to DIODE's: an unexplained true-camera bias, depth assembled rather than measured, and 7 places. Print the true-camera results of Table 5 and Table S7 without HAMMER beside the main values. [...]
- **Verification:** text weakened (minor); records weakened (minor).
- **Queue and later records:** partial (EDITS.md, draft-11 list: HAMMER passages to be revised by X28 result; no section 6 doubtful-set item planned.)

### 37. [minor] The true-camera column (−15.3%, 'none with the true camera') was found after looking at many cuts, and this is not flagged where it is used (F018)

- **Where:** Abstract (line 16); contribution 1 (line 38); 5.5 'The camera' (line 292) and Table 5 (lines 273-285); only section 1 (line 49) mentions it
- **Quote** (verbatim): "and raises it by 15.3% [11.7, 19.7] with the true one"
- **Problem:** The 15.3% harm in the abstract and the verdict 'none does with the true camera' come from X7.CAMERA. That analysis was not registered, and the ledger itself calls it a 'recount of a finding made after many cuts'. Its author wrote that the true-camera column was found 'after looking at many cuts'. [...]
- **Evidence:** EXPERIMENT_LEDGER.jsonl:24 (X7.CAMERA, 'registered': False, marks 'none: recount of a finding made after many cuts'); context/driver/X7_ideas.md:11-12 ('lens repair', 'vanish'), :48 ('I found the [...]
- **Proposed minimal fix (in words, for the main lead):** Wherever the 15.3% and the true-camera 'none' appear (abstract, contribution 1, 5.5 and the Table 5 notes), say that this comparison was not specified in advance and was chosen after many looks at the exposed sets. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 38. [minor] 'One reason came back' turns a post hoc reading, partly built into the measurement, into a recurring finding that the body never states (F022)

- **Where:** Section 1, 'How we came to this question', line 49 (compare section 5.6, lines 314, 323 and 343)
- **Quote** (verbatim): "One reason came back: part of the error that is left is shared between models, between views"
- **Problem:** The introduction gives a causal explanation for why 74 ideas failed: error shared between models, between views, and with objects of known size measured with a depth model's own output. No test was designed to show this; it is a reading made after the fact. [...]
- **Evidence:** PAPER_DRAFT.md l.49 against l.314 (Table 6, views: 'No steady help'; [...]
- **Proposed minimal fix (in words, for the main lead):** Present this as a post hoc reading (a hypothesis), not a reason that 'came back', and limit it to the sources and sets actually tried. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 39. [minor] Open question 1 understates what [1] already reports, and contradicts 'already known' in 5.3 (F049)

- **Where:** Section 1, first open question, line 30; section 2 'We add', line 55; 5.3, line 245
- **Quote** (verbatim): "beyond the eight laboratory sequences studied in [1]"
- **Problem:** The first open question implies that [1] studied the amount and sign of size error only on eight staged sequences. By the project's records, [1] also gives three more things. [...]
- **Evidence:** research_autonomy/reports/draft_check/front.md line 32 (item 12, Tables H.1-H.7; [...]
- **Proposed minimal fix (in words, for the main lead):** Reword the first open question so that it credits what [1] gives: signed biases per set on the seven benchmarks, offsets per set, failures that co-occur within scenes with the true camera, and the split on eight sequences. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 40. [minor] The introduction cites a post hoc [P] subgroup as a 'hint' without its mark (F033)

- **Where:** Section 1, after the contributions (line 45); source 5.3 'Sets that no list names' (line 247)
- **Quote** (verbatim): "Section 5.3 has only a hint, from the three data sets of contribution 2."
- **Problem:** The 'hint' is the place part on ZEDD, RELLIS-3D and FIORD. It is clear on one set and open on two, and was examined after these photos had been scored. Section 5.3 marks it [P] and says it does not replace the test. [...]
- **Evidence:** PAPER_DRAFT.md:247 ('clear on one set and open on two. We looked at this after these photos had been scored ... [P]'), :20 (definition of [P]: 'description only'), :45.
- **Proposed minimal fix (in words, for the main lead):** Add the [P] mark in section 1. Say that the result holds on one of three sets, was examined after scoring, and is description only, or drop the sentence.
- **Verification:** text refuted (minor); records weakened (minor); tiebreak weakened (minor).

### 41. [minor] A share we computed from [1]'s table without DIODE carries no mark and reads as [1]'s own finding (F066)

- **Where:** Section 1, line 26 (same pattern in section 2, line 55)
- **Quote** (verbatim): "without DIODE, a set whose depth is in question (section 6), it is 80.3%"
- **Problem:** The Marks box keeps 'no mark' for method, reasoning or other authors' findings. The 80.3% does not appear in [1]. We worked it out from [1]'s Table F.1 after removing DIODE on our own judgement, using results on public benchmarks, so by the box it is [E]. [...]
- **Evidence:** NUMBERS.md line 595 (N431: 'worked out from Table F.1 of the paper', code/x12/e28_without_diode_2.out.txt); NUMBERS.md lines 593-594 (N429, N430, 'worked out from Table 5 / Appendix G'); [...]
- **Proposed minimal fix (in words, for the main lead):** Mark the shares without DIODE [E], or say plainly that they are our own count from [1]'s tables, with DIODE removed by us.
- **Verification:** text weakened (minor); records weakened (minor).

### 42. [minor] The plan and older endings are said to be published with the paper, but whether to publish them is still an open owner decision (F094)

- **Where:** Section 4.1, line 137. Section 5.2, line 182. S4, line 510. Appendix A, line 662, flags the problem itself.
- **Quote** (verbatim): "The full plan is published with this paper."
- **Problem:** Three places state as fact that the plan and the texts written for every outcome are published with the paper. The paper leans on this for the account of the unrun test ('there is no result for or against') and for its claim that endings were fixed before any outcome. [...]
- **Evidence:** PAPER_DRAFT line 662 (Appendix A: 'SAID IN THE PAPER, NOT YET TRUE OR ABLE TO CHANGE: "published with this paper" and "published with the plan" (4.1, 5.2, S4): plan and endings must be published, which needs the owner's yes'). [...]
- **Proposed minimal fix (in words, for the main lead):** Make the three sentences conditional on the owner's decision, or replace them with a neutral statement of availability. Until that decision is made, do not rest the S4 argument about pre-written endings on publication.
- **Verification:** text weakened (minor); records weakened (minor).

### 43. [minor] The half-cell map-reader fault is described as a shared offset in 'some' tests, but its own check found that it reverses comparisons, it touches most first-row tests, and the affected rejections still count without being scored again (F074)

- **Where:** Section 5.6, paragraph after Table 6, line 323. Bears on Table 6 row 1 (line 312), section 1 'How we came to this question' (line 49), and the departures list in S4 (lines 503-514), which does not mention it.
- **Quote** (verbatim): "so that every model looks .014 to .016 too far on Argoverse 2 and about .005 on ETH3D. These tests were not scored again."
- **Problem:** The sentence presents the fault as a common offset that every model shares, and 'some' of the 33 tests plus ln offsets of .014 to .016 and .005 make it look minor. A reader will take it as harmless for tests that compare models. The check of the fault found the opposite. [...]
- **Evidence:** research_autonomy/experiments/R3_explore/relief/CHECK.md line 9 (Problems, item 2: 'the ceiling against the ensemble on Argoverse is -4%, not -85% ... [...]
- **Proposed minimal fix (in words, for the main lead):** In 5.6, say that the fault changes comparisons between models, not only their level, and give the measured instance from the check (-85% against -4% on Argoverse 2; ceiling 19.9% against 29.0%). [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 44. [minor] The trained network's failure is checked by leaving out KITTI (which hurts it) but not HAMMER (which would let it pass) (F058)

- **Where:** Section 5.4, line 265; S5 'One benchmark left out', line 522; abstract, line 16
- **Quote** (verbatim): "and without KITTI the gain is 3.4% [−.9, 7.4]"
- **Problem:** Section 5.4 prints a reading with one set left out that counts against the network: without KITTI it falls behind the constant. It leaves out the reading from the same records that counts for it: without HAMMER the network beats MoGe-2 plus either constant with an interval above 0. [...]
- **Evidence:** research_autonomy/reports/figures/c1_sets.json, other_readings > 'without HAMMER': over_constant 7.14 [1.32, 12.29], over_refitted_constant 6.73 [.73, 12.08]; [...]
- **Proposed minimal fix (in words, for the main lead):** In 5.4, next to the reading without KITTI, give the reading without HAMMER over both constants. Add the trained network to S5's 'One benchmark left out'. Describe its standing against the constant as hanging on single sets, as Table 5's leads are described. [...]
- **Verification:** text weakened (minor); records weakened (major).

### 45. [minor] The loader's centring with the true camera is presented as the authors' inference, though [1] and the MoGe paper state it; prior work showing that feeding changes metric scale and model order is not cited (F040)

- **Where:** Abstract, line 16; contribution 1, line 38; 3.2, line 99; 5.5, lines 296-304; [...]
- **Quote** (verbatim): "As far as we can tell, even "unknown camera" photos were cropped with the true one"
- **Problem:** The abstract, contribution 1, 3.2 and S8 present the preparation of 'unknown camera' photos with the true camera as the authors' inference from matching numbers ('as far as we can tell'; S8: 'We did not read the code of [1]', 'most likely'). [...]
- **Evidence:** research_autonomy/context/online/ANSWERS.md lines 268-300 (Q-X29; uncommitted modification, filed after 8089f15), especially lines 276-279 and 283 (arXiv 2610.27199; [...]
- **Proposed minimal fix (in words, for the main lead):** Where the loader is described (3.2 and S8), cite [1] p. 17/19, its remark that MoGe-type models assume a centred axis, and the MoGe paper. Drop the 'as far as we can tell' hedge for the runs that [1] says went through its loader. [...]
- **Verification:** text weakened (minor); records weakened (minor).
- **Queue and later records:** partial (EDITS.md, draft-11 list: Loader attribution and S8 code-reading update queued; page citations and related-work passage not.)

### 46. [minor] Related work leaves out published evidence that leads survive the true camera and that the camera does not help every model (F047)

- **Where:** Section 2, 'Failures of metric depth models', line 55; 5.5 'The camera', line 292; 'We suggest', line 304; conclusion, line 374; abstract, line 16
- **Quote** (verbatim): "Several leads over MoGe-2 in their tables shrink or turn when the true camera is given."
- **Problem:** Section 2 cites only the published evidence where leads shrink. The project's own ruling listed contrary published evidence and asked for the sentence 'On other sets some leads stay'. [...]
- **Evidence:** research_autonomy/experiments/X6_claim1/CLAIM2_RULING.md line 254 (MetricAnything Tables 5 and 6; which of its two models is not recorded), line 255 (Depth Pro 2 H+ delta1 and failures, [1] K.1/K.3; [...]
- **Proposed minimal fix (in words, for the main lead):** In section 2, next to the sentence on [1]'s tables, add the recorded counter-evidence: leads that persist with the camera in MetricAnything's own tables, in Depth Pro 2's 11-set table and on MetricScenes, and published cases where a given camera hurts a model. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 47. [minor] Known averaging of depth models is not cited, and the novelty search for the averages is unfinished (F048)

- **Where:** Section 2, last paragraph, line 63 (also 'We add ... what averaging brings', line 55; contribution 2, line 39); open item in Appendix A, line 666
- **Quote** (verbatim): "In a limited search we found no work that averages several metric depth models and measures the size error they share."
- **Problem:** The sentence is true only because it joins two conditions. The related-work check found earlier averaging of depth models: teams in the RoboDepth 2023 challenge combined depth models, one with equal weights. [...]
- **Evidence:** research_autonomy/reports/draft_check/related.md line 27 (item 17: RoboDepth, arXiv 2307.15061, equal-weight combination), line 30 (recommended clause), line 51. research_autonomy/context/driver/X6_ideas.md line 62 ('That is two searches'). [...]
- **Proposed minimal fix (in words, for the main lead):** Cite the recorded earlier averaging of depth models and say that averaging depth predictions is known; the paper adds only the measurement of the shared signed size error and of what it costs. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 48. [minor] Table 4's DDAD and KITTI place parts include a line member trained on that set; 5.3 does not say so (F017)

- **Where:** Section 5.3, line 255. Related: Table 4 rows DDAD (line 234) and KITTI (line 242), 'Sets that no list names' (line 247), conclusion (line 368), abstract 'five of seven benchmarks' (line 16).
- **Quote** (verbatim): "On DDAD [E] c_place falls from .49 to .29"
- **Problem:** The MoGe line's error is the mean of MoGe-2 and MetricAnything, and MetricAnything lists DDAD as training data. The overlap record says the ensemble's error on DDAD 'is not a held-out error, and on KITTI it is doubtful'. [...]
- **Evidence:** research_autonomy/code/train_overlap.md lines 8-9, 34, 37, 52. PAPER_DRAFT.md lines 16, 141, 234, 242, 247, 255, 368. N321 to N330 (Table 4), N460.
- **Proposed minimal fix (in words, for the main lead):** Mark the DDAD row of Table 4 (MetricAnything trained on DDAD; Argoverse 2 cities shared) and the KITTI row (Virtual KITTI). Say once in 5.3 that on these two sets the MoGe line is not a held-out line. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 49. [minor] The comparator 'named in advance' for the only [F] test was picked on a set it was trained on (F016)

- **Where:** Section 5.1, lines 152-154. Related: contribution 2 (line 39), section 6 'Table 1 rests on few places' (line 356), conclusion (line 372).
- **Quote** (verbatim): "and MetricAnything as the comparison, and scored both once on three data sets that were new to us"
- **Problem:** MetricAnything entered the average as the MoGe-family checkpoint with the lowest unknown-camera error on the seven benchmarks. It was also the named comparator because it was the best single model there. The records show that this standing depends on DDAD, one of its training sets. [...]
- **Evidence:** PAPER_DRAFT.md lines 39, 152, 154, 171, 356, 372. research_autonomy/experiments/R1/r10_dimed.json, 'lodo/<set>/best': metricanything_pointmap for NYUv2, KITTI, ETH3D, iBims-1, DIODE, HAMMER; [...]
- **Proposed minimal fix (in words, for the main lead):** In 5.1, next to 'MetricAnything for six sets, FoundationGeo for DDAD', and in section 6, say that MetricAnything was chosen as member and as comparator partly because of DDAD, a set it was trained on, and that FoundationGeo would have been chosen without DDAD. [...]
- **Verification:** text refuted (minor); records weakened (minor); tiebreak weakened (minor).

### 50. [minor] The exposure list for the benchmarks and the three later sets is incomplete (F032)

- **Where:** Section 4.2, lines 141-142. Related: section 3.2 (line 95), S2 (line 463), 5.5 ETH3D dependence (line 298).
- **Quote** (verbatim): "Model builders may have chosen their models on them, and MetricAnything lists as training data DDAD and also Virtual KITTI"
- **Problem:** For the seven benchmarks, the paper names only MetricAnything's DDAD and Virtual KITTI. The overlap record holds three more relevant items. [...]
- **Evidence:** research_autonomy/code/train_overlap.md lines 27, 44, 46, 52. reasonedIdeas/other_directions_checks/truth_bound/verification/review_findings.json, ZEDD finding, point (4). [...]
- **Proposed minimal fix (in words, for the main lead):** Expand the 4.2 note into a short list, each item tagged 'listed', 'not verified' or 'dates do not exclude': DINOv2 seeded with NYUv2 and KITTI; UniDepthV2's config naming ETH3D; Argoverse 2 sharing DDAD's cities; [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 51. [minor] The constant 'fitted elsewhere' comes mostly from MoGe-2's own training families, and MoGe-2 is left out of the overlap note (F031)

- **Where:** Section 5.4, line 261. Related: section 4.2 'Two more sets' (line 143), section 5.4 condition 1 and slope (lines 263 and 499), Table S1 (line 473).
- **Quote** (verbatim): "It comes from 165 places outside the seven benchmarks"
- **Problem:** 'Outside the seven benchmarks' holds only at the level of whole data sets. The constant is fitted on the 165 stopping places, with each family weighted equally. [...]
- **Evidence:** research_autonomy/reports/c1_training_data.csv (sites_stop: ARKitScenes 27, Argoverse 2 24, CARLA 1, Hypersim 13, PanoInfinigen 50, TartanAir V2 3, MetricScenes 47). [...]
- **Proposed minimal fix (in words, for the main lead):** Add one sentence in 5.4: the 165 places come mostly from families that MoGe-2 (and the other models) trained on, including MegaDepth photos, and some share cities with DDAD (not verified at place level). [...]
- **Verification:** text refuted (minor); records weakened (minor); tiebreak weakened (minor).

### 52. [minor] The constant .0407 was fitted on MoGe-2 errors at a reduced setting and applied to runs at the normal setting; only S3 says so, and the matched value is .0469 (F064)

- **Where:** 5.4, definition of the constant, line 261; Table 5 row 1 (line 277); abstract 'one constant fitted elsewhere' (line 16); S3 line 478; S8 line 647
- **Quote** (verbatim): "We fitted one number, .0407 in ln units, which moves every prediction of MoGe-2 about 4% farther."
- **Problem:** Section 5.4 introduces .0407 as fitted on 165 places outside the benchmarks. Table 5, 5.5, Table S7, the abstract's 7.9% and 15.3%, and the conclusion all apply it to the published MoGe-2 runs at the normal setting. [...]
- **Evidence:** PAPER_DRAFT.md lines 261 (no mention of the setting), 277, 478 ('The first was fitted on errors of MoGe-2 that had been stored at a reduced setting'), 647 (harm grows with the size of the constant); [...]
- **Proposed minimal fix (in words, for the main lead):** In 5.4, where .0407 is introduced, say that it was fitted on MoGe-2 errors at a reduced setting and that the value at the normal setting is .0469. Say which value Table 5 uses. [...]
- **Verification:** text weakened (minor); records stands (minor).

### 53. [minor] The evidence for how the other 14 published runs were fed covers only the five models already checked, not the largest Depth Pro 2 (F043)

- **Where:** S8, 'Were the published runs fed like this?', line 590; relied on by 3.2 (line 99) and 5.5 'How the photos are fed' (line 296)
- **Quote** (verbatim): "For the 14 other runs of section 5.5 it is likely: on TUM-Ref"
- **Problem:** The body says twice that the photos of the other Table 5 runs were cut 'as far as we can tell (S8)'. The evidence S8 gives after the colon is that our TUM-Ref runs reproduced the published errors of 'all five models of section 3.2'. [...]
- **Evidence:** research_autonomy/experiments/R2/parity.json: keys are foundationgeo, metricanything_pointmap, moge2, moge2_normal, unidepth_v2, unik3d (U/K) only. research_autonomy/experiments/X22_table5_uncut/SPEC.md line 41: '14 of the 18 runs were not run, Depth Pro 2 among them'. [...]
- **Proposed minimal fix (in words, for the main lead):** In S8, replace the TUM-Ref sentence as support for the 14 runs with the actual basis (for example what [1] says about its pipeline), or say there is none. [...]
- **Verification:** text weakened (minor); records weakened (minor).
- **Queue and later records:** partial (EDITS.md, draft-11 list: Replaces S8 'did not read [1]'s code' with survey E2; may supply the feeding basis.)

### 54. [minor] Benchmark 'averages of models' are means of per-photo signed errors, not averaged depth maps; only S8 says so, and only for itself (F044)

- **Where:** S8, 'The place part is there on whole photos too', line 649; body 5.1 line 152 (beside line 154); S2 line 463; S5 line 522; S6 line 536
- **Quote** (verbatim): "An average is here the mean of the signed errors, which is close to the error of the averaged map but not the same."
- **Problem:** S8 limits this qualifier to 'here', which implies that the paper's other averages are averaged predictions. But every benchmark average built from the published per-photo results is computed the same way, as the mean of the models' per-photo errors e. [...]
- **Evidence:** research_autonomy/experiments/R1/r10_dimed.py line 118: P['equal5'] = E[:, ...].mean(1), with E the per-photo errors read from the published metric_scale (lines 44, 85); [...]
- **Proposed minimal fix (in words, for the main lead):** Say once in the body, in 3.1 or at the start of 5.1, that every average over the published runs is the mean of per-photo signed errors, not the error of an averaged depth map, and that the [F] test of Table 1 averaged maps. Remove 'here' from S8. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 55. [minor] 5.1 motivates the [F] test with a different average; the tested average's own benchmark result and how its members were picked are missing (F086)

- **Where:** Section 5.1, lines 152-154 (compare S4 line 507 and S8 line 649)
- **Quote** (verbatim): "We then fixed an average of four models (MetricAnything, FoundationGeo-1.1, UniDepthV2-L, UniK3D-L; equal weights on log depth)"
- **Problem:** The benchmark paragraph reports a five-model average containing MoGe-2 and Depth Pro 2 L: 22.7% over the chosen models and 15.6% over MetricAnything. It then switches to a different four-model average for the only fresh test, without saying why or what that average scored on the same benchmarks. [...]
- **Evidence:** PAPER_DRAFT.md lines 152-154, line 507 (S4: four models and the 8% fixed after the benchmarks were scored), line 649 (S8: 'The average of the four models of Table 1 gains ... 11.5% [4.7, 17.5] on the [...]
- **Proposed minimal fix (in words, for the main lead):** In 5.1, give the tested four-model average's own benchmark result and the rule that picked its members, or point to S8. Say plainly that the five-model numbers describe a different average.
- **Verification:** text stands (minor); records weakened (minor).

### 56. [minor] 5.1's comparison of cut and uncut photos on TUM-Ref is one room, compared afterwards, with changed masks; the seven-benchmark comparison in S8 is not cited (F063)

- **Where:** Section 5.1, 'How these photos were cut', line 169 (compare S8 lines 578, 592, 645, 649)
- **Quote** (verbatim): "On the 215 photos of TUM-Ref, where we have both, the average gains 29.4% on uncut and 25.2% on cut photos (S8). [E, P]"
- **Problem:** Just after saying that the [F] gain is shown for prepared photos only, 5.1 offers TUM-Ref's 29.4% (uncut) against 25.2% (cut) as the comparison of the four-model average on uncut and cut photos, and 'where we have both' says it is the only one. [...]
- **Evidence:** PAPER_DRAFT.md line 169; line 578 (S8 comparisons made 'on 24 December 2026, when all results were known'); line 592 (S8: 'This is one room, so we give no interval. [E]'; for the three models outside [...]
- **Proposed minimal fix (in words, for the main lead):** In 5.1, cite the seven-benchmark comparison of the four-model average from S8 with its intervals, marked [E], and name MetricAnything as the comparator. Keep TUM-Ref, if at all, with 'one room, no interval, masks also changed, compared afterwards'. [...]
- **Verification:** text weakened (minor); records stands (minor).

### 57. [minor] 5.1 gives the whole-drive interval only for the member comparison that loses its significance (F080)

- **Where:** Section 5.1, line 173. Front matter: abstract line 16, contribution 2 line 39.
- **Quote** (verbatim): "with whole drives redrawn, the second interval becomes [−8.0, 68.3]"
- **Problem:** 5.1 says the 20 RELLIS-3D blocks come from only 5 drives, then redraws whole drives for just one of the two member comparisons: FoundationGeo-1.1, where the interval then crosses 0. The same program output shows that the loss to UniK3D-L survives whole-drive redraws (gain −23.5% [−52.3, −1.8]). [...]
- **Evidence:** code/paper_numbers_2.out.txt line 103: 'the same with the five drives redrawn instead of the 20 blocks, exact: over UniK3D-L -23.5 [-52.3, -1.8]; over FoundationGeo-1.1 -27.9 [-68.3, 8.0]'. [...]
- **Proposed minimal fix (in words, for the main lead):** In 5.1, give the whole-drive interval for both member comparisons and file the UniK3D-L one in NUMBERS.md. State that on RELLIS-3D the average is clearly worse than UniK3D-L even with drives as units. Consider adding that clause to contribution 2.
- **Verification:** text weakened (minor); records weakened (minor).

### 58. [minor] Table 3 and the pair comparisons count single photos as places without saying so, yet draw firm conclusions (F011)

- **Where:** 5.3, Table 3 (lines 212-221) and line 225; also 5.1 (line 152). The caveat appears only in S5 (line 518).
- **Quote** (verbatim): "The fourth line still helps, and we see no end of the gain there."
- **Problem:** S5 says that Table 3, and the two sentences on pairs under it, count every NYUv2, DDAD and iBims-1 photo as its own place, and that these intervals are 'probably too narrow'. Neither Table 3's caption nor those sentences say so; 3.1 refers only to 'a few comparisons'. [...]
- **Evidence:** PAPER_DRAFT.md:79, 152, 212-221, 225, 518 ('Every photo of NYUv2 and DDAD does so ... in Table 3 and the two sentences on pairs under it ... [...]
- **Proposed minimal fix (in words, for the main lead):** Say in Table 3's caption, and in 5.1, that NYUv2, DDAD and iBims-1 photos are the units there and that the intervals are probably too narrow. Either recount with places, as for Table 4, or give point values only. [...]
- **Verification:** text weakened (minor); records weakened (minor).
- **Queue and later records:** partial (EDITS.md, draft-11 list: Only DDAD: 23 drives for verdicts resting on it; Table 3 captions and NYUv2/iBims-1 not.)

### 59. [minor] The averaging gains in Table 3 and for pairs are measured against the members' mean, so they can never be negative; the registered better-member test is not reported (F076)

- **Where:** Section 5.3, Table 3 (lines 212-221) and line 225. The definition of gain is in section 3.1, line 79.
- **Quote** (verbatim): "Averaging two models of the same line gains 5.8% [4.9, 7.0] over their mean"
- **Problem:** Averages of models are means of per-photo signed errors (S8). For any set of k errors, |mean of k| ≤ the average of the |means of k−1| left after dropping one (triangle inequality). [...]
- **Evidence:** PAPER_DRAFT.md line 79 (gain against a named model), lines 212-225, line 649 ('An average is here the mean of the signed errors'). experiments/X6_claim1/LINES_RESULT.md, Tables: line averages, means [...]
- **Proposed minimal fix (in words, for the main lead):** Under Table 3 and at line 225, say that these figures are measured against the mean of the averaged lines or members and are non-negative by construction, i.e. a measure of cancellation like the cut in 3.3. Do not call them gain in the 3.1 sense. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 60. [minor] Table 3 leaves the best single model out of its maker's line, and omits that four lines are not shown to beat it (F062)

- **Where:** Section 5.3, Table 3 caption, line 221; line definition in 3.2, line 83; text under Table 3, line 225
- **Quote** (verbatim): "the largest Depth Pro 2, which is not in these lines, .108 alone, about as much as three averaged lines"
- **Problem:** Section 3.2 defines a line as models that share 'the weights of a depth model or a maker'. By that rule Apple's largest Depth Pro 2 belongs to Table 3's Depth Pro line, but the line uses Depth Pro and a smaller Depth Pro 2. This makes single lines weaker and the gains from adding lines larger. [...]
- **Evidence:** experiments/X6_claim1/LINES_SPEC.md lines 6-11 (lines defined by weights, start or maker; Depth Pro line = depth_pro, depthpro2, metricanything_depthmap); [...]
- **Proposed minimal fix (in words, for the main lead):** Either put the largest Depth Pro 2 into the Depth Pro line, as 3.2's definition requires, or say in the caption why it is left out. Print beside Table 3 that four averaged lines are not shown to beat it (6.5% [−4.1, 15.7]).
- **Verification:** text weakened (minor); records weakened (minor).

### 61. [minor] Table 3 uses a line table changed after the numbers were seen; the table fixed first, which its spec said stays the main one, is relabelled 'our first count'; S4 omits this departure (F045)

- **Where:** 5.3 Table 3 caption (line 221) and line 225; S1 first paragraph (line 453); S4 (lines 503 to 514); 3.2 line 93
- **Quote** (verbatim): "Our first count, with FoundationGeo in the MoGe line, is in S1."
- **Problem:** The lines analysis was fixed in a spec before any number was computed. The spec put FoundationGeo in the MoGe line and said that if a source placed a model elsewhere, both results would be given and 'the table above stays the main one'. [...]
- **Evidence:** research_autonomy/experiments/X6_claim1/LINES_SPEC.md line 2 ('before any number of this analysis was computed'), line 6 (definition includes 'a training start'), table lines 7 to 13 (foundationgeo in MoGe), line 15 ('the table above stays the main one'). [...]
- **Proposed minimal fix (in words, for the main lead):** In the Table 3 caption and in S1, call the S1 table the line table fixed before any number was computed, and say that FoundationGeo was moved and the line definition narrowed after the numbers were seen. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 62. [minor] 'This is no general rule' infers absence from wide intervals on four small sets (F054)

- **Where:** Section 5.3, paragraph after Table 4, line 245 (data in Table 4, lines 235-241)
- **Quote** (verbatim): "This is no general rule: on four sets, DIODE, ETH3D [E], RELLIS-3D and FIORD [P], the interval of the place part includes 0, and on HAMMER [E] it starts at .04."
- **Problem:** The sentence asserts that co-movement is not general because four sets do not show it. Those sets have 20 scans from 6 scenes, 10 places, 20 blocks from 5 drives, and 4 places. All their point values are positive (.14, .20, .35, .41). [...]
- **Evidence:** PAPER_DRAFT.md:245; Table 4 :233-242 (DIODE .14 [−.20, .46], ETH3D .20 [−.51, .67], RELLIS-3D .35 [−.15, .84], FIORD .41 [−.85, .98], HAMMER .77 [.04, .94]; others .49 to .77). [...]
- **Proposed minimal fix (in words, for the main lead):** Reword: on these four small sets the place part is not shown, and their intervals are too wide to tell. Drop HAMMER from the list, or describe it as shown.
- **Verification:** text weakened (minor); records weakened (minor).

### 63. [minor] The truth-scatter limit and the † marks assume a truth error unrelated to the models' own errors, and the paper does not argue this (F077)

- **Where:** Section 5.3, 'What a wrong truth could explain', line 249. Also Table 4 caption (line 229) and section 3.4 (line 123).
- **Quote** (verbatim): "There is a limit: such an error is part of the scatter of both lines, so it cannot be larger than the scatter of the steadier line."
- **Problem:** Both the limit and the column 'Truth scatter that alone gives c_place' hold only if the truth error t is uncorrelated with each line's own error m. With measured a = m − t, var(a) = var(m) + var(t) − 2cov(m, t), and cov(a, b) changes by −cov(m_a, t) − cov(m_b, t). [...]
- **Evidence:** PAPER_DRAFT.md line 123 ('has nothing to do with the models'), line 229 (†), lines 249 and 251 (limits on iBims-1, KITTI, FIORD), line 185 ('Near things were off most'), line 253 (a 6-pixel misfit [...]
- **Proposed minimal fix (in words, for the main lead):** At line 249 and in the Table 4 caption, say that the limit, the needed-scatter column and † assume a truth error unrelated to the models' own errors. [...]
- **Verification:** text refuted (minor); records weakened (minor); tiebreak weakened (minor).
- **Queue and later records:** none; affected by a later decision (D169; EDITS.md, draft-11 list: Stronger: LS2 leaves much shared error possibly from measured depth; only 5.3/Limits caveat queued.)

### 64. [minor] The account of the published doubts on DDAD leaves out the makers' statements on recalibration between scenes and on inaccurate poses (F056)

- **Where:** 5.3 'What a wrong truth could explain', line 251; section 6, measured-depth limit, line 352; related: 5.3 'A check made afterwards', line 253, and Table S4 DDAD row, line 558
- **Quote** (verbatim): "authors from the group that made DDAD suspect, without a measurement, slightly wrong camera places [60]"
- **Problem:** For DDAD the paper says that only a laser precision is published, and that the one doubt is [60]'s unmeasured suspicion. Section 6 says that the published figures 'do not settle it'. X20 is an approved check of DDAD's laser against depth from the car's motion, and it has not run yet. [...]
- **Evidence:** research_autonomy/experiments/X20_ddad_second_truth/STEP0.md lines 5 and 7; SPEC.md, sections 'Terms' and '1. Question' (S = .034; 'X14 could not judge DDAD; TB1 stayed open there'); [...]
- **Proposed minimal fix (in words, for the main lead):** In 5.3 and section 6, add the makers' statements on recalibration between scenes and on inaccurate poses to the published doubts on DDAD. Say that they make a misfit from place to place plausible, of the size that S7 says would give the whole place part. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 65. [minor] Section 6 seems to say MetricAnything's whole-photo lead hangs on one set; the body says it holds without any one set (F034)

- **Where:** Section 6, 'Unknown camera' limit, line 353 (compare S8, line 647; D155)
- **Quote** (verbatim): "one of the three leads that we ran again is shown, which hangs on one set too"
- **Problem:** Read naturally, 'which hangs on one set too' attaches to the lead that is shown, MetricAnything's. The body says the opposite: 'Over plain MoGe-2, MetricAnything stays ahead whichever set is left out (at least 9.4% [3.6, 15.2])'. [...]
- **Evidence:** PAPER_DRAFT.md line 353; line 647 (S8, MetricAnything stays ahead whichever set is left out); line 298. research_autonomy/DECISIONS.md line 214 (D155: 'what stands without any one set is MetricAnything's lead over plain MoGe-2'). [...]
- **Proposed minimal fix (in words, for the main lead):** Reword section 6 so that the count of one in three hangs on ETH3D, and MetricAnything's own lead over plain MoGe-2 is described as robust to leaving out any one set.
- **Verification:** text stands (minor); records stands (minor).

### 66. [minor] Section 6 says averages that hold locked ETH3D photos were not used; S4 says the shares quoted from [1] hold them (F087)

- **Where:** Section 6, 'Departures from our own rules', line 359; compare S4 'Locked photos', line 505
- **Quote** (verbatim): "We did not use them, and as far as our records show no locked photo was opened for this paper."
- **Problem:** Section 6 says that averages holding photos of locked ETH3D scenes were seen but not used. S4 ends: 'The shares that we quote from [1] in sections 1 and 2 include these photos too.' Those shares are averages that hold the locked photos, and the paper uses them in its introduction and related work. [...]
- **Evidence:** Paper line 505 (S4, last sentences); research_autonomy/reports/draft_check/review_claims.md line 62 (D104 asks that quoted averages containing the locked scenes be marked; [1]'s ETH3D holds all 454 photos, N288); [...]
- **Proposed minimal fix (in words, for the main lead):** In section 6, replace the blanket 'We did not use them' with what S4 says: none of our own averages that hold these photos is used, but the shares quoted from [1] in sections 1 and 2 include them.
- **Verification:** text weakened (minor); records refuted (minor); tiebreak weakened (minor).

### 67. [minor] Lists of sources of shared error are incomplete (no shared photo preparation; 3.2 also omits a wrong measured depth), and section 6 calls two model-side factors 'causes', against 'We claim no cause' (F021)

- **Where:** Section 3.2, line 95; section 1, line 28; section 6, bullet 'Two lines are two lines', line 350
- **Quote** (verbatim): "It may come from the photo, the shared training data or the shared encoders."
- **Problem:** Every model on the ten sets of Table 4 got photos prepared by the same loader, which turns and crops them with the true camera. That shared preparation is a common factor that can move all models' errors together, and S8 shows that it does. [...]
- **Evidence:** PAPER_DRAFT.md l.28; l.47 ('We claim no cause for the shared error, and we cannot tell information that is missing from the photo from information that both lines misread alike'); l.95; l.99 (the [...]
- **Proposed minimal fix (in words, for the main lead):** In section 6, call these candidate sources, not causes. [...]
- **Verification:** text weakened (minor); records weakened (minor).
- **Queue and later records:** none; affected by a later decision (D169; EDITS.md, draft-11 list: LS2 sizes the measured-depth candidate (up to .70-.90 on NYUv2); strengthens listing it.)

### 68. [minor] The 'likely reason' given for the painted ruler is not the one its own record finds (F023)

- **Where:** Section 5.6, paragraph after Table 7, line 343
- **Quote** (verbatim): "A likely reason for the painted ruler is that a ruler inside the photo is measured with the depth model's own geometry."
- **Problem:** The paper offers the depth model's own geometry as the likely reason the painted ruler failed. The source record says otherwise. For the painted person or door, three independent checkers found that the drawn objects' size error was .24 in log units even with the true depth and true focal length. [...]
- **Evidence:** experiments/R4_final/B_sources/RESULT.md l.7 (painted figures: 1.39 / .63), l.16 (drawn objects .24 off even with true depth and focal; correction against ensemble error −.12), l.18 (real objects: [...]
- **Proposed minimal fix (in words, for the main lead):** For the painted ruler, report the record's diagnosis: the drawn objects are off by .24 even with true depth and focal length, and the correction did not oppose the ensemble's error. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 69. [minor] Table 6 answers the narrow-lens question 'No', though a crop effect was found and the test used a stand-in (F053)

- **Where:** Section 5.6, Table 6 row 'Do narrow lenses explain the errors with known camera?', line 317
- **Quote** (verbatim): "Do narrow lenses explain the errors with known camera? | No: 0 of 5 models, also without DIODE"
- **Problem:** The flat 'No' turns an effect that was measured through a stand-in and fell below the bar into evidence of absence. The record found that cropping to half the view angle, with the true focal length given, pushed depth farther in four of five models. [...]
- **Evidence:** PAPER_DRAFT.md:317, :302, :611. research_autonomy/experiments/R4_final/A_lens/RESULT.md:1-15 ('Cropping does push depth farther in four models, but by .04 to .08, below the bar'). [...]
- **Proposed minimal fix (in words, for the main lead):** Replace 'No' with the measured crop effect against the .10 bar. Say that the test used crops as a stand-in for a narrow lens, so it rules out only an effect of the bar's size through crops, not a lens effect.
- **Verification:** text weakened (minor); records weakened (minor).

### 70. [minor] The smaller network is called 'failed' without its record's caveat that it is no test of the idea (F070)

- **Where:** Section 5.4, line 263; Table 6 row 'Small size network, 849 training places', line 315
- **Quote** (verbatim): "After a smaller network had failed (section 5.6)"
- **Problem:** Section 5.4 says the smaller network 'had failed', and Table 6 gives only −40.1%, with no caveat. Its own record says three things. It does not show that a separate scale branch fails. The data had two camera types only, so a weak result 'does not contradict MAGE'. [...]
- **Evidence:** PAPER_DRAFT.md:263 (and 'So its result is no test of MAGE' for the larger network), :315, :323. research_autonomy/experiments/R2/D_RESULT.md:1, :34 ('It does not show that a separate scale backbone fails ... [...]
- **Proposed minimal fix (in words, for the main lead):** Call the small network's result a failure of that recipe only, with the record's caveat. Consider marking each row of Table 6 with its audit class (clean, stand-in, could not see its bar).
- **Verification:** text weakened (minor); records weakened (minor).

### 71. [minor] S5 reports the multilevel try as 'failed' and leaves out its registered UNCLEAR (F072)

- **Where:** Supplement S5, 'Two tries that say nothing about depth from photos', line 528
- **Quote** (verbatim): "Training one small image classifier in groups of its parts, to save time, failed"
- **Problem:** The verdict on the owner's actual question, coupled groups against random groups, was UNCLEAR. The record limits FAILS to 'this version on this test': one level of leaders rather than the owner's multilevel idea, with groups fixed at 512 images per step. [...]
- **Evidence:** PAPER_DRAFT.md:528. research_autonomy/experiments/X11_multilevel/RESULT.md:4 ('Coupled against random groups: UNCLEAR') and its 'What this does not say' section. power_audit/classify_out.txt: 'X11.speed unreadable'. research_autonomy/experiments/X27_x11_design_a/RESULT.md (VOID). [...]
- **Proposed minimal fix (in words, for the main lead):** Add that the comparison of coupled against random groups was unclear, and that the failure is of one version with one level of leaders.
- **Verification:** text weakened (minor); records weakened (minor).

### 72. [minor] True-camera results that are not significant are called 'small losses' (F071)

- **Where:** Section 5.5, 'The camera' bullet, line 292 (values in Table 5 lines 280, 282; Table S7 line 629)
- **Quote** (verbatim): "Four of the five leads turn into small or clear losses."
- **Problem:** For UniK3D-L, −2.4 [−18.6, 11.0], and Depth Pro 2 L, −4.3 [−16.8, 5.2], no loss is shown. Calling them losses reads point values inside wide intervals as negatives. On whole photos, UniK3D-L's true-camera point value is +8.2 [−5.2, 19.3], and without HAMMER it is ahead (17.7 [11.0, 23.8]).
- **Evidence:** PAPER_DRAFT.md:280, :282, :292, :299, :629.
- **Proposed minimal fix (in words, for the main lead):** Say that two of the four become clear losses and two are not shown either way, or add 'by point value'.
- **Verification:** text stands (minor); records weakened (minor).

### 73. [minor] 'Clearly worse on FIORD' rests on a percentile interval from four places, which cannot support a clear verdict (F083)

- **Where:** Section 5.4, line 265 ('clearly worse on FIORD', twice) and Table S3 (lines 493-494). The word 'exact' appears in the Table 4 caption, line 229.
- **Quote** (verbatim): "clearly worse on FIORD (−18.6% [−30.2, −.7])"
- **Problem:** FIORD has 4 places, and this interval comes from all 4^4 = 256 redraws (the ledger tags it '4, exact'). A percentile interval of a mean from four units is much too narrow. It treats the spread of four values as known. [...]
- **Evidence:** NUMBERS.md N265 (line 288: 'FIORD: gain (reported only) -18.6 [-30.2, -0.7]') and N355 (line 519: 'FIORD (4, exact) ... -38.5 [-76.1, -0.9]'). [...]
- **Proposed minimal fix (in words, for the main lead):** In 5.4 and S3, drop 'clearly' for FIORD and say 'worse by point value; four places'. In the Table 4 caption, explain that 'exact' means every draw was counted, and say that intervals from ten or fewer places are too narrow. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 74. [minor] 'The shape did not suffer' is marked [F], but it had no rule, no bar and no interval (F082)

- **Where:** Section 5.1, paragraph after Table 1, line 167 (the [F] mark at the end of the sentence). Marks box, line 20.
- **Quote** (verbatim): "The shape did not suffer: after rescaling to the truth, the relative depth error of the average was lower on all three sets. [F]"
- **Problem:** [F] is defined as 'photos new to us, rule fixed first, scored once'. The test's rule covered only size: at least 8%, an interval above 0, no set more than 5% worse. For shape, the protocol said only that aligned AbsRel 'is reported for all arms'. No bar defined 'did not suffer'. [...]
- **Evidence:** research_autonomy/experiments/R2/PROTOCOL.md line 48 ('Aligned AbsRel is reported for all arms'). NUMBERS.md N049 (line 121, the rule), N032, N036, N040 (lines 104, 108, 112: point values only). [...]
- **Proposed minimal fix (in words, for the main lead):** Take the [F] off this sentence or mark it as a description. Say 'lower by point value on all three sets; no rule and no interval'. Keep [F] for the side analyses that were fixed in advance.
- **Verification:** text refuted (minor); records weakened (minor); tiebreak weakened (minor).

### 75. [minor] In section 6, observations made afterwards on the [F] photos follow the [F] mark and carry no [P] (F065)

- **Where:** Section 6, 'Table 1 rests on few places', line 356 (same pattern in 'Settings', line 354)
- **Quote** (verbatim): "In the later check both readers saw the depth beside the things in 3 of 13 photos of RELLIS-3D and in two more views of FIORD"
- **Problem:** The [F] mark ends the sentence on the four FIORD views, a side analysis fixed before the score. The sentences after it report the S7 reader check on Table 1's own photos. That check was made after all results were known, and these sentences carry no mark. [...]
- **Evidence:** PAPER_DRAFT.md line 356; line 253 (same observation marked [E, P]); line 544 (S7: 'When all results of this paper were known'); line 510 (S4: all of S7 written after the halt); line 512; line 20 [...]
- **Proposed minimal fix (in words, for the main lead):** Add [P] after the sentences on the later check in this bullet, and [E] after the sentence on the 179 photos in 'Settings'.
- **Verification:** text weakened (minor); records stands (minor).

### 76. [minor] The title of Table S7 reads as if Table 5 itself had been redone (F035)

- **Where:** S8, title of Table S7 (line 623)
- **Quote** (verbatim): "Table S7. Table 5 on cut and on whole photos: gain in size error, %."
- **Problem:** Table S7 holds only the constant and four of the 18 published runs. Both Depth Pro 2 runs and 12 others were not rerun. Naming it 'Table 5 on ... whole photos' invites the reading that Table 5's count was redone on whole photos. [...]
- **Evidence:** DECISIONS.md line 202 (D147 condition 8: 'never say that Table 5's count was redone'). [...]
- **Proposed minimal fix (in words, for the main lead):** Retitle Table S7 after the five models it actually holds, not after Table 5. Add a clause to its caption that the other 14 of the 18 runs, including both Depth Pro 2 runs, were not rerun, so Table 5's counts are not recomputed here.
- **Verification:** text refuted (minor); records weakened (minor); tiebreak weakened (minor).
- **Queue and later records:** partial (EDITS.md, draft-11 list: 'Never say it was redone', 14 of 18 not rerun; Table S7 retitle not queued.)

### 77. [minor] Section 3.2 lists the ARKitScenes and Argoverse 2 runs as free of true-camera preparation; 5.4 says the constant's photos were centred with it (F036)

- **Where:** Section 3.2 'How the photos were cut' (line 99) against section 5.4 (line 261) and 4.2 (line 143)
- **Quote** (verbatim): "Our runs on ARKitScenes video, on Argoverse 2, on the ten ETH3D scenes of sections 5.6 and S2 and on the whole photos of section 5.5 used photos without this step."
- **Problem:** Read plainly, 3.2 says the authors' runs on ARKitScenes and Argoverse 2 used photos not prepared with the true camera. But 5.4 says the 165 places behind the constant .0407 'were cut around the true optical axis too', and 4.2 says 27 and 24 of them are ARKitScenes and Argoverse 2. [...]
- **Evidence:** PAPER_DRAFT.md line 261 (5.4: 'their photos were cut around the true optical axis too', citing code/scale_targets.py view()). [...]
- **Proposed minimal fix (in words, for the main lead):** Make 3.2 say which ARKitScenes and Argoverse 2 runs it means (those of 5.6 and S2). Add that the runs behind the constant and the trained network were cropped around the true principal point, without the turn, with a pointer to 5.4.
- **Verification:** text stands (minor); records stands (minor).

### 78. [minor] The published plan's 'camera unknown' input was a true-camera cut to a fixed 65° view; 4.1's warnings omit this and the 28 truck recordings (F079)

- **Where:** Section 4.1, lines 133-137. Also 5.2, line 206, which invites reuse of the sets for 'such a test'.
- **Quote** (verbatim): "The plan is published with this paper, but nobody should use it as it stands: on foot its check of the laser cannot see a wrong scale of the scanner"
- **Problem:** The plan, described as 'camera unknown', centre-cuts every photo to exactly 65° using the true camera. Every model therefore sees the true field of view. This is a stronger version of the preparation that 3.2 says 'a user who does not know the camera could not' do. [...]
- **Evidence:** PAPER_DRAFT.md lines 99, 133, 137, 206, 649. experiments/X6_claim1/PROTOCOL.md line 44 ('Photo: centre cut, 65° wide, 4:3, not enlarged') and line 206 ('Direction unknown: the 65° cut'). [...]
- **Proposed minimal fix (in words, for the main lead):** Add two items to 4.1's list of what must change before the plan is reused. First, its 'camera unknown' photos were cut with the true camera to a fixed view, so they are not camera-free in the sense of 3.2 and 5.5. [...]
- **Verification:** text weakened (minor); records weakened (minor).

### 79. [minor] S3's 'stayed at home' conclusion overlooks confounds listed just above it (F073)

- **Where:** S3, bullet after Table S3, line 499 (confounds listed at line 478)
- **Quote** (verbatim): "What it learned about single photos mostly stayed at home."
- **Problem:** The bullet takes a slope of .48 at held-out places against .11 on the benchmarks as showing that the learning did not transfer. The paragraph above lists three reasons the two settings are not alike. [...]
- **Evidence:** PAPER_DRAFT.md line 478 (leaks, left-out worst views, reduced setting); [...]
- **Proposed minimal fix (in words, for the main lead):** In the bullet, say that the held-out slope includes the known leaks, excludes MoGe-2's worst views and uses a different MoGe-2 setting, so the contrast is partly confounded. Soften 'mostly stayed at home'.
- **Verification:** text weakened (minor); records weakened (minor).

### 80. [minor] Two cited findings lack the qualifiers that the related-work check recorded (F069)

- **Where:** Section 2, 'Errors in common', line 57
- **Quote** (verbatim): "and a weighted average with it was better than either [3]"
- **Problem:** For [3], the related-work check recorded that the authors call their averages optimistic, because frame counts were chosen after test results were seen. [...]
- **Evidence:** research_autonomy/reports/draft_check/related.md line 21 (item 11: averages optimistic, frame counts chosen after test results), line 22 (item 12: [25] stresses that accurate models err alike across makers and designs). [...]
- **Proposed minimal fix (in words, for the main lead):** Add the authors' own caveat to the sentence on [3]. Next to the claim about related models, report [25]'s main finding that accurate models err alike regardless of maker or design.
- **Verification:** text weakened (minor); records weakened (minor).

### 81. [minor] In 5.6 and Table 6, 'mark' also means a pass bar, which clashes with the evidence marks (F067)

- **Where:** Section 5.6, Table 6 caption (line 308) and row 'Later search' (line 320); text at line 323
- **Quote** (verbatim): "3 describe without a mark; 2 broken off unfinished, which is no result"
- **Problem:** Table 6's caption says 'Marks as above', meaning the [F] / [P] / [E] marks, and its last column holds those marks. The row text uses 'mark' for a test's pass bar: '5 met at least one mark', '1 missed both its marks', '3 describe without a mark'. [...]
- **Evidence:** PAPER_DRAFT.md lines 308, 320, 323 and 20 (Marks box); NUMBERS.md line 609 (N445: 'description without a mark 3').
- **Proposed minimal fix (in words, for the main lead):** Use another word (bar, threshold or pass criterion) for test thresholds in 5.6 and Table 6, and keep 'mark' for [F], [P] and [E] only.
- **Verification:** text stands (minor); records stands (minor).

## Reviewer simulation

Three agents each wrote the report of one hostile but fair reviewer, reading the paper only (records used just to avoid objections the paper already answers). Their objections went through the same verification as every other finding.

### R1-cv-main: a top computer-vision main track (CVPR/ICCV/ECCV)

- **Recommendation as written:** reject (2 on a CVPR-style 1-6 scale (1 = strong reject, 6 = strong accept))
- **Summary as written:** The paper offers no method and says its two controls (MoGe-2 plus a constant fitted elsewhere, and the true camera) are "not new as such". Half of its title, and contribution 4, describe a test that was never run. The headline counts (5 of 18 runs ahead, 2 after the constant, 0 with the true camera) are a re-analysis of the published runs of [1]. They were measured on photos the benchmark loader had already rotated and cropped using the true camera. When three of the five leading models were rerun on whole photos, the true-camera harm of the constant fell from 15.3% to 6.7% and depends on HAMMER (seven places). The constant changed none of the three rerun verdicts, and the abstract's "1 of 3" count depends on ETH3D and on the random seed of the resampling. The only test on new data shows an average of four models beating one of its own members. That average is not shown to beat the best single model, and with the true camera it is clearly worse than UniDepthV2-L. The shared-error analysis cannot be told apart from errors in the measured depth. Its NYUv2 and DDAD "places" are blocks of frame numbers, and adjacent blocks are measurably dependent, which the paper does not disclose. The writing is unusually candid about these limits, but candour does not turn the result into a main-track contribution, and the main recommendation is not yet supported on photos fed the way a user would feed them.
- **Top 5 objections, and what verification left of them:**
  1. [critical as written] No contribution that reaches a main-track bar; the title leads with a test that was not run → F006, refuted
  2. [critical as written] Headline counts and the "show both controls" advice rest on a feeding the paper shows to be confounded → F005, survived, now minor
  3. [major as written] NYUv2 and DDAD resampling units are blocks of frame numbers that are measurably dependent → F007, survived, now major
  4. [major as written] The abstract's whole-photo count "1 of 3" has no qualifier, although it hangs on one set and on the random seed → F001, survived, now major
  5. [major as written] An agent-judged, unverified claim about two public datasets is stated as fact in the abstract and listed as a contribution → F028, survived, now minor
- **After verification:** With the no-contribution objection refuted, the report no longer argues that the paper lacks a main-track result. It rests on four narrower points instead. The abstract's whole-photo '1 of 3 rerun leads is clear' carries none of the ETH3D or seed qualifiers that the body and D155 give, and UniK3D-L also flips without other sets (major). The NYUv2 and DDAD resampling blocks were measured as dependent before draft 10, yet the paper's too-narrow warning covers only per-photo places (major). Two minor points remain: the recommended controls lack a stated fitting set, and the abstract's suggestion drops the body's same-feeding condition, although the body already limits the counts to cut photos; and the abstract's laser-misfit sentence needs its agent-reader qualifier. Recommendation after removing refuted objections: weak reject (was reject; its critical no-contribution objection F006 was refuted).

### R2-benchmarks: a datasets and benchmarks track (NeurIPS Datasets and Benchmarks)

- **Recommendation as written:** weak reject (4 / 10 on the NeurIPS D&B 1-10 scale (borderline reject); confidence 4 / 5)
- **Summary as written:** The paper audits claimed size gains of monocular metric-depth models on the MoGe benchmark. It proposes two controls (the baseline plus a constant fitted elsewhere, and both models with the true camera) and reports one pre-registered [F] test of a four-model average. Its most useful finding for the benchmark community is that the benchmark loader rotates and crops every photo with the true camera, even in "unknown camera" runs, and that this changes verdicts. That disclosure is unusually candid. But the headline counts, the recommended controls and the only [F] result are still presented on protocols or ground truth that the paper's own evidence shows to be fragile: preprocessing that leaks the camera, training exposure mapped for only 5 of 18 runs, dependent resampling units on NYUv2 and DDAD, ground truth built by the evaluators on the set that decides the [F] result, and an unexplained true-camera bias on HAMMER that is never treated as a doubtful set. Two secondary concerns are not ranked below: the paper says the plan "is published with this paper" but gives no location, and it states licences only for model weights, not for the 13 or more datasets or for the per-photo results of [1] that it builds on.
- **Top 5 objections, and what verification left of them:**
  1. [critical as written] Headline 'two still beat the constant' not established under a true unknown-camera protocol; training exposure unmapped → F004, survived, now major
  2. [major as written] Resampling unit on NYUv2 and DDAD is unverified and known to be dependent; independent places are overcounted → F007, survived, now major
  3. [major as written] The recommended controls are not specified well enough for benchmark users to reproduce → F005, survived, now minor
  4. [major as written] The only [F] result rests on ground truth built by the evaluators; the abstract omits this → F014, survived, now minor
  5. [major as written] HAMMER's unexplained true-camera bias is not treated as a doubtful set, although key verdicts hang on it → F030, survived, now minor
- **After verification:** The central objection stands. MetricAnything, one of the two runs that survive the constant control, lists DDAD and Virtual KITTI as training data. Its lead over MoGe-2 plus the constant is not shown without them, and neither the front matter nor the 5.5 cut bullet carries an exposure clause. The NYUv2 and DDAD block units are measurably dependent, and the paper does not say so. The other three objections shrink to wording. The controls need a stated fitting set and feeding condition. The [F] interval reaches 0 without RELLIS-3D, but the registered side analyses show it does not depend on the team's motion correction or on FIORD's fitted scale. HAMMER's dependencies are printed where the verdicts are stated, leaving only a missing section 6 item. Recommendation after removing refuted objections: weak reject (borderline).

### R3-stats: a statistics-minded venue (TMLR, or the applied section of a statistics journal)

- **Recommendation as written:** weak reject (Leaning reject (TMLR scale: Reject / Leaning reject / Leaning accept / Accept). The claims-and-evidence criterion is not met as written; this is fixable by revision.)
- **Summary as written:** The paper is unusually open about what was exposed, what was fixed in advance and what failed. The two controls (one constant fitted elsewhere, and the true camera) plus the cut-versus-whole feeding analysis are useful to the field. However, the headline statistics are counts of unadjusted marginal 95% intervals above 0 across many correlated comparisons ("5 of 18", "two", "none", "1 of 3", "five of seven"). The intervals come from cluster bootstraps whose clusters are either arbitrary blocks of frame numbers (NYUv2, DDAD), single photos (iBims-1), or very few (HAMMER 7, ETH3D 10, FIORD 4), and the "exact" small-set intervals are exact bootstrap distributions, not exact-coverage intervals. The "five of seven benchmarks" claim uses a bar set after the results, laxer than the criterion the authors themselves fixed for the same question in section 4.1. The "place part" is presented as a split of error but is an agreement coefficient whose value depends on the place unit. The only confirmatory result (16.5%, [F]) hangs on one campus by its own pre-specified side analysis, and its design is, by the paper's own power figures, able to detect only large effects. Most of this can be fixed by reporting the planned-rule verdicts, multiplicity-aware classes and unit sensitivity, and by rewording the abstract and conclusion. As written, the abstract states more than the inference supports.
- **Top 5 objections, and what verification left of them:**
  1. [critical as written] "Five of seven" uses a bar set after the results, laxer than the authors' own planned bar for the same claim → F003, survived, now major
  2. [critical as written] Headline counts are unadjusted vote counts across 18 correlated runs; "none" is absence of evidence with no stated resolution → F002, survived, now minor
  3. [major as written] Clusters are arbitrary frame-number blocks, dependent by internal evidence; the place-part intervals treat them as independent → F007, survived, now major
  4. [major as written] The only confirmatory [F] headline hangs on one campus by its own pre-specified side analysis; "70 places" overstates independent units → F014, survived, now minor
  5. [major as written] "Place part" is presented as a split of error but is a unit-dependent agreement coefficient, not a variance share → F008, survived, now minor
- **After verification:** All five objections survive in narrower form. The 4.1 rule was written for the test that was never run, so 'five of seven' is not a bar switched after the data; what remains is HAMMER, counted as shown with a lower end of .04 and a rank interval that includes 0, and 'exact' read as exact coverage. The headline counts need one sentence saying the intervals are per comparison and unadjusted. The NYUv2/DDAD block dependence needs a caveat at S5's level, and the place part needs a note that its value depends on the unit (the attacker's photos-per-place mechanism is contradicted by the data). The [F] result's dependence on RELLIS-3D belongs in the abstract, but the significance-filter argument is unsupported, so after a modest revision claims and evidence would nearly align. Recommendation after removing refuted objections: weak reject (leaning reject; fixable by revision).

### What a hostile committee would conclude (ranker's synthesis)

Once the verifiers' rulings are applied, no finding reaches the critical bar. The headline counts are literally true under their stated conventions and marked [E], and the body is unusually candid. A hostile program committee would still conclude that the front matter is consistently less hedged than the body. MetricAnything, one of the 'two still do', trained on DDAD and Virtual KITTI. The whole-photo '1 of 3' and the cut-photo counts move with single sets. 'Five of seven' leans on HAMMER (seven possibly shared places, lower end .04, unexplained truth) and on dependent NYUv2 and DDAD blocks. The only [F] number has no camera or feeding label, and its '70 places' overstates the independent units. The committee would also find several outright errors in the body: HAMMER's 'all true-camera runs too far' is really 24 of 25; ETH3D silently uses 10 of its 13 scenes; the conclusion's averaging sentence is false with the true camera; and Table 6's counts are a checker's overrules, not the outcomes of the written rules. The fixes that matter most are: an exposure clause for MetricAnything plus its joint DDAD-and-KITTI leave-out, marked [P]; one consistent rule for single-set dependence and borderline verdicts, applied to the abstract in the planned D156/X29 pass and covering ETH3D, DIODE's scenes, KITTI/HAMMER and HAMMER's place part; protocol labels on the [F] number and on the conclusion's averaging sentence; disclosure of the ETH3D subset and the block dependence, with the HAMMER count corrected; and one sentence saying what the true-camera control isolates. Apart from the pending place-unit and X28 checks, which should report before 'five of seven' is restated, none of these fixes needs a new experiment.

## Appendix A: refuted findings (for the record; do not act on them)

| Id | Severity claimed | Finding | Why refuted (shortened) |
|---|---|---|---|
| F006 | critical | No contribution reaches a main-track bar; the title leads with a test that was not run | text: The quote is verbatim (PAPER_DRAFT.md:8), and the title is accurate: the test was not run, and the paper says so. The finding names no claim that is wrong, unsupported or mislabelled. [...] / records: Every cited passage exists: line 8 (title), 16 ('We claim no new method'), 38 ('Neither control is new as such'), 42, 55, 154, 171, 245 ('already known [1]'), 292 ('we add intervals') and 304. [...] |
| F020 | major | The abstract places shared training data and encoder type next to the co-movement result as if they explain it | text: The quote is verbatim (line 16), but the abstract asserts no cause: it puts two true descriptive sentences side by side, with no 'because' or 'so'. [...] / records: The abstract's sentence is a true, checked statement of the lines' common origin, not a causal claim. [...] |
| F026 | major | The 5.4 heading presents the constant as strong in general, beyond unknown camera and MoGe-2 | text: The paper sets a convention at l.75: 'The camera is unknown unless we say otherwise.' So a heading that does not mention the camera reads as unknown camera, which is where the claim holds. [...] / tiebreak: The heading is already scoped where the finding says it is not, and the finding mixes up two constants. (1) Camera: the paper's definitions say 'The camera is unknown unless we say otherwise' (PAPER_DRAFT.md l.75). [...] |
| F038 | major | Section 1 and Table 6 present the kills from the idea rounds as clean rejections, though the paper's own audit missed its 80% mark for letting the count stand | text: The paper already gives the audit at the quoted place. (1) The paragraph directly under Table 6 (line 323) opens with "'Rejected' often says less than it seems to". [...] / tiebreak: The quote is exact (PAPER_DRAFT.md:49). The central claim is that the paper presents its kills as clean rejections and keeps 'one vague sentence' of the audit. That is false. [...] |
| F050 | major | Only the second open question is said to stay open, though the paper answers the other two only with exposed-set material | text: The quote is verbatim (line 45). The sentence claims only that question 2 stays open, which is true. It does not say questions 1 and 3 are settled. Their scope and marks are stated in the contribution list just above it. [...] / records: Line 45 makes a true statement about question 2 and makes no claim that questions 1 and 3 are settled; the finding argues from an implicature. [...] |
| F051 | major | 'Not shown to beat the best of five' is a null that the paper's own power numbers say was near-certain | text: The quote is verbatim (abstract, line 16). The wording is a correct, conservative null: 'not shown to beat', not 'does not beat'. It is marked [P], which the Marks key defines as computed after the score was known, description only. [...] / records: The power figures are quoted correctly (R4_final/power.json: ensemble vs UniK3D sites_for_5pct 2983/300/422 and sites_for_10pct 746/75/106; Table 1 has 46/20/4 places). But the paper does not present the null as evidence of no gain. [...] |
| F052 | major | The marks key lets any [E] result 'reject an idea' with no power condition | text: The quote is verbatim (line 20). The key sets the most that a data class can support: exposed data can at most count against an idea, never for it. 'Can' describes what the data class permits. It does not say that every [E] null is a rejection. [...] / tiebreak: The quote is verbatim (PAPER_DRAFT.md line 20, restated at line 355). The key sets the most that each kind of data can support: exposed photos can at most count against an idea. It says 'can', not that every [E] null is a rejection. [...] |
| F059 | major | The introduction calls shared failures 'known', but they rest on HAMMER and DIODE, which the paper itself doubts | text: The caveat is in the same paragraph. [...] / tiebreak: The finding's main claim is that the paper doubts its own place parts on wrong-truth grounds but not [1]'s result. That is contradicted at the quoted place. [...] |
| F060 | major | The Marks box exempts the section 5.2 measurements from any mark, against the labelling rule | text: The choice is stated, with its reason, at the quoted place. It has been deliberate since draft 4 (git log -S: e36201a). Section 5.2 states its provenance in place: 'Added after the halt' (line 185); [...] / tiebreak: The exemption is made openly and with a reason at the quoted place (PAPER_DRAFT.md line 20). It has been deliberate since draft 4 (commit e36201a, D133), and the project already has a 'description, no mark' precedent (DECISIONS.md D47). [...] |
| F068 | minor | The body says the trained network was 'better' at 5 of 6 families; S3 shows this holds by point value, with one family at about 0 without leaks and one 42% worse | records: The body sentence repeats the condition as it was fixed. R4_final/PROTOCOL.md line 84 says 'Lower /e/ than MoGe-2 on gate sites in at least 5 of 6 families', a point-value rule, and Table S1 (PAPER_DRAFT.md line 473) records it as met, 5 of 6. [...] / tiebreak: The quote is exact (PAPER_DRAFT.md line 263). The sentence repeats the network test's first condition as it was fixed in advance. R4_final/PROTOCOL.md line 84 says 'Lower /e/ than MoGe-2 on gate sites in at least 5 of 6 families', which is a point-value count. [...] |
| F078 | major | The 'upper bound on what a photo may lack' needs assumptions the paper does not state, and the paper's own 'right by luck' case breaks it | text: The quote is verbatim (PAPER_DRAFT.md line 465, S2). The attacker's maths only works under an unusual definition of 'missing'. [...] / records: The finding's algebra leaves out how the records define the missing part. [...] |
| F084 | minor | Section 3.2 states a null result on shared encoders as a finding, though its own numbers point both ways | text: The quote is verbatim (line 93, one hit), but the caveat sits in the same paragraph. The sentences that follow give the reversal ('Four more models that we have only with the true camera turn the order (.47 over 27 pairs, against .43 over 31)'). [...] / records: The quoted place already handles this. The colon in line 93 limits the first sentence to the 'eight published models'. For those eight the records support it: N307 gives .44 against .47; N333 gives −.03 [−.08, .00] with places redrawn; [...] |
| F085 | minor | The settings caveat for Table S6 covers only UniDepthV2-L, though the same settings move MoGe-2, the reference of every row, by about the size of the constant | text: The quote is verbatim (line 594, one hit). The same paragraph first tells the reader that the uncut runs differ from the published ones 'in the size of the input ..., in the masks ... and in the score'. [...] / records: The finding's main premise does not hold against the record it cites. In beside_constant.out.txt lines 28-32 (N564), .041, .043 and .035 are the middle sizes of the per-photo absolute change on DIODE. [...] |
| F100 | minor | Section 6 states the DIODE width result as a fact; it is a calculation under an assumed model response | text: The quote appears once, verbatim, at PAPER_DRAFT.md line 351. The finding is not real, for three reasons. (1) The caveat is already at the quoted place. The same sentence ends with an explicit pointer, '(S6)', and the sentence before it also points to S6. [...] / records: The quote is verbatim at PAPER_DRAFT.md line 351, and S6 (line 536) does say the models' response was not measured and that the result is calculated with a uniform share from 0 to 1. But the Section 6 sentence is a summary in a limitations bullet. [...] |

## Appendix B: files

- `RESULT.md`: this page.
- `FINDINGS_FULL.md`: every surviving finding in full, with both verifiers' reasons and the merged findings, same ranks.
- `findings.json`: the workflow's complete output (survivors with votes, refuted findings, reviewer reports, ranking; 0 raw findings dropped at deduplication).
- `queued.json`: which findings the draft-11 list in EDITS.md or D161 to D169 already covers (one Sonnet agent, read-only; spot-checked by this session).
- `workflow.js`: the script that ran (attack prompts, verifier prompts, survival rule).
