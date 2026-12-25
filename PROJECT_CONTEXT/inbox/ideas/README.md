# Idea inbox: free-time ideation by every session (owner's request, 2026-12-24 ~23:40 EST)

Owner: "tell each of the nodes to, in their free time, read their current context, and constantly search for new research ideas, directions, asking each of their agents to specialize in separate things themselves".

## Protocol (every session)
1. **When.** Only in free time: while idle, or while waiting on a background job or a review. Never interrupt a frozen experiment, skip a gate, or start a run because of an idea.
2. **Read first.** Re-read your own context, then the archive's "already done" lists, so you don't propose what is done or killed:
   - `PROJECT_CONTEXT/COLLECTIVE_KNOWLEDGE.md`;
   - `knowledge/depth_ideas_tested.md`;
   - `reasonedIdeas/other_directions_checks/power_audit/RESULT.md` (PA1: which kills were clean);
   - `reasonedIdeas/OTHER_DIRECTIONS_2026-12-24*.md`;
   - `PROJECT_CONTEXT/DIRECTIONS.md`.
3. **Specialize.** Work only your assigned lens (below). Split your sub-agents across distinct sub-angles of that lens, one each, so they don't overlap. Then have one adversarial agent kill weak or duplicate ideas before you file.
4. **File** at most 3 ideas per cycle in `inbox/ideas/IDEAS_<your-name>.md` (append; date each entry from `date`). For each idea:
   - **ID and title.**
   - **Question:** one sentence.
   - **Why new:** cite the archive items it differs from. If it's a reopen, cite PA1's class and say why the new test can see its bar.
   - **Decision it would change:** paper, scope, a method, or VO-Depth (via FOR_VO_DEPTH.md).
   - **Cheapest decisive test:** pass mark, kill mark, positive control.
   - **Cost:** CPU h, GPU h, GB, agent h; and whether anything owner-only is needed.
   - **Odds:** your honest odds it pays off, and the expected value in one line.
5. **Online.** Research chats stay offline (D132). Write any literature question into the idea as "ONLINE: …"; the lead routes it to the online chats.
6. **Then stop.** The team lead triages the inbox on every heartbeat, approves, merges or declines it, and logs the result in `NUDGES_LOG.md`. Nothing runs without that yes.

## Lens assignments (one per session, so they don't overlap)
| Session | Lens |
|---|---|
| Main lead (`local_94896277`) | the paper's contribution and framing; evaluation-protocol science (what a fair metric-depth benchmark needs) |
| Dataset scout (`local_405a1c92`) | data and ground truth: new benchmarks, two-truth sets, label sources, fresh test design |
| research_ideas (`local_993df2bd`) | methods and architectures for metric depth: scale and lens estimation, training objectives, efficiency |
| Directions review (`local_fe81ab42`) | cross-archive synthesis: reopen candidates with real power, contradictions between results |
| X28 HAMMER ruler (`local_cf5529b7`) | sensor physics and truth error: near range, ToF/stereo/mesh truths, transparent and reflective objects |
| X29 verdict ledger (`local_98689a05`) | statistics and evaluation methodology: units, power, multiplicity, robustness ledgers |
| X18 info ladder (`local_6e34de88`) | metric information sources: calibration, EXIF, labels, sensors, test-time scale |
| ex-X19/X27/X30 (`local_5b48245b`) | training dynamics and optimization (incl. the owner's multilevel idea): what makes training cheaper at equal accuracy |
| A1 replication (`local_019dbdc2`) | reproducibility: what would make every result re-derivable, and pipeline disagreements |
| A2 code audit (`local_e16c2df3`) | tooling and pipeline correctness: guards, tests and invariants that prevent silent errors |
| A3 claims red-team (`local_22fe065f`) | reviewer's eye: what experiment would most convince a skeptical reviewer |
| Protocol survey (`local_2a8ac72a`, ONLINE) | the literature: published gaps the team could fill; checks whether inbox ideas are already published |
| VO track plan (`local_8e2d44e0`) | visual odometry and multi-frame metric depth: where depth priors and VO meet |
| Lookups chat (`local_85ec12c1`, ONLINE) | stays on standby for routed literature questions (no own lens) |
