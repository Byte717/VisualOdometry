**Lead, 2026-12-23:** accepted, with the one easing named in the box.

K40, amended before any score. Where it differs from X4_ideas.md, this box rules. One look, exposed data.

PHOTOS. The 257 dev photos (163 sites) of the seven published sets in the Block B panel. Dev ids come from the blind index; other rows are skipped unread. Not the round 3 dev half.
FORMULA. q = ln(metric_scale of depthpro2_withK / metric_scale of depthpro2) = its focal error. f = ln_f and e = e_ens from Block B's truth file. New error = e + 0.5 (q - f). The members' with/without-camera difference is not used. This makes a PASS EASIER: the driver's recipe gives about -6% for an identical focal.
STATISTICS. Mean |e|, sites equal within a set, sets equal, 95% site bootstrap, 10,000 draws.
SELF-TESTS. q = f gives exactly 0; any missing value stops the run.
ORDER. First hold the true focal (q = 0) against the PASS marks. If it fails one, K40 cannot return PASS. Expected: the full true focal makes HAMMER 31% worse.
PASS, all three: (1) gain >= 5%, interval above 0; (2) the same after both sides get their own constant, fitted for each set on the other six and refitted in every draw; (3) no set more than 5% worse.
KILL: gain < 2% and upper interval end < 5%. Closes X4.3.
ELSE "not shown": no second look; the vote stays out of Full-1.
X2.12 is read on the focal only: the cut in mean |ln focal error| from |f| to |0.5 (f + q)|, same statistics. K40 closes X2.12 only if the cut is < 10% and its upper end < 25%. Otherwise K19 stays as written. No |e| result decides X2.12.
MEANING. PASS: a ticket to the licence request and the .3 h run, not evidence; these photos were seen before. KILL: half of this focal does not lower this ensemble's size error by 5% here; it does not show the focal is bad. "Not shown" after a failed true-focal arm says nothing about the borrowed focal. Closing X2.12 saves compute; it does not prove that a second trunk cannot work.

## Judge's note

Build it: CPU minutes, and it can save K19's 3 GPU hours. All five attacker amendments accepted, shortened. A PASS is close to impossible, so the useful output is the focal reading.

Checked by me:
- Published difference = focal error: yes. All four Depth Pro 2 sizes give the same ratio within .001 on all 4,406 photos, and three members of the scale record agree on it. A few photos change their shape score between the two runs, but the ratio holds there too.
- Counts reproduced from ids and hashes: 257 dev photos, 163 sites; the round 3 dev half holds 123 Block B judge photos and shares 120 NYUv2 blocks and 50 DDAD blocks with its own judge half.
- The member runs differ with and without the camera on every photo, and no focal is stored. b_panel.py writes ln_f for every photo from the members' own no-camera focals.
- HAMMER .158 to .207 with the full true focal is in focal-gain/result_dev.json (31% worse).
- Own arithmetic from the printed set errors, with the attacker's assumed response of .7: literal recipe -6.3% for an identical focal and -2.4% for an equal one; perfect focal +13.4% but HAMMER 23% worse; a 30% better focal +6.7% but HAMMER 16% worse; focal cut 16% (equal), 28% (30% better), -1% (40% worse). This agrees with the attacker's averages.

Not checked: the simulated pass, kill and closing rates (7% power at a true 5%, 21% to 6% false KILL, 84/16/0% closing). The cluster login had expired, so I ran no simulation. The box does not rest on these rates alone. I also did not find the printed source of '14.4% worse at half effect' and did not use it.

Set guard: kept, although mark F has no such guard. Easing it now would be easing a mark after seeing the HAMMER number.

X2.12: the driver's rule was not fair, because |e| on HAMMER hides the focal. The focal reading uses K19's own limits and can only close, never pass. K19's PASS also asks for |e| >= 5%, which the attacker left out; that stays with K19.

Builder: b_score.py's default interval is 98.3%, K40 needs 95%.
