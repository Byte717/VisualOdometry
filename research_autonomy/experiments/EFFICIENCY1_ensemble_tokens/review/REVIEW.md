# Review of EFFICIENCY-1 before its single run (2026-12-25)

Done: selftest.py all pass. main() run end to end on made-up errors (load() replaced): no crash, about 80 s. Real errors not read.
Identity fields: all five models, low U, match the published (set, file) keys one to one, no duplicates. X25 has DIODE as W only.
X22 W U covers all six sets. X25 and X22 judge outputs report 0 lost photos, so eff1 not applying their 99%-coverage rule changes nothing.

## Blocking
1. RULES asks "R and G per set"; eff1.py prints only R. Fix, after the per-set R print inside the frame loop:
   print('  description, per set: G ' + ', '.join(f'{s} {e28.gain(M, 0, 2, [s])[0]:.2f}' for s in SEVEN))

## Minor (settle in RULES before the run, or leave)
- KILL uses R_off lower > 1.03 alone, as RULES' parenthesis says. "Even with the offset" could also mean R AND R_off.
  If the offset raises R, PASS conditions and KILL can both hold; the code then says KILL.
- P2 as written can hardly fail: the added noise itself raises mean |e|, so the planted rise exceeds 5%. The code matches RULES.
- Offsets: c_k is one photo-mean per member and half, pooled over all sets (not per set, not place-equal). RULES allows it.
- Code checks the negative control before P2 (no practical effect).
- Redirect the single run to eff1.out.txt.
