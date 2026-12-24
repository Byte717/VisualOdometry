# K25: is the average of three training runs better than one run?
**Verdict: A KILL, M KILL.** Scored once, 2026-12-23 13:57 EST, with the committed and reviewed script (`code/x3_average.py`, md5 fd104892fd67d7b7c924d8a0ca38cabc). No mark, setting or line of code was changed. K25 was moved forward because GPUs were idle (D63).

- **A** = equal average of the weights of C1's three runs b0, b1, b2. **M** = midpoint between A and untouched MoGe-2. **Seeds** = mean of the three runs' errors.

**Protocol:** exposed dev half of the Block B panel, 330 photos, 198 sites, ten families, none missing. One RGB photo, camera unknown, raw metres. Mean |e|; photos, sites and families equal; 95% interval from 10,000 paired draws of sites. Constants come from the 1,129 stop views.

| Compared | Raw gain | Gain after constants | Needed | Result |
|---|---:|---:|---|---|
| A over seeds | .4% [-.1, 1.0] | .9% [.4, 1.5] | both >= 3%; either < 1% is KILL | **KILL** |
| M over seeds | -5.3% [-9.5, -1.4] | -2.2% [-6.1, 1.6] | all four >= 3%; any < 1% is KILL | **KILL** |
| M over MoGe-2 | 9.4% [6.6, 12.3] | 3.0% [-1.1, 6.7] | | |

**Printed only, decides nothing:** A over MoGe-2 14.4% [8.6, 19.9] raw, 6.0% [-1.1, 12.3] after constants. Average of the three outputs over seeds .8% [.4, 1.3] raw, .9% [.6, 1.3] after constants. Two seeds differ by .22 of one seed's error; the judge had computed that below about .24 a KILL of A is certain.

## What this does and does not say
- For A: C1's runs differ too little for averaging to matter in this recipe. For M: halfway back to MoGe-2 is not worth using.
- It does not say that C1's training is useless, and it does not change C1's verdict (FAIL). A over MoGe-2 is mostly one constant: C1's result on these ten families was known before.
- Power for M was weak: a true gain of 5 to 6% passed in 21 of 60 made-up worlds and was killed in 8.
- A PASS would not have been a prototype pass or evidence for mark F.
- FIORD has 2 dev sites and HAMMER 4, and each is a tenth of the score. The photos are exposed.

## Checks and files
- On the stop sites the rerun repeats C1's stored corrections to within .002 and the family errors of b0, b1 and b2 to within .0003.
- `preds.jsonl` SHA-256 5c4d84e8b0596699053c72ce8ebdc1940a19a6614e28f4e8ffcbe21a8b151331. Weights: b0 499f652494acc94397da14f2cc472b2582e93341fdaa3391c1470088f85b9a41, b1 3fa1b57f0c05b15cd4e50a4e310efcfc7a3aeecbee71f4d2a0762ab0f224b691, b2 46b9904a2801147c59417e419df4d097270eaa5dca33d2ec5c3c3c8ff61da154. Job 2101297, RTX A4500.
