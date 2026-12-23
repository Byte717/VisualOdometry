# K13, independent check of amendment 2 (2026-12-23 15:09 EST): ready, no blocking point
Script md5 `fa1e5fe9a3586ab778cd7eb7321af3c3`.

## Minor points
- BEFORE THE RUN, not a script fault: code/x2_sign.py, AMENDMENT_2.md, NOTES.md, RESULT.md and result.json are still uncommitted. The ruling wants the commit first. LEAD_RULING.md is committed.
- BEFORE THE RUN: the ruling allows at most three aim rules. Six are on record (0, .7, 1.0 and 1.2 m, the five-height list, the laser height). Amendment 2 says so openly. The lead should accept this in one written line. The chosen rule is one plain formula and won 8 to 6 to 6 on 16 spare signs, which is a thin margin.
- LEDGER: if one photo or sweep cannot be fetched, the run stops before any bytes are written down. The files already fetched stay on disk, and the second start skips them. I tested this with made-up files: 7.2 MB fetched, 1.2 MB in the ledger. For the scored signs up to about 210 MB could be missing from the ledger. The true total still stays near 457 MB, because no sign is fetched twice. If fetch stops, add the missing bytes to bytes.jsonl by hand before starting again.
- BROKEN FILE: the .npz is written straight to its final name. If the program is killed while writing, a broken file stays and the next start skips it. The masks step should then crash on it, so it is loud, not silent. Delete that file and fetch again.
- STALE FILES: scoreB reads only maps.jsonl and never compares it with masks.jsonl. If masks is run again after maps, old maps would be scored. There is no main folder today, so a first pass in the given order is clean. Write down the md5 of masks.jsonl and maps.jsonl after each step, and run no step twice.
- ONE LOOK is enforced only by B.json in the given output folder. Another output folder, or deleting B.json, would allow a second look. In the normal folder it works.
- SIZE LEAK, small: no pilot file stores ln_size, S or laser distance. But masks.jsonl for spare and fronts keeps the octagon height in px (p) and the box depth (z). Together with the focal length that is a size to about box accuracy, for 8 spare signs and 6 fronts. The pilot pictures are also cut to a fixed frame of 1.98 m, so a size can be read off by eye. 6 of the 7 pilot fronts are signs that will be scored. So 'no size was kept' is not strictly true. I see no choice that used it: the aim and the limit were fixed before the fronts were fetched.
- The same holds for the scored signs: main/masks_*.jpg shows sizes by eye. Nobody should open these pictures before scoreB is done.
- Amendment 2 is too hopeful in one place: 'removes 30 of 30 merged masks, 0 of 70 clean ones'. That is for perfect masks. With coarse, noisy masks like SAM's and a box facing wrong by 3 degrees, I get 97% of merged 30 inch signs, 86% of merged 36 inch signs, and .7% of clean ones.
- Amendment 2 says a merged mask in the blind zone (turn 39 degrees or more near the picture's middle) has to fail on overlap. It often does not: 22% of sharp and 61% of coarse masks passed there. Only 1 of the 176 scored signs, a front, lies in that zone.
- If count gives NOT READ, the result file does not say what the count would be without the shape check. The masks step prints it, so keep that log.
- Amendment 1's rule that the box centre is 1 m from the picture edge was not changed for the higher aim. It does no harm: no aim point of the 176 signs falls outside the picture.

## Does a mark get easier?
No mark, count limit or list order moves. Two things do get easier.

(a) THE COUNT. 60 signs and 20 fronts can now be reached. With the old aim 0 of 16 spare signs were usable. This is the purpose of the change. The aim does not favour a PASS: a 36 inch plate is hit slightly more often, so a true share of 20% becomes 20.1 to 21.8%. That works slightly against a PASS.

(b) THE SHAPE CHECK.
- With no merged masks it changes nothing: every verdict share moves by .2 points or less, PASS and KILL alike.
- With merged masks it helps a PASS, as intended, because it takes out wrong readings:

| All signs 30 inch, share merged | PASS with the check | PASS without |
|---|---|---|
| 10% | 100% | 52% |
| 20% | 100% | 32% |
| 30% | 99% | 7% |

- It never pushes towards KILL. With 30% merged and a map error of .11, KILL falls from 89% to 25%. That is near what clean signs with such an error give.

THE ONE REAL WAY IT CAN HELP TOO MUCH: signs with a plaque may be 36 inch more often than others. Removing them then hides 36 inch signs. Take 20% merged signs and 20% true 36 inch signs overall. Read cleanly, that gives PASS in 9%.
- If 60% of the merged signs and 10% of the others are 36 inch, PASS is 33% with the check and 0% without.
- If all merged signs and no others are 36 inch, PASS is 77% with the check and 0% without.

The pilot had 0 merged masks among 14 accepted, so the effect is probably small. The number of removed signs and the marks without the check are printed beside the result. If the check removes many signs, a PASS that exists only with the check must be told together with that number.

## Checks
FILES. The md5 is the same on the Mac and the cluster. When I looked there was no main folder, no B.json and no running x2_sign program. I ran no main step, fetched nothing and opened no scored photo.

SELF TEST. I ran it myself on the cluster: SELFTEST OK, 144 s.

1. CODE AGAINST THE RULES.
- The change does what the amendments and the ruling say. The rest of it is the removed window code, the fronts pilot and the pilot size removal.
- The aim reads only box centre, level axis and camera numbers. The reader refuses the box size columns.
- The shape check uses only the fitted width/height, turn and bearing. It has one limit for fronts and backs.
- The largest-mask rule, the octagon, the laser distance, the choice of signs and the marks are not in the diff.
- I wrote the marks again from the text: 0 disagreements in 4,000 draws, count limits included.
- List of 176 signs, positions only: all training drives, all view rules hold, hash order right, each row is the stored nearest view.

2. FORMULA.
- I derived it: a small upright plate shows width/height = cos(turn)/cos(bearing). My own projection agrees to 3e-11 in ln.
- Clean plates, 20 cases of 300, tilted and leaning 3 degrees in most: 0 to 1 of 300 removed. If the box facing is wrong by 5 degrees (sd): 5 to 9 of 300.
- Far to the side (bearing 28 to 28.5, turn 2) the 1.05 cap gives -.075 to -.08. None was removed there.
- Merged 18 x 6 inch plaque on a 30 inch sign:

| Case | Survive both tests, of 300 |
|---|---|
| plaque 3 cm behind the plate, sharp masks | 1 |
| same, coarse masks | 6 |
| same, coarse, facing wrong by 5 degrees | 27 |
| plaque just touching, sharp / coarse | 0 / 1 |
| 3 cm behind, turn 39.5, sharp / coarse | 10 / 32 |
| 3 cm behind, turn 39.5 near the middle, sharp / coarse | 65 / 183 |
| 36 inch sign, 3 cm behind, sharp / coarse | 0 / 55 |

- Survivors on 30 inch signs read .10 to .20 too large in ln.
- A plaque hidden 10 cm behind the plate survives in 272 to 300 of 300 and reads about .05 to .07 too large.

3. PUSH ON THE VERDICT. 2,000 made-up tests per case, 100 signs, facing and distance of the 85 spare signs. See 'easier'.

4. SCORING PATH.
- Count comes before any depth map: maps itself refuses under 60 signs or 20 fronts.
- Each file is written whole and then renamed, so rows cannot be written twice.
- A photo or sweep that cannot be fetched stops the run after four tries. No sign is dropped silently.
- A missing map value stops the run: all 8 bad values I tried did.
- Ledger now: 244.5 MB. The pilot used about 1.2 MB a sign, so the total should end near 457 MB. The ledger is right only if fetch does not fail.

5. LEAKS. I read the field names of all pilot files and the pilot logs. See the size leak under 'minor'. I looked at the two pilot picture sheets. All 8 and all 6 octagons lie on the stop plate. I measured no size.

6. MOGE-2, run on two made-up pictures. A 2048 x 1550 photo goes in as 1024 x 775, a 1550 x 2048 photo as 775 x 1024. The map has exactly the same shape, all values finite, and the true field of view is passed in.

NOT CHECKED: a real fetch or a real network failure; SAM on a real merged plaque (none was accepted in the pilot); true size or scale of any real sign; MoGe-2 on a real photo; the 5 m rule between drives; part A beyond its self test. My coarse masks only imitate SAM.
