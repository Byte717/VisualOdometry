"""The numbers that ending E (the test that was not run) adds to reports/PAPER_DRAFT.md. Committed records only: no photo, laser file or model is opened, nothing of the two new sets is read but our own notes on the four given-up scenes.
usage: python code/paper_numbers_3.py > code/paper_numbers_3.out.txt
A = what a wrong truth could explain on the ten exposed sets (section 5.3, Table 4), B = readings of the faults in the trial photos (Table 2), C = counts of the later search (sections 1 and 5.6), D = the plan's lists, E = Table 1 with whole drives of RELLIS-3D redrawn.
Changed on 2026-12-24 after two reviews: B holds every reading of the truck height and tells the two measures on foot apart, C tells tests that missed their marks from tests without one, the sets with a place part above 0 are named in A, E is new.
e = median ln(predicted / true) of a photo; a line = mean of its two models; photos equal in a place, places equal in a set. The three closed scenes of ETH3D are not in the stored errors (ten scenes left)."""
import gzip
import json
import math
import os
import re

import numpy as np

import x6_odds

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); X6 = 'experiments/X6_claim1'
TABLE4 = {'iBims-1': (100, .69, .73), 'DDAD': (50, .61, .49), 'HAMMER': (7, .60, .77), 'FIORD': (4, .60, .41), 'ZEDD': (46, .55, .71), 'NYUv2': (157, .40, .77), 'DIODE': (20, .30, .14), 'ETH3D': (10, .09, .20), 'RELLIS-3D': (20, -.24, .35), 'KITTI': (28, -.32, .69)}      # places, c, c_place as printed
t = lambda x, n=2: re.sub(r'^(-?)0\.', r'\1.', f'{x:.{n}f}'); c_of = lambda a, b: 2*np.mean(a*b)/(np.mean(a*a)+np.mean(b*b)); alone = lambda a, b: float(np.sqrt(max(np.mean((a-a.mean())*(b-b.mean())), 0))); calm = lambda a, b: float(min(a.std(), b.std()))


def stands(path, *texts):
    """The words stand in the record, or the program ends."""
    s = ' '.join(open(f'{ROOT}/{path}').read().split())
    for x in texts:
        if ' '.join(x.split()) not in s: raise SystemExit(f'not in {path}: {x}')


def truth():
    print('A. WHAT A WRONG TRUTH COULD EXPLAIN, ten exposed sets, camera unknown, errors of experiments/X6_claim1/odds_exposed_errors.json.gz')
    print('c = 1 - mean(D^2) / (2 V): D = gap between the two lines at a place, V = mean square error of the two lines. A truth that is off moves both lines alike and leaves D as it is.')
    print('set (places) | c | c by the formula | c_place | scatter of the truth from place to place that alone gives this c_place | 95% of redrawn places | scatter of the calmer line | c_place that a truth error alone can give, at most (made-up unrelated lines) | redrawn places in which it can give all')
    Z, g, S = json.load(gzip.open(f'{ROOT}/{X6}/odds_exposed_errors.json.gz', 'rt'))['sets'], np.random.default_rng(20261224), {}; short, low = [], {}
    for s, (n, c, cp) in TABLE4.items():
        e, p = np.array(Z[s]['e']), np.array(Z[s]['place']); X = np.array([[e[:2, p == j].mean(), e[2:4, p == j].mean()] for j in np.unique(p)]); a, b = X.T; x, y = a-a.mean(), b-b.mean()
        f, V = 1-np.mean((a-b)**2)/(np.mean(a*a)+np.mean(b*b)), (np.mean(x*x)+np.mean(y*y))/2; w = S[s] = alone(a, b)
        if (len(X), t(c_of(a, b)), t(c_of(x, y))) != (n, t(c), t(cp)) or abs(f-c_of(a, b)) > 1e-12 or abs(w*w-c_of(x, y)*V) > 1e-12: raise SystemExit(f'{s}: not the values of Table 4')
        B = np.array([(alone(*Y.T), calm(*Y.T)) for Y in (X[g.integers(n, size=n)] for _ in range(10000))]); q, r = np.percentile(B[:, 0], [2.5, 97.5]), min(w, calm(a, b)); z = g.standard_normal(400000)*r; u, v = (z+g.standard_normal(400000)*np.sqrt(max(k.var()-r*r, 0)) for k in (a, b))
        print(f'{s} ({n}) | {t(c_of(a, b))} | {t(f)} | {t(c_of(x, y))} | {t(w, 3)} | [{t(q[0], 3)}, {t(q[1], 3)}] | {t(calm(a, b), 3)} | {t(c_of(u, v))} | {100*np.mean(B[:, 0] <= B[:, 1]):.0f}%'); low[s] = (q, w, calm(a, b), t(c_of(u, v)), t(cp)); short += [(s, t(c_of(u, v)), f'{100*np.mean(B[:, 0] <= B[:, 1]):.0f}%')]*(w > calm(a, b))
    o = sorted(S, key=S.get); print('from small to large: '+', '.join(f'{s} {t(S[s], 3)}' for s in o)+f'\n'+f'needed scatter larger than all the scatter of the calmer line, so a truth error unrelated to the models cannot give the whole printed value; what it can give at most; redraws in which it can give all: {"; ".join(", ".join(x) for x in short)}')
    up = [s for s in o if low[s][0][0] > 0]; print(f'sets whose place part lies above 0 with its whole interval: {len(up)} ({", ".join(up)}). There a truth error alone gives: '+'; '.join(f'{s}: '+(f'all of {low[s][4]} at {t(low[s][1], 3)} [{t(low[s][0][0], 3)}, {t(low[s][0][1], 3)}]' if low[s][1] <= low[s][2] else f'at most {low[s][3]} of {low[s][4]}, at {t(low[s][2], 3)}, all the scatter of the steadier line') for s in up))
    print('the four others, needed: '+', '.join(f'{s} {t(low[s][1], 3)}' for s in o if s not in up)); stands('code/train_overlap.md', *(f'| {s} | not listed | not listed | not listed | not listed | not listed |' for s in ('ZEDD (2026-03)', 'RELLIS-3D', 'FIORD (2025-04)'))); print('ZEDD, RELLIS-3D and FIORD: in none of the training lists of the five models that we could read')


def faults():
    print('\nB. READINGS OF THE FAULTS, four given-up scenes, our own notes (experiments/X6_claim1). + = published depth too far, in ln')
    h, m = f'{X6}/fault_hunt/', f'{X6}/after_misfit/'
    stands(h+'walk_judge.md', '| Photos and poses, **no cloud** | 25.0 +- 2.8 | -45.8 +- 11.4 | -17.1 +- 2.7 |', '| Photos laid on the cloud (35,341 of them) | 25.3 +- 2.1 | -60.0 +- 5.9 | -19.6 +- 1.0 |'); a, b = (25.0, -45.8, -17.1), (25.3, -60.0, -19.6)
    print(f'walk, place of the lens against the published one, mm right, down, ahead: photos and poses alone {a}, length {math.hypot(*a):.0f}; photos laid on the cloud {b}, length {math.hypot(*b):.0f}')
    stands(m+'size.md', '| Walk 1 (at rest) | shift | -.048 | -.086 |', '| Walk 2 | shift | -.028 | -.024 |', '| Walk 3 | shift | -.030 | -.001 |', '**Mean of the three walking photos: median -.036, push -.037.** With time and read-out added: -.037 and -.037. With the shift found without the cloud (25, -46, -17): -.031 and -.034.', '| 55 views of the open walk [M] | .5 to 2.7 m | -.024 (.026)')
    stands(m+'review_numbers.md', '| Walk, mean of three | -.036 / -.037 | **-.033 / -.032** |', 'With it the mean of the three photos is -.030 / -.028.', '24 other views: -.019 / -.017 (spread .033)'); stands(m+'selfcal.md', '(Another 55 photos of the walk, read the other way round: .016 too near on average, .032 rms per photo.)', '| the filed places | -.027 (too near) | .031 | .063 |')
    stands(m+'ways.md', '| Walk, photo 1 (at rest) | (25, -46, -17) mm; (25, -60, -20) mm | +.086 / +.107; +.114 / +.131 | +.038 / +.061; +.049 / +.075 |', '| Walk, photo 2 | the same two | +.020 / +.017; +.028 / +.024 | +.019 / +.013; +.028 / +.019 |', '| Walk, photo 3 | the same two | +.030 / +.012; +.031 / +.002 | +.030 / +.007; +.030 / .000 |')
    W = np.mean([[.086, .107, .114, .131, .038, .061, .049, .075], [.020, .017, .028, .024, .019, .013, .028, .019], [.030, .012, .031, .002, .030, .007, .030, .000]], 0); flat = [.036, .037, .031, .034, .033, .032, .030, .028, *W[4:]]; one = [.048, .086, .028, .024, .030, .001, .053, .089, .028, .021, .019, -.015, .009, .13, .16, 0, .131]; views = [.024, .016, .019, .017, .027]
    stands(m+'review_numbers.md', '| Walk 1; 2; 3 | -.048 / -.086; -.028 / -.024; -.030 / -.001 | -.053 / -.089; -.028 / -.021; -.019 / +.015 |', 'The four notes give .009 (`selfcal`, its log), .05 to .09 (`size`), .04 to .13 (`ways`), .13 to .16 (`stable`)', "The largest come from the plan's own `change()`"); stands(m+'ways.md', '**A:** `change` of `x6_truth.py`')
    print(f'walk, published depth too near, mean of the three trial photos: {t(min(flat), 3)} to {t(max(flat), 3)} by three ways of reading, {t(min(W[:4]), 3)} to {t(max(W[:4]), 3)} by the measure of our plan (worked out here from the third note: '+', '.join(t(x, 3) for x in W[:4])+'; its other way: '+', '.join(t(x, 3) for x in W[4:])+f'); single photos, all notes: from {t(-min(one), 3)} too far to {t(max(one), 3)} too near, the photo at rest least certain; mean over other photos of the same walk, five readings: {t(min(views), 3)} to {t(max(views), 3)}')
    stands(h+'walk_judge.md', 'likeness 0.18 at the filed place, 0.01 at the true one; best at the filed place in 21 of 27 slow photos', '| Photo 3, lower end of the flanges | 140 up | 50 up | 50 up |', '10 to 11 ms plus a read-out of about 29 ms'); stands(h+'walk_docs.md', 'Known faults in the data, not named, a repaired version announced. The notice is gone'); print("walk, the makers' colours on their laser points: likeness to the photos .18 at the published place of the lens, .01 at the shifted one, best at the published place in 21 of 27 slow photos; photos 10 to 11 ms late; one place in the third photo stays about 50 px off after every correction")
    stands(m+'review_numbers.md', 'lens 4.4 +- 0.4 cm lower than filed (or a tilt of 0.18 +- 0.02 degrees; the pairs cannot tell)', '| lens 4.4 cm lower | **+.010, +.017, +.019** | +.005, +.014, +.013 |', '| tilt .2 degrees | +.008, +.015, +.015 | +.009, +.014, +.013 |', '30b0fa9f left 5 cm (likeness .50 as filed, .72 there), right 8 cm (.48 to .60)', '0044384a says nothing sure'); stands(h+'trucks_eyes.md', 'the same + one common height (5.0 +- 0.4 cm)'); stands('DECISIONS.md', "lead's own fit `code/x6_height_lead_check.py`: 4.39 [3.84, 4.97] cm, or a tilt of .19 [.15, .21] degrees")
    stands(f'{X6}/repair_trial/trucks.md', '| Paint: laser echo against photo brightness, left / right front | 5.8 / 3.1 (3 of 13 key frames) | 5.8 / 5.8 | 5.2 / 4.4 |', '| Paint, back cameras | none | 6.3 / none | 4.4 / 4.5 |', '| Two photos and motion, front | 5.5 / 2.6 | 5.2 / 2.8 | 4.1 / 1.9 |', '**One truck** [Q, makers\' paper]'); stands(f'{X6}/repair_trial/JUDGE.md', '5.0 to 5.9 left, 4.3 to 5.5 right')
    print('trucks, laser too low in the photo, cm: hand-read pairs 4.4 +- .4 and 5.0 +- .4, second program 4.39 [3.84, 4.97]; road paint 3.1 to 8 (front), 4.4 to 6.3 (back); two photos and the motion of the truck 1.9 to 5.5. All readings 1.9 to 8. A tilt of about .2 degrees fits the pairs as well; in one of the three scenes the pairs alone say nothing sure; one truck\ntrucks, published depth too far, three scenes: through 4.4 cm .010, .017, .019 (for a model that scatters .005 to .014); through a tilt of .2 degrees .008, .015, .015 (.009 to .014)')
    stands(f'{X6}/repair_trial/trucks.md', '13 key frames, upright edges: A 29, B 21, C -1 ms. Cameras differ by at most 5 ms'); stands(h+'trucks_judge.md', '| 30b0fa9f (16.0 m/s, -2.9 deg/s) | **+20 ms** (18 to 24)', '| 0044384a (2.1 m/s, 6.2 deg/s) | **+30 ms** (25 to 45)', '| 23160c4b (9.1 m/s, straight) | **0 ms** (-8 to +2)'); stands(h+'trucks_eyes.md', '0044384a **+45 ms**, 30b0fa9f **+23 ms**, 23160c4b **+1 ms**'); stands('DECISIONS.md', '+47, +15, +2 ms, left and right camera agree within 9 ms'); stands(m+'size.md', "the photo's median moves by at most .006, a place's by at most .005")
    print('trucks, photo later than its stamp, ms, three scenes: judge 0, 20, 30; hand-read pairs 1, 23, 45; second program 2, 15, 47; edges in 13 key frames -1, 21, 29. Effect on the depth of a place at most .005, no fixed sign')
    J = json.load(open(f'{ROOT}/{h}readers.json')); R = {k: {d['file']: d['verdict'] for d in v['drawings']} for k, v in J.items() if isinstance(v, dict) and 'drawings' in v}; seen = lambda v, w: len({f.split('__')[0] for f, x in v.items() if x in w}); same = len({tuple(sorted(v.items())) for v in R.values()}) == 1
    print(f'readers: {len(R)}, {"the same answers" if same else "NOT the same answers"}; '+'; '.join(f'{k}: laser in the wrong place on {sum(x == "wrong" for x in v.values())} of {len(v)} photos, from {seen(v, ("wrong",))} of {seen(v, ("wrong", "right"))} scenes' for k, v in R.items()))
    stands(f'{X6}/repair_trial/JUDGE.md', 'both sets must pass: **about 1.5% (0.1 to 8%)**', 'the full size of the repair is one more part under the root', '| Fault in all places | .004 |', '| **Middle case** | **.015** |', '| Share of places quite unknown | .08 |', 'The .015 rests on guesses: how many places are affected'); print('repair, made-up trials, a perfect repair: the test may run in about 1.5% (.1 to 8%); .004 if every place has the fault, .08 if their share is quite unknown'); stands(f'{X6}/OWNER_PAGE.md', 'the test had only about 1 chance in 8 to support the claim on both sets, and 2 in 3 to refute it on at least one'); stands(f'{X6}/ruler_check/ODDS.md', '| none | .020 | .18 | .13 | .12 | .13 | .68 | .66 | .63 | .66 |', '| none | .025 | .10 | .07 | .07 | .07 | .58 | .54 | .55 | .54 |', '| none | .53 | .68 | .68 | .68 |'); print('odds of the planned rule on redrawn exposed sets, FIORD on foot, no place lost: both sets pass .13 at a ruler bound of .020, .07 at .025; at least one refuted .68 at both')


def search():
    print('\nC. THE LATER SEARCH')
    stands('DECISIONS.md', '(70 ideas proposed in all)'); stands('context/driver/X10_fresh_ideas.md', '**six ideas, none worth a kill test as a new single-photo method'); n = [len(set(re.findall(rf'\bX{k}\.(\d+)\b', open(f'{ROOT}/context/driver/X{k}_ideas.md').read()))) for k in range(1, 10)]; print(f'ideas written down: {"+".join(map(str, n))} = {sum(n)} in nine lists, and 6 by fresh proposers: {sum(n)+6}')
    kind = {'rejected': ('killed', 'KILL'), 'stopped at its gate': ('stopped',), 'not shown': ('not shown', 'between', 'OPEN, not resolved'), 'not valid or not readable': ('not valid', 'not read', 'NOT READ for both encoders'), 'broken off unfinished, no result': ('STOPPED, NOT FINISHED',), 'missed both marks, a number only': ('number only',), 'description without a mark': ('described',)}; C = {}
    for r in map(json.loads, filter(str.strip, open(f'{ROOT}/EXPERIMENT_LEDGER.jsonl'))):
        if r['id'].startswith('X'): C.setdefault(next((k for k, v in kind.items() if r['status'] in v), 'met at least one mark, explains or opens another test only'), []).append(r['id'])
    print(f'tests in the ledger: {sum(map(len, C.values()))}'); [print(f'  {k}: {len(v)} ({", ".join(v)})') for k, v in C.items()]; print(f'in one line, {sum(map(len, C.values()))} tests: '+', '.join(f'{k} {len(v)}' for k, v in C.items())); stands('experiments/X8/K50/RESULT.md', '- Mark 1 (lower end at least .50) fails: .25.', '- Mark 2 (upper end at most .625) fails: .97.'); stands('EXPERIMENT_LEDGER.jsonl', '"status": "part A passed, B, C, D missed"', '"status": "Q1 passed; Q2, Q3 missed; Travel not shown; X1.7 killed"'); print('of the five that met a mark, two missed most of their others: X3.K23 (A met; B, C, D missed), X4.K1b (Q1 met; Q2, Q3 missed, one idea killed)')


def lists():
    print("\nD. THE PLAN'S LISTS, before any check of the depth"); q = x6_odds.sizes(x6_odds.RECORDINGS); print(f'truck places {sum(x6_odds.CELLS)} in {len(x6_odds.CELLS)} map cells from {len(q)} recordings (sum {sum(q)}, at most {max(q)} from one)'); stands(f'{X6}/PROTOCOL.md', '- **Trucks:** all 125 unpicked non-motorway scenes, 26 places.', '- **Wanderland:** 50 scenes in 31 capture groups'); print('scenes set aside for checking the laser, never used: trucks 125, Wanderland 50')


def drives():
    print('\nE. TABLE 1 WITH WHOLE DRIVES OF RELLIS-3D REDRAWN [P], computed after the score. Average of four against MetricAnything, unknown camera, sets equal, records of experiments/R2/gate1_records'); g = np.random.default_rng(20261224); A = {}
    for s, f in (('ZEDD', 'zedd'), ('RELLIS-3D', 'rellis'), ('FIORD', 'fiord')):
        P = {}
        for r in map(json.loads, gzip.open(f'{ROOT}/experiments/R2/gate1_records/{f}.jsonl.gz', 'rt')):
            if r['arm'] in ('ensemble/U', 'metricanything_pointmap/U'): P.setdefault(r['scene'], {}).setdefault(r['arm'], []).append(abs(r['e_med']))
        A[s] = {k: [np.mean(v[a]) for a in ('ensemble/U', 'metricanything_pointmap/U')] for k, v in P.items()}
    B = {s: np.array(list(v.values())) for s, v in A.items()}; D = {**B, 'RELLIS-3D': np.array([np.mean([v for k, v in A['RELLIS-3D'].items() if k.startswith(d+'_')], 0) for d in sorted({k.split('_')[0] for k in A['RELLIS-3D']})])}; f = lambda M: 100*(1-M[..., 0]/M[..., 1])
    for n, X in (('as in Table 1', B), ('whole drives of RELLIS-3D', D)):
        d = f(np.mean([np.einsum('ij,jk->ik', g.multinomial(len(x), np.full(len(x), 1/len(x)), size=200000)/len(x), x) for x in X.values()], 0)); print(f'{n}: units '+' + '.join(str(len(x)) for x in X.values())+f'; gain {f(np.mean([x.mean(0) for x in X.values()], 0)):.1f} [{np.percentile(d, 2.5):.1f}, {np.percentile(d, 97.5):.1f}]')


def main(argc: int, *argv: str) -> int:
    truth(); faults(); search(); lists(); drives(); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
