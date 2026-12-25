"""From the readers' answers to one word per set. The rule is SPEC.md, section 5.
usage: python count.py <key.json> <reader 1 csv> <reader 2 csv> <shift.py's json or -> <out json>
       python count.py try            made-up readers: how often does a good set get which word, how often a bad one?
Answer file: number,verdict,side,size,where    verdict: right, wrong, cannot say. Only if wrong: side = where the depth lies, seen from the thing in the photo: up, up-right, right, down-right, down, down-left, left, up-left, outward, inward, mixed; size = how far, in percent of the width of an enlarged box.
Several files of one reader (parts) can be given with commas between them."""
import csv
import json
import os
import sys

import numpy as np

SIDE = {'right': 0, 'down-right': 45, 'down': 90, 'down-left': 135, 'left': 180, 'up-left': 225, 'up': 270, 'up-right': 315, 'outward': 'outward', 'inward': 'inward', 'mixed': None}
WORDS = 'fits', 'does not fit, by a size that matters', 'does not fit, too little to matter', 'cannot be judged'; ENOUGH = .25; HERE = os.path.dirname(os.path.abspath(__file__))
SAYS = 'right', 'wrong', 'cannot say'


def near(a, b):
    """The same side: the same word, or directions within 45 degrees. 'mixed' is never the same."""
    return a is not None and b is not None and (a == b if isinstance(a, str) or isinstance(b, str) else abs((a-b+180) % 360-180) <= 45)


def weigher(s):
    """-> function: misfit -> share of the place part of set s, if every place were off like that. From size.json and along.json (own misfit in every place, 24 left-out photos). Between the measured px a straight line in log px, as in size.py; beyond them their last value holds."""
    get = lambda f: next(t for t in json.load(open(f'{HERE}/{f}')) if t['set'] == s); t, a, u = get('size.json'), get('along.json'), get('units.json'); P = 1, 2, 4, 8, 16, 32, 64, 96; f = lambda x, px, y: float(np.interp(np.log(x), np.log(px), y)/t['matters'])**2 if x > 0 else 0.
    push = lambda right, down: f(abs(down), P, t['turn push']['up_down'])+f(abs(right), P, t['turn push']['left_right'])

    def read(side, percent):
        """What a reader notes -> (px in the photo, share). A side is named to the nearest 45 degrees; the up-down part is the root mean square over the directions that the word covers: .97 of 'up', .71 of 'up-right', .22 of 'right'; the left-right part likewise."""
        x = percent/100*u['width']/9
        if isinstance(side, str):
            return x, f(x, a['px'], a['scatter'])
        c = lambda d: float(np.sqrt(.5+np.sin(np.pi/4)/(np.pi/2)*np.cos(np.deg2rad(2*d)))); return x, push(x*c(side), x*c(side-90))
    return read, push


def word(real, plants, controls, weigh, moves=None, common=None, size=None):
    """real: per photo the two answers (verdict, side, percent); plants: per planted drawing (true angle, times, answer 1, answer 2); controls: per exact made-up drawing the two answers; weigh: weigher(set); moves: per photo the program's move (px right, px down) or None, None as a whole if the program cannot read single photos of this set; common: up-down move (px) that lays the set's outlines best, None if not readable; size: px of size 1."""
    read, push = weigh; n = len(real); W = [i for i, (a, b) in enumerate(real) if a[0] == b[0] == 'wrong']; S = [i for i in W if near(real[i][0][1], real[i][1][1])]; pair = lambda *v: sum(sorted((a[0], b[0])) == sorted(v) for a, b in real)
    hit = [[p[2+i][0] == 'wrong' and near(p[2+i][1], p[0]) for p in plants] for i in (0, 1)]; found = [sum(x) for x in hit]; by = {t: sum(h[j] for h in hit for j, p in enumerate(plants) if p[1] == t) for t in (1, 2)}; alarm = [sum(c[i][0] == 'wrong' for c in controls) for i in (0, 1)]
    both, one = pair('right', 'right'), pair('right', 'cannot say'); proof = max(alarm) <= 2 and min(found) >= 2; sharp = proof and sum(found) >= 5 and by[1] >= 3; prog = common is None or abs(common) < size/2; X, Y = [], []
    for i in S:                                                   # size of a photo = mean of the two notes; its share = the larger of what the notes and what the program's move would give
        r = [read(*a[1:]) for a in real[i]]; X.append(np.mean([x for x, _ in r])); Y.append(max(np.mean([y for _, y in r]), push(*moves[i]) if moves and moves[i] else 0))
    share = max(float(np.mean(Y)), push(0, common) if common else 0) if S else None; w = WORDS[1 if share >= ENOUGH else 2] if len(S) >= 2 and proof else WORDS[0] if not W and both+one >= .6*n and sharp and prog else WORDS[3]
    return dict(word=w, photos=n, right_both=both, right_one_other_cannot_say=one, wrong_one_only=pair('right', 'wrong')+pair('wrong', 'cannot say'), wrong_both_same_side=len(S), wrong_both_other_sides=len(W)-len(S), cannot_say_both=pair('cannot say', 'cannot say'), px=float(np.median(X)) if S else None, share=share, planted_found=found, found_size_1_of_4=by[1], found_size_2_of_4=by[2], false_alarms=alarm, program_common_move=common)


def table(paths):
    R = {}
    for path in paths.split(','):
        for r in csv.DictReader(open(path)):
            v, s, x = [(r.get(k) or '').strip().lower() for k in ('verdict', 'side', 'size')]; n = r['number'].strip().zfill(3); assert v in SAYS and n not in R, r
            assert v != 'wrong' or (s in SIDE and float(x.rstrip('% ')) > 0), r; R[n] = (v, SIDE[s], float(x.rstrip('% '))) if v == 'wrong' else (v, None, None)
    return R


def judge(K, R, prog, U, T):
    """R: the two readers' answers by number; prog: shift.py's json or {}; U: units.json, T: shift_test.json, both by set. Single photos are read by the program only where it read a size 1 turn right in .8 or more of the left-out ones."""
    miss = [(i+1, k[f'r{i+1}']) for i in (0, 1) for k in K if k[f'r{i+1}'] not in R[i]]; assert not miss, f'answers missing: {miss}'
    ans = lambda k: tuple(R[i][k[f'r{i+1}']] for i in (0, 1)); C = [ans(k) for k in K if k['set'] == 'made-up' and k['role'] == 'real']; M = {(p['set'], p['id']): p['all']['move'] for p in prog.get('photos', [])}; o = {}
    for s in dict.fromkeys(k['set'] for k in K if k['set'] != 'made-up'):
        q = [k for k in K if k['set'] == s]; real = [k for k in q if k['role'] == 'real']; o[s] = word([ans(k) for k in real], [(k['fault']['direction'], k['fault']['times'], *ans(k)) for k in q if k['role'] == 'plant'], C, weigher(s), [M.get((s, k['id'])) for k in real] if T[s]['found turn 1'] >= .8 else None, prog.get('common', {}).get(s), U[s]['unit']['turn'])
    return o


def notes(K, R, U):
    """How true are the sizes that the readers note? Noted size over planted size, 'turn' faults that were found, all sets together. Printed only."""
    o = []
    for i in (0, 1):
        q = [(k, R[i][k[f'r{i+1}']]) for k in K if k['fault'] and k['set'] in U and k['fault']['kind'] == 'turn']; r = [a[2]/100*U[k['set']]['width']/9/(k['fault']['times']*U[k['set']]['unit']['turn']) for k, a in q if a[0] == 'wrong' and near(a[1], k['fault']['direction'])]; o.append(dict(found=len(r), of=len(q), noted_over_planted=float(np.median(r)) if r else None))
    return o


# ---- made-up readers ----
def answer(g, off, q, a, c, percent=0.):
    """One made-up reader on one drawing. off: None or the angle of the misfit, percent its size; q: chance to see it; a: chance of a false 'wrong' with a random side; c: chance of 'cannot say'. Sizes are noted with an error of a quarter."""
    if g.random() < c:
        return 'cannot say', None, None
    if off is not None and g.random() < q:
        return 'wrong', (off+45*g.choice([-1, 0, 1], p=[.1, .8, .1])) % 360, percent*np.exp(.25*g.normal())
    return ('wrong', 45*int(g.integers(8)), 4*np.exp(.25*g.normal())) if g.random() < a else ('right', None, None)


def odds(n, share, times, who, s='KITTI', runs=4000, seed=0, both=.03):
    """Shares of the four words. share of the places is off by `times` size 1 of set s; both: chance that a good photo misleads both readers to the same side (a moving car, a branch)."""
    g = np.random.default_rng(seed); q1, q2, a, c = who; q = {1: q1, 2: q2}; W = []; u = next(r for r in json.load(open(f'{HERE}/units.json')) if r['set'] == s); weigh = weigher(s); pc = lambda k: k*u['unit']['turn']/(u['width']/9)*100
    for _ in range(runs):
        real = []
        for _ in range(n):
            if g.random() < share:
                t = 90*int(g.integers(4)); real.append(tuple(answer(g, t, q[times], a, c, pc(times)) for _ in 'ab'))
            elif g.random() < both:
                t = 45*int(g.integers(8)); real.append((('wrong', t, 4.), ('wrong', t, 4.)))
            else:
                real.append(tuple(answer(g, None, 0, a, c) for _ in 'ab'))
        pl = [(t, k, *(answer(g, t, q[k], a, c, pc(k)) for _ in 'ab')) for k in (1, 1, 2, 2) for t in [int(g.choice([90, 270]))]]; co = [tuple(answer(g, None, 0, a, 0) for _ in 'ab') for _ in range(8)]; W.append(word(real, pl, co, weigh)['word'])
    return [round(W.count(w)/runs, 2) for w in WORDS]


WHO = {'careful': (.85, .97, .05, .05), 'middling': (.7, .9, .1, .15), 'as in the DDAD pilots': (.22, .97, .03, .15), 'finds nothing, false alarms': (0, 0, .42, .3), 'sees faults everywhere': (.9, .95, .5, .05), 'says right to all': (0, 0, 0, 0)}
CASES = {'good': (0, 1), 'every place off by size 1': (1, 1), 'half off by size 1': (.5, 1), 'quarter off by size 2': (.25, 2)}


def main(argc, *argv):
    if argv[1] == 'try':
        print('shares: '+' / '.join(WORDS))
        for w, p in WHO.items():
            for c, (share, t) in CASES.items():
                print(f'{w:28s}{c:28s}'+'   '.join(f'{s} n={n}: '+' / '.join(f'{x:.2f}' for x in odds(n, share, t, p, s)) for s, n in (('KITTI', 13), ('NYUv2', 5))), flush=True)
        return 0
    get = lambda f: {r['set']: r for r in json.load(open(f'{HERE}/{f}'))}; K = json.load(open(argv[1])); U = get('units.json'); R = [table(argv[2]), table(argv[3])]; o = judge(K, R, {} if argv[4] == '-' else json.load(open(argv[4])), U, get('shift_test.json')); o['notes'] = notes(K, R, U); json.dump(o, open(argv[5], 'w'), indent=1); [print(s, r) for s, r in o.items()]
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
