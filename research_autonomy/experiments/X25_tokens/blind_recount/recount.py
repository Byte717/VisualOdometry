"""Blind recount for X25 (Table 5 with fewer image tokens). Written from experiments/X25_tokens/SPEC.md and
experiments/X22_table5_uncut/SPEC.md only, before any result existed and without opening the judge.

usage: python recount.py <folder with *.jsonl> [six]
       six = leave DIODE out of everything (the rules' way out if a control fails with DIODE and holds without it).
             Without the word "six" the program takes that way by itself when the controls ask for it."""
import glob
import gzip
import json
import os
import sys

import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
MODELS = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2']
SHORT = dict(moge2='MoGe-2', metricanything_pointmap='MetricAnything', foundationgeo='FoundationGeo-1.1',
             unik3d='UniK3D-L', unidepth_v2='UniDepthV2-L')
LOCKED = ['delivery_area', 'pipes', 'terrace']
CONSTANT = .0407
REDRAWS = 10_000
OWN_SEED, OTHER_SEEDS = 925_001, [31_000 + 17*i for i in range(20)]
# what the "tokens" field must say: tokens for the MoGe-like models, the level for the two Uni models
ASKED = {m: dict(low=1200, mid=1800, top=3600) for m in ['moge2', 'metricanything_pointmap']}
ASKED['foundationgeo'] = dict(low=1200, mid=1800, top=2500)
ASKED['unik3d'] = ASKED['unidepth_v2'] = dict(low=0, mid=3, top=9)
FRAME_NAME = dict(W='WHOLE', L='CUT')


# ------------------------------------------------------------------ reading
def usable(r):
    return r['e'] is not None and np.isfinite(r['e']) and r['n'] > 0 and r['n'] >= .99*r['n_truth']


def read_published():
    d = np.load(f'{ROOT}/results/dimed_errors/errors_44runs.npz')
    runs = [str(x) for x in d['runs']]
    column = {}
    for m in MODELS:
        column[m, 'U'], column[m, 'K'] = runs.index(m), runs.index(m+'_withK')
    photos, published, place = {s: [] for s in SETS}, {}, {}
    for s, i, p, row in zip(d['ds'], d['fn'], d['pl'], d['E']):
        s, i, p = str(s), str(i), str(p)
        photos[s].append(i)
        if s == 'NYUv2':
            p = str(int(i.split('/')[-1])//8)
        if s == 'DDAD':
            p = str(int(i.split('/')[1])//80)
        place[s, i] = p
        for (m, c), j in column.items():
            published[s, i, m, c] = float(row[j])
    return runs, column, photos, published, place


def read_x22():
    out, lost = {}, set()
    for line in gzip.open(f'{ROOT}/results/x22/records.jsonl.gz', 'rt'):
        r = json.loads(line)
        if r['frame'] == 'W' and r['cam'] in 'UK' and r['model'] in MODELS:
            if usable(r):
                out[r['set'], r['id'], r['model'], r['cam']] = r['e']
            else:
                lost.add((r['set'], r['id'], r['model']))
    return out, lost


def read_new(folder, place):
    """err[set, id, model, frame, level, cam] = e, or None if the map is lost."""
    err, tokens, twice, other_place = {}, {}, [], 0
    files = sorted(glob.glob(f'{folder}/*.jsonl'))
    assert files, 'no *.jsonl in '+folder
    for f in files:
        for line in open(f):
            r = json.loads(line)
            assert not any(x in r['id'] for x in LOCKED), 'locked scene'
            k = (r['set'], r['id'], r['model'], r['frame'], r['level'], r['cam'])
            if k in err:
                twice.append(k)
                continue
            err[k] = r['e'] if usable(r) else None
            tokens[k] = r['tokens']
            other_place += r['place'] != place.get(k[:2])
    print(f'{len(files)} files, {len(err)} lines, {len(twice)} lines twice (the first is kept); lines whose place is not mine: {other_place}')
    return err, tokens, twice


# ------------------------------------------------------------------ controls
def controls(sets, photos, published, x22, err, tokens, twice):
    print(f'\nCONTROLS on {len(sets)} sets ({", ".join(sets)})')
    ok = {}

    # T1, T2: most tokens again, on every 20th photo, against the published errors (cut) and X22 (whole)
    for name, frame, old, against in [('T1', 'L', published, 'the published errors, cut photos (DIODE: its one frame)'),
                                      ('T2', 'W', x22, "X22's lines, whole photos (DIODE is not in X22)")]:
        good = True
        print(f' {name} most tokens against {against}: middle |difference|, all sets / worst set')
        for m in MODELS:
            for c in 'UK':
                per_set = {}
                for s in sets:
                    if name == 'T2' and s == 'DIODE':
                        continue
                    f = 'W' if s == 'DIODE' else frame
                    v = []
                    for i in photos[s]:
                        new = err.get((s, i, m, f, 'top', c))
                        if new is not None and (s, i, m, c) in old:
                            v.append(abs(new-old[s, i, m, c]))
                    per_set[s] = v
                everything = [x for v in per_set.values() for x in v]
                mid_set = {s: np.median(v) if v else np.inf for s, v in per_set.items()}
                worst = max(mid_set, key=mid_set.get)
                middle = np.median(everything) if everything else np.inf
                fine = middle <= .001 and mid_set[worst] <= .005
                good &= fine
                print(f'    {SHORT[m]:18s}{c}  {middle:.5f} / {mid_set[worst]:.5f} {worst:8s} n={len(everything)}  {"ok" if fine else "FAILS"}')
        ok[name] = good

    # T3: tokens as asked, and few against most tokens move the middle photo
    wrong = {}
    for k, t in tokens.items():
        if k[0] in sets and t != ASKED[k[2]][k[4]]:
            w = wrong.setdefault((k[2], k[4], t), 0)
            wrong[k[2], k[4], t] = w+1
    print(' T3 tokens asked for: '+('every line carries them' if not wrong else 'NOT as asked:'))
    for (m, l, t), n in wrong.items():
        print(f'    {SHORT[m]} {l}: {n} lines carry {t}, asked {ASKED[m][l]}')
    moves = True
    print('    few against most tokens, middle |difference| on the control photos, both frames (whole alone, cut alone); must be above .001')
    for m in MODELS:
        for c in 'UK':
            v = dict(W=[], L=[])
            for s in sets:
                for i in photos[s]:
                    for f in 'WL':
                        a, b = err.get((s, i, m, f, 'low', c)), err.get((s, i, m, f, 'top', c))
                        if a is not None and b is not None:
                            v[f].append(abs(a-b))
            both, w, l = (np.median(x) if x else 0 for x in (v['W']+v['L'], v['W'], v['L']))
            moves &= bool(both > .001)
            print(f'    {SHORT[m]:18s}{c}  {both:.4f} ({w:.4f}, {l:.4f})  {"ok" if both > .001 else "FAILS"}')
    ok['T3'] = moves and not wrong
    ok['T3 without the count of tokens'] = moves

    # T4: nothing missing, at most 1% of a set lost
    missing, extra, lost_photos = {}, 0, {s: set() for s in sets}
    expected = set()
    for s in sets:
        for k, i in enumerate(photos[s]):
            for m in MODELS:
                for f in ['W'] if s == 'DIODE' else ['W', 'L']:
                    for l in ['low'] + ['mid', 'top']*(k % 20 == 0):
                        for c in 'UKJ' if s == 'DIODE' else 'UK':
                            key = (s, i, m, f, l, c)
                            expected.add(key)
                            if key not in err:
                                missing[s, m, f, l, c] = missing.get((s, m, f, l, c), 0)+1
    for key, e in err.items():
        if key[0] in sets:
            extra += key not in expected
            if e is None:
                lost_photos[key[0]].add(key[1])
    print(f' T4 lines missing: {sum(missing.values())} of {len(expected)}; lines beyond the list: {extra} (not a fault); lines twice: {len(twice)}')
    for k, n in list(missing.items())[:20]:
        print('    missing', *k, n)
    share = {s: 100*len(lost_photos[s])/len(photos[s]) for s in sets}
    print('    photos lost in at least one line: '+', '.join(f'{s} {len(lost_photos[s])} of {len(photos[s])}' for s in sets))
    ok['T4'] = not missing and max(share.values()) <= 1
    all_hold = all(ok[t] for t in ['T1', 'T2', 'T3', 'T4'])
    print(' '+', '.join(f'{t} {"holds" if ok[t] else "FAILS"}' for t in ['T1', 'T2', 'T3', 'T4'])+f' -> {"ALL HOLD" if all_hold else "CONTROLS FAIL"}')
    if ok['T3 without the count of tokens'] and not ok['T3']:
        print(' (T3 fails only because of the tokens written in the lines; the errors do move)')
    return all_hold


# ------------------------------------------------------------------ the count
COLUMNS = [(f, l, c, x) for f in 'WL' for l in ['top', 'low'] for c in 'UK' for x in MODELS+['moge2+']]


def errors_of(s, i, published, x22, err):
    """|e| of one photo in every column, or None if one is not there."""
    row = []
    for f, l, c, x in COLUMNS:
        m = 'moge2' if x == 'moge2+' else x
        if l == 'low':
            e = err.get((s, i, m, 'W' if s == 'DIODE' else f, 'low', c))
        elif f == 'L' or s == 'DIODE':
            e = published[s, i, m, c]
        else:
            e = x22.get((s, i, m, c))
        if e is None:
            return None
        row.append(abs(e+CONSTANT) if x == 'moge2+' else abs(e))
    return row


def place_means(s, photos, place, out, published, x22, err, scenes):
    """places x columns: mean |e| of the photos of each place."""
    by = {}
    for i in photos[s]:
        if (s, i) in out:
            continue
        p = place[s, i]
        if scenes and s == 'DIODE':
            p = '/'.join(p.split('/')[:2])
        by.setdefault(p, []).append(errors_of(s, i, published, x22, err))
    return np.array([np.mean(by[p], axis=0) for p in sorted(by)])


VERDICTS = [('constant, K', 'K', 'moge2+', 'moge2')]
for _m in MODELS[1:]:
    VERDICTS += [(f'{SHORT[_m]}, U', 'U', _m, 'moge2'), (f'{SHORT[_m]}, U+', 'U', _m, 'moge2+'),
                 (f'{SHORT[_m]}, K', 'K', _m, 'moge2'), (f'{SHORT[_m]}, K+', 'K', _m, 'moge2+')]


def gain(size, f, l, c, a, b):
    A, B = size[..., COLUMNS.index((f, l, c, a))], size[..., COLUMNS.index((f, l, c, b))]
    return 100*(1-A/B)


def word(lo, hi):
    return 'ahead' if lo > 0 else 'behind' if hi < 0 else 'not shown'


def redrawn(tables, seed):
    """REDRAWS x columns: the size error over the sets, with the places of each set redrawn. One table of counts for all columns.
    The stream depends on the seed and the set only, so the groups share the redraws of the sets they share."""
    total = 0
    for s, t in tables.items():
        n = len(t)
        rng = np.random.default_rng([seed, SETS.index(s)])
        times = rng.multinomial(n, np.full(n, 1/n), size=REDRAWS)       # how often each place is drawn = n draws with replacement
        total = total + times@t/n
    return total/len(tables)


def judge(tables):
    """res[frame][verdict] = dict with gains, intervals, words, steadiness."""
    point = sum(t.mean(0) for t in tables.values())/len(tables)
    res = {f: {} for f in 'WL'}
    for seed in [OWN_SEED]+OTHER_SEEDS:
        size = redrawn(tables, seed)
        for f in 'WL':
            for name, c, a, b in VERDICTS:
                top, low = gain(size, f, 'top', c, a, b), gain(size, f, 'low', c, a, b)
                it, il, ic = (np.percentile(x, [2.5, 97.5]) for x in (top, low, low-top))
                if seed == OWN_SEED:
                    gt, gl = gain(point, f, 'top', c, a, b), gain(point, f, 'low', c, a, b)
                    res[f][name] = dict(top=(gt, *it), low=(gl, *il), change=(gl-gt, *ic), w_top=word(*it), w_low=word(*il),
                                        shown=word(*ic) != 'not shown', n_top=0, n_low=0, n_change=0)
                else:
                    r = res[f][name]
                    r['n_top'] += word(*it) == r['w_top']
                    r['n_low'] += word(*il) == r['w_low']
                    r['n_change'] += (word(*ic) != 'not shown') == r['shown']
    for f in 'WL':
        for r in res[f].values():
            r['changed'] = r['w_top'] != r['w_low']
            r['turned'] = {r['w_top'], r['w_low']} == {'ahead', 'behind'}
            r['steady'] = r['n_top'] >= 19 and r['n_low'] >= 19
    return res


def show(title, res, f):
    print(f'\n{FRAME_NAME[f]} photos, {title}')
    print(f'  {"":22s}{"gain at most tokens":>25s}  {"word":10s}{"seeds":>5s} {"gain at few tokens":>25s}  {"word":10s}{"seeds":>5s} {"change":>25s}  shown seeds')
    g = lambda x: f'{x[0]:+7.2f} [{x[1]:+6.2f}, {x[2]:+6.2f}]'
    for name, r in res[f].items():
        note = '  WORD CHANGES' if r['changed'] else ''
        note += ', TURNS ROUND' if r['turned'] else ''
        note += '' if r['steady'] else '  not steady: '+' and '.join(x for x, n in [('most', r['n_top']), ('few', r['n_low'])] if n < 19)
        print(f'  {name:22s}{g(r["top"]):>25s}  {r["w_top"]:10s}{r["n_top"]:3d}/20{g(r["low"]):>25s}  {r["w_low"]:10s}{r["n_low"]:3d}/20{g(r["change"]):>25s}  {"yes" if r["shown"] else "no":5s}{r["n_change"]:3d}/20{note}')
    ch = [n for n, r in res[f].items() if r['changed']]
    print(f'  marks: {len(ch)} of 17 change their word; {sum(res[f][n]["shown"] for n in ch)} of these with a shown change of the gain; {sum(res[f][n]["turned"] for n in ch)} turn round')


def changes(res, f):
    return {n: f'{r["w_top"]} -> {r["w_low"]}' for n, r in res[f].items() if r['changed']}


def written(ch):
    return '; '.join(f'{n} ({w})' for n, w in ch.items()) or 'none'


def firm_list(countings, f):
    """Firm: in every counting the word changes, ends at the same word, the change is shown, both words are steady."""
    firm, why_not = {}, {}
    for n, *_ in VERDICTS:
        rs = {title: res[f][n] for title, res in countings.items()}
        if not any(r['changed'] for r in rs.values()):
            continue
        faults = [f'no change of the word with {t}' for t, r in rs.items() if not r['changed']]
        if len({r['w_low'] for r in rs.values()}) > 1:
            faults.append('ends at different words')
        faults += [f'change of the gain not shown with {t}' for t, r in rs.items() if not r['shown']]
        faults += [f'a word not steady with {t} (most {r["n_top"]}/20, few {r["n_low"]}/20)' for t, r in rs.items() if not r['steady']]
        if faults:
            why_not[n] = faults
            continue
        starts = list(dict.fromkeys(r['w_top'] for r in rs.values()))
        start = starts[0] if len(starts) == 1 else ' / '.join(f'{r["w_top"]} ({t})' for t, r in rs.items())
        sizes = ', '.join(f'{r["change"][0]:+.1f} [{r["change"][1]:+.1f}, {r["change"][2]:+.1f}]' for r in rs.values())
        firm[n] = f'{start} -> {next(iter(rs.values()))["w_low"]}, change of the gain {sizes}'
    return firm, why_not


def sentence(countings, six, f):
    print(f'\n=== {FRAME_NAME[f]} photos')
    lists = {t: changes(r, f) for t, r in countings.items()}
    for t, ch in lists.items():
        print(f'  changed words, {t}: {len(ch)}: {written(ch)}')
    six_list = changes(six, f)
    if len(countings) > 1:
        print(f'  changed words, six sets without DIODE: {len(six_list)}: {written(six_list)}')
    firm, why_not = firm_list(countings, f)
    print(f'  firm changes: {len(firm)}'+''.join(f'\n    {n}: {w}' for n, w in firm.items()))
    for n, w in why_not.items():
        print(f'    not firm: {n}: '+'; '.join(w))
    counts = '; '.join(f'{len(ch)} of 17 words change, {sum(countings[t][f][n]["shown"] for n in ch)} of them with a shown change of the gain ({t})' for t, ch in lists.items())
    if firm:
        s = f'The tokens change verdicts: {"; ".join(f"{n} ({w})" for n, w in firm.items())}. [{counts}]'
    elif not any(lists.values()):
        s = 'No verdict changes.'
    else:
        s = f'Words change on the border: {counts}.'
    if any(set(ch) != set(six_list) for ch in lists.values()):
        s += ' Lists of changed words: '+' | '.join(f'{t}: {written(ch)}' for t, ch in lists.items())+f' | six sets without DIODE: {written(six_list)}.'
    elif any(ch != six_list for ch in lists.values()):
        s += f' (Without DIODE the same verdicts change, but between other words: {written(six_list)}.)'
    print(f'  SENTENCE {FRAME_NAME[f]}: {s}')


def main(argc: int, *argv: str) -> int:
    assert argc >= 2, __doc__
    six_only = argc > 2 and argv[2] == 'six'
    runs, column, photos, published, place = read_published()
    print('runs in the file of published errors:', ', '.join(runs))
    print('taken:', ', '.join(f'{m} {c} = {runs[j]}' for (m, c), j in column.items()))
    print('photos:', ', '.join(f'{s} {len(photos[s])}' for s in SETS))
    x22, x22_lost = read_x22()
    err, tokens, twice = read_new(argv[1], place)
    known = {(s, i) for s in SETS for i in photos[s]}
    strange = {k[:2] for k in err if k[:2] not in known}
    print(f'photos in the records that are not in the list of Table 5: {len(strange)}')

    without = [s for s in SETS if s != 'DIODE']
    if six_only:
        hold = controls(without, photos, published, x22, err, tokens, twice)
        print('\nDIODE is left out for all, as asked by the word "six".')
    else:
        hold = controls(SETS, photos, published, x22, err, tokens, twice)
        if not hold:
            hold = controls(without, photos, published, x22, err, tokens, twice)
            if hold:
                six_only = True
                print('\nA control fails with DIODE and all hold without it: DIODE IS LEFT OUT FOR ALL; the six sets of X22 are judged.')
    if not hold:
        print('\nCONTROLS FAIL: BY THE RULES THERE IS NO VERDICT. What follows is only the arithmetic, as if they held.')
    sets = without if six_only else SETS

    # a photo lost once is left out for all; a photo with a line missing cannot be counted and is left out too
    lost = {k[:2] for k, e in err.items() if e is None and k[0] in sets} | {k[:2] for k in x22_lost if k[0] in sets}
    broken = {(s, i) for s in sets for i in photos[s] if (s, i) not in lost and errors_of(s, i, published, x22, err) is None}
    print(f'\nleft out for all: {len(lost)} lost photos, {len(broken)} photos with a missing line')
    for s, i in sorted(lost | broken)[:20]:
        where = [' '.join(k[2:]) for k, e in err.items() if e is None and k[:2] == (s, i)]
        print('   ', s, i, '| lost in: '+', '.join(where) if where else '| lost in X22 or line missing')
    out = lost | broken

    def tables(which, scenes=False):
        return {s: place_means(s, photos, place, out, published, x22, err, scenes) for s in which}

    six_tables = tables(without)
    six = judge(six_tables)
    print('places:', ', '.join(f'{s} {len(t)}' for s, t in six_tables.items()), end='')
    if six_only:
        print()
        countings = {'six sets without DIODE': six}
    else:
        scans, scenes = tables(SETS), tables(SETS, True)
        print(f', DIODE {len(scans["DIODE"])} scans or {len(scenes["DIODE"])} scenes')
        countings = {'DIODE by scans': judge(scans), 'DIODE by scenes': judge(scenes)}
    for f in 'WL':
        for t, r in countings.items():
            show(t if six_only else 'seven sets, '+t, r, f)
        if not six_only:
            show('six sets without DIODE', six, f)
    print()
    print('SUMMARY'+('' if hold else ' (no verdict: controls fail; arithmetic only)'))
    for f in 'WL':
        sentence(countings, six, f)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
