"""K40 (X4.3): does Depth Pro 2's focal, as half of the camera vote, lower the ensemble's size error? Rules: experiments/X4/K40/AMENDMENT_1.md, open choices: NOTES.md there.
usage: python x4_focal.py selftest
       python x4_focal.py score <truth.jsonl> <blind index.jsonl> <folder with depthpro2 and depthpro2_withK> <out.json>      ONE look
All errors are natural logs: e > 0 means too far, f and q > 0 mean focal too long. New error = e + .5 (q - f). Example: e = .20, f = .10, q = -.04 gives .13."""
import hashlib
import json
import os
import sys
import tempfile

import numpy as np

DEV = {'iBims-1': (50, 50), 'NYUv2': (55, 55), 'DDAD': (25, 50), 'KITTI': (14, 28), 'DIODE': (10, 30), 'ETH3D': (5, 20), 'HAMMER': (4, 24)}      # sites and photos of the dev half: 163 and 257
RUNS = ('depthpro2', 'depthpro2_withK')
DRAWS = 10000


# ---------------- reading
def rows(path, key, want):
    """{id: row} of the wanted photos. The id is cut out of the text; a line that is not wanted is never parsed."""
    L = [(l.split(f'"{key}": "', 1)[1].split('"', 1)[0], l) for l in open(path)]; L = [(i, json.loads(l)) for i, l in L if i in want]
    if not len(L) == len(dict(L)) == len(want):
        raise SystemExit(f'STOP {path}: {len(L)} rows for {len(want)} photos')
    return dict(L)


def read(truth, index, runs):
    I = [r for r in (json.loads(l) for l in open(index) if '"half": "dev"' in l) if r['family'] in DEV]; ids = [r['id'] for r in I]; fam = np.array([r['family'] for r in I]); site = np.array([r['scene'] for r in I])
    have = {s: (len(set(site[fam == s])), int((fam == s).sum())) for s in DEV}
    if have != DEV or len(set(ids)) != len(ids):
        raise SystemExit(f'STOP dev half is not the expected one: {have}')
    T = rows(truth, 'id', set(ids)); P = [{f'{s}/{k}': r for s in DEV for k, r in rows(f'{runs}/{m}/{s}.jsonl', 'filename', {i.split('/', 1)[1] for i in ids if i.startswith(s+'/')}).items()} for m in RUNS]
    x = np.array([(T[i]['e_ens'], T[i]['ln_f'], P[0][i]['metric_scale'], P[1][i]['metric_scale']) for i in ids], float)
    with np.errstate(all='ignore'):
        e, f, q = x[:, 0], x[:, 1], np.log(x[:, 3])-np.log(x[:, 2])
    if not np.isfinite([e, f, q]).all():
        raise SystemExit(f'STOP missing value: {[i for i, ok in zip(ids, np.isfinite([e, f, q]).all(0)) if not ok]}')
    return fam, site, e, f, q


# ---------------- statistics
def weights(fam, site):
    """(1 + DRAWS) x photos. Row 0 is the data, every other row one draw of the sites within each set. A set adds up to 1: sites equal, photos equal within a site."""
    g = np.random.default_rng(0); W = np.zeros((DRAWS+1, len(fam)))
    for s in DEV:
        j = np.flatnonzero(fam == s); n, k = np.unique(site[j], return_inverse=True); n = len(n); C = np.vstack([np.ones(n), g.multinomial(n, np.full(n, 1/n), DRAWS)]); W[:, j] = (C/n/np.bincount(k))[:, k]
    return W


def const(x, W, fam, s):
    """Per row of W the constant for set s that makes mean |x + c| smallest on the other six sets: minus their weighted median (the lower one in a tie)."""
    o = np.argsort(x, kind='stable'); C = np.cumsum(W[:, o]*(fam[o] != s), 1); return -x[o][np.argmax(C >= C[:, -1:]/2-1e-9, 1)]


def means(x, W, fam, own=False):
    """(1 + DRAWS) x sets: mean |x|, or mean |x + c| with each set's own constant."""
    return np.stack([(W[:, fam == s]*abs(x[fam == s]+(const(x, W, fam, s)[:, None] if own else 0))).sum(1) for s in DEV], 1)


def gain(A, B):
    """[value, lower, upper] of the cut from A to B in %, sets equal. Example: .10 to .09 is 10."""
    g = 100*(1-B.mean(1)/A.mean(1)); return [float(g[0]), *map(float, np.percentile(g[1:], [2.5, 97.5]))]


def marks(r):
    """The three PASS marks, then KILL."""
    a, b = r['gain'], r['own_constant']; return [a[0] >= 5 and a[1] > 0, b[0] >= 5 and b[1] > 0, min(v[2] for v in r['sets'].values()) >= -5], a[0] < 2 and a[2] < 5


def arm(e, new, W, fam):
    A, B = means(e, W, fam), means(new, W, fam); r = dict(gain=gain(A, B), own_constant=gain(means(e, W, fam, True), means(new, W, fam, True)), sets={s: [float(a), float(b), float(100*(1-b/a))] for s, a, b in zip(DEV, A[0], B[0])}); r['pass_marks'], r['kill'] = marks(r); return r


def score(truth, index, runs, out, say=print):
    if os.path.exists(out):
        raise SystemExit('STOP K40 has been scored: one look')
    fam, site, e, f, q = read(truth, index, runs); W = weights(fam, site); o = dict(photos=len(e), sites=sum(n for n, _ in DEV.values()))
    for name, x in (('true_focal', 0*f), ('borrowed_focal', q)):                                     # the true focal comes first
        r = o[name] = arm(e, e+.5*(x-f), W, fam); say(name, '| gain %.1f [%.1f, %.1f]' % tuple(r['gain']), '| own constants %.1f [%.1f, %.1f]' % tuple(r['own_constant']), '| sets', {s: round(v[2], 1) for s, v in r['sets'].items()}, '| marks 1, 2, 3', r['pass_marks'])
    o['can_pass'] = all(o['true_focal']['pass_marks']); b = o['borrowed_focal']; o['verdict'] = 'PASS' if o['can_pass'] and all(b['pass_marks']) else 'KILL' if b['kill'] else 'not shown'
    c = o['focal_cut'] = gain(means(f, W, fam), means(.5*(f+q), W, fam)); o['closes_X2.12'] = c[0] < 10 and c[2] < 25
    say('K40:', o['verdict'], '| could pass:', o['can_pass'], '| focal cut %.1f [%.1f, %.1f]' % tuple(c), '| closes X2.12:', o['closes_X2.12'])
    o['sha256'] = {p: hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in (truth, index, *(f'{runs}/{m}/{s}.jsonl' for m in RUNS for s in DEV), __file__)}
    with open(out, 'x') as h:
        json.dump(o, h, indent=1)
    return o


# ---------------- self test, made-up data only
def write(d, fam, site, e, f, q, edit=None):
    """Files in the form of b_panel.py and of the published runs. Lines that must not be read cannot be parsed. edit = (file, change of its list of lines)."""
    os.makedirs(d); bad = '"DO NOT READ'; F = {'truth': [], 'index': []}; [F.setdefault(f'{m}/{s}', []) for m in RUNS for s in DEV]
    for n, (s, p, a, b, c) in enumerate(zip(fam, site, e, f, q)):
        name = f'{p}/{n:03d}'; size = 1+n % 3; row = lambda i, half: f'{{"id": "{i}", "family": "{s}", "scene": "{p}", "half": "{half}", '
        F['index'] += [row(f'{s}/{name}', 'dev')+'"stage1": false}', row(f'{s}/{name}j', 'judge')+bad]; F['truth'] += [json.dumps(dict(id=f'{s}/{name}', e_ens=a, n=9, ln_f=b)), f'{{"id": "{s}/{name}j", {bad}']
        for m, v in zip(RUNS, (size, size*np.exp(c))):
            F[f'{m}/{s}'] += [json.dumps(dict(filename=name, metric_scale=float(v))), f'{{"filename": "{name}j", {bad}']
    F['index'].append('{"id": "ZEDD/a", "family": "ZEDD", "scene": "a", "half": "dev"}'); F['truth'].append('{"id": "ZEDD/a", '+bad)
    if edit:
        F[edit[0]] = edit[1](F[edit[0]])
    for k, L in F.items():
        os.makedirs(os.path.dirname(f'{d}/{k}'), exist_ok=True); open(f'{d}/{k}.jsonl', 'w').writelines(l+'\n' for l in L)
    return f'{d}/truth.jsonl', f'{d}/index.jsonl', d, f'{d}/out.json'


def plain(x, fam, site):
    """Mean |x| with plain loops: photos, then sites, then sets."""
    return np.mean([np.mean([np.mean([abs(v) for v, a, b in zip(x, fam, site) if (a, b) == (s, p)]) for p in set(site[fam == s])]) for s in DEV])


def selftest():
    sys.dont_write_bytecode = True; import b_score
    g = np.random.default_rng(1); fam = np.repeat(list(DEV), [p for _, p in DEV.values()]); site = np.concatenate([[f'p{k}' for k in [*range(n), *g.integers(n, size=p-n)]] for n, p in DEV.values()]); N = len(fam); ham = fam == 'HAMMER'
    s, f = g.normal(0, .05, N), g.normal(0, .15, N); e = s+f; quiet = lambda *a: None
    with tempfile.TemporaryDirectory() as t:
        run = lambda name, *w, edit=None: score(*write(f'{t}/{name}', fam, site, *w, edit), say=quiet)
        W = weights(fam, site); r = arm(e, e+.5*(f-f), W, fam); assert r['gain'] == r['own_constant'] == [0, 0, 0] and all(v[2] == 0 for v in r['sets'].values()); print('q = f: exactly 0')
        r = run('same', e, f, f); assert r['verdict'] == 'KILL' and r['closes_X2.12'] and max(map(abs, r['borrowed_focal']['gain']+r['focal_cut'])) < 1e-9; print('q = f through files:', r['verdict'], 'closes X2.12')
        r = run('mirror', e, f, -f); want = 100*(1-plain(s, fam, site)/plain(e, fam, site)); half = 100*(1-plain(s+.5*f, fam, site)/plain(e, fam, site)); assert r['verdict'] == 'PASS' and not r['closes_X2.12'] and abs(r['borrowed_focal']['gain'][0]-want) < 1e-9 and abs(r['true_focal']['gain'][0]-half) < 1e-9 and np.allclose(r['focal_cut'], 100); print('q = -f: %.1f by plain loops, %.1f by the script,' % (want, r['borrowed_focal']['gain'][0]), r['verdict'])
        b_score.ALPHA = 5; old = b_score.boot([dict(family=a, scene=b) for a, b in zip(fam, site)], e, s, DRAWS); new = r['borrowed_focal']['gain']; print('interval by b_score.boot', old, 'by the script', np.round(new, 2)); assert max(abs(np.subtract(old, new))) < .5
        e2, f2, q2 = np.where(ham, .2+s, e), np.where(ham, -.2, f), np.where(ham, -.2, -f); r = run('conflict', e2, f2, q2); assert all(r['borrowed_focal']['pass_marks']) and r['true_focal']['pass_marks'] == [True, True, False] and r['verdict'] == 'not shown'; print('true focal hurts HAMMER, borrowed one passes all marks:', r['verdict'])
        r = run('constant', s+.2, f, f-.4); assert r['borrowed_focal']['pass_marks'] == [True, False, True] and max(map(abs, r['borrowed_focal']['own_constant'])) < 1e-9 and r['verdict'] == 'not shown'; print('only a constant is removed: gain %.1f, with own constants 0,' % r['borrowed_focal']['gain'][0], r['verdict'])
        r = run('oneset', np.where(ham, .2+s, e), f, np.where(ham, f+.1, -f)); assert r['borrowed_focal']['pass_marks'] == [True, True, False] and r['verdict'] == 'not shown'; print('one set worse:', r['verdict'])
        for x in (e, e2+.1):                                                                           # constants against trying every candidate
            for z in DEV:
                j = fam != z; c = const(x, W, fam, z)
                for k in (0, 1, 2, DRAWS):
                    loss = lambda v: (W[k, j]*abs(x[j]+v)).sum(); assert loss(c[k]) <= min(loss(-v) for v in x[j])+1e-12
        print('constants: same as trying every value')
        R = lambda a, b, c: marks(dict(gain=a, own_constant=b, sets=dict(x=[1, 1, c]))); G = [5, .1, 9]; T, F = True, False
        assert R(G, G, -5) == ([T, T, T], F) and R([4.9, .1, 9], G, 0) == ([F, T, T], F) and R(G, [5, 0, 9], 0) == ([T, F, T], F) and R(G, G, -5.1) == ([T, T, F], F) and R([1.9, -2, 4.9], G, 0)[1] and not R([1.9, -2, 5], G, 0)[1] and not R([2, -1, 4.9], G, 0)[1]; print('edges of the marks: right')
        def put(k, v):
            return lambda L: [json.dumps({**json.loads(L[0]), k: v})]+L[1:]
        E = dict(no_e=('truth', put('e_ens', None)), no_f=('truth', put('ln_f', None)), nan_e=('truth', put('e_ens', np.nan)), truth_row=('truth', lambda L: L[2:]), twice=('truth', lambda L: L[:1]+L), index_row=('index', lambda L: L[2:]), run_row=('depthpro2_withK/KITTI', lambda L: L[2:]), **{f'scale{i}': (f'{RUNS[i % 2]}/HAMMER', put('metric_scale', v)) for i, v in enumerate((None, None, 0, 0, -1, np.nan))})
        for k, x in E.items():
            try:
                run(k, e, f, f, edit=x)
            except SystemExit as m:
                assert str(m).startswith('STOP') and not os.path.exists(f'{t}/{k}/out.json'); continue
            raise AssertionError(k)
        print(len(E), 'files with a missing or doubled value: all stopped')
        try:
            score(f'{t}/same/truth.jsonl', f'{t}/same/index.jsonl', f'{t}/same', f'{t}/same/out.json', quiet); raise AssertionError('second look')
        except SystemExit:
            print('second look: refused')
    print('ok'); return 0


def main(argc, *argv):
    if argc == 2 and argv[1] == 'selftest':
        return selftest()
    if argc == 6 and argv[1] == 'score':
        score(*argv[2:]); return 0
    print(__doc__); return 2


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
