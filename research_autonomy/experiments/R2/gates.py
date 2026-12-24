"""Registered decision tables. usage: python gates.py gate1 <arms.jsonl...> <out.json> | gate2 <labels.jsonl...> <out.json>
|e| is averaged within a site, then over sites, then equally over families. Sites are resampled within family (2,000 draws)."""
import collections
import json
import sys

import numpy as np


def load(ps, key):
    d = collections.defaultdict(lambda: collections.defaultdict(dict)); fail = collections.Counter()
    for p in ps:
        for r in map(json.loads, open(p)):
            if r.get('fail'):
                fail[r['arm']] += 1; continue
            d[r['family']][r['scene']].setdefault(r['arm'], []).append((abs(r['e_med']), r['rel'], r['al'], r['e_med'], r['d1']))
    return d, fail


def table(d, base, seed=0, n=2000):
    rng = np.random.default_rng(seed); fam = sorted(d); arms = sorted({a for f in d.values() for s in f.values() for a in s}); out = {}
    X = {f: {a: np.array([np.mean(s[a], 0) for s in d[f].values()]) for a in arms} for f in fam}; idx = {f: rng.integers(0, len(d[f]), (n, len(d[f]))) for f in fam}
    for a in arms:
        o = {}
        for f in fam:
            x, b = X[f][a], X[f][base]; g = 1-x[idx[f], 0].mean(1)/b[idx[f], 0].mean(1); e = np.concatenate([[t[3] for t in s[a]] for s in d[f].values()])
            o[f] = dict(sites=len(x), images=len(e), abs_e=float(x[:, 0].mean()), rel=float(x[:, 1].mean()), aligned=float(x[:, 2].mean()), d1=float(x[:, 4].mean()), bias=float(e.mean()), sd=float(e.std()), gain=[100*float(v) for v in (1-x[:, 0].mean()/b[:, 0].mean(), *np.percentile(g, [2.5, 97.5]))])
        for k, c in (('abs_e', 0), ('rel', 1)):
            m = np.mean([X[f][a][idx[f], c].mean(1) for f in fam], 0); mb = np.mean([X[f][base][idx[f], c].mean(1) for f in fam], 0); p = np.mean([X[f][a][:, c].mean() for f in fam]); pb = np.mean([X[f][base][:, c].mean() for f in fam])
            o['ALL '+k] = dict(value=float(p), gain=[100*float(v) for v in (1-p/pb, *np.percentile(1-m/mb, [2.5, 97.5]))])
        out[a] = o
    return out


def main(argc, *argv):
    kind, ps, dst = argv[1], argv[2:-1], argv[-1]; d, fail = load(ps, kind); t = table(d, 'metricanything_pointmap/U' if kind == 'gate1' else 'L1'); json.dump(dict(table=t, failures=fail), open(dst, 'w'), indent=1)
    for a, o in t.items():
        print(f'== {a}'); [print(f'   {f:16s}', ' '.join(f"{k}={v:.3f}" if isinstance(v, float) else f'{k}={v}' for k, v in q.items() if k != 'gain'), 'gain %.1f [%.1f, %.1f]' % tuple(q['gain'])) for f, q in o.items()]
    print('failures', dict(fail))
    if kind == 'gate1':
        e, c = t['ensemble/U'], t['MA with UniK3D focal/U']; g = e['ALL abs_e']['gain']; worst = min(q['gain'][0] for f, q in e.items() if not f.startswith('ALL'))
        print('GATE 1:', 'FAIL' if worst < -5 or g[0] <= 0 or (g[0] < 8 and g[1] > 0) else 'PASS' if g[1] > 0 else 'INCONCLUSIVE', 'gain', g, 'worst family', worst, 'control share', c['ALL abs_e']['gain'][0]/g[0])
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
