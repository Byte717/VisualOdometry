"""Correction audit for Block C1 (amendment 4, ruling C). Explains a result; it cannot change a verdict or lead to a rescaled model.
applied a = e_new - e_old (mean over seeds); needed n = -e_old. Sites count equally within a set, images equally within a site.
usage: python c1_audit.py <out json> <run result dir per seed, comma separated>   |   python c1_audit.py selftest"""
import collections
import json
import sys

import numpy as np

import c1_score as c


def table(R):
    w = collections.Counter(r['site'] for r in R); return np.array([(-r['old'], r['new'].mean()-r['old'], 1/len(w)/w[r['site']]) for r in R])


def line(n, a, w):
    """slope and correlation of applied on needed, weighted, about the weighted means."""
    w = w/w.sum(); x, y = n-(w*n).sum(), a-(w*a).sum(); sx, sy, sxy = (w*x*x).sum(), (w*y*y).sum(), (w*x*y).sum(); return dict(slope=float(sxy/sx), corr=float(sxy/np.sqrt(sx*sy)) if sx*sy > 0 else 0.)


def audit(D, draws=2000):
    """Per set, then pooled: the family-average part (one point per set) and the within-family part (each set about its own mean)."""
    T = {f: table(R) for f, R in D.items()}; o = {}; mu = {f: ((t[:, 2]*t[:, 0]).sum(), (t[:, 2]*t[:, 1]).sum()) for f, t in T.items()}; err = lambda q: float(np.mean([(T[f][:, 2]*abs(q(f, T[f])-T[f][:, 0])).sum() for f in T])); base = err(lambda f, t: 0*t[:, 1]); g = np.random.default_rng(0)
    for f, t in T.items():
        s = collections.defaultdict(list); [s[r['site']].append(i) for i, r in enumerate(D[f])]; s = list(s.values()); B = [line(*t[np.concatenate([s[j] for j in g.integers(len(s), size=len(s))])].T) for _ in range(draws)] if len(s) > 2 else []
        o[f] = dict(sites=len(s), needed_mean=float(mu[f][0]), applied_mean=float(mu[f][1]), **line(*t.T), slope_ci=[float(v) for v in np.percentile([b['slope'] for b in B], [2.5, 97.5])] if B else None, corr_ci=[float(v) for v in np.percentile([b['corr'] for b in B], [2.5, 97.5])] if B else None)
    m = np.array(list(mu.values())); W = np.concatenate([np.c_[t[:, 0]-mu[f][0], t[:, 1]-mu[f][1], t[:, 2]] for f, t in T.items()])
    return dict(sets=o, family_average=dict(sets=len(m), **line(m[:, 0], m[:, 1], np.ones(len(m)))), within_family=line(*W.T), error=dict(moge2=base, full=err(lambda f, t: t[:, 1]), family_average_only=err(lambda f, t: mu[f][1]+0*t[:, 1]), within_family_only=err(lambda f, t: t[:, 1]-mu[f][1])))


def main(argc, *argv):
    if argv[1] == 'selftest':
        g = np.random.default_rng(0); mk = lambda h: {f'f{k}': [dict(id=i, site=i//3, old=(e := b+g.normal(0, .15)), new=np.array([e+h(b, e)])) for i in range(300)] for k, b in enumerate(np.linspace(-.3, .3, 7))}
        for name, h, fam, win in (('offsets only', lambda b, e: -b, 1, 0), ('within only', lambda b, e: -(e-b), 0, 1), ('half of everything', lambda b, e: -.5*e, .5, .5), ('noise', lambda b, e: g.normal(0, .05), 0, 0)):
            r = audit(mk(h), 20); print(name, r['family_average'], r['within_family'], r['error']); assert abs(r['family_average']['slope']-fam) < .1 and abs(r['within_family']['slope']-win) < .1
        print('ok'); return 0
    runs = argv[2].split(','); G = c.rows([f'{d}/gate.jsonl' for d in runs], lambda r: r['role'] == 'gate'); P = lambda S: {s: c.rows([f'{d}/panel/{s}.jsonl' for d in runs], lambda r: True)[s] for s in S}; o = dict(gate=audit(G), bench=audit(P(c.SETS)), fresh=audit(P(c.FRESH))); json.dump(o, open(argv[1], 'w'), indent=1); r = lambda v: {a: round(b, 3) if isinstance(b, float) else [round(x, 2) for x in b] if isinstance(b, list) else b for a, b in v.items()}
    for k, v in o.items():
        [print(k, '|', f, r(q)) for f, q in v['sets'].items()]; print(k, 'family average', r(v['family_average']), 'within family', r(v['within_family']), '\n   |e|', r(v['error']))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
