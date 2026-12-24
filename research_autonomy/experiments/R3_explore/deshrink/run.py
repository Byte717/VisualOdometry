"""usage: run.py dev | judge"""
import json, sys, collections
import numpy as np
from test import *

half = sys.argv[1]
out = main(half)
# one judge() look per idea, plus one per required control
JUDGE = {'em2 disagreement': ('error-model-2', 'main: k s^2 (m-mu), clip .15'), 'constant': ('error-model-2', 'control: constant offset (also contrarian-1 constant)'),
         'stretch (no s2)': ('error-model-2', 'control: fixed slope without s^2 (also contrarian-1 control a)'), 'em2 shuffled v': ('error-model-2', 'control: s^2 shuffled'),
         'c1 disagreement': ('contrarian-1', 'main: k v (p-mu0), clip .4'), 'c1 shuffled v': ('contrarian-1', 'control: v shuffled'),
         'd16 stretch by type': ('driver-16', 'main: stretch per scene type'), 'd16 const by type': ('driver-16', 'control: constant shift per scene type'),
         'ws3 curve': ('weak-supervision-3', 'main: softplus curve'), 'ws3 constant': ('weak-supervision-3', 'control: constant'), 'ws3 linear': ('weak-supervision-3', 'control: linear in u')}
res = {'slopes': out.pop('slopes'), 'methods': {}}
for name, d in out.items():
    if half == 'judge' and name in JUDGE:
        r = lib.judge(*JUDGE[name][:1], d['base'], d['new'], JUDGE[name][1])
    elif half == 'judge':
        continue   # focus-tag variant is secondary and stays on dev
    else:
        r = lib.compare(d['base'], d['new'])
    res['methods'][name] = dict(r, params=d['params'])
    show(name, r)
    print('    params', {k: {a: (round(b, 3) if b is not None else b) for a, b in v.items()} for k, v in d['params'].items()})


def noham(E, emptyonly=False):
    return {k: v for k, v in E.items() if not (k[0] == 'HAMMER' and ('naked' in k[2] or not emptyonly))}


# HAMMER sensitivity: refit and score without it. On judge these are logged looks, only where an idea's text requires them.
rows = [r for r in ROWS if r['fam'] != 'HAMMER']; fams = [f for f in FAMS if f != 'HAMMER']
for name, idea in (('em2 disagreement', 'error-model-2'), ('c1 disagreement', 'contrarian-1')):
    fit, kw = METHODS[name]
    b, n, par = lofo(fit, half, fams=fams, rows=rows); b, n = keyed(b), keyed(n)
    r = lib.judge(idea, b, n, 'control: HAMMER removed from fit and score') if half == 'judge' else lib.compare(b, n)
    res['methods'][name+' | HAMMER removed'] = dict(r, params=par); show(name+' no-HAMMER', r)
    if name == 'c1 disagreement':
        d = out[name]; b, n = noham(d['base'], True), noham(d['new'], True)
        r = lib.judge(idea, b, n, 'control: score without HAMMER empty tables') if half == 'judge' else lib.compare(b, n)
        res['methods'][name+' | without empty tables in score'] = r; show(name+' no empty', r)
# pack-only leave-one-family-out (error-model-2 step 2), dev only
if half == 'dev':
    for name in ('em2 disagreement', 'stretch (no s2)', 'constant'):
        b, n, par = lofo(METHODS[name][0], half, fams=PACKF)
        r = lib.compare(keyed(b), keyed(n)); res['methods'][name+' | step2 pack only'] = dict(r, params=par); show(name+' step2', r)
        print('    params', par)
    G = []
    for s in range(20):
        shuffled(s)
        b, n, _ = lofo(METHODS['c1 shuffled v'][0], half); G.append(lib.compare(keyed(b), keyed(n), draws=2)['macro']['gain_pct'])
    res['shuffle20_dev'] = G; print('shuffled-v gain over 20 seeds: median %.2f range %.2f %.2f' % (np.median(G), min(G), max(G)))
json.dump(res, open(f'result_{half}.json', 'w'), indent=1)
