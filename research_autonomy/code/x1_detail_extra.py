"""K6, report only; x1_detail.py stays as reviewed (experiments/X1/K6/NOTES.md, stage 3).
usage: python x1_detail_extra.py inner <work dir> <out json>     AMENDMENT 1: detail gain on the held-out tenth of the C1 train sites. Reads train.npz, heads.pt, fit.json only; run after `fit`, before `score`
       python x1_detail_extra.py records <work dir> <panel dir> <score json> <out dir>     after `score`: per-window and per-photo records of the same votes, the verdict numbers computed again in separate code, gain per family and with each family left out"""
import collections
import json
import math
import os
import sys

import numpy as np
import torch

import x1_detail as m


def cells(C, s, c):
    F = np.array([r['family'] for r in C]); fams = sorted(set(F)); g = lambda k: m.gain([r for r, q in zip(C, k) if q], s[k], c[k]); return dict(windows=len(C), sites=len({(r['family'], r['scene']) for r in C}), gain=g(F == F), family={f: g(F == f) for f in fams}, without={f: g(F != f) for f in fams})


def inner(w, out):
    z = np.load(f'{w}/train.npz'); R = json.loads(str(z['rows'])); C = [R[k] for k in z['i']]; y = z['y']; v, I = m.inner(C, 'x1k6', m.H['inner']); log = json.load(open(f'{w}/fit.json')); assert sorted(map(list, I)) == log['inner']; W = torch.load(f'{w}/heads.pt', map_location='cpu', weights_only=False); X = z['X'][v]; C = [r for r, k in zip(C, v) if k]; q = m.weights(C); e = {}
    for a, arm in enumerate(m.ARMS):
        h = W[arm]; x = (torch.from_numpy(X[:, a].astype(np.float32))-h['mu'])/h['sd']; V = np.stack([((torch.nn.functional.gelu(x@n['0.weight'].T+n['0.bias'])@n['2.weight'].T+n['2.bias'])[:, 0]+h['m0']).numpy() for n in h['nets']])-y[v]
        for d, (_, r) in zip(V, log['log'][arm]):
            assert abs(math.sqrt((q*d*d).sum())-r) < 2e-3, ('heads do not give the error logged by fit', math.sqrt((q*d*d).sum()), r)
        e[arm] = V.mean(0)
    sd = lambda x: float(math.sqrt((q*(x-(q*x).sum())**2).sum())); o = dict(cells(C, e['sharp'], e['control']), spread=dict({k: sd(x) for k, x in e.items()}, constant_vote=sd(y[v])), rms={k: float(math.sqrt((q*x*x).sum())) for k, x in e.items()}); json.dump(o, open(out, 'w'), indent=1); print(json.dumps(o, indent=1))


def records(w, panel, sc, out):
    S = json.load(open(sc)); z = np.load(f'{w}/votes.npz'); R = json.loads(str(z['rows'])); ids = {r['id'] for r in R}; T = {r['id']: r['e_ens'] for r in map(json.loads, open(f'{panel}/truth/truth.jsonl')) if r['id'] in ids}; F = {r['id']: r['npz'] for r in map(json.loads, open(f'{panel}/full/index.jsonl')) if r['half'] == 'dev'}; os.makedirs(out, exist_ok=True); P, C, L = [], [], []
    for k, r in enumerate(R):
        q = np.where(z['i'] == k)[0]; f = np.load(f"{panel}/full/{F[r['id']]}"); t = m.metres(f['depth'], float(f['K'][0, 0]), z['win'][q]); o = {k: r[k] for k in ('id', 'family', 'scene', 'stage1')}; o.update(e_ens=T[r['id']], correction={a: float(np.median(z[a][q]-z['ens'][q])) for a in m.ARMS}, window=z['win'][q].tolist(), ln_metres=[None if not np.isfinite(x) else round(float(x), 4) for x in t], **{'vote_'+a: np.round(z[a][q].astype(float), 4).tolist() for a in m.ARMS}, ensemble=np.round(z['ens'][q], 4).tolist()); P.append(o)
        for j in np.where(np.isfinite(t))[0]:
            C.append(r); L.append([z[a][q[j]]-t[j] for a in m.ARMS])
    open(f'{out}/records.jsonl', 'w').writelines(json.dumps(o)+'\n' for o in P); L = np.array(L, float); o = cells(C, L[:, 0], L[:, 1])
    # separate code for the two decisive numbers: plain loops, no use of boot, var or weights
    def spread(E, D):
        A = collections.defaultdict(lambda: collections.defaultdict(list)); [A[r['family']][r['scene']].append(x) for r, x in zip(D, E)]; mean = lambda g: np.mean([np.mean([np.mean([g(x) for x in v]) for v in s.values()]) for s in A.values()]); c = mean(lambda x: x); return math.sqrt(mean(lambda x: (x-c)**2))
    e = [p['e_ens'] for p in P]; s = [p['e_ens']+p['correction']['sharp'] for p in P]; o['again'] = dict(gain=100*(1-spread(L[:, 0], C)/spread(L[:, 1], C)), ratio=spread(s, R)/spread(e, R)); assert abs(o['again']['gain']-S['detail_gain'][0]) < 1e-3 and abs(o['again']['ratio']-S['stage1']['ratio'][0]) < 1e-3 and np.allclose(o['gain'], S['detail_gain']); json.dump(o, open(f'{out}/cells.json', 'w'), indent=1); print(json.dumps(o, indent=1))


def main(argc, *argv):
    dict(inner=inner, records=records)[argv[1]](*argv[2:]); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
