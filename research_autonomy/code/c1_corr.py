"""Reported only (decision D26), written before any C1 benchmark score was read: how far C1's scale errors are new compared with the frozen ensemble.
e = ln(prediction/truth), about each set's own mean; sites equal within a set, images equal within a site, the seven sets equal; e_new = mean over seeds.
usage: python c1_corr.py <out json> <run result dir per seed, comma separated> <DIMED dir>   |   python c1_corr.py selftest"""
import collections
import json
import sys

import numpy as np

import c1_score as c


def stats(D):
    """D: set -> rows with old, new, ens, site. sd of each error, correlations."""
    X = []
    for R in D.values():
        n = collections.Counter(r['site'] for r in R); w = np.array([1/len(n)/n[r['site']] for r in R]); v = np.array([[r['old'], np.mean(r['new']), r['ens']] for r in R]); X.append(np.c_[v-(w[:, None]*v).sum(0), w/len(D)])
    X = np.concatenate(X); w = X[:, 3]; C = (w[:, None, None]*X[:, :3, None]*X[:, None, :3]).sum(0); s = np.sqrt(np.diag(C)); r = C/np.outer(s, s)
    return dict(sd_moge2=float(s[0]), sd_c1=float(s[1]), sd_ens=float(s[2]), spread_c1_over_ens=float(s[1]/s[2]), corr_c1_ens=float(r[1, 2]), corr_moge2_ens=float(r[0, 2]), corr_c1_moge2=float(r[0, 1]))


def main(argc, *argv):
    if argv[1] == 'selftest':
        g = np.random.default_rng(0); D = {}
        for k in range(7):
            a, b, m = g.normal(0, .1, (3, 3000)); D[k] = [dict(site=i//3, ens=.2*k+a[i], new=np.array([k+.6*a[i]+.8*b[i]]), old=-k+m[i]) for i in range(3000)]
        o = stats(D); print(o); assert abs(o['corr_c1_ens']-.6) < .03 and abs(o['spread_c1_over_ens']-1) < .03 and abs(o['corr_moge2_ens']) < .03; print('ok'); return 0
    d = argv[2].split(','); B = {s: c.rows([f'{x}/panel/{s}.jsonl' for x in d], lambda r: True)[s] for s in c.SETS}
    for s, R in B.items():
        M = [{r['filename']: -np.log(r['metric_scale']) for r in map(json.loads, open(f'{argv[3]}/results/main/{m}/{s}.jsonl')) if not r['filename'].startswith(c.LOCKED) and r['metric_scale'] and r['metric_scale'] > 0} for m in c.ENS]
        for r in R:
            r['ens'] = np.mean([m[r['id']] for m in M])
    o = dict(pooled=stats(B), sets={s: stats({s: R}) for s, R in B.items()}); json.dump(o, open(argv[1], 'w'), indent=1)
    for k, v in [('pooled', o['pooled'])]+list(o['sets'].items()):
        print(k, {a: round(b, 3) for a, b in v.items()})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
