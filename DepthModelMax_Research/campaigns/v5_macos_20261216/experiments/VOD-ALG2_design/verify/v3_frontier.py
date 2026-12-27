"""Verifier V3 (post-hoc on hyb_pair / hyb_pair_q JSON): (a) rebuild the full option set independently, (b) pick the
best option by IN-SAMPLE (in48) error and report its held-out error (removes the select-and-report-on-ho48 bias),
(c) fc1-transfer robustness (Q x 3, x 10), (d) brute-force MCKP over the three pairs' full option sets at the summed
wf bytes (exact, no rounding) vs the reported DP value and dual bound, (e) OBS exponent on the B17-18 joint path."""
import itertools, json, math
from pathlib import Path
OUT = Path('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/out')
D = 1024
WF = {'17-18': (206, 101), '11-12': (189, 86), '5-6': (88, 15)}
U = 'untie'
def c1(k, r): return 2*(k*D+k) if r == U else k*D + 2*k + 2*r*(k+D)
def c2(k, r): return 2*(D*k+D) if r == U else D*k + 2*D + 2*r*(D+k)
def rstar(o, i): return (o*i)//(2*(o+i))
def interp(tab, r):
    if r in tab: return tab[r]
    ks = sorted(x for x in tab if x != U); lo = max(x for x in ks if x <= r); hi = min(x for x in ks if x >= r)
    t = (r-lo)/(hi-lo); return math.exp((1-t)*math.log(tab[lo]) + t*math.log(tab[hi]))
res = {}
allopts = {}
for p, (r1w, r2w) in WF.items():
    a, b = p.split('-')
    f2 = json.load(open(OUT/f'pair_{a}_{b}.json')); f1 = json.load(open(OUT/f'pairq_{a}_{b}.json'))
    E2h, E2i, E1h, E1i = {}, {}, {}, {}
    for x in f2['rows']:
        if x['ridge_eps'] != 0.1: continue
        E2h.setdefault(x['k'], {})[x['r']] = x['tot_ho_a'] + x['tot_ho_b']
        E2i.setdefault(x['k'], {})[x['r']] = x['tot_in_a'] + x['tot_in_b']
        E2h[x['k']][U] = x['sch_ho_a'] + x['sch_ho_b']; E2i[x['k']][U] = x['sch_in_a'] + x['sch_in_b']
    for x in f1['rows']:
        E1h.setdefault(x['k'], {})[x['r1']] = x['out_ho_a'] + x['out_ho_b']
        E1i.setdefault(x['k'], {})[x['r1']] = x['out_in_a'] + x['out_in_b']
    for k in E1h: E1h[k][U] = 0.0; E1i[k][U] = 0.0
    cwf = c1(4096, r1w) + c2(4096, r2w)
    wf = dict(e2h=interp(E2h[4096], r2w), e1h=interp(E1h[4096], r1w), e2i=interp(E2i[4096], r2w), e1i=interp(E1i[4096], r1w))
    opts = []
    for k in E2h:
        for r1 in E1h[k]:
            if r1 != U and r1 > rstar(k, D): continue
            for r2 in E2h[k]:
                if r2 != U and r2 > rstar(D, k): continue
                opts.append(dict(k=k, r1=r1, r2=r2, cost=c1(k, r1)+c2(k, r2), e2h=E2h[k][r2], e1h=E1h[k][r1],
                                 e2i=E2i[k][r2], e1i=E1i[k][r1]))
    allopts[p] = (opts, cwf, wf)
    feas = [o for o in opts if o['cost'] <= cwf]
    r = dict(n_options=len(opts), n_feasible=len(feas), wf_cost=cwf, wf_ho=wf['e2h']+wf['e1h'], wf_in=wf['e2i']+wf['e1i'])
    bh = min(feas, key=lambda o: o['e2h']+o['e1h'])
    bi = min(feas, key=lambda o: o['e2i']+o['e1i'])
    r['best_by_ho'] = dict(opt=(bh['k'], bh['r1'], bh['r2']), ho=bh['e2h']+bh['e1h'], ratio=(bh['e2h']+bh['e1h'])/r['wf_ho'])
    r['best_by_in_eval_ho'] = dict(opt=(bi['k'], bi['r1'], bi['r2']), ho=bi['e2h']+bi['e1h'], ratio=(bi['e2h']+bi['e1h'])/r['wf_ho'],
                                   in_ratio=(bi['e2i']+bi['e1i'])/r['wf_in'])
    for mult in (3, 10, 30):
        wfm = wf['e2h'] + mult*wf['e1h']
        bm = min(feas, key=lambda o: o['e2h'] + mult*o['e1h'])
        r[f'Qx{mult}'] = dict(opt=(bm['k'], bm['r1'], bm['r2']), best=bm['e2h']+mult*bm['e1h'], wf=wfm,
                              ratio=(bm['e2h']+mult*bm['e1h'])/wfm,
                              n_feasible_worse_than_wf=sum(1 for o in feas if o['e2h']+mult*o['e1h'] > wfm))
    # e2-only dominance (fc1 ignored entirely: fc1 kept at wf rank, compare fc2 options only at fc2 bytes <= wf fc2+fc1 bytes)
    res[p] = r
# (d) brute-force MCKP over Pareto-pruned full option sets, exact costs
B = sum(v[1] for v in allopts.values())
pareto = {}
for p, (opts, _, _) in allopts.items():
    s = sorted(opts, key=lambda o: (o['cost'], o['e2h']+o['e1h'])); fr, run = [], math.inf
    for o in s:
        e = o['e2h']+o['e1h']
        if e < run - 1e-12: fr.append(o); run = e
    pareto[p] = fr
best = (math.inf, None)
keys = list(pareto)
for combo in itertools.product(*[pareto[k] for k in keys]):
    c = sum(o['cost'] for o in combo)
    if c <= B:
        e = sum(o['e2h']+o['e1h'] for o in combo)
        if e < best[0]: best = (e, [(o['k'], o['r1'], o['r2'], o['cost']) for o in combo], c)
res['mckp_bruteforce'] = dict(budget=B, value=best[0], picks=dict(zip(keys, best[1])), cost=best[2],
                              pareto_sizes={k: len(v) for k, v in pareto.items()},
                              wf_sum=sum(v[2]['e2h']+v[2]['e1h'] for v in allopts.values()))
# (e) OBS exponent on the B17-18 path
f2 = json.load(open(OUT/'pair_17_18.json'))['obs_incr_cum']
n = sorted(int(x) for x in f2 if int(x) > 0)
res['obs_cum_local_exponents'] = {f'{n[i]}->{n[i+1]}': math.log(f2[str(n[i+1])]/f2[str(n[i])])/math.log(n[i+1]/n[i]) for i in range(len(n)-1)}
res['obs_cum'] = f2
print(json.dumps(res, indent=1, default=str))
json.dump(res, open(Path(__file__).parent/'v3_frontier.json', 'w'), indent=1, default=str)
