"""X34b selftest on CPU, no model and no data: frozen inputs, the frozen mask against X34's plan, metrics, ordering, the mark."""
import hashlib
import json
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); TOP = os.path.join(HERE, '..')
sys.path.insert(0, HERE)
import analyze_b as AB  # noqa: E402
import x32_copy as X  # noqa: E402
import x34b as XB  # noqa: E402

COPIES = {'x32_copy.py': '377f11dd06c504a2c252078290c23bab1b0328b3fb5c929cd3c8113750d48f28', 'x34_copy.py': '812e486758cd483bf894d30d89c88e52843490c940d313018cfdc7760aa74591',
          'x32_analyze_copy.py': '353dcff9bc036a9788437b2d88a4341be58f78140b14254e1762aa3c484a0514'}


def check(name, cond):
    print(('ok  ' if cond else 'FAIL'), name); assert cond, name


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main(argc: int, *argv: str) -> int:
    for f, h in COPIES.items():
        check(f'{f} is the frozen file', sha(os.path.join(HERE, f)) == h)
    check('sample_b.json and wf_mask.npz are the frozen ones', sha(os.path.join(TOP, 'sample_b.json')) == XB.SAMPLE_B_SHA and sha(os.path.join(TOP, 'wf_mask.npz')) == XB.MASK_SHA)
    check('gate references and the CORP manifest match the job\'s frozen constants', sha(os.path.join(TOP, 'x22_ref.json')) == XB.X22_REF_SHA
          and sha(os.path.join(TOP, 'x34_wf_ref.json')) == XB.X34_REF_SHA and open(os.path.join(TOP, 'corp_files.sha256')).read() == open(os.path.join(HERE, 'corp_files.sha256')).read()
          and len(open(os.path.join(HERE, 'corp_files.sha256')).read().split()) == 28)
    B = json.load(open(os.path.join(TOP, 'sample_b.json'))); MK = np.load(os.path.join(TOP, 'wf_mask.npz'))
    check('test: <= 200 photos per set, the six sets; dev pool 64; no place in both', all(len(B['test'][s]) <= 200 for s in AB.SETS) and set(B['test']) == set(AB.SETS)
          and len(B['dev_pool']) == 64 and not ({(d['set'], d['place']) for d in B['dev_pool']} & {(t['set'], t['place']) for v in B['test'].values() for t in v}))
    x34plan = os.path.join(TOP, '..', 'X34_width_pruning', 'results', 'main1', 'plan.json')
    if os.path.exists(x34plan):
        P = json.load(open(x34plan))['plan']['W-F']
        same = all(np.flatnonzero(MK['keep_heads'][b]).tolist() == P['keep_h'][b] and np.flatnonzero(MK['keep_units'][b]).tolist() == P['keep_u'][b] for b in range(24))
        check('wf_mask.npz holds exactly X34 W-F\'s kept heads and units (288, 73,704)', same and MK['keep_heads'].sum() == 288 and MK['keep_units'].sum() == 73704)
    # metrics: the GPU function equals X32's metrics (and X22's score where nothing is bad)
    rng = np.random.default_rng(0); g = np.where(rng.random((40, 50)) < .6, rng.uniform(1, 20, (40, 50)), 0).astype(np.float32)
    d = (g*np.exp(rng.normal(0, .2, g.shape))+rng.uniform(.5, 2, g.shape)).astype(np.float32); d[3, :5] = np.nan; d[4, :5] = -1
    gm = XB.gpu_metrics(torch.from_numpy(d), torch.from_numpy(g)); xm = X.metrics(d, g, g > 0)
    v = (g > 0) & np.isfinite(d) & (d > 0); e22 = float(np.median(np.log(d[v].astype(np.float64)/g[v])))
    check('gpu_metrics = X32 metrics (AbsRel, e, n, bad) and X22 score', abs(gm['absrel']-xm['absrel']) < 1e-12 and abs(gm['e']-xm['e']) < 1e-12 and gm['n'] == xm['n']
          and gm['bad'] == xm['bad'] and abs(gm['e22']-e22) < 1e-12)
    o = XB.interleave({s: [dict(set=s, i=i, place='p') for i in range(n)] for s, n in zip(AB.SETS, (3, 1, 2, 3, 0, 1))})
    check('interleave: round robin over the sets', [x['set'] for x in o] == ['NYUv2', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'NYUv2', 'iBims-1', 'DDAD', 'NYUv2', 'DDAD'])
    o = XB.interleave(B['test']); ok = True
    for s in AB.SETS:
        seq = [x for x in o if x['set'] == s]; n = len(seq); P = len({x['place'] for x in seq})
        ok &= len({x['place'] for x in seq[:n//2]}) >= min(P, n//2) and sorted(x['id'] for x in seq) == sorted(t['id'] for t in B['test'][s])
    check('frozen order: every set in round robin over its places (first half covers min(places, n/2) places), nothing lost', ok)
    dio = [x for x in o if x['set'] == 'DIODE'][:100]
    check(f"frozen order: DIODE's first 100 photos mix indoor and outdoor ({sum(x['place'].startswith('indoor') for x in dio)} indoor)",
          30 <= sum(x['place'].startswith('indoor') for x in dio) <= 70)
    # the mark on synthetic records
    def recs(ratio, setmult=None, drop=0.0):
        R = {}; rg = np.random.default_rng(1)
        for s in AB.SETS:
            for i in range(60):
                k = (s, f'{s}{i}'); base = .1*(1+.1*rg.normal()); f = ratio*(setmult or {}).get(s, 1.0)
                for a, val in (('full', base), ('W-F', base*f*(1+.01*rg.normal()))):
                    R.setdefault(a, {})[k] = dict(arm=a, set=s, id=k[1], place=f'p{i % 12}', K_absrel=val, U_absrel=val)
        return R
    total = {s: 60 for s in AB.SETS}
    for want, r, sm in (('LITTLE LOSS', 1.00, None), ('KILL', 1.30, None), ('NOT SHOWN', 1.08, None), ('NOT SHOWN', 1.00, {'HAMMER': 1.4})):
        R = recs(r, sm); mk = AB.mark(R, AB.Pool(R, ('full', 'W-F'), total), 'K_absrel')
        check(f'mark (mean of set ratios): ratio {r}{" with one set x1.4" if sm else ""} -> {want} (got {mk["verdict"]}, {mk["ratio"]:.3f} '
              f'{np.round(mk["ratio_ci"], 3).tolist()})', mk['verdict'] == want)
    R = recs(1.0, {'HAMMER': 1.15, 'NYUv2': 0.95}); mk = AB.mark(R, AB.Pool(R, ('full', 'W-F'), total), 'K_absrel')
    check(f'mark: the primary ratio is the mean of the set ratios ({mk["ratio"]:.4f} = {np.mean([p["ratio"] for p in mk["per_set"].values()]):.4f}); '
          f'the ratio of means is printed beside it ({mk["ratio_of_means"]:.4f})', abs(mk['ratio']-np.mean([p['ratio'] for p in mk['per_set'].values()])) < 1e-12)
    with tempfile.TemporaryDirectory() as td:
        sp = os.path.join(td, 's.json'); json.dump(dict(test={s: [dict(id=f'{s}{i}') for i in range(60)] for s in AB.SETS}), open(sp, 'w'))
        def write(R, skip=lambda a, k: False, cut=False):
            with open(os.path.join(td, 'records.jsonl'), 'w') as f:
                for a in R:
                    for k, r in R[a].items():
                        if not skip(a, k):
                            f.write(json.dumps(dict(r, K_n=r.get('K_n', 5), U_n=r.get('U_n', 5)))+'\n')
                if cut:
                    f.write('{"arm": "full", "set"')
        R = recs(1.0); write(R, lambda a, k: a == 'W-F' and k[0] == 'DDAD' and int(k[1][4:]) >= 20, cut=True)
        check('analyze: no done.json (the job did not end) -> NOT DECIDED', AB.main(3, 'analyze_b.py', td, sp) == 2)
        json.dump(dict(smoke=True), open(os.path.join(td, 'done.json'), 'w'))
        check('analyze: a smoke run is refused', AB.main(3, 'analyze_b.py', td, sp) == 2)
        json.dump(dict(smoke=False, completed_pass1=True), open(os.path.join(td, 'done.json'), 'w'))      # pass 2 never finished: pass 1 still decides
        rc = AB.main(4, 'analyze_b.py', td, sp, os.path.join(td, 'v.json')); v = json.load(open(os.path.join(td, 'v.json')))
        check('analyze: a set with a third of its photos done -> NOT DECIDED; the cut line is skipped', rc == 0 and v['verdict'] == 'NOT DECIDED' and v['skipped_lines'] == 1)
        R = recs(1.0); R['full'][('HAMMER', 'HAMMER3')]['K_n'] = 0; write(R)
        rc = AB.main(4, 'analyze_b.py', td, sp, os.path.join(td, 'v.json')); v = json.load(open(os.path.join(td, 'v.json')))
        check('analyze: a photo without truth is excluded for every arm and listed; complete records -> a verdict', rc == 0 and v['no_truth'] == [['HAMMER', 'HAMMER3']]
              and v['verdict'] == 'LITTLE LOSS' and v['photos']['HAMMER'] == 59)
        R = recs(1.0); R['W-F'][('ETH3D', 'ETH3D5')]['K_absrel'] = float('nan'); write(R)
        rc = AB.main(4, 'analyze_b.py', td, sp, os.path.join(td, 'v.json')); v = json.load(open(os.path.join(td, 'v.json')))
        check('analyze: a non-finite AbsRel on a photo with truth -> NOT DECIDED', v['verdict'] == 'NOT DECIDED' and v['nonfinite'])
    print('all checks passed')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
