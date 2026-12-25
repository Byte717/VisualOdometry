"""Diagnosis of A1 rows L16.8, L353.w2, L298.9, L621.w1 (G08b_s8_whole_text).
Uses the source's own functions (code/x22/judge.py, code/x12/e28_without_diode.py) read-only, on the stored raw records.
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I check.py [n_extra_seeds]"""
import gzip
import hashlib
import json
import os
import sys

import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{ROOT}/code/x22')
import judge as J  # noqa: E402
D = J.D


def main(argc: int, *argv: str) -> int:
    nextra = int(argv[1]) if argc > 1 else 200
    folder = f'{ROOT}/results/x22'
    # 0. data integrity: jsonl files against SHA256.txt, and the gz against the jsonl files
    want = dict(line.split()[::-1] for line in open(f'{folder}/SHA256.txt') if line.strip())
    bad = [f for f, h in want.items() if os.path.exists(f'{folder}/{f}') and hashlib.sha256(open(f'{folder}/{f}', 'rb').read()).hexdigest() != h]
    print('0. SHA256 of the raw jsonl files:', 'all match' if not bad else f'MISMATCH {bad}', f'({len(want)} listed)')
    P, ds, pl, scene, lost = D.read_public(); fn = np.load(f'{ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str)
    R = J.load(folder, ds, fn)
    G = {}
    for r in map(json.loads, gzip.open(f'{folder}/records.jsonl.gz', 'rt')): G[r['model'], r['set'], r['id'], r['frame'], r['cam']] = r['e']
    diff = sum(1 for k, r in R.items() if G.get(k) != r['e']) + len(set(G) - set(R))
    print(f'   records.jsonl.gz (replicator input) against the jsonl files (source input): {len(G)} vs {len(R)} records, {diff} differ')

    keys = list(zip(ds.tolist(), fn.tolist()))
    was = {(m, c): P[m+J.KEY[c]] for m in J.FIVE for c in 'UK'}
    new = {(m, c): np.array([was[m, c][j] if s == 'DIODE' else R[m, s, i, 'W', c]['e'] for j, (s, i) in enumerate(keys)], float) for m, c in was}

    # 1. the frozen judge value, more decimals
    b, _ = J.table(new, ds, pl, D.SEVEN)
    print('\n1. judge.py table(), seven sets, whole photos, unknown camera, gain over MoGe-2 (seed 20261223, B=10000):')
    for m in J.FOUR:
        q = b['U', m]; print(f'   {m}: point {q[0]:.4f}  lo {q[1]:+.4f}  hi {q[2]:.4f}  -> {"above 0" if q[1] > 0 else "not above 0"}')
    n_clear = sum(b['U', m][1] > 0 for m in ('metricanything_pointmap', 'unik3d', 'foundationgeo'))
    print(f'   count of the three rerun leads with lower end > 0 (frozen draw): {n_clear}')

    # 2. after.py section 3, exactly as written (seeds 1000..1019, integers draws, B=10000)
    def lows_for(seeds):
        out = []
        for seed in seeds:
            r = np.random.default_rng(seed); w = []
            for s in D.SEVEN:
                k = ds == s; q = np.unique(pl[k]); v = np.array([[np.abs(new[m, 'U'][k][pl[k] == g]).mean() for m in ('unik3d', 'moge2')] for g in q]); w.append(v[r.integers(0, len(q), (10000, len(q)))].mean(1))
            z = np.mean(w, 0); out.append(float(np.percentile(100*(1-z[:, 0]/z[:, 1]), 2.5)))
        return np.array(out)
    L20 = lows_for(range(1000, 1020))
    print(f'\n2. after.py section 3 re-run: above 0 for {int((L20 > 0).sum())} of 20 seeds, from {L20.min():.2f} to {L20.max():.2f}')
    print('   lows:', ' '.join(f'{x:+.3f}' for x in L20))

    # 3. more seeds with the source's own after.py method, and with the judge's multinomial method under other seeds
    LX = lows_for(range(2000, 2000+nextra))
    p = float((LX > 0).mean())
    from math import comb
    tail = sum(comb(20, k)*p**k*(1-p)**(20-k) for k in range(18, 21))
    print(f'\n3. after.py method, {nextra} fresh seeds (2000..{1999+nextra}): lower end mean {LX.mean():+.3f}, sd {LX.std(ddof=1):.3f}, above 0 in {100*p:.1f}%')
    print(f'   expected count of 20 = {20*p:.1f}; P(count >= 18 | p) = {tail:.3f}; P(count <= 15 | p) = {sum(comb(20, k)*p**k*(1-p)**(20-k) for k in range(0, 16)):.3f}')
    allL = np.concatenate([L20, LX]); print(f'   all {len(allL)} seeds together: above 0 in {100*(allL > 0).mean():.1f}%, mean lower end {allL.mean():+.3f}')

    # judge.py's own draw scheme (multinomial, seed [SEED', i]) with other base seeds
    X = np.stack([np.abs(new['unik3d', 'U']), np.abs(new['moge2', 'U'])], 1); jl = []
    for base in range(nextra // 4):
        out = {}
        for i, s in enumerate(D.SEVEN):
            k = ds == s; _, j = np.unique(pl[k], return_inverse=True); n = j.max()+1; S = np.zeros((n, 2)); np.add.at(S, j, X[k]); c = np.bincount(j).astype(float)
            W = np.random.default_rng([base, i]).multinomial(n, np.full(n, 1/n), 10000); out[s] = W@(S/c[:, None])/n
        m = np.mean([out[s] for s in D.SEVEN], 0); jl.append(float(np.percentile(100*(1-m[:, 0]/m[:, 1]), 2.5)))
    jl = np.array(jl); print(f'   judge.py multinomial scheme, {len(jl)} other base seeds: lower end mean {jl.mean():+.3f}, above 0 in {100*(jl > 0).mean():.1f}%')

    # 4. C1 middle differences, exact
    tick = {(s, i) for s in J.SIX for i in fn[ds == s].tolist()[::20]}; at = {(s, i): j for j, (s, i) in enumerate(keys)}
    print('\n4. C1: median over the 179 photos of |e(L) - e(published)|, exact; strictly <= .0005?')
    ok = 0; okr = 0
    for m in J.FIVE:
        md = {}
        for c in 'UK':
            v = [abs(J.value(R.get((m, *t, 'L', c))) - was[m, c][at[t]]) for t in tick if J.value(R.get((m, *t, 'L', c))) is not None]
            md[c] = (float(np.median(v)), len(v))
        good = all(x <= .0005 for x, _ in md.values()); ok += good; okr += all(round(x, 4) <= .0005 for x, _ in md.values())
        print(f'   {m}: U {md["U"][0]:.6f} ({md["U"][1]}), K {md["K"][0]:.6f} ({md["K"][1]}) -> {"<= .0005 both" if good else "above .0005"}; printed at 4 dp: {md["U"][0]:.4f}, {md["K"][0]:.4f}')
    print(f'   models within .0005 strictly on both cameras: {ok} of 5; rounded to 4 dp as printed: {okr} of 5')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
