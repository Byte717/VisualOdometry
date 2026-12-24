"""Every number of reports/PAPER_DRAFT.md that no earlier file holds. Exposed photos only; no model is run, no photo or laser file is opened.
usage: python code/paper_numbers.py [folder of the published per-photo results of [1]] > code/paper_numbers.out.txt
e = median ln(predicted / true) of a photo. Photos equal in a place, places in a set, sets equal. Intervals: 95%, places redrawn, sets kept fixed. Locked ETH3D scenes are skipped by name before a row is read."""
import gzip
import hashlib
import itertools
import json
import os
import re
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PUB = '/private/tmp/claude-501/s/926784174036/scratchpad/dimed/results/main'
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']; THREE = {'ZEDD': 'zedd', 'RELLIS-3D': 'rellis', 'FIORD': 'fiord'}
MA, FG, UD, UK, M2 = 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d', 'moge2'; LINES = (M2, MA), (UD, UK)
rms = lambda x: np.sqrt(np.mean(np.square(x), 0)); sign = lambda x, n=3: re.sub(r'^([+-])0\.', r'\1.', f'{x:+.{n}f}'); t = lambda x, n=2: re.sub(r'^(-?)0\.', r'\1.', f'{x:.{n}f}')
ci = lambda q, n=1: (lambda f: f'{f(q[0])} [{f(q[1])}, {f(q[2])}]')((lambda x: f'{x:.1f}') if n == 1 else (lambda x: t(x, n)))


def place(s, f):
    """Place of a photo of the seven benchmarks: drive, scene, or a block of neighbouring frames (8 in NYUv2, 80 in DDAD)."""
    p = f.split('/'); return p[0] if s in ('KITTI', 'ETH3D') else '/'.join(p[1:4]) if s == 'DIODE' else re.match(r'scene\d+', p[0])[0] if s == 'HAMMER' else int(re.findall(r'\d+', f)[-1])//8 if s == 'NYUv2' else int(p[1])//80 if s == 'DDAD' else f


def published(pub, run):
    out = {}
    for s in SEVEN:
        for l in open(f'{pub}/{run}/{s}.jsonl'):
            f = re.search(r'"filename": ?"([^"]+)"', l[:400])[1]
            if s == 'ETH3D' and int(hashlib.sha256(f'v6split1:eth3d:{f.split("/")[0]}'.encode()).hexdigest(), 16) % 100 >= 80: continue
            v = json.loads(l)['metric_scale']
            if v and v > 0: out[s, f] = -np.log(v)
    return out


def table(pub, arm, models, seven=True):
    """{set: list of places, each an array photos x models}; a photo that one model lacks is left out for all. seven=False: only the three later sets."""
    E, P = {m: published(pub, m+('_withK' if arm == 'K' else '')) if seven else {} for m in models}, {}
    for s, g in THREE.items():
        for r in map(json.loads, gzip.open(f'{ROOT}/experiments/R2/gate1_records/{g}.jsonl.gz', 'rt')):
            m, a = r['arm'].rsplit('/', 1)
            if a == arm and m in E and r['e_med'] is not None: E[m][s, r['id']] = r['e_med']; P[s, r['id']] = r['scene']
    T = {s: {} for s in SEVEN+list(THREE)}
    for k in sorted(set.intersection(*map(set, E.values()))): T[k[0]].setdefault(P.get(k) or place(*k), []).append([E[m][k] for m in models])
    return {s: [np.array(v) for v in g.values()] for s, g in T.items()}


def gain(T, new, old, g, sets=None, shift=0., n=10000):
    """Cut in mean |e| of column new against column old. shift is added to the old model's errors."""
    A = [np.array([[np.abs(p[:, new]).mean(), np.abs(p[:, old]+shift).mean()] for p in T[s]]) for s in sets or T]; f = lambda M: 100*(1-M[..., 0]/M[..., 1])
    d = np.mean([np.einsum('ij,jk->ik', g.multinomial(len(a), np.full(len(a), 1/len(a)), size=n)/len(a), a) for a in A], 0); return f(np.mean([a.mean(0) for a in A], 0)), *np.percentile(f(d), [2.5, 97.5])


def two_lines(X):
    """Rows = places, columns = MoGe line, Uni line. c, c_place, rank correlation, cut against the pooled error, the better line, the MoGe line, the Uni line."""
    a, b = X.T; c = lambda a, b: 2*np.mean(a*b)/(np.mean(a*a)+np.mean(b*b)); r = lambda x: np.array([np.mean(x < v)+np.mean(x <= v) for v in x]); A, B, V = rms(a), rms(b), rms(X.mean(1))
    return c(a, b), c(a-a.mean(), b-b.mean()), np.corrcoef(r(a), r(b))[0, 1], 100*(1-V/np.sqrt((A*A+B*B)/2)), *(100*(1-V/x) for x in (min(A, B), A, B))


def main(argc: int, *argv: str) -> int:
    pub = argv[1] if argc > 1 else PUB; g = np.random.default_rng(20261223); np.seterr(all='ignore'); names = [M2, MA, UD, UK, FG, 'ensemble']; col = {m: i for i, m in enumerate(names)}
    print('1. TWO LINES ON THE TEN EXPOSED SETS. set (places) | average error, MoGe line | Uni line | c_place | rank correlation | c | cut against: pooled error | better line | MoGe line | Uni line | conditions without ruler correction')
    for arm in 'UK':
        T, S = table(pub, arm, sum(LINES, ())), []; print({'U': 'unknown camera', 'K': 'true camera'}[arm])
        for s, G in T.items():
            X = np.array([[p[:, :2].mean(), p[:, 2:].mean()] for p in G]); v = two_lines(X); d = np.nanpercentile([two_lines(X[g.integers(len(X), size=len(X))]) for _ in range(4000)], [2.5, 97.5], 0); q = [(x, *y) for x, y in zip(v, d.T)]
            state = 'refuted' if min(d[1][:2]) < .25 else 'hold' if min(d[0][:3]) >= .15 else 'open'; S.append((*rms(X), rms(X.mean(1)), state, v[4] > 0))
            print(f'{s} ({len(X)}) | {sign(X[:, 0].mean())} | {sign(X[:, 1].mean())} | {ci(q[1], 2)} | {ci(q[2], 2)} | {ci(q[0], 2)} | '+' | '.join(ci(x) for x in q[3:])+f' | {state}')
        m = np.mean([x[:3] for x in S], 0); print(f'mean over the ten sets of the root mean square error: MoGe line {t(m[0], 3)}, Uni line {t(m[1], 3)}, average {t(m[2], 3)}. Average better than the better line on {sum(x[4] for x in S)} of 10. '+'. '.join(f'{k}: '+', '.join(s for s, x in zip(T, S) if x[3] == k) for k in ('hold', 'refuted', 'open')))
    T, best = {a: {s: v for s, v in table(pub, a, names, False).items() if v} for a in 'UK'}, json.load(open(f'{ROOT}/experiments/X4/K42/result.json'))['seven_sets'][MA]['constant_hindsight']
    print('\n2. TABLE 1 WITH OUR OWN TWO CONTROLS. average = equal average of the four models in ln depth, as scored')
    k = lambda a, x, y, **o: ci(gain(T[a], col[x], col[y], g, **o)); two = ['ZEDD', 'FIORD']
    print(f'unknown camera, average over MoGe-2 {k("U", "ensemble", M2)}\nunknown camera, average over MetricAnything {k("U", "ensemble", MA)}\nunknown camera, average over UniK3D {k("U", "ensemble", UK)}')
    for c in (best, .028): print(f'unknown camera, average over MetricAnything plus the constant {t(c, 4)}: {k("U", "ensemble", MA, shift=c)}')
    for m in (MA, UK, UD, FG): print(f'true camera, average over {m}: {k("K", "ensemble", m)}; without RELLIS-3D {k("K", "ensemble", m, sets=two)}')
    for m in (UK, UD): print(f'over MoGe-2, {m}: unknown camera {k("U", m, M2)}; true camera {k("K", m, M2)}; true camera without RELLIS-3D {k("K", m, M2, sets=two)}')
    print('\n3. DO MODELS OF DIFFERENT LINES ERR MORE ALIKE IF THEIR IMAGE ENCODER IS OF THE SAME FAMILY? mean correlation inside a set, seven benchmarks')
    enc = dict(moge2='v2', moge3='v2', metricanything_pointmap='v2', foundationgeo='v3', unidepth_v2='v2', unik3d='v2', depth_pro='v2', depthpro2='v3', metricanything_depthmap='v3', metric3d_v2='v2', da3_metric='v2', depthvlm='other')
    line = dict(moge2='M', moge3='M', metricanything_pointmap='M', foundationgeo='F', unidepth_v2='U', unik3d='U', depth_pro='D', depthpro2='D', metricanything_depthmap='M', metric3d_v2='3', da3_metric='T', depthvlm='V')
    for arm, use in (('U', [m for m in enc if m not in ('metricanything_depthmap', 'metric3d_v2', 'da3_metric', 'depthvlm')]), ('K', list(enc))):
        E = {m: published(pub, m+('_withK' if arm == 'K' and m not in ('metric3d_v2', 'metricanything_depthmap') else '')) for m in use if m in ('metric3d_v2', 'metricanything_depthmap') or os.path.isdir(f'{pub}/{m}'+'_withK'*(arm == 'K'))}
        K = sorted(set.intersection(*map(set, E.values()))); w = {s: [k for k in K if k[0] == s] for s in SEVEN}; V = {(m, s): np.array([E[m][k] for k in w[s]]) for m in E for s in SEVEN}; O = {'same': [], 'different': []}
        for a, b in itertools.combinations(E, 2):
            if line[a] != line[b]: O['same' if enc[a] == enc[b] else 'different'].append(np.mean([np.corrcoef(V[a, s], V[b, s])[0, 1] for s in SEVEN]))
        print(f'{"unknown" if arm == "U" else "true"} camera, {len(E)} models, {len(K)} photos: same encoder family {t(np.mean(O["same"]))} over {len(O["same"])} pairs, different {t(np.mean(O["different"]))} over {len(O["different"])} pairs')
    print('\n4. TABLE 3 COUNTING (every photo of NYUv2 and DDAD is its own place)')
    for m in (MA, M2, 'depthpro2_h'):
        E = published(pub, m); P = {}
        for (s, f), e in E.items(): P.setdefault(s, {}).setdefault(f if s in ('NYUv2', 'DDAD') else place(s, f), []).append(abs(e))
        print(f'{m} alone {t(np.mean([np.mean([np.mean(v) for v in P[s].values()]) for s in SEVEN]), 3)}')
    print('\n5. THE EXAMPLE OF SECTION 3.3: three places, a = +.10, -.05, +.20 and b = +.08, +.02, +.15')
    X = np.array([[.10, .08], [-.05, .02], [.20, .15]]); v = two_lines(X); (A, B), V = rms(X), rms(X.mean(1)); print(f'c {t(v[0])}, cut {v[3]:.1f}%, pooled error {t(np.sqrt((A*A+B*B)/2), 3)}, average {t(V, 3)}, line a alone {t(A, 3)}, line b alone {t(B, 3)}, average against line b alone {v[6]:.1f}%')
    print('cut for c = 0, .15, .25, .50: '+', '.join(f'{100*(1-np.sqrt((1+c)/2)):.2f}%' for c in (0, .15, .25, .5)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
