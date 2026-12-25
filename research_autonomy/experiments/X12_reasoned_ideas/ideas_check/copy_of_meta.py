"""Random-effects reading of the seven public sets (DIMED per-photo results). Pure Python, description only."""
import hashlib, json, math, random, re, sys
from collections import defaultdict
ROOT = '/private/tmp/claude-501/s/926784174036/scratchpad/dimed/results/main/'
SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
ARCH = ['moge2', 'moge3', 'foundationgeo', 'metricanything_pointmap', 'depth_pro', 'depthpro2', 'unidepth_v2', 'unik3d']
T5 = 2.571; T6 = 2.447   # t.975 with 5 and 6 degrees of freedom


def locked(s):
    return s in ('delivery_area', 'pipes', 'terrace') or int(hashlib.sha256(f'v6split1:eth3d:{s}'.encode()).hexdigest(), 16) % 100 >= 80


def site(ds, f):
    p = f.split('/')
    if ds in ('KITTI', 'ETH3D'): return p[0]
    if ds == 'DIODE': return '/'.join(p[1:4])
    if ds == 'HAMMER': return re.match(r'scene\d+', p[0]).group(0)
    if ds == 'NYUv2': return str(int(re.findall(r'\d+', p[-1] if re.search(r'\d', p[-1]) else f)[0])//8)
    return f


def load(run, metric):
    out = {}
    for ds in SETS:
        d = defaultdict(list)
        n = 0
        for line in open(ROOT+run+f'/{ds}.jsonl'):
            r = json.loads(line)
            if ds == 'ETH3D' and locked(r['filename'].split('/')[0]): continue
            if metric == 'size':
                s = r['metric_scale']
                if not (s and s > 0): continue
                x = abs(math.log(s))
            elif metric == 'absrel': x = r['depth_metric']['rel']
            else: x = 1-r['depth_metric']['delta1']
            k = site(ds, r['filename']) if ds != 'DDAD' else str(n//20)
            n += 1
            d[k].append(x)
        out[ds] = {k: sum(v)/len(v) for k, v in d.items()}
    return out


def pm_tau2(y, v):
    """Paule-Mandel between-set variance."""
    def q(t):
        w = [1/(a+t) for a in v]; m = sum(a*b for a, b in zip(w, y))/sum(w)
        return sum(a*(b-m)**2 for a, b in zip(w, y)), m, sum(w)
    k = len(y)
    if q(0.)[0] <= k-1: t = 0.
    else:
        lo, hi = 0., 10.
        for _ in range(60):
            t = (lo+hi)/2
            if q(t)[0] > k-1: lo = t
            else: hi = t
    qq, m, sw = q(t)
    return t, m, math.sqrt(max(qq/(k-1), 1.)/sw)


def phi(x): return .5*(1+math.erf(x/math.sqrt(2)))


def main(metric, suffix, runs, B=300):
    random.seed(1)
    D = {a: load(a+suffix, metric) for a in runs}
    err = {a: {s: sum(D[a][s].values())/len(D[a][s]) for s in SETS} for a in runs}
    boot = {a: {s: [] for s in SETS} for a in runs}
    for s in SETS:
        ks = sorted(set.intersection(*[set(D[a][s]) for a in runs]))
        for _ in range(B):
            ch = random.choices(ks, k=len(ks))
            for a in runs: boot[a][s].append(sum(D[a][s][k] for k in ch)/len(ch))
    print(f'\n== {metric} {suffix or "no camera"}; sites', {s: len(D[runs[0]][s]) for s in SETS})
    for a in runs: print(f'{a:26s}', ' '.join(f'{err[a][s]:.3f}' for s in SETS), f'| mean {sum(err[a].values())/7:.3f}')
    fixed = pred = same = npairs = 0; taus = []; big = 0; rows = []; probs = []
    for i, a in enumerate(runs):
        for b in runs[i+1:]:
            y = [math.log(err[a][s]/err[b][s]) for s in SETS]
            v = []
            for s in SETS:
                z = [math.log(p/q) for p, q in zip(boot[a][s], boot[b][s])]
                m = sum(z)/B; v.append(max(sum((x-m)**2 for x in z)/(B-1), 1e-6))
            t2, m, se = pm_tau2(y, v)
            # places only: seven sets fixed
            sef = math.sqrt(sum(v))/7; mf = sum(y)/7
            f = abs(mf) > 1.96*sef
            half = T5*math.sqrt(t2+se*se); p = abs(m) > half
            npairs += 1; fixed += f; pred += p; taus.append(math.sqrt(t2)); same += len({x > 0 for x in y}) == 1
            pn = phi(abs(m)/math.sqrt(t2+se*se)); probs.append(pn)
            rows.append((a, b, m, math.sqrt(t2), half, f, p, pn))
    taus.sort(); probs.sort()
    print(f'pairs {npairs}: decided when the seven sets are taken as fixed {fixed}; 95% prediction interval for a new set excludes 0: {pred}; same sign on all seven sets: {same}')
    print(f'between-set sd of ln(error ratio): median {taus[len(taus)//2]:.3f}, lowest {taus[0]:.3f}, highest {taus[-1]:.3f}; median chance that the better one is better on a new set {probs[len(probs)//2]:.2f}')
    hit = 0; reg = []; rk = []
    for s in SETS:
        o = [x for x in SETS if x != s]
        pick = min(runs, key=lambda a: sum(err[a][x] for x in o)); best = min(runs, key=lambda a: err[a][s])
        r = sorted(runs, key=lambda a: err[a][s]).index(pick)+1
        hit += pick == best; reg.append(err[pick][s]/err[best][s]-1); rk.append(r)
        print(f'  left out {s:8s} pick {pick:24s} rank {r} of {len(runs)}; best {best:24s} pick is {100*reg[-1]:.0f}% worse')
    print(f'  winner of six sets wins the seventh: {hit} of 7; mean rank {sum(rk)/7:.1f}; mean loss {100*sum(reg)/7:.0f}%')
    med = taus[len(taus)//2]
    for g in (.05, .10, .20):
        print(f'  sets needed to show a {100*g:.0f}% gain in general (80% power, sd {med:.2f}): {((1.96+.84)*med/-math.log(1-g))**2:.0f}')
    for r in rows:
        if 'metricanything_pointmap' in r[:2] or 'moge2' in r[:2]: print(f'   {r[0][:14]:14s} vs {r[1][:22]:22s} mean ln ratio {r[2]:+.3f} tau {r[3]:.3f} PI +-{r[4]:.3f} fixed {r[5]} new-set {r[6]} P {r[7]:.2f}')


for metric in ('size', 'absrel', 'd1'):
    for suf in ('', '_withK'): main(metric, suf, ARCH)
