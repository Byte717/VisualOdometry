"""K23, autopsy of C1's plateau, parts A to D. Rules: experiments/X3/K23/AMENDMENT_1.md. Open choices, fixed before any score: experiments/X3/K23/NOTES.md.
Reads training and stop sites only. Gate sites, panels and the reserved data are never opened. Only `score` computes a deciding number, and it refuses to run twice.

usage: python x3_autopsy.py predict <work> [n]     ln S and both tokens of frozen MoGe-2 and of the last step of b0, b1, b2, on 13,309 training and 1,129 stop photos. With n: pilot, n photos per family and role
       python x3_autopsy.py crops <panel dir> [n]  C's photos cut like the training view, as a panel for predict.py (setting U). With n: pilot, n photos per family
       python x3_autopsy.py moge <panel dir>       validity: frozen MoGe-2 on these crops must repeat the stored errors
       python x3_autopsy.py check <work>           validity of the saved predictions; prints no part's number
       python x3_autopsy.py score <work> <out json> reviewed     parts A to D, one look
       python x3_autopsy.py selftest"""
import collections
import hashlib
import json
import os
import sys
import time

import numpy as np

U = os.environ.get('USER', ''); VO = os.environ.get('VO', f'/common/users/{U}/vo'); TRAIN = f'/freespace/local/{U}/train'; C1 = f'{TRAIN}/c1'; LISTS = f'{VO}/results/x3/K23/k23_photos.json'
RUNS, FIVE = ('b0', 'b1', 'b2'), ('ARKitScenes', 'Argoverse2', 'Hypersim', 'MetricScenes', 'PanoInfinigen'); ENS = ('metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d')
SHA = dict(A_train_seen=('0deb01bb5a02681e', 2221, 2221), stop_clean=('ad5367b6229da813', 673, 147), C_stop=('98e02e209fc630e6', 402, 93))        # the judge's fingerprint, photos, sites
LAM = 10.**(np.arange(13)/2-3); N = 10000


def jl(p):
    return [json.loads(x) for x in open(p)]


def guard(gate, R):
    bad = [r['id'] for r in R if (r['g'], r['scene']) in gate or r['role'] not in ('train', 'stop')]; assert not bad, ('gate site', bad[:3]); return R


def rows():
    """The photos used here (full views), in the order of `load`. k = place in C1's own list."""
    import train_c1
    c = [json.load(open(f'{C1}/runs/{x}/config.json')) for x in RUNS]; assert [x.pop('seed') for x in c] == [0, 1, 2] and c[0] == c[1] == c[2] and (c[0]['lr'], c[0]['new'], c[0]['steps']) == (4.5e-6, 0, 1700); L = train_c1.load(c[0]['dirs']); assert hashlib.sha256(json.dumps([[r['id'], r['v'], r['p']] for r in L]).encode()).hexdigest()[:12] == c[0]['key']
    gate = {(r['g'], r['scene']) for r in L if r['role'] == 'gate'}; R = guard(gate, [dict(r, k=k) for k, r in enumerate(L) if r['v'] == 0 and (r['role'] == 'stop' or r['role'] == 'train' and r['g'] in FIVE)]); n = collections.Counter(r['role'] for r in R); assert n == dict(train=13309, stop=1129), n; print('photos', dict(n), 'gate sites left out', len(gate), flush=True); return R, c[0]['key']


def lists(R):
    """name -> places in R of the judge's lists, checked against his fingerprints, sizes and roles."""
    J = json.load(open(LISTS)); at = {(r['family'], r['scene'], r['id']): i for i, r in enumerate(R)}; o = {}
    for k, (sha, n, s) in SHA.items():
        o[k] = i = np.array([at[tuple(q)] for q in J[k]]); q = [R[j] for j in i]; assert (hashlib.sha256('\n'.join(sorted(r['family']+' '+r['id'] for r in q)).encode()).hexdigest()[:16], len(set(i)), len({(r['g'], r['scene']) for r in q})) == (sha, n, s), k; assert {r['role'] for r in q} == {'train' if k[0] == 'A' else 'stop'} and {r['g'] for r in q} == set(FIVE[3:] if k[0] == 'C' else FIVE)
    assert not any(R[j]['id'].startswith('amd') for j in o['C_stop']) and set(o['C_stop']) <= set(o['stop_clean']); return o


# ---- predictions
def infer(b, R, bs=32):
    """ln S as in train_c1.infer, plus the class token and the mean patch token of the encoder's last layer (after its norm)."""
    import torch
    from train_c1 import TOK, Views
    s, X, H, G = np.zeros(len(R)), np.zeros((len(R), 2048), np.float32), {}, collections.defaultdict(list); [G[r['s']].append((i, None)) for i, r in enumerate(R)]; h = b.encoder.backbone.norm.register_forward_hook(lambda _, a, o: H.update(t=o)); b.eval(); gap = 0
    for x, i in torch.utils.data.DataLoader(Views(R), batch_sampler=[v[k:k+bs] for v in G.values() for k in range(0, len(v), bs)], num_workers=6):
        with torch.no_grad(), torch.autocast('cuda', torch.float16):
            p = b(x.cuda().float()/255, TOK).float(); t = H['t'].float(); q = b.scale_head(t[:, 0])[:, 0].float()
        a = x.shape[3]/x.shape[2]; assert t.shape[1:] == (round((TOK/a)**.5)*round((TOK*a)**.5)+1, 1024); gap = max(gap, float((p-q).abs().max())); s[i.numpy()] = p.cpu().numpy(); X[i.numpy()] = torch.cat([t[:, 0], t[:, 1:].mean(1)], 1).cpu().numpy()
    h.remove(); assert np.isfinite(s).all() and np.isfinite(X).all() and gap < 1e-3, gap; return s, X


def predict(work, n):
    import torch
    import models
    from train_scale import Branch
    os.makedirs(work, exist_ok=True); R, key = rows(); lists(R)
    if n:
        c = collections.Counter(); R = [r for r in R if [c.update([(r['g'], r['role'])]), c[r['g'], r['role']] <= n][1]]
    b = Branch(models.load('moge2').m); S = []
    for run in (None, *RUNS):
        t0 = time.time()
        if run:
            p = f'{C1}/runs/{run}/last.pt'; print(run, 'last.pt sha256', hashlib.file_digest(open(p, 'rb'), 'sha256').hexdigest()[:16], flush=True); b.load_state_dict({k: v.float() for k, v in torch.load(p, map_location='cuda', weights_only=True).items()})
        s, X = infer(b, R); S.append(s); print(run or 'frozen', len(R), 'photos', '%.0f images/s' % (len(R)/(time.time()-t0)), '%.1f GB' % (torch.cuda.max_memory_allocated()/1e9), flush=True)
        if run:
            np.save(f'{work}/tokens_{run}.tmp.npy', X); os.replace(f'{work}/tokens_{run}.tmp.npy', f'{work}/tokens_{run}.npy')
    open(f'{work}/preds.tmp', 'w').writelines(json.dumps(dict(id=r['id'], family=r['family'], g=r['g'], scene=r['scene'], role=r['role'], k=r['k'], e=r['e'], s0=float(q[0]), s=[float(v) for v in q[1:]]))+'\n' for r, q in zip(R, np.array(S).T)); os.replace(f'{work}/preds.tmp', f'{work}/preds.jsonl'); print('DONE', flush=True)


def crops(out, n):
    """The crop of view 0 in `targets` of train_c1.py, at the source size, with its depth."""
    import cv2
    R, _ = rows(); J = [R[i] for i in lists(R)['C_stop']]; c = collections.Counter(); os.makedirs(out, exist_ok=True); src = {(r['family'], r['id']): f"{TRAIN}/src/{d}/{r['npz']}" for d in ('ms1', 'ms2', 'pi') for r in jl(f'{TRAIN}/src/{d}/index.jsonl')}; I = []; assert len({r['id'] for r in J}) == len(J)
    for r in J:
        c[r['g']] += 1
        if n and c[r['g']] > n:
            continue
        z = np.load(src[r['family'], r['id']]); a, d, K = z['rgb'], z['depth'], z['K']; h, w = a.shape[:2]; d = d if d.shape == (h, w) else cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST); cx, cy = float(K[0, 2]), float(K[1, 2]); u, t = min(cx, w-cx), min(cy, h-cy); x0, x1, y0, y1 = max(0, round(cx-u)), min(w, round(cx+u)), max(0, round(cy-t)), min(h, round(cy+t))
        a, d = a[y0:y1, x0:x1], d[y0:y1, x0:x1]; f = np.degrees(2*np.arctan((x1-x0)/2/K[0, 0])); v = cv2.imread(r['p'])[..., ::-1]; q = np.corrcoef(cv2.resize(a, v.shape[1::-1], interpolation=cv2.INTER_AREA).ravel(), v.ravel())[0, 1]; assert abs(f-r['fov']) < 1e-3 and list(v.shape[:2]) == list(r['hw']), r['id']
        p = f'{len(I):04d}.npz'; np.savez(f'{out}/{p}', rgb=a, depth=d, K=np.array([[K[0, 0], 0, cx-x0], [0, K[1, 1], cy-y0], [0, 0, 1]], np.float32)); I.append(dict(id=r['id'], family=r['family'], scene=r['scene'], npz=p, e=r['e'], n=r['n'], r=float(q)))
    open(f'{out}/index.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in I); print('crops', len(I), 'match with the stored training view, decides nothing: lowest r = %.4f, not above .99: %d' % (min(r['r'] for r in I), sum(r['r'] <= .99 for r in I)), flush=True)


def moge(panel):
    import torch
    import models
    from predict import score
    m = models.load('moge2').m; D = []; I = jl(f'{panel}/index.jsonl')
    for r in I:
        z = np.load(f"{panel}/{r['npz']}")
        with torch.inference_mode():
            q = score(m.infer(torch.from_numpy(z['rgb'].copy()).cuda().permute(2, 0, 1).float()/255, num_tokens=2400, apply_mask=False, use_fp16=True)['depth'].float().cpu().numpy(), z['depth'])
        D.append((abs(q['e_med']-r['e']), abs(q['n']/r['n']-1)))
    D = np.array(D); print('frozen MoGe-2 against the stored error,', len(I), 'photos: median |difference| %.5f, largest %.5f; known pixels differ by at most %.4f' % (np.median(D[:, 0]), D[:, 0].max(), D[:, 1].max()), flush=True); assert D[:, 0].max() < .01


# ---- the four parts. R = rows with g (family) and scene; arrays are photos x columns; row 0 of every draw is the point value
def sites(R, v):
    """family -> sites x columns, photos equal within a site."""
    T = collections.defaultdict(lambda: collections.defaultdict(list)); [T[r['g']][r['scene']].append(x) for r, x in zip(R, v)]; return {f: np.array([np.mean(q, 0) for _, q in sorted(T[f].items())]) for f in sorted(T)}


def draws(R, v, g):
    """family -> (1 + N) x columns: the mean over sites, then the same for N redraws of the family's sites."""
    return {f: np.concatenate([x.mean(0)[None], x[g.integers(len(x), size=(N, len(x)))].mean(1)]) for f, x in sites(R, v).items()}


def macro(D):
    return np.mean(list(D.values()), 0)


def ci(v):
    return [float(v[0]), *map(float, np.percentile(v[1:], [2.5, 97.5]))]


def points(D, names):
    return {f: dict(zip(names, map(float, x[0]))) for f, x in D.items()}


def part_a(Rt, et, mt, Rs, es, ms):
    """et, es: C1's error, photos x runs; mt, ms: MoGe-2's error on the same photos."""
    g = np.random.default_rng(0); A, B = (draws(R, np.c_[abs(e).mean(1), abs(m)], g) for R, e, m in ((Rt, et, mt), (Rs, es, ms))); q = {f: A[f][:, 0]/A[f][:, 1]/(B[f][:, 0]/B[f][:, 1]) for f in A}; v = ci(np.exp(np.mean(np.log(list(q.values())), 0)))
    return dict(R=v, verdict='too few places or repeated photos: opens K24 only' if v[0] <= .8 else 'neither too few places nor repeated photos' if v[0] >= .9 else 'unclear', family_R={f: ci(x) for f, x in q.items()}, train=points(A, ('c1', 'moge2')), stop=points(B, ('c1', 'moge2')))


def part_b(R, e):
    D = draws(R, np.c_[abs(e.mean(1)), abs(e).mean(1)], np.random.default_rng(0)); m = macro(D); v = ci(1-m[:, 0]/m[:, 1]); return dict(gain=v, verdict='random run differences matter' if v[0] >= .08 else 'not shown', family=points(D, ('average', 'single')))


def centre(R, x):
    """x minus its family's mean error over the other sites (sites equal)."""
    T = collections.defaultdict(lambda: collections.defaultdict(list)); [T[r['g']][r['scene']].append(v) for r, v in zip(R, x)]; m = {f: {s: float(np.mean(v)) for s, v in q.items()} for f, q in T.items()}; return np.array([v-(sum(m[r['g']].values())-m[r['g']][r['scene']])/(len(m[r['g']])-1) for r, v in zip(R, x)])


def part_c(R, e, q):
    """q: the ensemble's error. Statistic = gain of the half-and-half mix over the three-run mean, minus half of B's gain on the same photos and with the same constants."""
    b = e.mean(1); D = draws(R, np.c_[abs(centre(R, (b+q)/2)), abs(centre(R, b)), np.mean([abs(centre(R, x)) for x in e.T], 0)], np.random.default_rng(0)); m = macro(D); a, h = 1-m[:, 0]/m[:, 1], 1-m[:, 1]/m[:, 2]; v = ci(a-h/2); ok = v[0] >= .05 and v[1] > 0
    return dict(statistic=v, gain=ci(a), b_gain_here=ci(h), PASS=bool(ok), verdict='C1 is not at a floor' if ok else 'a miss says nothing', family=points(D, ('mix', 'base', 'single')))


class Fit:
    """C1 with slope and constant refitted (least squares, photos equal), then ridge from standardised tokens to the error that remains: (1/n) sum (y - x w)^2 + lam |w|^2."""
    def __init__(self, X, p, t):
        A = np.c_[p, np.ones(len(p))]; self.a = np.linalg.lstsq(A, t, rcond=None)[0]; y = A@self.a-t; self.mu, sd = X.mean(0), X.std(0); self.sd = np.where(sd > 1e-6, sd, 1); Z = (X-self.mu)/self.sd; self.l, self.V = np.linalg.eigh(Z.T@Z/len(Z)); self.u = self.V.T@(Z.T@y/len(Z))

    def __call__(self, X, p, t):
        """Remaining error, photos x (no correction, 13 penalties)."""
        y = self.a[0]*p+self.a[1]-t; return np.c_[y, y[:, None]-(X-self.mu)/self.sd@(self.V@(self.u[:, None]/(np.maximum(self.l, 0)[:, None]+LAM)))]


def folds(R):
    S = collections.defaultdict(set); [S[r['g']].add(r['scene']) for r in R]; F = {(f, s): i % 5 for f, v in S.items() for i, s in enumerate(sorted(v, key=lambda s: hashlib.sha256(f'k23:{f}:{s}'.encode()).hexdigest()))}; return np.array([F[r['g'], r['scene']] for r in R])


def part_d(Rt, Xt, pt, tt, Rs, Xs, ps, ts):
    """Xt, Xs: per run, photos x tokens; pt, ps: ln S of the runs, photos x runs; tt, ts: true ln S."""
    F, B, W, info = folds(Rt), [], [], []
    for k, X in enumerate(Xt):
        X = np.asarray(X, np.float64); E = np.zeros((len(Rt), 14))
        for j in range(5):
            i = F == j; E[i] = Fit(X[~i], pt[~i, k], tt[~i])(X[i], pt[i, k], tt[i])
        cv = np.mean([x.mean(0) for x in sites(Rt, abs(E)).values()], 0); b = int(cv.argmin()); m = Fit(X, pt[:, k], tt); q = m(np.asarray(Xs[k], np.float64), ps[:, k], ts); B.append(abs(q[:, 0])); W.append(abs(q[:, b])); info.append(dict(slope=float(m.a[0]), constant=float(m.a[1]), penalty='none' if b == 0 else float(LAM[b-1]), folds=[float(x) for x in cv]))
    D = draws(Rs, np.c_[np.mean(W, 0), np.mean(B, 0)], np.random.default_rng(0)); m = macro(D); v = ci(1-m[:, 0]/m[:, 1]); ok = v[0] >= .05 and v[1] > 0; return dict(gain=v, PASS=bool(ok), verdict='the readout holds it back: opens X3.3' if ok else 'not shown', runs=info, family=points(D, ('ridge', 'c1_refitted')))


# ---- checks and score
def saved(work):
    R, key = rows(); P = jl(f'{work}/preds.jsonl'); assert [(r['family'], r['id'], r['e'], r['role']) for r in R] == [(r['family'], r['id'], r['e'], r['role']) for r in P]; e, s0, s = (np.array([r[k] for r in P]) for k in ('e', 's0', 's')); assert s.shape == (len(R), 3) and np.isfinite(s).all(); return R, key, e, s0, s


def ensemble(work, R):
    """Mean of the four members' errors (median ln(pred / truth), no intrinsics) per photo."""
    M = [{r['id']: r for r in jl(f'{work}/ens/{m}.jsonl')} for m in ENS]; assert all(len(m) == len(R) and all(m[r['id']]['reg'] == 'U' and m[r['id']]['family'] == r['family'] and np.isfinite(m[r['id']]['e_med']) for r in R) for m in M); return np.mean([[m[r['id']]['e_med'] for r in R] for m in M], 0)


def check(work):
    from train_c1 import summary
    R, key, e, s0, s = saved(work); L = lists(R); old = np.load(f'{C1}/runs/frozen_{key}.npy', mmap_mode='r')[[r['k'] for r in R]]; q = abs(old-s0); print('lists match the fingerprints', {k: len(v) for k, v in L.items()}, '\nfrozen ln S against the values used in training: median |difference| %.5f, largest %.5f' % (np.median(q), q.max())); assert q.max() < .02; st = [i for i, r in enumerate(R) if r['role'] == 'stop']
    for k, x in enumerate(RUNS):
        a, b = jl(f'{C1}/runs/{x}/log.jsonl')[-1], summary([R[i] for i in st], (e+s[:, k]-s0)[st]); assert a['step'] == 1700; d = max(abs(a['stop'][f]-b[f]) for f in b); X = np.load(f'{work}/tokens_{x}.npy', mmap_mode='r'); print(x, 'all 1,129 stop photos repeat the logged step 1,700: largest difference over families %.5f' % d, 'tokens', X.shape, X.dtype); assert d < .002 and X.shape == (len(R), 2048) and np.isfinite(X).all()
    C = [R[i] for i in L['C_stop']]; ensemble(work, C); print('ensemble: four members,', len(C), 'photos each, no failure'); I = {r['id']: r for r in jl(f'{work}/ens/index.jsonl')}; assert all(I[r['id']]['e'] == r['e'] for r in C); print('ok')


def score(work, out):
    assert not os.path.exists(out), 'scored already'; check(work); R, _, e, s0, s = saved(work); L = lists(R); E, t = (e+s.T-s0).T, s0-e; pick = lambda i: [R[j] for j in i]; a, c, f = L['A_train_seen'], L['stop_clean'], L['C_stop']; tr = np.array([i for i, r in enumerate(R) if r['role'] == 'train']); X = [np.load(f'{work}/tokens_{x}.npy') for x in RUNS]
    o = dict(A=part_a(pick(a), E[a], e[a], pick(c), E[c], e[c]), B=part_b(pick(c), E[c]), C=part_c(pick(f), E[f], ensemble(work, pick(f))), D=part_d(pick(tr), [x[tr] for x in X], s[tr], t[tr], pick(c), [x[c] for x in X], s[c], t[c])); json.dump(o, open(out+'.tmp', 'w'), indent=1); os.replace(out+'.tmp', out)
    print(json.dumps(o, indent=1)); [print(k, v['verdict'], [round(x, 4) for x in v[n]]) for (k, v), n in zip(o.items(), ('R', 'gain', 'statistic', 'gain'))]


# ---- self test on made-up data
def made(g, per, n=None):
    """Rows with the real number of stop sites per family (or n places per family), `per` photos each."""
    return [dict(g=f, scene=i) for f, k in zip(FIVE, (27, 10, 13, 47, 50)) for i in range(n or k) for _ in range(per)]


def noise(g, R, sd):
    """Half of the variance belongs to the site."""
    c = {}; return np.array([c.setdefault((r['g'], r['scene']), g.normal())+g.normal() for r in R])*sd/2**.5


def selftest():
    def a(g, c):
        Rt, Rs = made(g, 1, 400), made(g, 4); mt, ms = noise(g, Rt, .15), noise(g, Rs, .2); k = .6*(.6 if c else 1); x, y = noise(g, Rt, .15*k), noise(g, Rs, .12); return part_a(Rt, x[:, None]+g.normal(0, .01, (len(Rt), 3)), mt, Rs, y[:, None]+g.normal(0, .01, (len(Rs), 3)), ms)['R'][0] <= .8
    def b(g, c):
        R = made(g, 4); return part_b(R, noise(g, R, .1)[:, None]+g.normal(0, .1 if c else .02, (len(R), 3)))['gain'][0] >= .08
    def c(g, c):        # not: both read the same floor, C1 adds run noise of .6 of it, the ensemble a constant. pass: a quarter of the variance is shared
        R = [r for r in made(g, 4) if r['g'] in FIVE[3:]]; f = noise(g, R, .15); return part_c(R, f[:, None]+g.normal(0, .02 if c else .09, (len(R), 3)), (.5*f+noise(g, R, .13) if c else f)+.08)['PASS']
    def d(g, c):        # tokens: 40 random directions; C1 reads one of them. pass: a second one also carries size. not: C1 only has a wrong slope and constant
        o = []
        for R in (made(g, 3, 150), made(g, 4)):
            Z = g.normal(size=(len(R), 40)); p = np.tile(.3*Z[:, :1], 3); o += [R, [Z@M+1 for M in Q], p, (p[:, 0]+.07*Z[:, 1] if c else 1.2*p[:, 0]+.1)+noise(g, R, .07)]
        return part_d(*o)['PASS']
    Q = np.random.default_rng(9).normal(size=(3, 40, 40)); ok = True
    for name, fn, n in (('A', a, 20), ('B', b, 20), ('C', c, 20), ('D', d, 10)):
        r = [sum(bool(fn(np.random.default_rng(s), w)) for s in range(n)) for w in (True, False)]; ok &= r[0] >= .95*n and r[1] <= .05*n; print(name, 'must pass: %d of %d' % (r[0], n), '| must not: %d of %d' % (r[1], n), flush=True)
    R = [dict(g='x', scene=s, role='train', id=str(s)) for s in range(3)]; guard({('x', 5)}, R)
    try:
        guard({('x', 1)}, R); ok = False
    except AssertionError:
        print('gate site refused')
    x = np.array([1., 3, 10, 20]); assert np.allclose(centre([dict(g='x', scene=s) for s in (0, 0, 1, 2)], x), [1-15, 3-15, 10-11, 20-6]); assert ok; print('ok')


def main(argc, *argv):
    c = argv[1]; n = int(argv[3]) if argc > 3 and c in ('predict', 'crops') else 0
    if c == 'score':
        assert argv[4:] == ('reviewed',), 'the word `reviewed` is needed'; score(*argv[2:4]); return 0
    dict(predict=lambda: predict(argv[2], n), crops=lambda: crops(argv[2], n), moge=lambda: moge(argv[2]), check=lambda: check(argv[2]), selftest=selftest)[c](); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
