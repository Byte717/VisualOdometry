"""Kill test K5 (idea X1.11): can size be learned without the dataset offset? Ridge on frozen MoGe-2 features, target y = -e, the log correction each photo needs. Marks: context/driver/X1_ideas.md, section 4, K5. Open choices: experiments/X1/K5/NOTES.md.
Arms: plain = pooled, with intercept; within = every family's mean taken off features and target, nothing added back at prediction; means = fitted on the family means only. constant = plain with the features switched off (reported only).

usage: python x1_offset.py pilot    <8 target dirs> <blind panel dir> <results dir> <out dir> [--n=300]    (GPU) features of a few photos, timing, checks, pictures; the errors are not written
       python x1_offset.py planted  <out dir>                                        (CPU) the whole fit on the pilot's real features with MADE-UP targets
       python x1_offset.py features <8 target dirs> <blind panel dir> <results dir> <out dir>              (GPU) train.npz and dev.npz
       python x1_offset.py score    <out dir> <result json>                          (CPU) the one look; refuses to run twice
       python x1_offset.py verdict  <result json> <c1 audit json>                    adds the C1 audit (second half of the kill mark), computes nothing new
       python x1_offset.py selftest"""
import collections
import hashlib
import json
import os
import sys
import time

import numpy as np

DIRS = ['ark', 'av2', 'ca', 'hs', 'ms1', 'ms2', 'pi', 'ta']
LAM = np.r_[10.**np.arange(-2, 6.1, .5), np.inf]          # penalties; inf = features off
ARMS, DRAWS = ('plain', 'within', 'means'), 2000


def sha(i):
    return hashlib.sha256(f'x1:{i}'.encode()).hexdigest()


# ---------------------------------------------------------------- photos to features (GPU)
def photos(dirs, panel, res, n):
    """C1 full views on 'train' sites, then the dev half of the Block B panel (blind copy, no truth). n > 0: that many per family, by hash."""
    from b_panel import FAM
    from train_c1 import load, shape
    D = dirs.split(','); assert sorted(os.path.basename(d) for d in D) == DIRS, 'roles need the full list of eight target dirs'; A = load(dirs); key = hashlib.sha256(json.dumps([[r['id'], r['v'], r['p']] for r in A]).encode()).hexdigest()[:12]; c = f'{os.path.dirname(D[0])}/runs/frozen_{key}.npy'; s0 = np.load(c) if os.path.exists(c) else np.full(len(A), np.nan)
    T = [dict(id=r['id'], f=r['g'], site=r['scene'], role=r['role'], e=r['e'], p=r['p'], s=r['s'], s0=float(q)) for r, q in zip(A, s0) if r['role'] == 'train' and r['v'] == 0]; shut = {(r['g'], r['scene']) for r in A if r['role'] != 'train'}; assert not shut & {(r['f'], r['site']) for r in T} and len({r['f'] for r in T}) == 7
    B = [r for r in map(json.loads, open(f'{panel}/index.jsonl')) if r['half'] == 'dev']; ids = {r['id'] for r in B}; E = {}
    for f, (p, _, _) in FAM.items():
        E.update({f"{f}/{r['id']}": r['e_med'] for r in map(json.loads, open(f'{res}/{p}/moge2.jsonl')) if r['reg'] == 'U' and 'e_med' in r and f"{f}/{r['id']}" in ids})
    V = [dict(id=r['id'], f=r['family'], site=r['scene'], role='dev', e=E[r['id']], p=f"{panel}/{r['npz']}", s=shape(*small(*r['hw'])), s0=np.nan) for r in B if r['id'] in E]; print('train', len(T), 'dev', len(V), 'dev photos without a MoGe-2 score', len(B)-len(V), flush=True)
    if n:
        few = lambda R, n: [r for f in sorted({r['f'] for r in R}) for r in sorted((r for r in R if r['f'] == f), key=lambda r: sha(r['id']))[:n]]; T, V = few(T, n), few(V, 8)
    return T, V


def small(h, w):
    k = min(1, 700/max(h, w)); return round(h*k), round(w*k)


def picture(r):
    """A photo at C1's input size, RGB. Dev photos first go through the steps the training views went through (long side at most 700 pixels, JPEG 95), as in Amendment 5 of C1."""
    import cv2

    import c1_panel
    import train_c1
    p = r['p']; return (c1_panel.prep if r['role'] == 'dev' else train_c1.prep)(np.load(p)['rgb'] if p.endswith('.npz') else cv2.imread(p)[..., ::-1])


def encode(m, R, bs=32, workers=4):
    """Class token and mean patch token of MoGe-2's last encoder layer (after its norm) at C1's input size, plus the frozen branch's own ln S as a check on the class token."""
    import torch

    class Photos(torch.utils.data.Dataset):
        def __len__(self):
            return len(R)

        def __getitem__(self, i):
            return torch.from_numpy(np.ascontiguousarray(picture(R[i]))).permute(2, 0, 1), i
    X, s, G = np.zeros((len(R), 2048), np.float32), np.zeros(len(R)), collections.defaultdict(list); [G[r['s']].append(i) for i, r in enumerate(R)]; E = m.encoder
    with torch.inference_mode():
        for x, i in torch.utils.data.DataLoader(Photos(), batch_sampler=[v[k:k+bs] for v in G.values() for k in range(0, len(v), bs)], num_workers=workers):
            with torch.autocast('cuda', torch.float16):
                t, c = E.backbone.get_intermediate_layers((x.cuda().float()/255-E.image_mean)/E.image_std, n=E.intermediate_layers, return_class_token=True)[-1]
            X[i.numpy()] = torch.cat([c.float(), t.float().mean(1)], 1).cpu().numpy(); s[i.numpy()] = m.scale_head(c.float())[:, 0].float().cpu().numpy()
    assert np.isfinite(X).all(); return X, s


def sheet(R, path, n=8, h=150):
    import cv2
    L = []
    for f in sorted({r['f'] for r in R}):
        q = [picture(r)[..., ::-1] for r in [r for r in R if r['f'] == f][:n]]; q = np.concatenate([cv2.resize(x, (round(h*x.shape[1]/x.shape[0]), h), interpolation=cv2.INTER_AREA) for x in q], 1); q = cv2.copyMakeBorder(q[:, :2000], 0, 4, 0, max(0, 2000-q.shape[1]), cv2.BORDER_CONSTANT); L.append(cv2.putText(q, f, (6, 20), 0, .6, (0, 255, 255), 2))
    cv2.imwrite(path, np.concatenate(L), [cv2.IMWRITE_JPEG_QUALITY, 85])


def extract(argv, n):
    import torch

    import models
    dirs, panel, res, out = argv[2:6]; os.makedirs(out, exist_ok=True); T, V = photos(dirs, panel, res, n); m = models.load('moge2').m; o = {}
    for name, R in (('train', T), ('dev', V)):
        t0 = time.time(); X, s = encode(m, R); dt = time.time()-t0; d = np.array([a-r['s0'] for a, r in zip(s, R)]); q = {k: np.array([r[k] for r in R]) for k in ('id', 'f', 'site', 'role')}
        if not n:                  # the errors go to disk only for the real run
            q['e'] = np.array([r['e'] for r in R])
        np.savez(f'{out}/{"pilot_" if n else ""}{name}.npz', x=X.astype(np.float16), **q); c = collections.Counter(r['f'] for r in R)
        o[name] = dict(photos=len(R), seconds=round(dt, 1), per_second=round(len(R)/dt, 1), families={f: dict(photos=k, sites=len({r['site'] for r in R if r['f'] == f})) for f, k in sorted(c.items())}, roles=dict(collections.Counter(r['role'] for r in R)), lnS_against_c1_cache=dict(compared=int(np.isfinite(d).sum()), max_abs=float(np.nanmax(abs(d))), median_abs=float(np.nanmedian(abs(d)))) if np.isfinite(d).any() else None, x_abs_max=float(abs(X).max()))
        if n:                      # the same photos in other batches
            j = np.random.default_rng(0).permutation(len(R))[:200]; Y, _ = encode(m, [R[i] for i in j], 7); o[name]['rebatch_rms_over_sd'] = float(np.sqrt(np.mean((Y-X[j])**2))/X.std(0).mean()); sheet(R, f'{out}/pilot_{name}.jpg')
        print(name, json.dumps(o[name]), flush=True)
    o['gpu'] = torch.cuda.get_device_name(); o['mem_gb'] = torch.cuda.max_memory_allocated()/1e9; json.dump(o, open(f'{out}/{"pilot" if n else "features"}.json', 'w'), indent=1); print('DONE', o['gpu'], round(o['mem_gb'], 1), 'GB', flush=True)


# ---------------------------------------------------------------- features to numbers (CPU)
def pack(x, y, f, site):
    """Per family: features, target y = -e, site number, weight (photos equal within a site, sites equal within the family)."""
    o = {}
    for k in sorted(set(f.tolist())):
        q = f == k; _, i, n = np.unique(site[q], return_inverse=True, return_counts=True); o[k] = dict(x=x[q].astype(np.float64), y=np.asarray(y[q], float), s=i, w=1/(len(n)*n[i]))
    return o


def stats(d):
    m, u = d['w'] @ d['x'], d['w'] @ d['y']; Z = (d['x']-m)*d['w'][:, None]**.5; return m, u, Z.T @ Z, Z.T @ ((d['y']-u)*d['w']**.5)


def fit(S, arm):
    """Families equal. Minimises weighted squared error + penalty x |b|^2, features scaled by their within-family sd (the same scale for all arms). Returns one b per penalty, the mean of the training families' mean features, and the offset."""
    M, U, W, C = (np.array(v) for v in zip(*S)); mx, mu, k = M.mean(0), U.mean(), len(S); W, C = W.mean(0), C.mean(0); sd = np.sqrt(np.diag(W))+1e-6; N = (M-mx)/sd; Cb = N.T @ (U-mu)/k; W, C = W/sd/sd[:, None], C/sd
    if arm == 'means':             # at most one direction per family
        _, v, Q = np.linalg.svd(N/k**.5, full_matrices=False); v, Q, c = v**2, Q.T, Cb
    else:
        c = C+Cb*(arm == 'plain'); v, Q = np.linalg.eigh(W+(N.T @ N/k if arm == 'plain' else 0))
    return (Q @ ((Q.T @ c)[:, None]/(np.maximum(v, 0)[:, None]+LAM))/sd[:, None]).T, mx, 0. if arm == 'within' else mu


def predict(x, m, j=slice(None)):
    return (x-m[1]) @ m[0][j].T+m[2]


class Fits:
    """Fits by set of training families, kept because the inner and outer folds share them."""
    def __init__(self, D):
        self.D = D; self.S = {f: stats(d) for f, d in D.items()}; self.got = {}

    def __call__(self, T, arm):
        k = tuple(sorted(T)), arm
        if k not in self.got:
            self.got[k] = fit([self.S[f] for f in k[0]], arm)
        return self.got[k]

    def best(self, T, arm):
        """Penalty with the lowest family-equal |error| when each training family is left out in turn; the largest one on a tie. The family under test is not used."""
        L = np.mean([self.D[f]['w'] @ abs(predict(self.D[f]['x'], self([t for t in T if t != f], arm))-self.D[f]['y'][:, None]) for f in T], 0); return len(L)-1-int(np.argmin(L[::-1]))


def table(D, P):
    """Mean |y - p| by family, gains in % against p = 0, 95% intervals over sites (families fixed), and the difference within - plain in points."""
    g = np.random.default_rng(0); K = list(P); A = np.zeros((DRAWS, len(K)+1)); a = np.zeros(len(K)+1); fam = {}; ci = lambda pt, v: [float(pt)]+[float(q) for q in np.percentile(v, [2.5, 97.5])]
    for f, d in D.items():
        r = abs(np.c_[d['y'], np.array([d['y']-P[k][f] for k in K]).T]); n = np.bincount(d['s']); s = np.array([np.bincount(d['s'], c)/n for c in r.T]).T; B = s[g.integers(len(s), size=(DRAWS, len(s)))].mean(1); A += B/len(D); a += s.mean(0)/len(D); fam[f] = dict(sites=len(s), photos=len(r), before=float(s[:, 0].mean()), **{k: ci(100*(1-s[:, i+1].mean()/s[:, 0].mean()), 100*(1-B[:, i+1]/B[:, 0])) for i, k in enumerate(K)})
    G, h = 100*(1-A[:, 1:]/A[:, :1]), 100*(1-a[1:]/a[0]); i, j = K.index('within'), K.index('plain'); o = dict(before=float(a[0]), gain={k: ci(h[q], G[:, q]) for q, k in enumerate(K)}, within_minus_plain=ci(h[i]-h[j], G[:, i]-G[:, j]), family=fam)
    import c1_audit
    c = lambda v, w: v-w @ v; o['within_family_line'] = {k: c1_audit.line(*(np.concatenate(q) for q in zip(*[(c(d['y'], d['w']), c(P[k][f], d['w']), d['w']) for f, d in D.items()]))) for k in ('plain', 'within')}; return o


def run(D, V=None, keep=None):
    """Each family left out in turn; then, if given, the dev half V with all families in training. keep, if given, receives the predictions."""
    F = Fits(D); o, P, lam = {}, {k: {} for k in ARMS+('constant',)}, {}
    for f in D:
        T = [t for t in D if t != f]
        for a in ARMS:
            j = F.best(T, a); lam[f'{f}|{a}'] = float(LAM[j]); P[a][f] = predict(D[f]['x'], F(T, a), j)
        P['constant'][f] = np.full(len(D[f]['y']), F(T, 'plain')[2])
    o['held'] = table(D, P)
    Q = None
    if V:
        j = {a: F.best(list(D), a) for a in ARMS}; lam.update({f'all|{a}': float(LAM[q]) for a, q in j.items()}); Q = dict({a: {f: predict(d['x'], F(list(D), a), j[a]) for f, d in V.items()} for a in ARMS}, constant={f: np.full(len(d['y']), F(list(D), 'plain')[2]) for f, d in V.items()}); o['dev'] = table(V, Q)
    if keep is not None:
        keep.update(train=P, dev=Q)
    o['penalty'] = lam; return o


def verdict(o, slope=None):
    """The committed marks. Only the held-out families decide. Kill needs both halves; if both a pass and a kill hold, the kill stands."""
    h = o['held']; b, a = h['gain']['within'], h['gain']['plain']; none = sum(v['within'][0] <= 0 for v in h['family'].values()); p = b[0] >= 3 and b[1] > 0 and b[0]-a[0] >= 3; k = none >= 5
    return dict(gain_at_least_3=b[0] >= 3, interval_above_0=b[1] > 0, three_points_over_plain=b[0]-a[0] >= 3, families_without_gain=none, c1_audit_slope=slope,
                verdict='KILL' if k and slope is not None and slope <= .10 else 'KILL, if the C1 audit shows a within-family slope of .10 or less (pending)' if k and slope is None else 'PASS' if p else 'BETWEEN')


def show(o):
    r = lambda v: ' '.join(f'{x:+.1f}' for x in v)
    for n in ('held', 'dev'):
        if n in o:
            print(n, 'mean |e| %.4f' % o[n]['before'], {k: r(v) for k, v in o[n]['gain'].items()}, 'within - plain', r(o[n]['within_minus_plain']), '\n   line', {k: {a: round(b, 3) for a, b in v.items()} for k, v in o[n]['within_family_line'].items()})
            [print('  ', f, v['sites'], 'sites', v['photos'], 'photos %.4f' % v['before'], {k: r(v[k]) for k in ARMS+('constant',)}) for f, v in o[n]['family'].items()]
    print('penalty', o['penalty'], '\n', o.get('verdict'))


def read(p, role, e=True):
    z = np.load(p); assert set(z['role'].tolist()) == {role}, 'a site with another role'; return pack(z['x'], -z['e'] if e else np.zeros(len(z['x'])), z['f'], z['site'])


def planted(D, kind, g, sig=.2, off=.2, noise=.06):
    """Made-up targets on given features. size: one relation shared by all families, plus a family offset; shared: the same without offsets; offset: family offset only; flip: a relation inside every family whose sign changes from family to family, plus offset."""
    u = g.normal(size=next(iter(D.values()))['x'].shape[1]); M = np.mean([q['w'] @ q['x'] for q in D.values()], 0); u /= np.sqrt(np.mean([q['w'] @ (q['x']-q['w'] @ q['x'])**2 for q in D.values()], 0))+1e-6; k = np.sqrt(np.mean([q['w'] @ ((q['x']-q['w'] @ q['x']) @ u)**2 for q in D.values()])); o = {}
    for i, (f, q) in enumerate(D.items()):
        z = (q['x']-(q['w'] @ q['x'] if kind == 'flip' else M)) @ u/k; o[f] = dict(q, y=(0 if kind == 'shared' else g.normal(0, off))+dict(size=sig, shared=sig, offset=0, flip=sig*(-1)**i)[kind]*z+g.normal(0, noise, len(z)))
    return o


def world(g, d=200, look=.5):
    """Made-up features: a family look, a site part, a photo part. Site counts about as in the real families."""
    x, f, s = [], [], []; q = g.normal(size=(d, d))/d**.5
    for i, n in enumerate((250, 330, 6, 170, 400, 300, 60)):
        k = 60 if n == 6 else 4; c = g.normal(size=(n, d))+look*g.normal(size=d); x.append((c.repeat(k, 0)+.7*g.normal(size=(n*k, d))) @ q); f += [f'f{i}']*n*k; s += [f'{i}_{j}' for j in range(n) for _ in range(k)]
    return pack(np.concatenate(x), np.zeros(len(f)), np.array(f), np.array(s))


def selftest():
    g = np.random.default_rng(0); D = planted(world(g, 12), 'size', g); S = [stats(d) for d in D.values()]          # 1. closed form against a direct solve
    X, y, w = (np.concatenate([d[k] for d in D.values()]) for k in 'xyw'); w = w/7; sd = np.sqrt(np.mean([np.diag(s[2]) for s in S], 0))+1e-6; j = int(np.where(LAM == 1)[0][0])
    for arm in ('plain', 'within'):
        mx, mu = np.mean([s[0] for s in S], 0), np.mean([s[1] for s in S]); Z, t = ((X-mx)/sd, y-mu) if arm == 'plain' else (np.concatenate([(d['x']-s[0])/sd for d, s in zip(D.values(), S)]), np.concatenate([d['y']-s[1] for d, s in zip(D.values(), S)])); b = np.linalg.lstsq(np.r_[Z*w[:, None]**.5, np.eye(12)], np.r_[t*w**.5, np.zeros(12)], rcond=None)[0]; m = fit(S, arm); assert np.allclose(b/sd, m[0][j]) and np.allclose(predict(X[:5], m, j), (X[:5]-mx) @ (b/sd)+(mu if arm == 'plain' else 0))
    E = {f: dict(d, y=d['y']+7*i) for i, (f, d) in enumerate(D.items())}; a, b = (fit([stats(d) for d in q.values()], 'within') for q in (D, E)); assert np.allclose(a[0], b[0]) and b[2] == 0 and not a[0][-1].any(); print('closed form ok; family offsets of 0 to 42 leave the within arm unchanged ok')
    audit = {'low': .05, 'high': .30, 'none': None}; want = dict(size=('PASS',)*3, offset=('KILL', 'BETWEEN', 'KILL, if'), flip=('KILL', 'BETWEEN', 'KILL, if'), shared=('BETWEEN',)*3)      # 2. known answers, in a world where the seven made-up offsets do mislead the plain arm
    for kind, v in want.items():
        g = np.random.default_rng(101); o = run(planted(world(g), kind, g)); q = {k: verdict(o, s)['verdict'] for k, s in audit.items()}; print(kind, {k: [round(x, 1) for x in u] for k, u in o['held']['gain'].items()}, 'families without gain', verdict(o)['families_without_gain'], q); assert all(q[k].startswith(x) for k, x in zip(audit, v)), kind
    n = collections.Counter()                                                                                       # 3. how often chance decides
    for i in range(40):
        for kind in ('size', 'offset', 'flip'):
            g = np.random.default_rng(200+i); q = verdict(run(planted(world(g), kind, g))); n[kind, q['verdict'].split(',')[0]] += 1
    print('40 made-up worlds each (KILL = first half of the kill mark)', dict(n)); assert n['size', 'PASS'] >= 20 and n['flip', 'KILL'] >= 32 and n['offset', 'PASS']+n['flip', 'PASS'] <= 3
    try:                                                                                                            # 4. another role is refused
        p = f"{os.environ.get('TMPDIR', '/tmp')}/x1_offset_{os.getpid()}.npz"; np.savez(p, x=np.zeros((2, 3)), e=np.zeros(2), f=np.array(['a', 'a']), site=np.array(['s', 't']), role=np.array(['train', 'gate'])); read(p, 'train'); raise SystemExit('a gate site was accepted')
    except AssertionError:
        print('gate site refused ok\nok')
    finally:
        os.remove(p)


def main(argc, *argv):
    if argv[1] == 'selftest':
        selftest(); return 0
    if argv[1] in ('pilot', 'features'):
        extract(argv, next((int(a[4:]) for a in argv if a.startswith('--n=')), 300) if argv[1] == 'pilot' else 0); return 0
    if argv[1] == 'planted':
        for kind in ('size', 'offset', 'flip'):
            t0 = time.time(); o = run(planted(read(f'{argv[2]}/pilot_train.npz', 'train', False), kind, np.random.default_rng(5))); o['verdict'] = verdict(o); print('\nMADE-UP TARGET', kind, round(time.time()-t0), 's'); show(o)
        return 0
    if argv[1] == 'score':
        d, out = argv[2:4]; assert not os.path.exists(out), 'scored already: one look only'; T, V = read(f'{d}/train.npz', 'train'), read(f'{d}/dev.npz', 'dev'); assert len(T) == 7 and len(V) == 10 and not set(T) & set(V) and [sum(len(q['y']) for q in D.values()) for D in (T, V)] == [16455, 330], 'features not complete'; P = {}; o = run(T, V, P); o['verdict'] = verdict(o)
        with open(f'{os.path.dirname(out)}/records.jsonl', 'w') as h:      # one line per photo: e and the correction each arm predicts
            for n in ('train', 'dev'):
                z = np.load(f'{d}/{n}.npz'); z = {k: z[k] for k in ('id', 'f', 'site', 'e')}; [h.write(json.dumps(dict(id=str(z['id'][i]), family=f, site=str(z['site'][i]), part=n, e=float(z['e'][i]), **{a: float(P[n][a][f][k]) for a in P[n]}))+'\n') for f in P[n]['plain'] for k, i in enumerate(np.flatnonzero(z['f'] == f))]
    else:
        out = argv[2]; o = json.load(open(out)); o['verdict'] = verdict(o, json.load(open(argv[3]))['bench']['within_family']['slope'])
    json.dump(o, open(out, 'w'), indent=1); show(o); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
