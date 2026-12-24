"""X1 kill test K6: do sharp pixels carry size? (context/driver/X1_ideas.md, K6; open choices in experiments/X1/K6/NOTES.md)
16 random 224 px windows per photo, only from stored frames with long side >= 1,000 px. Frozen DINOv2 ViT-B sees one window; a small head votes ln(true metres across the window) = ln(224 Z / f).
Two arms with the same windows, seeds and batches: `sharp` = stored pixels; `control` = the frame shrunk to the 1,200-token size of the scale branch (train_c1.prep) and enlarged back.

usage: python x1_detail.py feats <targets dir> <source dir> <blind panel dir> <work dir> [--enc=dino|spec] [--per=0]    windows and features: C1 `train` sites and the dev half (photo, ensemble depth and focal only; no truth)
       python x1_detail.py fit <work dir>                               five heads per arm; the step is chosen on a tenth of the train sites; writes heads.pt and the dev votes
       python x1_detail.py noise <work dir>                             size of a `gain` that is not there, on held-out C1 train sites
       python x1_detail.py pilot <targets dir> <source dir> <panel dir> <work dir>    timing, share of windows with known depth, contrast lost by the control, pictures; computes no vote and no error
       python x1_detail.py score <work dir> <panel dir> <out json>      THE ONE LOOK: opens the truth of the dev half; refuses to run twice
       python x1_detail.py selftest <empty dir> [--enc=spec|dino]       made-up worlds with known answers
<targets dir> holds the eight native target dirs, <source dir> the stored frames, <panel dir> = Block B panel with blind/, full/, truth/. Judge half, gate sites and stop sites are never opened."""
import collections
import hashlib
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch

import train_c1
from b_score import weights

S, N, LONG, KNOWN, SEEDS = 224, 16, 1000, 100, 5            # window px, windows per photo, smallest long side, fewest known depth pixels per window, heads per arm
ARMS = ('sharp', 'control')
DIRS = ('ark', 'av2', 'ca', 'hs', 'pi', 'ta', 'ms1', 'ms2')
SEVEN = {'ARKitScenes', 'Argoverse2', 'CARLA', 'Hypersim', 'PanoInfinigen', 'TartanAirV2', 'MetricScenes'}
BANNED = ('delivery_area', 'pipes', 'terrace')              # ETH3D scenes that stay locked ('terrace' exactly, not 'terrains')
DINO = ('facebook/dinov2-base', 'f9e44c814b77203eaa57a6bdbbd535f21ede1415')
H = dict(width=256, lr=3e-4, wd=.05, bs=1024, steps=10000, every=100, inner=.10)
cv2.setNumThreads(1)


def opt(argv, k, d):
    return next((type(d)(a[len(k)+3:]) for a in argv if a.startswith(f'--{k}=')), d)


def sha(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:16], 16)


def windows(i, h, w):
    g = np.random.default_rng(sha(f'x1:{i}')); return np.stack([g.integers(0, h-S+1, N), g.integers(0, w-S+1, N)], 1)


def big(hw):
    return max(hw) >= LONG and min(hw) >= S


def metres(d, f, W):
    """ln metres across each window from measured depth; nan where fewer than KNOWN pixels are known."""
    o = np.full(len(W), np.nan)
    for k, (y, x) in enumerate(W):
        q = d[y:y+S, x:x+S]; q = q[np.isfinite(q) & (q > 0)]
        if q.size >= KNOWN:
            o[k] = math.log(S*float(np.median(q))/f)
    return o


def ens_metres(lz, f, hw, W):
    """The same from the ensemble's log depth (long side 384) and focal; also its median depth in the window."""
    ky, kx = lz.shape[0]/hw[0], lz.shape[1]/hw[1]; z = np.array([np.nanmedian(lz[round(y*ky):round((y+S)*ky), round(x*kx):round((x+S)*kx)].astype(np.float64)) for y, x in W]); return z+math.log(S/f), np.exp(z)


def control(im):
    return cv2.resize(train_c1.prep(im), im.shape[1::-1], interpolation=cv2.INTER_CUBIC)


def shapes(p):
    import zipfile
    from numpy.lib import format as F
    with zipfile.ZipFile(p) as z, z.open('rgb.npy') as f:
        return (F.read_array_header_1_0 if F.read_magic(f) == (1, 0) else F.read_array_header_2_0)(f)[0][:2]


def train_rows(tgt, src):
    """Frames of C1 `train` sites that pass the C1 filter and are large enough. Roles come from the full list of eight target dirs, exactly as in training."""
    R = train_c1.load(','.join(f'{tgt}/{k}' for k in DIRS)); assert {r['g'] for r in R} == SEVEN, 'roles need all seven families'
    shut = {(r['g'], r['scene']) for r in R if r['role'] != 'train'}; I = {}; o = []
    for k in DIRS:
        if os.path.exists(f'{src}/{k}/index.jsonl'):
            I.update({(r['family'], r['id']): f"{src}/{k}/{r['npz']}" for r in map(json.loads, open(f'{src}/{k}/index.jsonl'))})
    for r in R:
        if r['v'] == 0 and r['role'] == 'train' and (r['family'], r['id']) in I:
            o.append(dict(id=r['id'], family=r['g'], scene=r['scene'], npz=I[r['family'], r['id']]))
    miss = collections.Counter(r['g'] for r in R if r['v'] == 0 and r['role'] == 'train' and (r['family'], r['id']) not in I); assert not miss, f'source frames missing: {dict(miss)}'; o = [r for r in o if big(shapes(r['npz']))]; assert o and not {(r['family'], r['scene']) for r in o} & shut, 'gate or stop site'
    print('train photos >= 1,000 px', dict(collections.Counter(r['family'] for r in o)), 'sites', {f: len({r['scene'] for r in o if r['family'] == f}) for f in sorted({r['family'] for r in o})}, flush=True); return o


def dev_rows(blind):
    """Dev half only. Judge rows are dropped before any path is built."""
    A = [r for r in map(json.loads, open(f'{blind}/index.jsonl')) if r['half'] == 'dev']; o = [dict(id=r['id'], family=r['family'], scene=r['scene'], stage1=r['stage1'], hw=r['hw'], npz=f"{blind}/{r['npz']}") for r in A if big(r['hw'])]; assert not any(r['family'] == 'ETH3D' and r['scene'] in BANNED for r in A)
    print('dev photos', len(A), '>= 1,000 px', dict(collections.Counter(r['family'] for r in o)), 'sites', {f: len({r['scene'] for r in o if r['family'] == f}) for f in sorted({r['family'] for r in o})}, flush=True); return o, len(A)


class Photos(torch.utils.data.Dataset):
    def __init__(self, rows, dev):
        self.r, self.dev = rows, dev

    def __len__(self):
        return len(self.r)

    def __getitem__(self, i):
        r = self.r[i]; z = np.load(r['npz']); im = z['rgb']; h, w = im.shape[:2]; W = windows(r['id'], h, w); e = np.full(N, np.nan)
        if self.dev:
            y, e = ens_metres(z['logz'], float(z['f']), (h, w), W); k = np.ones(N, bool)
        else:
            d = z['depth']; d = cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST) if d.shape != (h, w) else d; y = metres(d, float(z['K'][0, 0]), W); k = np.isfinite(y)
        c = control(im); x = np.stack([[a[p:p+S, q:q+S] for a in (im, c)] for p, q in W[k]]) if k.any() else np.zeros((0, 2, S, S, 3), np.uint8); return i, torch.from_numpy(x), W[k], y[k], e[k]


def same(x):                        # keeps the small arrays as numpy: as shared tensors each one would hold an open file
    return x


def loader(rows, dev, workers=8):
    return torch.utils.data.DataLoader(Photos(rows, dev), batch_size=None, collate_fn=same, num_workers=workers, prefetch_factor=4 if workers else None)


def encoder(name):
    """`dino`: class token and mean patch token of frozen DINOv2 ViT-B (1,536 numbers). `spec`: a stand-in without weights for the self test on the Mac (radial log power spectrum)."""
    if name == 'spec':
        fy, fx = np.meshgrid(np.fft.fftfreq(S), np.fft.rfftfreq(S), indexing='ij'); b = torch.from_numpy(np.minimum((np.hypot(fy, fx)*2*48).astype(int), 47).ravel()); cnt = torch.bincount(b, minlength=48).clamp(min=1); win = torch.hann_window(S)[:, None]*torch.hann_window(S)[None]

        def f(x):
            g = x.float().mean(-1); p = torch.fft.rfft2((g-g.mean((1, 2), keepdim=True))*win).abs().square().flatten(1); return torch.log(torch.zeros(len(x), 48).index_add_(1, b, p)/cnt+1)
        return f
    from transformers import Dinov2Model
    m = Dinov2Model.from_pretrained(DINO[0], revision=DINO[1]).cuda().eval(); mu, sd = [torch.tensor(v).cuda().view(1, 3, 1, 1) for v in ([.485, .456, .406], [.229, .224, .225])]

    @torch.inference_mode()
    def f(x):
        with torch.autocast('cuda', torch.float16):
            t = m((x.cuda(non_blocking=True).permute(0, 3, 1, 2).float()/255-mu)/sd).last_hidden_state.float()
        assert t.shape[1] == 257; return torch.cat([t[:, 0], t[:, 1:].mean(1)], 1).cpu()
    return f


def feats(rows, dev, enc, path, workers=8):
    X, I, W, Y, E, buf, t0 = [], [], [], [], [], [], time.time()

    def flush():
        x = torch.cat(buf); X.append(enc(x.flatten(0, 1)).view(len(x), 2, -1).numpy().astype(np.float16)); buf.clear()
    for n, (i, x, w, y, e) in enumerate(loader(rows, dev, workers)):
        if len(x):
            buf.append(x); I += [i]*len(x); W.append(w); Y.append(y); E.append(e)
        if sum(map(len, buf)) >= 128:
            flush()
        if (n+1) % 500 == 0:
            print(path, n+1, 'photos', round((time.time()-t0)/(n+1), 4), 's/photo', flush=True)
    if buf:
        flush()
    X = np.concatenate(X); assert np.isfinite(X).all() and len(X) == len(I); np.savez(path+'.tmp.npz', X=X, i=np.array(I), win=np.concatenate(W), y=np.concatenate(Y), z=np.concatenate(E), rows=json.dumps(rows)); os.replace(path+'.tmp.npz', path); print('DONE', path, X.shape, round(time.time()-t0), 's', flush=True)


def inner(C, key, share):
    """A share of the sites of each family, by hash."""
    st = collections.defaultdict(set); [st[r['family']].add(r['scene']) for r in C]; o = {(f, x) for f, s in st.items() for x in sorted(s, key=lambda x: sha(f'{key}:{f}:{x}'))[:max(1, round(share*len(s)))]}; return np.array([(r['family'], r['scene']) in o for r in C]), o


def heads(X, y, C, t, v, Q, seeds):
    """One small network per seed, squared error on ln metres, windows drawn with families, sites and windows equal; the best step on the windows `v`. Returns the mean vote on Q, the weights and (step, error)."""
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; w = np.zeros(len(C)); [w.__setitem__(m, weights([r for r, a in zip(C, m) if a])) for m in (t, v)]; fi, vi = np.where(t)[0], torch.from_numpy(np.where(v)[0]).to(dev); X, Q = [torch.from_numpy(a.astype(np.float32)) for a in (X, Q)]; mu, sd = X[fi].mean(0), X[fi].std(0)+1e-3; X, Q = ((X-mu)/sd).to(dev), ((Q-mu)/sd).to(dev); m0 = float((w[t]*y[t]).sum()); Y, wv = torch.from_numpy(y.astype(np.float32)).to(dev), torch.from_numpy(w[v]).float().to(dev); out, nets, log = [], [], []
    for s in seeds:
        torch.manual_seed(s); g = np.random.default_rng(s); net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], H['width']), torch.nn.GELU(), torch.nn.Linear(H['width'], 1)).to(dev); o = torch.optim.AdamW(net.parameters(), lr=H['lr'], weight_decay=H['wd']); best = (np.inf, 0, None); J = torch.from_numpy(g.choice(fi, size=(H['steps'], H['bs']), p=w[fi]/w[fi].sum())).to(dev)
        for k in range(H['steps']):
            L = (net(X[J[k]])[:, 0]+m0-Y[J[k]]).square().mean(); o.zero_grad(set_to_none=True); L.backward(); o.step()
            if (k+1) % H['every'] == 0:
                with torch.no_grad():
                    q = float((wv*(net(X[vi])[:, 0]+m0-Y[vi]).square()).sum())
                if q < best[0]:
                    best = (q, k+1, {n: p.detach().cpu().clone() for n, p in net.state_dict().items()})
        net.load_state_dict(best[2]); nets.append(best[2]); log.append((best[1], round(math.sqrt(best[0]), 4)))
        with torch.no_grad():
            out.append((net(Q)[:, 0]+m0).cpu().numpy())
    return np.mean(out, 0), dict(mu=mu, sd=sd, m0=m0, nets=nets), log


def fit(work):
    """Same small network, seeds and batches for both arms; each arm keeps its own best step on the inner sites."""
    z = np.load(f'{work}/train.npz'); R = json.loads(str(z['rows'])); C = [R[k] for k in z['i']]; y = z['y']; v, I = inner(C, 'x1k6', H['inner']); D = np.load(f'{work}/dev.npz'); X, Q = z['X'], D['X']; V, W, log = {}, {}, {}; w = weights([r for r, a in zip(C, v) if a]); print('windows to fit', int((~v).sum()), 'inner', int(v.sum()), 'inner sites', dict(collections.Counter(f for f, _ in I)), 'spread of a constant vote on inner sites %.3f' % math.sqrt((w*(y[v]-(w*y[v]).sum())**2).sum()), flush=True)
    for a, arm in enumerate(ARMS):
        V[arm], W[arm], log[arm] = heads(X[:, a], y, C, ~v, v, Q[:, a], range(SEEDS)); print(arm, 'step and error on inner sites, per seed', log[arm], flush=True)
    torch.save(W, f'{work}/heads.pt'); json.dump(dict(H, dino=DINO, log=log, inner=sorted(map(list, I))), open(f'{work}/fit.json', 'w')); np.savez(f'{work}/votes.npz', i=D['i'], win=D['win'], ens=D['y'], z=D['z'], rows=str(D['rows']), **V)


def noise(work):
    """How large a `gain` appears when there is none? C1 train sites only: a fifth of them is held out and plays the scored set. Never opens the dev half."""
    z = np.load(f'{work}/train.npz'); R = json.loads(str(z['rows'])); C = [R[k] for k in z['i']]; y, i, X = z['y'], z['i'], z['X']; h, _ = inner(C, 'x1k6noise', .2); v, _ = inner(C, 'x1k6', H['inner']); v &= ~h; t = ~h & ~v; half, _ = inner(C, 'x1k6half', .5); CH = [r for r, a in zip(C, h) if a]; o = {}

    def vote(a, y, t, seeds):
        return heads(X[:, a], y, C, t, v, X[h, a], seeds)[0]-y[h]
    b = vote(1, y, t, range(SEEDS)); o['control, other seeds'] = gain(CH, vote(1, y, t, range(SEEDS, 2*SEEDS)), b); o['control, two halves of the train sites'] = gain(CH, vote(1, y, t & half, range(SEEDS)), vote(1, y, t & ~half, range(SEEDS))); print(o, flush=True)
    for s in range(4):                  # all windows of a photo take the median label of another photo: nothing in them says it
        g = np.random.default_rng(s); q = np.array([np.median(y[i == k]) if (i == k).any() else np.nan for k in range(len(R))]); ok = np.where(np.isfinite(q))[0]; m = q.copy(); m[ok] = q[g.permutation(ok)]; u = m[i]; o[f'labels of other photos, {s}'] = gain(CH, vote(0, u, t, range(SEEDS)), vote(1, u, t, range(SEEDS))); print(s, o[f'labels of other photos, {s}'], flush=True)
    json.dump(dict(held_out_sites=len({(r['family'], r['scene']) for r in CH}), windows=int(h.sum()), gain=o), open(f'{work}/noise.json', 'w'), indent=1)


def boot(R, M, stat, n=2000, seed=0):
    """Point value and 95% interval of stat(mean moments). M: one row of moments per row of R; mean within site, sites equal within family, families equal; sites are drawn again within families."""
    T = collections.defaultdict(lambda: collections.defaultdict(list)); [T[r['family']][r['scene']].append(m) for r, m in zip(R, M)]; g = np.random.default_rng(seed); P, A = 0, 0
    for f in T:
        q = np.array([np.mean(v, 0) for v in T[f].values()]); P = P+q.mean(0)/len(T); A = A+q[g.integers(len(q), size=(n, len(q)))].mean(1)/len(T)
    return [float(stat(P))]+[float(x) for x in np.percentile(stat(A), [2.5, 97.5])]


def var(m, a, b):
    return np.maximum(m[..., b]-m[..., a]**2, 1e-12)


def gain(C, s, c):
    """Share (in %) by which the sharp votes cut the spread (standard deviation round the arm's own mean) of the control votes."""
    return boot(C, np.stack([s, s*s, c, c*c], 1), lambda m: 100*(1-np.sqrt(var(m, 0, 1)/var(m, 2, 3))))


def stage1(P, e, c, total):
    """Block B's Stage 1 rule with the X1 weighting. Source error s = e + c."""
    s = e+c; M = np.stack([e, e*e, s, s*s, e*s], 1); o = dict(n=len(P), coverage=len(P)/total, ratio=boot(P, M, lambda m: np.sqrt(var(m, 2, 3)/var(m, 0, 1))), corr=boot(P, M, lambda m: (m[..., 4]-m[..., 0]*m[..., 2])/np.sqrt(var(m, 0, 1)*var(m, 2, 3)))); o['stop'] = [k for k, x in (('spread', o['ratio'][0] > 1.5), ('correlation', o['corr'][0] > .3), ('coverage', o['coverage'] < .5)) if x]; return o


def judge(C, s, c, P, e, corr, total):
    """The fixed marks. C, s, c: windows with truth and the vote error of both arms. P, e, corr: photos, ensemble error, correction from the median sharp vote."""
    g = gain(C, s, c); q = stage1(P, e, corr, total); v = 'KILL' if g[0] < 5 else 'PASS' if g[0] >= 10 and g[1] > 0 and not q['stop'] else 'NEITHER'; return dict(verdict=v, detail_gain=g, stage1=q)


def score(work, panel, out):
    assert not os.path.exists(out), 'already scored: one look only'
    z = np.load(f'{work}/votes.npz'); R = json.loads(str(z['rows'])); _, total = dev_rows(f'{panel}/blind'); T = {r['id']: r for r in map(json.loads, open(f'{panel}/truth/truth.jsonl')) if r['id'] in {q['id'] for q in R}}; F = {r['id']: r for r in map(json.loads, open(f'{panel}/full/index.jsonl')) if r['half'] == 'dev'}; C, P, E, L = [], [], [], []
    for k, r in enumerate(R):
        if T[r['id']]['e_ens'] is None:
            print('no ensemble error, left out:', r['id']); continue
        q = z['i'] == k; f = np.load(f"{panel}/full/{F[r['id']]['npz']}"); d = f['depth']; assert d.shape == tuple(r['hw']) and q.sum() == N, r['id']
        t = metres(d, float(f['K'][0, 0]), z['win'][q]); a, b, n = z['sharp'][q], z['control'][q], z['ens'][q]; near = z['z'][q] <= 80; e = T[r['id']]['e_ens']; P.append(r); E.append([e]+[float(np.median(v-n)) for v in (a, b)]+[float(np.median((a-n)[near])) if near.any() else np.nan])
        for j in np.where(np.isfinite(t))[0]:
            C.append(r); L.append([a[j]-t[j], b[j]-t[j], n[j]-t[j], t[j]])
    E, L = np.array(E), np.array(L); o = judge(C, L[:, 0], L[:, 1], P, E[:, 0], E[:, 1], len(R)); w = weights(C); sd = lambda x, w=w: float(np.sqrt((w*(x-(w*x).sum()/w.sum())**2).sum()/w.sum())); fams = sorted({r['family'] for r in P}); FC, FP = np.array([r['family'] for r in C]), np.array([r['family'] for r in P]); s1 = np.array([r['stage1'] for r in P]); ns = np.isfinite(E[:, 3])
    cen = lambda x, F, W: x-np.array([(W[F == f]*x[F == f]).sum()/W[F == f].sum() for f in F]); wf = lambda x: cen(x, FC, w)
    o['only_reported'] = dict(photos=len(P), windows=len(C), coverage_all_dev=len(P)/total, spread=dict(sharp=sd(L[:, 0]), control=sd(L[:, 1]), ensemble=sd(L[:, 2]), constant_vote=sd(L[:, 3])), mean=dict(sharp=float((w*L[:, 0]).sum()), control=float((w*L[:, 1]).sum())), gain_within_family=gain(C, wf(L[:, 0]), wf(L[:, 1])),
                              family={f: dict(photos=int((FP == f).sum()), windows=int((FC == f).sum()), sharp=sd(L[FC == f, 0], w[FC == f]), control=sd(L[FC == f, 1], w[FC == f]), constant_vote=sd(L[FC == f, 3], w[FC == f]), mean_sharp=float((w*L[:, 0])[FC == f].sum()/w[FC == f].sum()), mean_control=float((w*L[:, 1])[FC == f].sum()/w[FC == f].sum())) for f in fams},
                              stage1_control_arm=stage1(P, E[:, 0], E[:, 2], len(R)), stage1_no_window_beyond_80m=stage1([p for p, x in zip(P, ns) if x], E[ns, 0], E[ns, 3], len(R)), stage1_equal_photos=dict(ratio=float((E[:, 0]+E[:, 1]).std()/E[:, 0].std()), corr=float(np.corrcoef(E[:, 0], E[:, 0]+E[:, 1])[0, 1])), stage1_block_b_photos=dict(n=int(s1.sum()), ratio=float((E[:, 0]+E[:, 1])[s1].std()/E[s1, 0].std()), corr=float(np.corrcoef(E[s1, 0], (E[:, 0]+E[:, 1])[s1])[0, 1])) if s1.sum() > 2 else None)
    json.dump(o, open(out, 'w'), indent=1); print(json.dumps(o, indent=1), flush=True); return o


def lost(a, c):
    """Share of the window's brightness variance that the control removes, and grey levels (rms) of what is removed."""
    g = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float64) for x in (a, c)]; d = g[0]-g[1]; return d.var()/max(g[0].var(), 1e-6), d.std()


def pilot(tgt, src, panel, work, n=24):
    os.makedirs(work, exist_ok=True); A = train_rows(tgt, src); by = collections.defaultdict(list); [by[r['family']].append(r) for r in sorted(A, key=lambda r: sha(f"x1:{r['id']}"))]; A = [r for f in sorted(by) for r in by[f][:n]]; B, total = dev_rows(f'{panel}/blind'); F = {r['id']: r for r in map(json.loads, open(f'{panel}/full/index.jsonl')) if r['half'] == 'dev'}; o = dict(dev_total=total, dev_large=len(B), train={}, dev={})
    for name, rows in (('train', A), ('dev', B)):
        q = collections.defaultdict(list); tiles = collections.defaultdict(list)
        for r in rows:
            z = np.load(r['npz']); im = z['rgb']; h, w = im.shape[:2]; W = windows(r['id'], h, w); t = z if name == 'train' else np.load(f"{panel}/full/{F[r['id']]['npz']}"); d = t['depth']; assert name == 'train' or d.shape == (h, w); d = cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST) if d.shape != (h, w) else d; m = metres(d, float(t['K'][0, 0]), W); c = control(im); k = train_c1.shape(h, w)
            q[r['family']].append([np.isfinite(m).mean(), k[1]/w, *np.median([lost(im[y:y+S, x:x+S], c[y:y+S, x:x+S]) for y, x in W], 0)]+([] if name == 'train' else [(ens_metres(z['logz'], float(z['f']), (h, w), W)[1] > 80).mean()]))
            if len(tiles[r['family']]) < 4:
                j = int(np.argmax(np.isfinite(m))); y, x = W[j]; tiles[r['family']].append(np.hstack([im[y:y+S, x:x+S], c[y:y+S, x:x+S]]))
        for f in sorted(q):
            v = np.array(q[f]); o[name][f] = dict(photos=len(v), known=float(v[:, 0].mean()), photos_without=int((v[:, 0] == 0).sum()), shrink=float(np.median(v[:, 1])), variance_lost=float(np.median(v[:, 2])), grey_lost=float(np.median(v[:, 3])), **({} if name == 'train' else dict(beyond_80m=float(v[:, 4].mean()))))
            print(name, f, {k: round(x, 4) for k, x in o[name][f].items()}, flush=True)
        G = [cv2.putText(np.hstack((tiles[f]+[tiles[f][0]*0]*4)[:4]), f, (4, 14), 0, .45, (255, 255, 0), 1) for f in sorted(tiles)]; cv2.imwrite(f'{work}/pilot_{name}.png', np.vstack(G)[..., ::-1])
    if torch.cuda.is_available():
        e = encoder('dino'); feats(A[:8], False, e, f'{work}/pilot_warm.npz'); t = time.time(); feats(A, False, e, f'{work}/pilot_train.npz'); o['s_per_photo'] = (time.time()-t)/len(A); X = np.load(f'{work}/pilot_train.npz')['X'].astype(np.float32); o['cosine_sharp_control'] = float(np.median((X[:, 0]*X[:, 1]).sum(1)/np.linalg.norm(X[:, 0], axis=1)/np.linalg.norm(X[:, 1], axis=1))); o['mem_gb'] = torch.cuda.max_memory_allocated()/1e9; b = torch.randint(0, 256, (256, S, S, 3), dtype=torch.uint8); t = time.time(); [e(b) for _ in range(8)]; o['windows_per_s_gpu_only'] = 2048/(time.time()-t)
    json.dump(o, open(f'{work}/pilot.json', 'w'), indent=1); print(json.dumps({k: v for k, v in o.items() if k not in ('train', 'dev')}, indent=1), flush=True)


def world(d, code, seed):
    """Made-up photos in the real file formats. Size is written into the wavelength of a grain over a 1/f background: `fine` 2 to 2.6 px (shrinking buries it), `coarse` 8 to 32 px (both arms show it), `none` not at all.
    The files of gate sites, stop sites and the judge half are not written, so any attempt to open them fails."""
    g = np.random.default_rng(seed); lo, hi = math.log(.5), math.log(20); fy, fx = np.meshgrid(np.fft.fftfreq(768), np.fft.rfftfreq(1024), indexing='ij'); fr = np.hypot(fy, fx); fr[0, 0] = 1

    def band(p, s=.05):
        x = np.fft.irfft2(np.fft.rfft2(g.normal(size=(768, 1024)))*np.exp(-np.log(fr*p)**2/(2*s*s)), s=(768, 1024)); return x/x.std()

    def photo():
        lm = g.uniform(lo, hi); u = (lm-lo)/(hi-lo); f = g.uniform(700, 1200); Z = math.exp(lm+g.normal(0, .15))*f/S; x = np.fft.irfft2(np.fft.rfft2(g.normal(size=(768, 1024)))/fr*(fr < 1), s=(768, 1024)); x = 128+30*(x-x.mean())/x.std()+g.normal(0, 2, (768, 1024)); x += 12*band(2+.6*u if code == 'fine' else 8*4**u) if code != 'none' else 0; return np.repeat(np.clip(x, 0, 255).astype(np.uint8)[..., None], 3, 2), Z, f
    P = f'{d}/panel'; [os.makedirs(f'{d}/{p}', exist_ok=True) for p in [f'{a}/{k}' for a in ('tgt', 'src') for k in DIRS]+['panel/blind', 'panel/full', 'panel/truth']]; fams = dict(zip(DIRS, ('ARKitScenes', 'Argoverse2', 'CARLA', 'Hypersim', 'PanoInfinigen', 'TartanAirV2', 'MetricScenes-photo', 'MetricScenes-video'))); T = {k: [dict(id=f'{k}_{s}_{j}', v=0, img='x.jpg', hw=[525, 700], family=f, scene=f'{k}_{s}', e=.1, al=.05, n=999, fov=60.) for s in range(14) for j in range(3)] for k, f in fams.items()}
    ro = train_c1.roles([r for v in T.values() for r in v])
    for k, v in T.items():
        open(f'{d}/tgt/{k}/index.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in v); open(f'{d}/src/{k}/index.jsonl', 'w').writelines(json.dumps(dict(id=r['id'], family=r['family'], scene=r['scene'], npz=r['id']+'.npz'))+'\n' for r in v)
        for r in v:
            if ro[train_c1.fam(r)[0], r['scene']] == 'train':
                im, Z, f = photo(); im = im[:480, :640] if k in ('pi', 'ta', 'ms2') else im; np.savez(f"{d}/src/{k}/{r['id']}.npz", rgb=im, depth=np.full([x//(2 if k == 'ms1' else 1) for x in im.shape[:2]], Z, np.float32), K=np.array([[f, 0, 512], [0, f, 384], [0, 0, 1]], np.float32))
    bi, fu, tr = [], [], []
    for a in range(5):
        for s in range(16):
            for j in range(2):
                i = f'F{a}/{s}/{j}'; n = i.replace('/', '__')+'.npz'; h = ('dev', 'judge')[s % 2]; bi.append(dict(id=i, family=f'F{a}', scene=str(s), half=h, stage1=h == 'dev' and j == 0, npz=n, hw=[768, 1024])); fu.append(dict(id=i, family=f'F{a}', scene=str(s), half=h, npz=n)); e = float(g.normal(0, .25)); tr.append(dict(id=i, e_ens=e))
                if h == 'dev':
                    im, Z, f = photo(); dep = np.full((768, 1024), Z, np.float32); dep[:, :300] = 0; np.savez(f'{P}/blind/{n}', rgb=im, logz=np.full((288, 384), math.log(Z)+e, np.float16), f=f*math.exp(g.normal(0, .03))); np.savez(f'{P}/full/{n}', rgb=im, depth=dep, K=np.array([[f, 0, 512], [0, f, 384], [0, 0, 1]], np.float32))
    [open(f'{P}/{p}', 'w').writelines(json.dumps(r)+'\n' for r in v) for p, v in (('blind/index.jsonl', bi), ('full/index.jsonl', fu), ('truth/truth.jsonl', tr))]; return P


def selftest(d, enc):
    """1. The marks on made-up errors with known answers. 2. The whole path, files to verdict, on made-up photos (few, so the heads stop at 2,000 steps at most)."""
    H['steps'] = 2000; g = np.random.default_rng(0); P = [dict(family=f'f{f}', scene=f's{s}') for f in range(7) for s in range(40) for _ in range(4)]; C = [p for p in P for _ in range(16)]; e = g.normal(0, .16, len(P)); u = g.normal(size=len(C)); rep = lambda x: np.repeat(x, 16)
    for name, k, c, want in (('gain 20%, independent', .8, -e+g.normal(0, .18, len(P)), 'PASS'), ('gain 20%, repeats the ensemble', .8, g.normal(0, .05, len(P)), 'NEITHER'), ('gain 20%, noisy photo vote', .8, -e+g.normal(0, .40, len(P)), 'NEITHER'), ('gain 7%', .93, -e+g.normal(0, .18, len(P)), 'NEITHER'), ('gain 0%', 1., -e+g.normal(0, .18, len(P)), 'KILL'), ('sharp worse', 1.1, -e+g.normal(0, .18, len(P)), 'KILL')):
        r = judge(C, .4*k*u+.3, .4*u-.2, P, e, c, len(P)); print('%-32s want %-8s got %-8s gain %s ratio %.2f corr %.2f stop %s' % (name, want, r['verdict'], [round(x, 2) for x in r['detail_gain']], r['stage1']['ratio'][0], r['stage1']['corr'][0], r['stage1']['stop'])); assert r['verdict'] == want and abs(r['detail_gain'][0]-100*(1-k)) < .01
    v = rep(g.normal(0, .5, len(P))); b = v+g.normal(0, .3, len(C)); t = boot(C, np.stack([v, v*v, b, b*b], 1), lambda m: 100*(1-np.sqrt(var(m, 0, 1)/var(m, 2, 3)))); assert abs(t[0]-100*(1-.5/math.hypot(.5, .3))) < 3 and t[1] < t[0] < t[2]; f = encoder(enc)
    for k, (code, want) in enumerate((('fine', 'PASS'), ('coarse', 'KILL'), ('none', 'KILL'))):          # `none`: 59 train sites leave some noise in the fit, so NEITHER is accepted there
        w = f'{d}/{code}'; t0 = time.time(); p = world(w, code, k); A, (B, _) = train_rows(f'{w}/tgt', f'{w}/src'), dev_rows(f'{p}/blind'); assert {r['family'] for r in A} == {'ARKitScenes', 'Argoverse2', 'CARLA', 'Hypersim', 'MetricScenes'}; feats(A, False, f, f'{w}/train.npz', 4); feats(B, True, f, f'{w}/dev.npz', 4); fit(w); o = score(w, p, f'{w}/score.json'); print('WORLD', code, 'want', want, 'got', o['verdict'], 'gain', [round(x, 1) for x in o['detail_gain']], round(time.time()-t0), 's\n', flush=True); assert o['verdict'] == want or code == 'none' and o['verdict'] != 'PASS'
        z = np.load(f'{w}/dev.npz'); y = np.load(f'{w}/train.npz'); assert abs(np.median(y['y'])-(math.log(.5)+math.log(20))/2) < .4 and len(z['y']) == 80*N
        try:
            score(w, p, f'{w}/score.json'); raise SystemExit('second look was allowed')
        except AssertionError:
            pass
    print('ok')


def main(argc, *argv):
    if argv[1] == 'feats':
        tgt, src, blind, work = argv[2:6]; os.makedirs(work, exist_ok=True); e = encoder(opt(argv, 'enc', 'dino')); A, (B, _) = train_rows(tgt, src), dev_rows(blind); per = opt(argv, 'per', 0)
        if per:                         # rehearsal only: a few photos per family, by hash
            by = collections.defaultdict(list); [by[r['family']].append(r) for r in sorted(A, key=lambda r: sha(f"x1:{r['id']}"))]; A = [r for v in by.values() for r in v[:per]]
        feats(A, False, e, f'{work}/train.npz'); feats(B, True, e, f'{work}/dev.npz')
    elif argv[1] == 'fit':
        fit(argv[2])
    elif argv[1] == 'noise':
        noise(argv[2])
    elif argv[1] == 'pilot':
        pilot(*argv[2:6])
    elif argv[1] == 'score':
        score(*argv[2:5])
    else:
        selftest(argv[2], opt(argv, 'enc', 'spec'))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
