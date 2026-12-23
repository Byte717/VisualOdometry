"""X1 tests K3 (is the error the models share a DINO error?) and K4 (can a memory of measured patches tell size?). Marks: context/driver/X1_ideas.md, with K3's Amendment 1. Open choices: experiments/X1/K3/NOTES.md.
Only `k3` and `k4` read the truth of the dev half, and each refuses to run twice. The judge half and the gate sites are never opened.

usage: python x1_trunk.py fetch                       three trunks at pinned revisions (needs HF_HUB_OFFLINE=0)
       python x1_trunk.py views <work> <src root> [n]  training views (full frames, roles train and stop) and dev photos. With n: pilot, n train and n/4 stop views per family, no dev photo
       python x1_trunk.py cells <work>                measured metres across the 64 cells of each training view (CPU)
       python x1_trunk.py moge <work>                 frozen MoGe-2: median ln depth of the training views, and its own features (positive control)
       python x1_trunk.py feats <trunk> <work>        8 x 8 grid of features plus the mean. Trunks: dinov2 dinov2_378 dinov2_224 siglip2 vjepa2
       python x1_trunk.py fit <trunk|moge2> <work>    five heads; stop sites choose the step; predictions for the dev photos
       python x1_trunk.py k3 <work> <out json> reviewed    K3, one look. The word `reviewed` stands for the hold in Amendment 1
       python x1_trunk.py lookup <trunk> <work>       K4 corrections and controls for the dev photos, no truth
       python x1_trunk.py k4 <work> <out json>        K4, one look
       python x1_trunk.py check <work> <out dir>      validity checks on training views only
       python x1_trunk.py power <work>                chance of each K3 verdict on made-up errors with the dev half's families and sites
       python x1_trunk.py selftest"""
import collections
import hashlib
import json
import math
import multiprocessing
import os
import sys
import time

import cv2
import numpy as np
import torch

TR = {'dinov2': ('facebook/dinov2-large', '47b73eefe95e8d44ec3623f8890bd894b6ea2d6c', 518), 'siglip2': ('google/siglip2-so400m-patch14-384', 'e8e487298228002f3d8a82e0cd5c8ea9c567f57f', 384), 'vjepa2': ('facebook/vjepa2-vitl-fpc64-256', 'b3c1679b7c34d3255ef3547f27c7b226aefab26f', 256)}
TR.update({f'dinov2_{p}': (*TR['dinov2'][:2], p) for p in (378, 224)}); GRID = {'siglip2': 'dinov2_378', 'vjepa2': 'dinov2_224'}; HEADS = (*TR, 'moge2')          # GRID: the control with the trunk's own number of patches
VO, U = os.environ.get('VO', ''), os.environ.get('USER', ''); C1 = f'/freespace/local/{U}/train/c1'; DIRS = ('ark', 'av2', 'ca', 'hs', 'pi', 'ta', 'ms1', 'ms2')
PANEL = {'iBims-1': 'mb/iBims-1', 'ZEDD': 'g1/zedd', 'NYUv2': 'mb/NYUv2', 'DDAD': 'mb/DDAD', 'KITTI': 'mb/KITTI', 'DIODE': 'mb/DIODE', 'RELLIS-3D': 'g1/rellis', 'ETH3D': 'mb/ETH3D', 'FIORD': 'g1/fiord', 'HAMMER': 'mb/HAMMER'}
G, FRAMES, NEED = 8, 16, 10        # grid; still frames given to the video trunk; measured pixels a cell needs
DRAWS, SHUF = 2000, 20
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def jl(p):
    return [json.loads(x) for x in open(p)]


def key(i):
    return hashlib.sha256(f'x1:{i}'.encode()).hexdigest()


def path(t):
    from huggingface_hub import snapshot_download
    return snapshot_download(TR[t][0], revision=TR[t][1], allow_patterns=['*.json', 'model.safetensors', 'README.md'], max_workers=2)


# ---- data
def views(work, src, n):
    import train_c1
    os.makedirs(work, exist_ok=True); L = [r for r in train_c1.load(','.join(f'{C1}/{d}' for d in DIRS)) if r['v'] == 0]; gate = {(r['g'], r['scene']) for r in L if r['role'] == 'gate'}; o, c = [], collections.Counter()
    for r in sorted((r for r in L if r['role'] in ('train', 'stop')), key=lambda r: key(r['id'])):
        assert (r['g'], r['scene']) not in gate; c[r['g'], r['role']] += 1
        if not n or c[r['g'], r['role']] <= (n if r['role'] == 'train' else n//4):
            o.append(dict(d=os.path.basename(os.path.dirname(r['p'])), id=r['id'], g=r['g'], family=r['family'], w=r['w'], scene=r['scene'], role=r['role'], e=r['e'], fov=r['fov'], hw=r['hw'], p=r['p']))
    N = {d: {r['id']: f"{src}/{d}/{r['npz']}" for r in jl(f'{src}/{d}/index.jsonl')} for d in DIRS}; o = [dict(r, npz=N[r['d']][r['id']]) for r in o]; miss = [r['npz'] for r in o if not os.path.exists(r['npz'])]; assert not miss, miss[:3]
    B = [] if n else [r for r in jl(f'{VO}/data/r4/B/blind/index.jsonl') if r['half'] == 'dev']; assert not any(r['family'] == 'ETH3D' and r['scene'] in ('delivery_area', 'pipes', 'terrace') for r in B)
    for f, R in (('views', o), ('dev', [dict(id=r['id'], family=r['family'], scene=r['scene'], half=r['half'], hw=r['hw'], npz=f"{VO}/data/r4/B/blind/{r['npz']}") for r in B])):
        open(f'{work}/{f}.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in R)
    print('views', {f'{g} {q}': (sum(r['g'] == g and r['role'] == q for r in o), len({r['scene'] for r in o if r['g'] == g and r['role'] == q})) for g in sorted({r['g'] for r in o}) for q in ('train', 'stop')}, 'gate sites left out', len(gate), 'dev photos', len(B), flush=True)


def grid(a, ok, need):
    """Median of `a` over the good pixels of each of the 8 x 8 cells; nan where fewer than `need` (a count) are good."""
    h, w = a.shape; y, x = np.linspace(0, h, G+1).round().astype(int), np.linspace(0, w, G+1).round().astype(int); o = np.full(G*G, np.nan)
    for i in range(G):
        for j in range(G):
            s = np.s_[y[i]:y[i+1], x[j]:x[j+1]]; b = a[s][ok[s]]
            if len(b) >= max(need, 1):
                o[i*G+j] = np.median(b)
    return o


def across(fov):
    """ln(cell width / focal length) for a view with this horizontal angle in degrees: add ln depth to get ln(metres across the cell)."""
    return math.log(2*math.tan(math.radians(fov)/2)/G)


def frame(r):
    """Picture and depth of a training view: the frame and the crop of `targets` in train_c1.py (view 0), so that MoGe-2 repeats the stored error. Dev photo: the blind panel's picture, no depth."""
    z = np.load(r['npz']); a = z['rgb']
    if 'half' in r:
        assert r['half'] == 'dev'; return a, None
    assert r['role'] in ('train', 'stop'); (h, w), d, K = a.shape[:2], z['depth'], z['K']; d = d if d.shape == (h, w) else cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST); cx, cy = float(K[0, 2]), float(K[1, 2]); u, t = min(cx, w-cx), min(cy, h-cy)
    x0, x1, y0, y1 = max(0, round(cx-u)), min(w, round(cx+u)), max(0, round(cy-t)), min(h, round(cy+t)); assert abs(math.degrees(2*math.atan((x1-x0)/2/K[0, 0]))-r['fov']) < 1e-3, r['npz']; return a[y0:y1, x0:x1], d[y0:y1, x0:x1]


def cell1(r):
    d = frame(r)[1]; v = np.isfinite(d) & (d > 0); return grid(np.log(np.where(v, d, 1)), v, NEED)+across(r['fov'])


def cells(work):
    R = jl(f'{work}/views.jsonl')
    with multiprocessing.Pool(4) as P:
        m = np.array(P.map(cell1, R, 16), np.float32)
    np.savez(f'{work}/cells.npz', id=np.array([r['id'] for r in R]), m=m); print('cells', len(R), 'views, known cells', {g: round(float(np.isfinite(m[[r['g'] == g for r in R]]).mean()), 3) for g in sorted({r['g'] for r in R})}, flush=True)


def measured(work, R):
    z = np.load(f'{work}/cells.npz'); assert list(z['id']) == [r['id'] for r in R]; return z['m']


def squeeze(im, s):
    h, w = im.shape[:2]; im = cv2.resize(im, (min(w, s), min(h, s)), interpolation=cv2.INTER_AREA) if max(h, w) > s else im; return im if im.shape[:2] == (s, s) else cv2.resize(im, (s, s), interpolation=cv2.INTER_LINEAR)


class Pics(torch.utils.data.Dataset):
    """Training views and dev photos, squeezed to a square; side None: untouched, with the depth."""
    def __init__(self, R, side):
        self.r, self.s = R, side

    def __len__(self):
        return len(self.r)

    def __getitem__(self, i):
        a, d = frame(self.r[i]); t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1); return (t(squeeze(a, self.s)), i) if self.s else (t(a), torch.zeros(0) if d is None else torch.from_numpy(np.ascontiguousarray(d)), i)


# ---- frozen networks
def pool(t, h, w):
    """B x hw x D patches -> B x 65 x D: the 8 x 8 grid row by row, then the mean of all patches."""
    t = t.float(); assert t.shape[1] == h*w; return torch.cat([torch.nn.functional.adaptive_avg_pool2d(t.transpose(1, 2).unflatten(2, (h, w)), G).flatten(2).transpose(1, 2), t.mean(1, keepdim=True)], 1)


class Trunk:
    def __init__(self, name):
        import transformers as tf
        self.n, self.s, p = name.split('_')[0], TR[name][2], path(name); self.m = dict(dinov2=tf.Dinov2Model, siglip2=tf.SiglipVisionModel, vjepa2=tf.VJEPA2Model)[self.n].from_pretrained(p, dtype=torch.float32).to(DEV).eval(); q = json.load(open(p+('/video_preprocessor_config.json' if name == 'vjepa2' else '/preprocessor_config.json')))
        self.mu, self.sd = (torch.tensor(q[k], device=DEV).view(1, 3, 1, 1) for k in ('image_mean', 'image_std'))

    @torch.inference_mode()
    def __call__(self, x):
        """uint8 B x 3 x s x s -> B x 65 x D"""
        x = (x.to(DEV).float()/255-self.mu)/self.sd
        with torch.autocast(DEV, torch.float16, enabled=DEV == 'cuda'):
            t = self.m.get_vision_features(x[:, None].repeat(1, FRAMES, 1, 1, 1)) if self.n == 'vjepa2' else self.m(x).last_hidden_state[:, 1 if self.n == 'dinov2' else 0:]
        t = t.unflatten(1, (FRAMES//2, -1)).float().mean(1) if self.n == 'vjepa2' else t; k = math.isqrt(t.shape[1]); return pool(t, k, k)


def feats(name, work, bs=32):
    T = Trunk(name)
    for part in ('views', 'dev'):
        R = jl(f'{work}/{part}.jsonl'); o = None; t0 = time.time()
        for x, i in torch.utils.data.DataLoader(Pics(R, T.s), batch_size=bs, num_workers=4):
            f = T(x).cpu().numpy().astype(np.float16); o = np.lib.format.open_memmap(f'{work}/{name}_{part}.tmp.npy', 'w+', np.float16, (len(R), *f.shape[1:])) if o is None else o; assert np.isfinite(f).all(); o[i.numpy()] = f
        if o is not None:
            o.flush(); os.replace(f'{work}/{name}_{part}.tmp.npy', f'{work}/{name}_{part}.npy'); print(name, part, o.shape, '%.1f images/s' % (len(R)/(time.time()-t0)), '%.1f GB' % (torch.cuda.max_memory_allocated()/1e9), flush=True)


def moge(work):
    """One picture at a time with the settings of `targets` in train_c1.py, on the source frames: lpm and e must come from the same run, because the stored 700 px JPEG alone moves MoGe-2's scale by 1 to 15%.
    Features: last layer after its norm, from this same run (dev photos: same settings, features only)."""
    import models
    m = models.load('moge2', DEV).m; H = {}; m.encoder.backbone.norm.register_forward_hook(lambda _, a, o: H.update(t=o)); m.encoder.register_forward_hook(lambda _, a, o: H.update(h=int(a[1]), w=int(a[2])))
    for part in ('views', 'dev'):
        R = jl(f'{work}/{part}.jsonl'); lp, e, X, t0 = np.full(len(R), np.nan), np.full(len(R), np.nan), np.zeros((len(R), G*G+1, 1024), np.float16), time.time()
        for x, g, i in torch.utils.data.DataLoader(Pics(R, None), batch_size=None, num_workers=4):
            with torch.inference_mode():
                d = m.infer(x.to(DEV).float()/255, num_tokens=2400, apply_mask=False, use_fp16=DEV == 'cuda')['depth'].float(); X[i] = pool(H['t'][:, 1:], H['h'], H['w'])[0].cpu().numpy()
                if part == 'views':
                    g = g.to(DEV); v = torch.isfinite(d) & (d > 0); lp[i] = float(d[v].log().median()); v &= torch.isfinite(g) & (g > 0); e[i] = float((d[v]/g[v]).log().median())
        np.save(f'{work}/moge2_{part}.npy', X)
        if part == 'views':
            q = abs(e-np.array([r['e'] for r in R])); np.savez(f'{work}/moge.npz', lpm=lp, e=e); print('moge', len(R), '%.1f images/s' % (len(R)/(time.time()-t0)), 'stored error repeated: median |difference| %.5f, 99%% %.5f, largest %.4f' % (np.median(q), np.percentile(q, 99), q.max()), flush=True); assert np.percentile(q, 99) < .01


# ---- K3
class Head(torch.nn.Module):
    def __init__(self, mu, sd, b, w=256):
        super().__init__(); self.register_buffer('mu', mu); self.register_buffer('sd', sd); self.b = b; self.i = torch.nn.Linear(mu.shape[-1], w); self.pos = torch.nn.Parameter(.02*torch.randn(G*G+1, w)); self.q = torch.nn.Parameter(.02*torch.randn(1, 1, w)); self.a = torch.nn.MultiheadAttention(w, 4, batch_first=True); self.n = torch.nn.LayerNorm(w)
        self.m = torch.nn.Sequential(torch.nn.Linear(w+1, w), torch.nn.GELU(), torch.nn.Dropout(.1), torch.nn.Linear(w, 1))

    def forward(self, x, a):
        k = self.i((x.float()-self.mu)/self.sd)+self.pos; return self.m(torch.cat([self.n(self.a(self.q.expand(len(x), -1, -1), k, k, need_weights=False)[0][:, 0]), a[:, None]], 1))[:, 0]+self.b


def mixture(R):
    """C1's sampling: families equal, parts of a family by weight, then site, then frame."""
    F = collections.defaultdict(dict); [F[r['g']].update({r['family']: r['w']}) for r in R]; s = collections.defaultdict(set); [s[r['family']].add(r['scene']) for r in R]; n = collections.Counter((r['family'], r['scene']) for r in R)
    return np.array([r['w']/sum(F[r['g']].values())/len(F)/len(s[r['family']])/n[r['family'], r['scene']] for r in R])


def heads(X, a, t, R, D, ad, dev, seeds=5, steps=3000, bs=256, lr=3e-4, every=100):
    """X, D: features of the views and of the dev photos. Returns dev predictions (seed x photo), stop-site predictions and the log."""
    from train_c1 import summary
    tr, st = (np.array([i for i, r in enumerate(R) if r['role'] == q]) for q in ('train', 'stop')); w = torch.from_numpy(mixture([R[i] for i in tr])); X, D = (torch.from_numpy(np.array(v)).to(dev) for v in (X, D)); a, ad, T = (torch.tensor(np.asarray(v), dtype=torch.float32, device=dev) for v in (a, ad, t)); RS = [dict(R[i], v=0) for i in st]
    x = X[tr[np.random.default_rng(0).choice(len(tr), min(len(tr), 2000), False)]].float(); mu, sd = (torch.cat([getattr(x[:, :-1].flatten(0, 1), f)(0)[None].expand(G*G, -1), getattr(x[:, -1], f)(0)[None]]) for f in ('mean', 'std')); b = float(np.sum(w.numpy()*np.asarray(t)[tr])); run = lambda m, X, a: torch.cat([m(X[k:k+1024], a[k:k+1024]) for k in range(0, len(X), 1024)]) if len(X) else torch.zeros(0)
    log = dict(constant=summary(RS, np.asarray(t)[st]-b), seeds=[]); P, Q = [], []
    for s in range(seeds):
        torch.manual_seed(s); m = Head(mu, sd+1e-6, b).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=.05); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1, (k+1)/100)*(.5+.5*math.cos(math.pi*k/steps))); g = torch.Generator().manual_seed(s); best, cur = (np.inf,), []
        for k in range(steps):
            i = torch.from_numpy(tr)[torch.multinomial(w, bs, True, generator=g)].to(dev); loss = (m(X[i], a[i])-T[i]).abs().mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step()
            if (k+1) % every == 0:
                with torch.inference_mode():
                    m.eval(); p = run(m, X[st], a[st]).cpu().numpy(); v = summary(RS, p-np.asarray(t)[st]); cur.append((k+1, round(float(loss), 4), round(v['macro'], 4))); best = (v['macro'], k+1, v, p, run(m, D, ad).cpu().numpy()) if v['macro'] < best[0] else best; m.train()
        P.append(best[4]); Q.append(best[3]); log['seeds'].append(dict(step=best[1], stop=best[2], curve=cur))
    log['stop_of_mean'] = summary(RS, np.mean(Q, 0)-np.asarray(t)[st]); return np.array(P), np.array(Q), log


def fit(name, work, **kw):
    R, D = jl(f'{work}/views.jsonl'), jl(f'{work}/dev.jsonl'); X = np.load(f'{work}/{name}_views.npy'); XD = np.load(f'{work}/{name}_dev.npy') if D else X[:0]; asp = lambda R: np.array([math.log(r['hw'][1]/r['hw'][0]) for r in R]); t = np.load(f'{work}/moge.npz')['lpm']-np.array([r['e'] for r in R]); t0 = time.time()
    P, Q, log = heads(X, asp(R), t, R, XD, asp(D), DEV, **kw); np.savez(f'{work}/{name}_pred.npz', id=np.array([r['id'] for r in D]), p=P, stop=Q); json.dump(log, open(f'{work}/{name}_fit.json', 'w'), indent=1)
    print(name, 'heads', round(time.time()-t0), 's; stop sites, mean |error|: constant %.4f' % log['constant']['macro'], 'heads', [round(s['stop']['macro'], 4) for s in log['seeds']], 'average %.4f' % log['stop_of_mean']['macro'], 'steps', [s['step'] for s in log['seeds']], flush=True)


def draws(R, n=DRAWS, seed=0):
    """Image weights: row 0 the data, then n site-bootstrap draws within families. Images equal within a site, sites within a family, families equal."""
    g = np.random.default_rng(seed); S = collections.defaultdict(lambda: collections.defaultdict(list)); [S[r['family']][r['scene']].append(i) for i, r in enumerate(R)]; W = np.zeros((n+1, len(R)))
    for f in sorted(S):
        v = [S[f][s] for s in sorted(S[f])]; c = np.vstack([np.ones(len(v)), g.multinomial(len(v), np.full(len(v), 1/len(v)), n)])
        for j, i in enumerate(v):
            W[:, i] = c[:, j:j+1]/len(S)/len(v)/len(i)
    return W


def cov(W, V, F=None):
    """Covariance matrix of the columns of V for every row of W. With F: around the family means of that row (within-family, pooled)."""
    o = 0
    for f in [None] if F is None else sorted(set(F)):
        m = slice(None) if f is None else np.asarray(F) == f; w, v = W[:, m], V[m]; n = w.sum(1)[:, None]; u = w@v/n; o = o+np.einsum('ni,ij,ik->njk', w, v, v)-n[..., None]*u[:, :, None]*u[:, None]
    return o/W.sum(1)[:, None, None]


def spread(W, x, y, F=None):
    """sd of x, sd of y and their correlation for every row of W."""
    c = cov(W, np.stack([x, y], 1), F); return np.sqrt(c[:, 0, 0]), np.sqrt(c[:, 1, 1]), c[:, 0, 1]/np.sqrt(c[:, 0, 0]*c[:, 1, 1])


def share(W, x, t, e, F):
    """Within family, p = c + a t + b e with p = t + x the head's ln depth, t the true ln depth, e the ensemble's error. Returns b / a for every row of W."""
    c = cov(W, np.stack([x+t, t, e], 1), F); q = np.linalg.solve(c[:, 1:, 1:], c[:, 1:, :1])[..., 0]; return q[:, 1]/q[:, 0]


def ci(v):
    return [round(float(q), 4) for q in (v[0], *np.nanpercentile(v[1:], [2.5, 97.5]))]


def mark3(drop, ratio, hi):
    """One trunk against one control. drop: fall of the correlation (value, low, high); ratio: sd over the control's; hi: upper end of the fall of the share."""
    kill = drop[0] < .05 or ratio > 1.3; return 'PASS' if drop[0] >= .15 and drop[1] > 0 and ratio <= 1.15 else 'KILL' if kill and hi < .20 else 'NOT RESOLVED' if kill else 'INCONCLUSIVE'


def k3(R, e, t, H, n=DRAWS):
    """R: dev rows; e: ensemble error; t: true ln depth; H: head errors. The marks of X1_ideas.md, K3, with Amendment 1."""
    W, F = draws(R, n), np.array([r['family'] for r in R]); S = {h: (*spread(W, x, e, F), share(W, x, t, e, F)) for h, x in H.items()}; o = {h: dict(rho=ci(q[2]), sd=ci(q[0]), share=ci(q[3]), sd_over_ensemble=ci(q[0]/q[1]), mean_abs=round(float(W[0]@abs(H[h])), 4), family={f: dict(n=int((F == f).sum()), rho=round(float(np.corrcoef(H[h][F == f], e[F == f])[0, 1]), 3), sd=round(float(H[h][F == f].std()), 3), mean=round(float(H[h][F == f].mean()), 3)) for f in sorted(set(F))}) for h, q in S.items()}
    for h, g in GRID.items():
        a = {c: dict(drop=ci(S[c][2]-S[h][2]), sd_ratio=ci(S[h][0]/S[c][0]), share_drop=ci(S[c][3]-S[h][3])) for c in ('dinov2', g)}; v = []
        for q in a.values():
            q['mark'] = mark3(q['drop'], q['sd_ratio'][0], q['share_drop'][2]); v.append(q['mark'])
        o[h].update(against=a, verdict=v[0] if v[0] == v[1] else 'NOT RESOLVED' if {'KILL', 'NOT RESOLVED'} & set(v) else 'INCONCLUSIVE')
    v = [o[h]['verdict'] for h in GRID]; no = [w for w, bad in (("control's spread above .20", o['dinov2']['sd'][0] > .20), ("MoGe-2 control's share not above 0", o['moge2']['share'][1] <= 0)) if bad]
    return dict(verdict='NOT READ' if no else 'PASS' if 'PASS' in v else 'KILL' if set(v) == {'KILL'} else 'NOT RESOLVED' if {'KILL', 'NOT RESOLVED'} & set(v) else 'INCONCLUSIVE', why_not_read=no, n=len(R), sites=len({(r['family'], r['scene']) for r in R}), ensemble=dict(sd=ci(S['dinov2'][1]), mean_abs=round(float(W[0]@abs(e)), 4)), heads=o)


def power(work, reps=300, n=300):
    """Made-up errors on the families and sites of the dev half; no truth is read. Ensemble spread .12, of which a .08 part is shared with every DINO head and with MoGe-2; half of each variance is common to a site.
    The heads' own noise: a part common to all heads (they see the same photo), the rest each head's own."""
    R = jl(f'{work}/dev.jsonl'); s = np.unique([f"{r['family']}/{r['scene']}" for r in R], return_inverse=True)[1]; g = np.random.default_rng(0); z = lambda sd: sd*(g.normal(size=s.max()+1)[s]+g.normal(size=len(s)))/2**.5; W = draws(R, 0)[0]; k = collections.defaultdict(float); [k.__setitem__(j, k[j]+w) for j, w in zip(s, W)]; print('dev half: photos', len(R), 'sites', len(k), 'effective sites with families equal %.0f' % (1/sum(v*v for v in k.values())), flush=True)
    for sd in (.15, .17, .20):
        for common in (0, .6):
            for name, sh in (('shares nothing', 0), ('shares all', 1)):
                c = collections.Counter(); D = []
                for _ in range(reps):
                    a, t, u = z(.08), z(.8), z((common*(sd**2-.08**2))**.5); e = a+z((.12**2-.08**2)**.5); own = lambda q: q*a+u+z((sd**2-q*.08**2-common*(sd**2-.08**2))**.5); o = k3(R, e, t, {h: own(sh if h in GRID else 1) for h in HEADS}, n); c[o['heads']['siglip2']['verdict'] if not o['why_not_read'] else 'NOT READ'] += 1; D.append([o['heads']['siglip2']['against']['dinov2'][q][0] for q in ('drop', 'share_drop')])
                print(f'head spread {sd}, noise common {common}, trunk {name}:', {q: round(v/reps, 2) for q, v in sorted(c.items())}, 'drop %.2f (sd %.2f), share drop %.2f (sd %.2f)' % tuple(np.stack([np.mean(D, 0), np.std(D, 0)], 1).ravel()), flush=True)


def truth(work):
    """Dev rows with the ensemble's error and MoGe-2's error and median ln depth (unknown intrinsics)."""
    D = jl(f'{work}/dev.jsonl'); ids = {r['id'] for r in D}; assert all(r['half'] == 'dev' for r in D); T = {r['id']: r['e_ens'] for r in jl(f'{VO}/data/r4/B/truth/truth.jsonl') if r['id'] in ids}; M = {f"{f}/{r['id']}": r for f, p in PANEL.items() for r in jl(f'{VO}/results/{p}/moge2.jsonl') if r['reg'] == 'U' and f"{f}/{r['id']}" in ids}
    R = [dict(r, k=k, e_ens=T[r['id']], e=M[r['id']]['e_med'], lpm=M[r['id']]['lpm']) for k, r in enumerate(D) if T[r['id']] is not None and 'e_med' in M.get(r['id'], {})]; print('dev photos', len(D), 'with truth', len(R), flush=True); return R


# ---- K4
def nearest(Q, M, S, k, need=4, K=512, chunk=512):
    """For each query the k closest memory rows that include at least `need` sites: the nearest row of the `need` nearest sites, then the nearest of the rest. Q, M unit length. -> index, 1 - cosine."""
    I, V = np.zeros((len(Q), k), int), np.zeros((len(Q), k), np.float32); K = min(K, len(M))
    for a in range(0, len(Q), chunk):
        v, j = (z.cpu().numpy() for z in (Q[a:a+chunk]@M.T).float().topk(K))
        for b in range(len(v)):
            f = np.sort(np.unique(S[j[b]], return_index=True)[1])[:need]
            if len(f) < need and K < len(M):
                I[a+b], V[a+b] = (z[0] for z in nearest(Q[a+b:a+b+1], M, S, k, need, K*8)); continue
            assert len(f) == need; o = np.sort(np.concatenate([f, np.setdiff1d(np.arange(k), f)[:k-need]])); I[a+b], V[a+b] = j[b][o], 1-v[b][o]
    return I, V


def wmed(x, w):
    """Weighted median of every row (b_score.wmed)."""
    o = np.argsort(x, 1); c = np.cumsum(np.take_along_axis(w, o, 1), 1); return np.take_along_axis(x, np.take_along_axis(o, (c >= c[:, -1:]/2).argmax(1)[:, None], 1), 1)[:, 0]


def correct(v, d, x):
    """v: vote per cell, d: distance of its matches, x: ln metres across the cell by the ensemble (nan: none). -> c, cells that agree within a factor 1.5, cells used."""
    u = np.where(np.isfinite(x))[0]; n = round(.3*len(u))
    if n < 1:
        return np.nan, 0, 0
    u = u[np.argsort(d[u], kind='stable')[:n]]; r = v[u]-x[u]; c = float(np.median(r)); return c, int((abs(r-c) <= math.log(1.5)).sum()), n


def memory(X, m, R, XD, x, dev):
    """X, m, R: features, ln metres and rows of the training views; XD, x: features and ensemble ln metres of the photos. Returns c, agree, used, shuffled (20 x photo) and whole, one value per photo."""
    assert all(r['role'] == 'train' for r in R); ids = {s: i for i, s in enumerate(sorted({(r['g'], r['scene']) for r in R}))}; site = np.array([ids[r['g'], r['scene']] for r in R]); fam = np.array([r['g'] for r in R]); ok = np.isfinite(m); X, XD = (torch.from_numpy(np.array(v)).to(dev) for v in (X, XD)); nq = len(XD)
    def unit(A, B):              # in parts: a million patches must fit the card
        mu = sum(a.float().sum(0) for a in A.split(2**16))/len(A); o = [torch.empty(v.shape, device=dev) for v in (A, B)]
        for v, q in zip((A, B), o):
            for i in range(0, len(v), 2**16):
                q[i:i+2**16] = torch.nn.functional.normalize(v[i:i+2**16].float()-mu, dim=-1)
        return o
    M, Q = unit(X[:, :-1][torch.from_numpy(ok).to(dev)], XD[:, :-1].flatten(0, 1)); lab, S, F = m[ok], np.repeat(site[:, None], G*G, 1)[ok], np.repeat(fam[:, None], G*G, 1)[ok]; I, V = nearest(Q, M, S, 16); w = 1/(V+1e-3); vote = lambda l: wmed(l[I], w).reshape(nq, -1); D = V.mean(1).reshape(nq, -1); go = lambda v: [np.array(z) for z in zip(*(correct(a, b, c) for a, b, c in zip(v, D, x)))]; c, agree, used = go(vote(lab)); g = np.random.default_rng(0); sh = []
    for _ in range(SHUF):
        l = lab.copy()
        for f in set(F):
            i = np.where(F == f)[0]; l[i] = lab[g.permutation(i)]
        sh.append(go(vote(l))[0])
    full = ok.sum(1) >= 8; L = np.array([np.median(a[b]) for a, b in zip(m[full], ok[full])]); M, Q = unit(X[torch.from_numpy(full).to(dev), -1], XD[:, -1]); J, V = nearest(Q, M, site[full], 8); whole = wmed(L[J], 1/(V+1e-3))-np.array([np.nanmedian(a) if np.isfinite(a).any() else np.nan for a in x])
    return dict(c=c, agree=agree, used=used, shuffled=np.array(sh), whole=whole), I, vote(lab)


def seen(D):
    """ln metres across each cell by the ensemble's own depth and focal length."""
    o = []
    for r in D:
        assert r['half'] == 'dev'; z = np.load(r['npz']); l = z['logz'].astype(np.float32); v = np.isfinite(l); o.append(grid(np.where(v, l, 0), v, .2*l.size/G**2)+math.log(r['hw'][1]/G/float(z['f'])))
    return np.array(o)


def lookup(name, work):
    R, D = jl(f'{work}/views.jsonl'), jl(f'{work}/dev.jsonl'); i = [k for k, r in enumerate(R) if r['role'] == 'train']; T = [R[k] for k in i]; o, _, _ = memory(np.load(f'{work}/{name}_views.npy', mmap_mode='r')[i], measured(work, R)[i], T, np.load(f'{work}/{name}_dev.npy'), seen(D), DEV)
    np.savez(f'{work}/{name}_look.npz', id=np.array([r['id'] for r in D]), **o); print(name, 'lookup done for', len(D), 'photos', flush=True)


def k4(R, e, o):
    """The marks of X1_ideas.md, K4: Block B's Stage 1 limits, and a smaller spread than both controls on the same photos."""
    cov = (o['agree'] >= 8) & np.isfinite(o['c']); W = draws(R); q = dict(n=len(R), coverage=ci(W@cov/W.sum(1)))
    if len(set(np.array([r['family'] for r in R])[cov])) < 1:
        return dict(q, verdict='KILL', why=['coverage'])
    Rc, ec = [r for r, v in zip(R, cov) if v], e[cov]; W = draws(Rc); sd, se, rho = spread(W, ec+o['c'][cov], ec); sh = np.mean([spread(W, ec+c[cov], ec)[0] for c in o['shuffled']], 0); wh, _, rw = spread(W, ec+o['whole'][cov], ec); q.update(covered=int(cov.sum()), sd_ensemble=ci(se), sd_source=ci(sd), ratio=ci(sd/se), corr=ci(rho), ratio_shuffled=ci(sh/se), ratio_whole=ci(wh/se), corr_whole=ci(rw), mean_source=round(float(W[0]@(ec+o['c'][cov])), 4), corr_c_with_error=ci(spread(W, o['c'][cov], ec)[2]))
    q['why'] = [k for k, bad in (('spread', q['ratio'][0] > 1.5), ('correlation', q['corr'][0] > .3), ('coverage', q['coverage'][0] < .5), ('not better than shuffled labels', sd[0] >= sh[0]), ('not better than whole-photo lookup', sd[0] >= wh[0])) if bad]; q['verdict'] = 'KILL' if q['why'] else 'PASS'; return q


# ---- checks
def reacts(N, im, g):
    """Noise in one cell of the picture: is it the same cell of the grid that changes most?"""
    a = squeeze(im, N.s); b = a.copy(); r, c = g.integers(G, size=2); s = np.s_[round(r*N.s/G):round((r+1)*N.s/G), round(c*N.s/G):round((c+1)*N.s/G)]; b[s] = g.integers(0, 256, b[s].shape); f = N(torch.from_numpy(np.stack([a, b])).permute(0, 3, 1, 2)); return int((f[0]-f[1])[:-1].norm(dim=-1).argmax()) == r*G+c


def check(work, out):
    """Training views only. Which cell reacts to a change of the picture; votes against measured metres on stop sites; a sheet of matches; does the MoGe-2 head share MoGe-2's own error on the stop sites (positive control only)."""
    os.makedirs(out, exist_ok=True); R = jl(f'{work}/views.jsonl'); m = measured(work, R); z = np.load(f'{work}/moge.npz'); d = abs(z['e']-np.array([r['e'] for r in R])); q = lambda g: m[[r['g'] == g for r in R]]; o = dict(known_cells={g: round(float(np.isfinite(q(g)).mean()), 3) for g in sorted({r['g'] for r in R})}, metres_across={g: [round(float(np.exp(v)), 3) for v in np.nanpercentile(q(g), [5, 50, 95])] for g in sorted({r['g'] for r in R})}, stored_error_repeated=[float(np.median(d)), float(d.max())]); g = np.random.default_rng(0)
    tr, st = ([i for i, r in enumerate(R) if r['role'] == q] for q in ('train', 'stop')); T, Z = [R[i] for i in tr], [dict(R[i], family=R[i]['g']) for i in st]; flat = np.argwhere(np.isfinite(m[tr])); e, t = np.array([r['e'] for r in Z]), np.array([z['lpm'][i]-R[i]['e'] for i in st]); x = np.load(f'{work}/moge2_pred.npz')['stop'].mean(0)-t; W, F = draws(Z), [r['g'] for r in Z]; o['positive_control_on_stop_sites'] = dict(share=ci(share(W, x, t, e, F)), rho=ci(spread(W, x, e, F)[2]), sd=ci(spread(W, x, e, F)[0]))
    for h in TR:
        N = Trunk(h); o[h] = dict(changed_cell_found='%d/16' % sum(reacts(N, frame(R[i])[0], g) for i in tr[:16])); del N; torch.cuda.empty_cache()
        if h not in ('dinov2', 'siglip2'):
            continue
        X = np.load(f'{work}/{h}_views.npy', mmap_mode='r'); _, I, v = memory(X[tr], m[tr], T, X[st], m[st], DEV); k = np.isfinite(m[st]); o[h].update(stop_cells=int(k.sum()), vote_vs_measured=dict(corr=round(float(np.corrcoef(v[k], m[st][k])[0, 1]), 3), median_abs=round(float(np.median(abs(v-m[st])[k])), 3), median_abs_constant=round(float(np.median(abs(np.median(m[tr][np.isfinite(m[tr])])-m[st])[k])), 3))); sheet = []
        cut = lambda r, c: cv2.resize((lambda im: im[im.shape[0]*(c//G)//G:im.shape[0]*(c//G+1)//G, im.shape[1]*(c % G)//G:im.shape[1]*(c % G+1)//G, ::-1])(frame(r)[0]), (112, 112))
        for q in g.choice(np.where(k.ravel())[0], 12, False):
            row = [(R[st[q//G**2]], q % G**2, m[st].ravel()[q])]+[(T[flat[j][0]], flat[j][1], m[tr][flat[j][0], flat[j][1]]) for j in I[q][:9]]; row = [cv2.putText(cut(r, c), '%.2f' % math.exp(x), (3, 106), 0, .5, (0, 255, 255), 1) for r, c, x in row]; sheet.append(np.hstack([row[0], np.full((112, 8, 3), 255, np.uint8)]+row[1:]))
        cv2.imwrite(f'{out}/matches_{h}.jpg', np.vstack(sheet))
    json.dump(o, open(f'{out}/check.json', 'w'), indent=1); print(json.dumps(o), flush=True)


def selftest():
    g = np.random.default_rng(0)
    # statistics against plain formulas
    R = [dict(family=f'f{i % 3}', scene=f's{i // 6}') for i in range(180)]; x, y = g.normal(size=(2, 180)); x += .5*y; F = np.array([r['family'] for r in R]); W = draws(R); c = lambda v: v-np.array([v[F == f].mean() for f in F]); sd, se, r = spread(W, x, y, F); assert abs(sd[0]-c(x).std()) < 1e-9 and abs(r[0]-np.corrcoef(c(x), c(y))[0, 1]) < 1e-9 and abs(spread(W, x, y)[2][0]-np.corrcoef(x, y)[0, 1]) < 1e-9 and np.allclose(W.sum(1), 1)
    a = np.arange(64*64, dtype=float).reshape(64, 64); q = grid(a, a >= 8, 1); assert q[9] == np.median(a[8:16, 8:16]) and np.isfinite(q[0]) and np.isnan(grid(a, a >= 8*64, 1)[:8]).all(); assert abs(across(90)-math.log(2/8)) < 1e-12
    M = torch.nn.functional.normalize(torch.from_numpy(g.normal(size=(300, 8))).float(), dim=1); S = np.array([0]*280+[1]*10+[2]*5+[3]*5); Q = M[:50]; I, V = nearest(Q, M, S, 16, K=20); s = 1-(Q@M.T).numpy()
    for b in range(50):
        must = {int(np.where(S == k, s[b], 9).argmin()) for k in range(4)}; rest = [j for j in np.argsort(s[b], kind='stable') if j not in must][:12]; assert set(I[b]) == must | set(rest) and np.allclose(np.sort(s[b][I[b]]), V[b], atol=1e-5)
    from b_score import wmed as w1
    u, w = g.normal(size=(20, 16)), g.random((20, 16)); assert np.allclose(wmed(u, w), [w1(p, q) for p, q in zip(u, w)]); p = 1.2*x+.5*y+np.array([{'f0': 0, 'f1': 3, 'f2': -2}[f] for f in F]); assert abs(share(W, p-x, x, y, F)[0]-.5/1.2) < 1e-9
    assert [mark3(d, q, h) for d, q, h in (((.15, .01), 1.15, .5), ((.15, -.01), 1., .1), ((.049, .01), 1., .19), ((.049, .01), 1., .21), ((.2, .1), 1.31, .1), ((.2, .1), 1.31, .5), ((.2, .1), 1.2, .1))] == ['PASS', 'INCONCLUSIVE', 'KILL', 'NOT RESOLVED', 'KILL', 'NOT RESOLVED', 'INCONCLUSIVE']; print('statistics ok')
    # K3: heads trained on made-up features. The DINO heads and MoGe-2 see the true ln depth plus one illusion, which is also most of the ensemble's error
    def photos(n, fams, sites, role):
        f, s = g.integers(fams, size=n), g.integers(sites, size=n); return [dict(g=f'f{a}', family=f'f{a}', w=1, scene=f'{role}{a}_{b}', role=role, half='dev') for a, b in zip(f, s)], 1+.4*f/fams+g.normal(0, .6, n)
    A = [photos(3000, 7, 40, 'train'), photos(400, 7, 4, 'stop')]; R = A[0][0]+A[1][0]; t = np.concatenate([A[0][1], A[1][1]]); D, td = photos(500, 10, 12, 'dev'); asp = lambda n: np.zeros(n); n1, n1d = g.normal(0, .17, len(R)), g.normal(0, .17, len(D)); e = .7*n1d+g.normal(0, .06, len(D)); H, L = {}, {}
    own = lambda sd: (g.normal(0, sd, len(R)), g.normal(0, sd, len(D)))
    for k, (n, nd) in (('dino', (n1, n1d)), ('same', (n1, n1d)), ('other', own(.17)), ('noisy', own(.5))):
        B = g.normal(size=(2, 24)); mk = lambda c: (c[:, None, None]*B[0]+g.normal(0, .3, (len(c), G*G+1, 24))+B[1]).astype(np.float16); P, _, L[k] = heads(mk(t+n), asp(len(R)), t, R, mk(td+nd), asp(len(D)), 'cpu', seeds=2, steps=400, lr=1e-3); H[k] = P.mean(0)-td
    print('K3 made-up heads, stop sites:', {k: (round(v['constant']['macro'], 3), round(v['stop_of_mean']['macro'], 3)) for k, v in L.items()}); c = {k: H['dino'] for k in ('dinov2', 'dinov2_378', 'dinov2_224', 'moge2')}
    for want, both, a, b, x in (('PASS', ('PASS', 'KILL'), 'other', 'same', {}), ('KILL', ('KILL', 'KILL'), 'same', 'same', {}), ('NOT RESOLVED', ('NOT RESOLVED', 'KILL'), 'noisy', 'same', {}), ('NOT READ', None, 'other', 'same', dict(dinov2=1.5*H['dino'])), ('NOT READ', None, 'other', 'same', dict(moge2=H['other'])), ('NOT RESOLVED', ('INCONCLUSIVE', 'KILL'), 'other', 'same', dict(dinov2_378=.8*H['dino']))):
        o = k3(D, e, td, dict(c, siglip2=H[a], vjepa2=H[b]) | x); q = o['heads']; print('K3 made-up:', want, '|', a, q['siglip2']['verdict'], q['siglip2']['against']['dinov2'], '|', b, q['vjepa2']['verdict'], q['vjepa2']['against']['dinov2'], '| MoGe-2 share', q['moge2']['share'], 'control sd', q['dinov2']['sd'][0]); assert o['verdict'] == want and (both is None or (q['siglip2']['verdict'], q['vjepa2']['verdict']) == both), (o['verdict'], q['siglip2']['verdict'], q['vjepa2']['verdict'])
    # K4: patches of 60 kinds with a true size each, photos of 12 themes. Features that show the kind must pass, features that show nothing must be killed
    size, code = g.normal(-1, .8, 60), g.normal(size=(60, 24)); size += np.repeat(g.normal(0, .8, 12), 5)
    def world(n, fams, sites, role):
        R, _ = photos(n, fams, sites, role); k = g.integers(12, size=n)[:, None]*5+g.integers(5, size=(n, G*G)); m = size[k]+g.normal(0, .15, k.shape); X = code[k]+g.normal(0, .5, (*k.shape, 24)); return R, np.concatenate([X, X.mean(1, keepdims=True)], 1).astype(np.float32), m.astype(np.float32)
    R, X, m = world(600, 7, 20, 'train'); m[g.random(m.shape) < .2] = np.nan; D, XD, md = world(400, 10, 12, 'dev'); e = g.normal(0, .2, len(D)); x = md+e[:, None]+g.normal(0, .05, md.shape); x[g.random(x.shape) < .1] = np.nan
    good = k4(D, e, memory(X, m, R, XD, x, 'cpu')[0]); bad = k4(D, e, memory(g.normal(size=X.shape).astype(np.float32), m, R, g.normal(size=XD.shape).astype(np.float32), x, 'cpu')[0])
    for n, q in (('informative', good), ('empty', bad)):
        print('K4 made-up,', n, {k: q[k] for k in ('verdict', 'why', 'coverage', 'ratio', 'corr', 'ratio_shuffled', 'ratio_whole')})
    assert good['verdict'] == 'PASS' and bad['verdict'] == 'KILL'
    try:
        memory(X, m, [dict(r, role='stop') for r in R], XD, x, 'cpu'); raise SystemExit('a stop site entered the memory')
    except AssertionError:
        print('role check ok')
    print('ok')


def main(argc, *argv):
    c = argv[1]
    if c == 'fetch':
        [print(t, path(t), flush=True) for t in ('dinov2', 'siglip2', 'vjepa2')]
    elif c == 'views':
        views(argv[2], argv[3], int(argv[4]) if argc > 4 else 0)
    elif c in ('feats', 'fit', 'lookup'):
        dict(feats=feats, fit=fit, lookup=lookup)[c](argv[2], argv[3])
    elif c in ('cells', 'moge', 'power', 'selftest'):
        dict(cells=cells, moge=moge, power=power, selftest=selftest)[c](*argv[2:3])
    elif c == 'check':
        check(*argv[2:4])
    elif c in ('k3', 'k4'):
        work, out = argv[2:4]; assert not os.path.exists(out), 'one look only: the result exists'; R = truth(work); e = np.array([r['e_ens'] for r in R]); k = [r['k'] for r in R]; ids = [r['id'] for r in R]
        if c == 'k3':
            assert argv[4:] == ('reviewed',), 'on hold until the amended parts are reviewed (Amendment 1)'; P = {t: np.load(f'{work}/{t}_pred.npz') for t in HEADS}; assert all(list(P[t]['id'][k]) == ids for t in HEADS); true = np.array([r['lpm']-r['e'] for r in R]); o = k3(R, e, true, {t: P[t]['p'].mean(0)[k]-true for t in HEADS}); F = [r['family'] for r in R]; W = draws(R, 0)
            o['reported'] = dict(moge2_itself=dict(zip(('sd', 'sd_ensemble', 'rho'), (round(float(v[0]), 4) for v in spread(W, np.array([r['e'] for r in R]), e, F)))), rho_per_seed={t: [round(float(spread(W, p[k]-true, e, F)[2][0]), 4) for p in P[t]['p']] for t in HEADS})
        else:
            o = {}
            for t in ('dinov2', 'siglip2'):
                z = np.load(f'{work}/{t}_look.npz'); assert list(z['id'][k]) == ids; o[t] = k4(R, e, dict(c=z['c'][k], agree=z['agree'][k], shuffled=z['shuffled'][:, k], whole=z['whole'][k]))
            o['verdict'] = 'PASS' if 'PASS' in (o[t]['verdict'] for t in ('dinov2', 'siglip2')) else 'KILL'
        json.dump(o, open(out, 'w'), indent=1); print(json.dumps(o, indent=1))
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
