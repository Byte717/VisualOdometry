"""Block C1: MoGe-2 with a separate copy of its encoder for scale (MAGE's recipe). Geometry and the scale head stay frozen; only the copied encoder learns.
The branch outputs ln S. For a view whose frozen log error is e, the target is ln S_frozen - e. New error = e + ln S_new - ln S_frozen, both read at the same input size.

usage: python train_c1.py targets <family dir> <out dir>                      two views per frame (v0 full, v1 mild crop) with frozen MoGe-2's error
       python train_c1.py fit <tgt dir,tgt dir,...> <out dir> key=value...     trains, scores the 'stop' sites every `every` steps, keeps the best step
       python train_c1.py gate <run dir or none> <tgt dirs> <out jsonl>        errors on the 'gate' sites (never seen by fit) and the 'stop' sites (field role)
       python train_c1.py panel <run dir> <panel dir> <moge2 U results> <out>  errors on an evaluation panel
Sites of each family are ordered by hash: the first 10% (at least one) are 'gate', the next 6% (at least one) 'stop', the rest 'train'."""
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

import models
from train_scale import Branch

TOK = 1200
SH = [(14*round((TOK/a)**.5), 14*round((TOK*a)**.5)) for a in (.56, .65, .75, .87, 1, 1.15, 1.33, 1.55, 1.8, 2.15, 2.6, 3.2)]
AS = np.log([w/h for h, w in SH])
GROUP = {'MetricScenes-photo': ('MetricScenes', 2), 'MetricScenes-video': ('MetricScenes', 1)}     # one family, video part at half weight
NEW = ('MetricScenes', 'PanoInfinigen')


def fam(r):
    return GROUP.get(r['family'], (r['family'], 1))


def roles(rows):
    S = collections.defaultdict(set); [S[fam(r)[0]].add(r['scene']) for r in rows]; o = {}
    for f, s in S.items():
        q = sorted(s, key=lambda x: hashlib.sha256(f'c1:{f}:{x}'.encode()).hexdigest()); a = max(1, round(.10*len(q))); b = max(1, round(.06*len(q))); o.update({(f, x): 'gate' if i < a else 'stop' if i < a+b else 'train' for i, x in enumerate(q)})
    return o


def shape(h, w):
    return SH[int(np.abs(AS-math.log(w/h)).argmin())]


def prep(im):
    H, W = shape(*im.shape[:2]); return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA if im.shape[0] > H else cv2.INTER_LINEAR)


def augment(im, g):
    """Flip, gamma, gain, colour balance, contrast, saturation, blur, JPEG. None of them changes the metric scale."""
    x = (im[:, ::-1] if g.random() < .5 else im).astype(np.float32)/255; x = np.clip(x, 1e-4, 1)**np.exp(g.uniform(-.3, .3))*g.uniform(.8, 1.2)*g.uniform(.93, 1.07, 3); m = x.mean(); x = (x-m)*g.uniform(.75, 1.25)+m; y = x.mean(-1, keepdims=True); x = np.clip(y+(x-y)*g.uniform(.6, 1.4), 0, 1)
    if g.random() < .3:
        x = cv2.GaussianBlur(x, (0, 0), g.uniform(.3, 1.6))
    x = (x*255).round().astype(np.uint8)
    if g.random() < .5:
        x = cv2.imdecode(cv2.imencode('.jpg', np.ascontiguousarray(x), [cv2.IMWRITE_JPEG_QUALITY, int(g.integers(30, 96))])[1], 1)
    return x


class Views(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.r = rows

    def __len__(self):
        return len(self.r)

    def __getitem__(self, a):
        i, s = a; im = prep(cv2.imread(self.r[i]['p'])[..., ::-1]); im = im if s is None else augment(im, np.random.default_rng(s)); return torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1), i


def load(dirs):
    """All usable views. Views where frozen geometry is bad (al >= .25) or the error is absurd (|e| >= 1) are dropped and counted."""
    R, drop = [], collections.Counter()
    for d in dirs.split(','):
        for r in map(json.loads, open(f'{d}/index.jsonl')):
            if r['al'] < .25 and abs(r['e']) < 1:
                R.append(dict(r, p=f"{d}/{r['img']}"))
            else:
                drop[r['family']] += 1
    ro = roles(R)
    for r in R:
        r['g'], r['w'] = fam(r); r['role'] = ro[r['g'], r['scene']]; r['s'] = shape(*r['hw'])
    print('dropped views', dict(drop), 'sites', {f: dict(collections.Counter(v for (g, _), v in ro.items() if g == f)) for f in {g for g, _ in ro}}, flush=True); return R


@torch.no_grad()
def infer(b, R, bs=32, workers=6):
    """ln S for each view, unaugmented."""
    o = np.zeros(len(R)); G = collections.defaultdict(list); [G[r['s']].append((i, None)) for i, r in enumerate(R)]; t = b.training; b.eval()
    for x, i in torch.utils.data.DataLoader(Views(R), batch_sampler=[v[k:k+bs] for v in G.values() for k in range(0, len(v), bs)], num_workers=workers):
        with torch.autocast('cuda', torch.float16):
            o[i.numpy()] = b(x.cuda().float()/255, TOK).float().cpu().numpy()
    b.train(t); return o


def summary(R, e):
    """Mean |e| per family, sites equal, full views only; plus the mean over families."""
    S = collections.defaultdict(lambda: collections.defaultdict(list)); [S[r['g']][r['scene']].append(abs(v)) for r, v in zip(R, e) if r['v'] == 0]; o = {f: float(np.mean([np.mean(x) for x in s.values()])) for f, s in S.items()}; return dict(o, macro=float(np.mean(list(o.values()))))


def micro(R, bs, n, seed, new):
    """n micro-batches. Family by weight -> part by weight -> site uniform -> frame uniform -> full view 80%. A micro-batch leaves as soon as one input shape has bs samples, so the mixture is exact."""
    g = np.random.default_rng(seed); T = {}
    for i, r in enumerate(R):
        T.setdefault(r['g'], {}).setdefault(r['family'], [r['w'], {}])[1].setdefault(r['scene'], {}).setdefault(r['id'], {})[r['v']] = i
    F = sorted(T); k = [f in NEW for f in F]; p = np.array([new/sum(k) if a else (1-new)/(len(F)-sum(k)) for a in k]) if new else np.full(len(F), 1/len(F)); Q = collections.defaultdict(list); T = {f: ([sorted(s[1].items()) for s in T[f].values()], np.array([s[0] for s in T[f].values()], float)) for f in F}
    while n:
        parts, w = T[F[g.choice(len(F), p=p)]]; s = parts[g.choice(len(parts), p=w/w.sum())]; fr = list(s[g.integers(len(s))][1].values()); v = fr[g.integers(len(fr))]; i = v.get(0, next(iter(v.values()))) if g.random() < .8 else v.get(1, next(iter(v.values()))); q = Q[R[i]['s']]; q.append((i, int(g.integers(2**31))))
        if len(q) == bs:
            yield list(q); q.clear(); n -= 1


def fit(dirs, out, kv):
    o = dict(seed=0, lr=1.12e-6, bs=8, accum=12, steps=1700, warm=95, hold=550, tail=75, new=0., wd=.01, every=170, ckpt=1, limit=0, overfit=0); o.update({k: type(o[k])(float(v)) for k, v in (x.split('=') for x in kv)}); os.makedirs(out, exist_ok=True); torch.manual_seed(o['seed']); R = load(dirs); m = models.load('moge2').m; b = Branch(m, bool(o['ckpt'])); key = hashlib.sha256(json.dumps([[r['id'], r['v'], r['p']] for r in R]).encode()).hexdigest()[:12]; cache = f'{os.path.dirname(os.path.abspath(out))}/frozen_{key}.npy'; t0 = time.time()
    s = np.load(cache) if os.path.exists(cache) else infer(b, R)
    if not os.path.exists(cache):
        np.save(f'{cache}.{os.getpid()}.npy', s); os.replace(f'{cache}.{os.getpid()}.npy', cache)
    for r, v in zip(R, s):
        r['s0'] = float(v); r['t'] = float(v)-r['e']
    tr, st = [r for r in R if r['role'] == 'train'], [r for r in R if r['role'] == 'stop' and r['v'] == 0]; tr = tr[:o['overfit']] if o['overfit'] else tr; ev = lambda: summary(st, infer(b, st)-np.array([r['t'] for r in st])); base = summary(st, [r['e'] for r in st])
    print('views', len(tr), 'sites', len({(r['g'], r['scene']) for r in tr}), 'stop views', len(st), 'prep %d s' % (time.time()-t0), o, '\nfrozen on stop sites', {k: round(v, 4) for k, v in base.items()}, flush=True)
    for q in b.scale_head.parameters():
        q.requires_grad_(False)
    b.train(); b.scale_head.eval(); P = list(b.encoder.backbone.parameters()); [q.requires_grad_(False) for q in b.encoder.parameters()]; [q.requires_grad_(True) for q in P]; opt = torch.optim.AdamW(P, lr=o['lr'], weight_decay=o['wd']); sc = torch.amp.GradScaler('cuda'); T = torch.tensor([r['t'] for r in tr]); L = iter(torch.utils.data.DataLoader(Views(tr), batch_sampler=list(micro(tr, o['bs'], o['accum']*o['steps'], o['seed'], o['new'])), num_workers=8, prefetch_factor=4)); best = (base['macro'], 0); json.dump(dict(o, dirs=dirs, key=key), open(f'{out}/config.json', 'w')); t0 = time.time(); acc = []
    with open(f'{out}/log.jsonl', 'w') as f:
        f.write(json.dumps(dict(step=0, stop=base))+'\n')
        for k in range(o['steps']):
            c = min(1, (k-o['hold'])/(o['steps']-o['tail']-o['hold'])); lr = o['lr']*((k+1)/o['warm'] if k < o['warm'] else 1 if k < o['hold'] else .02+.98*(.5+.5*math.cos(math.pi*c))); opt.param_groups[0]['lr'] = lr
            for _ in range(o['accum']):
                x, i = next(L)
                with torch.autocast('cuda', torch.float16):
                    p = b(x.cuda(non_blocking=True).float()/255, TOK)
                d = p.float()-T[i].cuda().float(); w = .32+.68*torch.exp(-d.detach()**2/(2*.22**2)); sc.scale((w*d*d).mean()/o['accum']).backward(); acc.append(float(d.detach().abs().mean()))
            sc.unscale_(opt); gn = float(torch.nn.utils.clip_grad_norm_(P, 1.)); sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True)
            if (k+1) % 20 == 0 or k+1 == o['limit']:
                q = dict(step=k+1, train=float(np.mean(acc)), gn=gn, lr=lr, img_s=(k+1)*o['accum']*o['bs']/(time.time()-t0), mem=torch.cuda.max_memory_allocated()/1e9); f.write(json.dumps(q)+'\n'); f.flush(); acc = []; print({a: float('%.4g' % v) for a, v in q.items()}, flush=True)
            if k+1 == o['limit']:
                return
            if (k+1) % o['every'] == 0 or k+1 == o['steps']:
                q = ev(); f.write(json.dumps(dict(step=k+1, stop=q))+'\n'); f.flush(); print('STOP SITES', k+1, {a: round(v, 4) for a, v in q.items()}, flush=True); sd = {a: v.half() if v.is_floating_point() else v for a, v in b.state_dict().items()}
                if q['macro'] < best[0]:
                    best = (q['macro'], k+1); torch.save(sd, f'{out}/best.tmp'); os.replace(f'{out}/best.tmp', f'{out}/best.pt')
        torch.save(sd, f'{out}/last.pt'); json.dump(dict(step=best[1], macro=best[0], base=base['macro']), open(f'{out}/best.json', 'w')); print('DONE best', best, 'frozen', base['macro'], flush=True)


def put(b, run):
    if run != 'none':
        b.load_state_dict({k: v.float() for k, v in torch.load(f'{run}/best.pt', map_location='cuda', weights_only=True).items()})


def main(argc, *argv):
    if argv[1] == 'targets':
        from predict import score
        src, out = argv[2:4]; os.makedirs(out, exist_ok=True); m = models.load('moge2'); n = bad = 0
        with open(f'{out}/index.tmp', 'w') as f:
            for r in map(json.loads, open(f'{src}/index.jsonl')):
                z = np.load(f"{src}/{r['npz']}"); rgb, d, K = z['rgb'], z['depth'], z['K']; g = np.random.default_rng(int(hashlib.sha256(r['id'].encode()).hexdigest()[:8], 16)); h, w = rgb.shape[:2]
                if d.shape != (h, w):
                    d = cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST)
                cx, cy = float(K[0, 2]), float(K[1, 2]); hw, hh = min(cx, w-cx), min(cy, h-cy)
                for v in (0, 1):
                    a, c = (1, 1) if v == 0 else (np.exp(g.uniform(np.log(.6), 0)), np.exp(g.uniform(-.4, .4))); u, t = hw*a*c**.5, hh*a/c**.5; k = min(1, hw/u, hh/t); u, t = u*k, t*k; x0, x1, y0, y1 = max(0, round(cx-u)), min(w, round(cx+u)), max(0, round(cy-t)), min(h, round(cy+t)); im, dd = rgb[y0:y1, x0:x1], d[y0:y1, x0:x1]; q = None
                    if min(im.shape[:2]) >= 120 and (dd > 0).sum() >= 100:
                        with torch.inference_mode():
                            q = score(m.m.infer(torch.from_numpy(im.copy()).cuda().permute(2, 0, 1).float()/255, num_tokens=2400, apply_mask=False, use_fp16=True)['depth'].float().cpu().numpy(), dd)
                    if q is None:
                        bad += 1; continue
                    k = 700/max(im.shape[:2]); im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im; p = f"{r['npz'][:-4].replace('/', '__')}_v{v}.jpg"; cv2.imwrite(f'{out}/{p}', im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95]); f.write(json.dumps(dict(id=r['id'], v=v, img=p, hw=im.shape[:2], family=r['family'], scene=r['scene'], e=q['e_med'], al=q['al'], n=q['n'], fov=float(np.degrees(2*np.arctan((x1-x0)/2/K[0, 0])))))+'\n'); n += 1
                    if n % 500 == 0:
                        f.flush(); print(n, flush=True)
        os.replace(f'{out}/index.tmp', f'{out}/index.jsonl'); print('DONE', n, 'views,', bad, 'unusable', flush=True); return 0
    if argv[1] == 'fit':
        fit(argv[2], argv[3], argv[4:]); return 0
    m = models.load('moge2').m; b = Branch(m); run = argv[2]
    if argv[1] == 'gate':
        R = [r for r in load(argv[3]) if r['role'] in ('gate', 'stop')]; old = infer(b, R); put(b, run); new = infer(b, R); out = argv[4]; rows = [dict(id=r['id'], v=r['v'], family=r['g'], part=r['family'], scene=r['scene'], role=r['role'], e_old=r['e'], e_new=r['e']+float(q-p)) for r, p, q in zip(R, old, new)]
    else:
        panel, res, out = argv[3:6]; I = [json.loads(x) for x in open(f'{panel}/index.jsonl')]; e = {r['id']: r['e_med'] for r in map(json.loads, open(res)) if r['reg'] == 'U' and 'e_med' in r}
        def run1():
            o = {}
            for r in I:
                x = torch.from_numpy(prep(np.load(f"{panel}/{r['npz']}")['rgb'])).cuda().permute(2, 0, 1)[None].float()/255
                with torch.inference_mode(), torch.autocast('cuda', torch.float16):
                    o[r['id']] = float(b(x, TOK))
            return o
        b.eval(); old = run1(); put(b, run); new = run1(); print('no frozen score for', sum(r['id'] not in e for r in I), 'of', len(I)); rows = [dict(id=r['id'], v=0, family=r['family'], scene=r['scene'], e_old=e[r['id']], e_new=e[r['id']]+new[r['id']]-old[r['id']]) for r in I if r['id'] in e]
    open(out, 'w').writelines(json.dumps(r)+'\n' for r in rows); print(out, len(rows), 'mean |e| old %.4f new %.4f' % (np.mean([abs(r['e_old']) for r in rows]), np.mean([abs(r['e_new']) for r in rows])), flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
