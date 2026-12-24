"""K44 and X5.2: take the lens error out of C1's training target. Rules: experiments/X5/K44/AMENDMENT_1.md. Open choices and the commands in order: NOTES.md there.
e, e_K, e_F = ln(MoGe-2's depth / truth), median per photo, with MoGe-2's own, the true and the ensemble's focal. L = e - e_K. a = ln S of a run - ln S of frozen MoGe-2. New error = e + a.

usage: python x5_lens.py targets stop|train                GPU  e_K for C1's stop or training views; `train` needs the gate's GO and ends with the new training index
       python x5_lens.py gate                              CPU  K44: GO or STOP. One look
       python x5_lens.py home <S0 run> <X5.2 run>          GPU  last steps on the 673 home photos: go on or HOME STOP. One look
       python x5_lens.py crops                             CPU  the 1,129 stop photos as a panel for predict.py (format of x3_autopsy.py crops)
       python x5_lens.py dev                               CPU  the dev half of the seven sets as a panel for predict.py, with the ensemble's focal
       python x5_lens.py preds <S0 0> <S0 1> <X5.2 0> <X5.2 1>   GPU  every error and correction that `score` needs; prints checks only
       python x5_lens.py score                             CPU  P2s on the dev half: PASS or FAIL. One look; needs "go on"
       python x5_lens.py selftest                          CPU  made-up data"""
import collections
import contextlib
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time

import numpy as np

import c1_score
import x3_autopsy as x3
from x4_focal import DEV, rows

DIRS = ('ark', 'av2', 'ca', 'hs', 'pi', 'ta', 'ms1', 'ms2')                                     # order of c1_run.sh
C1, NEW, SRC = x3.C1, f'{x3.TRAIN}/c1k', f'{x3.TRAIN}/src'
OUT = os.environ.get('K44', f'{x3.VO}/results/x5/K44'); TMP = os.environ.get('K44_TMP', f'/freespace/local/{x3.U}/x5/K44'); SAVED = os.environ.get('C1_RES', f'{x3.VO}/results/r4/c1'); B = f'{x3.VO}/data/r4/B'
SIZE = dict(stop=1129, home=673, sites=147); DRAWS, WORKERS = 2000, 8
FOCAL, MODELS = ('own', 'ens', 'true'), ('moge2', 'c1', 's0', 'x52'); SIX = [f'{m}/{f}' for m in MODELS[:3] for f in FOCAL[:2]]; ARM = 'x52/ens'
SAYS = {'GO': 'C1 learned some lens repair at home. This does not show that a lens-free target helps.', 'STOP': 'Too little lens repair to matter. Nothing about size. X5.2 is not run.',
        'go on': 'Seed 1 and the dev half follow.', 'HOME STOP': 'Without lens error in the target, this recipe did not read size better. No seed 1, no dev-half score.',
        'PASS': 'Better on exposed photos. Needs a fresh test.', 'FAIL': 'No gain shown. Never "the data are the limit". Closes X5.2 only.'}


# ---- files
def put(p, R):
    open(p+'.tmp', 'w').writelines(json.dumps(r)+'\n' for r in R); os.replace(p+'.tmp', p)


def once(name):
    p = f'{OUT}/{name}.json'; assert not os.path.exists(p), f'{p} exists: one look only'; return p


def save(p, o):
    o['script_sha256'] = hashlib.sha256(open(__file__, 'rb').read()).hexdigest(); s = json.dumps(o, indent=1); open(p, 'x').write(s); print({k: v for k, v in o.items() if not isinstance(v, dict)}, f'\n{o["verdict"]}: {SAYS[o["verdict"]]}', flush=True)


def need(name, word):
    v = json.load(open(f'{OUT}/{name}.json'))['verdict']; assert v == word, f'{name} says {v}'


def key(R):
    """The name `fit` gives to a list of views."""
    return hashlib.sha256(json.dumps([[r['id'], r['v'], r['p']] for r in R]).encode()).hexdigest()[:12]


def views():
    """C1's views in its own order, with roles; `home` marks the judge's photos. No picture is opened here."""
    import train_c1
    R = train_c1.load(','.join(f'{C1}/{k}' for k in DIRS)); assert key(R) == json.load(open(f'{C1}/runs/b0/config.json'))['key'], 'not the list C1 was trained on'; F = [r for r in R if r['v'] == 0]; home = set(map(int, x3.lists(F)['stop_clean']))
    for i, r in enumerate(F):
        r['home'] = i in home
    return R


def stop_views():
    return [r for r in views() if r['role'] == 'stop' and r['v'] == 0]


def errors(part):
    return [r for k in DIRS for r in x3.jl(f'{OUT}/errors/{part}_{k}.jsonl')]


def stops():
    """The full stop photos with e and e_K, in the order of stop_views()."""
    E = [r for r in errors('stop') if r['v'] == 0]; assert len(E) == len({r['id'] for r in E}) == SIZE['stop'] and all(r['role'] == 'stop' and r['e_K'] is not None for r in E), 'stop photos not complete'; return E


def saved(run, R):
    """C1's saved corrections at stop photos R. Lines of gate sites are not parsed."""
    q = {r['id']: r for r in (json.loads(l) for l in open(f'{SAVED}/{run}/gate.jsonl') if '"role": "stop"' in l) if r['v'] == 0}; assert len(q) == len(R) and all(abs(q[r['id']]['e_old']-r['e']) < 1e-9 for r in R), run; return [q[r['id']]['e_new']-q[r['id']]['e_old'] for r in R]


# ---- targets
def cut(z, name):
    """Views 0 and 1 of a source photo, as `targets` in train_c1.py cuts them (that code sits inside its main): photo, depth, K, horizontal field of view."""
    import cv2
    rgb, d, K = z['rgb'], z['depth'], z['K']; g = np.random.default_rng(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)); h, w = rgb.shape[:2]; d = d if d.shape == (h, w) else cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST); cx, cy = float(K[0, 2]), float(K[1, 2]); hw, hh = min(cx, w-cx), min(cy, h-cy); o = []
    for v in (0, 1):
        a, c = (1, 1) if v == 0 else (np.exp(g.uniform(np.log(.6), 0)), np.exp(g.uniform(-.4, .4))); u, t = hw*a*c**.5, hh*a/c**.5; k = min(1, hw/u, hh/t); u, t = u*k, t*k; x0, x1, y0, y1 = max(0, round(cx-u)), min(w, round(cx+u)), max(0, round(cy-t)), min(h, round(cy+t))
        o.append((rgb[y0:y1, x0:x1], d[y0:y1, x0:x1], np.array([[K[0, 0], 0, cx-x0], [0, K[1, 1], cy-y0], [0, 0, 1]], np.float32), float(np.degrees(2*np.arctan((x1-x0)/2/K[0, 0])))))
    return o


def cuts(Q):
    """For the views Q, photo by photo: place in Q, picture at source size, depth, K, field of view. Size and field of view must repeat C1's index."""
    import torch
    at = lambda r: (r['p'].split('/')[-2], os.path.basename(r['p'])[:-7]); G = collections.defaultdict(list); [G[at(r)].append(i) for i, r in enumerate(Q)]; G = list(G.items())
    src = {(k, r['npz'][:-4].replace('/', '__')): (r['id'], f"{SRC}/{k}/{r['npz']}") for k in {k for (k, _), _ in G} for r in x3.jl(f'{SRC}/{k}/index.jsonl')}

    class Photos(torch.utils.data.Dataset):
        def __len__(self):
            return len(G)

        def __getitem__(self, j):
            q, I = G[j]; name, p = src[q]; assert all(Q[i]['id'] == name for i in I); c = cut(np.load(p), name); return [(i, *c[Q[i]['v']]) for i in I]
    for c in torch.utils.data.DataLoader(Photos(), batch_size=None, collate_fn=list, num_workers=WORKERS):
        for i, im, d, K, f in c:
            k = min(1, 700/max(im.shape[:2])); assert abs(f-Q[i]['fov']) < 1e-4 and all(abs(a*k-b) <= 1 for a, b in zip(im.shape, Q[i]['hw'])), Q[i]['id']; yield i, im, d, K, f


def solve(m, im, d, fov=None):
    """MoGe-2's error with the settings of C1's targets. fov: horizontal, degrees; None = its own guess."""
    import torch
    from predict import score
    with torch.inference_mode():
        return score(m.infer(torch.from_numpy(im.copy()).cuda().permute(2, 0, 1).float()/255, num_tokens=2400, apply_mask=False, use_fp16=True, fov_x=fov)['depth'].float().cpu().numpy(), d)


def targets(part):
    """One file per family folder; finished ones are skipped. With its own focal the first 16 views of each folder must repeat C1's stored errors."""
    import models
    assert part in ('stop', 'train'); part == 'stop' or need('gate', 'GO'); os.makedirs(f'{OUT}/errors', exist_ok=True); R = views(); m = models.load('moge2').m
    for k in DIRS:
        p = f'{OUT}/errors/{part}_{k}.jsonl'; Q = [r for r in R if r['role'] == part and r['p'].split('/')[-2] == k]; o, gap, t0 = [None]*len(Q), [0.], time.time()
        if os.path.exists(p):
            continue
        for n, (i, im, d, _, f) in enumerate(cuts(Q) if Q else ()):
            r, s = Q[i], solve(m, im, d, f) or dict(e_med=None, al=None, n=0); o[i] = dict(dir=k, img=os.path.basename(r['p']), **{a: r[a] for a in ('id', 'v', 'g', 'family', 'scene', 'role', 'fov', 'e', 'al', 'n')}, home=r.get('home', False), e_K=s['e_med'], al_K=s['al'], n_K=s['n'])
            if n < 16:
                gap.append(abs(solve(m, im, d)['e_med']-r['e'])); assert gap[-1] < .01, (r['id'], gap[-1])
            if n % 1000 == 999:
                print(k, n+1, 'of', len(Q), '%.3f s a view' % ((time.time()-t0)/(n+1)), flush=True)
        put(p, o); print(part, k, len(o), 'views,', round(time.time()-t0), 's; own focal repeats the stored errors, largest difference %.5f' % max(gap), '; without e_K', sum(r['e_K'] is None for r in o), flush=True)
    if part == 'train':
        link(R)


def link(R):
    """The new index: C1's lines in the same order, only e changed, on training and stop views. JPEGs are links to C1's. The frozen ln S is C1's own, because the pictures are the same."""
    import train_c1
    E = {(r['dir'], r['img']): r['e_K'] for q in ('stop', 'train') for r in errors(q)}; n = collections.Counter(); stops()
    for k in DIRS:
        os.makedirs(f'{NEW}/{k}', exist_ok=True); L = x3.jl(f'{C1}/{k}/index.jsonl')
        for r in L:
            x = E.get((k, r['img']), 'kept'); n['lines'] += 1; p = f"{NEW}/{k}/{r['img']}"
            if x is None:
                n['no e_K, old e kept'] += 1
            elif x != 'kept':
                n['new e'] += 1; n['e_K beyond 1, cut to 1'] += abs(x) >= 1; r['e'] = min(max(x, -.999999), .999999)
            os.path.lexists(p) or os.symlink(f"{C1}/{k}/{r['img']}", p)
        put(f'{NEW}/{k}/index.jsonl', L)
    N = train_c1.load(','.join(f'{NEW}/{k}' for k in DIRS)); strip = lambda r: {a: b for a, b in r.items() if a not in ('e', 'p', 'home')} | dict(img=os.path.basename(r['p'])); assert len(N) == len(R) and all(strip(a) == strip(b) for a, b in zip(R, N)) and n['no e_K, old e kept'] <= 10
    shutil.copyfile(f'{C1}/runs/frozen_{key(R)}.npy', f'{C1}/runs/frozen_{key(N)}.npy'); print('new index', NEW, dict(n), 'same views, order, roles and shapes as C1; key', key(N), flush=True)


# ---- K44 and the home look
def slopes(S, g=None):
    """S: family -> sites x (L, e_K, a of each arm). Fit a = -b_lens L - b_size e_K about family means, all divided by the family's sd of e_K; sites equal, families equal. g: redraw the sites. -> 2 x arms"""
    P = Q = 0
    for x in S.values():
        x = x if g is None else x[g.integers(len(x), size=len(x))]; x = (x-x.mean(0))/x[:, 1].std(); P, Q = P-x[:, :2].T@x[:, :2]/len(x), Q+x[:, :2].T@x[:, 2:]/len(x)
    return np.linalg.solve(P, Q)


def read(E, A):
    """E: stop photos, A: photos x arms of corrections. -> mean |L| per family, and (1 + DRAWS) x (b_lens, b_size) x arms; row 0 is the data."""
    i = [k for k, r in enumerate(E) if r['home']]; H = [E[k] for k in i]; L, e = (np.array(v) for v in zip(*((r['e']-r['e_K'], r['e_K']) for r in H))); S = x3.sites(H, np.c_[L, e, np.asarray(A)[i]]); assert (len(H), sum(map(len, S.values())), set(S)) == (SIZE['home'], SIZE['sites'], set(x3.FIVE)) and all(np.isfinite(x).all() for x in S.values())
    g = np.random.default_rng(0); return {f: float(x.mean()) for f, x in x3.sites(H, abs(L)).items()}, np.array([slopes(S)]+[slopes(S, g) for _ in range(DRAWS)])


def ci90(v):
    return [float(v[0]), *map(float, np.percentile(v[1:], [5, 95]))]


def gate():
    p = once('gate'); E = stops(); a = np.mean([saved(b, E) for b in x3.RUNS], 0); F, D = read(E, a[:, None]); lens, b = float(np.mean(list(F.values()))), ci90(D[:, 0, 0])
    save(p, dict(mean_abs_L=lens, family_mean_abs_L=F, b_lens=b, b_size=ci90(D[:, 1, 0]), verdict='GO' if lens >= .03 and b[1] > 0 else 'STOP'))


def config(p):
    return json.load(open(f'{p}/config.json'))


def pair(s0, x52):
    """S0 and X5.2 may differ in the training index only."""
    a, b = config(s0), config(x52); assert [c.pop('dirs') for c in (a, b)] == [','.join(f'{d}/{k}' for k in DIRS) for d in (C1, NEW)] and a.pop('key') != b.pop('key') and a == b, (a, b)


def lns(runs, ck, R, V=()):
    """ln S of frozen MoGe-2 (first column) and of each run's <ck>.pt, on C1's views R and on dev photos V, prepared and read as in C1's own scoring."""
    import torch

    import c1_panel
    import models
    import train_c1
    from train_scale import Branch
    b = Branch(models.load('moge2').m).eval(); s, v = [], []
    for run in (None, *runs):
        if run:
            b.load_state_dict({k: x.float() for k, x in torch.load(f'{run}/{ck}.pt', map_location='cuda', weights_only=True).items()})
        s.append(train_c1.infer(b, R)); v.append([])
        for p in V:
            with torch.inference_mode(), torch.autocast('cuda', torch.float16):
                v[-1].append(float(b(torch.from_numpy(c1_panel.prep(np.load(p)['rgb'])).cuda().permute(2, 0, 1)[None].float()/255, train_c1.TOK)))
    s, v = np.array(s).T, np.array(v).T; assert np.isfinite(s).all() and np.isfinite(v).all(); return s, v


def home(s0, x52):
    from train_c1 import summary
    p = once('home'); need('gate', 'GO'); pair(s0, x52); assert config(x52)['seed'] == 0; R, E = stop_views(), stops(); assert [r['id'] for r in R] == [r['id'] for r in E]; s, _ = lns((s0, x52), 'last', R); A = s[:, 1:]-s[:, :1]
    for run, k, a in ((s0, 'e', A[:, 0]), (x52, 'e_K', A[:, 1])):
        q = x3.jl(f'{run}/log.jsonl')[-1]; w = summary(R, np.clip([r[k] for r in E], -.999999, .999999)+a); gap = max(abs(q['stop'][f]-w[f]) for f in w); assert q['step'] == config(run)['steps'] and gap < .002, (run, gap); print(run, 'repeats its logged last step, largest difference over families %.5f' % gap, flush=True)
    put(f'{OUT}/home_records.jsonl', [dict({k: r[k] for k in ('id', 'g', 'scene', 'home', 'e', 'e_K')}, a_s0=float(a), a_x52=float(b)) for r, (a, b) in zip(E, A)]); _, D = read(E, A); d = ci90(D[:, 1, 1]-D[:, 1, 0])
    save(p, dict(b_size_rise=d, **{f'{n}_{m}': ci90(D[:, i, j]) for i, n in enumerate(('b_lens', 'b_size')) for j, m in enumerate(('s0', 'x52'))}, runs=[s0, x52], verdict='go on' if d[0] >= .10 and d[1] > 0 else 'HOME STOP'))


# ---- the dev half
def crops():
    import cv2
    need('home', 'go on'); Q = stop_views(); out = f'{TMP}/stop'; os.makedirs(out, exist_ok=True); I = [None]*len(Q)
    for i, im, d, K, _ in cuts(Q):
        r = Q[i]; v = cv2.imread(r['p'])[..., ::-1]; q = float(np.corrcoef(cv2.resize(im, v.shape[1::-1], interpolation=cv2.INTER_AREA).ravel(), v.ravel())[0, 1]); np.savez(f'{out}/{i:04d}.npz', rgb=im, depth=d, K=K); I[i] = dict(id=r['id'], family=r['family'], scene=r['scene'], npz=f'{i:04d}.npz', e=r['e'], n=r['n'], r=q)
    put(f'{out}/index.jsonl', I); q = np.array([r['r'] for r in I]); print('crops', len(I), '; match with the training JPEG, information only: lowest r = %.4f,' % np.nanmin(q), int((~(q > .99)).sum()), 'not above .99. The exact check is in `preds`', flush=True)


def dev():
    """Lines of the judge half are not parsed."""
    need('home', 'go on'); out = f'{OUT}/dev'; os.makedirs(out, exist_ok=True); half = lambda p: {r['id']: r for r in (json.loads(l) for l in open(f'{B}/{p}/index.jsonl') if '"half": "dev"' in l) if r['family'] in DEV}; F, Z = half('full'), half('blind')
    assert F.keys() == Z.keys() and {s: (len({r['scene'] for r in F.values() if r['family'] == s}), sum(r['family'] == s for r in F.values())) for s in DEV} == DEV and not any(r['family'] == 'ETH3D' and r['scene'] in c1_score.LOCKED for r in F.values())
    put(f'{out}/index.jsonl', [dict(id=i, family=r['family'], scene=r['scene'], npz=os.path.relpath(f"{B}/full/{r['npz']}", out)) for i, r in F.items()]); json.dump({i: float(np.load(f"{B}/blind/{r['npz']}")['f']) for i, r in Z.items()}, open(f'{out}/focal.json', 'w')); print('dev photos', len(F))


def preds(*runs):
    import models
    need('home', 'go on'); assert [config(r)['seed'] for r in runs] == [0, 1, 0, 1]; [pair(a, b) for a, b in zip(runs[:2], runs[2:])]; R, E = stop_views(), stops(); I = x3.jl(f'{TMP}/stop/index.jsonl'); V = x3.jl(f'{OUT}/dev/index.jsonl'); assert [r['id'] for r in R] == [r['id'] for r in E] == [r['id'] for r in I]
    M = [{r['id']: r for r in x3.jl(f'{OUT}/ens/{m}.jsonl')} for m in x3.ENS]; assert all(len(m) == len(E) and all(m[r['id']]['reg'] == 'U' and 0 < m[r['id']]['fov'] < 180 for r in E) for m in M), 'ensemble not complete'
    fov = [math.degrees(2*math.atan(math.exp(np.mean([math.log(math.tan(math.radians(m[r['id']]['fov'])/2)) for m in M])))) for r in E]; m = models.load('moge2').m; eF, gap = [], []          # geometric mean of the four focal lengths, as in b_panel.py
    for r, f in zip(I, fov):
        z = np.load(f"{TMP}/stop/{r['npz']}"); im, d = z['rgb'], z['depth']; eF.append(solve(m, im, d, f)['e_med']); gap.append(abs(solve(m, im, d)['e_med']-r['e']))
    bad = [(r['id'], round(x, 4)) for r, x in zip(I, gap) if x >= .01]; assert not bad, ('own focal does not repeat the stored error', len(bad), bad[:5])
    del m; T = {(r['id'], r['reg']): r['e_med'] for r in x3.jl(f'{OUT}/dev/moge2.jsonl')}; s, v = lns((f'{C1}/runs/b0', *runs), 'best', R, [f"{OUT}/dev/{r['npz']}" for r in V]); a, w = s[:, 1:]-s[:, :1], v[:, 1:]-v[:, :1]; c = np.array([saved(b, E) for b in x3.RUNS]).T
    P = [{f'{f}/{i}': r for f in DEV for i, r in rows(f'{SAVED}/{b}/panel/{f}.jsonl', 'id', {r['id'].split('/', 1)[1] for r in V if r['family'] == f}).items()} for b in x3.RUNS]; q = np.array([[p[r['id']]['e_new']-p[r['id']]['e_old'] for p in P] for r in V]); four = rows(f'{B}/truth/truth.jsonl', 'id', {r['id'] for r in V})
    k = dict(own_focal_stop=max(gap), own_focal_dev=max(abs(T[r['id'], 'U']-P[0][r['id']]['e_old']) for r in V), b0_stop=abs(a[:, 0]-c[:, 0]).max(), b0_dev=abs(w[:, 0]-q[:, 0]).max()); print('largest differences from the stored values', {n: round(float(x), 5) for n, x in k.items()}, flush=True); assert k['own_focal_dev'] < .01 and max(k['b0_stop'], k['b0_dev']) < .02
    put(f'{OUT}/preds_stop.jsonl', [dict(id=r['id'], g=r['g'], scene=r['scene'], home=r['home'], own=r['e'], ens=f, true=r['e_K'], c1=c[i].tolist(), s0=a[i, 1:3].tolist(), x52=a[i, 3:].tolist()) for i, (r, f) in enumerate(zip(E, eF))])
    put(f'{OUT}/preds_dev.jsonl', [dict(id=r['id'], g=r['family'], scene=r['scene'], own=P[0][r['id']]['e_old'], ens=T[r['id'], 'S'], true=T[r['id'], 'K'], c1=q[i].tolist(), s0=w[i, 1:3].tolist(), x52=w[i, 3:].tolist(), four=float(np.mean([four[r['id']]['e_members'][m] for m in x3.ENS]))) for i, r in enumerate(V)]); print('DONE', len(E), 'stop photos', len(V), 'dev photos')


def arms(R):
    """set -> rows with the errors of every model with every focal source, one value per seed."""
    o = collections.defaultdict(list); [o[r['g']].append(dict(set=r['g'], site=r['scene'], four=r.get('four'), **{f'{m}/{f}': r[f]+np.array(r.get(m, [0.])) for m in MODELS for f in FOCAL})) for r in R]; return dict(o)


def table(D, fn):
    """Mean |error| per set: photos equal in a site, sites equal in a set, |error| averaged over seeds."""
    return {s: float(c1_score.sites(R, fn).mean()) for s, R in D.items()}


def p2s(D, T):
    """Mark P2s, parts 1 to 3, of X5.2 with the ensemble's focal against the best of six. D: dev half, T: all stop photos."""
    names = [f'{m}/{f}' for m in MODELS for f in FOCAL]; k = {n: np.array([c1_score.shift({s: [dict(site=r['site'], old=r[n][j]) for r in R] for s, R in T.items()}) for j in range(len(next(iter(T.values()))[0][n]))]) for n in names}; o = dict(constants={n: v.tolist() for n, v in k.items()})
    for part, Q, c in (('raw', D, 0), ('own_constants', D, 1), ('stop_sites', T, 0)):
        fn = lambda n, c=c: lambda r: r[n]+c*k[n]; X = {n: table(Q, fn(n)) for n in names}; err = {n: float(np.mean(list(x.values()))) for n, x in X.items()}; best = min(SIX, key=err.get); seed = [float(np.mean(list(table(Q, lambda r, j=j: fn(ARM)(r)[j]).values()))) for j in range(2)]
        o[part] = dict(best_of_six=best, gain=c1_score.compare(Q, fn(best), fn(ARM))['gain'], per_seed=[100*(1-x/err[best]) for x in seed], error=err, sets=X)
    ok = lambda q: bool(q['gain'][0] >= 5 and q['gain'][1] > 0 and min(q['per_seed']) >= 3); o['marks'] = [ok(o['raw']), ok(o['own_constants']), bool(o['stop_sites']['gain'][0] >= -3)]; o['verdict'] = 'PASS' if all(o['marks']) else 'FAIL'; return o


def fifth(D, n):
    """Report only: gain of .8 ensemble + .2 arm over the ensemble, plain and with the arm's mean of each set made equal to the ensemble's."""
    mean = lambda R: np.mean([np.mean([r['four']-r[n] for r in R if r['site'] == s], 0) for s in {r['site'] for r in R}], 0); d = {s: mean(R) for s, R in D.items()}; return {w: c1_score.compare(D, lambda r: r['four'], lambda r: .8*r['four']+.2*(r[n]+c*d[r['set']]))['gain'] for w, c in (('plain', 0), ('set_averages_equal', 1))}


def score():
    p = once('score'); need('home', 'go on'); D, T = (arms(x3.jl(f'{OUT}/preds_{q}.jsonl')) for q in ('dev', 'stop')); assert {s: (len({r['site'] for r in D[s]}), len(D[s])) for s in D} == DEV and sum(map(len, T.values())) == SIZE['stop']; o = p2s(D, T); o['report_only_fifth_member'] = {n: fifth(D, n) for n in (*SIX, ARM)}
    for q in ('raw', 'own_constants', 'stop_sites'):
        print(q, '| best of six', o[q]['best_of_six'], '| gain %.1f [%.1f, %.1f]' % tuple(o[q]['gain']), '| seeds', np.round(o[q]['per_seed'], 1).tolist(), '| errors', {n: round(v, 4) for n, v in o[q]['error'].items()})
    print('fifth member, report only', {n: {w: np.round(v, 1).tolist() for w, v in x.items()} for n, x in o['report_only_fifth_member'].items()}); save(p, o)


# ---- self test on made-up data
def quiet(fn, *a):
    with open(os.devnull, 'w') as h, contextlib.redirect_stdout(h):
        return fn(*a)


class Fake:
    """In place of MoGe-2: red holds the depth (x 25), green the size error, blue the lens error (128 + 100 x). The lens error is there only without fov_x."""
    m = property(lambda s: s); seen = []

    def infer(s, x, fov_x=None, **kw):
        import torch
        r, g, b = (x*255).round(); fov_x is None or s.seen.append(fov_x); return dict(depth=r/25*torch.exp((g-128)/100+((b-128)/100 if fov_x is None else 0)))


def fake_photos(root, g):
    """96 source photos in C1's eight folders; train_c1.py itself makes the old targets from them."""
    import torch

    import models
    import train_c1
    models.load = lambda *a: Fake(); torch.Tensor.cuda = lambda s, *a, **k: s
    for k, f in zip(DIRS, ('ARKitScenes', 'Argoverse2', 'CARLA', 'Hypersim', 'PanoInfinigen', 'TartanAirV2', 'MetricScenes-photo', 'MetricScenes-video')):
        os.makedirs(f'{SRC}/{k}'); I = []
        for i in range(12):
            h, w = (260, 340) if i % 2 else (720, 540); a = np.empty((h, w, 3), np.uint8); a[..., 0] = np.linspace(50, 200, w).astype(int); d = (a[..., 0]/25).astype(np.float32); d[:9] = 0; a[..., 1] = 128+(-90 if i == 1 else 108 if i == 5 else 90 if i == 7 else g.integers(-30, 31)); a[..., 2] = 128+(100 if i == 1 else -40 if i == 5 else 50 if i == 7 else g.integers(-30, 31))      # photo 5: e_K beyond 1; photo 7: dropped by C1's filter
            np.savez(f'{SRC}/{k}/p{i}.npz', rgb=a, depth=d[::2, ::2] if i % 3 == 0 else d, K=np.array([[300+10*i, 0, w/2+7], [0, 300, h/2-5], [0, 0, 1]], np.float32)); I.append(dict(id=f'{k}/{i}', family=f, scene=f'{k}{i//2 if k[:2] == "ms" else i}', npz=f'p{i}.npz'))
        put(f'{SRC}/{k}/index.jsonl', I); quiet(train_c1.main, 4, 'x', 'targets', f'{SRC}/{k}', f'{C1}/{k}')
    os.makedirs(f'{C1}/runs/b0'); R = train_c1.load(','.join(f'{C1}/{k}' for k in DIRS)); json.dump(dict(key=key(R)), open(f'{C1}/runs/b0/config.json', 'w')); np.save(f'{C1}/runs/frozen_{key(R)}.npy', g.normal(size=len(R))); return R


def test_preds(root):
    """dev and preds on made-up files in the real formats, after test_targets. The networks are replaced."""
    G = globals(); G.update(B=f'{root}/B', SAVED=f'{root}/saved', DEV={'NYUv2': (2, 3), 'KITTI': (1, 2)}); bad = 'NOT TO BE READ'; E = stops(); g = np.random.default_rng(4); I = [('NYUv2', 'a'), ('NYUv2', 'a'), ('NYUv2', 'b'), ('KITTI', 'c'), ('KITTI', 'c')]; e = g.normal(size=5); a, v = g.normal(size=(len(E), 7)), g.normal(size=(5, 7)); ids = [f'{f}/{i}' for i, (f, _) in enumerate(I)]
    for d in ('full', 'blind', 'truth', 'photos'):
        os.makedirs(f'{B}/{d}')
    for d, x in (('full', '../photos/'), ('blind', '')):
        put(f'{B}/{d}/index.jsonl', [dict(id=i, family=f, scene=s, half='dev', npz=f'{x}{n}.npz') for n, (i, (f, s)) in enumerate(zip(ids, I))]); open(f'{B}/{d}/index.jsonl', 'a').write(f'{{"id": "NYUv2/9", "half": "judge", {bad}\n')
    [np.savez(f'{B}/{d}/{n}.npz', f=500.+n) for d in ('photos', 'blind') for n in range(5)]; put(f'{B}/truth/truth.jsonl', [dict(id=i, e_members={m: n+.1*k for k, m in enumerate(x3.ENS)}) for n, i in enumerate(ids)]); quiet(dev); L = x3.jl(f'{OUT}/dev/index.jsonl'); assert all(os.path.exists(f"{OUT}/dev/{r['npz']}") for r in L) and json.load(open(f'{OUT}/dev/focal.json')) == {i: 500.+n for n, i in enumerate(ids)}
    put(f'{OUT}/dev/moge2.jsonl', [dict(id=i, reg=q, e_med=float(e[n]+k)) for n, i in enumerate(ids) for k, q in enumerate('UKS')]); os.makedirs(f'{OUT}/ens'); [put(f'{OUT}/ens/{m}.jsonl', [dict(id=r['id'], reg='U', fov=f) for r in E]) for m, f in zip(x3.ENS, (40, 50, 60, 70))]
    for k, b in enumerate(x3.RUNS):
        os.makedirs(f'{SAVED}/{b}/panel'); put(f'{SAVED}/{b}/gate.jsonl', [dict(id=r['id'], v=0, role='stop', e_old=r['e'], e_new=r['e']+a[i, k]) for i, r in enumerate(E)])
        for s in DEV:
            put(f'{SAVED}/{b}/panel/{s}.jsonl', [dict(id=i.split('/')[1], e_old=float(e[n]), e_new=float(e[n]+v[n, k])) for n, i in enumerate(ids) if i.startswith(s)]); open(f'{SAVED}/{b}/panel/{s}.jsonl', 'a').write(f'{{"id": "9", {bad}\n')
    runs = [f'{root}/{n}' for n in ('s0', 's1', 'x0', 'x1')]
    for n, r in enumerate(runs):
        os.makedirs(r); json.dump(dict(seed=n % 2, lr=1, key=n, dirs=','.join(f'{(C1, NEW)[n//2]}/{k}' for k in DIRS)), open(f'{r}/config.json', 'w'))
    full = lambda x: np.c_[0*x[:, 0], x[:, [0, 3, 4, 5, 6]]]+1; G['lns'] = lambda r, ck, R, V=(): (full(a), full(v)); p = f"{TMP}/stop/{x3.jl(f'{TMP}/stop/index.jsonl')[1]['npz']}"; z = dict(np.load(p)); np.savez(p, **{**z, 'rgb': z['rgb']+np.array([0, 0, 5], np.uint8)})
    try:
        quiet(preds, *runs); raise SystemExit('a wrong cut was not seen')
    except AssertionError as q:
        assert q.args[0][1] == 1; np.savez(p, **z); print('preds: one wrong cut (second photo, error .05 off) refused')
    Fake.seen.clear(); quiet(preds, *runs); S, D = (x3.jl(f'{OUT}/preds_{q}.jsonl') for q in ('stop', 'dev')); f = 2*np.degrees(np.arctan(np.exp(np.mean(np.log(np.tan(np.radians([20, 25, 30, 35])))))))
    assert np.allclose(Fake.seen, f) and len(Fake.seen) == len(E); assert np.allclose([[r['own'], r['ens'], r['true'], *r['c1'], *r['s0'], *r['x52']] for r in S], [[r['e'], r['e_K'], r['e_K'], *q] for r, q in zip(E, a)], atol=1e-6); assert np.allclose([[r['own'], r['ens'], r['true'], *r['c1'], *r['s0'], *r['x52'], r['four']] for r in D], np.c_[e, e+2, e+1, v, np.arange(5)+.15]); print('dev and preds: every number lands in its own column; judge lines are not parsed')


def test_targets(root):
    import train_c1
    G = globals(); keep = {k: G[k] for k in ('C1', 'NEW', 'SRC', 'OUT', 'TMP', 'SIZE', 'WORKERS', 'B', 'SAVED', 'DEV', 'lns')}, x3.lists, x3.rows, x3.TRAIN; G.update(C1=f'{root}/c1', NEW=f'{root}/c1k', SRC=f'{root}/src', OUT=f'{root}/out', TMP=f'{root}/tmp', WORKERS=0); x3.TRAIN = root; x3.lists = lambda F: {k: [i for i, r in enumerate(F) if r['role'] == 'stop' and r['g'] in f] for k, f in (('stop_clean', x3.FIVE), ('C_stop', x3.FIVE[3:]))}
    R = fake_photos(root, np.random.default_rng(0)); G['SIZE'] = dict(stop=sum(r['role'] == 'stop' and r['v'] == 0 for r in R)); Fake.seen.clear(); quiet(targets, 'stop')
    try:
        quiet(targets, 'train'); raise SystemExit('trained without a gate')
    except FileNotFoundError:
        json.dump(dict(verdict='GO'), open(f'{OUT}/gate.json', 'w')); quiet(targets, 'train')
    E = errors('stop')+errors('train'); size = {}                                                 # the size error that was painted into each photo
    for k in DIRS:
        for r in x3.jl(f'{SRC}/{k}/index.jsonl'):
            size[r['id']] = (int(np.load(f"{SRC}/{k}/{r['npz']}")['rgb'][0, 0, 1])-128)/100
    assert len(E) == sum(r['role'] != 'gate' for r in R) and max(abs(r['e_K']-size[r['id']]) for r in E) < 1e-6 and np.allclose(sorted(Fake.seen), sorted(r['fov'] for r in E)); N = train_c1.load(','.join(f'{NEW}/{k}' for k in DIRS)); assert [r['role'] for r in N] == [r['role'] for r in R] and all(abs(b['e']-(a['e'] if a['role'] == 'gate' else min(size[a['id']], .999999))) < 1e-5 for a, b in zip(R, N)); assert any(r['e_K'] > 1 for r in E) and os.path.samefile(R[0]['p'], N[0]['p']) and (np.load(f'{C1}/runs/frozen_{key(N)}.npy') == np.load(f'{C1}/runs/frozen_{key(R)}.npy')).all()
    print('targets: e_K is the painted size error in', len(E), 'views; new index differs in e only; gate sites untouched')
    json.dump(dict(verdict='go on'), open(f'{OUT}/home.json', 'w')); import cv2; r = next(r for r in stop_views() if r['g'] not in x3.FIVE[3:]); cv2.imwrite(r['p'], np.random.default_rng(1).integers(0, 256, (*r['hw'][:2], 3), np.uint8)); crops(); F = [r for r in views() if r['v'] == 0]; x3.rows = lambda: (F, ''); x3.crops(f'{root}/k23', 0); a, b = ({r['id']: (r, np.load(f"{p}/{r['npz']}")) for r in x3.jl(f'{p}/index.jsonl')} for p in (f'{TMP}/stop', f'{root}/k23')); assert [i for i, (q, _) in a.items() if q['r'] < .99] == [r['id']]; assert b and all({**a[i][0], 'npz': 0} == {**r, 'npz': 0} and all((a[i][1][q] == z[q]).all() for q in ('rgb', 'depth', 'K')) for i, (r, z) in b.items()); print("crops: the same as K23's own for its", len(b), 'photos')
    test_preds(root); G.update(keep[0]); x3.lists, x3.rows, x3.TRAIN = keep[1:]


def fake_home(g, lens=.08, size=.12, far=False):
    """1,129 stop photos, 673 of them at home with the real number of sites; L and e_K have a site part and a family part."""
    H = [dict(r, home=True) for k, r in enumerate(x3.made(g, 5)) if k % 5 < 4 or k >= 5*(735-SIZE['home'])]; H += [dict(g='CARLA', scene=k//8, home=False) for k in range(SIZE['stop']-len(H))]; fam = {f: g.normal(0, .05, 2) for f in (*x3.FIVE, 'CARLA')}; L, e = (np.array([fam[r['g']][j]*(q > .02) for r in H])+x3.noise(g, H, q) for j, q in enumerate((lens, size)))
    return [dict(r, id=str(k), v=0, role='stop', e=float(x+y), e_K=float(y)) for k, (r, x, y) in enumerate(zip(H, L, e))], L, e


def test_gate(root):
    G = globals(); keep = {k: G[k] for k in ('OUT', 'SAVED', 'DIRS', 'stop_views', 'lns', 'pair', 'config', 'DRAWS')}; G.update(DIRS=('x',), DRAWS=400); g = np.random.default_rng(1)

    def files(d, E, A):
        G.update(OUT=f'{d}/out', SAVED=f'{d}/c1'); os.makedirs(f'{OUT}/errors'); put(f'{OUT}/errors/stop_x.jsonl', E)
        for b, a in zip(x3.RUNS, A):
            os.makedirs(f'{SAVED}/{b}'); put(f'{SAVED}/{b}/gate.jsonl', [dict(id=r['id'], v=0, role='stop', e_old=r['e'], e_new=r['e']+float(q)) for r, q in zip(E, a)]); open(f'{SAVED}/{b}/gate.jsonl', 'a').write('{"id": "gate site", "role": "gate", NOT TO BE READ\n')
        return OUT
    E, L, e = fake_home(g); a = -.4*L-.2*e+np.array([len(r['g'])/100 for r in E]); _, D = read(E, np.c_[a, -.5*e]); assert np.allclose(D, [[.4, 0], [.2, .5]]); print('slopes: .4, .2 and 0, .5 found exactly in every draw')
    out = files(f'{root}/g', E, [a+g.normal(0, .02, len(E)) for _ in range(3)]); quiet(gate); assert json.load(open(f'{out}/gate.json'))['verdict'] == 'GO'
    try:
        gate(); raise SystemExit('second look')
    except AssertionError:
        print('second look refused')
    n = collections.Counter()
    for s in range(20):
        g = np.random.default_rng(10+s)
        for name, lens, f in (('lens learned', .08, lambda: -.5*L), ('noise', .08, lambda: 0), ('constant', .08, lambda: .05), ('size learned', .08, lambda: -.4*e), ('lens learned, lens error small', .015, lambda: -.5*L)):
            E, L, e = fake_home(g, lens); F, D = read(E, (f()+x3.noise(g, E, .05))[:, None]); n[name] += np.mean(list(F.values())) >= .03 and ci90(D[:, 0, 0])[1] > 0
    print('GO in 20 made-up worlds each', dict(n)); assert n['lens learned'] >= 19 and max(n['noise'], n['constant'], n['size learned']) <= 4 and n['lens learned, lens error small'] == 0
    import train_c1
    for name, rise, want in (('size read better', .3, 'go on'), ('no change', 0, 'HOME STOP'), ('rise below .10', .05, 'HOME STOP')):
        E, L, e = fake_home(np.random.default_rng(5)); g = np.random.default_rng(6); A = np.c_[-.4*L-.2*e, -(.2+rise)*e]+np.c_[x3.noise(g, E, .02), x3.noise(g, E, .02)]; files(f'{root}/{name}', E, []); json.dump(dict(verdict='GO'), open(f'{OUT}/gate.json', 'w')); R = E; G.update(stop_views=lambda: R, lns=lambda runs, ck, R, V=(): (np.c_[0*L, A], None), pair=lambda *a: None, config=lambda p: dict(seed=0, steps=700))
        for q, k, a in (('s', 'e', A[:, 0]), ('x', 'e_K', A[:, 1])):
            os.makedirs(f'{OUT}/{q}'); put(f'{OUT}/{q}/log.jsonl', [dict(step=700, stop=train_c1.summary(R, [r[k]+b for r, b in zip(E, a)]))])
        quiet(home, f'{OUT}/s', f'{OUT}/x'); o = json.load(open(f'{OUT}/home.json')); print(f'{name:18s}', 'rise', np.round(o['b_size_rise'], 3).tolist(), o['verdict']); assert o['verdict'] == want
    G.update(keep)


def test_score(root):
    """Dev photos and sites as in the real panel. `keeps`: the share of the size error that X5.2 leaves."""
    G = globals(); keep = OUT, SIZE; n = 0
    for name, want, marks, keeps, off, stop, second in (('true gain', 'PASS', [1, 1, 1], .7, 0, .7, .7), ('nothing', 'FAIL', [0, 0, 1], 1, 0, 1, 1), ('only a constant', 'FAIL', [1, 0, 1], 1, .15, 1, 1), ('stop sites worse', 'FAIL', [1, 1, 0], .7, 0, 1.3, .7), ('one seed only', 'FAIL', [0, 0, 1], .7, 0, .7, 1.05)):
        g = np.random.default_rng(3); G['OUT'] = f'{root}/s{n}'; n += 1; os.makedirs(OUT); json.dump(dict(verdict='go on'), open(f'{OUT}/home.json', 'w'))
        for part, H, k in (('dev', [dict(g=s, scene=f'p{i % a}') for s, (a, b) in DEV.items() for i in range(b)], (keeps, second)), ('stop', fake_home(g)[0], (stop, stop*second/keeps))):
            e, L = x3.noise(g, H, .15)-off, x3.noise(g, H, .1); f = .5*L; w = lambda s: g.normal(0, s, len(H))
            put(f'{OUT}/preds_{part}.jsonl', [dict(id=str(i), g=r['g'], scene=r['scene'], home=bool(r.get('home')), own=float(e[i]+L[i]), ens=float(e[i]+f[i]), true=float(e[i]), c1=(x := .01*g.normal(size=3)).tolist(), s0=x[:2].tolist(), x52=[float((q-1)*(e[i]+off)+off+.005*g.normal()) for q in k], four=float(.5*e[i]+.1*g.normal())) for i, r in enumerate(H)])
        quiet(score); o = json.load(open(f'{OUT}/score.json')); print(f'{name:18s}', {q: (o[q]['best_of_six'], np.round(o[q]['gain'], 1).tolist(), np.round(o[q]['per_seed'], 1).tolist()) for q in ('raw', 'own_constants', 'stop_sites')}, o['verdict']); assert o['verdict'] == want and o['marks'] == [bool(m) for m in marks]
    # by hand: ensemble errors .1 and .3 in one site, .2 in another; an arm 0 everywhere. .8 x cuts 20%; with equal averages the arm is .2 everywhere: .12, .28, .2 -> no change
    D = dict(x=[dict(set='x', site=s, four=v, a=np.array([0.])) for s, v in (('p', .1), ('p', .3), ('q', .2))]); q = fifth(D, 'a'); assert np.allclose([q['plain'][0], q['set_averages_equal'][0]], [20, 0]); print('fifth member: 20% and 0, as by hand'); G['OUT'], G['SIZE'] = keep


def main(argc, *argv):
    c = argv[1]
    if c == 'selftest':
        t0 = time.time()
        with tempfile.TemporaryDirectory() as t:
            test_targets(t+'/t'); test_gate(t+'/g'); test_score(t+'/s')
        print('ok', round(time.time()-t0), 's'); return 0
    dict(targets=targets, gate=gate, home=home, crops=crops, dev=dev, preds=preds, score=score)[c](*argv[2:]); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
