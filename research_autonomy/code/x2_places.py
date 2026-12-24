"""X2 test K22: K3's question at 1,258 places instead of 198. Does a head on a trunk outside the DINO family share less of the ensemble's error at places it never saw?
Rules: experiments/X2/K22/AMENDMENT_1.md. Open choices: experiments/X2/K22/NOTES.md. Views, features, heads, spread and draws are K3's (x1_trunk.py), the ensemble's error is Block B's (predict.py, b_panel.py), all by import and unchanged.
Only `score` puts heads and ensemble side by side. It runs once and refuses any gap. No other step prints a share, a drop, a spread or a correlation. No gate site is opened, and no stop site is scored.

usage: python x2_places.py places <K3 work> <work> <out>     (CPU) scored places, folds, counts; the photos as a panel for predict.py; links to K3's features
       python x2_places.py feats <work> <out>                (GPU) only the features that K3 did not leave; then repeats 32 photos and compares them with the stored ones
       python x2_places.py ens <work> <out>                  (GPU) four members without camera, then e_ens as in b_panel.py
       python x2_places.py heads <work> <out> <fold,fold,..> (GPU) K3's heads on six feature sets, trained without the places of the fold
       python x2_places.py check <out>                       (CPU) is everything there? Counts only
       python x2_places.py score <out> <result json> reviewed    (CPU) the one look
       python x2_places.py selftest                          (CPU) made-up data with known answers
<work> is on the node's disk (large), <out> holds the small files the score reads."""
import collections
import hashlib
import json
import math
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

import x1_trunk as x1
from x1_trunk import jl

COUNT = {'MetricScenes': dict(landmark=119, video=442, both=5), 'PanoInfinigen': dict(indoor=422, nature=270, both=0)}; PARTS = {'MetricScenes': ('landmark', 'video'), 'PanoInfinigen': ('indoor', 'nature')}
FOLDS, SEEDS, FITS = 5, 5, ('fit1', 'fit2')
K3 = 'NOT READ'                                                                       # K3's verdict for both trunks (experiments/X1/K3/RESULT.md)
X19 = {'PASS': 'prototype', 'KILL': 'closed', 'NOT READ': 'parked', 'NOT RESOLVED': 'parked'}      # the amendment's table for a K3 that was not read


def put(p, rows):
    open(p+'.tmp', 'w').writelines(json.dumps(r)+'\n' for r in rows); os.replace(p+'.tmp', p)


def fold(scene):
    return int(hashlib.sha256(f'k22:{scene}'.encode()).hexdigest(), 16) % FOLDS


def part(r):
    return {'MetricScenes-photo': 'landmark', 'MetricScenes-video': 'video'}.get(r['family']) or r['scene'].split('_')[0]


def folder(r):
    return r['id'].split('/')[0]


# ---- places and folds
def choose(R, A):
    """R: K3's training views (roles train and stop). A: every row of C1's index, the removed ones too. -> one row per scored place, with the photo that stands for it (k: its row in R)."""
    mega = {r['scene'] for r in A if r['id'].startswith('amd_')}; P = collections.defaultdict(list)
    for k, r in enumerate(R):
        if r['role'] == 'train' and r['g'] in COUNT and r['scene'] not in mega:
            P[r['scene']].append(k)
    S = []
    for s in sorted(P):
        k = min(P[s], key=lambda j: x1.key(R[j]['id'])); r = R[k]; assert len({R[j]['g'] for j in P[s]}) == 1; S.append(dict(id=r['id'], g=r['g'], family=r['family'], part=part(r), scene=s, fold=fold(s), k=k, views=len(P[s]), parts=sorted({part(R[j]) for j in P[s]})))
    return S


def counts(S):
    return {g: dict({p: sum(s['parts'] == [p] for s in S if s['g'] == g) for p in PARTS[g]}, both=sum(len(s['parts']) > 1 for s in S if s['g'] == g)) for g in COUNT}


def guard(T, D, S):
    """T: views the heads of a fold learn from (roles train and stop). D: photos they are asked about. S: all scored places. Names and source folders of D must not appear in T; a stop site is never scored."""
    assert {r['role'] for r in T} <= {'train', 'stop'}, 'a gate site is in the training part'; assert not {r['scene'] for r in T} & {d['scene'] for d in D}, 'a scored place is in the training part of its fold'; assert not {folder(r) for r in T} & {folder(d) for d in D}, 'a source folder of a scored place is in the training part of its fold'
    assert not {r['scene'] for r in T if r['role'] == 'stop'} & {s['scene'] for s in S}, 'a stop site is scored'


def split(R, S, k):
    """-> rows of R for the heads of fold k (every view of its places left out, by name, whatever folder or family name), and the photos of the fold."""
    D = [s for s in S if s['fold'] == k]; gone = {d['scene'] for d in D}; I = [i for i, r in enumerate(R) if r['scene'] not in gone]; guard([R[i] for i in I], D, S); return I, D


def cut1(a):
    """The full view, cut from the source frame as K3 did it. K follows from the stored angle; the four members do not see it."""
    r, p = a; rgb, d = x1.frame(r); h, w = rgb.shape[:2]; f = w/2/math.tan(math.radians(r['fov'])/2); np.savez_compressed(p, rgb=rgb, depth=np.where(np.isfinite(d) & (d > 0), d, 0).astype(np.float32), K=np.array([[f, 0, w/2], [0, f, h/2], [0, 0, 1]], np.float32)); return [h, w]


def places(k3, work, out):
    import train_c1
    os.makedirs(f'{work}/panel/full', exist_ok=True); os.makedirs(f'{out}/heads', exist_ok=True); L = train_c1.load(','.join(f'{x1.C1}/{d}' for d in x1.DIRS)); R = jl(f'{k3}/views.jsonl'); gate, stop = ({r['scene'] for r in L if r['role'] == q} for q in ('gate', 'stop'))
    assert sorted((r['id'], r['scene'], r['role']) for r in R) == sorted((r['id'], r['scene'], r['role']) for r in L if r['v'] == 0 and r['role'] != 'gate'), "K3's list of views differs from C1's"; assert not gate & {r['scene'] for r in R}
    A = [r for d in x1.DIRS for r in jl(f'{x1.C1}/{d}/index.jsonl')]; S = choose(R, A); n = counts(S); print('places', n, {g: sum(s['g'] == g for s in S) for g in COUNT}, flush=True); assert n == COUNT, 'the counts differ from the amendment: stop and ask the lead'
    assert not {s['scene'] for s in S} & (gate | stop) and all(R[s['k']]['role'] == 'train' and R[s['k']]['id'] == s['id'] for s in S) and len({s['id'].replace('/', '__') for s in S}) == len(S); [split(R, S, k) for k in range(FOLDS)]
    kept = lambda r: r['al'] < .25 and abs(r['e']) < 1; V = [r for r in A if r['v'] == 0 and train_c1.fam(r)[0] in COUNT and r['scene'] not in gate | stop]; name = {s['scene'] for s in S}; left = {r['scene'] for r in V if kept(r) or r['id'].startswith('amd_')}; gone = [r for r in V if r['scene'] not in left]
    C = {p: dict(photos=sum(s['part'] == p for s in S), views=sum(part(r) == p and r['scene'] in name for r in V), removed=sum(part(r) == p and r['scene'] in name and not kept(r) for r in V), places_lost_whole=len({r['scene'] for r in gone if part(r) == p}), views_lost_with_them=sum(part(r) == p for r in gone), folds=[sum(s['part'] == p and s['fold'] == k for s in S) for k in range(FOLDS)]) for g in COUNT for p in PARTS[g]}; json.dump(C, open(f'{out}/counts.json', 'w'), indent=1)
    F = [f"{s['id'].replace('/', '__')}.npz" for s in S]
    with multiprocessing.Pool(8) as P:
        hw = P.map(cut1, [(R[s['k']], f'{work}/panel/full/{f}') for s, f in zip(S, F)], 8)
    put(f'{work}/panel/full/index.jsonl', [dict(id=s['id'], family=s['g'], scene=s['scene'], half='k22', npz=f, hw=q) for s, f, q in zip(S, F, hw)]); put(f'{out}/places.jsonl', S); put(f'{work}/views.jsonl', R); put(f'{work}/dev.jsonl', [])
    for f in ('moge.npz', *(f'{h}_views.npy' for h in x1.HEADS)):
        if os.path.exists(f'{k3}/{f}') and not os.path.lexists(f'{work}/{f}'):
            os.symlink(f'{k3}/{f}', f'{work}/{f}')
    print(json.dumps(C), '\nfolds', {k: dict(scored=sum(s['fold'] == k for s in S), training_views=sum(R[i]['role'] == 'train' for i in split(R, S, k)[0]), stop_views=sum(r['role'] == 'stop' for r in R)) for k in range(FOLDS)}, '\ngate places left out', len(gate), 'stop places, never scored', len(stop), "features found", [h for h in x1.HEADS if os.path.exists(f'{work}/{h}_views.npy')], flush=True)


# ---- features and ensemble
def feats(work, out, n=32):
    have = lambda h: os.path.exists(f'{work}/{h}_views.npy'); R, S = jl(f'{work}/views.jsonl'), jl(f'{out}/places.jsonl')
    if not (have('moge2') and os.path.exists(f'{work}/moge.npz')):
        x1.moge(work)
    [x1.feats(h, work) for h in x1.TR if not have(h)]
    J = [S[i]['k'] for i in np.random.default_rng(0).choice(len(S), n, False)]; w = f'{work}/repeat'; os.makedirs(w, exist_ok=True); put(f'{w}/views.jsonl', [R[j] for j in J]); put(f'{w}/dev.jsonl', []); x1.moge(w); [x1.feats(h, w) for h in x1.TR]; e = np.load(f'{work}/moge.npz')['e']; o = dict(photos=n, moge2_error_again_largest=float(abs(np.load(f'{w}/moge.npz')['e']-e[J]).max()), moge2_error_stored_largest=float(max(abs(e[s['k']]-R[s['k']]['e']) for s in S)))
    for h in x1.HEADS:
        a, b = np.load(f'{w}/{h}_views.npy').astype(np.float32), np.load(f'{work}/{h}_views.npy', mmap_mode='r'); assert len(b) == len(R); b = b[J].astype(np.float32); o[h] = float((np.linalg.norm(a-b, axis=(1, 2))/np.linalg.norm(b, axis=(1, 2))).max())
    json.dump(o, open(f'{out}/repeat.json', 'w'), indent=1); print('repeated', {k: round(v, 5) for k, v in o.items()}, flush=True); assert max(o[h] for h in x1.HEADS) < .05 and max(o['moge2_error_again_largest'], o['moge2_error_stored_largest']) < .05


def unpad(old):
    """UniDepthV2's get_paddings rounds int(H*(W/H)) down for some picture sizes and then returns a map one pixel wide. Inside the allowed aspect ratios no padding is meant; the authors' later UniK3D code says so. Every other size is left as it was."""
    return lambda size, b: ((0, 0, 0, 0), tuple(size)) if b[0] <= size[1]/size[0] <= b[1] else old(size, b)


def member(m, panel, res):
    """predict.py as it is, for one member; UniDepthV2 with the repair above."""
    import models, predict
    load = models.load
    def repaired(*a):
        o = load(*a); u = sys.modules[type(o.m).__module__]; u.get_paddings = unpad(u.get_paddings); return o
    models.load = repaired if m == 'unidepth_v2' else load; predict.main(7, 'predict.py', m, panel, res, 'U', '--maps', '--mapsize=384')


def ens(work, out):
    import b_panel
    here, S = os.path.dirname(os.path.abspath(__file__)), jl(f'{out}/places.jsonl'); I = jl(f'{work}/panel/full/index.jsonl'); size = {r['id']: r['hw'] for r in I}; stop = {r['scene'] for r in jl(f'{work}/views.jsonl') if r['role'] == 'stop'}; assert [r['id'] for r in I] == [s['id'] for s in S] and not stop & {r['scene'] for r in I}; t0 = time.time()
    for m in b_panel.ENS:                # one process per model: their packages clash
        f, where = f'{work}/members/{m}.jsonl', lambda i: f"{work}/members/maps/{m}_U/{i.replace('/', '__')}.npy"
        def whole(i):                    # is the map there, and in the shape of its photo?
            if not os.path.exists(where(i)):
                return False
            (a, b), (h, w) = np.load(where(i), mmap_mode='r').shape, size[i]; return abs(a/b*w/h-1) < .01
        if os.path.exists(f):            # a restart predicts again what has no whole map (predict.py writes the row before the map)
            put(f, [r for r in jl(f) if whole(r['id'])])
        subprocess.run([sys.executable, f'{here}/x2_places.py', 'member', m, f'{work}/panel/full', f'{work}/members'], check=True, cwd=here)
        P = {r['id']: r for r in jl(f) if r['reg'] == 'U'}; bad = [s['id'] for s in S if 'e_med' not in P.get(s['id'], {}) or not whole(s['id'])]; assert not bad, bad[:5]; q = [(np.load(where(r['id'])), r) for r in I]; far = max(abs(float(np.nanmedian(np.log(a.astype(np.float32))))-P[r['id']]['lpm']) for a, r in q); print(m, 'photos', len(P), 'failed 0, all maps of the right shape, median ln depth, map against row: largest difference %.4f' % far, 'after %d s' % (time.time()-t0), flush=True)
    b_panel.main(4, 'b_panel.py', 'pack', f'{work}/panel', f'{work}/members'); T = {r['id']: r for r in jl(f'{work}/panel/truth/truth.jsonl')}; bad = [s['id'] for s in S if T.get(s['id'], {}).get('e_ens') is None]; assert not bad, bad[:5]
    put(f'{out}/ens.jsonl', [dict(id=s['id'], e_ens=T[s['id']]['e_ens'], n=T[s['id']]['n'], e_members=T[s['id']]['e_members']) for s in S]); print('ensemble errors', len(S), 'fewest pixels', min(T[s['id']]['n'] for s in S), 'total %d s' % (time.time()-t0), flush=True)


# ---- heads of each fold
def heads(work, out, folds, sets=x1.HEADS, **kw):
    R, S = jl(f'{work}/views.jsonl'), jl(f'{out}/places.jsonl'); os.makedirs(f'{out}/heads', exist_ok=True); a = np.array([math.log(r['hw'][1]/r['hw'][0]) for r in R]); t = np.load(f'{work}/moge.npz')['lpm']-np.array([r['e'] for r in R])      # as `fit` in x1_trunk.py
    for h in sets:
        X = None
        for k in folds:
            f = f'{out}/heads/{h}_f{k}'
            if os.path.exists(f+'.npz'):
                continue
            t0 = time.time(); X = np.load(f'{work}/{h}_views.npy') if X is None else X; assert len(X) == len(R); I, D = split(R, S, k); J = [d['k'] for d in D]; Q = [R[i] for i in I]; assert not set(I) & set(J)
            P, _, log = x1.heads(X[I], a[I], t[I], Q, X[J], a[J], x1.DEV, **kw); json.dump(log, open(f+'.json', 'w'), indent=1); np.savez(f+'.tmp.npz', id=np.array([d['id'] for d in D]), p=P, t=t[J], learned=np.array(sorted({r['scene'] for r in Q}))); os.replace(f+'.tmp.npz', f+'.npz')
            print(h, 'fold', k, 'asked', len(D), 'training views', sum(r['role'] == 'train' for r in Q), 'loss', [s['curve'][-1][1] for s in log['seeds']], 'stop sites, mean |error|: constant %.4f' % log['constant']['macro'], 'heads', [round(s['stop']['macro'], 4) for s in log['seeds']], 'average %.4f' % log['stop_of_mean']['macro'], 'steps', [s['step'] for s in log['seeds']], '%.0f s' % (time.time()-t0), flush=True)


# ---- the one look
def gather(out):
    """All that the score reads; stops at any gap. -> places, ensemble error, true ln depth, error of each head (five seeds averaged first)."""
    S = jl(f'{out}/places.jsonl'); assert counts(S) == COUNT and len({s['scene'] for s in S}) == len(S) == len({s['id'] for s in S}) and all(s['fold'] == fold(s['scene']) and s['part'] == part(s) for s in S); E = {r['id']: r['e_ens'] for r in jl(f'{out}/ens.jsonl')}; assert set(E) == {s['id'] for s in S}, 'ensemble errors are missing'; e = np.array([E[s['id']] for s in S], float); assert np.isfinite(e).all(), 'ensemble errors are missing'
    miss = [f'{h}_f{k}' for h in x1.HEADS for k in range(FOLDS) if not os.path.exists(f'{out}/heads/{h}_f{k}.npz')]; assert not miss, f'predictions are missing: {miss}'; H, T = {}, {}
    for h in x1.HEADS:
        H[h], T[h] = np.full(len(S), np.nan), np.full(len(S), np.nan)
        for k in range(FOLDS):
            z = np.load(f'{out}/heads/{h}_f{k}.npz'); i = [j for j, s in enumerate(S) if s['fold'] == k]; assert list(z['id']) == [S[j]['id'] for j in i] and z['p'].shape == (SEEDS, len(i)), f'{h} fold {k}: not the photos of the fold'; assert not {S[j]['scene'] for j in i} & set(z['learned'].tolist()), 'a scored place is in the training part of its fold'; H[h][i], T[h][i] = z['p'].mean(0), z['t']
        assert np.isfinite(H[h]).all() and np.isfinite(T[h]).all() and np.array_equal(T[h], T['dinov2']), f'{h}: predictions are missing'
    return S, e, T['dinov2'], {h: H[h]-T[h] for h in H}


def wls(W, X, y):
    """Weighted least squares for every row of W -> coefficients of the columns X."""
    X = np.column_stack(X); k = X.shape[1]; return np.linalg.solve((W@(X[:, :, None]*X[:, None]).reshape(len(X), -1)).reshape(-1, k, k), (W@(X*y[:, None]))[..., None])[..., 0]


def shares(W, x, t, e, q):
    """Share of the ensemble's error e in the head's ln depth p = t + x, for every row of W. Fit 1: p = c + a t + b e. Fit 2: t^2, t^3 and one intercept per part q as well. Share = b / a, with a from fit 1 in both."""
    u = t-t.mean(); one = wls(W, [np.ones(len(u)), u, e], u+x); two = wls(W, [*((q == v)*1. for v in sorted(set(q))), u, u*u, u**3, e], u+x); return dict(fit1=one[:, 2]/one[:, 1], fit2=two[:, -1]/one[:, 1])


def look(S, e, t, H, n=x1.DRAWS):
    """One family, or one part of it. Triples are value, low, high (95%, draws over places; the same draws for all heads)."""
    assert len({s['scene'] for s in S}) == len(S); W, q = x1.draws([dict(family='', scene=s['scene']) for s in S], n), np.array([s['part'] for s in S]); b = {h: shares(W, x, t, e, q) for h, x in H.items()}; sd = {h: x1.spread(W, x, e)[0] for h, x in H.items()}
    return dict(places=len(S), sd={h: x1.ci(v) for h, v in sd.items()}, share={h: {f: x1.ci(v[f]) for f in FITS} for h, v in b.items()}, drop={h: {c: {f: x1.ci(b[c][f]-b[h][f]) for f in FITS} for c in ('dinov2', g)} for h, g in x1.GRID.items()}, sd_ratio={h: {c: x1.ci(sd[h]/sd[c]) for c in ('dinov2', g)} for h, g in x1.GRID.items()})


def state(q):
    """Can this family be read, and is there room for a drop of .20?"""
    r = dict(control_spread=q['sd']['dinov2'][0] <= .20, moge2_share=all(v[1] > 0 for v in q['share']['moge2'].values()), places=q['places'] >= 250); return dict(readable=all(r.values()), room=all(v[1] >= .20 for v in q['share']['dinov2'].values()), why_not_readable=[k for k, v in r.items() if not v])


def verdict(M, P, parts, h):
    """The marks of Amendment 1 for trunk h. M, P: `look` of MetricScenes and PanoInfinigen; parts: `look` of the landmark and of the video part. Marks on a share or a drop hold in both fits, marks on a drop against both controls."""
    m, p = state(M), state(P); every = lambda q, ok: all(ok(v) for c in q['drop'][h].values() for v in c.values()); drop = lambda q: every(q, lambda v: v[0] >= .20 and v[1] >= .05); tight = lambda q: all(v[0] <= 1.15 for v in q['sd_ratio'][h].values()); flat = lambda q: every(q, lambda v: v[2] < .20)
    o = dict(drop=drop(M), spread=tight(M), both_parts=all(v['fit1'][0] > 0 for q in parts for v in q['drop'][h].values()), flat=flat(M), pano_blocks_pass=p['readable'] and p['room'] and flat(P), pano_blocks_kill=p['readable'] and drop(P) and tight(P)); good = m['readable'] and o['drop'] and o['spread'] and o['both_parts']; dead = m['readable'] and m['room'] and o['flat'] and not o['pano_blocks_kill']
    return dict(verdict='NOT READ' if not m['readable'] else 'PASS' if good and not dead and not o['pano_blocks_pass'] else 'KILL' if dead and not good else 'NOT RESOLVED', marks=o)


def judge(S, e, t, H, n=x1.DRAWS):
    pick = lambda k, v: (lambda i: look([S[j] for j in i], e[i], t[i], {h: x[i] for h, x in H.items()}, n))(np.array([j for j, s in enumerate(S) if s[k] == v])); G = {g: pick('g', g) for g in COUNT}; Q = {p: pick('part', p) for g in COUNT for p in PARTS[g]}; V = {h: verdict(G['MetricScenes'], G['PanoInfinigen'], [Q[p] for p in PARTS['MetricScenes']], h) for h in x1.GRID}
    ok = sorted((h for h in V if V[h]['verdict'] == 'PASS'), key=lambda h: -G['MetricScenes']['drop'][h]['dinov2']['fit1'][0]); return dict(verdict={h: V[h]['verdict'] for h in V}, K3=K3, X19={h: X19[V[h]['verdict']] if h in ok[:1] or V[h]['verdict'] != 'PASS' else 'qualifies, but one prototype at most' for h in V}, marks={h: V[h]['marks'] for h in V}, state={g: state(q) for g, q in G.items()}, families=G, report_only=dict(parts=Q, note='DINOv2 was pretrained, without depth, on Google Landmarks v2 pictures, and some landmarks may be MegaDepth places that the index does not name.'))


def score(out, res, n=x1.DRAWS):
    assert not os.path.exists(res), 'one look only: the result exists'; o = judge(*gather(out), n); f = f'{out}/counts.json'; o['report_only']['views_removed_by_the_C1_filter'] = json.load(open(f)) if os.path.exists(f) else None; o['code'] = {f: hashlib.sha1(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f), 'rb').read()).hexdigest() for f in ('x2_places.py', 'x1_trunk.py')}
    with open(res, 'x') as f:
        json.dump(o, f, indent=1)
    return o


# ---- self test
def stops(f, *a):
    try:
        f(*a)
    except AssertionError as x:
        return str(x)[:90] or 'assertion'
    raise SystemExit(f'{f.__name__} should have stopped')


def selftest():
    g = np.random.default_rng(0); z = lambda sd, n: g.normal(0, sd, n)
    # places: a MegaDepth frame that the filter removed bars its place; the photo with the lowest hash stands for a place; a held-out place leaves with all its views, under both family names
    row = lambda s, i, f='MetricScenes-video', role='train': dict(id=i, g=f.split('-')[0], family=f, scene=s, role=role, w=1, hw=[3, 4], e=0.); R = [row(f'p{j}', f's4d_{j}/{v}') for j in range(40) for v in range(3)]+[row('p0', 'ms_0/9', 'MetricScenes-photo'), row('q', 'ms_1/1', 'MetricScenes-photo'), row('indoor_1_r1', 'indoor_1_r1/v0', 'PanoInfinigen'), row('z', 's4d_z/1', role='stop'), row('c', 'c/1', 'CARLA')]; S = choose(R, R+[row('q', 'amd_7/1', 'MetricScenes-photo')]); assert {s['scene'] for s in S} == {f'p{j}' for j in range(40)} | {'indoor_1_r1'} and {s['part'] for s in S} == {'landmark', 'video', 'indoor'} - ({'landmark'} if next(s for s in S if s['scene'] == 'p0')['part'] == 'video' else set())
    for s in S:
        v = [r for r in R if r['scene'] == s['scene']]; assert s['id'] == sorted(v, key=lambda r: hashlib.sha256(('x1:'+r['id']).encode()).hexdigest())[0]['id'] and R[s['k']]['id'] == s['id'] and s['views'] == len(v)
    for k in range(FOLDS):
        I, D = split(R, S, k); assert len(I) == len(R)-sum(d['views'] for d in D) and {'q', 'z', 'c'} <= {R[i]['scene'] for i in I}
    I, D = split(R, S, S[0]['fold']); T = [R[i] for i in I]; print('leaks that stop the run:', '|'.join(stops(guard, *a) for a in ((T+[row(D[0]['scene'], 'ms_9/1', 'MetricScenes-photo')], D, S), (T+[row('new name', D[0]['id'])], D, S), (T+[row('y', 'y/1', role='gate')], D, S), (T, D, S+[dict(scene='z')])))); assert counts([dict(g='MetricScenes', parts=p) for p in (['video'], ['landmark', 'video'])])['MetricScenes'] == dict(landmark=0, video=1, both=1)
    # fits against plain least squares, and against K3's own share
    n = 300; t, e, q = z(.9, n), z(.15, n), np.array(['a', 'b'])[g.integers(2, size=n)]; x = .5*e+.05*t*t-.02*t**3+.1*(q == 'a')+z(.1, n); W = x1.draws([dict(family='', scene=str(i)) for i in range(n)], 20); b = shares(W, x, t, e, q); one = lambda w, X: np.linalg.lstsq(np.column_stack(X)*np.sqrt(w)[:, None], (t+x)*np.sqrt(w), rcond=None)[0]
    for i in (0, 7):
        a = one(W[i], [np.ones(n), t, e]); c = one(W[i], [q == 'a', q == 'b', t, t*t, t**3, e]); assert abs(b['fit1'][i]-a[2]/a[1]) < 1e-9 and abs(b['fit2'][i]-c[-1]/a[1]) < 1e-9
    assert np.allclose(b['fit1'], x1.share(W, x, t, e, None))
    def pads(s, b):                      # UniDepthV2's own rule
        r = s[1]/s[0]; q = min(b[1], max(b[0], r)); w, h = (s[1], int(s[1]/q)) if r > q else (int(s[0]*q), s[0]); return ((0, 0, (h-s[0])//2, h-s[0]-(h-s[0])//2) if r > q else ((w-s[1])//2, w-s[1]-(w-s[1])//2, 0, 0)), (h, w)
    f = unpad(pads); z4 = (0, 0, 0, 0); assert pads((956, 1024), (.5, 2.5)) == ((-1, 0, 0, 0), (956, 1023)) and f((956, 1024), (.5, 2.5)) == (z4, (956, 1024)) and pads((480, 640), (.5, 2.5)) == f((480, 640), (.5, 2.5)) == (z4, (480, 640)) and f((300, 1000), (.5, 2.5)) == pads((300, 1000), (.5, 2.5)) != (z4, (300, 1000)); print('places, folds and fits ok')
    # fold heads: every place has its own random depth and its own look. Heads that saw a place know its depth, others cannot
    with tempfile.TemporaryDirectory() as d:
        P = [f'p{j}' for j in range(60)]; R = [row(s, f'{s}_f/{v}') for s in P for v in range(4)]+[row(f'z{j}', f'z{j}/{v}', role='stop') for j in range(4) for v in range(2)]; S = choose(R, []); code = {s: z(1, 24) for s in sorted({r['scene'] for r in R})}; deep = {s: float(z(.8, 1)[0]) for s in code}; t = np.array([deep[r['scene']] for r in R]); X = np.stack([code[r['scene']]+z(.1, (x1.G**2+1, 24)) for r in R]).astype(np.float16); np.save(f'{d}/dinov2_views.npy', X); np.savez(f'{d}/moge.npz', lpm=t, e=0*t); put(f'{d}/views.jsonl', R); put(f'{d}/places.jsonl', S); kw = dict(seeds=1, steps=200, lr=1e-3)
        heads(d, d, range(FOLDS), ('dinov2',), **kw); Z = [np.load(f'{d}/heads/dinov2_f{k}.npz') for k in range(FOLDS)]; far = np.mean(np.concatenate([abs(v['p'][0]-v['t']) for v in Z])); assert sorted(np.concatenate([v['id'] for v in Z]).tolist()) == sorted(s['id'] for s in S); k = [s['k'] for s in S]; near = np.mean(abs(x1.heads(X, 0*t, t, R, X[k], 0*t[k], 'cpu', **dict(kw, every=200))[0][0]-t[k])); print('fold heads: error at places never seen %.2f, had they been seen %.2f' % (far, near)); assert far > .5 > .25 > near
    # the marks. b: share of the ensemble's error in each head; noise: the heads' own error, half of it common to all heads
    S = [dict(id=f'{a}{i}/0', g=f, family={'landmark': 'MetricScenes-photo', 'video': 'MetricScenes-video'}.get(a, f), scene=f'{a}_{i}', part=a, fold=fold(f'{a}_{i}'), k=0, parts=sorted({a, 'video'}) if a == 'landmark' and i < 5 else [a]) for f in COUNT for a, m in zip(PARTS[f], (124, 442) if f == 'MetricScenes' else (422, 270)) for i in range(m)]; F, Q = (np.array([s[k] for s in S]) for k in ('g', 'part')); N = len(S); D = dict(dinov2=.6, dinov2_378=.6, dinov2_224=.6, moge2=.7, siglip2=.1, vjepa2=.6)
    def world(M={}, P={}, noise=(.12, .12), own={}, land={}, step=0):
        t = z(.9, N); e = z(.15, N)+step*(Q == 'video'); u, H = z(1, N), {}
        for h in D:
            b = np.where(F == 'MetricScenes', M.get(h, D[h]), P.get(h, D[h])); b = np.where(Q == 'landmark', land.get(h, b), b); s = np.where(F == 'MetricScenes', *noise)*own.get(h, 1); H[h] = b*e+s*(u+z(1, N))/2**.5+.05+.03*t
            if step:                      # every head but the trunk follows the ensemble's offset between the parts and nothing else (MoGe-2: both)
                H[h] = s*(u+z(1, N))/2**.5+(0 if h == 'siglip2' else step*(Q == 'video'))+(.7*z(0, N)+.7*(e-step*(Q == 'video')) if h == 'moge2' else 0)
        return S, e, t, H
    no, small = dict(siglip2=.6), {h: .08 for h in D if h != 'moge2'}
    because = {'PASS blocked': dict(drop=True, spread=True, both_parts=True, pano_blocks_pass=True), 'KILL blocked': dict(flat=True, pano_blocks_kill=True), 'drop in the video': dict(drop=True, spread=True, both_parts=False, pano_blocks_pass=False), 'drop, but the': dict(drop=True, spread=False, both_parts=True), 'drop against': dict(drop=False, spread=True), 'drop in fit 1': dict(drop=False, spread=True, both_parts=False), 'no room': dict(flat=True, pano_blocks_kill=False)}      # not only the word, also its reason
    for want, why, w in (('PASS', 'a true drop in both families', {}), ('KILL', 'no drop', dict(M=no, P=no)), ('NOT READ', 'control too noisy', dict(noise=(.26, .12))), ('NOT READ', "MoGe-2's share is 0", dict(M=dict(moge2=0))), ('NOT RESOLVED', 'PASS blocked: PanoInfinigen readable, with room, no drop', dict(P=no)), ('PASS', 'no block: PanoInfinigen not readable', dict(P=no, noise=(.12, .30))), ('PASS', 'no block: PanoInfinigen without room', dict(P=small)),
                         ('NOT RESOLVED', 'KILL blocked: PanoInfinigen shows the drop', dict(M=no)), ('KILL', 'no block: PanoInfinigen drop, not readable', dict(M=no, noise=(.12, .30))), ('NOT RESOLVED', 'no room and no drop', dict(M=small, P=no)), ('NOT RESOLVED', 'drop in the video part only', dict(land=dict(siglip2=.8))), ('NOT RESOLVED', 'drop, but the trunk is noisier', dict(own=dict(siglip2=1.7))), ('NOT RESOLVED', 'drop against one control only', dict(M=dict(dinov2_378=.1))), ('NOT RESOLVED', 'drop in fit 1 only (offset between the parts)', dict(step=.3, noise=(.10, .10)))):
        o = judge(*world(**w)); q = o['families']; a = q['MetricScenes']; print(f"{want:12} | {why} | control sd {a['sd']['dinov2'][0]}, drop {a['drop']['siglip2']['dinov2']}, PanoInfinigen drop {q['PanoInfinigen']['drop']['siglip2']['dinov2']['fit1']}"); r = next((v for k, v in because.items() if why.startswith(k)), {}); assert o['verdict']['siglip2'] == want and r.items() <= o['marks']['siglip2'].items(), (why, o['verdict'], o['marks']['siglip2'], o['state'])
    # each mark at its limit
    mk = lambda d=(.2, .05, .3), r=1.15, sd=.2, m=.0001, b=.2, n=250, h='siglip2': dict(places=n, sd=dict(dinov2=[sd]), share=dict(moge2={f: [1, m, 1] for f in FITS}, dinov2={f: [1, b, 1] for f in FITS}), drop={h: {c: {f: d for f in FITS} for c in ('dinov2', 'g')}}, sd_ratio={h: {c: [r] for c in ('dinov2', 'g')}}); v = lambda M, P, a=.001: verdict(M, P, [mk((a, 0, 0)), mk()], 'siglip2')['verdict']; no = mk((.1, 0, .1999)); off = mk(sd=.2001)
    assert [v(*a) for a in ((mk(), off), (mk((.1999, .05, .3)), off), (mk((.2, .0499, .3)), off), (mk(r=1.1501), off), (mk(), off, 0), (mk(sd=.2001), off), (mk(m=0), off), (mk(n=249), off), (mk(), no), (mk(), mk((.1, 0, .2))), (mk(), mk((.1, 0, .1), b=.1999)), (no, off), (mk((.1, 0, .2)), off), (mk((.1, 0, .1), b=.1999), off), (no, mk()), (no, mk(r=1.1501)), (no, mk(sd=.2001)))] == ['PASS', *['NOT RESOLVED']*4, *['NOT READ']*3, 'NOT RESOLVED', 'PASS', 'PASS', 'KILL', 'NOT RESOLVED', 'NOT RESOLVED', 'NOT RESOLVED', 'KILL', 'KILL']; both = judge(*world(M=dict(vjepa2=.2), P=dict(vjepa2=.2))); assert both['verdict'] == dict(siglip2='PASS', vjepa2='PASS') and both['X19']['siglip2'] == 'prototype' and both['X19']['vjepa2'].startswith('qualifies'); print('marks at their limits ok; two passes give one prototype')
    # the score step on files: one result, no second run, no gap, no leak
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(f'{d}/heads'); _, e, t, H = world(); put(f'{d}/places.jsonl', S); put(f'{d}/ens.jsonl', [dict(id=s['id'], e_ens=float(v)) for s, v in zip(S, e)])
        def save(h, k, learned=('else',), cut=None):
            i = [j for j, s in enumerate(S) if s['fold'] == k][:cut]; np.savez(f'{d}/heads/{h}_f{k}.npz', id=np.array([S[j]['id'] for j in i]), p=(H[h]+t)[i]+np.array([-.2, -.1, 0, .1, .2])[:, None], t=t[i], learned=np.array(learned))
        [save(h, k) for h in x1.HEADS for k in range(FOLDS)]; os.remove(f'{d}/heads/vjepa2_f3.npz'); said = [stops(score, d, f'{d}/r.json')]; save('vjepa2', 3, cut=-1); said.append(stops(score, d, f'{d}/r.json')); save('vjepa2', 3, [next(s['scene'] for s in S if s['fold'] == 3)]); said.append(stops(score, d, f'{d}/r.json')); save('vjepa2', 3); r = jl(f'{d}/ens.jsonl'); put(f'{d}/ens.jsonl', r[1:]); said.append(stops(score, d, f'{d}/r.json')); put(f'{d}/ens.jsonl', r); assert not os.path.exists(f'{d}/r.json')
        o = score(d, f'{d}/r.json'); assert o['verdict'] == dict(siglip2='PASS', vjepa2='KILL') and o['X19'] == dict(siglip2='prototype', vjepa2='closed') and json.load(open(f'{d}/r.json'))['verdict'] == o['verdict']; said.append(stops(score, d, f'{d}/r.json')); print('score step refuses:', ' | '.join(said))
    print('ok')


def main(argc, *argv):
    c = argv[1] if argc > 1 else ''
    if c == 'places':
        places(*argv[2:5])
    elif c in ('feats', 'ens'):
        dict(feats=feats, ens=ens)[c](*argv[2:4])
    elif c == 'member':                  # called by `ens`
        member(*argv[2:5])
    elif c == 'heads':
        heads(*argv[2:4], [int(k) for k in argv[4].split(',')])
    elif c == 'check':
        S = gather(argv[2])[0]; print('all there:', len(S), 'places', counts(S), len(x1.HEADS)*FOLDS*SEEDS, 'heads, none has seen the places it is asked about')
    elif c == 'score':
        assert argv[4:] == ('reviewed',), 'on hold until the code is reviewed and committed'; print(json.dumps(score(*argv[2:4]), indent=1))
    elif c == 'selftest':
        selftest()
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
