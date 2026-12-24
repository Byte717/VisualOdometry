"""Does any C1 training, stop or gate site show the same place as an evaluation image? Two independent searches over full views (v0): look-alikes by MoGe-2's encoder, and every pair by SIFT points.
Large files go to WORK = /freespace/local/$USER/c1_overlap, results to <out>. Steps, in order:
  python c1_overlap.py prep   <c1 family dirs, comma separated> <out>   (CPU) items.jsonl, evaluation photos as JPEG, SIFT of all photos
  python c1_overlap.py embed  <out>       (GPU) encoder tokens of the whole photo and of three square crops; then runs search
  python c1_overlap.py search <out>       (GPU, resumable) 20 nearest training views of each query (two ways of centring), and point matches of each query with every real training view and 2,000 synthetic ones (as a control)
  python c1_overlap.py verify <out>       (CPU) fundamental matrix (USAC) for every candidate -> pairs.jsonl
  python c1_overlap.py report <out>       hit rates on known pairs, false hits on synthetic worlds, flagged pairs per evaluation set
  python c1_overlap.py street <out>       (CPU) Argoverse 2 only: city and position of every frame -> av2_city.jsonl; how often the point check finds the same street in two drives; which gate and stop drives share a street with a training drive -> av2_gate_distance.jsonl
  python c1_overlap.py posters <out>      (CPU, 5 min) ARKitScenes only: views of different homes that show the same flat object (the scanning team's printed posters) -> ark_posters.jsonl, sheets/ark_posters.jpg
  python c1_overlap.py sheet  <out> <near|sift|file> <set> <first> <count> <png>     evaluation photo left, training view right
Queries: every evaluation photo; and known pairs ('ctl'), one frame of up to 150 sites of each training family and up to 100 photos of each evaluation set, searched among training views plus their own set."""
import collections
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

VO = os.environ.get('VO', f"/common/users/{os.environ['USER']}/vo"); WORK = f"/freespace/local/{os.environ['USER']}/c1_overlap"
SETS = {'NYUv2': 'mb', 'KITTI': 'mb', 'ETH3D': 'mb', 'iBims-1': 'mb', 'DDAD': 'mb', 'DIODE': 'mb', 'HAMMER': 'mb', 'zedd': 'g1', 'rellis': 'g1', 'fiord': 'g1'}
LOCKED, SYN = ('delivery_area', 'pipes', 'terrace'), ('CARLA', 'PanoInfinigen', 'Hypersim', 'TartanAirV2')
S, S0, TOP = 1200, 500, 20
H = lambda x: hashlib.sha256(('ov:'+x).encode()).hexdigest()
FLAG = lambda r: r['inl'] >= 18 and r['inl'] >= .4*r['raw'] and r['cells'] >= 6      # rule already used to join MetricScenes folders (prep_ms.py)


def items(out):
    return [json.loads(os.path.expandvars(x)) for x in open(f'{out}/items.jsonl')]


def ev_job(a):
    s, r = a; p = f"{WORK}/ev/{s}__{r['npz'][:-4]}.jpg"
    if not os.path.exists(p):
        im = np.load(f"{VO}/data/{SETS[s]}/{s}/{r['npz']}")['rgb']; k = 700/max(im.shape[:2]); im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im; cv2.imwrite(p, im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    return dict(id=r['id'], fam=s, scene=f"frames {int(r['id'].split('/')[1])//50*50}" if s == 'DDAD' else r['scene'], role='eval', p=p)      # DDAD: numbered frame by frame, scenes are runs of 50 or 100


def sift(a):
    p, f = a; g = cv2.imread(p, 0); m = np.full(g.shape, 255, np.uint8); m[int(.88*len(g)):] = 0 if f == 'Argoverse2' else 255       # the car's bonnet carries a logo that would match in every drive
    q, d = cv2.SIFT_create(S, contrastThreshold=.02).detectAndCompute(g, m); K, D = np.zeros((S, 2), np.float32), np.zeros((S, 128), np.float16)
    if d is not None and len(q):   # RootSIFT, strongest points first
        i = np.argsort([-x.response for x in q])[:S]; K[:len(i)] = np.array([x.pt for x in q], np.float32)[i]; D[:len(i)] = np.sqrt(d/np.maximum(d.sum(1, keepdims=True), 1e-6))[i]
    return K, D


def prep(dirs, out):
    import train_c1
    os.makedirs(f'{WORK}/ev', exist_ok=True); os.makedirs(out, exist_ok=True); I = [dict(id=r['id'], fam=r['family'], scene=r['scene'], role=r['role'], p=r['p']) for r in train_c1.load(dirs) if r['v'] == 0]; n = len(I)
    with ProcessPoolExecutor(16) as e:
        E = [(s, r) for s, d in SETS.items() for r in map(json.loads, open(f'{VO}/data/{d}/{s}/index.jsonl'))]; assert not any(k in r['id'] for _, r in E for k in LOCKED); I += e.map(ev_job, E, chunksize=16)
        K, D = np.lib.format.open_memmap(f'{WORK}/kp.npy', 'w+', np.float32, (len(I), S, 2)), np.lib.format.open_memmap(f'{WORK}/desc.npy', 'w+', np.float16, (len(I), S, 128))
        for i, (k, d) in enumerate(e.map(sift, [(r['p'], r['fam']) for r in I], chunksize=32)):
            K[i], D[i] = k, d
    c = collections.defaultdict(dict); [c[r['fam']].setdefault(r['scene'], []).append(i) for i, r in enumerate(I)]
    for f, s in c.items():
        if f in SETS:              # known pairs of an evaluation set: photos of scenes with at least two photos
            q = sorted((i for v in s.values() if len(v) > 1 for i in v), key=lambda i: H(I[i]['id']))[:100]
        else:
            q = [min(v, key=lambda i: H(I[i]['id'])) for _, v in sorted(s.items(), key=lambda a: H(a[0])) if len(v) > 1][:150]
        for i in q:
            I[i]['ctl'] = 1
    open(f'{out}/items.jsonl', 'w').writelines(json.dumps(r).replace(f"/{os.environ['USER']}/", '/$USER/')+'\n' for r in I); print('training views', n, 'evaluation photos', len(I)-n, 'known-pair queries', dict(collections.Counter(r['fam'] for r in I if 'ctl' in r)), flush=True)


def embed(out):
    import torch
    import models
    I = items(out); bb = models.load('moge2').m.encoder.backbone.float(); mu, sd = (torch.tensor(v).view(1, 3, 1, 1).cuda() for v in ((.485, .456, .406), (.229, .224, .225))); X = np.lib.format.open_memmap(f'{WORK}/emb.npy', 'w+', np.float16, (len(I), 4, 4, 1024)); t0 = time.time()

    class Q(torch.utils.data.Dataset):
        def __len__(self):
            return len(I)

        def __getitem__(self, i):
            im = cv2.imread(I[i]['p'])[..., ::-1]; h, w = im.shape[:2]; m = min(h, w); o = [im]+[im[round(a*(h-m)):round(a*(h-m))+m, round(a*(w-m)):round(a*(w-m))+m] for a in (0, .5, 1)]; return torch.from_numpy(np.stack([cv2.resize(x, (448, 448), interpolation=cv2.INTER_AREA) for x in o])).permute(0, 3, 1, 2), i
    with torch.inference_mode():
        for x, i in torch.utils.data.DataLoader(Q(), batch_size=12, num_workers=4):
            with torch.autocast('cuda', torch.float16):
                o = bb.get_intermediate_layers((x.flatten(0, 1).cuda().float()/255-mu)/sd, [17, 23], return_class_token=True)
            X[i.numpy()] = torch.stack([v.float() for p, c in o for v in (p.float().mean(1), c)], 1).view(len(i), 4, 4, 1024).cpu().numpy()
            if int(i[0]) % 2400 == 0:
                print(int(i[0]), round(time.time()-t0), 's', flush=True)
    X.flush(); print('DONE embed', len(I), round(time.time()-t0), 's', flush=True); del bb; search(out)


def search(out):
    import torch
    I = items(out); N = len(I); fam = np.array([r['fam'] for r in I]); tr = np.array([r['fam'] not in SETS for r in I]); nt = int(tr.sum()); assert tr[:nt].all(); t0 = time.time(); L = [f for f in dict.fromkeys(fam)]; nn = torch.nn.functional.normalize; X = torch.from_numpy(np.load(f'{WORK}/emb.npy')).cuda()
    # look-alikes: mean cosine over 4 tokens, best of 4 x 4 crops. 'g': tokens centred on the mean of everything; 'd': on the mean of the photo's own data set, which removes the look of the camera
    def unit(c):
        o = torch.empty_like(X)
        for q in ([np.arange(N)] if c == 'g' else [np.where(fam == f)[0] for f in L]):
            q = torch.from_numpy(q).cuda().split(2000); m = sum(nn(X[a].float(), dim=-1).sum((0, 1)) for a in q); m = m/sum(len(a) for a in q)/4
            for a in q:
                o[a] = (nn(nn(X[a].float(), dim=-1)-m, dim=-1)/2).half()
        return o.flatten(2)
    Q = [i for i in range(N) if not tr[i]]+[i for i in range(N) if tr[i] and 'ctl' in I[i]]; own = lambda i: np.where(fam == fam[i])[0] if not tr[i] and 'ctl' in I[i] else np.zeros(0, int); near = {i: {} for i in Q}
    if os.path.exists(f'{WORK}/near.json'):
        near = {int(k): v for k, v in json.load(open(f'{WORK}/near.json')).items()}
    else:
        for c in 'gd':
            U = unit(c); G = U[:nt].flatten(0, 1).T
            for i in Q:
                s = (U[i] @ G).view(4, nt, 4).float().amax((0, 2)); s[i:i+1] = -1; v, k = s.topk(TOP); near[i][c] = [k.tolist(), [round(x, 3) for x in v.tolist()]]
                if len(own(i)):    # known pairs of an evaluation set: rank of the best photo of the same scene had it been among the training views
                    j = [k for k in own(i) if I[k]['scene'] == I[i]['scene'] and k != i]; b = float((U[i] @ U[j].flatten(0, 1).T).float().max()); near[i][c+'r'] = int((s > b).sum())
            del U, G
        json.dump(near, open(f'{WORK}/near.json', 'w'))
    del X; torch.cuda.empty_cache(); print('look-alikes', round(time.time()-t0), 's', flush=True)
    D = torch.from_numpy(np.load(f'{WORK}/desc.npy')).cuda(); V = D.amax(-1) > 0; K = np.load(f'{WORK}/kp.npy', mmap_mode='r'); print('points on GPU', round(time.time()-t0), 's', flush=True); real = np.where(tr & ~np.isin(fam, SYN))[0]; every = np.concatenate([real, np.sort(np.random.default_rng(0).permutation(np.where(tr & np.isin(fam, SYN))[0])[:2000])])

    def match(i, b, S):            # mutual nearest neighbours with a .8 ratio test
        s = (D[b, :S] @ D[i, :S].T).transpose(1, 2).contiguous(); s.masked_fill_(~V[i, :S][None, :, None], -1); s.masked_fill_(~V[b, :S][:, None], -1); back = s.argmax(1); v, k = s.max(2); s.scatter_(2, k[..., None], -1); w = s.amax(2).float(); v = v.float(); return (torch.gather(back, 1, k) == torch.arange(S, device='cuda')[None]) & (2-2*v < .64*(2-2*w)) & (v > .7), k
    for n in range(0, len(Q), 200):
        f, meta, z = f'{WORK}/cand/{n:05d}.npz', [], [np.zeros((0, 4), np.float32)]
        if os.path.exists(f):
            continue
        for i in Q[n:n+200]:
            J = torch.tensor(near[i]['g'][0]+near[i]['d'][0], device='cuda')
            if fam[i] not in SYN:  # screen with the 500 strongest points: a pair must stand out from what this photo gives by chance; then all 1200
                g = np.concatenate([every, own(i)]); g = torch.from_numpy(g[g != i]).cuda(); c = torch.cat([match(i, b, S0)[0].sum(1) for b in g.split(512)]); m = c >= max(7, 2.5*float(c.float().median())); J = torch.cat([J, g[m][torch.argsort(-c[m])[:60]]])
            for b in torch.unique(J).split(64):
                m, k = match(i, b, S)
                for q in torch.where(m.sum(1) >= 12)[0].tolist():
                    a = m[q].nonzero()[:, 0]; meta.append((i, int(b[q]), len(a))); z.append(np.concatenate([K[i][a.cpu().numpy()], K[int(b[q])][k[q, a].cpu().numpy()]], 1))
        os.makedirs(f'{WORK}/cand', exist_ok=True); np.savez(f+'.tmp.npz', meta=np.array(meta), z=np.concatenate(z)); os.replace(f+'.tmp.npz', f); print(n, 'of', len(Q), 'candidates', len(meta), round(time.time()-t0), 's', flush=True)
    print('DONE search', len(Q), 'queries x', len(every), 'training views', round(time.time()-t0), 's', flush=True)


def usac(x, y):
    n = len(x)
    try:
        F, m = cv2.findFundamentalMat(x, y, cv2.USAC_MAGSAC, 1.5, .9999, 5000)
    except cv2.error:              # OpenCV stops on some degenerate sets
        F, m = cv2.findFundamentalMat(x, y, cv2.FM_RANSAC, 1.5, .999)
    m = np.zeros(n, bool) if m is None else m.ravel()[:n] > 0; k = lambda q: len({(int(u//40), int(v//40)) for u, v in q[m]}); return n, int(m.sum()), min(k(x), k(y)) if m.any() else 0


def check(a):
    i, j, z = a; return i, j, *usac(z[:, :2], z[:, 2:])


def verify(out):
    I, M = items(out), []
    for f in sorted(os.listdir(f'{WORK}/cand')):
        q = np.load(f'{WORK}/cand/{f}'); M += [(int(i), int(j), z) for (i, j, _), z in zip(q['meta'], np.split(q['z'], np.cumsum(q['meta'][:, 2])[:-1]))]
    near = {int(k): v for k, v in json.load(open(f'{WORK}/near.json')).items()}
    with ProcessPoolExecutor(16) as e:
        R = {(i, j): (n, m, c) for i, j, n, m, c in e.map(check, M, chunksize=256)}
    for i, v in near.items():      # every look-alike is listed, with or without point matches
        for j in v['g'][0]+v['d'][0]:
            R.setdefault((i, j), (0, 0, 0))
    with open(f'{out}/pairs.jsonl', 'w') as f:
        for (i, j), (n, m, c) in sorted(R.items(), key=lambda a: -a[1][1]):
            a, b = I[i], I[j]; o = dict(q=a['id'], qset=a['fam'], qscene=a['scene'], t=b['id'], fam=b['fam'], scene=b['scene'], role=b['role'], raw=n, inl=m, cells=c)
            for z in 'gd':
                if j in near[i][z][0]:
                    k = near[i][z][0].index(j); o['rank_'+z], o['cos_'+z] = k, near[i][z][1][k]
            f.write(json.dumps(dict(o, flag=FLAG(o)))+'\n')
    print('pairs', len(R), 'flagged', sum(FLAG(dict(raw=n, inl=m, cells=c)) for n, m, c in R.values()), flush=True)


def city(a):
    import io
    import re
    import pandas as pd
    import prep_video as pv
    l, F = a; b = f'{pv.ROOT}train/{l}/'; c = {m.group(1) for k in pv.ls(b+'map/') for m in [re.search(r'____([A-Z]{3})_city', k)] if m}; P = pd.read_feather(io.BytesIO(pv.get(pv.S3+b+'city_SE3_egovehicle.feather'))); t = P.timestamp_ns.values; o = []
    for f in F:
        q = P.iloc[int(np.abs(t-int(f)).argmin())]; w, x, y, z = q.qw, q.qx, q.qy, q.qz; o.append(dict(id=f'{l}/{f}', scene=l, city='/'.join(sorted(c)), x=round(float(q.tx_m), 2), y=round(float(q.ty_m), 2), yaw=round(float(np.degrees(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))), 1)))
    return o


def two(a):                        # the point check of `search` and `check`, for one named pair, without a GPU
    i, j = a; D, K = np.load(f'{WORK}/desc.npy', mmap_mode='r'), np.load(f'{WORK}/kp.npy', mmap_mode='r'); s = D[i].astype(np.float32) @ D[j].astype(np.float32).T; k, v, b = s.argmax(1), s.max(1), s.argmax(0); n = np.arange(S); s[n, k] = -1; w = s.max(1); g = np.where((b[k] == n) & (2-2*v < .64*(2-2*w)) & (v > .7))[0]
    return dict(zip(('raw', 'inl', 'cells'), usac(np.array(K[i][g]), np.array(K[j][k[g]])))) if len(g) > 7 else dict(raw=len(g), inl=0, cells=0)


def street(out):
    ix = {r['id']: i for i, r in enumerate(items(out)) if r['fam'] == 'Argoverse2'}; I = items(out); p = f'{out}/av2_city.jsonl'; L = collections.defaultdict(list); [L[k.split('/')[0]].append(k.split('/')[1]) for k in ix]
    with ProcessPoolExecutor(8) as e:
        if not os.path.exists(p):
            open(p, 'w').writelines(json.dumps(r)+'\n' for o in e.map(city, sorted(L.items())) for r in o)
        C = [r for r in map(json.loads, open(p)) if r['id'] in ix]; X = np.array([[r['x'], r['y'], r['yaw']] for r in C]); c, l = np.array([r['city'] for r in C]), np.array([r['scene'] for r in C]); d = np.hypot(X[:, None, 0]-X[None, :, 0], X[:, None, 1]-X[None, :, 1]); d[(c[:, None] != c[None]) | (l[:, None] == l[None])] = np.inf; t = np.abs((X[:, None, 2]-X[None, :, 2]+180) % 360-180)
        g = np.random.default_rng(0).integers(len(C), size=(9000, 2)); T = {'another city': [(a, b) for a, b in g if c[a] != c[b]][:4000]}; [T.setdefault(f'{w}, {lo} to {hi} m', np.argwhere(np.triu((d >= lo) & (d < hi) & m)).tolist()) for w, m in (('same way', t < 25), ('opposite way', t > 155), ('crossing', (t >= 25) & (t <= 155))) for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 40))]
        for k, v in T.items():
            f = [FLAG(r) for r in e.map(two, [(ix[C[a]['id']], ix[C[b]['id']]) for a, b in v], chunksize=16)]; print(k, 'pairs', len(v), 'found %.3f' % np.mean(f), 'pairs of drives', len({(l[a], l[b]) for a, b in v}), flush=True)
    ro = np.array([I[ix[r['id']]]['role'] for r in C]); print('drives by city and role', dict(sorted(collections.Counter(f'{a} {b}' for a, b, _ in set(zip(c, ro, l))).items())))
    for q in ('gate', 'stop'):
        for m in (10, 30, 100):
            n = (d[:, ro == 'train'] < m).any(1) & (ro == q); h = ((d < m) & (t < 25))[:, ro == 'train'].any(1) & (ro == q); print(q, 'drives', len(set(l[ro == q])), f'with a training frame of another drive within {m} m:', len(set(l[n])), 'same way:', len(set(l[h])))
    tr = np.flatnonzero(ro == 'train'); e = d[:, tr]; j = e.argmin(1); B = {}
    for a in np.flatnonzero(ro != 'train'):
        if l[a] not in B or e[a, j[a]] < B[l[a]]['nearest_train_m']:
            B[l[a]] = dict(scene=str(l[a]), role=str(ro[a]), city=str(c[a]), nearest_train_m=round(float(e[a, j[a]]), 1), nearest_train_scene=str(l[tr[j[a]]]))
    open(f'{out}/av2_gate_distance.jsonl', 'w').writelines(json.dumps(b)+'\n' for _, b in sorted(B.items(), key=lambda a: (a[1]['role'], a[1]['nearest_train_m'])))


def poster(z):
    A, X, n, K, sc, a = z[0], z[1], z[2], np.load(f'{WORK}/kp.npy', mmap_mode='r'), z[3], z[4]; o = []
    for b0 in range(a+1, len(A), 64) if n[a] >= 12 else ():      # strongest 400 points, mutual nearest and ratio .8, one plane (homography)
        bs = np.arange(b0, min(b0+64, len(A))); s = np.einsum('ik,bjk->bij', X[a][:n[a]], X[bs], optimize=True); p = np.partition(s, -2, axis=2)[:, :, -2:]; j = s.argmax(2); ok = (np.take_along_axis(s.argmax(1), j, 1) == np.arange(n[a])) & (2-2*p[:, :, 1] < .64*(2-2*p[:, :, 0]))
        for k in np.flatnonzero((ok.sum(1) >= 12) & (sc[bs] != sc[a])):
            _, m = cv2.findHomography(K[A[a], :n[a]][ok[k]], K[A[bs[k]]][j[k][ok[k]]], cv2.USAC_MAGSAC, 4., maxIters=2000, confidence=.999)
            if m is not None and m.sum() >= max(12, .5*ok[k].sum()):
                o.append((a, int(bs[k])))
    return o


def pinit(*a):
    global PZ; PZ = a


def pjob(a):
    return poster(PZ+(a,))


def posters(out):
    I = items(out); A = [i for i, r in enumerate(I) if r['fam'] == 'ARKitScenes']; X = np.load(f'{WORK}/desc.npy', mmap_mode='r')[A][:, :400].astype(np.float32); sc = np.array([I[i]['scene'] for i in A]); G, seen, C = collections.defaultdict(set), set(), []
    with ProcessPoolExecutor(16, initializer=pinit, initargs=(A, X, (np.abs(X).sum(2) > 0).sum(1), sc)) as e:
        for a, b in (x for r in e.map(pjob, range(len(A)), chunksize=4) for x in r):
            G[a].add(b); G[b].add(a)
    for s in G:
        q, c = [s], set()
        while q:
            z = q.pop(); q += [] if z in c or z in seen else G[z]; c |= {z}-seen
        seen |= c; C += [sorted(c, key=lambda i: -len(G[i]))] if c else []
    C.sort(key=len, reverse=True); R = [dict(I[A[i]], group=g, links=len(G[i])) for g, c in enumerate(C) for i in c]; open(f'{out}/ark_posters.jsonl', 'w').writelines(json.dumps({k: r[k] for k in ('id', 'scene', 'role', 'group', 'links')})+'\n' for r in R)
    print('groups', [len(c) for c in C]); [print(q, 'views with a shared object', sum(r['role'] == q for r in R), 'of', sum(I[i]['role'] == q for i in A), 'homes', len({r['scene'] for r in R if r['role'] == q}), 'of', len({I[i]['scene'] for i in A if I[i]['role'] == q})) for q in ('train', 'stop', 'gate')]; o = []
    for r in [r for c in range(len(C)) for r in [r for r in R if r['group'] == c][::max(1, len(C[c])//8)][:9]]+[r for r in R if r['role'] == 'gate']:
        im = cv2.imread(r['p']); k = 230/max(im.shape[:2]); im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); c = np.full((250, 236, 3), 255, np.uint8); c[18:18+im.shape[0], :im.shape[1]] = im; cv2.putText(c, f"{r['scene']} {r['role']} {r['links']}", (2, 12), 0, .4, (0, 0, 0), 1, cv2.LINE_AA); o.append(c)
    o += [np.full((250, 236, 3), 255, np.uint8)]*(-len(o) % 9); os.makedirs(f'{out}/sheets', exist_ok=True); cv2.imwrite(f'{out}/sheets/ark_posters.jpg', np.vstack([np.hstack(o[k:k+9]) for k in range(0, len(o), 9)]))


def report(out):
    I = items(out); P = [json.loads(x) for x in open(f'{out}/pairs.jsonl')]; key = {(r['fam'], r['id']): r for r in I}; near = {(I[int(k)]['fam'], I[int(k)]['id']): v for k, v in json.load(open(f'{WORK}/near.json')).items()}; by = collections.defaultdict(list); [by[p['qset'], p['q']].append(p) for p in P]; T = collections.defaultdict(list)
    for (f, q), v in by.items():
        if 'ctl' in key[f, q]:
            s = [p for p in v if p['fam'] == f and p['scene'] == p['qscene']]; w = [p for p in v if p['fam'] != f and p['fam'] not in SETS and (f in SYN or p['fam'] in SYN)]; r = [min((p['rank_'+z] for p in s if 'rank_'+z in p), default=99) if f not in SETS else near[f, q].get(z+'r', 99) for z in 'gd']; T[f].append((r[0] == 0, r[0] < TOP, r[1] < TOP, any(p['flag'] for p in s), min(r) < TOP or any(p['flag'] for p in s)))
    print('KNOWN PAIRS: share of queries whose own site is found\nset  n  nearest(g)  top20(g)  top20(d)  points flag  any of these')
    for f, v in T.items():
        print(f, len(v), *np.mean(v, 0).round(2))
    print('\nEVALUATION PHOTOS: flagged pairs with each training family (synthetic families cannot be true)'); C = collections.Counter((p['qset'], p['fam']) for p in P if p['flag'] and p['qset'] in SETS and p['fam'] not in SETS); [print(k, n) for k, n in sorted(C.items())]
    for t in (12, 15, 18, 25):
        x = [p for p in P if p['qset'] in SETS and p['fam'] not in SETS and p['inl'] >= t and p['inl'] >= .4*p['raw'] and p['cells'] >= 6]; print('inliers >=', t, 'synthetic', sum(p['fam'] in SYN for p in x), 'real', sum(p['fam'] not in SYN for p in x))


def sheet(out, kind, s, first, count, png):
    """'near': closest look-alikes from the real families, spread evenly over the evaluation scenes, no pair of scenes twice. 'sift': most inliers, one per pair of scenes. A file name: pairs from that file."""
    I = items(out); key = {(r['fam'], r['id']): r['p'] for r in I}; P = [json.loads(x) for x in open(kind if os.path.exists(kind) else f'{out}/pairs.jsonl')]; P = [p for p in P if (s == 'all' or p['qset'] == s) and (p['fam'] not in SETS or os.path.exists(kind))]; seen, W = collections.Counter(), []
    if kind == 'near':
        P = sorted((p for p in P if ('cos_g' in p or 'cos_d' in p) and p['fam'] not in SYN), key=lambda p: -max(p.get('cos_g', 0), p.get('cos_d', 0))); cap = max(1, -(-(int(first)+int(count))//len({p['qscene'] for p in P})))
    for p in P:
        k = (p['qscene'], p['fam'], p['scene'])
        if os.path.exists(kind) or (k not in seen and (kind != 'near' or seen[p['qscene']] < cap)):
            W.append(p); seen[k] += 1; seen[p['qscene']] += 1
    W = W[int(first):int(first)+int(count)]; o = []; open(png.rsplit('.', 1)[0]+'.jsonl', 'w').writelines(json.dumps(p)+'\n' for p in W)      # the pairs looked at
    for n, p in enumerate(W):
        c = np.full((250, 640, 3), 255, np.uint8)
        for x, q in ((0, (p['qset'], p['q'])), (320, (p['fam'], p['t']))):
            im = cv2.imread(key[q]); k = min(316/im.shape[1], 220/im.shape[0]); im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); c[28:28+im.shape[0], x:x+im.shape[1]] = im
        cv2.putText(c, f"{int(first)+n} {p['q'][-24:]} | {p['fam'][:16]} {p['scene'][-18:]} {p['role']}", (2, 11), 0, .38, (0, 0, 0), 1, cv2.LINE_AA); cv2.putText(c, f"inliers {p['inl']}/{p['raw']} cos {p.get('cos_g', '-')} {p.get('cos_d', '-')}", (2, 24), 0, .38, (0, 0, 200), 1, cv2.LINE_AA); o.append(c)
    o += [np.full((250, 640, 3), 255, np.uint8)]*(-len(o) % 3); cv2.imwrite(png, np.vstack([np.hstack(o[k:k+3]) for k in range(0, len(o), 3)]))


def main(argc, *argv):
    cv2.setNumThreads(1); {f.__name__: f for f in (prep, embed, search, verify, street, posters, report, sheet)}[argv[1]](*argv[2:]); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
