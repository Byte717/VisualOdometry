"""Independent chain check of C1. Reads only. usage: python chk_c1.py <out json>"""
import collections, hashlib, json, os, sys
import cv2, numpy as np, torch
VO = os.environ['VO']; U = os.environ['USER']; sys.path.insert(0, f'{VO}/code/ra'); os.chdir(f'{VO}/code/ra')
import models, train_c1 as t, c1_panel
from train_scale import Branch
T = f'/freespace/local/{U}/train/c1'; D = ','.join(f'{T}/{x}' for x in ('ark', 'av2', 'ca', 'hs', 'pi', 'ta', 'ms1', 'ms2')); SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
H = lambda x: hashlib.sha256(x.encode()).hexdigest(); L = lambda p: [json.loads(x) for x in open(p)]; out = {}
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 24), b''): h.update(c)
    return h.hexdigest()
for r in ('b0', 'b1', 'b2'):
    a, b = f'{T}/runs/{r}/best.pt', f'{VO}/results/r4/c1/{r}/best.pt'; print('weights', r, 'local == shared', sha(a) == sha(b), 'local best.json', open(f'{T}/runs/{r}/best.json').read(), 'shared', open(f'{VO}/results/r4/c1/{r}/best.json').read(), flush=True)
# roles and disjoint sites
R = t.load(D); S = collections.defaultdict(set); [S[r['role']].add((r['g'], r['scene'])) for r in R]; print('site overlap train/gate', len(S['train'] & S['gate']), 'train/stop', len(S['train'] & S['stop']), 'gate/stop', len(S['gate'] & S['stop']), {k: len(v) for k, v in S.items()})
I = collections.defaultdict(set); [I[r['role']].add(r['id']) for r in R]; print('id overlap', len(I['train'] & I['gate']), len(I['train'] & I['stop']), len(I['gate'] & I['stop']))
A = {(r['id'], r['v']): r for r in R if r['role'] != 'train'}; g = {b: {(r['id'], r['v']): r for r in L(f'{VO}/results/r4/c1/{b}/gate.jsonl')} for b in ('b0', 'b1', 'b2')}
print('gate.jsonl keys == views with role gate/stop', all(set(x) == set(A) for x in g.values()), 'roles equal', all(x[k]['role'] == A[k]['role'] for x in g.values() for k in A), 'e_old == index e', all(x[k]['e_old'] == A[k]['e'] for x in g.values() for k in A), flush=True)
F = collections.defaultdict(set)
for r in R: F[hashlib.sha256(open(r['p'], 'rb').read()).hexdigest()].add((r['role'], r['g'], r['scene']))
print('identical view files shared by train and gate/stop', sum(len({x[0] for x in v}) > 1 for v in F.values()), 'views', len(R), flush=True)
# picks
P = []
for j, s in enumerate(SETS): P += [(s, r) for r in sorted(L(f'{VO}/data/mb/{s}/index.jsonl'), key=lambda r: H(r['id']))[:9 if j < 4 else 8]]
fam = sorted({r['g'] for r in R}); Q = []
for j, f in enumerate(fam): Q += sorted([r for r in R if r['role'] == 'gate' and r['v'] == 0 and r['g'] == f], key=lambda r: H(r['id']))[:9 if j < 4 else 8]
assert not any(k in r['id'] for _, r in P for k in ('delivery_area', 'pipes', 'terrace')); print('picked', len(P), len(Q), flush=True)
m = models.load('moge2'); rows = []
for s, r in P:
    z = np.load(f"{VO}/data/mb/{s}/{r['npz']}"); d = m.predict(z['rgb'], None)['depth']; gt = z['depth'].astype(np.float64); d = cv2.resize(d, gt.shape[::-1], interpolation=cv2.INTER_NEAREST) if d.shape != gt.shape else d; k = np.isfinite(gt) & (gt > 0) & np.isfinite(d) & (d > 0); a, b = d[k].astype(np.float64), gt[k]
    rows.append(dict(set=s, id=r['id'], e=float(np.median(np.log(a/b))), med_pred=float(np.median(a)), med_true=float(np.median(b)), share_farther=float(np.mean(a > b))))
print('frozen baseline done', flush=True)
def bench(b):
    o = []
    for s, r in P:
        x = torch.from_numpy(c1_panel.prep(np.load(f"{VO}/data/mb/{s}/{r['npz']}")['rgb'])).cuda().permute(2, 0, 1)[None].float()/255
        with torch.inference_mode(), torch.autocast('cuda', torch.float16): h = float(b(x, t.TOK))
        with torch.inference_mode(): f = float(b(x, t.TOK))
        o.append((h, f))
    return np.array(o)
b = Branch(m.m); b.eval(); base, gb = bench(b), t.infer(b, Q); new, gn = {}, {}
for r in ('b0', 'b2'):
    t.put(b, f'{T}/runs/{r}'); new[r], gn[r] = bench(b), t.infer(b, Q)
stored = {r: {(s, x['id']): x for s in SETS for x in L(f'{VO}/results/r4/c1/{r}/panel/{s}.jsonl')} for r in ('b0', 'b2')}
e0 = np.array([stored['b0'][q['set'], q['id']]['e_old'] for q in rows]); mine = np.array([q['e'] for q in rows]); f = lambda d: 'mean |diff| %.5f max %.5f mean diff %.5f' % (abs(d).mean(), abs(d).max(), d.mean())
print('BENCH e_old mine vs stored', f(mine-e0)); [print('   ', q['set'], q['id'], '%.4f %.4f' % (q['e'], v)) for q, v in zip(rows, e0) if abs(q['e']-v) > .003]
for r in ('b0', 'b2'):
    st = np.array([stored[r][q['set'], q['id']]['e_new'] for q in rows])
    print('BENCH e_new', r, 'same path', f(e0+new[r][:, 0]-base[:, 0]-st), '| 32 bit', f(e0+new[r][:, 1]-base[:, 1]-st), '| all mine', f(mine+new[r][:, 0]-base[:, 0]-st), 'mean |e| stored %.4f mine %.4f' % (abs(st).mean(), abs(mine+new[r][:, 0]-base[:, 0]).mean()))
    gs = np.array([g[r][q['id'], 0]['e_new'] for q in Q]); ge = np.array([q['e'] for q in Q]); print('GATE  e_new', r, f(ge+gn[r]-gb-gs), 'mean |e| old %.4f stored %.4f mine %.4f' % (abs(ge).mean(), abs(gs).mean(), abs(ge+gn[r]-gb).mean()))
print('SIGN: e, median predicted depth, median true depth, share of pixels predicted too far'); w = sorted(rows, key=lambda q: q['e']); [print('  ', q['set'], q['id'], '%.4f %.3f %.3f %.3f' % (q['e'], q['med_pred'], q['med_true'], q['share_farther'])) for q in (w[0], w[len(w)//4], w[len(w)//2], w[3*len(w)//4], w[-1])]
out = dict(rows=[dict(q, e_stored=float(a), **{f'd_{r}': float(new[r][i, 0]-base[i, 0]) for r in new}) for i, (q, a) in enumerate(zip(rows, e0))], gate=[dict(id=q['id'], fam=q['g'], e=q['e'], **{f'd_{r}': float(gn[r][i]-gb[i]) for r in gn}) for i, q in enumerate(Q)]); json.dump(out, open(sys.argv[1], 'w')); print('CHECK DONE')
