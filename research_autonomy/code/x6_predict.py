"""Claim 1: the predictions of the five models at the truth cells of every photo. Plan: experiments/X6_claim1/PROTOCOL.md, sections 2, 4, 9 and 10. Prints counts, sizes and hashes, never an error or a depth.
usage: python x6_predict.py hashes <out json>                                                       checkpoints and code of the five models, for the SLOT of section 2 and the slot `hashes`
       python x6_predict.py slots <out json> <date> <table jsonl> <ruler_tau.json> <hashes json>    puts the outputs of "hashes", "x6_table.py make" and "x6_tau.py tau" into the one slots file of x6_score.py, which then asks everything that needs no prediction
       python x6_predict.py run <commit> <slots json> <table jsonl> <out dir> <model> <kinds>       one model; needs the registered plan (registered() below), and slots and ruler file as they are in that commit. Run it again after a crash: only missing predictions are made
       python x6_predict.py join <table jsonl> <out dir> <kinds>                                    all five models -> <out dir>/predictions.jsonl for x6_score.py, and hashes.json
       python x6_predict.py rehearse <out dir> <model> <DDAD or Argoverse 2 folder> [...]           the same path on two exposed photos per folder, in the sizes of the fresh photos; then "join" with the kinds it prints
       python x6_predict.py selftest
<kinds>: five times <kind>=<bands dir>,<work dir>, as for x6_table.py. One model per process, their package names clash.
<out dir>/<model>.jsonl: one line per photo and input (main, camera, wide, straightened): photo, input, hash (of the model), table (SHA-256), shape, fov, cells (1,728 float32 in base64: the map at the truth pixels, nan elsewhere). Photos without truth are not run; "join" gives them e = null.
A map that has not the photo's shape, or no usable value, stops the run and names model and photo. Nothing is ever resized."""
import base64
import collections
import hashlib
import importlib.metadata
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

import x6_score as score
import x6_table as table_
from depth_guard import BadDepth, repair_unidepth, require

ROOT, HERE = table_.ROOT, os.path.dirname(os.path.abspath(__file__)); PLAN = 'experiments/X6_claim1/PROTOCOL.md'
BASE = os.environ.get('VO', f"/common/users/{os.environ.get('USER', '')}/vo"); EXPOSED = ('data/mb/DDAD', 'data/g2/av2')      # the only photos of "rehearse"
MODELS = score.MODELS[:5]                      # Depth Pro 2 giant is left out (section 9a)
UTILS = 'third_party/utils3d_moge_pinned'; WHERE = {      # as in models.py: checkpoint, files, folders of code
    'moge2': ('microsoft/moge-2-vitl', '*.pt', ('third_party/moge_pinned', UTILS)), 'metricanything_pointmap': ('yjh001/metricanything_student_pointmap', '*.pt', ('metric-anything/models/student_pointmap', UTILS)), 'foundationgeo': ('mxliu-hku/FoundationGeo-1.1', '*.pt', ('FoundationGeo', UTILS)),
    'unidepth_v2': ('lpiccinelli/unidepth-v2-vitl14', '[cm]*.*', ('UniDepth',)), 'unik3d': ('lpiccinelli/unik3d-vitl', '[cm]*.*', ('UniK3D',))}
OWN = ('models.py', 'depth_guard.py', 'x6_predict.py', 'x6_score.py', 'x6_table.py'); LIBS = ('torch', 'torchvision', 'numpy', 'opencv-python', 'opencv-python-headless', 'timm', 'transformers', 'xformers', 'einops', 'safetensors', 'huggingface-hub')
need, sha = table_.need, table_.sha


# ---- which model, which code
def big_sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def stamp(model):
    """Every file a prediction depends on, with its SHA-256, the library versions, and one hash over all of it."""
    import glob
    repo, pat, dirs = WHERE[model]; W = sorted(glob.glob(f"{BASE}/weights/hf/hub/models--{repo.replace('/', '--')}/snapshots/*/{pat}")); need(len(W) == (1 if pat == '*.pt' else 2), f'{model}: {len(W)} checkpoint files'); F = {f'{repo}/{os.path.basename(p)}': big_sha(p) for p in W}
    for d in dirs:
        P = sorted(os.path.join(a, f) for a, _, N in os.walk(f'{BASE}/code/{d}') for f in N if f.endswith(('.py', '.json', '.yaml', '.yml'))); need(P, f'{model}: no code in {d}'); F.update({f'{d}/{os.path.relpath(p, f"{BASE}/code/{d}")}': sha(p) for p in P})
    F.update({f: sha(f'{HERE}/{f}') for f in OWN if os.path.exists(f'{HERE}/{f}')}); V = {}
    for k in LIBS:
        try:
            V[k] = importlib.metadata.version(k)
        except importlib.metadata.PackageNotFoundError:
            pass
    V['python'] = sys.version.split()[0]; return dict(hash=hashlib.sha256(json.dumps([F, V], sort_keys=True).encode()).hexdigest(), files=F, versions=V)


def hashes(out):
    S = {m: stamp(m) for m in MODELS}
    with open(out, 'x') as f:
        json.dump(S, f, indent=1)
    [print(m, s['hash'], '|', len(s['files']), 'files | checkpoint', *[v for k, v in s['files'].items() if k.endswith(('.pt', '.safetensors'))]) for m, s in S.items()]


def slots(out, day, table, tau, hashes_):
    """One file for "run" and x6_score.py. Nothing is counted or computed here: tau and cut bands from the ruler file, places and draw units from <table>.slots.json, hashes from "hashes". The lead compares it with the plan before both are committed."""
    need(re.fullmatch(r'20\d\d-[01]\d-[0-3]\d', day), 'the date of the registration, as 2027-01-31'); need(not os.path.exists(out), f'{out} exists'); T, R, H = (json.load(open(p)) for p in (table+'.slots.json', tau, hashes_)); need(R['verdict'] == 'RUN ALLOWED', 'the ruler file says NO RUN: '+'; '.join(R['why']))
    for k in ('detector', 'truth_code'):
        need(T[k] == R[k], f'{k}: the photo table and the ruler file differ')
    S = dict(registered=day, seed=score.SEED, detector=R['detector'], depth_pro_2_giant='left out', hashes={m: H[m]['hash'] for m in MODELS}, table_sha256=T['table_sha256'], tau_file=os.path.relpath(os.path.realpath(tau), os.path.realpath(ROOT)), tau_sha256=sha(tau), sets={s: dict(x, **T['sets'][s]) for s, x in R['slots'].items()})
    for s, x in R['slots'].items():
        need(x['cut_bands'] == T['sets'][s]['cut_bands'], f'{s}: the cut bands of the photo table and of the ruler file differ')
    with open(out+'.part', 'w') as f:
        json.dump(S, f, indent=1)
    score.listed(out+'.part', table); os.replace(out+'.part', out); print(json.dumps(S, indent=1)); print('SHA-256', sha(out))


def load(name, st):
    import models
    m = models.load(name)
    if name == 'unidepth_v2':
        repair_unidepth(m.m)                   # does nothing if models.py has done it
    real = os.path.realpath; code, own = real(f'{BASE}/code')+'/', real(HERE); used = {real(f) for x in list(sys.modules.values()) for f in [getattr(x, '__file__', None) or ''] if os.path.isabs(f) and f.endswith('.py')}; known = {real(f'{code}{k}') for k in st['files']}|{f'{own}/{k}' for k in OWN}; odd = sorted(f for f in used if f.startswith((code, own+'/')) and f not in known); need(not odd, f'{name} uses code that is not hashed: {odd[:3]}'); return m


# ---- the gate
def git(commit, path):
    p = subprocess.run(['git', '-C', ROOT, 'show', f'{commit}:./{path}'], capture_output=True); need(p.returncode == 0, f'commit {commit} has no {path}, or {ROOT} is no git folder'); return p.stdout


def registered(commit):
    """The plan carries REGISTERED and a date (REGISTERED 2027-01-31) in the named commit, no SLOT is left, and plan and code here are those of the commit. Returns the plan's text."""
    need(re.fullmatch('[0-9a-f]{7,40}', commit), 'name the commit by its hash'); b = git(commit, PLAN); need(open(f'{ROOT}/{PLAN}', 'rb').read() == b, 'PROTOCOL.md here is not the one of the commit'); t = b.decode()
    need('NOT REGISTERED' not in t and re.search(r'\bREGISTERED,? 20\d\d-[01]\d-[0-3]\d\b', t), 'PROTOCOL.md does not carry the word REGISTERED with a date. No model may see a fresh photo'); n = len(re.findall(r'\bSLOTs?\b', t)); need(n == 0, f'PROTOCOL.md still has {n} SLOTs')
    for f in OWN:
        need(not os.path.exists(f'{HERE}/{f}') or open(f'{HERE}/{f}', 'rb').read() == git(commit, f'code/{f}'), f'{f} here is not the one of the commit')
    return t


def committed(commit, path):
    """A file of the hand-over is the one of the commit."""
    b = open(path, 'rb').read(); p = os.path.relpath(os.path.realpath(path), os.path.realpath(ROOT)); need(p[:2] != '..', f'{path} lies outside of {ROOT}'); need(git(commit, p) == b, f'{p} here is not the one of the commit')


# ---- prediction
def jobs(R):
    """Table rows with truth -> (input, row): the cut without and with camera, the wide and the straightened photo without. Motorway photos only without camera."""
    return [(i, r) for r in R if r['truth'] for i in {'cut': ('main',) if r['motorway'] else ('main', 'camera')}.get(r['input'], (r['input'],))]


def paths(r, D):
    k = next(k for k, (s, i) in table_.KINDS.items() if (s, i) == (r['set'], r['input'])); return f"{D[k][0]}/{r['photo']}.npz", f"{D[k][1]}/{r['photo']}.png"


def truth(r, D):
    p = paths(r, D)[0]; need(sha(p) == r['cells_sha256'], f"{r['photo']} ({r['input']}): the truth cells are not those of the table")
    with np.load(p) as z:
        return z['d'].astype(float), z['u'].astype(float), z['v'].astype(float)


def one(m, name, inp, r, D):
    """The map of one photo, read at the pixel of each truth cell."""
    p = paths(r, D)[1]; at = f"{r['photo']} ({r['set']}, input {inp})"; need(sha(p) == r['image_sha256'], f'{at}: the photo is not that of the table'); x = cv2.imread(p); w, h = r['wh']; need(x is not None and x.shape == (h, w, 3), f'{at}: the photo has another size than the table'); d, u, v = truth(r, D)
    try:
        o = m.predict(np.ascontiguousarray(x[:, :, ::-1]), np.array(r['K'], np.float32) if inp == 'camera' else None); y = require(o['depth'], (h, w), name, at)
    except BadDepth as e:
        e.where = at; raise
    k = np.isfinite(d); c = np.full(d.shape, np.nan, '<f4'); c[k] = y[np.clip(np.round(v[k]).astype(int), 0, h-1), np.clip(np.round(u[k]).astype(int), 0, w-1)]; return dict(shape=[h, w], fov=round(float(o['fov_x']), 3), cells=base64.b64encode(c.tobytes()).decode())


def kept(path):
    """Finished lines. A line that a crash cut off is removed."""
    if not os.path.exists(path):
        return []
    b = open(path, 'rb').read(); n = b.rfind(b'\n')+1
    if n < len(b):
        os.truncate(path, n); print('one unfinished line removed')
    return [json.loads(x) for x in b[:n].splitlines()]


def predict(m, name, h, table, out, D):
    """Makes what is missing. Stops if lines from another model, code or table are there."""
    R = table_.rows_of(table); t = sha(table); os.makedirs(out, exist_ok=True); path = f'{out}/{name}.jsonl'; have = kept(path); J = jobs(R); names = {(r['photo'], i) for i, r in J}
    need(all((x['hash'], x['table']) == (h, t) for x in have), f'{path} holds predictions of another model, code or table'); done = {(x['photo'], x['input']) for x in have}; need(len(done) == len(have) and done <= names, f'{path} holds lines that are double or not asked for'); t0 = time.time(); n = 0; sizes = collections.Counter()
    with open(path, 'a') as f:
        for i, r in J:
            if (r['photo'], i) in done:
                continue
            f.write(json.dumps(dict(photo=r['photo'], input=i, hash=h, table=t, **one(m, name, i, r, D)))+'\n'); f.flush(); os.fsync(f.fileno()); n += 1; sizes['%d x %d' % tuple(r['wh'])] += 1
            if n % 100 == 0:
                print(name, n, 'of', len(J)-len(done), round((time.time()-t0)/n, 2), 's each', flush=True)
    print(f"{name}: {len(J)} predictions wanted, {len(done)} were there, {n} made now in {time.time()-t0:.0f} s; photo sizes {dict(sizes)}; {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**(30 if sys.platform == 'darwin' else 20):.1f} GB memory; SHA-256 {sha(path)}")


def run(commit, slots, table, out, name, *kinds):
    """The one run. Everything that can stop x6_score.py without a prediction is asked first."""
    need(name in MODELS, f'models: {", ".join(MODELS)}'); D = table_.split(kinds, table_.KINDS, 2); t = registered(commit); committed(commit, slots); S = score.listed(slots, table)[0]; committed(commit, f"{ROOT}/{S['tau_file']}"); [need(S[k] in t, f'the SHA-256 of the {w} ({k}) does not stand in PROTOCOL.md') for k, w in (('table_sha256', 'photo table'), ('tau_sha256', 'ruler file'))]; need(S['depth_pro_2_giant'] == 'left out', 'Depth Pro 2 giant cannot be run here'); st = stamp(name); need(st['hash'] == S['hashes'][name], f'{name}: checkpoint, code or libraries are not those of the SLOT'); need(st['hash'] in t, f'{name}: its hash does not stand in PROTOCOL.md'); predict(load(name, st), name, st['hash'], table, out, D)


def join(table, out, *kinds):
    """All five models -> the errors in the form x6_score.py reads. Cells are joined over the models by photo_e(). e = null without truth."""
    D = table_.split(kinds, table_.KINDS, 2); R = table_.rows_of(table); t = sha(table); J = jobs(R); P, H = {}, {}
    for m in MODELS:
        need(os.path.exists(f'{out}/{m}.jsonl'), f'no predictions of {m}'); b = open(f'{out}/{m}.jsonl').read(); need(b.endswith('\n'), f'{m}: the last line is not finished'); L = [json.loads(x) for x in b.splitlines()]; H[m] = {x['hash'] for x in L}; need(len(H[m]) == 1 and {x['table'] for x in L} == {t}, f'{m}: lines of another table, or of two versions of the model'); H[m] = H[m].pop()
        P[m] = {(x['photo'], x['input']): x for x in L}; want = {(r['photo'], i) for i, r in J}; need(len(P[m]) == len(L) and P[m].keys() == want, f'{m}: {len(want-P[m].keys())} predictions are missing, {len(L)-len(want & P[m].keys())} too many')
    path = f'{out}/predictions.jsonl'; need(not os.path.exists(path), f'{path} exists'); O = []
    for r in R:
        inputs = {'cut': ('main',) if r['motorway'] else ('main', 'camera', *['to40']*(r['set'] == 'TruckScenes'))}.get(r['input'], (r['input'],)); d = truth(r, D)[0] if r['truth'] else None
        for i in inputs:
            q = {m: np.frombuffer(base64.b64decode(P[m][r['photo'], 'main' if i == 'to40' else i]['cells']), '<f4').reshape(d.shape).astype(float) for m in MODELS} if r['truth'] else dict.fromkeys(MODELS); E = score.photo_e(np.where(d < 40, d, np.nan) if i == 'to40' and r['truth'] else d, q, r['truth']); O += [dict(photo=r['photo'], model=m, input=i, e=e, hash=H[m]) for m, e in E.items()]
    table_.put(path, O); names = [r['photo'] for r in R if r['input'] == 'cut']; X = score.read(path, names, H); json.dump(dict(table=t, models=H, files={f: sha(f'{out}/{f}') for f in [f'{m}.jsonl' for m in MODELS]+['predictions.jsonl']}), open(f'{out}/hashes.json', 'w'), indent=1)
    print(f'{len(O)} lines, read back by x6_score.py. Photos with a value / listed, by input:', {i: f'{int(np.isfinite(E[:, :5]).all(1).sum())} / {int((~np.isinf(E[:, :5])).all(1).sum())}' for i, E in X.items()}); print('SHA-256', sha(path))


# ---- exposed photos
SIZES = (('Wanderland', (1516, 1137), (800, 800), 1), ('TruckScenes', (816, 612), (1980, 943), 1), ('Wanderland', (380, 285), (800, 800), 0), ('Wanderland', (760, 570), (800, 800), 1))      # set, cut, wide original, lens given a little off; straightened is 508 x 381


def grid(z, wh):
    """A centred piece of an exposed photo in the wanted size, its K, and its laser truth on the 48 x 36 cells: the nearest point of each cell."""
    a, g, K = z['rgb'], z['depth'], z['K'].astype(float); H, W = a.shape[:2]; w, h = wh; s = min(W/w, H/h); cw, ch = round(w*s), round(h*s); x0, y0 = (W-cw)//2, (H-ch)//2; img = cv2.resize(a[y0:y0+ch, x0:x0+cw], wh, interpolation=cv2.INTER_AREA if s > 1 else cv2.INTER_CUBIC); sx, sy = w/cw, h/ch
    C = np.array([[K[0, 0]*sx, 0, (K[0, 2]-x0+.5)*sx-.5], [0, K[1, 1]*sy, (K[1, 2]-y0+.5)*sy-.5], [0, 0, 1]]); y, x = np.nonzero(np.isfinite(g) & (g > .5) & (g < 80)); d = g[y, x]; u, v = (((x+.5)*W/g.shape[1]-x0)*sx-.5), (((y+.5)*H/g.shape[0]-y0)*sy-.5); k = (u > -.5) & (u < w-.5) & (v > -.5) & (v < h-.5); d, u, v = d[k], u[k], v[k]
    c = ((v+.5)*36/h).astype(int)*48+((u+.5)*48/w).astype(int); o = np.lexsort((d, c)); o = o[np.r_[True, np.diff(c[o]) > 0]] if len(o) else o; G = np.full((3, 1728), np.nan, np.float32); G[:, c[o]] = d[o], u[o], v[o]; return img, C, G.reshape(3, 36, 48)


def panel(out, folders):
    """Two photos of each folder, a third and two thirds into its list, in the layout of the real run: five kinds of cut and the table. Made once."""
    ok = {f'{os.path.realpath(BASE)}/{p}' for p in EXPOSED}; need(folders and all(os.path.realpath(p) in ok for p in folders), f'rehearse takes only {" and ".join(EXPOSED)}'); D = {k: (f'{out}/{k}', f'{out}/{k}') for k in table_.KINDS}; t = f'{out}/table.jsonl'
    if os.path.exists(t):
        return t, D
    [os.makedirs(a, exist_ok=True) for a, _ in D.values()]; O = []; N = [(p, r) for p in folders for X in [table_.rows_of(f'{p}/index.jsonl')] for r in (X[len(X)//3], X[2*len(X)//3])]
    for j, (p, r) in enumerate(N):
        s, cut, wide, _ = SIZES[j % len(SIZES)]
        with np.load(f"{p}/{r['npz']}") as f:
            z = {k: f[k] for k in ('rgb', 'depth', 'K')}
        for inp, wh in (('cut', cut), ('wide', wide), *[('straightened', (508, 381))]*(s == 'Wanderland')):
            q = dict(photo=f'exposed{j}', input=inp, set=s, motorway=False); a, b = paths(q, D); img, K, G = grid(z, wh); cv2.imwrite(b, img[:, :, ::-1]); np.savez(a, d=G[0], u=G[1], v=G[2]); O.append(dict(q, truth=bool(np.isfinite(G[0]).mean() >= .1), K=K.tolist(), wh=list(wh), image_sha256=sha(b), cells_sha256=sha(a)))
    table_.put(t+'.part', O); os.replace(t+'.part', t); return t, D


def rehearse(out, name, *folders):
    need(name in MODELS, f'models: {", ".join(MODELS)}'); t, D = panel(out, folders); st = stamp(name); predict(load(name, st), name, st['hash'], t, f'{out}/predictions', D); print(' '.join(['then: join', t, f'{out}/predictions', *(f'{k}={a},{b}' for k, (a, b) in D.items())]).replace(BASE, '$VO'))      # no account name in a log


# ---- made-up data
class Fake:
    """Depth = a number that names the pixel, so that a wrong pixel or a wrong photo is seen."""
    def __init__(self, k=1., bad=None, far=np.inf):
        self.k, self.bad, self.n, self.far = k, bad, 0, far

    def predict(self, rgb, K=None):
        self.n += 1; h, w = rgb.shape[:2]; d = (self.k*(1+np.arange(h)[:, None]*w+np.arange(w))+(0 if K is None else 7)).astype(np.float32)*float(rgb[0, 0, 0]); d = np.where(d < self.far, d, 9*d).astype(np.float32); return dict(depth={None: d, 'thin': d[:, :1], 'turned': d.T, 'empty': np.full_like(d, np.nan), 'zero': 0*d}[self.bad if self.n > 5 else None], fov_x=60.)


def selftest():
    def fine(f, *a):
        x, said = table_.quiet(f, *a); assert not isinstance(x, str), x; return said

    def stops(why, f, *a, kind=SystemExit):
        x = None
        try:
            x = table_.quiet(f, *a)[0]                                     # quiet() returns the text of a STOP
        except kind as e:
            x = str(e)
        assert isinstance(x, str) and why in x, (why, x); return x
    global ROOT, HERE, BASE, stamp, load
    with tempfile.TemporaryDirectory() as d:
        # a small world in the layout of the real run: photos with one grey value, truth = the value the made-up model gives there, times a known factor
        g = np.random.default_rng(0); REST = [x for x in MODELS if x != 'moge2']; D = {k: (f'{d}/{k}/b', f'{d}/{k}/w') for k in table_.KINDS}; [os.makedirs(x) for v in D.values() for x in v]; R = []
        for j, (s, inp, moto) in enumerate([(s, i, False) for s, i in table_.KINDS.values()]+[('TruckScenes', 'cut', True), ('TruckScenes', 'cut', False)]):
            r = dict(photo={5: 'way', 6: 'dark'}.get(j, s), input=inp, set=s, motorway=moto, truth=j != 6, K=[[50, 0, 31.5], [0, 50, 23.5], [0, 0, 1]], wh=[64, 48]); a, b = paths(r, D); c = 20+j; cv2.imwrite(b, np.full((48, 64, 3), (201, 202, c), np.uint8)); u, v = g.uniform(-.5, 63.49, (36, 48)).astype(np.float32), g.uniform(-.5, 47.49, (36, 48)).astype(np.float32); u[0, 0], v[0, 0] = 63.5, 47.5
            t = (1+np.clip(np.round(v), 0, 47)*64+np.clip(np.round(u), 0, 63)).astype(float)*c/1000; t[5] = np.nan; np.savez(a, d=t, u=u, v=v); R.append(dict(r, image_sha256=sha(b), cells_sha256=sha(a)))
        T = f'{d}/table'; table_.put(T, R); K = [f'{k}={a},{b}' for k, (a, b) in D.items()]; out = f'{d}/out'; assert len(jobs(R)) == 8 and [i for i, r in jobs(R) if r['photo'] == 'way'] == ['main']
        # crash in the middle, half a line, then only the missing ones
        real = os.fsync; m = Fake(1/1000); n = [0]

        def crash(_):
            n[0] += 1
            if n[0] == 3:
                raise KeyboardInterrupt
        os.fsync = crash; stops('', predict, m, 'moge2', 'h', T, out, D, kind=KeyboardInterrupt); os.fsync = real; f = f'{out}/moge2.jsonl'; b = open(f).read(); assert m.n == 3 == len(b.splitlines()); open(f, 'a').write('{"photo": "way", "inp'); said = fine(predict, m, 'moge2', 'h', T, out, D); assert 'one unfinished line removed' in said and '3 were there, 5 made now' in said and m.n == 8 and open(f).read().startswith(b) and len(kept(f)) == 8; fine(predict, m, 'moge2', 'h', T, out, D); assert m.n == 8
        for j, x in enumerate(REST):
            fine(predict, Fake((1+.1*(j+1))/1000, far=35 if x == 'unik3d' else np.inf), x, 'h'+x, T, out, D)
        stops('another model, code or table', predict, m, 'moge2', 'other', T, out, D); open(T+'2', 'w').write(open(T).read()+'\n'); open(T+'2', 'w').write(json.dumps(R[0])+'\n'); stops('another model, code or table', predict, m, 'moge2', 'h', T+'2', out, D); assert m.n == 8
        said = fine(join, T, out, *K); E = {(r['photo'], r['model'], r['input']): r['e'] for r in table_.rows_of(f'{out}/predictions.jsonl')}; assert len(E) == 5*(4+4+1+3) and all(e is None for (p, _, _), e in E.items() if p == 'dark') and all((e is None) == (p == 'dark') for (p, _, _), e in E.items())
        e = E['Wanderland', 'moge2', 'main']; assert abs(e) < 1e-6 and all(np.isclose(E[p, q, i], np.log(1+.1*(j+1)), atol=1e-6) for j, q in enumerate(REST) if q != 'unik3d' for p, i in (('Wanderland', 'main'), ('Wanderland', 'wide'), ('Wanderland', 'straightened'), ('TruckScenes', 'to40'), ('way', 'main'))) and E['TruckScenes', 'moge2', 'camera'] > 1e-5
        assert not re.search(r'\d\.\d{3}', said.split('SHA-256')[0]) and json.load(open(f'{out}/hashes.json'))['files']['predictions.jsonl'] == sha(f'{out}/predictions.jsonl'); stops('exists', join, T, out, *K)
        # to40 leaves the far cells out: unik3d is 9 times too far where it says 35 m or more, which is most cells of the whole range and the smaller part under 40 m
        k = np.log(1+.1*(REST.index('unik3d')+1)); assert np.isclose(E['TruckScenes', 'unik3d', 'to40'], k, atol=1e-6) and np.isclose(E['TruckScenes', 'unik3d', 'main'], k+np.log(9), atol=1e-6)
        os.remove(f'{out}/predictions.jsonl'); b = open(f'{out}/unik3d.jsonl').read(); open(f'{out}/unik3d.jsonl', 'w').write(b[:b[:-1].rfind('\n')+1]); stops('unik3d: 1 predictions are missing', join, T, out, *K); open(f'{out}/unik3d.jsonl', 'w').write(b)
        # a wrong map stops, names model and photo, and leaves the earlier lines
        for bad, why in (('thin', 'wrong shape'), ('turned', 'wrong shape'), ('empty', 'no usable value'), ('zero', 'no usable value')):
            x = stops(why, predict, Fake(1, bad), 'unidepth_v2', 'h', T, f'{d}/{bad}', D, kind=BadDepth); assert 'unidepth_v2' in x and 'Photo: Wanderland (Wanderland, input wide)' in x and len(kept(f'{d}/{bad}/unidepth_v2.jsonl')) == 5, x
        p = paths(R[0], D); b = open(p[1], 'rb').read(); cv2.imwrite(p[1], np.zeros((48, 64, 3), np.uint8)); stops('the photo is not that of the table', one, Fake(), 'moge2', 'main', R[0], D); stops('another size', one, Fake(), 'moge2', 'main', dict(R[0], image_sha256=sha(p[1]), wh=[65, 48]), D); open(p[1], 'wb').write(b); stops('truth cells are not those', one, Fake(), 'moge2', 'main', dict(R[0], cells_sha256='0'), D)
        # UniDepthV2's padding: sizes inside the allowed ratios get none, all others go through the makers' function
        import types
        u = types.ModuleType('made_up_net'); sys.modules['made_up_net'] = u; u.get_paddings = lambda hw, r: ('old', hw); u.Net = type('Net', (), {'__module__': 'made_up_net'}); repair_unidepth(u.Net()); f = u.get_paddings; repair_unidepth(u.Net()); assert u.get_paddings is f and u.get_paddings((285, 380), (.66, 2.)) == ((0, 0, 0, 0), (285, 380)) and u.get_paddings((100, 380), (.66, 2.))[0] == 'old'
        # rehearsal: only the two exposed folders, also through a link; same layout as the real run
        BASE = f'{d}/vo'; bad = f'{d}/fresh'; os.makedirs(bad); keep = stamp, load; stamp, load = lambda n: dict(hash='h'+n), lambda n, st: Fake(1+.01*MODELS.index(n))
        for p in EXPOSED:
            os.makedirs(f'{BASE}/{p}'); table_.put(f'{BASE}/{p}/index.jsonl', [dict(id=i, npz=f'{i}.npz') for i in range(6)]); [np.savez(f'{BASE}/{p}/{i}.npz', rgb=np.full((51, 102, 3), 9, np.uint8), depth=np.full((51, 102), 5., np.float32), K=np.array([[60., 0, 50], [0, 60, 25], [0, 0, 1]])) for i in range(6)]
        os.symlink(bad, f'{BASE}/data/mb/link'); X = [f'{BASE}/{p}' for p in EXPOSED]
        for a in ((bad,), (f'{BASE}/data/mb/link',), (X[0], bad), ()):
            stops('rehearse takes only', rehearse, f'{d}/r', 'moge2', *a); assert not os.path.exists(f'{d}/r')
        os.rename(X[1], X[1]+'_'); os.symlink(bad, X[1]); stops('rehearse takes only', rehearse, f'{d}/r', 'moge2', *X); os.remove(X[1]); os.rename(X[1]+'_', X[1])      # an exposed name that leads to other photos
        for q in MODELS:
            said = fine(rehearse, f'{d}/r', q, *X)
        said = fine(join, *said.split('then: join ')[1].split()); assert "'main': '4 / 4'" in said and "'to40': '1 / 1'" in said, said; Q = {(r['photo'], r['input']): r for r in table_.rows_of(f'{d}/r/table.jsonl')}; assert {tuple(r['wh']) for r in Q.values()} == {(1516, 1137), (816, 612), (380, 285), (760, 570), (800, 800), (1980, 943), (508, 381)} and len(Q) == 11
        stamp, load = keep
        # the gate: a real git folder
        ROOT = f'{d}/repo/research_autonomy'; HERE = f'{ROOT}/code'; os.makedirs(f'{ROOT}/experiments/X6_claim1'); os.makedirs(HERE); [open(f'{HERE}/{f}', 'w').write(f) for f in OWN[2:]]; G = lambda *a: subprocess.run(['git', '-C', f'{d}/repo', '-c', 'user.name=x', '-c', 'user.email=x', '-c', 'commit.gpgsign=false', *a], check=True, capture_output=True, text=True).stdout.strip(); G('init', '-q'); good = '> **REGISTERED 2027-01-31.** Before every slot is filled.\nhash: hmoge2\n'

        def commit(t):
            open(f'{ROOT}/{PLAN}', 'w').write(t); G('add', '-A'); G('commit', '-q', '--allow-empty', '-m', 'x'); return G('rev-parse', 'HEAD')
        c = commit(good); assert registered(c) == good and registered(c[:8]) == good; stops('by its hash', registered, 'HEAD'); stops('has no', registered, 'abcdef1')
        for t, why in (('> **DRAFT, NOT REGISTERED.** the word "REGISTERED" with a date\n', 'does not carry'), (good+'NOT REGISTERED\n', 'does not carry'), (good.replace(' 2027-01-31', ''), 'does not carry'), (good.replace('REGISTERED', 'registered'), 'does not carry'), (good+'tau: SLOT\n', 'still has 1 SLOTs'), (good+'the SLOTs of 5\n', 'still has 1 SLOTs')):
            stops(why, registered, commit(t))
        c = commit(good); open(f'{ROOT}/{PLAN}', 'a').write(' '); stops('is not the one of the commit', registered, c); commit(good+'more\n'); stops('is not the one of the commit', registered, c); c = commit(good); open(f'{HERE}/x6_score.py', 'a').write('#'); stops('x6_score.py here is not', registered, c); open(f'{HERE}/x6_score.py', 'w').write('x6_score.py'); open(f'{HERE}/models.py', 'w').write('new'); stops('commit', registered, c)
        s, u = f'{ROOT}/slots.json', f'{ROOT}/tau.json'; S = dict(depth_pro_2_giant='left out', hashes=dict(moge2='hmoge2', unik3d='hunik3d'), tau_file='tau.json', table_sha256='tab1', tau_sha256='tau1'); open(s, 'w').write('slots'); open(u, 'w').write('tau'); draft = good; good += 'table tab1, ruler tau1\n'; c = commit(good); seen, called = score.listed, []; stamp, load = lambda n: dict(hash='h'+n), lambda n, st: called.append(n) or Fake(1.); score.listed = lambda s, t: (S, 0, 0); fine(run, c, s, T, f'{d}/real', 'moge2', *K); assert called == ['moge2'] and len(kept(f'{d}/real/moge2.jsonl')) == 8
        stops('its hash does not stand', run, c, s, T, f'{d}/no', 'unik3d', *K); S['hashes']['moge2'] = 'x'; stops('not those of the SLOT', run, c, s, T, f'{d}/no', 'moge2', *K); S['hashes']['moge2'] = 'hmoge2'; stops('models:', run, c, s, T, f'{d}/no', 'depthpro', *K); w = commit(good+'SLOT\n'); stops('still has', run, w, s, T, f'{d}/no', 'moge2', *K)
        # slots and ruler file must be those of the commit, and the plan must name the ruler file and the table
        c = commit(good); no = lambda why, c=c, s=s: stops(why, run, c, s, T, f'{d}/no', 'moge2', *K)
        for p, x in ((s, 'slots'), (u, 'tau')):
            open(p, 'w').write('new'); no(f'{os.path.basename(p)} here is not the one of the commit'); open(p, 'w').write(x)
        open(f'{d}/s_', 'w').write('slots'); no('lies outside', s=f'{d}/s_'); open(f'{ROOT}/late', 'w').write('slots'); no('has no late', s=f'{ROOT}/late'); os.remove(f'{ROOT}/late'); no('photo table (table_sha256) does not stand in PROTOCOL.md', commit(good.replace('tab1', 'tab2'))); no('ruler file (tau_sha256) does not stand in PROTOCOL.md', commit(good.replace('tau1', 'tau2'))); fine(run, commit(good), s, T, f'{d}/real', 'moge2', *K); assert called == ['moge2']*2; called.pop(); good = draft; score.listed = seen; commit(good); stops('No such file', run, G('rev-parse', 'HEAD'), f'{ROOT}/none', T, f'{d}/no', 'moge2', *K, kind=FileNotFoundError); assert called == ['moge2'] and not os.path.exists(f'{d}/no'); stamp, load = keep
        # the slots file: only copied, and nothing is written if two parts differ or x6_score.py refuses
        ROOT = f'{d}/repo/research_autonomy'; t, h, R = f'{ROOT}/tau.json', f'{d}/h.json', dict(verdict='RUN ALLOWED', why=[], detector='x', truth_code='v', slots=dict(Wanderland=dict(tau_total=.02, cut_bands=['16-30']), TruckScenes=dict(tau_total=.01, cut_bands=[]))); C = dict(table_sha256='t', detector='x', truth_code='v', sets=dict(Wanderland=dict(places=9, cut_bands=['16-30']), TruckScenes=dict(places=8, cut_bands=[])))
        w = lambda p, x: json.dump(x, open(p, 'w')); w(t, R); w(h, {m: dict(hash='h'+m, files={}) for m in MODELS}); w(T+'.slots.json', C); score.listed = lambda s, t: need('"seed": 20261223' in open(s).read(), 'refused'); fine(slots, f'{d}/s', '2027-01-31', T, t, h); S = json.load(open(f'{d}/s')); assert S == dict(registered='2027-01-31', seed=20261223, detector='x', depth_pro_2_giant='left out', hashes={m: 'h'+m for m in MODELS}, table_sha256='t', tau_file='tau.json', tau_sha256=sha(t), sets=dict(Wanderland=dict(tau_total=.02, cut_bands=['16-30'], places=9), TruckScenes=dict(tau_total=.01, cut_bands=[], places=8)))
        stops('exists', slots, f'{d}/s', '2027-01-31', T, t, h); stops('the date', slots, f'{d}/s2', 'soon', T, t, h); w(t, dict(R, verdict='NO RUN', why=['tau'])); stops('NO RUN: tau', slots, f'{d}/s2', '2027-01-31', T, t, h); w(t, dict(R, detector='y')); stops('detector', slots, f'{d}/s2', '2027-01-31', T, t, h); w(t, dict(R, slots=dict(R['slots'], TruckScenes=dict(cut_bands=['2-5'])))); stops('the cut bands', slots, f'{d}/s2', '2027-01-31', T, t, h)
        w(t, R); score.listed = lambda s, t: need(False, 'refused'); stops('refused', slots, f'{d}/s2', '2027-01-31', T, t, h); assert not os.path.exists(f'{d}/s2'); score.listed = seen
    print('predictions: ok')


def main(argc, *argv):
    if argv[1:] == ('selftest',):
        selftest(); return 0
    f = {'hashes': (hashes, 1, 1), 'slots': (slots, 5, 5), 'run': (run, 10, 10), 'join': (join, 7, 7), 'rehearse': (rehearse, 3, 9)}.get(argv[1] if argc > 1 else ''); need(f and f[1] <= argc-2 <= f[2], 'see the usage lines at the top of this file'); f[0](*argv[2:]); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
