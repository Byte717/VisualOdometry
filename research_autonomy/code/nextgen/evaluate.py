"""X38 (NEXTGEN) evaluation layer. One model, public or a trained student, on the benchmark photos or on dev panels.
Built on code/x22/run.py and code/x25/run.py, which are imported, not copied: same photo lists, loader, cut, truth, e and record format.
Layout: this file sits in <code>/nextgen/ next to x22/, x25/, x16/, models.py (research_autonomy/code/ in the repo, $VO/code/ra/ on the cluster); x22, x25, models
and cutouts are always taken from <code>, never from $VO/code/x22; anything else stops with a message (layout()). $VO is still needed for the photos and the pinned MoGe.
Frames: W the whole stored photo; L the loader's cut (benchmarks: MoGe's evaluation loader at x22's sizes; panels: the steps of code/recenter.py at the panel's own size).
Cameras: U none; K the true one; J on DIODE only, 1,336 by 1,321 px (D139; K stays the published 1,321); X focal x1.10 on W of every 20th photo (positive control, as X22).
Model spec: a models.py name (moge2, metricanything_pointmap, foundationgeo, unidepth_v2, unik3d, moge2_vitb, depthpro2_h, ...) or
            student:<checkpoint>[:<arch>]  a MoGe-2-architecture student; --key=ema (default) or --key=model picks the weights (weights() below):
              train_student.py checkpoints/NNNNNNNN.pt  {model: raw weights, ema: {decay, shadow}, model_config, step, ...}: ema -> ema.shadow, model -> model;
              train_student.py ema_model.pt  {model_config, model: EMA weights}: --key=ema only (it holds no raw weights);
              flat files {ema | ema_model | model: state dict}; 'module.' / '_orig_mod.' prefixes and 'n_averaged' are removed.
              <checkpoint> may also be a workspace or a checkpoints/ folder, or <folder>/latest: the file named in checkpoints/latest.txt.
            <arch>: vitl | vitb | vits (model_config read from the public MoGe-2 file of that size) or a .json model config; not needed when the checkpoint holds 'model_config'.
Photos: bench:<list.json>   x22/x25 list {set: [[id, place], ...]} of the seven benchmarks
        dev:<manifest.json>[:<role>]   written by prep_dev.py; role rank | report | all (default all)
        panel:<dir>[:<set name>]   one panel (index.jsonl {id, family, scene, npz}; npz rgb, depth m with 0 = none, K px); places = scene
        (an index row may instead name the photo's own files: {rgb, depth (.pfm/.npy), depth_min, depth_max, K or null}; without K: frame W, camera U only)
usage: python evaluate.py <spec> <photos> <out dir> [--frames=W,L] [--cams=U,K,J,X] [--level=top|mid|low] [--key=ema] [--name=<label>] [--part=<i>/<n>]
       python evaluate.py <spec> --smoke [--key=ema]       a made-up picture; opens no photo; runs on CPU when there is no GPU
Writes <out>/<name>_<i>.jsonl, one line per photo, frame and camera, picking up where it stopped (a photo counts only with all its lines), and <out>/<name>.meta.json.
Line = X22 record (set id place model frame cam fed tokens fov fov_true last e n n_truth q [e_in n_in]) + level, rel, d1, al, rel_c, d1_c, cov, bf1, bf1_r1, bf1_r2, bf1_r3.
  e = median ln(pred/true) over the scored mask (X22's score, called as is); rel = raw AbsRel; d1 = share with max(p/t, t/p) < 1.25; al = AbsRel after per-photo median
  scaling p*exp(-e) (uses the truth: diagnostic only); rel_c, d1_c = the same for p*exp(.0407) (lets the judge score 'MoGe-2 + .0407' on AbsRel and d1);
  cov = measured share of the truth frame; bf1 = MoGe-2's boundary F1 (mean over radii 1, 2, 3 of moge/test/metrics.py boundary_f1), only where cov >= .5.
Truth is used for scoring only."""
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)       # research_autonomy/code here, $VO/code on the cluster
CONST, DENSE, RADII = .0407, .5, (1, 2, 3)
ARCH = dict(vitl='microsoft/moge-2-vitl', vitl_normal='microsoft/moge-2-vitl-normal', vitb='microsoft/moge-2-vitb-normal', vits='microsoft/moge-2-vits-normal')
X = X25 = None


def layout(code=CODE):
    """The files of the repo layout this file needs, next to nextgen/: research_autonomy/code/ in the repo, $VO/code/ra/ on the cluster. A clear error otherwise."""
    need = dict(x22=f'{code}/x22/run.py', x25=f'{code}/x25/run.py', models=f'{code}/models.py', depth_guard=f'{code}/depth_guard.py', cutouts=f'{code}/x16/cutouts.py')
    miss = [f'{k} ({p})' for k, p in need.items() if not os.path.isfile(p)]
    if miss: raise ImportError(f'evaluate.py must sit in <code>/nextgen/, where <code> is research_autonomy/code (repo) or $VO/code/ra (cluster) and holds x22/, x25/, x16/, '
                               f'models.py and depth_guard.py; it sits in {HERE}, and these are missing: {", ".join(miss)}. Deploy nextgen/ with that tree.')
    return need


def harness():
    """x22/run.py (X) and x25/run.py of this tree (layout()), wherever $VO/code/x22 points: x25's own load of '$VO/code/x22/run.py' is sent to <code>/x22/run.py,
    and models.py and cutouts.py are imported from <code> before x22 asks for them. Both still read $VO (photos in $VO/data, pinned MoGe in $VO/code/third_party)."""
    global X, X25
    if X25 is None:
        need = layout()
        if not os.environ.get('VO'): raise ImportError('$VO is not set: x22/run.py reads the photos from $VO/data and models.py the pinned MoGe code from $VO/code/third_party')
        for p in (f'{CODE}/x16', CODE):
            if p not in sys.path: sys.path.insert(0, p)
        import cutouts, models  # noqa: E401,F401  (cached: x22's own 'import models' gets these)
        for name, mod in (('models', models), ('cutouts', cutouts)):
            if os.path.realpath(mod.__file__) != os.path.realpath(need[name]): raise ImportError(f'{name} was already imported from {mod.__file__}, not {need[name]}')
        real = importlib.util.spec_from_file_location
        importlib.util.spec_from_file_location = lambda name, loc=None, *a, **k: real(name, need['x22'] if name == 'x22_run' else loc, *a, **k)
        try:
            s = real('x25_run', need['x25']); X25 = importlib.util.module_from_spec(s); s.loader.exec_module(X25)
        finally: importlib.util.spec_from_file_location = real
        X = X25.X
        assert os.path.realpath(X.__file__) == os.path.realpath(need['x22']) and X.models is models, (X.__file__, X.models.__file__)
    return X, X25


def device(): return 'cuda' if torch.cuda.is_available() else 'cpu'


def sha(p, n=None):
    with open(p, 'rb') as f: h = hashlib.file_digest(f, 'sha256').hexdigest()
    return h[:n] if n else h


# ---------------------------------------------------------------- metrics
def fit(d, g):
    """The prediction at the truth's size, exactly as X22's score resizes it."""
    return d if d.shape == g.shape else F.interpolate(torch.from_numpy(np.nan_to_num(d))[None, None].float(), g.shape, mode='bilinear', align_corners=False)[0, 0].numpy()


def boundary_f1(p, t, m, radius):
    """moge/test/metrics.py boundary_f1 (MoGe-2/-3), written with shifts instead of utils3d's sliding windows; same pairs, thresholds and weights.
    A pair (centre c, neighbour n within the disc of `radius`, both in m, c at least `radius` from the border) is an edge of a map at threshold t if map[n]/map[c] > 1 + t.
    F1 per t in linspace(.05, .25, 10) over all pairs, then the mean weighted by t. p, t: float32 tensors HxW; m: bool tensor."""
    H, W = p.shape; r = radius; pc, tc, mc = p[r:H-r, r:W-r], t[r:H-r, r:W-r], m[r:H-r, r:W-r]; ts = torch.linspace(.05, .25, 10).tolist(); tp = np.zeros(10); pp = np.zeros(10); gp = np.zeros(10)
    for dy in range(-r, r+1):
        for dx in range(-r, r+1):
            if dx*dx+dy*dy > r*r+1e-5 or (dx == 0 and dy == 0): continue          # the centre itself has ratio 1 and is never an edge
            sl = (slice(r+dy, H-r+dy), slice(r+dx, W-r+dx)); v = mc & m[sl]; pr, gr = p[sl]/pc, t[sl]/tc
            for k, x in enumerate(ts):
                a, b = (pr > 1+x) & v, (gr > 1+x) & v; tp[k] += float((a & b).sum()); pp[k] += float(a.sum()); gp[k] += float(b.sum())
    f = []
    for k in range(10):
        P, R = tp[k]/max(pp[k], 1e-12), tp[k]/max(gp[k], 1e-12); f.append(2*P*R/max(P+R, 1e-12))
    return float(sum(w*x for w, x in zip(ts, f))/sum(ts))


def more(d, g):
    """The new per-photo fields on X22's mask: (truth > 0) & finite prediction > 0."""
    d = fit(d, g); m = (g > 0) & np.isfinite(d) & (d > 0); o = dict(cov=float((g > 0).mean())); keys = ('rel', 'd1', 'al', 'rel_c', 'd1_c', 'bf1', 'bf1_r1', 'bf1_r2', 'bf1_r3')
    if not m.any(): return o | dict.fromkeys(keys)
    p, t = d[m].astype(np.float64), g[m].astype(np.float64); e = float(np.median(np.log(p/t))); c = math.exp(CONST)
    rel = lambda q: float(np.mean(np.abs(q-t)/t)); d1 = lambda q: float(np.mean(np.maximum(q/t, t/q) < 1.25))
    o |= dict(rel=rel(p), d1=d1(p), al=rel(p*math.exp(-e)), rel_c=rel(p*c), d1_c=d1(p*c), bf1=None, bf1_r1=None, bf1_r2=None, bf1_r3=None)
    if o['cov'] >= DENSE:
        dv = device(); P = torch.from_numpy(np.where(m, d, 1).astype(np.float32)).to(dv); T = torch.from_numpy(np.where(m, g, 1).astype(np.float32)).to(dv); Mm = torch.from_numpy(m).to(dv)
        for r in RADII: o[f'bf1_r{r}'] = boundary_f1(P, T, Mm, r)
        o['bf1'] = float(np.mean([o[f'bf1_r{r}'] for r in RADII]))
    return o


def score(d, g, part=None):
    """X22's score (e, n, n_truth, q, e_in, n_in), unchanged, plus the new fields."""
    return harness()[0].score(d, g, part) | more(d, g)


# ---------------------------------------------------------------- models
def moge_v2():
    """MoGeModel of the vendored, pinned MoGe code: $NEXTGEN_MOGE or $VO/code/third_party (the copy models.py loads MoGe-2 from)."""
    root = os.environ.get('NEXTGEN_MOGE') or f'{harness()[0].models.CODE}/third_party'
    want = os.path.realpath(f'{root}/moge_pinned'); old = sys.modules.get('moge')
    if old is not None and not os.path.realpath(old.__file__).startswith(want):
        for k in [k for k in sys.modules if k.split('.')[0] == 'moge']: del sys.modules[k]          # another model's package of this name
    for p in (f'{root}/utils3d_moge_pinned', f'{root}/moge_pinned'):
        if p not in sys.path: sys.path.insert(0, p)
    from moge.model.v2 import MoGeModel
    assert os.path.realpath(sys.modules['moge'].__file__).startswith(want), ('MoGe code from elsewhere', sys.modules['moge'].__file__)
    return MoGeModel


def parse(spec):
    rest = spec[len('student:'):]; head, _, tail = rest.rpartition(':')
    return (head, tail) if head and (tail in ARCH or tail.endswith('.json')) else (rest, None)


def resolve(path):
    """A checkpoint file as given; a workspace or checkpoints/ folder, or <folder>/latest -> the file named in its checkpoints/latest.txt (train_student.py save())."""
    d = path if os.path.isdir(path) else os.path.dirname(path) if os.path.basename(path) == 'latest' and not os.path.exists(path) else None
    if d is None: return path
    for q in (f'{d}/checkpoints/latest.txt', f'{d}/latest.txt'):
        if os.path.isfile(q): return os.path.join(os.path.dirname(q), open(q).read().strip())
    raise FileNotFoundError(f'{path}: no checkpoints/latest.txt or latest.txt there')


def ema_export(ck, path):
    """train_student.py's export_ema file (ema_model.pt): {model_config, model} holding the EMA weights. Known by a marker if the trainer writes one
    (ema=True, kind='ema', ema_export=True), else by its name (ema*.pt) together with the absence of a training state (no optimizer, no EMA dict)."""
    if ck.get('ema') is True or ck.get('kind') == 'ema' or ck.get('ema_export') is True: return True
    return os.path.basename(path).startswith('ema') and isinstance(ck.get('model'), dict) and 'optimizer' not in ck and not isinstance(ck.get('ema'), dict)


def weights(ck, key, path=''):
    """(state dict, where it was read). key 'ema': the EMA export's model, else ema.shadow (train_student.EMA.state_dict), else a flat ema / ema_model dict;
    key 'model': the raw weights (never from an EMA export). DDP's 'module.' and torch.compile's '_orig_mod.' prefixes and AveragedModel's counter are removed."""
    if key not in ('ema', 'model'): raise ValueError(f'--key={key}: use ema or model')
    if ema_export(ck, path):
        if key != 'ema': raise ValueError(f'{path} is the EMA export of train_student.py: it holds the EMA weights only; use --key=ema, or checkpoints/NNNNNNNN.pt for the raw weights')
        sd, at = ck['model'], 'model (EMA export)'
    else:
        sd, at = ck.get(key), key
        if key == 'ema' and sd is None and isinstance(ck.get('ema_model'), dict): sd, at = ck['ema_model'], 'ema_model'
        if isinstance(sd, dict) and isinstance(sd.get('shadow'), dict): sd, at = sd['shadow'], f'{key}.shadow'
    if not isinstance(sd, dict) or not sd or not all(torch.is_tensor(v) for k, v in sd.items() if k != 'n_averaged'):
        raise KeyError(f'no state dict under {key!r} in {path or "the checkpoint"} (it holds {sorted(ck)}' + ('; its ema is None: no EMA was kept' if key == 'ema' and 'ema' in ck and ck['ema'] is None else '') + ')')
    sd = {k: v for k, v in sd.items() if k != 'n_averaged'}
    for p in ('module.', '_orig_mod.'):
        if sd and all(k.startswith(p) for k in sd): sd = {k[len(p):]: v for k, v in sd.items()}
    return sd, at


def config(ck, arch):
    if isinstance(ck.get('model_config'), dict): return ck['model_config'], 'checkpoint'
    if arch is None: raise ValueError('the checkpoint holds no model_config: give student:<path>:<vitl|vitb|vits|config.json>')
    if arch.endswith('.json'): return json.load(open(arch)), f'{arch} sha256 {sha(arch, 16)}'
    p = harness()[0].models.snap(ARCH[arch], '*.pt'); return torch.load(p, map_location='cpu', weights_only=True)['model_config'], f'{p} sha256 {sha(p, 16)}'


def student(spec, key, dev, label):
    """A models.MoGeLike around the student network: predict(), the depth guard, fov and caching are those of the public MoGe-2 runs. Every weight must load (strict)."""
    given, arch = parse(spec); path = resolve(given); ck = torch.load(path, map_location='cpu', weights_only=True); cfg, src = config(ck, arch); sd, at = weights(ck, key, path)
    MoGeModel = moge_v2()
    if cfg['encoder']['backbone'] == 'dinov2_vittiny14':                       # the trainer's test model (--dry); its backbone is registered by train_student.py
        sys.path.insert(0, HERE); import train_student; train_student._register_tiny_backbone()
    net = MoGeModel(**cfg); missing, extra = net.load_state_dict(sd, strict=False)
    if missing or extra: raise ValueError(f'student weights do not fit the architecture: missing {missing[:8]} ({len(missing)}), unexpected {extra[:8]} ({len(extra)})')
    models = harness()[0].models; g = object.__new__(models.MoGeLike); g.m, g.dev, g.key, g.name = net.to(dev).eval(), dev, 'depth', label
    ema = ck.get('ema') if isinstance(ck.get('ema'), dict) else {}
    return g, dict(checkpoint=os.path.abspath(path), given=given, sha256=sha(path), key=key, read=at, weights='EMA' if key == 'ema' else 'raw', ema_decay=ema.get('decay'),
                   config_from=src, config=cfg, parameters=sum(q.numel() for q in net.parameters()), step=ck.get('step'))


def wrap(g):
    """x22/run.py's Model around g: a MoGe-like network runs once per photo for all cameras (the camera enters only afterwards)."""
    X, _ = harness(); m = object.__new__(X.Model); m.g, m.kept, m.once = g, None, isinstance(g, X.models.MoGeLike)
    m.kw = dict(num_tokens=int(g.m.num_tokens_range[1])) if m.once else {}
    if m.once: m.net = g.m.forward; g.m.forward = m.cached
    return m


def build(spec, key='ema', label=None):
    X, _ = harness(); dev = device()
    if spec.startswith('student:'): g, meta = student(spec, key, dev, label); return wrap(g), meta
    if spec in X.SHA and dev == 'cuda': m = X.Model(spec); return m, dict(weights=X.FILE[spec], sha256=X.SHA[spec], checked='by x22 Model')
    g = X.models.load(spec, dev); m = wrap(g); f = X.FILE.get(spec); return m, dict(weights=f, sha256=X.SHA.get(spec), checked='no' if spec not in X.SHA else 'not on cpu')


def at(m, level):
    """x25's token levels: MoGe-like nets by tokens (low 1,200, mid 1,800, top = their most), Uni nets by resolution level (0, 3, 9); others only at top."""
    _, X25 = harness(); t, r = X25.LEVELS[level]
    if m.once: m.kw = dict(num_tokens=t) if t else dict(num_tokens=int(m.g.m.num_tokens_range[1])); return m.kw['num_tokens']
    if hasattr(m.g.m, 'resolution_level'): m.g.m.resolution_level = r; return r
    assert level == 'top', 'token levels exist for MoGe-like and Uni models only'; return None


# ---------------------------------------------------------------- photos
class Bench:
    """The benchmark photos through x25's reader (W and L for all, DIODE W only), plus X22's part kept by the cut for e_in."""
    def __init__(self, path):
        X, X25 = harness(); self.P = X25.Photos(path); self.list = self.P.list; self.memo = {}

    def read(self, job):
        X, _ = harness(); s, k, i, place, ways = self.P.read(job); out = []
        for frame, rgb, d, K in ways:
            part = None
            if frame == 'W':
                H, W = rgb.shape[:2]; q = (s, H, W, *K.ravel().round(3)); part = self.memo.get(q)
                if part is None: part = self.memo[q] = X.inside(K, (H, W), X.SIZE[s][0]/X.SIZE[s][1])
            out.append((frame, rgb, d, K, part))
        return s, k, i, place, out


def read_pfm(path):
    """A PFM file (Pf grey, PF colour): magic, 'W H', scale (< 0 = little-endian), rows stored bottom to top; returned top to bottom, as cv2.imread(path, -1) does."""
    with open(path, 'rb') as f:
        kind = f.readline().strip(); assert kind in (b'Pf', b'PF'), (path, kind)
        dims = f.readline().split()
        while len(dims) < 2: dims += f.readline().split()
        w, h = map(int, dims[:2]); scale = float(f.readline().strip()); c = 3 if kind == b'PF' else 1
        a = np.frombuffer(f.read(), ('<' if scale < 0 else '>')+'f4')
    assert a.size == w*h*c, (path, a.size, w, h, c)
    return np.ascontiguousarray(np.flipud(a.reshape((h, w, c) if c == 3 else (h, w)))).astype(np.float32)


def read_raw(row):
    """A photo listed by its own files (index row with rgb and depth paths, e.g. InSpaceType's NNNN_L.jpg + NNNN.pfm, written by prep_dev.py inspacetype;
    Infinigen2 / ORAD-3D 16-bit PNG, prep_dev.py rawindex): rgb uint8, depth in metres (stored value x depth_scale) with 0 = none (outside (depth_min,
    depth_max] of the row too; a 16-bit PNG's 0 and 65535 = none, the latter being saturation), K (None when the row has none)."""
    from PIL import Image
    rgb = np.asarray(Image.open(row['rgb']).convert('RGB')); p = row['depth']
    if p.endswith('.png'):
        d = np.asarray(Image.open(p)); assert d.dtype == np.uint16, ('16-bit PNG depth expected', p, d.dtype); d = np.where(d == 65535, 0, d).astype(np.float64)
    else: d = read_pfm(p) if p.endswith('.pfm') else np.load(p) if p.endswith('.npy') else None
    assert d is not None and d.ndim == 2, ('depth file', p)
    d = d*float(row.get('depth_scale', 1.)); lo, hi = row.get('depth_min', 0.), row.get('depth_max', np.inf)
    d = np.where(np.isfinite(d) & (d > lo) & (d <= hi), d, 0).astype(np.float32)
    return rgb, d, None if row.get('K') is None else np.array(row['K'], np.float64)


class Panels:
    """Panels of the dev tier. W = the stored photo; L = code/recenter.py's steps (MoGe's loader with the photo's own size).
    An index row points to an npz (rgb, depth, K) or to the photo's own files (rgb, depth[, K]; read_raw). A photo without K gets frame W and camera U only."""
    def __init__(self, sets, frames):
        """sets: {name: dict(panel=<dir or list of dirs>, photos=[[id, place], ...])}; ids must be unique over the dirs of a set."""
        self.list = {s: v['photos'] for s, v in sets.items()}; self.npz = {}; self.memo = {}; self.L = None; self.noK = set()
        for s, v in sets.items():
            ix = {}; assert v.get('panel'), f'{s}: no panel yet (prep_dev.py resolve / family / inspacetype on the cluster)'
            for d in ([v['panel']] if isinstance(v['panel'], str) else v['panel']):
                d = os.path.expandvars(d)
                for r in map(json.loads, open(f'{d}/index.jsonl')):
                    assert r['id'] not in ix, ('id in two panels', s, r['id'])
                    ix[r['id']] = f"{d}/{r['npz']}" if 'npz' in r else r | {k: os.path.join(d, os.path.expandvars(r[k])) for k in ('rgb', 'depth')}
            miss = [i for i, _ in self.list[s] if i not in ix]; assert not miss, (s, len(miss), miss[:3]); self.npz[s] = ix
        if 'L' in frames:                  # as X22's Photos: the pinned loader is imported before any model brings its own 'moge'
            for k in [k for k in sys.modules if k.split('.')[0] == 'moge']: del sys.modules[k]
            import prep_mogeeval as pm
            L = object.__new__(pm.EvalDataLoaderPipeline); L.drop_max_depth = 1000.; L.depth_unit = None; L.max_segments = 100; L.min_seg_area = 1000; L.has_sharp_boundary = False; self.L = L

    def cut(self, i, rgb, d, K):
        h, w = d.shape; k = K.astype(np.float32).copy(); k[0] /= w; k[1] /= h; m = d > 0
        q = self.L._process_instance(dict(filename=i, width=w, height=h, image=rgb, depth=np.where(m, d, 1).astype(np.float32), depth_mask=m, depth_mask_inf=np.zeros_like(m), intrinsics=k))
        assert q.get('label_type') != 'invalid', i; k2 = q['intrinsics'].numpy().astype(np.float64).copy(); k2[0] *= w; k2[1] *= h
        return (q['image'].permute(1, 2, 0).numpy()*255).round().clip(0, 255).astype(np.uint8), np.where(q['depth_mask'].numpy(), q['depth'].numpy(), 0).astype(np.float32), k2

    def read(self, job, frames='WL'):
        X, _ = harness(); s, k = job; i, place = self.list[s][k]; src = self.npz[s][i]
        if isinstance(src, dict): rgb, d, K = read_raw(src)
        else:
            z = np.load(src); rgb = z['rgb']; K = z['K'].astype(np.float64); d = np.where(np.isfinite(z['depth']) & (z['depth'] > 0), z['depth'], 0).astype(np.float32)
        assert rgb.dtype == np.uint8 and rgb.ndim == 3, (s, i)
        if K is not None and not np.isfinite(K).all(): K = None
        H, W = rgb.shape[:2]; part = None
        if K is not None and d.shape == (H, W):
            q = (s, H, W, *K.ravel().round(3)); part = self.memo.get(q)
            if part is None: part = self.memo[q] = X.inside(K, (H, W), W/H)
        ways = [('W', rgb, d, K, part)]
        if K is None: self.noK.add(s)                                          # MoGe's loader needs the camera: no cut, and camera U only (cams_for)
        elif 'L' in frames: assert d.shape == (H, W), ('cut needs the truth at the photo size', s, i); ways.append(('L', *self.cut(i, rgb, d, K), None))
        return s, k, i, place, ways


def photos(arg, frames):
    kind, _, rest = arg.partition(':')
    if kind == 'bench': return Bench(rest)
    if kind == 'dev':
        path, _, role = rest.partition(':'); M = json.load(open(path)); assert M.get('x38_dev_manifest') == 1, 'not a prep_dev.py manifest'
        return Panels({s: v for s, v in M['sets'].items() if role in ('', 'all', v['role'])}, frames)
    if kind == 'panel':
        d, _, name = rest.partition(':'); R = [json.loads(x) for x in open(f'{d}/index.jsonl')]
        return Panels({name or R[0]['family']: dict(panel=d, photos=[[r['id'], r['scene']] for r in R])}, frames)
    raise ValueError(arg)


def source_sha(arg):
    kind, _, rest = arg.partition(':'); p = rest.split(':')[0]; return sha(f'{p}/index.jsonl' if kind == 'panel' else p, 16)


# ---------------------------------------------------------------- run
def cams_for(s, frame, k, K, want):
    X, X25 = harness(); c = {}
    if 'U' in want or K is None: c['U'] = None                               # a photo without a known camera: U only
    if K is None: return c
    if 'K' in want: c['K'] = K
    if 'J' in want and s == 'DIODE' and frame == 'W': c['J'] = X25.lens(K)
    if 'X' in want and frame == 'W' and k % 20 == 0: c['X'] = X.longer(K)
    return c


def rows(m, name, level, job, want):
    X, _ = harness(); s, k, i, place, ways = job; out = []; n = at(m, level)
    for frame, p, g, K, part in ways:
        out += [dict(set=s, id=i, place=place, model=name, frame=frame, cam=c, level=level, fed=list(p.shape[:2]), tokens=n, fov=o['fov_x'], fov_true=None if K is None else X.models.fov_from_K(K, p.shape[1]), last=False, **score(o['depth'], g, part))
                for c, o in m(p, cams_for(s, frame, k, K, want), f'{s} {i} {frame} {level}').items()]
    out[-1]['last'] = True; return out


def resume(path):
    """As X22 and X25: a photo counts as done only with all its lines; a cut-off tail is dropped."""
    if not os.path.exists(path): return set()
    good = []
    for x in open(path).read().split('\n')[:-1]:
        try: good.append(json.loads(x))
        except json.JSONDecodeError: break
    done = {(r['set'], r['id']) for r in good if r['last']}; keep = [r for r in good if (r['set'], r['id']) in done]
    tmp = path+'.tmp'; open(tmp, 'w').write(''.join(json.dumps(r)+'\n' for r in keep)); os.replace(tmp, path); return done


def smoke(spec, key):
    X, _ = harness(); rng = np.random.default_rng(0); y, x = np.mgrid[:375, :1242]; rgb = (np.stack([x/1242*200, y/375*200, (x+y) % 60*3], -1)+rng.normal(0, 8, (375, 1242, 3))).clip(0, 255).astype(np.uint8)
    K = np.array([[721.5, 0, 609.6], [0, 721.5, 172.9], [0, 0, 1]]); m, meta = build(spec, key, 'smoke'); cams = dict(U=None, K=K, X=X.longer(K)); print({k: v for k, v in meta.items() if k != 'config'}, flush=True)
    for _ in range(2): a = time.time(); o = m(rgb, cams, 'made-up'); print(f'U, K and X {time.time()-a:.2f} s on {device()}; middle depth', {c: round(float(np.nanmedian(v['depth'])), 4) for c, v in o.items()}, 'angle', {c: None if v['fov_x'] is None else round(v['fov_x'], 1) for c, v in o.items()}, flush=True)
    g = np.where(rng.random(rgb.shape[:2]) < .6, np.nan_to_num(o['K']['depth'])*np.exp(-.1), 0).astype(np.float32); print('planted error +.1:', {k: v for k, v in score(o['K']['depth'], g).items() if k in ('e', 'rel', 'd1', 'al', 'bf1')}); return 0


def opt(argv, k, d=None): return next((a.split('=', 1)[1] for a in argv if a.startswith(f'--{k}=')), d)


def main(argc: int, *argv: str) -> int:
    if argc < 3: print(__doc__); return 2
    spec = argv[1]; key = opt(argv, 'key', 'ema')
    if argv[2] == '--smoke': return smoke(spec, key)
    harness(); src, out = argv[2], argv[3]; frames = opt(argv, 'frames', 'W,L').split(','); want = opt(argv, 'cams', 'U,K,J,X').split(','); level = opt(argv, 'level', 'top')
    part, parts = map(int, opt(argv, 'part', '0/1').split('/')); assert set(frames) <= {'W', 'L'} and set(want) <= set('UKJX') and level in ('low', 'mid', 'top') and 0 <= part < parts
    name = opt(argv, 'name') or (f"student_{os.path.splitext(os.path.basename(parse(spec)[0]))[0]}_{key}" if spec.startswith('student:') else spec); os.makedirs(out, exist_ok=True)
    P = photos(src, frames); m, meta = build(spec, key, name); path = f'{out}/{name}_{part}.jsonl'
    meta = dict(spec=spec, name=name, photos=src, photos_sha256=source_sha(src), frames=frames, cams=want, level=level) | meta; mp = f'{out}/{name}.meta.json'
    if os.path.exists(mp):
        old = json.load(open(mp)); diff = [k for k in meta if k not in ('checked',) and old.get(k) != meta[k]]; assert not diff, f'{mp} was written for another run: {diff}'
    else: json.dump(meta | dict(torch=torch.__version__, device=device(), written=time.strftime('%Y-%m-%d %H:%M:%S %Z')), open(mp, 'w'), indent=1)
    done = resume(path); jobs = [(s, k) for s, v in P.list.items() for k in range(len(v)) if k//20 % parts == part and (s, v[k][0]) not in done]; jobs.sort(key=lambda j: j[1] % 20 != 0)
    read = (lambda j: P.read(j, frames)) if isinstance(P, Panels) else P.read; t0 = time.time(); torch.set_num_threads(4); n = 0
    print(f'{name}: {len(jobs)} photos to run, {len(done)} done; frames {frames}, cameras {want}, level {level}, device {device()}', flush=True)
    with ThreadPoolExecutor(4) as ex, open(path, 'a') as f:
        for a in range(0, len(jobs), 12):
            for s, k, i, place, ways in ex.map(read, jobs[a:a+12]):
                ways = [w for w in ways if w[0] in frames]; f.write(''.join(json.dumps(r)+'\n' for r in rows(m, name, level, (s, k, i, place, ways), want))); f.flush(); n += 1
            if a % 120 == 0: print(f'{name} {part}: {min(a+12, len(jobs))} of {len(jobs)} photos, {time.time()-t0:.0f} s', flush=True)
    if getattr(P, 'noK', None): print('no camera known for', sorted(P.noK), '-> frame W, camera U only there', flush=True)
    print('DONE', name, part, n, 'photos', round(time.time()-t0), 's', flush=True); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
