"""X38a shared pieces (NEXTGEN; rules: research_autonomy/experiments/X38a_scale_transfer/RULES.md).

Notation (natural logs, metres, axial depth). For one photo, at the label size of SHARD_FORMAT (long side 512):
  L_B(p) = ln D_B(p)   MoGe-2 ViT-B ('B', models.py moge2_vitb, U) metric depth; D_B = s_B * z_B, ln s_B = output of B's own scale head
  V_B                  B's valid pixels: finite, > 0, inside B's own mask (> .5)
  L_T(p), V_T          a target map: the truth (source 'gt') or the teacher consensus (nextgen/targets.py build_target, mode 'consensus')
  c*  = median{ L_T(p) - L_B(p) : p in V_T and V_B }     the log correction B's scale needs (one number per photo)
  t   = ln s_B + c*                                       the tower's training target: the log scale B's affine depth z_B needs
  al  = mean{ |exp(L_B(p) - L_T(p) + c*) - 1| }           B's shape error once its scale is fixed (C1 dropped views with al >= .25)
The tower predicts ln S(x); its correction is c(x) = ln S(x) - ln s_B(x); the student's depth is exp(c) * D_B (B's geometry unchanged).
On a dev photo with truth: e_B = median ln(D_B / D_true) (size error |e|); the student's e = e_B + c exactly (a median moves with a constant).

Worked example (4 label pixels):
  L_B = [0.0, 0.5, 1.0, 2.0], V_B = [1, 1, 1, 0] (pixel 4 outside B's mask, e.g. sky); L_T = [0.2, 0.6, 1.3, 2.5], V_T = [1, 1, 1, 1]; ln s_B = -0.1
  differences on V_T & V_B: [0.2, 0.1, 0.3] -> c* = 0.2; t = -0.1 + 0.2 = 0.1
  al = mean(|e^0 - 1|, |e^0.1 - 1|, |e^-0.1 - 1|) = mean(0, .105171, .095163) = .066778

Crop views (IDEAS_R1 idea 2a, invariance transport). View j >= 1 of a training photo is a crop: box (label pixels) from crop_box(key, j), zoom
log-uniform in [1.2, 2], aspect jitter exp(U(-.2, .2)), centre moved by up to half the free margin. A crop keeps the true depth Z of its pixels, so its
target map is the FULL-photo map cropped (teachers never see the crop); B is run on the crop itself, and c*_j, t_j = ln s_B(crop) + c*_j come from
B's crop map against that cropped map. View 0 is the whole photo. Crops are used in every arm (the truth is cropped the same way in arm a).

Categorical arm 'c48' (probability, not compatibility): the head ends in 48 logits over the log correction c on bins centred at
u_k = -1 + (k + .5) * 2/48 (|c| >= 1 is dropped anyway); trained by cross-entropy against the two-hot label of c* (mass split between the two nearest
centres so that its mean is c*); read out as the mean of the softmax distribution, c = sum_k p_k u_k (the mode is stored too). The softmax output is a
probability distribution over c. It is NOT a compatibility score (IDEAS_R1 idea 4: unnormalised, query-conditioned, read by a curve fit), which X38a
does not build.
"""
import hashlib
import inspect
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); NEXTGEN = os.path.dirname(HERE); CODE = os.path.dirname(NEXTGEN)
for _p in (NEXTGEN, CODE):
    if _p not in sys.path:
        sys.path.append(_p)
os.environ.setdefault('USER', 'nobody')          # models.py reads $USER at import; jobs have it set

B_NAME, TOWER_NAME = 'moge2_vitb', 'moge2_vits'
TEACHERS = ('moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2')      # depthpro2_h only after the owner's yes
SEEDS = (0, 1, 2)          # every arm a-d (lead decision, DEV_TIER.md recommendation); c48 seed 0 only; first cut if short: d's seeds 2 then 1
KEEP_FAMILIES = ('ARKitScenes', 'Argoverse2', 'Hypersim', 'TartanAirV2', 'MetricScenes')      # C1 families used; CARLA and PanoInfinigen are ranked dev
DEV_ONLY_FAMILIES = ('CARLA', 'PanoInfinigen', 'Infinigen2', 'ORAD-3D', 'InSpaceType')
LICENCE = {'ARKitScenes': 'ARKitScenes licence (Apple, non-commercial)', 'Argoverse2': 'CC BY-NC-SA 4.0', 'Hypersim': 'CC BY-SA 3.0',
           'TartanAirV2': 'BSD-3 / CC BY 4.0', 'MetricScenes': 'CC BY 4.0'}
ARMS = {'a': dict(sources=('c1',), target='gt', head='reg'), 'b': dict(sources=('c1',), target='cons', head='reg'),
        'c': dict(sources=('web',), target='cons', head='reg'), 'd': dict(sources=('c1', 'web'), target='cons', head='reg'),
        'c48': dict(sources=('web',), target='cons', head='cat48')}            # c48: sensitivity only, 1 seed, never in the verdict
MIN_PX, MIN_COV, MAX_AL, MAX_C, MIN_TEACHERS = 1000, .05, .25, 1., 3
MIN_PX_GT = 100                                   # the truth may be sparse (Argoverse 2 lidar): >= 100 shared pixels and no coverage rule (C1 used al and |e| only)
TEACHER_DTYPE = dict(moge2='bf16', metricanything_pointmap='bf16', foundationgeo='bf16', unik3d='fp32', unidepth_v2='fp32')   # lead decision 2026-12-28 (SMOKE_RESULT.md)
PARAM_CAP = 132_000_000
FROZEN = os.path.join(HERE, 'frozen.json')        # the frozen dev manifest's sha256 and the power calibration (RULES §3, §7)
PLACEHOLDER = '<filled at freeze by the lead>'
AUDIT_SHARD = 990000                              # the fp32 audit's own image shard, in its own root (RULES §12.3)
QN = 1024                                         # quantiles of the per-pixel log ratio kept per dev photo
N_CROPS, ZOOM, ASPECT, OFFSET, MIN_SIDE, P_FULL = 2, (1.2, 2.), .2, .5, 64, .5
DEV_ZOOM = 1.5                                    # the zoom-follow readout: a centre crop of 1/1.5 of each side
BINS, C_RANGE = 48, 1.


def crop_box(key, j, hl, wl):
    """(y0, y1, x0, x1) in label pixels of view j of a photo whose label is hl x wl; j = 0 is the whole photo. Deterministic in (key, j)."""
    if j == 0:
        return 0, hl, 0, wl
    g = np.random.default_rng(int(hashlib.sha256(f'x38a:{key}:{j}'.encode()).hexdigest()[:12], 16))
    z, a = math.exp(g.uniform(math.log(ZOOM[0]), math.log(ZOOM[1]))), math.exp(g.uniform(-ASPECT, ASPECT))
    ch, cw = min(hl, max(MIN_SIDE, round(hl/z/math.sqrt(a)))), min(wl, max(MIN_SIDE, round(wl/z*math.sqrt(a))))
    y0, x0 = round((hl-ch)/2*(1+OFFSET*g.uniform(-1, 1))), round((wl-cw)/2*(1+OFFSET*g.uniform(-1, 1)))
    return y0, y0+ch, x0, x0+cw


def photo_box(box, hl, wl, h, w):
    """label-pixel box -> photo-pixel box (same fractions)"""
    y0, y1, x0, x1 = box; return round(y0*h/hl), round(y1*h/hl), round(x0*w/wl), round(x1*w/wl)


def centre_box(h, w, z=DEV_ZOOM):
    ch, cw = round(h/z), round(w/z); y0, x0 = (h-ch)//2, (w-cw)//2; return y0, y0+ch, x0, x0+cw


def bin_centres():
    return -C_RANGE+(np.arange(BINS)+.5)*2*C_RANGE/BINS


def two_hot(c):
    """c (n,) -> (n, BINS) label: mass on the two nearest centres, mean = c (clipped to the outer centres)"""
    u = bin_centres(); x = (np.clip(np.asarray(c, np.float64), u[0], u[-1])-u[0])/(u[1]-u[0]); j = np.minimum(np.floor(x).astype(int), BINS-2); f = x-j
    o = np.zeros((len(x), BINS)); o[np.arange(len(x)), j] = 1-f; o[np.arange(len(x)), j+1] += f; return o


# ---------------------------------------------------------------- target math
def c_star(LT, VT, LB, VB, min_px=None):
    """-> dict(c, n, cov, al) or None when fewer than min_px (default MIN_PX) pixels are shared. cov = shared pixels / label pixels."""
    m = np.asarray(VT, bool) & np.asarray(VB, bool) & np.isfinite(LT) & np.isfinite(LB); n = int(m.sum())
    if n < (MIN_PX if min_px is None else min_px):
        return None
    d = np.asarray(LT, np.float64)[m] - np.asarray(LB, np.float64)[m]; c = float(np.median(d))
    return dict(c=c, n=n, cov=n/m.size, al=float(np.mean(np.abs(np.exp(c - d) - 1))))


def drop_reason(s, n_teachers=None, truth=False):
    """C1's rules on a target summary (None = usable). truth=True: sparse truth allowed (>= MIN_PX_GT pixels, no coverage rule)."""
    if s is None:
        return f'fewer than {MIN_PX_GT if truth else MIN_PX} shared pixels'
    if n_teachers is not None and n_teachers < MIN_TEACHERS:
        return f'{n_teachers} teachers'
    if not truth and s['cov'] < MIN_COV:
        return f'coverage {s["cov"]:.3f}'
    if s['al'] >= MAX_AL:
        return f'al {s["al"]:.3f}'
    if abs(s['c']) >= MAX_C:
        return f'|c| {abs(s["c"]):.3f}'
    return None


def quantiles(r, k=QN):
    return np.quantile(np.asarray(r, np.float64), (np.arange(k)+.5)/k).astype(np.float32)


def absrel_q(q, c=0.):
    """AbsRel of exp(c) * D_B from the quantiles q of r = ln(D_B / D_true): mean |exp(r + c) - 1|. c: scalar or array (per seed)."""
    c = np.atleast_1d(np.asarray(c, np.float64))
    return np.abs(np.exp(np.asarray(q, np.float64)[None] + c[:, None]) - 1).mean(1)


def weighted_median(x, w):
    o = np.argsort(x); x, w = np.asarray(x, float)[o], np.asarray(w, float)[o]; c = np.cumsum(w)
    return float(x[np.searchsorted(c, c[-1]/2)])


# ---------------------------------------------------------------- arms and sampling weights
def usable(r, tgt):
    return r.get(tgt) is not None and tgt not in (r.get('drop') or {})


def arm_rows(rows, arm):
    """Training rows of an arm: t and cstar of the whole photo, and 'views' (view 0 = whole photo, then the usable crops), each with
    j, pbox (photo-pixel box or None), h, w, t, cstar, ln_s_B. C1 photos and their crops need both targets usable, so a, b and the C1 part of d
    train on the same photos and views; the arms differ only in the label."""
    A, out = ARMS[arm], []; tg = A['target']
    for r in rows:
        need = ('gt', 'cons') if r['src'] == 'c1' else ('cons',)
        if r.get('role') != 'train' or r['src'] not in A['sources'] or not all(usable(r, q) for q in need):
            continue
        views = [dict(j=0, pbox=None, h=r['h'], w=r['w'], t=r['ln_s_B']+r[tg]['c'], cstar=r[tg]['c'], ln_s_B=r['ln_s_B'])]
        for v in r.get('crops') or []:
            if all(usable(v, q) for q in need):
                y0, y1, x0, x1 = v['pbox']; views.append(dict(j=v['j'], pbox=v['pbox'], h=y1-y0, w=x1-x0, t=v['ln_s_B']+v[tg]['c'], cstar=v[tg]['c'], ln_s_B=v['ln_s_B']))
        out.append(dict(r, t=views[0]['t'], cstar=views[0]['cstar'], views=views))
    return out


PART_WEIGHT = {'MetricScenes-photo': 2., 'MetricScenes-video': 1.}           # train_c1.GROUP


def tree(rows):
    """{src: {family: {part: (weight, {place: [row index]})}}}"""
    T = {}
    for i, r in enumerate(rows):
        f = T.setdefault(r['src'], {}).setdefault(r['family'], {}); p = r.get('part') or r['family']
        f.setdefault(p, (PART_WEIGHT.get(p, 1.), {}))[1].setdefault(r['place'], []).append(i)
    return T


def src_share(T, web_share):
    return {'web': 1.} if set(T) == {'web'} else {'c1': 1.} if set(T) == {'c1'} else {'web': web_share, 'c1': 1-web_share}


def row_weights(rows, web_share=.5):
    """Each row's probability under the sampler of train_tower.micro: source by share -> family uniform -> part by weight -> place uniform -> photo uniform."""
    T = tree(rows); w = np.zeros(len(rows)); S = src_share(T, web_share)
    for s, F in T.items():
        for f, P in F.items():
            tot = sum(pw for pw, _ in P.values())
            for pw, places in P.values():
                for idx in places.values():
                    w[idx] = S[s]/len(F)*pw/tot/len(places)/len(idx)
    return w


def k_own(rows, web_share=.5):
    """B's own constant for an arm: the weighted median of c* over its training rows (weights of the sampler)."""
    return weighted_median([r['cstar'] for r in rows], row_weights(rows, web_share))


# ---------------------------------------------------------------- shards adapter, identity, device
def encode_label(**kw):
    """shards.encode_label with the arguments its current signature takes (own_mask came with SHARD_FORMAT v1.1)."""
    import shards
    sig = inspect.signature(shards.encode_label).parameters
    return shards.encode_label(**{k: v for k, v in kw.items() if k in sig})


def stop(msg, code=2):
    """print 'STOP: msg' and exit with code (a refused input, never a result)"""
    print(f'STOP: {msg}', flush=True); raise SystemExit(code)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def frozen():
    return json.load(open(FROZEN))


def pinned_manifest(path):
    """the dev manifest's path once its sha256 equals frozen.json's MANIFEST_SHA256 (RULES §3); otherwise STOP (exit 2). Every step that reads the
    manifest calls this: no family, place or photo can change after the freeze."""
    p = os.path.expandvars(path); want = frozen().get('MANIFEST_SHA256')
    if not want or want == PLACEHOLDER:
        stop(f'{FROZEN} holds no manifest sha256 yet ({PLACEHOLDER})')
    got = file_sha256(p)
    if got != want:
        stop(f'manifest {p} has sha256 {got}, not the frozen {want} ({FROZEN})')
    return p


def decision_runs(path, which):
    """Run names (run dir basenames) that a readout reads, from the current decision file ({"run_tag": "" | "_lr3", "cut": [names without tag]}; D1 writes
    it, the §6 amendment sets run_tag). which: 'validity' (a0-a2) or 'verdict' (a-d x SEEDS + c48 seed 0, less the cuts)."""
    D = json.load(open(path)); tag = D.get('run_tag', ''); cut = set(D.get('cut') or [])
    assert tag in ('', '_lr3'), f'{path}: run_tag {tag!r}'
    assert not cut & {f'{a}{s}' for a in 'abc' for s in SEEDS}, f'{path}: arms a, b and c are never cut ({sorted(cut)})'
    names = [f'a{s}' for s in SEEDS] if which == 'validity' else [f'{a}{s}' for a in 'abcd' for s in SEEDS]+['c480']
    return [n+tag for n in names if n not in cut], tag


def code_identity(*extra):
    """sha256 over the X38a files and the modules they use, in a fixed order, plus each file's own digest (first 16 hex)."""
    files = sorted(os.path.join(HERE, f) for f in os.listdir(HERE) if (f.endswith(('.py', '.sbatch')) and not f.startswith('test_')) or f == 'frozen.json')
    files += [os.path.join(NEXTGEN, f) for f in ('shards.py', 'targets.py', 'evaluate.py')] + [os.path.join(CODE, f) for f in ('train_c1.py', 'train_scale.py', 'models.py', 'c1_audit.py', 'c1_score.py')] + list(extra)
    h, each = hashlib.sha256(), {}
    for p in files:
        if os.path.exists(p):
            b = open(p, 'rb').read(); h.update(os.path.basename(p).encode()+b); each[os.path.relpath(p, CODE)] = hashlib.sha256(b).hexdigest()[:16]
    return h.hexdigest(), each


def pick_device(want='auto'):
    import torch
    if want != 'auto':
        return want
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def is_cuda(dev):
    return str(dev).startswith('cuda')


def read_jsonl(path):
    return [json.loads(x) for x in open(path) if x.strip()]


def write_atomic(path, text_or_bytes):
    tmp = f'{path}.{os.getpid()}.tmp'; mode = 'wb' if isinstance(text_or_bytes, bytes) else 'w'
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(tmp, mode) as f:
        f.write(text_or_bytes); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def save_npz_atomic(path, **arrays):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f'{path}.{os.getpid()}.tmp.npz'; np.savez(tmp, **arrays); os.replace(tmp, path)


def slurm_seconds(s):
    s = (s.strip().splitlines() or [''])[0]       # squeue on an array's master id lists every task: keep the first line
    days, _, rest = s.strip().rpartition('-'); q = [int(x) for x in rest.split(':')]; q = [0]*(3-len(q))+q
    return (int(days) if days else 0)*86400+q[0]*3600+q[1]*60+q[2]


def fov_from_K(K, w):
    return math.degrees(2*math.atan(w/(2*float(K[0][0]))))
