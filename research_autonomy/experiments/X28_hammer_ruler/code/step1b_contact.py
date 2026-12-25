"""X28 step 1b (idea X28-I2, approved by the team lead): does HAMMER's hand-placed table meet the robot-placed objects where the photo shows they meet?
Rules: experiments/X28_hammer_ruler/RULES_I2.md (version 2, after two reviews). iLab CPU, no depth model, no download.
Reads HAMMER's whole photos and truth exactly as step1_zmed.py (pinned MoGe loader, DEPTH_GUARD).
usage: X28_COMMIT=<commit> python step1b_contact.py <vo folder> <list.json> <out folder> <carrying scene 1> <carrying scene 2> [processes=4]
Writes <out>/step1b_pairs.jsonl (one line per twin pair) and <out>/step1b_plants.jsonl (one line per plant), and prints the marks."""
import hashlib
import json
import os
import sys
import types
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED_PLANE, SEED_BOOT, SEED_PLANT = 7, 28101, 28102
CONTACT_MM, PLANE_MM, GAP_TRUTH, SHIFT_PX, MIN_AREA, MAX_AREA, MIN_CONTRAST, NB = .001, .002, .002, .5, 300, .05, .02, 10_000
H_MAX, H_ABOVE, ON_PLANE, CENSOR, PLANTS_PER = 12., 1., .005, .2, 40         # cm, cm, m, share, plants per size per carrying scene
G = {}


def sha(p):
    with open(p, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def naked(i):
    r, f = i.split('/'); a, b = r.rsplit('_', 1); return f'{a}_naked_{b}/{f}'


def init(vo, ids):
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
    import cv2
    cv2.setNumThreads(1)
    sys.path[:0] = [f'{vo}/code/third_party/moge_pinned', f'{vo}/code/third_party/utils3d_moge_pinned', f'{vo}/code/ra']
    p = types.ModuleType('pipeline'); p.Sequential = p.Parallel = lambda *a, **k: None; p.Buffer = lambda *a, **k: None; sys.modules['pipeline'] = p
    from moge.test.dataloader import EvalDataLoaderPipeline
    import depth_guard
    L = EvalDataLoaderPipeline(f'{vo}/data/moge_eval/HAMMER', 1664, 832); L.filenames = list(ids); G.update(L=L, guard=depth_guard, index={i: k for k, i in enumerate(ids)})


def load(i):
    q = G['L']._load_instance(G['index'][i]); assert q['filename'] == i; rgb = q['image']; h, w = rgb.shape[:2]
    d = np.where(q['depth_mask'] & np.isfinite(q['depth']), q['depth'], 0).astype(np.float64); d = G['guard'].require_saved(d, (h, w), 'truth', f'HAMMER {i}')
    K = q['intrinsics'].astype(np.float64).copy(); K[0] *= w; K[1] *= h; return rgb, d, K


# ---------- geometry ----------
def rays(K, h, w):
    y, x = np.mgrid[:h, :w]; return np.stack([(x+.5-K[0, 2])/K[0, 0], (y+.5-K[1, 2])/K[1, 1], np.ones((h, w))], -1)    # pixel centres, as X22's 'inside' uses


def table_plane(d, K):
    """Dominant plane of the naked truth: RANSAC with 2,000 triples (seed 7) scored on 10,000 sampled valid pixels, inliers within 2 mm, then a least-squares refit on the inliers.
    The normal n points to the camera: n.X = -dp for plane points. Returns n, dp, the inlier share of the sample, and the table mask (within 2 mm, all pixels)."""
    h, w = d.shape; R = rays(K, h, w); v = d > 0; Pall = R*d[..., None]; P = Pall[v]; rng = np.random.default_rng(SEED_PLANE)
    S = P[rng.choice(len(P), min(10_000, len(P)), replace=False)]; T = S[rng.integers(0, len(S), (2000, 3))]
    N = np.cross(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]); nn = np.linalg.norm(N, axis=1); ok = nn > 1e-12; N, T = N[ok]/nn[ok, None], T[ok]; off = np.einsum('ij,ij->i', N, T[:, 0])
    best, bk = -1, 0
    for c in range(0, len(N), 250):
        k = (np.abs(S @ N[c:c+250].T-off[c:c+250]) <= PLANE_MM).sum(0); i = int(np.argmax(k))
        if k[i] > best: best, bk = int(k[i]), c+i
    n, o = N[bk], off[bk]; inl = np.abs(S @ n-o) <= PLANE_MM; c0 = S[inl].mean(0); _, _, vt = np.linalg.svd(S[inl]-c0, full_matrices=False); n = vt[2]; o = n @ c0
    if o > 0: n, o = -n, -o                                                                              # n.X = o < 0 on the plane: n towards the camera
    share = float(inl.mean()); tab = (np.abs(Pall @ n-o) <= PLANE_MM) & v; return n, -o, share, tab


def raise_plane(dw, dn, K, n, dp, tab_n, h):
    """The truth re-rendered with the table plane moved h metres towards the camera along n (exact ray-plane intersection): table pixels get the moved plane;
    object pixels behind the moved plane become plane (buried); other pixels unchanged. Applied to both twins (one table)."""
    R = rays(K, *dw.shape); zr = -(dp-h)/(R @ n); zr = np.where(zr > 0, zr, 0)
    dn2 = np.where(tab_n, zr, dn)                                                                       # the empty table, moved
    on_tab = tab_n & (dw > 0); is_obj = on_tab & (dn-dw >= CONTACT_MM)                                  # pixels whose ray meets the table: object in front of it, or the table itself
    dw2 = np.where(on_tab & ~is_obj, zr, dw); dw2 = np.where(is_obj & (zr > 0) & (zr < dw), zr, dw2)  # objects behind the moved plane are buried
    return dw2, dn2


# ---------- the measurement ----------
def chroma(rgb):
    s = rgb.astype(np.float64).sum(-1, keepdims=True)+1e-6; return (rgb[..., :2]/s)


def walk(Om, Un, Cm, y, x, step, reach, h, w):
    """Walk from 5 px inside the truth's object (against step) outward along step, up to reach px, stopping at the image edge.
    Returns the offset in px of the photo's edge from the truth's edge (positive = the photo's object extends farther along step),
    None if no object pixel lies just inside, or ('censored', last t) if no table run is found within reach."""
    ts = np.arange(-5, reach+1); qy = np.round(y+ts*step[1]).astype(int); qx = np.round(x+ts*step[0]).astype(int); inb = (qy >= 0) & (qy < h) & (qx >= 0) & (qx < w)
    if not inb[:5].all() or not Cm[qy[:5], qx[:5]].all(): return None                                     # the truth's object must continue inward (no pseudo-contact)
    last = int(np.argmin(inb)) if not inb.all() else len(ts); ts, qy, qx = ts[:last], qy[:last], qx[:last]
    O = Om[qy, qx]; U = Un[qy, qx]
    if not O[:5].any(): return None                                                                        # no object in the photo just inside the truth's edge
    i0 = int(np.argmax(O)); run = np.convolve((~O[i0:]).astype(float), np.ones(3), 'valid') == 3          # the object ends at the first 3 non-object pixels (table, or undecided shadow)
    if not run.any(): return ('censored', float(ts[-1]))
    return float(ts[i0+int(np.argmax(run))]-1.)                                                            # edge to edge: first table pixel - .5 against the truth boundary pixel + .5


def measure(rgbA, dA, rgbN, dN, K):
    """One twin pair. Returns gates, per-object contact offsets (bottom, corrected by the top reference) and h (cm), and the photo's table distance."""
    import cv2
    from scipy import ndimage
    h, w = dA.shape; out = {}
    n, dp, share, tab = table_plane(dN, K); out.update(plane_share=share, plane_dist=float(dp), normal=n.tolist())
    if share < .3: return out | dict(why='no table plane')
    M = (dA > 0) & (dN > 0) & (dN-dA >= CONTACT_MM)                                                       # object pixels: at least 1 mm nearer than the empty table
    Md = ndimage.binary_dilation(M, iterations=10); shared = (dA > 0) & (dN > 0) & ~Md
    out['truth_gap'] = float(np.median(np.abs(np.log(dA[shared]/dN[shared])))) if shared.any() else None
    gA, gN = cv2.cvtColor(rgbA, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.cvtColor(rgbN, cv2.COLOR_RGB2GRAY).astype(np.float32); warp = np.eye(2, 3, dtype=np.float32)
    align = shared & ~ndimage.binary_dilation(M, iterations=40) & (np.abs(gA-gN) < 15)                  # away from objects and their shadows
    try: _, warp = cv2.findTransformECC(gN, gA, warp, cv2.MOTION_TRANSLATION, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), align.astype(np.uint8), 5); out['shift'] = float(np.hypot(*warp[:, 2]))
    except cv2.error: out['shift'] = None
    if out['truth_gap'] is None or out['truth_gap'] > GAP_TRUTH or out['shift'] is None or out['shift'] > SHIFT_PX or align.sum() < 1000: return out | dict(why='twin gate')
    cA, cN = chroma(rgbA), chroma(rgbN); off = np.median((cA-cN)[align], 0); D = np.linalg.norm(cA-cN-off, axis=-1)   # the twins' global colour offset removed
    tlev = float(np.median(D[align])); t95 = float(np.percentile(D[align], 95)); out.update(table_D=tlev, table_D95=t95, colour_offset=off.tolist())
    sA, sN = rgbA.astype(np.float64).sum(-1), rgbN.astype(np.float64).sum(-1); Un = (sA < .5*sN) | (sA < 30)            # undecided: much darker than the empty table (shadow) or near black
    R = rays(K, h, w); X = R*dA[..., None]; height = X @ n+dp                                              # height of the with-objects truth above the table plane, metres
    lab, nl = ndimage.label(ndimage.binary_opening(M), structure=np.ones((3, 3))); objs = []; skipped = dict(small=0, large=0, faint=0, few=0)
    for c in range(1, nl+1):
        C = lab == c; a = int(C.sum())
        if a < MIN_AREA: skipped['small'] += 1; continue
        if a > MAX_AREA*h*w: skipped['large'] += 1; continue                                               # large things are hand-placed (RULES_I2 3)
        cd = float(np.median(D[C]))
        if cd < max(MIN_CONTRAST, 4*t95): skipped['faint'] += 1; continue                                    # coloured clearly above the table's own noise
        Om = (D > (tlev+cd)/2) & ~Un                                                                       # object in the photo: above the midpoint between table and object
        ys, xs = np.nonzero(C & ~ndimage.binary_erosion(C)); bot, top, lr, ud = [], [], [], []
        for y, x in zip(ys, xs):
            r = R[y, x]; z = dp/-(r @ n); Xp = r*z
            u = Xp+.01*n; pu = np.array([K[0, 0]*u[0]/u[2]+K[0, 2]-.5, K[1, 1]*u[1]/u[2]+K[1, 2]-.5]); up = pu-np.array([x, y]); ppc = np.linalg.norm(up)   # px per cm along the normal
            if ppc < 1: continue
            dn_ = -up/ppc; yb, xb = int(round(y+2*dn_[1])), int(round(x+2*dn_[0])); yt, xt = int(round(y-2*dn_[1])), int(round(x-2*dn_[0]))
            reach = int(np.ceil(H_MAX*ppc))
            if 0 <= yb < h and 0 <= xb < w and not C[yb, xb] and tab[yb, xb] and height[y, x] <= ON_PLANE:   # a bottom contact: table below, and the truth point on the plane
                o = walk(Om, Un, C, y, x, dn_, reach, h, w)
                if o is not None: bot.append((o, ppc, x, y))
            elif 0 <= yt < h and 0 <= xt < w and not C[yt, xt] and height[y, x] >= H_ABOVE/100+ON_PLANE:   # a top edge: not on the table, well above it
                o = walk(Om, Un, C, y, x, -dn_, int(np.ceil(3*ppc)), h, w)
                if o is not None and not isinstance(o, tuple): top.append((o, ppc))
        if len(bot) < 10: skipped['few'] += 1; continue
        cen = [b for b in bot if isinstance(b[0], tuple)]; ok = [b for b in bot if not isinstance(b[0], tuple)]
        o_top = float(np.median([t[0] for t in top])) if len(top) >= 5 else 0.                            # the top edge moves with a misregistration, not with a raise
        hv = np.array([(b[0]+o_top)/b[1] for b in ok]+[H_MAX]*len(cen)); xv = np.array([b[2] for b in ok]+[b[2] for b in cen]); yv = np.array([b[3] for b in ok]+[b[3] for b in cen])
        mx = np.median(xv)
        objs.append(dict(h=float(np.median(hv)), hl=float(np.median(hv[xv <= mx])), hr=float(np.median(hv[xv > mx])) if (xv > mx).any() else None,
                         h_above_cy=float(np.median(hv[yv < K[1, 2]])) if (yv < K[1, 2]).any() else None, h_below_cy=float(np.median(hv[yv >= K[1, 2]])) if (yv >= K[1, 2]).any() else None,
                         n=len(bot), censored=len(cen)/len(bot), beyond=len(cen)/len(bot) > CENSOR, o_top=o_top, n_top=len(top), area=a,
                         hue=float(np.degrees(np.arctan2(*(cA[C].mean(0)-1/3)[::-1]))), contrast=cd))
    out.update(objects=objs, skipped=skipped)
    if not objs: return out | dict(why='no usable contact')
    hp = float(np.median([o['h'] for o in objs])); out.update(h_cm=hp, dln=float(-np.log(1-min(hp, 99*dp)/100/dp)), tab=None)
    return out


def one(job):
    """job: (a, plants). Measures the pair; then each plant (a raise of the table in both truths) on the same pair."""
    a, plants = job; b = naked(a); rgbA, dA, K = load(a); rgbN, dN, _ = load(b); r = dict(a=a, b=b) | measure(rgbA, dA, rgbN, dN, K); r.pop('tab', None); r['plants'] = []
    if 'why' in r: r['plants'] = [dict(h=hc, got=None, why='pair not usable') for hc in plants]; return r
    n, dp = np.array(r['normal']), r['plane_dist']; _, _, _, tab = table_plane(dN, K)
    for hc in plants:
        dw2, dn2 = raise_plane(dA, dN, K, n, dp, tab, hc/100); m = measure(rgbA, dw2, rgbN, dn2, K); r['plants'].append(dict(h=hc, got=m.get('h_cm'), why=m.get('why')))
    return r


def scene_of(i): return i.split('_')[0]


def dln_of(hcm, dp): return float(-np.log(1-min(hcm, 99*dp)/100/dp))


def summary(R, carry):
    out = []; usable = [r for r in R if 'h_cm' in r]; sc = sorted({scene_of(r['a']) for r in R}, key=lambda s: int(s[5:])); rng = np.random.default_rng(SEED_BOOT); res = {}
    why = {}
    for r in R: why[r.get('why', 'usable')] = why.get(r.get('why', 'usable'), 0)+1
    tg = [r['truth_gap'] for r in R if r.get('truth_gap') is not None]
    out.append(f'pairs {len(R)}: {why}; truth gap between twins (median |ln|), median over pairs {np.median(tg) if tg else float("nan"):.5f}')
    agree = lambda a, b: np.isfinite(a) and np.isfinite(b) and abs(a-b) <= .3*max(abs(a), abs(b))
    for s in sc:
        U = [r for r in usable if scene_of(r['a']) == s]
        if not U: res[s] = None; out.append(f'  {s}: no usable pair'); continue
        nobj = sum(len(r['objects']) for r in U); path = [r['a'].split('/')[0] for r in U]; fr = [int(r['a'].split('/')[1]) for r in U]; v = np.array([r['dln'] for r in U])
        bl = sorted({(p, f//50) for p, f in zip(path, fr)}); blocks = [np.array([k for k in range(len(U)) if (path[k], fr[k]//50) == key]) for key in bl]   # 5 consecutive photos (10 frames apart)
        bs = [np.median(v[np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])]) for _ in range(NB)]
        lo, hi = np.percentile(bs, [2.5, 97.5]); O = [o for r in U for o in r['objects']]; dpm = float(np.median([r['plane_dist'] for r in U]))
        med = lambda L: float(np.median([t for t in L if t is not None])) if any(t is not None for t in L) else np.nan
        hl, hr, ha, hb = med([o['hl'] for o in O]), med([o['hr'] for o in O]), med([o['h_above_cy'] for o in O]), med([o['h_below_cy'] for o in O]); hue = np.array([o['hue'] for o in O]); mh = np.median(hue)
        c1, c2 = med([o['h'] for o in O if o['hue'] <= mh]), med([o['h'] for o in O if o['hue'] > mh])
        halves = {k: dln_of(vv, dpm) if np.isfinite(vv) else np.nan for k, vv in dict(left=hl, right=hr, hue1=c1, hue2=c2, above_cy=ha, below_cy=hb).items()}
        res[s] = dict(med=float(np.median(v)), lo=float(lo), hi=float(hi), n=len(U), nobj=nobj, blocks=len(blocks), lr=agree(hl, hr), col=agree(c1, c2), ud=agree(ha, hb), halves=halves,
                      h=float(np.median([r['h_cm'] for r in U])), beyond=float(np.mean([o['beyond'] for o in O])), o_top=float(np.median([o['o_top'] for o in O])))
        out.append(f'  {s}: {len(U)} pairs, {len(blocks)} blocks, {nobj} objects; table raise h median {res[s]["h"]:+.2f} cm; dln {res[s]["med"]:+.4f} [{lo:+.4f}, {hi:+.4f}]; '
                   f'halves (dln) left {halves["left"]:+.4f} right {halves["right"]:+.4f}, hue {halves["hue1"]:+.4f} / {halves["hue2"]:+.4f}, above/below the principal row {halves["above_cy"]:+.4f} / {halves["below_cy"]:+.4f}; '
                   f'objects beyond the {H_MAX:g} cm reach {100*res[s]["beyond"]:.0f}%; top-edge reference median {res[s]["o_top"]:+.2f} px; table colour noise median {np.median([r["table_D"] for r in U]):.4f}')
    ok = lambda s: res.get(s) is not None and res[s]['nobj'] >= 20 and res[s]['blocks'] >= 10
    few = [s for s in sc if not ok(s)]; inside = lambda s: -.02 <= res[s]['lo'] and res[s]['hi'] <= .02 and all(np.isfinite(x) and -.02 <= x <= .02 for k, x in res[s]['halves'].items() if k in ('left', 'right', 'hue1', 'hue2'))
    if any(not ok(s) for s in carry) or len(few) >= 3: mk = f'CANNOT SAY (fewer than 20 usable objects or 10 blocks in {", ".join(few)})'
    elif all(res[s]['lo'] >= .03 and res[s]['lr'] and res[s]['col'] for s in carry): mk = 'RAISED'
    elif sum(ok(s) and inside(s) for s in sc) >= 5 and all(inside(s) for s in carry): mk = 'AGREES'
    else: mk = 'CANNOT SAY'
    out.append(f'STEP 1b reading: {mk} (carrying scenes {carry[0]}, {carry[1]})')
    return out, mk, res


def controls(P, carry):
    """The positive control (RULES_I2 5): per size, in each carrying scene and over all, at least 80% of plants within 30% of the plant; a plant without a reading is a miss."""
    out = []; ctl = True
    for hc in (1., 4.):
        for lab, sel in (('all scenes', lambda p: True), *((s, (lambda s: lambda p: scene_of(p['a']) == s)(s)) for s in carry)):
            L = [p for p in P if p['h'] == hc and sel(p)]; rec = np.array([np.nan if p['got'] is None else p['got']-p['base'] for p in L]); good = np.abs(rec-hc) <= .3*hc
            passed = len(L) >= (PLANTS_PER if lab != 'all scenes' else 2*PLANTS_PER) and good.mean() >= .8; ctl &= bool(passed)
            out.append(f'positive control, {hc:g} cm, {lab}: {len(L)} plants; recovered median {np.nanmedian(rec) if np.isfinite(rec).any() else float("nan"):+.2f} cm; within 30%: {int(good.sum())} ({100*good.mean() if len(L) else 0:.0f}%), without a reading {int(np.isnan(rec).sum())}: ' + ('passes' if passed else 'FAILS'))
    return out, ctl


def main(argc: int, *argv: str) -> int:
    vo, lpath, outdir, c1, c2 = argv[1:6]; nproc = int(argv[6]) if argc > 6 else 4; os.makedirs(outdir, exist_ok=True); carry = [c1, c2]
    commit = os.environ.get('X28_COMMIT'); assert commit, 'give X28_COMMIT (the committed rules)'
    print('X28 step1b_contact; commit given:', commit, flush=True)
    for p in (os.path.abspath(__file__), lpath, f'{vo}/code/ra/depth_guard.py', f'{vo}/code/third_party/moge_pinned/moge/test/dataloader.py'): print('sha256', sha(p), p, flush=True)
    ids = [i for i, _ in json.load(open(lpath))['HAMMER']]; S = set(ids); A = sorted(i for i in ids if 'naked' not in i and naked(i) in S); print(f'{len(A)} twin pairs', flush=True)
    R = []
    with ProcessPoolExecutor(nproc, initializer=init, initargs=(vo, ids)) as ex, open(f'{outdir}/step1b_pairs.jsonl', 'w') as f:      # pass 1: every pair, no plant
        for k, r in enumerate(ex.map(one, [(a, []) for a in A], chunksize=2)): R.append(r); f.write(json.dumps(r)+'\n'); f.flush(); (k % 50 == 0) and print(f'{k} pairs', flush=True)
    lines, mk, res = summary(R, carry); [print(x, flush=True) for x in lines]
    # pass 2: the plants, drawn among usable pairs: 40 per size in each carrying scene, 40 per size in the other scenes together (seed 28102)
    usable = [r['a'] for r in R if 'h_cm' in r]; base = {r['a']: r['h_cm'] for r in R if 'h_cm' in r}; rng = np.random.default_rng(SEED_PLANT); jobs = {}
    for grp in ([[a for a in usable if scene_of(a) == s] for s in carry]+[[a for a in usable if scene_of(a) not in carry]]):
        for hc in (1., 4.):
            for a in (rng.choice(grp, PLANTS_PER, replace=True) if grp else []): jobs.setdefault(str(a), []).append(hc)
    P = []
    with ProcessPoolExecutor(nproc, initializer=init, initargs=(vo, ids)) as ex, open(f'{outdir}/step1b_plants.jsonl', 'w') as f:
        for r in ex.map(one, list(jobs.items()), chunksize=2):
            for p in r['plants']: q = dict(a=r['a'], h=p['h'], got=p['got'], why=p['why'], base=base[r['a']]); P.append(q); f.write(json.dumps(q)+'\n'); f.flush()
    cl, ctl = controls(P, carry); [print(x, flush=True) for x in cl]
    print(f'STEP 1b MARK: {mk if ctl else "VOID (positive control failed; the reading would have been " + mk + ")"}', flush=True)
    for fn in ('step1b_pairs.jsonl', 'step1b_plants.jsonl'): print('sha256 of', fn, sha(f'{outdir}/{fn}'), flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
