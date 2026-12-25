"""X33: which per-block signal predicts the real cost of removing or compressing a block of frozen MoGe-2 ViT-L, and is the
ranking a property of the model or of the scene domain? RULES.md is the specification; this file implements it.
Pure parts are tested by selftest.py; main() is the cluster job. Parts copied from X32 (frozen 6fd4461) are marked [X32].
usage (cluster): python x33.py <sample.json> <sample_nyu.json> <out dir> [--hard-stop-min 26]
Phases in priority order: cal (gradient + removal), nyu (gradient + removal), cal_svd, nyu_svd, held (removal + SVD, round-robin).
"""
import copy
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint

N_BLOCKS, TOKENS, SEED = 24, 3600, 20261225
MATS = ('attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2')
RANKS = {'attn.qkv': 576, 'attn.proj': 384, 'mlp.fc1': 614, 'mlp.fc2': 614}   # removes 25.002 % of a block's parameters (gate G2)
TAPS = (5, 11, 17, 23)
SAMPLE_SHA = '47679ab07683e25a80208e8a2c9e38f09ceac4c99fb8161d8710e6dd53dcfd18'   # X32's sample.json
NYU_SHA = '6d75a979985df27a19c3b1bb97941b29aa447db83b30df691d9d5fc9d4421251'      # sample_nyu.json
WEIGHTS_SHA = '3eefd4abb2102f38f12b2d1992e5ff15e4923e5431c67dd494afe157e0111cd5'  # microsoft/moge-2-vitl, reports/weights.csv
DINO_SHA = 'd5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428'     # dinov2_vitl14_pretrain.pth (DOWNLOADS.md)
DINO_REL = 'weights/dinov2/dinov2_vitl14_pretrain.pth'
SIZES = {'KITTI': (750, 375), 'NYUv2': (640, 480)}                                # MoGe benchmark settings (X24 prep.py)
STATS = ('g2', 'g2w2', 'gw', 'g2dw2', 'gdw')
PLANT_TARGET, PLANT_TOL, PLANT_LOW = 0.70, 0.02, 0.40


# ---------------------------------------------------------------- pure parts (no model)
def lin(blk, name):
    a, b = name.split('.')
    return getattr(getattr(blk, a), b)


def metrics(pred, gt, valid):
    """[X32] Per photo, raw metric depth. Predicted values that are not finite or <= 0 are set to 1e-3 m and counted (never dropped)."""
    v = valid & np.isfinite(gt) & (gt > 0)
    p = pred[v].astype(np.float64); g = gt[v].astype(np.float64)
    bad = ~np.isfinite(p) | (p <= 0); p[bad] = 1e-3
    e = float(np.median(np.log(p/g)))
    return dict(absrel=float(np.mean(np.abs(p-g)/g)), e=e, n=int(v.sum()), bad=int(bad.sum()),
                absrel_med=float(np.mean(np.abs(p*math.exp(-e)-g)/g)))       # X33 diagnostic: scale removed per photo (description only)


def removed_params(shapes, ranks):
    return sum(m*n - ranks[k]*(m+n) for k, (m, n) in shapes.items())


def grad_stats(g, w, dw):
    """Per matrix and photo: mean g^2 (Fisher, X32), sum g^2 w^2 (OBD), sum g w, sum g^2 dw^2 and sum g dw (dw = W - W_r of the SVD arm)."""
    g, w, dw = g.double(), w.double(), dw.double(); g2 = g*g
    return dict(g2=float(g2.mean()), g2w2=float((g2*w*w).sum()), gw=float((g*w).sum()), g2dw2=float((g2*dw*dw).sum()), gdw=float((g*dw).sum()))


def block_influence(x_in, x_out):
    """1 - cos(block input, block output), per token over channels, averaged over all tokens (class token included)."""
    return float(1-torch.nn.functional.cosine_similarity(x_in.double(), x_out.double(), dim=-1).mean())


def rel_delta(wm, wd):
    """Fine-tuning delta of one block: ||W_MoGe - W_DINOv2|| / ||W_DINOv2|| over its four matrices together; and each matrix's cosine."""
    num = sum(float(((a.double()-b.double())**2).sum()) for a, b in zip(wm, wd)); den = sum(float((b.double()**2).sum()) for b in wd)
    cos = [float((a.double()*b.double()).sum()/(a.double().norm()*b.double().norm())) for a, b in zip(wm, wd)]
    return math.sqrt(num/den), cos


def spearman(x, y):
    from scipy.stats import rankdata
    a, b = rankdata(x), rankdata(y); a = a-a.mean(); b = b-b.mean()
    return float((a*b).sum()/math.sqrt((a*a).sum()*(b*b).sum()))


def planted(cost, target=PLANT_TARGET, tol=PLANT_TOL):
    """Positive control: normal scores of the cost ranking plus seeded noise sized for Spearman ~ target; the first seed k whose realised
    Spearman with the cost lies within tol of the target is kept. Returns (signal, k, realised rho)."""
    from scipy.stats import norm, rankdata
    n = len(cost); z = norm.ppf(rankdata(cost)/(n+1)); z = z/z.std(); sig = math.sqrt(1/target**2-1)
    for k in range(10000):
        s = z+sig*np.random.default_rng([SEED, 7, k]).standard_normal(n); r = spearman(s, cost)
        if abs(r-target) <= tol:
            return s, k, r
    raise RuntimeError('planted: no draw within tolerance')


def interleave(items):
    """Round-robin over places, keeping each place's order: a cut-off pass still covers every place about equally."""
    by = {}
    for it in items:
        by.setdefault(it['place'], []).append(it)
    out, k = [], 0
    while len(out) < len(items):
        for p in by:
            if k < len(by[p]):
                out.append(by[p][k])
        k += 1
    return out


# ---------------------------------------------------------------- arm construction (tested on a toy stack in selftest.py)
class Cache:
    """Block 0's input and every block's output in the full pass of one photo."""
    def __init__(self):
        self.inp0, self.out = None, [None]*N_BLOCKS


class Replay(nn.Module):
    """Position l before the changed block: returns the full pass's output of block l (no compute). Holds no parameters."""
    def __init__(self, cache, l):
        super().__init__(); self.cache = cache; self.l = l

    def forward(self, x):
        return self.cache.out[self.l].clone()


class Skip(nn.Module):
    def forward(self, x):
        return x


def arm_blocks(orig, cache, kind, i, lowrank):
    """Block list of arm (kind, i): positions < i replay the full pass, position i is skipped or its SVD copy, later positions run."""
    mid = Skip() if kind == 'skip' else lowrank[i]
    return [Replay(cache, l) for l in range(i)] + [mid] + list(orig[i+1:])


def capture(orig, cache):
    hs = [orig[0].register_forward_pre_hook(lambda mod, a: setattr(cache, 'inp0', a[0].detach()))]
    for l, b in enumerate(orig):
        hs.append(b.register_forward_hook(lambda mod, a, o, l=l: cache.out.__setitem__(l, o.detach())))
    return hs


@torch.no_grad()
def make_lowrank(blk, ranks):
    """A copy of the block whose four matrices are their truncated SVD at the given ranks (factors multiplied back: same function)."""
    c = copy.deepcopy(blk)
    for k, r in ranks.items():
        W = lin(blk, k).weight.float(); U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        lin(c, k).weight.copy_((U[:, :r]*S[:r])@Vh[:r])
    for p in c.parameters():
        p.requires_grad_(False)
    return c


# ---------------------------------------------------------------- job helpers
def say(f, *a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); f.write(s+'\n'); f.flush()


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def setup_paths():
    vo = os.environ.get('VO', f"/common/users/{os.environ.get('USER', '')}/vo")
    sys.path[:0] = [f'{vo}/code/third_party/moge_pinned', f'{vo}/code/third_party/utils3d_moge_pinned']
    return vo


def load_model(vo, dev):
    """[X32]"""
    import glob
    from moge.model.v2 import MoGeModel
    p = sorted(glob.glob(f'{vo}/weights/hf/hub/models--microsoft--moge-2-vitl/snapshots/*/*.pt'))[0]
    assert sha(p) == WEIGHTS_SHA, 'MoGe-2 file is not the one in reports/weights.csv'
    m = MoGeModel.from_pretrained(p).to(dev).eval()
    for q in m.parameters():
        q.requires_grad_(False)
    return m


def load_photos(vo, items, set_name):
    """[X32], generalised to the set's benchmark size."""
    import types
    stub = types.ModuleType('pipeline')
    stub.Sequential = stub.Parallel = stub.Buffer = lambda *a, **k: None
    sys.modules.setdefault('pipeline', stub)
    from moge.test.dataloader import EvalDataLoaderPipeline as Loader
    W, H = SIZES[set_name]
    L = Loader(os.path.join(vo, 'data/moge_eval', set_name), W, H, depth_unit=1.0)
    out = []
    for it in items:
        assert it['set'] == set_name
        q = L._process_instance(L._load_instance(L.filenames.index(it['id'])))
        assert q.get('label_type') != 'invalid', it['id']
        Kn = q['intrinsics'].numpy()
        out.append(dict(it, image=q['image'], depth=q['depth'].numpy(), valid=q['depth_mask'].numpy(),
                        fov=float(np.degrees(2*np.arctan(0.5/Kn[0, 0])))))
    return out


class Once:
    """[X32] One network pass per photo; MoGe's own infer() then runs for U and K on copies of that pass."""
    def __init__(self, m):
        self.m, self.net, self.kept = m, m.forward, None; m.forward = self.fwd

    def fwd(self, image, num_tokens):
        if self.kept is None:
            self.kept = self.net(image, num_tokens=num_tokens)
        return {k: v.clone() for k, v in self.kept.items()}

    @torch.inference_mode()
    def __call__(self, ph, dev):
        self.kept = None; x = ph['image'].to(dev); out = {}
        for cam, v in (('U', None), ('K', ph['fov'])):
            d = self.m.infer(x, num_tokens=TOKENS, fov_x=v, apply_mask=False, use_fp16=False)['depth'].float().cpu().numpy()
            out[cam] = metrics(d, ph['depth'], ph['valid'])
        return out


def implicit_shift(pts, mbin, focal, s0, size=(64, 64)):
    """[X32] Value s0 (MoGe's solver); gradient of the shift minimising MoGe's objective (implicit function theorem)."""
    from moge.utils.geometry_torch import normalized_view_plane_uv
    H, W = pts.shape[1:3]
    uv = normalized_view_plane_uv(W, H, dtype=pts.dtype, device=pts.device)
    P = torch.nn.functional.interpolate(pts.permute(0, 3, 1, 2), size, mode='nearest').permute(0, 2, 3, 1)
    uvl = torch.nn.functional.interpolate(uv[None].permute(0, 3, 1, 2), size, mode='nearest')[0].permute(1, 2, 0)
    ml = torch.nn.functional.interpolate(mbin.float()[:, None], size, mode='nearest')[:, 0] > 0
    out = []
    for i in range(P.shape[0]):
        q, u, f, s = P[i][ml[i]], uvl[ml[i]], focal[i], s0[i].detach()
        w = 1/(q[:, 2]+s); r = f*q[:, :2]*w[:, None]-u; dr = -f*q[:, :2]*(w**2)[:, None]; d2r = 2*f*q[:, :2]*(w**3)[:, None]
        g = 2*(r*dr).sum(); h = 2*((dr*dr).sum()+(r*d2r).sum())
        s1 = s-g/h; out.append(s0[i]+(s1-s1.detach()))
    return torch.stack(out)


def k_depth(m, out, ph, dev, implicit=False):
    """[X32] MoGe-2's K-mode depth, written out so it is differentiable."""
    from moge.utils.geometry_torch import recover_focal_shift
    pts, mask, ms = out['points'].float(), out['mask'].float(), out['metric_scale'].float()
    H, W = pts.shape[1:3]; ar = W/H
    focal = torch.as_tensor(ar/(1+ar**2)**0.5/math.tan(math.radians(ph['fov'])/2), device=dev, dtype=torch.float32)[None]
    _, shift = recover_focal_shift(pts.detach(), mask > 0.5, focal=focal)
    if implicit:
        shift = implicit_shift(pts, mask > 0.5, focal, shift)
    return (pts[..., 2]+shift[:, None, None])*ms[:, None, None]


class Ckpt(nn.Module):
    """[X32] Only if the gradient pass runs out of GPU memory: the same block, activations recomputed in the backward pass."""
    def __init__(self, blk):
        super().__init__(); self.blk = blk

    def forward(self, x):
        return torch.utils.checkpoint.checkpoint(self.blk, x, use_reentrant=False)


class Clock:
    def __init__(self, t0, hard_min, log):
        self.t0, self.hard, self.log, self.stopped = t0, hard_min*60, log, None

    def ok(self, what, last):
        if self.stopped is None and time.time()-self.t0+1.3*last > self.hard:
            self.stopped = what; say(self.log, f'HARD STOP before {what} (elapsed {(time.time()-self.t0)/60:.1f} min)')
        return self.stopped is None


def grad_pass(m, net, photos, lowrank, dev, log, clock, tag):
    """Signals (a), (b) and the description-only gradient signals: one backward pass per photo of X32's depth loss."""
    bb = m.encoder.backbone; orig = list(bb.blocks)
    W = [[lin(orig[b], k).weight for k in MATS] for b in range(N_BLOCKS)]
    G = [[orig[b].ls1.gamma, orig[b].ls2.gamma] for b in range(N_BLOCKS)]
    R = [[lin(lowrank[b], k).weight for k in MATS] for b in range(N_BLOCKS)]
    params = [w for row in W for w in row]+[g for row in G for g in row]
    n = len(photos); st = {k: np.full((n, N_BLOCKS, len(MATS)), np.nan) for k in STATS}
    gate = np.full((n, N_BLOCKS, 2), np.nan); lossv = np.full(n, np.nan); nval = np.zeros(n, int); done = 0
    for p in params:
        p.requires_grad_(True)
    for attempt in ('plain', 'checkpointed'):
        try:
            last = 0.0
            for i, ph in enumerate(photos):
                if not clock.ok(f'{tag} gradient photo {i+1}', last):
                    break
                ta = time.time()
                for p in params:
                    p.grad = None
                out = net(ph['image'][None].to(dev), num_tokens=TOKENS)
                d = k_depth(m, out, ph, dev, implicit=True)[0]
                g = torch.from_numpy(ph['depth']).to(dev); v = torch.from_numpy(ph['valid']).to(dev) & (g > 0) & (d > 0)
                loss = ((torch.log(d[v])-torch.log(g[v]))**2).mean(); loss.backward()
                with torch.no_grad():
                    for b in range(N_BLOCKS):
                        for j in range(len(MATS)):
                            for k, val in grad_stats(W[b][j].grad, W[b][j], W[b][j]-R[b][j]).items():
                                st[k][i, b, j] = val
                        for j in range(2):
                            gate[i, b, j] = float((G[b][j].grad.double()*G[b][j].double()).sum())
                lossv[i] = float(loss.detach()); nval[i] = int(v.sum()); done = i+1; last = time.time()-ta
                if not (np.isfinite(lossv[i]) and all(np.isfinite(st[k][i]).all() for k in STATS) and np.isfinite(gate[i]).all()):
                    say(log, f'{tag} gradient: NON-FINITE loss or statistic on photo {i+1} ({ph["id"]}), valid {nval[i]}')
                if i % 16 == 0:
                    say(log, f'{tag} gradient ({attempt}) photo {i+1}/{n} loss {lossv[i]:.4f} valid {nval[i]} {last:.1f}s')
            break
        except torch.cuda.OutOfMemoryError:
            if attempt == 'checkpointed':
                raise
            say(log, f'{tag} gradient: out of GPU memory; restarting from photo 1 with checkpointed blocks (same values)')
            out = d = loss = None; torch.cuda.empty_cache(); bb.blocks = nn.ModuleList([Ckpt(b) for b in orig])
    bb.blocks = nn.ModuleList(orig)
    for p in params:
        p.requires_grad_(False); p.grad = None
    numel = [lin(orig[0], k).weight.numel() for k in MATS]
    return dict(ids=[ph['id'] for ph in photos], places=[ph['place'] for ph in photos], done=done, numel=numel, mats=MATS,
                loss=lossv.tolist(), n_valid=nval.tolist(), gate=gate.tolist(), **{k: v.tolist() for k, v in st.items()})


def run_arm(once, ph, dev):
    """One arm on one photo. An exception never ends the run: the line records it and analyze.py applies RULES section 2's rule."""
    try:
        return once(ph, dev), None
    except Exception as e:  # noqa: BLE001
        return None, f'{type(e).__name__}: {str(e)[:200]}'


def line(phase, domain, arm, ph, r, err):
    d = dict(phase=phase, domain=domain, arm=arm, id=ph['id'], place=ph['place'])
    if err:
        d['error'] = err
    else:
        d.update({f'{c}_{k}': v for c in 'UK' for k, v in r[c].items()})
    return d


def gt_pass(m, once, photos, kinds, lowrank, dev, log, clock, rec, phase, domain):
    """Ground truth: per photo, the full pass (cached) and the arms skip_i / svd_i for every block i.
    Returns the per-photo block influence and the ids it belongs to."""
    bb = m.encoder.backbone; orig = list(bb.blocks); cache = Cache(); bi, bi_ids = [], []; last = 0.0; nerr = 0
    arms = [(k, i) for k in kinds for i in range(N_BLOCKS)]
    for n_ph, ph in enumerate(photos):
        if not clock.ok(f'{phase} photo {n_ph+1}', last):
            break
        ta = time.time(); hs = capture(orig, cache)
        try:
            r, err = run_arm(once, ph, dev)
        finally:
            for h in hs:
                h.remove()
        if err:                                       # no full pass: no cache and no arms; the photo is recorded as failed
            rec.write(json.dumps(line(phase, domain, 'full', ph, None, err))+'\n'); rec.flush()
            say(log, f'{phase}: FULL PASS FAILED on {ph["id"]}: {err}'); continue
        lines = [line(phase, domain, 'full', ph, r, None)]
        with torch.inference_mode():
            bi.append([block_influence(cache.inp0 if l == 0 else cache.out[l-1], cache.out[l]) for l in range(N_BLOCKS)]); bi_ids.append(ph['id'])
        for kind, i in arms:
            bb.blocks = nn.ModuleList(arm_blocks(orig, cache, kind, i, lowrank))
            try:
                r, err = run_arm(once, ph, dev)
            finally:
                bb.blocks = nn.ModuleList(orig)
            if err:
                nerr += 1
                if nerr <= 20:
                    say(log, f'{phase}: arm {kind}{i} failed on {ph["id"]}: {err}')
            lines.append(line(phase, domain, f'{kind}{i}', ph, r, err))
        for ln in lines:                              # a photo's lines are written together, after all its arms
            rec.write(json.dumps(ln)+'\n')
        rec.flush(); last = time.time()-ta
        if n_ph == 0:
            say(log, f'{phase}: first photo {last:.1f}s ({len(arms)} arms); projected end of this phase at '
                     f'{(time.time()-clock.t0+last*(len(photos)-1))/60:.1f} min (hard stop {clock.hard/60:.0f} min)')
        elif n_ph % 16 == 0:
            say(log, f'{phase}: photo {n_ph+1}/{len(photos)} in {last:.1f}s; arm failures so far {nerr}')
    assert list(bb.blocks) == orig
    return bi, bi_ids


def job_costs(path, phase, kind):
    """The job's own arithmetic (independent of analyze.py), for the planted control: mean over complete photos of
    K AbsRel(kind_b) - K AbsRel(full); a failed arm takes the phase's worst finite K AbsRel (RULES section 2)."""
    rows = [json.loads(x) for x in open(path) if x.strip()]
    rows = [r for r in rows if r['phase'] == phase]
    worst = max(r['K_absrel'] for r in rows if 'error' not in r)
    R = {}
    for r in rows:
        R.setdefault(r['arm'], {})[r['id']] = worst if 'error' in r else r['K_absrel']
    full = {i for i, r in ((r['id'], r) for r in rows if r['arm'] == 'full') if 'error' not in r}
    ids = [i for i in R['full'] if i in full and all(i in R.get(f'{kind}{b}', {}) for b in range(N_BLOCKS))]
    return ids, np.array([np.mean([R[f'{kind}{b}'][i]-R['full'][i] for i in ids]) for b in range(N_BLOCKS)])


PHASES = (('cal', 'KITTI', 'cal', True, ('skip',)), ('nyu', 'NYUv2', 'nyu', True, ('skip',)),
          ('cal_svd', 'KITTI', 'cal', False, ('svd',)), ('nyu_svd', 'NYUv2', 'nyu', False, ('svd',)),
          ('held', 'KITTI', 'held', False, ('skip', 'svd')))


def run_phases(m, once, sets, lowrank, dev, log, clock, outdir, phases=PHASES):
    """All phases in priority order; returns the status. Writes signals_<phase>.json, cost_<phase>.json (cal, cal_svd), planted.json."""
    import analyze as AN
    bb = m.encoder.backbone; orig = list(bb.blocks); sums0 = weight_sums(orig); status = {}
    path = os.path.join(outdir, 'records.jsonl'); rec = open(path, 'a')
    for phase, domain, key, grad, kinds in phases:
        if clock.stopped:
            break
        photos = sets[key]; ts = time.time(); sig = {}
        if grad:
            sig = grad_pass(m, once.net, photos, lowrank, dev, log, clock, phase)
        bi, bi_ids = gt_pass(m, once, photos, kinds, lowrank, dev, log, clock, rec, phase, domain)
        sig.update(bi=bi, bi_ids=bi_ids)
        json.dump(sig, open(os.path.join(outdir, f'signals_{phase}.json'), 'w'))
        if weight_sums(orig) != sums0 or list(bb.blocks) != orig:
            say(log, f'STOP G4: weights or block list changed during {phase}'); status[phase] = 'G4 failed'; break
        status[phase] = dict(photos_gt=len(bi), photos_grad=sig.get('done'), of=len(photos), seconds=round(time.time()-ts))
        say(log, f'phase {phase}: ground truth on {len(bi)}/{len(photos)} photos, gradient {sig.get("done")}; {time.time()-ts:.0f}s; '
                 f'total {(time.time()-clock.t0)/60:.1f} min')
        if phase in ('cal', 'cal_svd') and bi:
            kind = kinds[0]; R, order, place = AN.load_records(path)
            out = dict(phase=phase, kind=kind, protocol=AN.PROTOCOL, note='calibration photos only; cost = metric(arm) - metric(full), mean over photos')
            for f in AN.FIELDS:
                ids, pl, D = AN.cost(R, order, place, phase, kind, f)
                out.setdefault('cost', {})[f] = D.mean(0).tolist() if len(ids) else None
            out.update(n_photos=len(ids), ids=ids, failures=AN.failures(R, phase))
            json.dump(out, open(os.path.join(outdir, f'cost_{phase}.json'), 'w'), indent=1)
            say(log, f'cost_{phase}.json written ({len(ids)} photos)')
        if phase == 'cal' and len(bi) == len(photos):
            # planted positive controls, from the job's own arithmetic on the records; analyze.py must recover them from the same files
            ids, cost = job_costs(path, 'cal', 'skip'); res = {}
            for name, target in (('planted', PLANT_TARGET), ('planted_04', PLANT_LOW)):
                s, k, r = planted(cost, target)
                res[name] = dict(signal=s.tolist(), seed_k=k, rho_job=r, target=target, tol=PLANT_TOL)
            json.dump(res, open(os.path.join(outdir, 'planted.json'), 'w'))
            say(log, f"planted controls: realised Spearman {res['planted']['rho_job']:.4f} (target .70), {res['planted_04']['rho_job']:.4f} (target .40)")
    rec.close()
    return status


def weight_sums(orig):
    return [float(lin(b, k).weight.double().sum()) for b in orig for k in MATS]+[float(b.ls1.gamma.double().sum()+b.ls2.gamma.double().sum()) for b in orig]


def main(argc: int, *argv: str) -> int:
    sample, sample_nyu, outdir = argv[1], argv[2], argv[3]
    hard = float(argv[argv.index('--hard-stop-min')+1]) if '--hard-stop-min' in argv else 26.0
    os.makedirs(outdir, exist_ok=True); t0 = time.time()
    if os.path.exists(os.path.join(outdir, 'records.jsonl')):
        print('STOP G0: records.jsonl already exists in the output folder; use a new folder'); return 2
    log = open(os.path.join(outdir, 'run.out.txt'), 'a'); clock = Clock(t0, hard, log)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    vo = setup_paths()
    say(log, f'X33 start dev={dev} code sha256 {sha(os.path.abspath(__file__))} sample {sha(sample)} nyu {sha(sample_nyu)}')
    if sha(sample) != SAMPLE_SHA or sha(sample_nyu) != NYU_SHA:
        say(log, 'STOP G0: a sample file is not the frozen one'); return 3
    if dev == 'cuda':
        say(log, 'gpu', torch.cuda.get_device_name(0), f'{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB')
    S, SN = json.load(open(sample)), json.load(open(sample_nyu))
    m = load_model(vo, dev); bb = m.encoder.backbone; orig = list(bb.blocks)
    assert not getattr(bb, 'chunked_blocks', False) and len(orig) == N_BLOCKS and getattr(bb, 'num_register_tokens', 0) == 0
    taps = tuple(int(x) for x in m.encoder.intermediate_layers)
    say(log, f'G0b taps {taps} (expected {TAPS}); register tokens {getattr(bb, "num_register_tokens", 0)}; LayerScale {all(hasattr(b.ls1, "gamma") for b in orig)}')
    if taps != TAPS or not all(hasattr(b.ls1, 'gamma') and hasattr(b.ls2, 'gamma') for b in orig):
        say(log, 'STOP G0b'); return 3
    shapes = {k: tuple(lin(orig[0], k).weight.shape) for k in MATS}
    BT = sum(p.numel() for p in orig[0].parameters()); rem = removed_params(shapes, RANKS)
    say(log, f'G2 SVD arm removes {rem} of {BT} block parameters = {100*rem/BT:.4f}% (must lie in [25.00, 25.10])')
    if not 0.25 <= rem/BT <= 0.251:
        say(log, 'STOP G2'); return 4

    # (c) fine-tuning delta against the public DINOv2 ViT-L/14 weights (G3; a failure only removes (c) from the verdict)
    dino = dict(ok=False)
    p = os.path.join(vo, DINO_REL)
    if os.path.exists(p) and sha(p) == DINO_SHA:
        sd = torch.load(p, map_location='cpu', weights_only=True)
        keys = [f'blocks.{b}.{k}.weight' for b in range(N_BLOCKS) for k in MATS]
        if all(k in sd and tuple(sd[k].shape) == tuple(lin(orig[int(k.split('.')[1])], k.split('.', 2)[2][:-7]).weight.shape) for k in keys):
            per, cos = [], []
            for b in range(N_BLOCKS):
                r, c = rel_delta([lin(orig[b], k).weight.cpu() for k in MATS], [sd[f'blocks.{b}.{k}.weight'] for k in MATS]); per.append(r); cos.append(c)
            allp = []                                 # description only: every parameter of the block (norms, biases, LayerScales too)
            for b in range(N_BLOCKS):
                named = dict(orig[b].named_parameters())
                allp.append(rel_delta([named[n].cpu() for n in named], [sd[f'blocks.{b}.{n}'] for n in named])[0]
                            if all(f'blocks.{b}.{n}' in sd for n in named) else None)
            med = float(np.median(np.array(cos)))
            dino = dict(ok=med >= 0.5, delta=per, delta_all_params=allp, cos=cos, median_cos=med, sha256=DINO_SHA)
            say(log, f'G3 DINOv2 base: median cosine over 96 matrices {med:.4f} (needs >= 0.5); delta range {min(per):.4f}..{max(per):.4f}')
        else:
            say(log, 'G3: DINOv2 keys or shapes do not match; (c) NOT MEASURED')
        del sd
    else:
        say(log, 'G3: DINOv2 file missing or sha256 differs; (c) NOT MEASURED')
    json.dump(dino, open(os.path.join(outdir, 'dino.json'), 'w'))

    cal = load_photos(vo, S['calibration'], 'KITTI'); held = interleave(load_photos(vo, S['held_out'], 'KITTI'))
    nyu = load_photos(vo, SN['indoor'], 'NYUv2')
    say(log, f'photos: calibration {len(cal)}, held-out {len(held)} (round-robin over {len({p["place"] for p in held})} drives), indoor {len(nyu)}; {time.time()-t0:.0f}s')

    # G1 [X32]: the written-out K depth equals infer()'s K depth on calibration photo 1
    ph = cal[0]
    with torch.no_grad():
        dk = k_depth(m, m.forward(ph['image'][None].to(dev), num_tokens=TOKENS), ph, dev)[0].cpu().numpy()
        di = m.infer(ph['image'].to(dev), num_tokens=TOKENS, fov_x=ph['fov'], apply_mask=False, use_fp16=False)['depth'].cpu().numpy()
    ok = np.isfinite(di) & (di > 0); g1 = float(np.max(np.abs(dk[ok]-di[ok])/di[ok]))
    say(log, f'G1 written-out K depth vs infer: max rel diff {g1:.2e} (limit 1e-4)')
    if not g1 <= 1e-4:
        say(log, 'STOP G1'); return 3

    once = Once(m)
    lowrank = [make_lowrank(orig[b], RANKS) for b in range(N_BLOCKS)]
    say(log, f'SVD copies of the 24 blocks made; {time.time()-t0:.0f}s')

    # G1c: replaying positions < i reproduces the full model; G1d: the skip arm with replay equals the skip arm run in full
    cache = Cache(); hs = capture(orig, cache); ref = once(cal[0], dev)
    for h in hs:
        h.remove()
    g1c = 0.0
    for i in (1, 12, 23):
        bb.blocks = nn.ModuleList([Replay(cache, l) for l in range(i)]+orig[i:]); got = once(cal[0], dev); bb.blocks = nn.ModuleList(orig)
        g1c = max(g1c, max(abs(ref[c]['absrel']-got[c]['absrel']) for c in 'UK'))
    bb.blocks = nn.ModuleList(arm_blocks(orig, cache, 'skip', 12, lowrank)); a1 = once(cal[0], dev)
    bb.blocks = nn.ModuleList(orig[:12]+[Skip()]+orig[13:]); a2 = once(cal[0], dev); bb.blocks = nn.ModuleList(orig)
    g1d = max(abs(a1[c]['absrel']-a2[c]['absrel']) for c in 'UK')
    say(log, f'G1c replay identity |d absrel| {g1c:.1e}; G1d skip with/without replay |d absrel| {g1d:.1e} (limits 1e-7)')
    if not (g1c <= 1e-7 and g1d <= 1e-7):
        say(log, 'STOP G1c/G1d'); return 3

    status = dict(phases=run_phases(m, once, dict(cal=cal, nyu=nyu, held=held), lowrank, dev, log, clock, outdir))
    status.update(stopped_before=clock.stopped, minutes=round((time.time()-t0)/60, 2))
    json.dump(status, open(os.path.join(outdir, 'status.json'), 'w'))
    say(log, f'X33 end {time.time()-t0:.0f}s; {json.dumps(status)}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
