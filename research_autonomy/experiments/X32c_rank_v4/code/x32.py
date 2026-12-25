"""X32: does per-block Fisher score decide what to keep (low rank) and what to thread back (loop / tie) in MoGe-2 ViT-L's encoder?
RULES.md is the specification; this file implements it. Library (pure parts are tested by selftest.py) and the job (main).
usage (cluster): python x32.py <sample.json> <out dir> [--hard-stop-min 45] [--gates-only]
"""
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

N_BLOCKS, CUT_BLOCKS, TOKENS, SEED = 24, 6, 3600, 20261225
MATS = ('attn.qkv', 'attn.proj', 'mlp.fc1', 'mlp.fc2')
TAPS = (5, 11, 17, 23)                              # blocks whose outputs MoGe-2 ViT-L reads (gate G0b); 23 also gives the class token
EVEN = (2, 6, 10, 14, 18, 22)                       # C_B: every 4th block, the uniform spread for threading, touching no tap
SAMPLE_SHA = '47679ab07683e25a80208e8a2c9e38f09ceac4c99fb8161d8710e6dd53dcfd18'
WEIGHTS_SHA = '3eefd4abb2102f38f12b2d1992e5ff15e4923e5431c67dd494afe157e0111cd5'   # microsoft/moge-2-vitl, reports/weights.csv
KITTI_WH = (750, 375)                               # MoGe benchmark setting for KITTI
VERDICT_ARMS = ('full', 'C', 'A', 'D_A', 'E_A0', 'E_A1', 'E_A2', 'B', 'C_B', 'D_B', 'E_B0', 'E_B1', 'E_B2')
DESCRIPTIVE_ARMS = ('B0', 'Bp')


# ---------------------------------------------------------------- pure parts (no model)
def lin(blk, name):
    a, b = name.split('.')
    return getattr(getattr(blk, a), b)


def be(m, n):
    """Break-even rank: a rank-r factor of an m x n matrix costs r(m+n); it saves only while r(m+n) < mn."""
    return m*n/(m+n)


def ranks_from_fracs(fracs, shapes, budget):
    """fracs[b]: kept fraction of block b's matrices (>= 1 means dense). shapes: {mat: (m, n)}.
    Floor each rank, then add single rank units by largest remainder while the total stays <= budget.
    Returns ranks[b][mat] (int; -1 = dense) and the total kept cost."""
    r, rem, cost = [], [], 0
    for b, f in enumerate(fracs):
        rb = {}
        for mat, (m, n) in shapes.items():
            if f >= 1:
                rb[mat] = -1; cost += m*n
            else:
                x = max(f, 0.0)*be(m, n); k = int(math.floor(x)); rb[mat] = k; cost += k*(m+n); rem.append((x-k, b, mat))
        r.append(rb)
    for _, b, mat in sorted(rem, key=lambda t: (-t[0], t[1], MATS.index(t[2]))):
        m, n = shapes[mat]
        if cost + (m+n) <= budget and (r[b][mat]+1)*(m+n) < m*n:
            r[b][mat] += 1; cost += m+n
    return r, cost


def cost_of(fracs, shapes):
    return sum((m*n if f >= 1 else max(f, 0.0)*be(m, n)*(m+n)) for f in fracs for (m, n) in shapes.values())


def proportional_fracs(scores, shapes, budget):
    """A: f_b = min(1, lam * s_b), lam by bisection so the (unrounded) cost equals the budget."""
    s = np.asarray(scores, dtype=np.float64)
    lo, hi = 0.0, 1.0/max(s.min(), 1e-300)
    for _ in range(200):
        mid = (lo+hi)/2
        if cost_of(np.minimum(1.0, mid*s), shapes) > budget:
            hi = mid
        else:
            lo = mid
    return np.minimum(1.0, lo*s)


def uniform_frac(shapes, budget):
    return budget/sum(m*n for (m, n) in shapes.values())/N_BLOCKS


def reversed_assignment(fracs, scores):
    """D_A: the same fractions, given in reverse score order (the highest score gets what the lowest got)."""
    order = np.argsort(-np.asarray(scores), kind='stable')
    f = np.empty(len(fracs)); src = np.asarray(fracs)[order]
    f[order[::-1]] = src
    return f


def feedback_seq(removed, n=N_BLOCKS):
    """B (the owner's loop): each maximal run [a..b] of removed blocks (length L) is filled by threading block a-1's output back into
    position a-L and running those L positions again (cyclically if fewer than L positions exist before a). Returns eff[pos] = block run."""
    removed = sorted(set(removed)); assert 0 not in removed and all(0 < x < n for x in removed)
    eff, runs = list(range(n)), []
    for x in removed:
        if runs and runs[-1][1] == x-1:
            runs[-1][1] = x
        else:
            runs.append([x, x])
    for a, b in runs:
        L = b-a+1; span = list(range(max(0, a-L), a))
        for t in range(L):
            eff[a+t] = eff[span[t % len(span)]]
    return eff


def neighbour_seq(removed, scores, n=N_BLOCKS):
    """B' (the brief's literal tying): each removed block runs the kept neighbour (nearest kept on each side) with the higher score."""
    removed = set(removed); kept = [k for k in range(n) if k not in removed]; eff = list(range(n))
    for x in sorted(removed):
        left = max([k for k in kept if k < x], default=None); right = min([k for k in kept if k > x], default=None)
        cand = [k for k in (left, right) if k is not None]
        eff[x] = max(cand, key=lambda k: (scores[k], -k))
    return eff


def lowest(scores, k, exclude=(0,)):
    return sorted([b for b in np.argsort(scores, kind='stable').tolist() if b not in exclude][:k])


def highest(scores, k, exclude=(0,)):
    return sorted([b for b in np.argsort(-np.asarray(scores), kind='stable').tolist() if b not in exclude][:k])


def random_blocks(seed, k, n=N_BLOCKS):
    return sorted(np.random.default_rng([SEED, 2, seed]).choice(np.arange(1, n), k, replace=False).tolist())


def random_perm(fracs, seed):
    return np.asarray(fracs)[np.random.default_rng([SEED, 1, seed]).permutation(len(fracs))]


def metrics(pred, gt, valid):
    """Per photo, raw metric depth. Predicted values that are not finite or <= 0 are set to 1e-3 m and counted (never dropped)."""
    v = valid & np.isfinite(gt) & (gt > 0)
    p = pred[v].astype(np.float64); g = gt[v].astype(np.float64)
    bad = ~np.isfinite(p) | (p <= 0); p[bad] = 1e-3
    return dict(absrel=float(np.mean(np.abs(p-g)/g)), e=float(np.median(np.log(p/g))), n=int(v.sum()), bad=int(bad.sum()))


# ---------------------------------------------------------------- model parts
def attn_branch(blk, x):
    return blk.ls1(blk.attn(blk.norm1(x)))


def mlp_branch(blk, x):
    return blk.ls2(blk.mlp(blk.norm2(x)))


class Pos(nn.Module):
    """One position of the encoder: its own block (a is None) or another block run again with two fitted scalars (attention, MLP)."""
    def __init__(self, blk, a=None, m=None):
        super().__init__(); self.blk = blk; self.a = a; self.m = m

    def forward(self, x):
        if self.a is None:
            return self.blk(x)
        x = x + self.a*attn_branch(self.blk, x)
        return x + self.m*mlp_branch(self.blk, x)


def block_total(blk):
    return sum(p.numel() for p in blk.parameters())


def unique_params(backbone, blocks_list):
    """Parameters reachable from the encoder as it will run: its non-block parameters plus each distinct block used."""
    ids = {id(p): p for name, p in backbone.named_parameters() if not name.startswith('blocks.')}
    for b in blocks_list:
        for p in b.parameters():
            ids[id(p)] = p
    return sum(p.numel() for p in ids.values())


@torch.inference_mode()
def fit_alphas(blocks, eff, X0, chunk=8, fit=True):
    """Greedy, left to right, on the calibration photos: at each position that runs another block, the attention scalar and then the MLP
    scalar are the least-squares fits that bring the compressed stream closest to the full model's stream after that branch.
    fit=False gives B0 (drop: both scalars 0). Returns {pos: (a, m)} and the final relative distance ||x_c - x_f|| / ||x_f||."""
    assert len(eff) == len(blocks)
    xf, xc, out = X0.clone(), X0.clone(), {}
    N = X0.shape[0]; cs = [slice(i, min(i+chunk, N)) for i in range(0, N, chunk)]
    for l in range(len(eff)):
        bl = blocks[l]; xf_mid = torch.empty_like(xf); xf_nx = torch.empty_like(xf)
        for c in cs:
            xf_mid[c] = xf[c]+attn_branch(bl, xf[c]); xf_nx[c] = xf_mid[c]+mlp_branch(bl, xf_mid[c])
        p = eff[l]
        if p == l:
            for c in cs:
                xc[c] = bl(xc[c])
        else:
            bp = blocks[p]; a = m = 0.0
            if fit:
                num = den = 0.0
                for c in cs:
                    d = attn_branch(bp, xc[c]).double(); num += float((d*(xf_mid[c].double()-xc[c].double())).sum()); den += float((d*d).sum())
                a = num/den
            for c in cs:
                xc[c] = xc[c]+a*attn_branch(bp, xc[c])
            if fit:
                num = den = 0.0
                for c in cs:
                    d = mlp_branch(bp, xc[c]).double(); num += float((d*(xf_nx[c].double()-xc[c].double())).sum()); den += float((d*d).sum())
                m = num/den
            for c in cs:
                xc[c] = xc[c]+m*mlp_branch(bp, xc[c])
            out[l] = (a, m)
        xf = xf_nx
    return out, float((xc-xf).double().norm()/xf.double().norm())


# ---------------------------------------------------------------- job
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
    import glob
    from moge.model.v2 import MoGeModel
    p = sorted(glob.glob(f'{vo}/weights/hf/hub/models--microsoft--moge-2-vitl/snapshots/*/*.pt'))[0]
    assert sha(p) == WEIGHTS_SHA, 'MoGe-2 file is not the one in reports/weights.csv'
    m = MoGeModel.from_pretrained(p).to(dev).eval()
    for q in m.parameters():
        q.requires_grad_(False)
    return m


def load_photos(vo, items):
    import types
    stub = types.ModuleType('pipeline')              # the loader's threading helper is not needed (as in X24's prep.py)
    stub.Sequential = stub.Parallel = stub.Buffer = lambda *a, **k: None
    sys.modules.setdefault('pipeline', stub)
    from moge.test.dataloader import EvalDataLoaderPipeline as Loader
    W, H = KITTI_WH
    L = Loader(os.path.join(vo, 'data/moge_eval/KITTI'), W, H, depth_unit=1.0)
    out = []
    for it in items:
        q = L._process_instance(L._load_instance(L.filenames.index(it['id'])))
        assert q.get('label_type') != 'invalid', it['id']
        Kn = q['intrinsics'].numpy()
        out.append(dict(it, image=q['image'], depth=q['depth'].numpy(), valid=q['depth_mask'].numpy(),
                        fov=float(np.degrees(2*np.arctan(0.5/Kn[0, 0])))))
    return out


class Once:
    """One network pass per photo; MoGe's own infer() then runs for U and K on copies of that pass."""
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
    """The value is s0 (MoGe's own solver). The gradient is that of the shift minimising MoGe's objective
    sum |focal * xy/(z+s) - uv|^2 over the same nearest-downsampled masked points (implicit function theorem: one exact Newton step
    whose value is removed). So a uniform change of z is cancelled by the shift, as it is in infer()."""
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
    """MoGe-2's K-mode depth, written out so it is differentiable. The shift is solved by MoGe's recover_focal_shift on detached points, as
    infer() solves it; with implicit=True its gradient is added by implicit_shift (value unchanged)."""
    from moge.utils.geometry_torch import recover_focal_shift
    pts, mask, ms = out['points'].float(), out['mask'].float(), out['metric_scale'].float()
    H, W = pts.shape[1:3]; ar = W/H
    focal = torch.as_tensor(ar/(1+ar**2)**0.5/math.tan(math.radians(ph['fov'])/2), device=dev, dtype=torch.float32)[None]
    _, shift = recover_focal_shift(pts.detach(), mask > 0.5, focal=focal)
    if implicit:
        shift = implicit_shift(pts, mask > 0.5, focal, shift)
    return (pts[..., 2]+shift[:, None, None])*ms[:, None, None]


class Ckpt(nn.Module):
    """Used only if the Fisher pass runs out of GPU memory: the same block, its activations recomputed in the backward pass."""
    def __init__(self, blk):
        super().__init__(); self.blk = blk

    def forward(self, x):
        return torch.utils.checkpoint.checkpoint(self.blk, x, use_reentrant=False)


def fisher(m, photos, dev, log):
    bb = m.encoder.backbone; orig = list(bb.blocks); W = [[lin(orig[b], k).weight for k in MATS] for b in range(N_BLOCKS)]
    for row in W:
        for w in row:
            w.requires_grad_(True)
    per = np.zeros((len(photos), N_BLOCKS, len(MATS)))
    for attempt in ('plain', 'checkpointed'):
        try:
            for i, ph in enumerate(photos):
                for row in W:
                    for w in row:
                        w.grad = None
                out = m.forward(ph['image'][None].to(dev), num_tokens=TOKENS)
                d = k_depth(m, out, ph, dev, implicit=True)[0]
                g = torch.from_numpy(ph['depth']).to(dev); v = torch.from_numpy(ph['valid']).to(dev) & (g > 0) & (d > 0)
                loss = ((torch.log(d[v])-torch.log(g[v]))**2).mean(); loss.backward()
                for b in range(N_BLOCKS):
                    for j, w in enumerate(W[b]):
                        per[i, b, j] = float((w.grad.double()**2).mean())
                if i % 16 == 0:
                    say(log, f'fisher ({attempt}) photo {i+1}/{len(photos)} loss {float(loss):.4f} valid {int(v.sum())}')
            break
        except torch.cuda.OutOfMemoryError:
            if attempt == 'checkpointed':
                raise
            say(log, 'fisher: out of GPU memory; restarting from photo 1 with checkpointed blocks (same values)')
            out = d = loss = None; torch.cuda.empty_cache(); bb.blocks = nn.ModuleList([Ckpt(b) for b in orig])
    bb.blocks = nn.ModuleList(orig)
    for row in W:
        for w in row:
            w.requires_grad_(False); w.grad = None
    n = np.array([lin(bb.blocks[0], k).weight.numel() for k in MATS], dtype=np.float64)
    block = (per*n).sum(2)/n.sum()                   # mean squared gradient over the block's four matrices, per photo
    return per, block


def main(argc: int, *argv: str) -> int:
    sample, outdir = argv[1], argv[2]
    hard = float(argv[argv.index('--hard-stop-min')+1]) if '--hard-stop-min' in argv else 45.0
    gates_only = '--gates-only' in argv
    os.makedirs(outdir, exist_ok=True); t0 = time.time()
    if os.path.exists(os.path.join(outdir, 'records.jsonl')):
        print('STOP: records.jsonl already exists in the output folder; use a new folder'); return 2
    log = open(os.path.join(outdir, 'run.out.txt'), 'a')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    vo = setup_paths(); S = json.load(open(sample))
    say(log, f'X32 start dev={dev} sample sha256 {sha(sample)} code sha256 {sha(os.path.abspath(__file__))}')
    if sha(sample) != SAMPLE_SHA:
        say(log, 'STOP G0: sample.json is not the frozen one'); return 3
    if dev == 'cuda':
        say(log, 'gpu', torch.cuda.get_device_name(0), f'{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB')
    m = load_model(vo, dev); bb = m.encoder.backbone
    assert not getattr(bb, 'chunked_blocks', False) and len(bb.blocks) == N_BLOCKS
    taps = tuple(int(x) for x in m.encoder.intermediate_layers)
    say(log, f'G0b taps (encoder.intermediate_layers): {taps} (expected {TAPS})')
    if taps != TAPS:
        say(log, 'STOP G0b'); return 3
    orig_blocks = list(bb.blocks)
    shapes = {k: tuple(lin(orig_blocks[0], k).weight.shape) for k in MATS}
    BT = block_total(orig_blocks[0]); P_bb = sum(p.numel() for p in bb.parameters()); P_all = sum(p.numel() for p in m.parameters())
    P_enc = sum(p.numel() for p in m.encoder.parameters())
    P_star = P_bb - CUT_BLOCKS*BT + 2*CUT_BLOCKS
    lr_budget = N_BLOCKS*sum(a*b for a, b in shapes.values()) - (CUT_BLOCKS*BT - 2*CUT_BLOCKS)
    say(log, f'params: backbone {P_bb}, encoder module {P_enc}, whole model {P_all}, block {BT}; target {P_star}: backbone '
             f'-{100*(P_bb-P_star)/P_bb:.2f}%, encoder module -{100*(P_bb-P_star)/P_enc:.2f}%, whole model -{100*(P_bb-P_star)/P_all:.2f}%')
    cal, held = load_photos(vo, S['calibration']), load_photos(vo, S['held_out'])
    say(log, f'photos: calibration {len(cal)}, held-out {len(held)}; {time.time()-t0:.0f}s')
    rec = open(os.path.join(outdir, 'records.jsonl'), 'w')

    # G1: the written-out K depth equals infer()'s K depth on the first calibration photo (full model)
    ph = cal[0]
    with torch.no_grad():
        dk = k_depth(m, m.forward(ph['image'][None].to(dev), num_tokens=TOKENS), ph, dev)[0].cpu().numpy()
        di = m.infer(ph['image'].to(dev), num_tokens=TOKENS, fov_x=ph['fov'], apply_mask=False, use_fp16=False)['depth'].cpu().numpy()
    ok = np.isfinite(di) & (di > 0); g1 = float(np.max(np.abs(dk[ok]-di[ok])/di[ok]))
    say(log, f'G1 written-out K depth vs infer: max rel diff {g1:.2e} (limit 1e-4)')
    if not g1 <= 1e-4:
        say(log, 'STOP G1'); return 3

    # Fisher scores on the calibration photos
    per, block = fisher(m, cal, dev, log)
    s = block.mean(0); rank = np.argsort(-s)
    half = [block[0::2].mean(0), block[1::2].mean(0)]
    from scipy.stats import spearmanr
    rho = float(spearmanr(half[0], half[1]).correlation)
    json.dump(dict(per_photo_block_mat=per.tolist(), mats=MATS, score=s.tolist(), ranking=rank.tolist(), split_half_spearman=rho),
              open(os.path.join(outdir, 'fisher.json'), 'w'))
    say(log, 'Fisher ranking (block: score), highest first:')
    for b in rank:
        say(log, f'  block {b:2d}: {s[b]:.4e}')
    say(log, f'split-half Spearman of the block scores: {rho:.3f}; {time.time()-t0:.0f}s')

    once = Once(m)                                   # installed after the Fisher pass, which needs the plain forward()
    # G1b: the Pos wrapper with every position its own block reproduces the full model exactly
    ref = once(held[0], dev)
    bb.blocks = nn.ModuleList([Pos(b) for b in orig_blocks]); got = once(held[0], dev); bb.blocks = nn.ModuleList(orig_blocks)
    g1b = max(abs(ref[c]['absrel']-got[c]['absrel']) for c in 'UK')
    say(log, f'G1b wrapper identity: |d absrel| {g1b:.1e} (limit 1e-7)')
    if not g1b <= 1e-7:
        say(log, 'STOP G1b'); return 3

    # arms
    fA = proportional_fracs(s, shapes, lr_budget)
    lowrank = {'C': np.full(N_BLOCKS, uniform_frac(shapes, lr_budget)), 'A': fA, 'D_A': reversed_assignment(fA, s)}
    for k in range(3):
        lowrank[f'E_A{k}'] = random_perm(fA, k)
    removedB = lowest(s, CUT_BLOCKS)
    tie = {'B': (feedback_seq(removedB), True), 'C_B': (feedback_seq(EVEN), True), 'D_B': (feedback_seq(highest(s, CUT_BLOCKS)), True),
           'B0': (feedback_seq(removedB), False), 'Bp': (neighbour_seq(removedB, s), True)}
    for k in range(3):
        tie[f'E_B{k}'] = (feedback_seq(random_blocks(k, CUT_BLOCKS)), True)
    plan = {}
    for name, f in lowrank.items():
        r, cost = ranks_from_fracs(f, shapes, lr_budget)
        plan[name] = dict(kind='lowrank', fracs=[float(x) for x in f], ranks=r, params=P_bb-(N_BLOCKS*sum(a*b for a, b in shapes.values())-cost))
    # G2 before any arm is evaluated: counts
    for name, (eff, fit) in tie.items():
        used = sorted(set(eff)); n_tied = sum(1 for l, p in enumerate(eff) if p != l)
        plan[name] = dict(kind='tie', eff=eff, removed=[b for b in range(N_BLOCKS) if b not in used], fit=fit,
                          params=unique_params(bb, [orig_blocks[b] for b in used]) + (2*n_tied if fit else 0))
    for name, p in plan.items():
        say(log, f"G2 {name}: params {p['params']} ({100*(p['params']-P_star)/P_bb:+.4f}% of backbone vs target)"
                 + (f" removed {p['removed']} (taps among them {sorted(set(p['removed']) & set(TAPS))}) eff {p['eff']}" if p['kind'] == 'tie'
                    else f" fracs min {min(p['fracs']):.3f} max {max(p['fracs']):.3f}; taps' fracs {[round(p['fracs'][t], 3) for t in TAPS]}"))
        if abs(p['params']-P_star) > 5e-4*P_bb:
            say(log, f'STOP G2 {name}'); return 4
    json.dump(dict(P_backbone=P_bb, P_model=P_all, P_star=P_star, block_total=BT, shapes=shapes, plan=plan), open(os.path.join(outdir, 'plan.json'), 'w'))
    if gates_only:
        say(log, 'gates only: done'); return 0

    # calibration stream for the scalar fits: block-0 input of each calibration photo, captured from a normal pass
    X0 = []
    hook = orig_blocks[0].register_forward_pre_hook(lambda mod, a: X0.append(a[0].detach().clone()))
    with torch.inference_mode():
        for ph in cal:
            once.kept = None; m.forward(ph['image'][None].to(dev), num_tokens=TOKENS)
    hook.remove(); assert len(X0) == len(cal) and len({tuple(x.shape) for x in X0}) == 1; X0 = torch.cat(X0)

    svd = {}
    with torch.no_grad():
        for b in range(N_BLOCKS):
            for k in MATS:
                svd[b, k] = tuple(t.cpu() for t in torch.linalg.svd(lin(orig_blocks[b], k).weight.float(), full_matrices=False))
    orig_w = {(b, k): lin(orig_blocks[b], k).weight.detach().clone() for b in range(N_BLOCKS) for k in MATS}
    say(log, f'SVD done; {time.time()-t0:.0f}s')

    def apply(name):
        p = plan[name]
        if p['kind'] == 'lowrank':
            with torch.no_grad():
                for b in range(N_BLOCKS):
                    for k in MATS:
                        r = p['ranks'][b][k]
                        if r >= 0:
                            U, S_, Vh = (t.to(dev) for t in svd[b, k]); lin(orig_blocks[b], k).weight.copy_((U[:, :r]*S_[:r])@Vh[:r])
        elif p['kind'] == 'tie':
            eff = p['eff']
            al, dist = fit_alphas(orig_blocks, eff, X0, fit=p['fit'])
            p['alphas'] = {str(k): v for k, v in al.items()}; p['calib_rel_dist'] = dist
            bb.blocks = nn.ModuleList([Pos(orig_blocks[l]) if eff[l] == l else Pos(orig_blocks[eff[l]], *al[l]) for l in range(N_BLOCKS)])
            assert unique_params(bb, [orig_blocks[x] for x in set(eff)]) + (2*len(al) if p['fit'] else 0) == p['params']

    def restore():
        bb.blocks = nn.ModuleList(orig_blocks)
        with torch.no_grad():
            for (b, k), w in orig_w.items():
                lin(orig_blocks[b], k).weight.copy_(w)
        assert all(torch.equal(lin(orig_blocks[b], k).weight, w) for (b, k), w in orig_w.items()) and list(bb.blocks) == orig_blocks

    done, last = [], 0.0
    for name in ('full',)+VERDICT_ARMS[1:]+DESCRIPTIVE_ARMS:
        if (time.time()-t0+1.2*last)/60 > hard:
            say(log, f'HARD STOP before {name} (elapsed {(time.time()-t0)/60:.1f} min, last arm {last/60:.1f} min)'); break
        ta = time.time()
        if name != 'full':
            apply(name)
        for i, ph in enumerate(held):
            r = once(ph, dev)
            rec.write(json.dumps(dict(arm=name, id=ph['id'], place=ph['place'], **{f'{c}_{k}': v for c in 'UK' for k, v in r[c].items()}))+'\n')
            rec.flush()
        restore(); done.append(name); last = time.time()-ta
        extra = {k: plan[name][k] for k in ('alphas', 'calib_rel_dist') if name in plan and k in plan[name]}
        say(log, f'arm {name}: {len(held)} photos in {last:.0f}s {json.dumps(extra) if extra else ""}')
    json.dump(dict(P_backbone=P_bb, P_encoder=P_enc, P_model=P_all, P_star=P_star, block_total=BT, shapes=shapes, taps=taps, plan=plan, arms_done=done),
              open(os.path.join(outdir, 'plan.json'), 'w'))
    say(log, f'X32 end {time.time()-t0:.0f}s')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
