"""X35: loops plus low-rank deltas on MoGe-2 ViT-L's encoder, distilled from the full model. RULES.md is the specification.
x32.py next to this file is a verbatim copy of X32's frozen x32.py (sha256 377f11dd...); its loader, metrics, loop rule, scalar fit and
written-out K depth are reused unchanged.
usage (cluster): python x35.py <sample.json> <out dir> --steps N [--hard-stop-min 80] [--x32-fisher <fisher.json>]
                 python x35.py <sample.json> <out dir> --probe          (gates and timings only; prints no loss and no metric)
"""
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x32 as X  # noqa: E402

X32_SHA = '377f11dd06c504a2c252078290c23bab1b0328b3fb5c929cd3c8113750d48f28'
X32_FISHER_SHA = 'b8caf9fd16f52bbc7a21b85ca7836b826ed121736d44b2521f92089c88ff1404'   # X32 run1 fisher.json
N_BLOCKS, TOKENS, SEED = X.N_BLOCKS, X.TOKENS, X.SEED
MATS, TAPS = X.MATS, X.TAPS
CUT, RANK = 7, 105                                    # 7 blocks removed; rank-105 delta on each of the 4 matrices of each of the 7 positions
TARGET_CUT, CUT_TOL = 0.25, 0.005                     # net cut of the backbone, counting deltas and scalars: 25 % +- 0.5 %
LOWEST7 = (1, 2, 3, 4, 5, 6, 7)                       # the 7 lowest X32 Fisher scores, block 0 excluded (X32 run1 order 2,0,5,1,7,3,4,6)
UNIFORM = (2, 6, 9, 12, 15, 19, 22)                   # evenly spread over 1..22, no tap (5, 11, 17, 23)
LR_DELTA, LR_SCALAR, WARMUP, CLIP = 3e-4, 3e-3, 50, 1.0
EPS_LOSS = 0.1                                        # m: below it the loss uses the tangent of ln d, so d <= 0 still gets a gradient
N_TRAIN, N_HELD = 165, 200
N_CTRL_PER_DRIVE = 3                                  # control photos: the first 3 held-out photos of each drive (63)
ARM_ORDER = ('CTRL', 'L-F', 'S-F', 'L-U', 'L-R0', 'L-R1', 'L-R2', 'L-C', 'S-U')   # L-C (description) is chosen in the job by removal cost
VERDICT_ARMS = ('L-F', 'S-F', 'L-U', 'L-R0', 'L-R1', 'L-R2')


# ---------------------------------------------------------------- pure parts (no model)
def random7(seed, k=CUT, n=N_BLOCKS):
    """L-R: k blocks drawn from 1..23 (as X32's E_B, the owner's 'random'), X35's own stream."""
    return sorted(np.random.default_rng([SEED, 35, seed]).choice(np.arange(1, n), k, replace=False).tolist())


def arms():
    """name -> (kind, removed). kind 'loop': removed positions re-run earlier blocks (X32's feedback_seq) with a delta and 2 scalars each;
    'skip': removed positions are the identity and each position's delta goes on a neighbouring kept block (skip_targets).
    L-C is added in the job, once its removal costs are measured."""
    a = {'L-F': ('loop', LOWEST7), 'S-F': ('skip', LOWEST7), 'L-U': ('loop', UNIFORM), 'S-U': ('skip', UNIFORM), 'CTRL': ('loop', UNIFORM)}
    for s in range(3):
        a[f'L-R{s}'] = ('loop', tuple(random7(s)))
    return a


def delta_targets(removed):
    """Loop arms. For each removed position j: the block whose matrices its delta modifies (= the block the loop runs at j)."""
    eff = X.feedback_seq(removed)
    return {j: eff[j] for j in sorted(removed)}, eff


def skip_targets(removed, n=N_BLOCKS):
    """Skip arms. Removed positions in increasing order each take the nearest kept block not yet taken (distance |k - j|, ties to the lower
    block), so every delta sits on its own neighbouring kept block. L-F's 1..7 -> 0, 8, 9, 10, 11, 12, 13; a single removed j -> j-1."""
    kept, out = [k for k in range(n) if k not in set(removed)], {}
    for j in sorted(removed):
        k = min((k for k in kept if k not in out.values()), key=lambda k: (abs(k-j), k)); out[j] = k
    return out


def targets(kind, removed):
    return delta_targets(removed)[0] if kind == 'loop' else skip_targets(removed)


def count_formula(P_bb, BT, shapes, kind, n_cut=CUT, rank=RANK):
    per = sum(m+n for (m, n) in shapes.values())
    return P_bb - n_cut*BT + n_cut*rank*per + (2*n_cut if kind == 'loop' else 0)


def lr_factor(t, steps, warmup=WARMUP):
    if t < warmup:
        return (t+1)/warmup
    return 0.5*(1+math.cos(math.pi*(t-warmup)/max(1, steps-warmup)))


def train_order(n_photos, steps):
    """The same (photo, flip) sequence for every arm: concatenated seeded permutations of the 2*n_photos items."""
    items = [(i, f) for i in range(n_photos) for f in (0, 1)]
    rng = np.random.default_rng([SEED, 3]); out = []
    while len(out) < steps:
        out += [items[k] for k in rng.permutation(len(items)).tolist()]
    return out[:steps]


def ctrl_ids(held):
    """The first N_CTRL_PER_DRIVE held-out photos of each drive, in sample.json order."""
    seen, out = {}, []
    for ph in held:
        if seen.get(ph['place'], 0) < N_CTRL_PER_DRIVE:
            seen[ph['place']] = seen.get(ph['place'], 0)+1; out.append(ph['id'])
    return out


def log_disc(d, ref_valid_vals, gt, valid):
    """Mean over the GT-valid pixels where the reference is finite and > 0 of |ln d - ln d_ref| (K mode). The student's values that are not
    finite or are <= 0 are set to 1e-3 m, as in X32's metrics; the reference's bad pixels are left out (the loss never sees them either)."""
    v = valid & np.isfinite(gt) & (gt > 0)
    p = d[v].astype(np.float64); q = ref_valid_vals.astype(np.float64)
    keep = np.isfinite(q) & (q > 0)
    p[~np.isfinite(p) | (p <= 0)] = 1e-3
    return float(np.mean(np.abs(np.log(p[keep])-np.log(q[keep])))) if keep.any() else float('nan')


def soft_log(d, eps=EPS_LOSS):
    """ln d for d >= eps; below eps its tangent ln eps + (d - eps)/eps, so values <= 0 stay finite and get a gradient."""
    hi = d >= eps
    return torch.where(hi, torch.log(torch.where(hi, d, torch.ones_like(d))), math.log(eps)+(d-eps)/eps)


def gt_valid_vals(d, gt, valid):
    v = valid & np.isfinite(gt) & (gt > 0)
    return d[v].astype(np.float32)


# ---------------------------------------------------------------- deltas and positions
class Delta(nn.Module):
    """Low-rank delta B @ A on the four matrices of one block (A: r x n, B: m x r). B starts at 0, so the delta starts at 0."""
    def __init__(self, A, B):
        super().__init__()
        self.A = nn.ParameterDict({k.replace('.', '_'): nn.Parameter(A[k].clone()) for k in MATS})
        self.B = nn.ParameterDict({k.replace('.', '_'): nn.Parameter(B[k].clone()) for k in MATS})

    def weights(self, blk):
        w = {}
        for k in MATS:
            kk = k.replace('.', '_'); w[k] = X.lin(blk, k).weight + self.B[kk]@self.A[kk]
        return w


def init_factors(j, shapes, rank=None, dtype=torch.float32):
    """Delta of removed position j: A ~ N(0, 1/n) from a generator seeded by (SEED, j); B = 0. The same for every arm that removes j."""
    rank = RANK if rank is None else rank
    g = torch.Generator().manual_seed(SEED*100+j)
    A, B = {}, {}
    for k in MATS:
        m, n = shapes[k]
        A[k] = (torch.randn(rank, n, generator=g, dtype=torch.float64)/math.sqrt(n)).to(dtype); B[k] = torch.zeros(m, rank, dtype=dtype)
    return A, B


def stack(factors):
    """Several deltas on one block, written as one: A = [A_1; ...], B = [B_1, ...], so B @ A = sum_j B_j @ A_j."""
    return ({k: torch.cat([f[0][k] for f in factors], 0) for k in MATS}, {k: torch.cat([f[1][k] for f in factors], 1) for k in MATS})


class LPos(nn.Module):
    """One encoder position. skip: identity. Otherwise block blk, with an optional delta on its four matrices and, at a looped position,
    two scalars on the attention and MLP branches (as X32's Pos): x <- x + a*attn(x); x <- x + m*mlp(x)."""
    def __init__(self, blk=None, delta=None, ab=None, skip=False):
        super().__init__()
        self.blk, self.delta, self.skip = blk, delta, skip
        self.ab = nn.Parameter(torch.tensor([float(ab[0]), float(ab[1])])) if ab is not None else None

    def forward(self, x):
        if self.skip:
            return x
        blk = self.blk
        if self.delta is None and self.ab is None:
            return blk(x)
        w = self.delta.weights(blk) if self.delta is not None else {}
        wa = {k.split('.', 1)[1]+'.weight': v for k, v in w.items() if k.startswith('attn.')}
        wm = {k.split('.', 1)[1]+'.weight': v for k, v in w.items() if k.startswith('mlp.')}
        h = blk.ls1(functional_call(blk.attn, wa, (blk.norm1(x),)) if wa else blk.attn(blk.norm1(x)))
        x = x + (self.ab[0]*h if self.ab is not None else h)
        h = blk.ls2(functional_call(blk.mlp, wm, (blk.norm2(x),)) if wm else blk.mlp(blk.norm2(x)))
        return x + (self.ab[1]*h if self.ab is not None else h)


def build(kind, removed, blocks, shapes, scalars=None, dev='cpu', factors=None):
    """Positions for an arm over the given 24 blocks. factors: optional {j: (A, B)} overriding the seeded init (used by gate G3)."""
    tgt, eff = targets(kind, removed), X.feedback_seq(removed)
    fac = {j: (factors[j] if factors and j in factors else init_factors(j, shapes)) for j in tgt}
    mv = lambda f: ({k: v.to(dev) for k, v in f[0].items()}, {k: v.to(dev) for k, v in f[1].items()})
    if kind == 'loop':
        pos = [LPos(blocks[l]) if eff[l] == l else LPos(blocks[eff[l]], Delta(*mv(fac[l])), ab=scalars[l]) for l in range(N_BLOCKS)]
    elif kind == 'skip':
        by_blk = {}
        for j, k in tgt.items():
            by_blk.setdefault(k, []).append(j)
        pos = [LPos(skip=True) if l in tgt else
               (LPos(blocks[l], Delta(*mv(stack([fac[j] for j in sorted(by_blk[l])])))) if l in by_blk else LPos(blocks[l]))
               for l in range(N_BLOCKS)]
    else:
        raise ValueError(kind)
    return nn.ModuleList(pos), eff


def count_params(bb, pos):
    """Parameters the encoder can reach when it runs `pos`: its non-block parameters, each distinct block used, the deltas and the scalars."""
    used = {id(p): p for n_, p in bb.named_parameters() if not n_.startswith('blocks.')}
    for p in pos.parameters():
        used[id(p)] = p
    return sum(p.numel() for p in used.values())


def make_opt(pos):
    """AdamW, no weight decay: deltas at LR_DELTA, loop scalars at LR_SCALAR; returns (optimizer, base lrs, trainable list)."""
    dp, sp = trainable(pos)
    for p in dp+sp:
        p.requires_grad_(True)
    groups = [dict(params=dp, lr=LR_DELTA)] + ([dict(params=sp, lr=LR_SCALAR)] if sp else [])
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    return opt, [g['lr'] for g in opt.param_groups], dp, sp


def set_lr(opt, base, t, steps):
    f = lr_factor(t, steps)
    for g, b in zip(opt.param_groups, base):
        g['lr'] = b*f
    return f


def trainable(pos):
    d = [p for q in pos if q.delta is not None for p in q.delta.parameters()]
    s = [q.ab for q in pos if q.ab is not None]
    return d, s


def planted_blocks(blocks, at, rank=None):
    """Positive control: position j in `at` gets a copy of block j-1 (norms, biases, LayerScale) whose matrices are W_{j-1} + B@A, with B@A the
    rank-r SVD truncation of W_j - W_{j-1} (B = U_r S_r, A = V_r^T). The loop at j plus a rank-r delta can represent it exactly."""
    out, fac, rank = list(blocks), {}, (RANK if rank is None else rank)
    with torch.no_grad():
        for j in at:
            pb = copy.deepcopy(blocks[j-1]); A, B = {}, {}
            for k in MATS:
                W0 = X.lin(blocks[j-1], k).weight; D = X.lin(blocks[j], k).weight-W0
                U, S, Vh = torch.linalg.svd(D.double(), full_matrices=False)
                B[k] = (U[:, :rank]*S[:rank]).to(W0.dtype); A[k] = Vh[:rank].to(W0.dtype)
                X.lin(pb, k).weight.copy_(W0+B[k]@A[k])
            out[j] = pb; fac[j] = ({k: v.cpu() for k, v in A.items()}, {k: v.cpu() for k, v in B.items()})
    return out, fac


# ---------------------------------------------------------------- job parts
class Eval(X.Once):
    """X32's Once (one network pass per photo, MoGe's infer() for U and K), also returning the K depth map."""
    @torch.inference_mode()
    def run(self, ph, dev):
        self.kept = None; x = ph['image'].to(dev); out = {}; dk = None
        for cam, v in (('U', None), ('K', ph['fov'])):
            d = self.m.infer(x, num_tokens=TOKENS, fov_x=v, apply_mask=False, use_fp16=False)['depth'].float().cpu().numpy()
            out[cam] = X.metrics(d, ph['depth'], ph['valid'])
            if cam == 'K':
                dk = d
        return out, dk


def teacher_cache(m, net, photos, dev):
    """ln d_K and validity (mask > 0.5, finite, > 0) of the current model on each training photo and its mirror image; fp32."""
    cache = []
    with torch.no_grad():
        for ph in photos:
            per = []
            for fl in (0, 1):
                img = ph['image'].flip(-1) if fl else ph['image']
                out = net(img[None].to(dev), num_tokens=TOKENS)
                d = X.k_depth(m, out, ph, dev)[0]
                val = (out['mask'][0].float() > 0.5) & torch.isfinite(d) & (d > 0)
                per.append((torch.log(torch.where(val, d, torch.ones_like(d))).float(), val))
            cache.append(per)
    return cache


def distil(m, net, pos, photos, cache, order, dev, log, tag, out_jsonl):
    """AdamW on the deltas (lr 3e-4) and loop scalars (lr 3e-3), warmup 50 steps then cosine to 0, clip 1.0, batch 1, bf16 autocast in the
    network, fp32 K depth. Loss: mean over teacher-valid pixels where the student's depth is finite of (soft_log d_K,student - ln d_K,teacher)^2
    (soft_log = ln above EPS_LOSS, its tangent below). Steps with no such pixel or a non-finite gradient are skipped and counted."""
    opt, base, dp, sp = make_opt(pos); steps = len(order)
    run, low, skipped, nonfinite, t0, gn = [], [], 0, 0, time.time(), torch.tensor(float('nan'))
    for t, (i, fl) in enumerate(order):
        f = set_lr(opt, base, t, steps)
        ph = photos[i]; img = ph['image'].flip(-1) if fl else ph['image']
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
            out = net(img[None].to(dev), num_tokens=TOKENS)
        d = X.k_depth(m, out, ph, dev, implicit=True)[0]
        tgt, val = cache[i][fl]
        v = val & torch.isfinite(d)
        if int(v.sum()) == 0:
            skipped += 1
        else:
            dv = d[v]; low.append(float((dv.detach() < EPS_LOSS).float().mean()))
            loss = ((soft_log(dv)-tgt[v])**2).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(dp+sp, CLIP)
            if not torch.isfinite(gn):
                nonfinite += 1; opt.zero_grad(set_to_none=True)
            else:
                opt.step(); run.append(float(loss.detach()))
        if out_jsonl is not None and ((t+1) % 50 == 0 or t+1 == steps):
            rec = dict(arm=tag, step=t+1, loss_mean_last50=float(np.mean(run[-50:])) if run else None, grad_norm=float(gn), lr=base[0]*f,
                       below_eps_frac_last50=float(np.mean(low[-50:])) if low else None, skipped=skipped, nonfinite=nonfinite,
                       sec=round(time.time()-t0, 1))
            if sp:
                rec['scalars'] = [[round(float(q[0]), 4), round(float(q[1]), 4)] for q in sp]
            out_jsonl.write(json.dumps(rec)+'\n'); out_jsonl.flush()
    for p in dp+sp:
        p.requires_grad_(False)
    X.say(log, f'distil {tag}: {steps} steps in {time.time()-t0:.0f}s; skipped {skipped}, non-finite {nonfinite}')
    return dict(steps=steps, skipped=skipped, nonfinite=nonfinite, sec=time.time()-t0)


class Replay(nn.Module):
    """Removal-cost pass only: returns a cached output of the full model's block at this position (the prefix before a skipped block is
    unchanged, so it need not be recomputed; gate G4 checks this is exact)."""
    def __init__(self, t):
        super().__init__(); self.t = t

    def forward(self, x):
        return self.t


def removal_costs(m, net, bb, orig, cal, dev, check_block=12):
    """X33's removal cost on the 64 calibration photos (true camera, X32's metrics, written-out K depth):
    cost_i = mean over photos of AbsRel_K(block i skipped) - AbsRel_K(full), for i = 1..23. Returns (costs, G4 max |difference|)."""
    absrel = lambda ph, out: X.metrics(X.k_depth(m, out, ph, dev)[0].float().cpu().numpy(), ph['depth'], ph['valid'])['absrel']
    diff, g4 = {i: [] for i in range(1, N_BLOCKS)}, 0.0
    with torch.inference_mode():
        for n, ph in enumerate(cal):
            x = ph['image'][None].to(dev); outs = []
            hooks = [orig[l].register_forward_hook(lambda mod, a, o: outs.append(o)) for l in range(N_BLOCKS)]
            bb.blocks = nn.ModuleList(orig); base = absrel(ph, net(x, num_tokens=TOKENS))
            for h in hooks:
                h.remove()
            assert len(outs) == N_BLOCKS
            for i in range(1, N_BLOCKS):
                bb.blocks = nn.ModuleList([Replay(outs[l]) for l in range(i)] + [LPos(skip=True)] + orig[i+1:])
                c = absrel(ph, net(x, num_tokens=TOKENS)); diff[i].append(c-base)
                if n == 0 and i == check_block:          # G4: the replayed prefix gives exactly what recomputing it gives
                    bb.blocks = nn.ModuleList(orig[:i] + [LPos(skip=True)] + orig[i+1:])
                    g4 = abs(absrel(ph, net(x, num_tokens=TOKENS))-c)
            del outs
    bb.blocks = nn.ModuleList(orig)
    return {i: float(np.mean(v)) for i, v in diff.items()}, g4


def lowest_cost(costs, k=CUT):
    return tuple(sorted(sorted(costs, key=lambda i: (costs[i], i))[:k]))


def delta_norms(pos):
    """||B A||_F of each delta (summed over the four matrices in quadrature), by position."""
    out = {}
    with torch.no_grad():
        for l, q in enumerate(pos):
            if q.delta is not None:
                out[str(l)] = float(sum(float(((q.delta.B[k]@q.delta.A[k]).double()**2).sum()) for k in q.delta.A)**0.5)
    return out


def main(argc: int, *argv: str) -> int:
    sample, outdir = argv[1], argv[2]
    probe = '--probe' in argv
    hard = float(argv[argv.index('--hard-stop-min')+1]) if '--hard-stop-min' in argv else 80.0
    steps = int(argv[argv.index('--steps')+1]) if '--steps' in argv else 0
    fisher_path = argv[argv.index('--x32-fisher')+1] if '--x32-fisher' in argv else None
    if not probe and (steps <= 0 or not fisher_path):
        print('STOP: --steps N and --x32-fisher are required for the main run'); return 2
    os.makedirs(outdir, exist_ok=True); t0 = time.time()
    if os.path.exists(os.path.join(outdir, 'records.jsonl')):
        print('STOP: records.jsonl already exists in the output folder; use a new folder'); return 2
    log = open(os.path.join(outdir, 'run.out.txt'), 'a')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    vo = X.setup_paths(); S = json.load(open(sample))
    X.say(log, f'X35 {"probe" if probe else "main"} start dev={dev} sample sha256 {X.sha(sample)} x35 sha256 {X.sha(os.path.abspath(__file__))} '
               f'x32 sha256 {X.sha(X.__file__)} steps {steps}')
    if X.sha(sample) != X.SAMPLE_SHA or X.sha(X.__file__) != X32_SHA:
        X.say(log, 'STOP G0: sample.json or x32.py is not the frozen one'); return 3
    if fisher_path:
        sc = json.load(open(fisher_path))['score']; low = tuple(sorted([b for b in np.argsort(sc, kind='stable').tolist() if b != 0][:CUT]))
        X.say(log, f'G0c X32 Fisher file sha256 {X.sha(fisher_path)} (expected {X32_FISHER_SHA}); lowest {CUT} without block 0: {low}')
        if X.sha(fisher_path) != X32_FISHER_SHA or low != LOWEST7:
            X.say(log, 'STOP G0c'); return 3
    if dev == 'cuda':
        X.say(log, 'gpu', torch.cuda.get_device_name(0), f'{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB')
    m = X.load_model(vo, dev); bb = m.encoder.backbone
    assert not getattr(bb, 'chunked_blocks', False) and len(bb.blocks) == N_BLOCKS
    taps = tuple(int(x) for x in m.encoder.intermediate_layers)
    if taps != TAPS:
        X.say(log, f'STOP G0b taps {taps}'); return 3
    orig = list(bb.blocks)
    shapes = {k: tuple(X.lin(orig[0], k).weight.shape) for k in MATS}
    BT = X.block_total(orig[0]); P_bb = sum(p.numel() for p in bb.parameters())
    P_enc = sum(p.numel() for p in m.encoder.parameters()); P_all = sum(p.numel() for p in m.parameters())
    A = arms()

    # G2: counts, from the modules each arm will run (shared blocks counted once) plus deltas and scalars
    plan = {}

    def g2(name, kind, removed):
        pos, eff = build(kind, removed, orig, shapes, scalars={j: (1.0, 1.0) for j in removed}, dev='cpu')
        P = count_params(bb, pos); cut = (P_bb-P)/P_bb
        plan[name] = dict(kind=kind, removed=list(removed), eff=eff, params=P, cut_backbone=cut, cut_encoder_module=(P_bb-P)/P_enc,
                          cut_whole_model=(P_bb-P)/P_all, taps_removed=sorted(set(removed) & set(TAPS)),
                          delta_on={str(j): k for j, k in targets(kind, removed).items()})
        X.say(log, f"G2 {name}: {kind} removed {list(removed)} taps removed {plan[name]['taps_removed']} params {P} "
                   f"(formula {count_formula(P_bb, BT, shapes, kind)}) cut backbone {100*cut:.3f}% encoder module "
                   f"{100*plan[name]['cut_encoder_module']:.3f}% whole model {100*plan[name]['cut_whole_model']:.3f}% "
                   f"delta on {plan[name]['delta_on']} eff {eff}")
        return abs(cut-TARGET_CUT) <= CUT_TOL and P == count_formula(P_bb, BT, shapes, kind)

    for name, (kind, removed) in A.items():
        if not g2(name, kind, removed):
            X.say(log, f'STOP G2 {name}'); return 4

    S_cal_places = set(S['calibration_places'])
    import types
    stub = types.ModuleType('pipeline'); stub.Sequential = stub.Parallel = stub.Buffer = lambda *a, **k: None
    sys.modules.setdefault('pipeline', stub)
    from moge.test.dataloader import EvalDataLoaderPipeline as Loader
    W_, H_ = X.KITTI_WH
    L = Loader(os.path.join(vo, 'data/moge_eval/KITTI'), W_, H_, depth_unit=1.0)
    train_items = [dict(set='KITTI', place=f.split('/')[0], id=f) for f in L.filenames if f.split('/')[0] in S_cal_places]
    held_places = set(S['held_out_places'])
    assert not {it['place'] for it in train_items} & held_places
    if probe:
        train_items, held_items = train_items[:4], S['held_out'][:2]
    else:
        held_items = S['held_out']
    train = X.load_photos(vo, train_items)
    for ph in train:                                  # unlabeled: the training photos' depth is never used
        del ph['depth'], ph['valid']
    held = X.load_photos(vo, held_items)
    X.say(log, f'photos: training (calibration drives, unlabeled) {len(train)} from {len({p["place"] for p in train})} drives; '
               f'held-out {len(held)}; {time.time()-t0:.0f}s')
    if not probe and (len(train) != N_TRAIN or len(held) != N_HELD):
        X.say(log, f'STOP G0d: expected {N_TRAIN} training and {N_HELD} held-out photos'); return 3
    net = m.forward; ev = Eval(m)                     # ev patches m.forward; net is the plain forward (training, caches)

    # G1b: the position wrapper (no delta, scalars 1 at its own block) reproduces the full model on held-out photo 1
    ref, dref = ev.run(held[0], dev)
    pos = nn.ModuleList([LPos(orig[l], Delta(*init_factors(99, shapes)) if l == 3 else None, ab=(1.0, 1.0) if l == 5 else None) for l in range(N_BLOCKS)]).to(dev)
    bb.blocks = pos; got, dgot = ev.run(held[0], dev); bb.blocks = nn.ModuleList(orig)
    ok = np.isfinite(dref) & (dref > 0); g1b = float(np.max(np.abs(dgot[ok]-dref[ok])/dref[ok]))
    X.say(log, f'G1b wrapper identity (zero delta at 3, scalars 1 at 5): max rel diff of K depth {g1b:.1e} (limit 1e-6)')
    if not g1b <= 1e-6:
        X.say(log, 'STOP G1b'); return 3

    # G3: the planted control is exactly representable: loop at UNIFORM with B@A = the planted difference and scalars 1 equals the planted model
    plant, pfac = planted_blocks(orig, UNIFORM)
    bb.blocks = nn.ModuleList(plant); _, dpl = ev.run(held[0], dev)
    pos, _ = build('loop', UNIFORM, orig, shapes, scalars={j: (1.0, 1.0) for j in UNIFORM}, dev=dev, factors=pfac)
    bb.blocks = pos.to(dev); _, drep = ev.run(held[0], dev); bb.blocks = nn.ModuleList(orig)
    ok = np.isfinite(dpl) & (dpl > 0); g3 = float(np.max(np.abs(drep[ok]-dpl[ok])/dpl[ok]))
    X.say(log, f'G3 planted model vs loop + exact delta: max rel diff of K depth {g3:.1e} (limit 1e-5)')
    if not g3 <= 1e-5:
        X.say(log, 'STOP G3'); return 3

    snap = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}    # every parameter and buffer of the whole model

    def restore():
        bb.blocks = nn.ModuleList(orig)
        sd = m.state_dict()
        assert sorted(sd) == sorted(snap) and all(torch.equal(sd[k].cpu(), v) for k, v in snap.items())

    if probe:
        tj = None                                     # the probe writes no loss
        cache = teacher_cache(m, net, train, dev); torch.cuda.synchronize() if dev == 'cuda' else None
        t1 = time.time(); teacher_cache(m, net, train[:2], dev); tc = (time.time()-t1)/4
        res = dict(teacher_per_item_s=tc)
        for name in ('L-F', 'S-F'):
            kind, removed = A[name]
            pos, _ = build(kind, removed, orig, shapes, scalars={j: (0.5, 0.5) for j in removed}, dev=dev); bb.blocks = pos.to(dev)
            if dev == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            distil(m, net, pos, train, cache, train_order(len(train), 3), dev, log, name+'_warm', tj)
            t1 = time.time(); distil(m, net, pos, train, cache, train_order(len(train), 12), dev, log, name+'_probe', tj)
            res[f'{name}_step_s'] = (time.time()-t1)/12
            res[f'{name}_peak_GiB'] = torch.cuda.max_memory_allocated()/2**30 if dev == 'cuda' else None
            t1 = time.time(); ev.run(held[0], dev); ev.run(held[1], dev); res[f'{name}_eval_per_photo_s'] = (time.time()-t1)/2
            restore()
        t1 = time.time(); ev.run(held[0], dev); ev.run(held[1], dev); res['full_eval_per_photo_s'] = (time.time()-t1)/2
        t1 = time.time(); _, g4 = removal_costs(m, net, bb, orig, held[:1], dev); res['removal_cost_per_photo_s'] = time.time()-t1
        res['G4'] = g4; restore()
        X.say(log, 'PROBE timings (no loss, no metric):', json.dumps(res)); json.dump(res, open(os.path.join(outdir, 'probe.json'), 'w'))
        X.say(log, f'X35 probe end {time.time()-t0:.0f}s'); return 0

    rec = open(os.path.join(outdir, 'records.jsonl'), 'w'); tj = open(os.path.join(outdir, 'train.jsonl'), 'w')
    order = train_order(len(train), steps)

    def evaluate(arm, stage, photos, ref_vals=None, store=None):
        for ph in photos:
            r, dk = ev.run(ph, dev)
            row = dict(arm=arm, stage=stage, id=ph['id'], place=ph['place'], **{f'{c}_{k}': v for c in 'UK' for k, v in r[c].items()})
            if ref_vals is not None and ph['id'] in ref_vals:
                row['d_ref'] = log_disc(dk, ref_vals[ph['id']], ph['depth'], ph['valid'])
            if store is not None:
                store[ph['id']] = gt_valid_vals(dk, ph['depth'], ph['valid'])
            rec.write(json.dumps(row)+'\n'); rec.flush()

    # full model: records and its K depth (GT-valid pixels) for the descriptive distance to the teacher
    ta = time.time(); full_vals = {}
    evaluate('full', 'ref', held, store=full_vals)
    X.say(log, f'full: {len(held)} photos in {time.time()-ta:.0f}s')
    tc = time.time(); cache_full = teacher_cache(m, net, train, dev)
    X.say(log, f'teacher cache (full model, {2*len(train)} items) in {time.time()-tc:.0f}s')

    # calibration stream for the scalar fits (X32's procedure, its 64 calibration photos)
    cal = X.load_photos(vo, S['calibration'])
    X0 = []
    hook = orig[0].register_forward_pre_hook(lambda mod, a: X0.append(a[0].detach().clone()))
    with torch.inference_mode():
        for ph in cal:
            ev.kept = None; net(ph['image'][None].to(dev), num_tokens=TOKENS)
    hook.remove(); X0 = torch.cat(X0)
    X.say(log, f'calibration stream {tuple(X0.shape)}; {time.time()-t0:.0f}s')

    # L-C (description): the 7 blocks of 1..23 with the lowest removal cost on the 64 calibration photos (X33's definition)
    tc = time.time(); costs, g4 = removal_costs(m, net, bb, orig, cal, dev); del cal; restore()
    A['L-C'] = ('loop', lowest_cost(costs))
    X.say(log, f'G4 replayed prefix vs recomputed (photo 1, block 12 skipped): |d AbsRel_K| {g4:.1e} (limit 1e-6); removal costs in '
               f'{time.time()-tc:.0f}s; L-C removes {A["L-C"][1]}')
    json.dump(dict(costs=costs, lowest=list(A['L-C'][1]), g4=g4), open(os.path.join(outdir, 'removal_costs.json'), 'w'))
    if not g4 <= 1e-6 or not g2('L-C', *A['L-C']):
        X.say(log, 'STOP G4 or G2 L-C'); return 4

    cids = set(ctrl_ids(held)); held_ctrl = [ph for ph in held if ph['id'] in cids]
    done, last, info = [], 0.0, {}
    for name in ARM_ORDER:
        if (time.time()-t0+1.2*last)/60 > hard:
            X.say(log, f'HARD STOP before {name} (elapsed {(time.time()-t0)/60:.1f} min, last arm {last/60:.1f} min)'); break
        ta = time.time(); kind, removed = A[name]
        if name == 'CTRL':
            bb.blocks = nn.ModuleList(plant); ctrl_vals = {}
            evaluate('CTRL', 'teacher', held_ctrl, store=ctrl_vals)
            cache = teacher_cache(m, net, train, dev); bb.blocks = nn.ModuleList(orig)
            fit_blocks, ref_vals, photos = plant, ctrl_vals, held_ctrl
        else:
            cache, fit_blocks, ref_vals, photos = cache_full, orig, full_vals, held
        scal, dist = None, None
        if kind == 'loop':
            al, dist = X.fit_alphas(fit_blocks, X.feedback_seq(removed), X0)
            scal = {j: al[j] for j in removed}
        pos, eff = build(kind, removed, orig, shapes, scalars=scal, dev=dev); bb.blocks = pos.to(dev)
        evaluate(name, 'before', photos, ref_vals)
        tr = distil(m, net, pos, train, cache, order, dev, log, name, tj)
        evaluate(name, 'after', photos, ref_vals)
        torch.save({k: v.detach().cpu() for k, v in pos.state_dict().items() if '.delta.' in k or k.endswith('.ab')},
                   os.path.join(outdir, f'deltas_{name}.pt'))
        info[name] = dict(plan[name], delta_norm_after=delta_norms(pos), fitted_scalars={str(k): v for k, v in (scal or {}).items()}, calib_rel_dist=dist, train=tr,
                          final_scalars={str(l): [float(q.ab[0]), float(q.ab[1])] for l, q in enumerate(pos) if q.ab is not None})
        restore(); del pos
        if name == 'CTRL':
            del cache
        if dev == 'cuda':
            torch.cuda.empty_cache()
        done.append(name); last = time.time()-ta
        X.say(log, f'arm {name}: done in {last:.0f}s (calib rel dist before training {dist})')
        json.dump(dict(P_backbone=P_bb, P_encoder=P_enc, P_model=P_all, block_total=BT, shapes=shapes, steps=steps, ctrl_ids=sorted(cids),
                       plan=plan, arms=info, arms_done=done), open(os.path.join(outdir, 'plan.json'), 'w'))
    X.say(log, f'X35 end {time.time()-t0:.0f}s')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
