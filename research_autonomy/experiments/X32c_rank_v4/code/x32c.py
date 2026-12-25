"""X32c: X32's rank family (A, C, D, E x3) at >= 25.0 % of MoGe-2 ViT-L's encoder module, each distilled from the full model with recipe v4
(../RULES.md section 4: v3 with no residual, so only norms, biases and LayerScales train at 3e-5); X32's marks are read after distillation.
This file is X32b's frozen x32b.py (sha256 06a956787c88…f27e7) with Q = 0 and X32c labels, nothing else (../review/DIFF.txt). With Q = 0 the
residual factors are empty tensors: the residual adds exact zeros and the "new" group trains nothing, so distil_v3 runs recipe v4.
x32.py and x35.py next to this file are verbatim copies of X32's and X35's frozen code (sha256 below). Reused unchanged from them: the photo
loader, metrics, the written-out K depth and its implicit shift gradient (x32), the training order, schedule, soft log, evaluation pass and
distance to the teacher (x35).
usage (cluster): python x32c.py <sample.json> <out dir> --x32-fisher <fisher.json> [--hard-stop-min 62]
                 python x32c.py <sample.json> <out dir> --x32-fisher <fisher.json> --smoke   (gates and timings only: no held-out photo is
                 loaded, and no loss, probe value or metric is printed)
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
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x32 as X  # noqa: E402
import x35 as Y  # noqa: E402

X32_SHA = '377f11dd06c504a2c252078290c23bab1b0328b3fb5c929cd3c8113750d48f28'
X35_SHA = '7552274f13c29a9547723de5cc8a7d3c57225490cf93c9f22dbecbadf0fab439'
X32_FISHER_SHA = 'b8caf9fd16f52bbc7a21b85ca7836b826ed121736d44b2521f92089c88ff1404'   # X32 run1 fisher.json (the Fisher scores)
N_BLOCKS, TOKENS, SEED, MATS, TAPS = X.N_BLOCKS, X.TOKENS, X.SEED, X.MATS, X.TAPS
CUT_ENC = 0.25                  # every arm removes >= 25.0 % of the encoder module, residuals counted
Q = 0                           # X32c: no residual (recipe v4 does not train one; at B = 0 it would be inert); X32b had 31
LR_NEW, LR_OLD = 3e-4, 3e-5     # residual factors (new, zero effect at start) / norms, biases, LayerScales (pretrained)
STEPS, CLIP = 1300, 1.0         # schedule: x35.lr_factor (50 warm-up steps from 0, then cosine to 0 at STEPS)
N_TRAIN, N_HELD, N_PROBE, GATE_STEP = 165, 200, 20, 50
TAU_FULL = 1e-3                 # do-no-harm limit for the full-model control F, whose step-0 probe is 0 by construction
G2_TOL = 5e-4                   # every arm within 0.05 % of the backbone below the budget P*
ARMS = ('C', 'A', 'D', 'E0', 'E1', 'E2')
AIII, Q_AIII, LR_AIII = 'A_iii', 31, 3e-5   # post-hoc description arm (lead, after the F-diagnosis; RULES 4b): X32b's arm A with its q = 31 residual
                                            # inside the same budget P*, trained with the diagnosis's variant (iii); never in the mark
OLD_NAMES = {'norm1.weight', 'norm1.bias', 'attn.qkv.bias', 'attn.proj.bias', 'ls1.gamma',
             'norm2.weight', 'norm2.bias', 'mlp.fc1.bias', 'mlp.fc2.bias', 'ls2.gamma'}


# ---------------------------------------------------------------- pure parts (no model)
def budget(P_bb, P_enc, shapes, q=Q):
    """P* (the largest backbone count allowed), the non-matrix part, the residual cost and the budget left for the 96 (factored) matrices."""
    P_star = P_bb - math.ceil(CUT_ENC*P_enc)
    nonmat = P_bb - N_BLOCKS*sum(m*n for m, n in shapes.values())
    res = N_BLOCKS*q*sum(m+n for m, n in shapes.values())
    return P_star, nonmat, res, P_star - nonmat - res


def arm_fracs(scores, shapes, lr_budget):
    """X32's allocation rules on the new matrix budget: A proportional, C uniform, D reversed A, E0-2 A in X32's seeded random orders."""
    fA = X.proportional_fracs(scores, shapes, lr_budget)
    out = {'C': np.full(N_BLOCKS, X.uniform_frac(shapes, lr_budget)), 'A': fA, 'D': X.reversed_assignment(fA, scores)}
    for k in range(3):
        out[f'E{k}'] = X.random_perm(fA, k)
    return out


def arm_params(nonmat, mat_cost, res):
    return nonmat + mat_cost + res


def gate_ok(p0, p50, tau=None):
    """Do-no-harm: the probe after GATE_STEP steps must not exceed step 0's (arms), or tau (the full-model control). NaN fails."""
    lim = p0 if tau is None else tau
    return bool(np.isfinite(p50) and np.isfinite(lim) and p50 <= lim)


def profiled_energy(q, u, s):
    """MoGe's camera-unknown objective with the focal profiled out in closed form: p = xy/(z+s), f(s) = sum(p.uv)/sum(p.p),
    E(s) = sum |f(s) p - uv|^2 (moge geometry_numpy.solve_optimal_focal_shift)."""
    p = q[:, :2]/(q[:, 2:3]+s)
    f = (p*u).sum()/(p*p).sum()
    return ((f*p-u)**2).sum()


# ---------------------------------------------------------------- depth written out (camera unknown)
def implicit_shift_u(pts, mbin, s0, size=(64, 64)):
    """Value s0 (MoGe's own solver, camera unknown). Gradient: that of the shift minimising the profiled objective over the same
    nearest-downsampled masked points (implicit function theorem: one exact Newton step by autograd, value removed). As x32.implicit_shift,
    for the focal-unknown solve."""
    from moge.utils.geometry_torch import normalized_view_plane_uv
    H, W = pts.shape[1:3]
    uv = normalized_view_plane_uv(W, H, dtype=pts.dtype, device=pts.device)
    P = F.interpolate(pts.permute(0, 3, 1, 2), size, mode='nearest').permute(0, 2, 3, 1)
    uvl = F.interpolate(uv[None].permute(0, 3, 1, 2), size, mode='nearest')[0].permute(1, 2, 0)
    ml = F.interpolate(mbin.float()[:, None], size, mode='nearest')[:, 0] > 0
    out = []
    for i in range(P.shape[0]):
        q, u = P[i][ml[i]], uvl[ml[i]]
        if q.shape[0] < 2:
            out.append(s0[i]); continue
        s = s0[i].detach().clone().requires_grad_(True)
        g, = torch.autograd.grad(profiled_energy(q, u, s), s, create_graph=True)
        h, = torch.autograd.grad(g, s, create_graph=True)
        s1 = s-g/h
        out.append(s0[i]+(s1-s1.detach()))
    return torch.stack(out)


def u_depth(m, out, dev, implicit=False):
    """MoGe-2's camera-unknown depth as infer(fov_x=None) computes it: (z + shift) * metric_scale, the shift from recover_focal_shift on the
    detached points (focal unknown); with implicit=True its gradient is added by implicit_shift_u (value unchanged)."""
    from moge.utils.geometry_torch import recover_focal_shift
    pts, mask, ms = out['points'].float(), out['mask'].float(), out['metric_scale'].float()
    _, shift = recover_focal_shift(pts.detach(), mask > 0.5)
    if implicit:
        shift = implicit_shift_u(pts, mask > 0.5, shift)
    return (pts[..., 2]+shift[:, None, None])*ms[:, None, None]


def loss_v3(dK, dU, tK, vK, tU, vU):
    """Recipe v3: for each head, the mean over teacher-valid pixels where the student is finite of (soft_log d - ln d_teacher)^2; the loss is
    the mean of the two heads' terms (equal weights). A head with no such pixel is left out (counted); with neither, None."""
    parts, lows = [], []
    for d, t, v in ((dK, tK, vK), (dU, tU, vU)):
        w = v & torch.isfinite(d)
        if int(w.sum()) == 0:
            parts.append(None); continue
        dv = d[w]; lows.append(float((dv.detach() < Y.EPS_LOSS).float().mean()))
        parts.append(((Y.soft_log(dv)-t[w])**2).mean())
    ok = [p for p in parts if p is not None]
    return (sum(ok)/len(ok) if ok else None), parts, lows


def targets(m, out, ph, dev):
    """Teacher targets for one input: ln d_K, its validity, ln d_U, its validity (MoGe mask > 0.5, finite, > 0)."""
    mk = out['mask'][0].float() > 0.5; res = []
    for d in (X.k_depth(m, out, ph, dev)[0], u_depth(m, out, dev)[0]):
        v = mk & torch.isfinite(d) & (d > 0)
        res += [torch.log(torch.where(v, d, torch.ones_like(d))).float(), v]
    return tuple(res)


# ---------------------------------------------------------------- the student
class LRLinear(nn.Module):
    """y = x (P Q + B A)^T + bias, or x (W + B A)^T + bias for a matrix kept dense. P = U_r S_r and Q = V_r^T (the rank-r SVD truncation of
    the pretrained matrix) or W are frozen buffers; A (q x n, seeded) and B (m x q, zero) are the trainable residual, so the module starts
    at the truncated matrix; bias is a trainable copy of the pretrained bias."""
    def __init__(self, lin, fac, A0):
        super().__init__()
        m, n = lin.weight.shape
        assert lin.bias is not None and A0.shape[1] == n
        if fac is None:
            self.register_buffer('W', lin.weight.detach().clone()); self.register_buffer('P', None); self.register_buffer('Q', None)
        else:
            assert fac[0].shape[0] == m and fac[1].shape[1] == n and fac[0].shape[1] == fac[1].shape[0]
            self.register_buffer('W', None); self.register_buffer('P', fac[0].clone()); self.register_buffer('Q', fac[1].clone())
        self.A = nn.Parameter(A0.clone())
        self.B = nn.Parameter(torch.zeros(m, A0.shape[0], dtype=A0.dtype, device=A0.device))
        self.bias = nn.Parameter(lin.bias.detach().clone())

    def forward(self, x):
        # bias fused into the frozen product, as nn.Linear does: with B = 0 a dense LRLinear is then bit-identical to the original Linear
        # (smoke 1 stopped at G1b, 1.7e-5 > 1e-5, when the bias was added separately: rounding of mm + add vs the fused addmm)
        y = F.linear(x, self.W, self.bias) if self.W is not None else F.linear(F.linear(x, self.Q), self.P, self.bias)
        return y + F.linear(F.linear(x, self.A), self.B)


def init_A(b, k, n, q=Q):
    """Residual A of block b, matrix k: N(0, 1/n) from a generator seeded by (SEED, b, k); the same in every arm."""
    g = torch.Generator().manual_seed(SEED*1000+10*b+MATS.index(k))
    return (torch.randn(q, n, generator=g, dtype=torch.float64)/math.sqrt(n)).float()


def build_student(orig_blocks, ranks, svd, dev, q=Q):
    """A copy of the 24 blocks whose four matrices are LRLinear (rank ranks[b][k] from the SVD, or dense if -1) with a rank-q residual.
    The originals are not touched. Everything starts frozen; groups() then picks what trains."""
    blocks = []
    for b, blk in enumerate(orig_blocks):
        nb = copy.deepcopy(blk)
        for k in MATS:
            a, c = k.split('.'); lin = getattr(getattr(nb, a), c); n = lin.weight.shape[1]; r = ranks[b][k]
            fac = None
            if r >= 0:
                U, S, Vh = svd[b, k]
                fac = ((U[:, :r]*S[:r]).to(dev), Vh[:r].to(dev))
            setattr(getattr(nb, a), c, LRLinear(lin, fac, init_A(b, k, n, q).to(dev)))
        for p in nb.parameters():
            p.requires_grad_(False)
        blocks.append(nb.to(dev))
    return nn.ModuleList(blocks)


def groups(student):
    """new: every residual factor A, B (LR_NEW). old: norms, biases, LayerScales (LR_OLD); checked to be exactly the 10 expected tensors
    of each block."""
    new, old = [], []
    per = {}
    for name, p in student.named_parameters():
        b, rest = name.split('.', 1)
        if rest.endswith('.A') or rest.endswith('.B'):
            new.append(p)
        else:
            old.append(p); per.setdefault(int(b), set()).add(rest)
    assert all(per.get(b) == OLD_NAMES for b in range(len(student))), 'unexpected pretrained parameters in a block'
    return new, old


def count_student(bb, student):
    """Parameters and frozen factor buffers the encoder can reach when it runs the student blocks."""
    n = sum(p.numel() for name, p in bb.named_parameters() if not name.startswith('blocks.'))
    return n + sum(p.numel() for p in student.parameters()) + sum(b.numel() for b in student.buffers())


# ---------------------------------------------------------------- training (recipe v3)
@torch.no_grad()
def probe(m, net, probe_set, dev):
    """Recipe v3 loss in fp32 (no autocast, TF32 off) on the probe photos (not mirrored), against the fp32 teacher; mean over photos.
    A photo with no usable pixel makes the probe NaN (the gate then fails)."""
    v = []
    for ph, c in probe_set:
        out = net(ph['image'][None].to(dev), num_tokens=TOKENS)
        loss, _, _ = loss_v3(X.k_depth(m, out, ph, dev)[0], u_depth(m, out, dev)[0], *c)
        v.append(float(loss) if loss is not None else float('nan'))
    return float(np.mean(v))


def distil_v3(m, net, student, photos, cache, order, dev, log, tag, out_jsonl, probe_set, tau=None, stop_after=None, quiet=False, lr_new=LR_NEW):
    """Recipe v3 (DISTILL_RECIPE_v3.md): AdamW (0.9, 0.999), eps 1e-8, no decay; residuals at 3e-4, norms/biases/LayerScales at 3e-5;
    x35's warm-up and cosine over len(order) steps; clip 1.0; batch 1; bf16 autocast in the network, fp32 depth and loss. The do-no-harm
    probe runs at step 0 and after GATE_STEP steps; if the gate fails, training stops there. quiet: print no loss or probe value (smoke)."""
    new, old = groups(student)
    for p in new+old:
        p.requires_grad_(True)
    opt = torch.optim.AdamW([dict(params=new, lr=lr_new), dict(params=old, lr=LR_OLD)], betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    base, steps = [lr_new, LR_OLD], len(order)
    pr, gate, t0 = {'0': probe(m, net, probe_set, dev)}, None, time.time()
    run, runK, runU, low = [], [], [], []
    skipped = nonfinite = onehead = done = 0
    gn, nz = torch.tensor(float('nan')), None
    for t, (i, fl) in enumerate(order):
        f = Y.lr_factor(t, steps)
        for g_, b_ in zip(opt.param_groups, base):
            g_['lr'] = b_*f
        ph = photos[i]; img = ph['image'].flip(-1) if fl else ph['image']
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
            out = net(img[None].to(dev), num_tokens=TOKENS)
        dK = X.k_depth(m, out, ph, dev, implicit=True)[0]; dU = u_depth(m, out, dev, implicit=True)[0]
        loss, parts, lows = loss_v3(dK, dU, *cache[i][fl])
        if loss is None:
            skipped += 1
        else:
            onehead += int(any(p is None for p in parts)); low += lows
            opt.zero_grad(set_to_none=True); loss.backward()
            if t == 0:
                nz = dict(B=sum(int(p.grad is not None and float(p.grad.norm()) > 0) for p in new[1::2]),
                          A=sum(int(p.grad is not None and float(p.grad.norm()) > 0) for p in new[0::2]),
                          old=sum(int(p.grad is not None and float(p.grad.norm()) > 0) for p in old), n_res=len(new)//2, n_old=len(old))
            gn = torch.nn.utils.clip_grad_norm_(new+old, CLIP)
            if not torch.isfinite(gn):
                nonfinite += 1; opt.zero_grad(set_to_none=True)
            else:
                opt.step(); run.append(float(loss.detach()))
                runK.append(float(parts[0].detach()) if parts[0] is not None else float('nan'))
                runU.append(float(parts[1].detach()) if parts[1] is not None else float('nan'))
        done = t+1
        if done == GATE_STEP:
            pr['50'] = probe(m, net, probe_set, dev); gate = gate_ok(pr['0'], pr['50'], tau)
            if quiet:                                 # smoke: the gate's outcome is not shown before the freeze
                gate = None
            else:
                X.say(log, f'gate {tag}: do-no-harm {"PASSES" if gate else "FAILS (recipe harms)"} (probe step 0 {pr["0"]:.6f}, '
                           f'step {GATE_STEP} {pr["50"]:.6f}, limit {"step 0" if tau is None else tau})')
        if out_jsonl is not None and (done % 50 == 0 or done == steps) and not quiet:
            rec = dict(arm=tag, step=done, loss_mean_last50=float(np.mean(run[-50:])) if run else None,
                       lossK_last50=float(np.nanmean(runK[-50:])) if runK else None, lossU_last50=float(np.nanmean(runU[-50:])) if runU else None,
                       grad_norm=float(gn), lr_new=lr_new*f, below_eps_frac=float(np.mean(low[-100:])) if low else None,
                       skipped=skipped, nonfinite=nonfinite, one_head=onehead, sec=round(time.time()-t0, 1))
            out_jsonl.write(json.dumps(rec)+'\n'); out_jsonl.flush()
        if (gate is False) or (stop_after is not None and done >= stop_after):
            break
    if gate is not False and stop_after is None:
        pr['end'] = probe(m, net, probe_set, dev)
    for p in new+old:
        p.requires_grad_(False)
    res_norm = float(torch.sqrt(sum((q.B@q.A).float().pow(2).sum() for q in student.modules() if isinstance(q, LRLinear))))
    X.say(log, f'distil {tag}: {done} of {steps} steps in {time.time()-t0:.0f}s; skipped {skipped}, non-finite {nonfinite}, one head {onehead}; '
               f'nonzero grads at step 1 {nz}' + ('' if quiet else f'; probe {pr}; |sum BA|_F {res_norm:.4f}'))
    return dict(steps=steps, steps_run=done, skipped=skipped, nonfinite=nonfinite, one_head=onehead, sec=time.time()-t0, gate=gate,
                probe=(None if quiet else pr), nonzero_grads_step1=nz, residual_fro=(None if quiet else res_norm))


def teacher_cache_v3(m, net, photos, dev, flips=(0, 1)):
    """Teacher targets (targets()) of the current model on each photo and, by default, its mirror image; fp32, TF32 off."""
    with torch.no_grad():
        return [[targets(m, net((ph['image'].flip(-1) if fl else ph['image'])[None].to(dev), num_tokens=TOKENS), ph, dev) for fl in flips]
                for ph in photos]


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------- job
def main(argc: int, *argv: str) -> int:
    sample, outdir = argv[1], argv[2]
    hard = float(argv[argv.index('--hard-stop-min')+1]) if '--hard-stop-min' in argv else 62.0
    fisher_path = argv[argv.index('--x32-fisher')+1]
    smoke = '--smoke' in argv
    os.makedirs(outdir, exist_ok=True); t0 = time.time()
    if os.path.exists(os.path.join(outdir, 'records.jsonl')) or os.path.exists(os.path.join(outdir, 'plan.json')):
        print('STOP: records already exist in the output folder; use a new folder'); return 2
    log = open(os.path.join(outdir, 'run.out.txt'), 'a')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    here = os.path.dirname(os.path.abspath(__file__))
    vo = X.setup_paths(); S = json.load(open(sample))
    X.say(log, f'X32c start dev={dev} smoke={smoke} sample {X.sha(sample)} x32c.py {X.sha(os.path.abspath(__file__))} '
               f'x32.py {X.sha(os.path.join(here, "x32.py"))} x35.py {X.sha(os.path.join(here, "x35.py"))} fisher {X.sha(fisher_path)}')
    if (X.sha(sample) != X.SAMPLE_SHA or X.sha(os.path.join(here, 'x32.py')) != X32_SHA or X.sha(os.path.join(here, 'x35.py')) != X35_SHA
            or X.sha(fisher_path) != X32_FISHER_SHA):
        X.say(log, 'STOP G0: sample, x32.py, x35.py or the X32 Fisher scores are not the frozen ones'); return 3
    if dev == 'cuda':
        X.say(log, 'gpu', torch.cuda.get_device_name(0), f'{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB')
    m = X.load_model(vo, dev); bb = m.encoder.backbone
    assert not getattr(bb, 'chunked_blocks', False) and len(bb.blocks) == N_BLOCKS
    taps = tuple(int(x) for x in m.encoder.intermediate_layers)
    X.say(log, f'G0b taps {taps} (expected {TAPS})')
    if taps != TAPS:
        X.say(log, 'STOP G0b'); return 3
    orig = list(bb.blocks)
    snap = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    shapes = {k: tuple(X.lin(orig[0], k).weight.shape) for k in MATS}
    BT = X.block_total(orig[0]); P_bb = sum(p.numel() for p in bb.parameters()); P_all = sum(p.numel() for p in m.parameters())
    P_enc = sum(p.numel() for p in m.encoder.parameters())
    P_star, nonmat, res, lr_budget = budget(P_bb, P_enc, shapes)
    X.say(log, f'params: backbone {P_bb}, encoder module {P_enc}, whole model {P_all}, block {BT}; P* {P_star} (encoder module '
               f'-{100*(P_bb-P_star)/P_enc:.3f}%, backbone -{100*(P_bb-P_star)/P_bb:.3f}%, whole model -{100*(P_bb-P_star)/P_all:.3f}%); '
               f'non-matrix {nonmat}; residuals {res} (q={Q}); matrix budget {lr_budget}')

    scores = np.asarray(json.load(open(fisher_path))['score'], dtype=np.float64)
    assert scores.shape == (N_BLOCKS,)
    plan = {}
    for name, fr in arm_fracs(scores, shapes, lr_budget).items():
        r, cost = X.ranks_from_fracs(fr, shapes, lr_budget)
        P = arm_params(nonmat, cost, res)
        plan[name] = dict(fracs=[float(x) for x in fr], ranks=r, params=P, cut_encoder_module=(P_bb-P)/P_enc, cut_backbone=(P_bb-P)/P_bb,
                          cut_whole_model=(P_bb-P)/P_all, dense_blocks=[b for b in range(N_BLOCKS) if fr[b] >= 1])
    plan['F'] = dict(fracs=[1.0]*N_BLOCKS, ranks=[{k: -1 for k in MATS} for _ in range(N_BLOCKS)], params=P_bb+res, control=True)
    _, _, res3, lb3 = budget(P_bb, P_enc, shapes, q=Q_AIII)     # X32b's budget: the q = 31 residual inside P*
    fr = arm_fracs(scores, shapes, lb3)['A']; r, cost = X.ranks_from_fracs(fr, shapes, lb3); P = arm_params(nonmat, cost, res3)
    plan[AIII] = dict(fracs=[float(x) for x in fr], ranks=r, params=P, cut_encoder_module=(P_bb-P)/P_enc, cut_backbone=(P_bb-P)/P_bb,
                      cut_whole_model=(P_bb-P)/P_all, dense_blocks=[b for b in range(N_BLOCKS) if fr[b] >= 1], q=Q_AIII, lr_new=LR_AIII,
                      post_hoc='description only (RULES 4b)')

    pool_places = set(S['calibration_places'])
    import types
    stub = types.ModuleType('pipeline'); stub.Sequential = stub.Parallel = stub.Buffer = lambda *a, **k: None
    sys.modules.setdefault('pipeline', stub)
    from moge.test.dataloader import EvalDataLoaderPipeline as Loader
    L = Loader(os.path.join(vo, 'data/moge_eval/KITTI'), *X.KITTI_WH, depth_unit=1.0)
    train_items = [dict(set='KITTI', place=f.split('/')[0], id=f) for f in L.filenames if f.split('/')[0] in pool_places]
    assert not {it['place'] for it in train_items} & set(S['held_out_places'])
    if smoke:
        train_items = train_items[:8]
    train = X.load_photos(vo, train_items)
    prb = X.load_photos(vo, S['calibration'][:N_PROBE])
    for ph in train+prb:                              # unlabeled: the depth truth of training and probe photos is never used
        del ph['depth'], ph['valid']
    held = [] if smoke else X.load_photos(vo, S['held_out'])
    X.say(log, f'photos: training pool {len(train)} from {len({p["place"] for p in train})} drives; probe {len(prb)}; held-out {len(held)}; '
               f'{time.time()-t0:.0f}s')
    if not smoke and (len(train) != N_TRAIN or len(held) != N_HELD):
        X.say(log, f'STOP G0d: expected {N_TRAIN} training and {N_HELD} held-out photos'); return 3
    net = m.forward; ev = Y.Eval(m)                   # ev patches m.forward; net stays the plain forward (training, caches, probe)

    # G1 / G1u: written-out K and U depth equal infer()'s on probe photo 1 (full model)
    ph = prb[0]
    with torch.no_grad():
        out = net(ph['image'][None].to(dev), num_tokens=TOKENS)
        dk, du = X.k_depth(m, out, ph, dev)[0].cpu().numpy(), u_depth(m, out, dev)[0].cpu().numpy()
        ik = m.infer(ph['image'].to(dev), num_tokens=TOKENS, fov_x=ph['fov'], apply_mask=False, use_fp16=False)['depth'].cpu().numpy()
        iu = m.infer(ph['image'].to(dev), num_tokens=TOKENS, fov_x=None, apply_mask=False, use_fp16=False)['depth'].cpu().numpy()
    g1 = []
    for a, b in ((dk, ik), (du, iu)):
        ok = np.isfinite(b) & (b > 0); g1.append(float(np.max(np.abs(a[ok]-b[ok])/b[ok])))
    X.say(log, f'G1 written-out depth vs infer, max rel diff: K {g1[0]:.2e}, U {g1[1]:.2e} (limit 1e-4)')
    if not max(g1) <= 1e-4:
        X.say(log, 'STOP G1'); return 3

    tc = time.time(); svd = {}
    with torch.no_grad():
        for b in range(N_BLOCKS):
            for k in MATS:
                svd[b, k] = tuple(t.cpu() for t in torch.linalg.svd(X.lin(orig[b], k).weight.float(), full_matrices=False))
    X.say(log, f'SVD done in {time.time()-tc:.0f}s')

    # G2: each arm's count, by formula and by counting what the encoder can reach, is <= P* and within 0.05 % of the backbone of it
    for name in ARMS+('F', AIII):
        st = build_student(orig, plan[name]['ranks'], svd, dev, q=plan[name].get('q', Q)); P = count_student(bb, st); groups(st); del st
        p = plan[name]
        if name == 'F':
            okc = P == p['params']
        else:
            okc = P == p['params'] and P <= P_star and P_star-P <= G2_TOL*P_bb
        X.say(log, f"G2 {name}: params counted {P} formula {p['params']}"
                   + ('' if name == 'F' else f" cut: encoder module {100*p['cut_encoder_module']:.3f}%, backbone {100*p['cut_backbone']:.3f}%, "
                                             f"whole model {100*p['cut_whole_model']:.3f}%; fracs min {min(p['fracs']):.3f} max {max(p['fracs']):.3f}; "
                                             f"dense blocks {p['dense_blocks']}; taps' fracs {[round(p['fracs'][t], 3) for t in TAPS]}"))
        if not okc:
            X.say(log, f'STOP G2 {name}'); return 4

    # teacher targets: probe photos (always) and the training pool with mirrors
    tc = time.time()
    probe_set = list(zip(prb, teacher_cache_v3(m, net, prb, dev, flips=(0,))))
    probe_set = [(ph, c[0]) for ph, c in probe_set]
    cache = teacher_cache_v3(m, net, train, dev)
    X.say(log, f'teacher targets: {len(probe_set)} probe photos, {len(cache)} pool photos x 2; {time.time()-tc:.0f}s')

    # G1b: the student with every matrix dense and a zero residual reproduces the full model (K and U depth, probe photo 1, fp32)
    st = build_student(orig, plan['F']['ranks'], svd, dev); bb.blocks = st
    with torch.no_grad():
        out = net(ph['image'][None].to(dev), num_tokens=TOKENS)
        sk, su = X.k_depth(m, out, ph, dev)[0].cpu().numpy(), u_depth(m, out, dev)[0].cpu().numpy()
    bb.blocks = nn.ModuleList(orig)
    g1b = max(float(np.max(np.abs(a[np.isfinite(b) & (b > 0)]-b[np.isfinite(b) & (b > 0)])/b[np.isfinite(b) & (b > 0)])) for a, b in ((sk, dk), (su, du)))
    X.say(log, f'G1b dense student with zero residual vs full: max rel diff of K and U depth {g1b:.1e} (limit 1e-5)')
    if not g1b <= 1e-5:
        X.say(log, 'STOP G1b'); return 3

    order = Y.train_order(len(train), STEPS)
    tj = open(os.path.join(outdir, 'train.jsonl'), 'a')
    info, done, last = {}, [], 0.0

    def check_orig():
        bb.blocks = nn.ModuleList(orig)
        cur = m.state_dict()
        assert list(bb.blocks) == orig and all(torch.equal(cur[k].detach().cpu(), v) for k, v in snap.items()), 'original weights changed'

    def dump():
        json.dump(dict(P_backbone=P_bb, P_encoder=P_enc, P_model=P_all, P_star=P_star, nonmat=nonmat, residual_params=res, q=Q,
                       matrix_budget=lr_budget, block_total=BT, shapes=shapes, taps=taps, steps=STEPS, gate_step=GATE_STEP, tau_full=TAU_FULL,
                       probe_ids=[p['id'] for p in prb], g1=g1, g1b=g1b, plan=plan, arms=info, arms_done=done, smoke=smoke),
                  open(os.path.join(outdir, 'plan.json'), 'w'))

    if smoke:
        # timings only: the full-model control for its 50 gate steps, then arm C for 20 steps; nothing printed but times and memory
        st = build_student(orig, plan['F']['ranks'], svd, dev); bb.blocks = st
        tf = distil_v3(m, net, st, train, cache, Y.train_order(len(train), STEPS), dev, log, 'F', None, probe_set, tau=TAU_FULL,
                       stop_after=GATE_STEP, quiet=True)
        del st; check_orig()
        if dev == 'cuda':
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        st = build_student(orig, plan['C']['ranks'], svd, dev); bb.blocks = st
        tq = time.time(); probe(m, net, probe_set, dev); tprobe = time.time()-tq
        tr = distil_v3(m, net, st, train, cache, Y.train_order(len(train), STEPS)[:20], dev, log, 'C', None, probe_set, stop_after=20, quiet=True)
        peak = torch.cuda.max_memory_allocated()/2**30 if dev == 'cuda' else float('nan')
        del st; check_orig()
        info['smoke'] = dict(F_50_steps_sec=tf['sec'], C_20_steps_sec=tr['sec'], probe_sec=tprobe, peak_gib=peak,
                             nonzero_grads_step1=tr['nonzero_grads_step1'])
        X.say(log, f"smoke: F 50 steps incl. 2 probes {tf['sec']:.1f}s; C 20 steps incl. 1 probe {tr['sec']:.1f}s; one probe pass "
                   f"({len(prb)} photos) {tprobe:.1f}s; peak {peak:.2f} GiB; nonzero grads at step 1 {tr['nonzero_grads_step1']}; "
                   f"elapsed {time.time()-t0:.0f}s")
        dump(); return 0

    rec = open(os.path.join(outdir, 'records.jsonl'), 'w'); full_vals = {}

    def evaluate(name, stage, store=None):
        for ph in held:
            r, dk_ = ev.run(ph, dev)
            row = dict(arm=name, stage=stage, id=ph['id'], place=ph['place'], **{f'{c}_{k}': v for c in 'UK' for k, v in r[c].items()})
            if store is not None:
                store[ph['id']] = Y.gt_valid_vals(dk_, ph['depth'], ph['valid'])
            else:
                row['d_ref'] = Y.log_disc(dk_, full_vals[ph['id']], ph['depth'], ph['valid'])
            rec.write(json.dumps(row)+'\n'); rec.flush()

    te = time.time(); evaluate('full', 'ref', store=full_vals); t_eval = time.time()-te
    X.say(log, f'full model evaluated on {len(held)} held-out photos in {t_eval:.0f}s')

    # the full-model control F: 50 recipe steps from a perfect start. If its gate fails, the family is NOT READ (RULES 5): the arms then run
    # only their own 50 gate steps (to report which the recipe harms) and nothing is evaluated after training.
    st = build_student(orig, plan['F']['ranks'], svd, dev); bb.blocks = st
    info['F'] = dict(plan['F'], train=distil_v3(m, net, st, train, cache, order, dev, log, 'F', tj, probe_set, tau=TAU_FULL, stop_after=GATE_STEP))
    del st; check_orig()
    if dev == 'cuda':
        torch.cuda.empty_cache()
    done.append('F'); dump()
    harmed = info['F']['train']['gate'] is False
    if harmed:
        X.say(log, 'F FAILS its do-no-harm gate: the family is NOT READ; arms run their 50 gate steps only')

    # trained arms first; once any gate has failed, later arms run their 50 gate steps only
    for name in ARMS:
        if (time.time()-t0+1.2*last)/60 > hard:
            X.say(log, f'HARD STOP before {name} (elapsed {(time.time()-t0)/60:.1f} min, longest arm {last/60:.1f} min)'); break
        ta = time.time()
        st = build_student(orig, plan[name]['ranks'], svd, dev); bb.blocks = st
        tr = distil_v3(m, net, st, train, cache, order, dev, log, name, tj, probe_set, stop_after=(GATE_STEP if harmed else None))
        if tr['gate'] and not harmed:
            evaluate(name, 'after')
        state = {k: v.detach().cpu() for k, v in st.state_dict().items() if not (k.endswith('.P') or k.endswith('.Q') or k.endswith('.W'))}
        pth = os.path.join(outdir, f'trained_{name}.pt'); torch.save(state, pth)
        info[name] = dict(plan[name], train=tr, trained_sha256=X.sha(pth))
        del st; check_orig()
        if dev == 'cuda':
            torch.cuda.empty_cache()
        done.append(name); last = max(last, time.time()-ta)
        harmed = harmed or tr['gate'] is False
        X.say(log, f'arm {name}: done in {time.time()-ta:.0f}s (gate {"passes" if tr["gate"] else "FAILS: recipe harms, after not evaluated"})')
        dump()

    # the untrained arms (description only), after every trained arm, while time remains; skipped when the family is NOT READ
    lastb = t_eval
    for name in ([] if harmed else ARMS):
        if (time.time()-t0+1.2*lastb)/60 > hard:
            X.say(log, f'HARD STOP before the untrained {name} (elapsed {(time.time()-t0)/60:.1f} min)'); break
        tb = time.time()
        st = build_student(orig, plan[name]['ranks'], svd, dev); bb.blocks = st
        evaluate(name, 'before')
        del st; check_orig()
        if dev == 'cuda':
            torch.cuda.empty_cache()
        lastb = max(lastb, time.time()-tb); info[name]['before_done'] = True
        X.say(log, f'untrained {name}: evaluated in {time.time()-tb:.0f}s'); dump()

    # post-hoc description arm A_iii (RULES 4b): last, only if no gate has failed and it fits the hard stop; its after-evaluation only if its
    # own do-no-harm gate passes. Never part of the mark or of the gate reading.
    if not harmed:
        if (time.time()-t0+1.2*last)/60 > hard:
            X.say(log, f'HARD STOP before the post-hoc arm {AIII} (elapsed {(time.time()-t0)/60:.1f} min, longest arm {last/60:.1f} min)')
        else:
            ta = time.time()
            st = build_student(orig, plan[AIII]['ranks'], svd, dev, q=Q_AIII); bb.blocks = st
            tr = distil_v3(m, net, st, train, cache, order, dev, log, AIII, tj, probe_set, lr_new=LR_AIII)
            if tr['gate']:
                evaluate(AIII, 'after')
            state = {k: v.detach().cpu() for k, v in st.state_dict().items() if not (k.endswith('.P') or k.endswith('.Q') or k.endswith('.W'))}
            pth = os.path.join(outdir, f'trained_{AIII}.pt'); torch.save(state, pth)
            info[AIII] = dict(plan[AIII], train=tr, trained_sha256=X.sha(pth))
            del st; check_orig(); done.append(AIII)
            X.say(log, f'post-hoc arm {AIII} (description only): done in {time.time()-ta:.0f}s (gate {"passes" if tr["gate"] else "FAILS, after not evaluated"})')
    dump()
    X.say(log, f'X32c end {time.time()-t0:.0f}s')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
