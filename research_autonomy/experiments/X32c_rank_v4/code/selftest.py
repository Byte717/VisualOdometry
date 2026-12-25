"""X32c selftest on CPU (X32b's selftest ported to Q = 0, plus checks of the empty residual and of recipe v4 against the diagnosis's (ii)), no model weights and no data: budget and allocation, the student module and its counting, the camera-unknown depth
and its implicit gradient, recipe v3's loss, gate, order and schedule, a toy end-to-end distillation, and the verdict logic."""
import json
import math
import os
import sys
import tempfile
import types

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.modules.setdefault('cv2', types.ModuleType('cv2'))
root = HERE
while not os.path.isdir(os.path.join(root, 'research_reset')):   # the repository root, wherever this folder sits
    root = os.path.dirname(root)
sys.path[:0] = [f'{root}/research_reset/third_party/moge_pinned', f'{root}/research_reset/third_party/utils3d_moge_pinned']
import analyze as AN  # noqa: E402
import x32c as Z  # noqa: E402
X, Y = Z.X, Z.Y
N_OK = [0]


def check(name, ok):
    print(('ok   ' if ok else 'FAIL ')+name)
    if not ok:
        raise SystemExit(f'selftest failed: {name}')
    N_OK[0] += 1


def main(argc: int, *argv: str) -> int:
    torch.manual_seed(0)
    # ---- budget and allocation with the real shapes and counts (X32 run1 log) and X32's Fisher scores
    shapes = {'attn.qkv': (3072, 1024), 'attn.proj': (1024, 1024), 'mlp.fc1': (4096, 1024), 'mlp.fc2': (1024, 4096)}
    P_bb, P_enc, P_all = 304_368_640, 308_567_040, 326_209_221
    P_star, nonmat, res, lb = Z.budget(P_bb, P_enc, shapes)
    check(f'budget: P* {P_star}, non-matrix {nonmat}, residuals {res}, matrix budget {lb}',
          (P_star, nonmat, res, lb) == (227_226_880, 2_378_752, 0, 224_848_128))
    check('Q = 0: no residual (recipe v4 trains none)', Z.Q == 0)
    fisher = os.path.join(HERE, '..', '..', 'X32_backward_threading', 'results', 'run1', 'fisher.json')
    s = np.asarray(json.load(open(fisher))['score'], dtype=np.float64)
    check('X32 Fisher scores file is the frozen one', X.sha(fisher) == Z.X32_FISHER_SHA)
    fr = Z.arm_fracs(s, shapes, lb); P = {}
    for k, f in fr.items():
        r, cost = X.ranks_from_fracs(f, shapes, lb); P[k] = Z.arm_params(nonmat, cost, res)
        check(f'arm {k}: params {P[k]} <= P*, within 0.05 % of the backbone, cut of the encoder module {100*(P_bb-P[k])/P_enc:.3f}% >= 25.0 %',
              P[k] <= P_star and P_star-P[k] <= Z.G2_TOL*P_bb and (P_bb-P[k])/P_enc >= 0.25)
    check('D gives the highest-score block the lowest-score block\'s fraction, and vice versa',
          fr['D'][int(np.argmax(s))] == fr['A'][int(np.argmin(s))] and fr['D'][int(np.argmin(s))] == fr['A'][int(np.argmax(s))])
    check('A, D and E0-2 share one multiset of fractions', all(np.allclose(np.sort(fr[k]), np.sort(fr['A'])) for k in ('D', 'E0', 'E1', 'E2')))
    check(f"C uniform ({fr['C'][0]:.4f}) just below X32's 0.7497 (the larger cut: -25.345 % of the backbone against -24.8 %)",
          np.all(fr['C'] == fr['C'][0]) and 0.74 < fr['C'][0] < 0.7497)
    check(f"arm counts as RULES section 3: C {P['C']}, A/D/E {P['A']}", P['C'] == 227_226_624 and all(P[k] == 227_225_600 for k in ('A', 'D', 'E0', 'E1', 'E2')))
    _, _, res3, lb3 = Z.budget(P_bb, P_enc, shapes, q=Z.Q_AIII)
    r3, cost3 = X.ranks_from_fracs(Z.arm_fracs(s, shapes, lb3)['A'], shapes, lb3); P3 = Z.arm_params(nonmat, cost3, res3)
    check(f'post-hoc A_iii: X32b\'s arm A with its q = 31 residual inside the same P*: {P3} params (residual {res3}), lr 3e-5',
          P3 <= P_star and P_star-P3 <= Z.G2_TOL*P_bb and res3 == 12_189_696 and lb3 == 212_658_432 and Z.LR_AIII == 3e-5 and Z.AIII not in Z.ARMS)

    # ---- the student module on real DINOv2 blocks (small width)
    from moge.model.modules.dinov2.layers import Block
    d = 32
    blocks = [Block(d, 4, mlp_ratio=4, qkv_bias=True, init_values=1e-1) for _ in range(3)]
    for b in blocks:
        for p in b.parameters():
            p.data.normal_(0, 0.2); p.requires_grad_(False)
    sh = {k: tuple(X.lin(blocks[0], k).weight.shape) for k in Z.MATS}
    snap = [{k: v.clone() for k, v in b.state_dict().items()} for b in blocks]
    svd = {(b, k): torch.linalg.svd(X.lin(blk, k).weight.float(), full_matrices=False) for b, blk in enumerate(blocks) for k in Z.MATS}
    dense = [{k: -1 for k in Z.MATS} for _ in blocks]
    xin = torch.randn(1, 10, d)
    st = Z.build_student(blocks, dense, svd, 'cpu', q=3)
    check('dense student with zero residual equals the original blocks', all(torch.allclose(st[i](xin), blocks[i](xin), atol=1e-6) for i in range(3)))
    full_rank = [{k: min(sh[k]) for k in Z.MATS} for _ in blocks]
    st2 = Z.build_student(blocks, full_rank, svd, 'cpu', q=3)
    check('full-rank SVD factors equal the dense matrices', all(torch.allclose(st2[i](xin), blocks[i](xin), atol=1e-5) for i in range(3)))
    lr = st2[0].attn.qkv
    y0 = lr(xin); lr.B.data.zero_()
    check('a zero B adds exactly nothing', torch.equal(y0, nn.functional.linear(nn.functional.linear(xin, lr.Q), lr.P, lr.bias)))
    # regression for smoke 1's G1b stop (1.7e-5 with the bias added after the product): a dense LRLinear with B = 0 is bit-identical to the Linear
    check('dense LRLinear with zero B is bit-identical to the original Linear',
          all(torch.equal(getattr(getattr(st[i], k.split('.')[0]), k.split('.')[1])(xk), getattr(getattr(blocks[i], k.split('.')[0]), k.split('.')[1])(xk))
              for i in range(3) for k in Z.MATS
              for xk in [torch.randn(1, 10, getattr(getattr(blocks[i], k.split('.')[0]), k.split('.')[1]).weight.shape[1])]))
    new, old = Z.groups(st)
    check(f'groups: {len(new)} residual factors (2 x 4 x 3), {len(old)} pretrained tensors (10 x 3), names as expected',
          len(new) == 24 and len(old) == 30 and all(p.shape[0] == 3 for p in new[0::2]) and all(torch.all(p == 0) for p in new[1::2]))
    ranks = [{'attn.qkv': 5, 'attn.proj': -1, 'mlp.fc1': 7, 'mlp.fc2': 2} for _ in blocks]
    st3 = Z.build_student(blocks, ranks, svd, 'cpu', q=3)
    formula = sum(sum((m*n if ranks[b][k] < 0 else ranks[b][k]*(m+n)) + 3*(m+n) for k, (m, n) in sh.items()) + 15*d
                  for b in range(3))
    counted = sum(p.numel() for p in st3.parameters())+sum(x.numel() for x in st3.buffers())
    check(f'student count {counted} = formula {formula} (factors, dense, residuals, norms, biases, LayerScales)', counted == formula)
    check('originals untouched by building students', all(torch.equal(v, blocks[b].state_dict()[k]) for b in range(3) for k, v in snap[b].items()))
    try:
        bad = nn.ModuleList([st3[0], nn.Linear(2, 2)]); Z.groups(bad); okg = False
    except AssertionError:
        okg = True
    check('groups refuses a block with unexpected pretrained parameters', okg)
    check('the residual A is the same in every arm (seeded per block and matrix)', torch.equal(Z.init_A(4, 'mlp.fc1', 64, q=3), Z.init_A(4, 'mlp.fc1', 64, q=3))
          and not torch.equal(Z.init_A(4, 'mlp.fc1', 64, q=3), Z.init_A(5, 'mlp.fc1', 64, q=3)))
    # ---- Q = 0 (X32c's default): the residual factors are empty, add exact zeros and count nothing
    st0 = Z.build_student(blocks, dense, svd, 'cpu')
    new0, old0 = Z.groups(st0)
    check('Q = 0 student: 24 empty residual factors, 30 pretrained tensors', len(new0) == 24 and all(p.numel() == 0 for p in new0) and len(old0) == 30)
    check('Q = 0 dense student is bit-identical to the original blocks', all(torch.equal(st0[i](xin), blocks[i](xin)) for i in range(3)))
    st0r = Z.build_student(blocks, ranks, svd, 'cpu')
    formula0 = sum(sum((m*n if ranks[b][k] < 0 else ranks[b][k]*(m+n)) for k, (m, n) in sh.items()) + 15*d for b in range(3))
    counted0 = sum(p.numel() for p in st0r.parameters())+sum(x.numel() for x in st0r.buffers())
    check(f'Q = 0 student count {counted0} = formula {formula0} (no residual)', counted0 == formula0)

    # ---- camera-unknown depth: MoGe's solver, the exact profiled solve and the implicit gradient
    from moge.utils.geometry_torch import recover_focal_shift, normalized_view_plane_uv
    H, W, fo, sT = 40, 80, 1.2, 1.7
    uv = normalized_view_plane_uv(W, H, dtype=torch.float64)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, H, dtype=torch.float64), torch.linspace(0, 1, W, dtype=torch.float64), indexing='ij')
    D = 5+2*torch.sin(3*xx)+yy
    g = torch.Generator().manual_seed(3)
    Pt = torch.cat([uv*D[..., None]/fo, (D-sT)[..., None]], -1)[None]
    Pt = Pt+0.01*torch.randn(Pt.shape, generator=g, dtype=torch.float64)
    mk = torch.ones(1, H, W, dtype=torch.bool); mk[0, :3] = False

    def exact(Pp):                        # own solve of the profiled objective on the same downsampled points: Newton in float64, numerical h
        q = torch.nn.functional.interpolate(Pp.permute(0, 3, 1, 2), (64, 64), mode='nearest').permute(0, 2, 3, 1)[0]
        u = torch.nn.functional.interpolate(uv[None].permute(0, 3, 1, 2), (64, 64), mode='nearest')[0].permute(1, 2, 0)
        ml = torch.nn.functional.interpolate(mk.double()[:, None], (64, 64), mode='nearest')[0, 0] > 0
        q, u = q[ml], u[ml]; sv = torch.tensor(0.0, dtype=torch.float64)
        for _ in range(60):
            s_ = sv.clone().requires_grad_(True)
            gg, = torch.autograd.grad(Z.profiled_energy(q, u, s_), s_, create_graph=True); hh, = torch.autograd.grad(gg, s_)
            sv = (sv-gg.detach()/hh).detach()
        return float(sv)
    f_m, s_m = recover_focal_shift(Pt, mk); s_ex = exact(Pt)
    check(f'MoGe camera-unknown solver and the exact profiled solve agree ({float(s_m[0]):.5f} vs {s_ex:.5f}; true {sT}; focal {float(f_m[0]):.4f} vs {fo})',
          abs(float(s_m[0])-s_ex) < 2e-3 and abs(s_ex-sT) < 0.05 and abs(float(f_m[0])-fo) < 0.02)
    Pg = Pt.clone().requires_grad_(True)
    s_imp = Z.implicit_shift_u(Pg, mk, torch.tensor([s_ex], dtype=torch.float64))
    check('implicit shift (camera unknown) keeps the solver value', abs(float(s_imp[0])-s_ex) < 1e-12)
    (gr,) = torch.autograd.grad(s_imp.sum(), Pg)
    V = torch.randn(Pt.shape, generator=g, dtype=torch.float64); eps = 1e-5
    fd = (exact(Pt+eps*V)-exact(Pt-eps*V))/(2*eps); an = float((gr*V).sum())
    check(f'shift gradient (camera unknown) matches finite differences ({an:.6f} vs {fd:.6f})', abs(an-fd) <= 1e-4*max(1, abs(fd)))
    Uz = torch.zeros_like(Pt); Uz[..., 2] = 1
    check(f'uniform change of z: shift moves by -1 ({float((gr*Uz).sum()):.8f})', abs(float((gr*Uz).sum())+1) < 1e-8)
    Sx = torch.zeros_like(Pt); Sx[..., :2] = Pt[..., :2]
    check(f'scaling x and y (a focal change) leaves the shift unchanged ({float((gr*Sx).sum()):.2e})', abs(float((gr*Sx).sum())) < 1e-6)
    out = dict(points=Pt.float(), mask=mk.float(), metric_scale=torch.tensor([2.0]))
    du = Z.u_depth(None, out, 'cpu')
    _, s32 = recover_focal_shift(Pt.float(), mk)
    check('u_depth = (z + shift) * metric scale', torch.allclose(du, (Pt.float()[..., 2]+s32[:, None, None])*2.0))

    # ---- recipe v3 loss, gate, order and schedule
    tK = torch.log(torch.full((4, 5), 3.0)); vK = torch.ones(4, 5, dtype=torch.bool)
    tU = torch.log(torch.full((4, 5), 2.0)); vU = vK.clone(); vU[0] = False
    dK = torch.full((4, 5), 3.0); dU = torch.full((4, 5), 2.0*math.e**0.1)
    L, parts, _ = Z.loss_v3(dK, dU, tK, vK, tU, vU)
    check(f'loss: mean of the two heads ({float(L):.6f} = (0 + 0.01)/2)', abs(float(L)-0.005) < 1e-6 and abs(float(parts[1])-0.01) < 1e-6)
    L1, parts1, _ = Z.loss_v3(dK, torch.full((4, 5), float('nan')), tK, vK, tU, vU)
    check('loss: a head with no usable pixel is left out', parts1[1] is None and abs(float(L1)) < 1e-9)
    L0, _, _ = Z.loss_v3(torch.full((4, 5), float('nan')), torch.full((4, 5), float('nan')), tK, vK, tU, vU)
    check('loss: no usable pixel at all gives None (step skipped)', L0 is None)
    dneg = torch.full((4, 5), -0.5, requires_grad=True)
    Ln, _, _ = Z.loss_v3(dneg, dU, tK, vK, tU, vU); Ln.backward()
    check('loss: depth <= 0 is finite and gets a gradient (soft log)', torch.isfinite(Ln) and torch.all(dneg.grad < 0))
    check('gate: lower or equal passes, higher fails, NaN fails, tau for the control',
          Z.gate_ok(0.5, 0.4) and Z.gate_ok(0.5, 0.5) and not Z.gate_ok(0.5, 0.51) and not Z.gate_ok(0.5, float('nan'))
          and Z.gate_ok(0.0, 9e-4, tau=1e-3) and not Z.gate_ok(0.0, 2e-3, tau=1e-3))
    items = [(i, f) for i in range(165) for f in (0, 1)]; rng = np.random.default_rng([20261225, 3]); ref = []
    while len(ref) < 1300:
        ref += [items[k] for k in rng.permutation(330).tolist()]
    check("order: recipe's sequence (rng [20261225, 3], 1300 of 330 items)", Y.train_order(165, 1300) == ref[:1300])
    check('schedule: warm-up from 1/50 to 1 over 50 steps, then cosine to ~0',
          abs(Y.lr_factor(0, 1300)-0.02) < 1e-12 and Y.lr_factor(49, 1300) == 1.0 and Y.lr_factor(50, 1300) == 1.0 and Y.lr_factor(1299, 1300) < 1e-5)

    # ---- toy end-to-end distillation (real DINOv2 blocks, MoGe's solvers, the job's own functions)
    Ht, Wt, ft, s_t = 16, 32, 1.1, 0.8
    uvt = normalized_view_plane_uv(Wt, Ht, dtype=torch.float32)
    gt = torch.Generator().manual_seed(7)
    proj_in = torch.randn(5, d, generator=gt)/2; head = torch.randn(d, generator=gt)/math.sqrt(d)
    holder = types.SimpleNamespace(blocks=nn.ModuleList(blocks))

    def net(image, num_tokens=None):
        feat = torch.cat([image[0].permute(1, 2, 0), uvt], -1).reshape(1, Ht*Wt, 5)@proj_in
        for blk in holder.blocks:
            feat = blk(feat)
        z = (3+0.4*torch.tanh(feat@head)).reshape(1, Ht, Wt)
        pts = torch.cat([uvt[None]*(z[..., None]+s_t)/ft, z[..., None]], -1)
        return dict(points=pts, mask=torch.ones(1, Ht, Wt), metric_scale=torch.tensor([1.3]))
    photos = [dict(image=torch.rand(3, Ht, Wt, generator=gt), fov=float(np.degrees(2*math.atan(0.5/0.6)))) for _ in range(6)]
    cache = Z.teacher_cache_v3(None, net, photos, 'cpu')
    pset = [(ph, c[0]) for ph, c in zip(photos[:3], Z.teacher_cache_v3(None, net, photos[:3], 'cpu', flips=(0,)))]
    low = [{'attn.qkv': 6, 'attn.proj': 3, 'mlp.fc1': 6, 'mlp.fc2': 6} for _ in blocks]
    st = Z.build_student(blocks, low, svd, 'cpu', q=3); holder.blocks = st
    order = Y.train_order(6, 160)
    log = open(os.devnull, 'w')
    tr = Z.distil_v3(None, net, st, photos, cache, order, 'cpu', log, 'toy', None, pset)
    check(f"toy distillation lowers the probe ({tr['probe']['0']:.5f} -> {tr['probe']['50']:.5f} -> {tr['probe']['end']:.5f}) and passes the gate",
          tr['gate'] and tr['probe']['end'] < tr['probe']['0'] and tr['steps_run'] == 160 and tr['skipped'] == 0)
    check(f"step 1: B gets gradients, A none (B starts at 0), all pretrained tensors do ({tr['nonzero_grads_step1']})",
          tr['nonzero_grads_step1']['B'] == 12 and tr['nonzero_grads_step1']['A'] == 0 and tr['nonzero_grads_step1']['old'] == 30)
    check('after training nothing is left trainable', not any(p.requires_grad for p in st.parameters()))
    holder.blocks = Z.build_student(blocks, dense, svd, 'cpu', q=3)
    trf = Z.distil_v3(None, net, holder.blocks, photos, cache, order, 'cpu', log, 'F', None, pset, tau=-1.0, stop_after=Z.GATE_STEP)
    check(f"control: probe at step 0 is ~0 for a perfect start ({trf['probe']['0']:.1e}); a failed gate stops at step {Z.GATE_STEP}",
          trf['probe']['0'] < 1e-10 and trf['gate'] is False and trf['steps_run'] == Z.GATE_STEP and 'end' not in trf['probe'])
    holder.blocks = Z.build_student(blocks, low, svd, 'cpu', q=3)
    trh = Z.distil_v3(None, net, holder.blocks, photos, cache, order, 'cpu', log, 'h', None, pset, tau=-1.0)
    check('a failed gate on an arm stops training at step 50 (no end probe)', trh['gate'] is False and trh['steps_run'] == 50 and 'end' not in trh['probe'])
    # ---- recipe v4 = X32b's distil_v3 at Q = 0 = the diagnosis's variant (ii) (q = 31 there; q = 3 here, B frozen at 0)
    s4 = Z.build_student(blocks, low, svd, 'cpu'); holder.blocks = s4
    t4 = Z.distil_v3(None, net, s4, photos, cache, order, 'cpu', log, 'v4', None, pset, stop_after=Z.GATE_STEP)
    check(f"v4 at step 1: no residual gradient, all 30 pretrained tensors get one ({t4['nonzero_grads_step1']})",
          t4['nonzero_grads_step1']['B'] == 0 and t4['nonzero_grads_step1']['A'] == 0 and t4['nonzero_grads_step1']['old'] == 30)
    sys.path.insert(0, os.path.join(HERE, '..', '..', 'X32b_rank_distilled', 'addendum_F_diag', 'code'))
    import diag as DG  # noqa: E402  (the diagnosis's frozen code, f51c811; it imports X32b's frozen x32b.py)
    s2 = DG.Z.build_student(blocks, low, svd, 'cpu', q=3); holder.blocks = s2
    t2 = DG.distil_diag(None, net, s2, photos, cache, order, 'cpu', dict(DG.VARIANTS)['ii'], pset)
    _, o4 = Z.groups(s4); _, o2 = DG.Z.groups(s2)
    check(f"v4 (Q = 0) equals the diagnosis's (ii) bit for bit after 50 steps: probe {t4['probe']['50']:.8f} vs {t2['probe50']:.8f}, the 30 trained tensors equal",
          t4['probe']['50'] == t2['probe50'] and all(torch.equal(a, b) for a, b in zip(o4, o2))
          and all(torch.equal(a, b) for a, b in zip([v for k, v in s4.state_dict().items() if k.endswith(('.P', '.Q', '.W'))],
                                                     [v for k, v in s2.state_dict().items() if k.endswith(('.P', '.Q', '.W'))])))
    check('the diagnosis code imported is the frozen one (diag.py 7d507003, x32b.py 06a95678)',
          X.sha(DG.__file__) == '7d50700364a182b85eb95f659dc75964e0bbf7b404d43e35713f9b263d5b0fce' and X.sha(DG.Z.__file__) == DG.X32B_SHA)
    s5 = Z.build_student(blocks, low, svd, 'cpu', q=3); holder.blocks = s5
    t5 = Z.distil_v3(None, net, s5, photos, cache, order, 'cpu', log, 'lr0', None, pset, stop_after=Z.GATE_STEP, lr_new=0.0)
    check('distil_v3 lr_new reaches the optimizer: at lr_new 0 the residual stays 0 while the small tensors train',
          all(torch.all(q.B == 0) for q in s5.modules() if isinstance(q, Z.LRLinear)) and t5['steps_run'] == Z.GATE_STEP)
    holder.blocks = nn.ModuleList(blocks)

    # ---- verdict logic on synthetic records
    places = [f'2011_09_26_drive_{i:04d}_sync' for i in range(21)]
    ids = [f'p{i:03d}' for i in range(200)]; pl_of = {i: places[k % 21] for k, i in enumerate(ids)}
    rs = np.random.default_rng(5)

    def recs(vals, before=None, fail=(), no_before=False):
        out = []; noise = {i: rs.normal(0, 0.003) for i in ids}
        for (arm, stage), v in [(('full', 'ref'), 0.09)]+[((a, 'before'), (before or {}).get(a, 0.5)) for a in AN.ARMS if not no_before] + \
                               [((a, 'after'), vals[a]) for a in AN.ARMS if a not in fail]:
            for i in ids:
                x = v*(1+rs.normal(0, 0.02))+noise[i]
                out.append(dict(arm=arm, stage=stage, id=i, place=pl_of[i], K_absrel=x, U_absrel=x*1.3, K_e=0.01, U_e=0.02,
                                K_n=1000, K_bad=0, U_n=1000, U_bad=0, **({} if arm == 'full' else dict(d_ref=0.1))))
        return out

    def plan(fail=(), skip=0, f_fail=False):
        arms = {a: dict(cut_encoder_module=0.2505, train=dict(gate=a not in fail, probe={'0': 0.3, '50': 0.2}, steps=1300, steps_run=1300,
                                                              skipped=skip, nonfinite=0, one_head=0)) for a in AN.ARMS}
        arms['F'] = dict(train=dict(gate=not f_fail, probe={'0': 0.0, '50': 1e-4}))
        return dict(arms=arms, arms_done=['F']+list(AN.ARMS), tau_full=1e-3)

    def run(vals, fail=(), skip=0, drop=None, f_fail=False, no_before=False, aiii=None):
        with tempfile.TemporaryDirectory() as t:
            rp, pp, op = (os.path.join(t, n) for n in ('r.jsonl', 'p.json', 'o.json'))
            with open(rp, 'w') as f:
                for r in recs(vals, fail=fail, no_before=no_before):
                    if drop and r['arm'] == drop and r['stage'] == 'after' and r['id'] == 'p000':
                        continue
                    f.write(json.dumps(r)+'\n')
                if aiii is not None and aiii[1]:        # post-hoc A_iii: after-records only if its own gate passed
                    for i in ids:
                        f.write(json.dumps(dict(arm='A_iii', stage='after', id=i, place=pl_of[i], K_absrel=aiii[0], U_absrel=aiii[0], K_e=0.01,
                                                U_e=0.02, K_n=1000, K_bad=0, U_n=1000, U_bad=0, d_ref=0.1))+'\n')
            pj = plan(fail, skip, f_fail)
            if aiii is not None:
                pj['arms']['A_iii'] = dict(train=dict(gate=aiii[1], probe={'0': 0.3, '50': 0.4 if not aiii[1] else 0.2}, steps=1300,
                                                      steps_run=50 if not aiii[1] else 1300, skipped=0, nonfinite=0, one_head=0))
                pj['arms_done'].append('A_iii')
            json.dump(pj, open(pp, 'w'))
            so = sys.stdout; sys.stdout = open(os.devnull, 'w')
            try:
                AN.main(4, 'analyze.py', rp, pp, op)
            finally:
                sys.stdout.close(); sys.stdout = so
            return json.load(open(op))['verdict']
    base = dict(C=0.20, A=0.15, D=0.25, E0=0.19, E1=0.20, E2=0.21)
    check('verdict: PASS (A 25 % below C, D above C, A below every E)', run(base) == 'PASS')
    check('verdict: KILL (A within noise of random)', run(dict(base, A=0.20)) == 'KILL')
    check('verdict: UNINFORMATIVE (C wrecked, >= 3x full)', run(dict(base, C=0.30)) == 'UNINFORMATIVE')
    check('verdict: UNINFORMATIVE (A and every E wrecked)', run(dict(base, A=0.28, E0=0.29, E1=0.3, E2=0.31)) == 'UNINFORMATIVE')
    check('verdict: NEITHER (A clears E but beats C by under 10 %)', run(dict(base, C=0.16, A=0.15, D=0.25, E0=0.19)) == 'NEITHER')
    check('verdict: NOT READ when an arm fails the do-no-harm gate', run(base, fail=('E1',)) == 'NOT READ: RECIPE HARMS')
    check('post-hoc A_iii never moves the mark: PASS stays PASS whether A_iii fails its gate, or passes far below every arm',
          run(base, aiii=(0.5, False)) == 'PASS' and run(base, aiii=(0.01, True)) == 'PASS' and run(base, fail=('E1',), aiii=(0.01, True)) == 'NOT READ: RECIPE HARMS')
    check('verdict: NOT READ when the full-model control F fails, even if every arm passes', run(base, f_fail=True) == 'NOT READ: RECIPE HARMS')
    check('verdict: the gate comes before completeness (failed gate + incomplete arm gives NOT READ)', run(base, fail=('E1',), drop='D') == 'NOT READ: RECIPE HARMS')
    check('verdict: the untrained (before) stages are description only; PASS without them', run(base, no_before=True) == 'PASS')
    check('verdict: NOT DECIDED when an arm skipped > 2 % of its steps', run(base, skip=40) == 'NOT DECIDED')
    check('verdict: NOT DECIDED when an arm stage is incomplete', run(base, drop='D') == 'NOT DECIDED')
    print(f'selftest: all {N_OK[0]} checks passed')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
