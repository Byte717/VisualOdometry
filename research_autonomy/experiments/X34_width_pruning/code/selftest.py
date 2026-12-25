"""X34 selftest on CPU, no model and no data: copies, counts, allocation, ranking, pruning = physical removal, gate gradients,
mean compensation, planted control (toy), invariance of the saliency, verdict logic."""
import hashlib
import json
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze as AZ  # noqa: E402
import x34 as Z  # noqa: E402
import x32_copy as X  # noqa: E402

COPY_SHA = {'x32_copy.py': '377f11dd06c504a2c252078290c23bab1b0328b3fb5c929cd3c8113750d48f28',     # X32 code/x32.py at 6fd4461
            'x32_analyze_copy.py': '353dcff9bc036a9788437b2d88a4341be58f78140b14254e1762aa3c484a0514'}  # X32 code/analyze.py at 6fd4461


class Attn(nn.Module):                       # DINOv2's Attention.forward (moge_pinned), eval branch
    def __init__(s, C, H):
        super().__init__(); s.num_heads = H; s.qkv = nn.Linear(C, 3*C); s.proj = nn.Linear(C, C)

    def forward(s, x):
        B, N, C = x.shape
        qkv = s.qkv(x).reshape(B, N, 3, s.num_heads, C//s.num_heads).permute(2, 0, 3, 1, 4); q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        return s.proj(x.permute(0, 2, 1, 3).reshape(B, N, C))


class Mlp(nn.Module):
    def __init__(s, C, n):
        super().__init__(); s.fc1 = nn.Linear(C, n); s.fc2 = nn.Linear(n, C)

    def forward(s, x):
        return s.fc2(F.gelu(s.fc1(x)))


class LS(nn.Module):
    def __init__(s, C):
        super().__init__(); s.gamma = nn.Parameter(torch.rand(C)*.5+.1)

    def forward(s, x):
        return x*s.gamma


class Blk(nn.Module):
    def __init__(s, C=32, H=4, n=64):
        super().__init__(); s.norm1, s.attn, s.ls1, s.norm2, s.mlp, s.ls2 = nn.LayerNorm(C), Attn(C, H), LS(C), nn.LayerNorm(C), Mlp(C, n), LS(C)

    def forward(s, x):
        x = x+s.ls1(s.attn(s.norm1(x))); return x+s.ls2(s.mlp(s.norm2(x)))


def small_copy(blk, keep_h, keep_u):
    """The physically smaller block: kept heads' q, k, v rows and proj columns; kept units' fc1 rows and fc2 columns."""
    C, H, hd, n = Z.dims(blk); s = Blk(C, max(1, len(keep_h)), max(1, len(keep_u))).double()
    rows = np.concatenate([t*C + Z.head_cols(h, hd) for t in range(3) for h in keep_h]); cols = np.concatenate([Z.head_cols(h, hd) for h in keep_h])
    Ch = hd*len(keep_h)
    with torch.no_grad():
        for a in ('norm1', 'norm2', 'ls1', 'ls2'):
            getattr(s, a).load_state_dict(getattr(blk, a).state_dict())
        s.attn = Attn(C, H).double(); s.attn.num_heads = len(keep_h)
        s.attn.qkv = nn.Linear(C, 3*Ch).double(); s.attn.qkv.weight.copy_(blk.attn.qkv.weight[rows]); s.attn.qkv.bias.copy_(blk.attn.qkv.bias[rows])
        s.attn.proj = nn.Linear(Ch, C).double(); s.attn.proj.weight.copy_(blk.attn.proj.weight[:, cols]); s.attn.proj.bias.copy_(blk.attn.proj.bias)
        s.mlp.fc1.weight.copy_(blk.mlp.fc1.weight[keep_u]); s.mlp.fc1.bias.copy_(blk.mlp.fc1.bias[keep_u])
        s.mlp.fc2.weight.copy_(blk.mlp.fc2.weight[:, keep_u]); s.mlp.fc2.bias.copy_(blk.mlp.fc2.bias)

    def fwd(x):                              # the attention of a smaller block with hd-wide heads
        B, N, _ = x.shape
        y = s.norm1(x); qkv = s.attn.qkv(y).reshape(B, N, 3, len(keep_h), hd).permute(2, 0, 3, 1, 4); q, k, v = qkv.unbind(0)
        a = F.scaled_dot_product_attention(q, k, v).permute(0, 2, 1, 3).reshape(B, N, Ch)
        x = x+s.ls1(s.attn.proj(a)); return x+s.ls2(s.mlp(s.norm2(x)))
    return fwd


def check(name, cond):
    print(('ok  ' if cond else 'FAIL'), name); assert cond, name


def toy_net(nb=3, C=32, H=4, n=64, seed=0):
    torch.manual_seed(seed); bl = nn.ModuleList([Blk(C, H, n).double() for _ in range(nb)])
    with torch.no_grad():
        for b in bl:
            for p in b.parameters():
                p.add_(torch.randn_like(p)*0.05)
    return bl


def run(bl, x):
    for b in bl:
        x = b(x)
    return x


def main(argc: int, *argv: str) -> int:
    torch.manual_seed(0)
    # copies of X32 and the photo list
    for f, h in COPY_SHA.items():
        check(f'{f} is X32 at 6fd4461 (sha256)', hashlib.sha256(open(os.path.join(HERE, f), 'rb').read()).hexdigest() == h)
    check('sample.json is X32\'s (sha256 47679ab0...)', X.sha(os.path.join(HERE, '..', 'sample.json')) == X.SAMPLE_SHA)
    # counts (ViT-L numbers)
    check('ViT-L: head costs 262,336, MLP unit 2,049', Z.unit_costs(1024, 16, 4096) == (262336, 2049))
    h, u, R, rem = Z.cut_counts(12_598_272, 1024, 16, 4096)
    check(f'cut: 96 heads + 24,600 units = {rem} vs X32 cut {R} (diff {rem-R})', (h, u, R) == (96, 24600, 75589620) and abs(rem-R) < 2049)
    check('head/MLP split: 25.00 % of heads, 25.02 % of units', h/384 == 0.25 and abs(u/98304-0.25025) < 1e-4)
    # allocation
    rng = np.random.default_rng(1)
    for tag, sc in (('lognormal(0,1)', np.exp(rng.normal(0, 1, 24))), ('lognormal(0,3)', np.exp(rng.normal(0, 3, 24))), ('depth-like', np.geomspace(1, 1e-3, 24))):
        kh, ku = Z.alloc_counts(sc, 16, 288), Z.alloc_counts(sc, 4096, 73704)
        check(f'alloc {tag}: exact totals and caps', kh.sum() == 288 and ku.sum() == 73704 and kh.max() <= 16 and ku.max() <= 4096 and min(kh.min(), ku.min()) >= 0)
        o = np.argsort(sc)
        check(f'alloc {tag}: higher score keeps at least as many (within 1 for rounding)', np.all(np.diff(ku[o]) >= -1) and np.all(np.diff(kh[o]) >= -1))
        kd = Z.permute_counts(ku, lambda f: X.reversed_assignment(f, sc)); kr = [Z.permute_counts(ku, lambda f: X.random_perm(f, k)) for k in range(3)]
        check(f'alloc {tag}: W-D reverses (highest score gets the fewest), W-D/W-R keep the multiset',
              kd[np.argmax(sc)] == ku.min() and kd[np.argmin(sc)] == ku.max() and all(sorted(k) == sorted(ku) for k in [kd]+kr))
        perms = [X.random_perm(np.arange(24.0), k).astype(int) for k in range(3)]
        check(f'alloc {tag}: W-R seed k moves heads and units with the same permutation',
              all(np.array_equal(Z.permute_counts(kh, lambda f: X.random_perm(f, k)), kh[perms[k]])
                  and np.array_equal(Z.permute_counts(ku, lambda f: X.random_perm(f, k)), ku[perms[k]]) for k in range(3)))
    check('uniform: 12 heads and 3,071 units in every block', np.all(Z.alloc_counts(np.ones(24), 16, 288) == 12) and np.all(Z.alloc_counts(np.ones(24), 4096, 73704) == 3071))
    check('keep_top: k largest, ties to the lower index', Z.keep_top([1, 3, 3, 0, 2], 2).tolist() == [1, 2] and Z.keep_top([5, 5, 5], 2).tolist() == [0, 1])
    g = Z.keep_global(np.array([[1, 9, 2], [8, 0, 7]]), 3)
    check('keep_global: top 3 across blocks', [x.tolist() for x in g] == [[1], [0, 2]])

    # pruning = physical removal (toy DINOv2 block, float64)
    bl = toy_net(1)[0]; C, H, hd, n = Z.dims(bl); x = torch.randn(2, 11, C, dtype=torch.float64)
    for kh_, ku_ in (([0, 2], list(range(0, n, 3))), ([1], [5]), ([0, 1, 2, 3], list(range(n))), ([3], list(range(1, n)))):
        b2 = Blk(C, H, n).double(); b2.load_state_dict(bl.state_dict())
        nh, nu = Z.prune_block(b2, kh_, ku_)
        with torch.no_grad():
            ok = torch.allclose(b2(x), small_copy(bl, kh_, ku_)(x), atol=1e-12, rtol=1e-10)
        M = Z.prune_masks(b2, kh_, ku_); hc, uc = Z.unit_costs(C, H, n)
        gone = sum(int((~mk).sum()) for _, mk in M)
        check(f'prune heads {kh_} units {len(ku_)}: equals the physically smaller block; removed entries zero; count = {nh}x{hc} + {nu}x{uc}',
              ok and all(not bool(t[~mk].any()) for t, mk in M) and gone == nh*hc+nu*uc and (nh, nu) == (H-len(kh_), n-len(ku_)))
    # gate gradients by finite differences (3-block toy net, scalar loss)
    bl = toy_net(3); r = torch.randn(2, 11, C, dtype=torch.float64)
    loss = lambda y: (torch.sin(y)*r).sum()
    G = Z.Gates(bl, 'cpu')
    for k in G.c:
        G.c[k].data = G.c[k].data.double(); G.d[k].data = G.d[k].data.double()
    L = loss(run(bl, x)); L.backward(); gr = G.grads(); mu = G.means(); G.remove()

    def L_scaled(b, name, chans, eps, centered):
        def hook(mod, a):
            y = a[0].clone(); m_ = mu[b, name].to(y.dtype)
            y[..., chans] = (m_[chans] + (1+eps)*(y[..., chans]-m_[chans])) if centered else (1+eps)*y[..., chans]
            return (y,)
        mod = bl[b].attn.proj if name == 'proj' else bl[b].mlp.fc2
        hh = mod.register_forward_pre_hook(hook)
        with torch.no_grad():
            v = float(loss(run(bl, x)))
        hh.remove(); return v
    worst = 0.0
    for b, name, chans, grp in ((1, 'fc2', [7], 1), (2, 'fc2', [0], 1), (0, 'proj', list(Z.head_cols(2, hd)), hd), (2, 'proj', list(Z.head_cols(0, hd)), hd)):
        A_, B_ = gr[b, name]
        for centered in (False, True):
            fd = (L_scaled(b, name, chans, 1e-6, centered)-L_scaled(b, name, chans, -1e-6, centered))/2e-6
            an = float(np.sum((A_-mu[b, name].numpy()*B_)[chans] if centered else A_[chans]))
            worst = max(worst, abs(fd-an)/max(1e-12, abs(an)))
    check(f'gate gradients (plain and centred, heads and units) match finite differences (worst rel {worst:.1e})', worst < 1e-6)
    s1 = Z.saliency(np.stack([gr[1, 'proj'][0]]*2), np.stack([gr[1, 'proj'][1]]*2), mu[1, 'proj'].numpy(), hd, True)
    check('saliency groups head channels in DINOv2 order (h*hd + d)', np.allclose(s1[1], np.sum((gr[1, 'proj'][0]-mu[1, 'proj'].numpy()*gr[1, 'proj'][1])[Z.head_cols(1, hd)])**2))
    # mean compensation and the G1c layout gate on the toy block
    check(f'G1c on the toy block: gate = prune, compensation = replacing by mu (rel {Z.layout_gate(toy_net(1)[0].float(), "cpu"):.1e})',
          Z.layout_gate(toy_net(1)[0].float(), 'cpu') <= 1e-5)
    # invariance: rescaling a head's v rows by a and its proj columns by 1/a keeps the function and the saliency, but moves the magnitude
    bl = toy_net(3, seed=3); xx = torch.randn(4, 11, C, dtype=torch.float64)

    def sal_of(bl):
        G = Z.Gates(bl, 'cpu'); As, Bs = {}, {}
        for k in G.c:
            G.c[k].data = G.c[k].data.double(); G.d[k].data = G.d[k].data.double()
        for i in range(4):
            G.zero_grad(); loss(run(bl, xx[i:i+1]).expand(2, -1, -1)).backward()
            for k, (a_, b_) in G.grads().items():
                As.setdefault(k, []).append(a_); Bs.setdefault(k, []).append(b_)
        mu_ = G.means(); G.remove()
        return [Z.unit_saliencies({k: np.stack(v) for k, v in As.items()}, {k: np.stack(v) for k, v in Bs.items()}, mu_, b, hd) for b in range(3)]
    s_a = sal_of(bl); mag_a = Z.magnitudes(bl[1])
    with torch.no_grad():
        vr = torch.as_tensor(2*C + Z.head_cols(1, hd)); bl[1].attn.qkv.weight[vr] *= 7.0; bl[1].attn.qkv.bias[vr] *= 7.0
        bl[1].attn.proj.weight[:, torch.as_tensor(Z.head_cols(1, hd))] /= 7.0
    s_b = sal_of(bl); mag_b = Z.magnitudes(bl[1])
    check('reparametrisation: Fisher saliency unchanged, magnitude moves (the two rankings measure different things)',
          np.allclose(s_a[1][0], s_b[1][0], rtol=1e-6) and not np.isclose(mag_a[0][1], mag_b[0][1], rtol=1e-3))
    # planted control (the job's function) on a toy net with 16 heads: passes when wired right, fails when the measurement is mis-indexed
    torch.manual_seed(11); blp = nn.ModuleList([Blk(64, 16, 128).double() for _ in range(3)]); xp = torch.randn(16, 11, 64, dtype=torch.float64)
    with torch.no_grad():
        for b in blp:
            for q in b.parameters():
                q.add_(torch.randn_like(q)*0.05)
    rp = torch.randn(2, 11, 64, dtype=torch.float64)

    def toy_measure(flip=False):
        def f():
            G = Z.Gates(blp, 'cpu', which=[1]); As, Bs, Ls = {}, {}, []
            for k in G.c:
                G.c[k].data = G.c[k].data.double(); G.d[k].data = G.d[k].data.double()
            for i in range(16):
                G.zero_grad(); L = (torch.sin(run(blp, xp[i:i+1]).expand(2, -1, -1))*rp).sum(); L.backward(); Ls.append(float(L))
                for k, (a_, b_) in G.grads().items():
                    As.setdefault(k, []).append(a_); Bs.setdefault(k, []).append(b_)
            mu_ = G.means(); G.remove()
            sh_, su_ = Z.unit_saliencies({k: np.stack(v) for k, v in As.items()}, {k: np.stack(v) for k, v in Bs.items()}, mu_, 1, 4)
            return (sh_[::-1].copy(), su_[::-1].copy(), np.array(Ls)) if flip else (sh_, su_, np.array(Ls))
        return f
    w0 = [q.detach().clone() for q in blp[1].parameters()]
    cg = Z.planted_control(blp[1], 4, toy_measure(), np.random.default_rng([X.SEED, 34, 1]))
    cb = Z.planted_control(blp[1], 4, toy_measure(flip=True), np.random.default_rng([X.SEED, 34, 1]))
    check(f"planted control (toy): passes when wired right (unit ranks max {max(cg['unit_ranks'])}, heads {cg['head_ranks']}), "
          f"fails when the measurement is mis-indexed (unit ranks max {max(cb['unit_ranks'])}, heads {cb['head_ranks']}); weights restored",
          cg['passed'] and not cb['passed'] and all(torch.equal(a, b) for a, b in zip(w0, blp[1].parameters())))
    # plans on 24 toy blocks
    blocks = [Blk(32, 4, 64) for _ in range(24)]; rng = np.random.default_rng(5)
    sal = [(rng.random(4), rng.random(64)) for _ in range(24)]; mg = [Z.magnitudes(b) for b in blocks]; sc = np.exp(rng.normal(0, 1, 24))
    plan = Z.build_plans(blocks, sc, sal, sal, mg, 72, 1152)
    check('plans: every arm keeps 72 heads and 1,152 units, lists match counts', all(sum(p['heads']) == 72 and sum(p['units']) == 1152
          and [len(a) for a in p['keep_h']] == p['heads'] and [len(a) for a in p['keep_u']] == p['units'] for p in plan.values()))
    check('plans: W-S/W-U/W-U0 uniform; W-F/W-F0 share counts; W-D/W-R permute W-F; compensation off only in W-F0, W-U0',
          plan['W-S']['units'] == plan['W-U']['units'] == [48]*24 and plan['W-F']['units'] == plan['W-F0']['units']
          and all(sorted(plan[a]['units']) == sorted(plan['W-F']['units']) for a in ('W-D', 'W-R0', 'W-R1', 'W-R2'))
          and {a for a, p in plan.items() if p['comp'] == 'none'} == {'W-F0', 'W-U0'})
    check('plans: W-F keeps the top-saliency units, W-U the top-magnitude units',
          plan['W-F']['keep_u'][0] == Z.keep_top(sal[0][1], plan['W-F']['units'][0]).tolist() and plan['W-U']['keep_u'][3] == Z.keep_top(mg[3][1], 48).tolist())

    # W-C: second moments, CORP score and closed-form repair
    torch.manual_seed(7); bl = toy_net(2, seed=7); xs = torch.randn(24, 9, C, dtype=torch.float64)
    mo = Z.Moments(bl, 'cpu')
    with torch.no_grad():
        run(bl, xs)
    mo.remove(); Sm = {k: mo.get(k) for k in mo.S}
    acts = {}
    hk = [bl[1].mlp.fc2.register_forward_pre_hook(lambda mod, a: acts.__setitem__('f', a[0].reshape(-1, a[0].shape[-1]))),
          bl[1].attn.proj.register_forward_pre_hook(lambda mod, a: acts.__setitem__('p', a[0].reshape(-1, a[0].shape[-1])))]
    with torch.no_grad():
        run(bl, xs)
    for h_ in hk:
        h_.remove()
    xf = torch.cat([acts['f'], torch.ones_like(acts['f'][:, :1])], 1)
    check('Moments: augmented second moment equals the direct average over tokens', torch.allclose(Sm[1, 'fc2'], xf.T @ xf/xf.shape[0], rtol=1e-5, atol=1e-7))
    sc_c = Z.corp_scores(bl[1], Sm[1, 'fc2']); W2 = bl[1].mlp.fc2.weight; b2 = bl[1].mlp.fc2.bias
    check("W-C score: E[x_i^2] * ||W2[:, i]|| (CORP's paper default)", np.allclose(sc_c, ((acts['f']**2).mean(0)*W2.norm(dim=0)).detach().numpy(), rtol=1e-6))
    with torch.no_grad():
        Wn, bn = Z.corp_repair(W2, b2, Sm[1, 'fc2'], list(range(n)))
        same = torch.equal(Wn, W2) and torch.equal(bn, b2)
        keep = list(range(0, n, 2)); rm = [j for j in range(n) if j not in keep]; Wn, bn = Z.corp_repair(W2, b2, Sm[1, 'fc2'], keep)
        Xf = acts['f']; mu_ = Xf.mean(0); Xc = Xf-mu_
        Cv = Xc.T @ Xc/Xf.shape[0]; Bm = torch.linalg.solve(Cv[keep][:, keep]+1e-3*torch.eye(len(keep), dtype=Cv.dtype), Cv[keep][:, rm]).T
        W_ref = W2[:, keep]+W2[:, rm] @ Bm; b_ref = b2+W2[:, rm] @ (mu_[rm]-Bm @ mu_[keep])
        Y = Xf @ W2.T + b2; e_c = float(((Xf @ Wn.T + bn - Y)**2).mean())
        e_mc = float(((Xf[:, keep] @ W2[:, keep].T + b2 + W2[:, rm] @ mu_[rm] - Y)**2).mean())
        W0, b0 = Z.corp_repair(W2, b2, Sm[1, 'fc2'], keep, lam=0.0); ref = torch.linalg.lstsq(torch.cat([Xf[:, keep], torch.ones_like(Xf[:, :1])], 1), Y).solution.T
    check(f'W-C repair: keeping all changes nothing; zero outside keep; equals the CORP formula written out; with lam = 0 equals least squares; '
          f'error {e_c:.2e} <= mean compensation {e_mc:.2e}',
          same and not bool(Wn[:, rm].any()) and torch.allclose(Wn[:, keep], W_ref, atol=1e-5) and torch.allclose(bn, b_ref, atol=1e-5)
          and torch.allclose(W0[:, keep], ref[:, :-1], atol=1e-5) and torch.allclose(b0, ref[:, -1], atol=1e-5) and e_c <= e_mc)
    check('recipe helpers: warm-up 1/50 .. 1 over 50 steps, cosine to ~0 at N', np.isclose(Z.lr_factor(0, 1300), 1/50) and Z.lr_factor(49, 1300) == 1.0
          and np.isclose(Z.lr_factor(50, 1300), 1.0) and Z.lr_factor(1299, 1300) < 1e-5)
    o = Z.train_order(165, 1300); r0 = np.random.default_rng([X.SEED, 3]).permutation(330)
    check('recipe order: 1300 (photo, mirror) items, the first 330 a permutation of all items, from default_rng([20261225, 3])',
          len(o) == 1300 and len(set(o[:330])) == 330 and o[0] == [(i, f) for i in range(165) for f in (0, 1)][r0[0]])
    plan = Z.build_plans(blocks, sc, sal, sal, mg, 72, 1152, corp=[rng.random(64) for _ in range(24)], kept_u_c=1000)
    check('plans: W-C keeps every head, cuts MLP units only, the same number per block (+1 by largest remainder), with the CORP repair',
          sorted(set(plan['W-C']['units'])) == [41, 42] and sum(plan['W-C']['units']) == 1000 and plan['W-C']['comp'] == 'corp'
          and all(a == [0, 1, 2, 3] for a in plan['W-C']['keep_h']))

    # verdict logic on synthetic records (21 drives, 200 photos)
    places = [f'd{i % 21:02d}' for i in range(200)]; ids = [f'p{i:03d}' for i in range(200)]
    def recs(vals, seed=0):
        rg = np.random.default_rng(seed); R = {}
        for a, v in vals.items():
            R[a] = {i: dict(arm=a, id=i, place=p, K_absrel=float(v*(1+0.05*rg.normal())), U_absrel=float(v), K_e=0.0, U_e=0.0, K_bad=0, K_n=100, U_bad=0, U_n=100)
                    for i, p in zip(ids, places)}
        return R
    cases = {'PASS': dict(full=.1, **{'W-U': .2, 'W-F': .15, 'W-D': .25, 'W-R0': .19, 'W-R1': .2, 'W-R2': .21}),
             'KILL': dict(full=.1, **{'W-U': .2, 'W-F': .15, 'W-D': .25, 'W-R0': .15, 'W-R1': .15, 'W-R2': .15}),
             'NEITHER': dict(full=.1, **{'W-U': .2, 'W-F': .19, 'W-D': .25, 'W-R0': .22, 'W-R1': .23, 'W-R2': .24}),
             'UNINFORMATIVE (W-U wrecked)': dict(full=.1, **{'W-U': .31, 'W-F': .15, 'W-D': .4, 'W-R0': .2, 'W-R1': .2, 'W-R2': .2}),
             'KILL ': dict(full=.1, **{'W-U': .31, 'W-F': .2, 'W-D': .4, 'W-R0': .2, 'W-R1': .2, 'W-R2': .2}),
             'NEITHER (profile wrecks, uniform does not)': dict(full=.1, **{'W-U': .2, 'W-F': .35, 'W-D': .4, 'W-R0': .33, 'W-R1': .4, 'W-R2': .5}),
             'UNINFORMATIVE': dict(full=.1, **{'W-U': .31, 'W-F': .35, 'W-D': .4, 'W-R0': .33, 'W-R1': .4, 'W-R2': .5})}
    kdn = lambda vals: {(a if a == 'full' else a+'+KD'): v for a, v in vals.items()}
    def fam(vals, ok=True, fam=AZ.KD):
        R = recs(vals); bt = AZ.AN.Boot(places); return AZ.family(R, ids, bt, fam, ok, AZ.PRIMARY)
    for want, vals in cases.items():
        check(f'verdict on the distilled family: {want.strip()}', fam(kdn(vals))['verdict'] == want.strip())
    check('verdict: the no-training family reads the untrained arms the same way', fam(cases['PASS'], fam=AZ.NT)['verdict'] == 'PASS')
    check('verdict: a failed planted control overrides (CONTROL FAILED)', fam(kdn(cases['PASS']), ok=False)['verdict'] == 'CONTROL FAILED')
    vals = dict(cases['PASS']); vals['W-R0'] = .14
    v = fam(kdn(vals)); check('verdict: W-F above one R seed is not a pass', v['verdict'] != 'PASS' and v['brief_literal_pass'])
    vals = {k: v for k, v in cases['PASS'].items() if k not in ('W-D', 'W-R1', 'W-R2')}
    v = fam(kdn(vals)); check('verdict: W-D missing -> no PASS (condition 2 untested); one R seed is enough for KILL/NEITHER', v['verdict'] == 'NEITHER' and not v['D_present'])
    vals = {k: v for k, v in cases['KILL'].items() if k not in ('W-D', 'W-R1', 'W-R2')}
    check('verdict: KILL with W-D and two seeds missing', fam(kdn(vals))['verdict'] == 'KILL')
    with tempfile.TemporaryDirectory() as td:
        R = recs(dict(cases['PASS'], **kdn(cases['PASS']), **{'W-S': .18, 'W-C': .17, 'W-C+KD': .16, 'ViT-B': .11}))
        with open(os.path.join(td, 'records.jsonl'), 'w') as f:
            for a in R:
                for i in ids:
                    f.write(json.dumps(R[a][i])+'\n')
            f.write('{"arm": "W-G", "id"')               # a line cut by a time limit
        json.dump(dict(passed=True, unit_ranks=[1], head_ranks=[1, 2]), open(os.path.join(td, 'control.json'), 'w'))
        rc = AZ.main(3, 'analyze.py', td, os.path.join(td, 'v.json')); v = json.load(open(os.path.join(td, 'v.json')))
        dsc = v[AZ.PRIMARY]['description']
        check('analyze end to end: PASS on the distilled family, recovery, pairs and ViT-B described, cut line skipped',
              rc == 0 and v[AZ.PRIMARY]['primary']['verdict'] == 'PASS' and 'recovery W-F' in dsc and v['skipped_lines'] == 1
              and 'W-S - W-U' in dsc and 'W-F+KD - W-C+KD' in dsc and dsc['best_distilled']['arm'] == 'W-F+KD' and 'minus_ViT_B' in dsc['best_distilled'])
        with open(os.path.join(td, 'records.jsonl'), 'w') as f:
            for a in ('full', 'W-F+KD', 'W-U+KD'):
                for i in ids:
                    f.write(json.dumps(R[a][i])+'\n')
        check('analyze: NOT DECIDED without W-R0+KD', AZ.main(2, 'analyze.py', td) == 2)
    print('all checks passed')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
