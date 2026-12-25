"""X32 selftest on CPU, no model and no data: allocation, loop/tie sequences, scalar fits, counting, metrics, verdict logic."""
import json
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as AN  # noqa: E402
import x32 as X  # noqa: E402


class Attn(nn.Module):
    def __init__(s, d):
        super().__init__(); s.qkv = nn.Linear(d, 3*d); s.proj = nn.Linear(d, d)

    def forward(s, x):
        q, k, v = s.qkv(x).chunk(3, -1); a = torch.softmax(q@k.transpose(1, 2)/q.shape[-1]**.5, -1); return s.proj(a@v)


class Mlp(nn.Module):
    def __init__(s, d):
        super().__init__(); s.fc1 = nn.Linear(d, 4*d); s.fc2 = nn.Linear(4*d, d)

    def forward(s, x):
        return s.fc2(torch.nn.functional.gelu(s.fc1(x)))


class LS(nn.Module):
    def __init__(s, d):
        super().__init__(); s.gamma = nn.Parameter(torch.rand(d)*.5+.1)

    def forward(s, x):
        return x*s.gamma


class Blk(nn.Module):                       # the DINOv2 Block interface X32 uses (eval branch of its forward)
    def __init__(s, d):
        super().__init__(); s.norm1, s.attn, s.ls1, s.norm2, s.mlp, s.ls2 = nn.LayerNorm(d), Attn(d), LS(d), nn.LayerNorm(d), Mlp(d), LS(d)

    def forward(s, x):
        x = x+s.ls1(s.attn(s.norm1(x))); return x+s.ls2(s.mlp(s.norm2(x)))


def check(name, cond):
    print(('ok  ' if cond else 'FAIL'), name); assert cond, name


def main(argc: int, *argv: str) -> int:
    torch.manual_seed(0)
    # sequences
    check('loop: single block re-runs its predecessor', X.feedback_seq([5])[5] == 4 and X.feedback_seq([5])[:5] == list(range(5)))
    e = X.feedback_seq([5, 6]); check('loop: run of 2 re-runs the 2 before it, in order', e[5:7] == [3, 4] and e[7] == 7)
    e = X.feedback_seq([1, 2, 3]); check('loop: run longer than what precedes it cycles', e[1:4] == [0, 0, 0])
    e = X.feedback_seq([3, 4, 6, 7]); check('loop: later run uses earlier substitutes', e[3:5] == [1, 2] and e[6:8] == [e[4], e[5]] and set(e) & {3, 4, 6, 7} == set())
    e = X.feedback_seq([22, 23]); check('loop: tail run', e[22:] == [20, 21])
    s = np.arange(24, dtype=float)[::-1].copy()       # block 0 highest
    check('lowest/highest exclude block 0', X.lowest(s, 6) == [18, 19, 20, 21, 22, 23] and X.highest(s, 6) == [1, 2, 3, 4, 5, 6])
    e = X.neighbour_seq([5, 9], s); check("B': higher-score neighbour (left here)", e[5] == 4 and e[9] == 8)
    s2 = np.arange(24, dtype=float); e = X.neighbour_seq([5, 23], s2); check("B': right when right is higher; left at the end", e[5] == 6 and e[23] == 22)
    rb = [X.random_blocks(k, 6) for k in range(3)]; check('E_B draws: 6 distinct blocks from 1..23, seeds differ', all(len(set(r)) == 6 and min(r) >= 1 for r in rb) and len({tuple(r) for r in rb}) == 3)
    for k in range(3):
        rem = rb[k]; eff = X.feedback_seq(rem); check(f'E_B{k}: removed blocks never run', not (set(eff) & set(rem)))
    # allocation (ViT-L shapes)
    shapes = {'attn.qkv': (3072, 1024), 'attn.proj': (1024, 1024), 'mlp.fc1': (4096, 1024), 'mlp.fc2': (1024, 4096)}
    BT = 12_598_272; dense = 24*sum(m*n for m, n in shapes.values()); budget = dense-(6*BT-12)
    rng = np.random.default_rng(1); sc = np.exp(rng.normal(0, 1, 24))
    fA = X.proportional_fracs(sc, shapes, budget)
    fC = np.full(24, X.uniform_frac(shapes, budget)); fD = X.reversed_assignment(fA, sc)
    check('A: higher score -> larger fraction', np.all(np.diff(fA[np.argsort(sc)]) >= -1e-12))
    check('D_A: reversed (highest score gets the smallest fraction)', fD[np.argmax(sc)] == fA.min() and fD[np.argmin(sc)] == fA.max())
    check('D_A, E_A: same multiset as A', np.allclose(np.sort(fD), np.sort(fA)) and np.allclose(np.sort(X.random_perm(fA, 0)), np.sort(fA)))
    for nm, f in (('A', fA), ('C', fC), ('D_A', fD), ('E_A0', X.random_perm(fA, 0))):
        r, cost = X.ranks_from_fracs(f, shapes, budget)
        check(f'{nm}: cost <= budget and within one rank unit ({budget-cost})', cost <= budget and budget-cost < 5120)
        ok = all((r[b][k] == -1) == (f[b] >= 1) for b in range(24) for k in shapes)
        ok2 = all(r[b][k] == -1 or r[b][k]*(sum(shapes[k])) < shapes[k][0]*shapes[k][1] for b in range(24) for k in shapes)
        check(f'{nm}: dense iff f>=1, factored ranks save', ok and ok2)
    print('   uniform fraction', round(float(fC[0]), 5), 'ranks', X.ranks_from_fracs(fC, shapes, budget)[0][0])
    # SVD rank arithmetic
    W = torch.randn(48, 16, dtype=torch.float64); U, S_, Vh = torch.linalg.svd(W, full_matrices=False)
    check('full-rank reconstruction exact', torch.allclose((U*S_)@Vh, W, atol=1e-10))
    # scalar fits and counting on a toy encoder
    d, n = 16, 8
    blocks = [Blk(d) for _ in range(n)]
    for b in blocks:
        b.eval()
    X0 = torch.randn(5, 7, d)
    al, dist = X.fit_alphas(blocks, list(range(n)), X0, chunk=2); check('no ties: no scalars, stream equals full', al == {} and dist < 1e-6)
    twin = [Blk(d) for _ in range(n)]
    for i in range(n):
        twin[i].load_state_dict(blocks[3 if i == 4 else i].state_dict())
    eff = list(range(n)); eff[4] = 3
    al, dist = X.fit_alphas(twin, eff, X0, chunk=2)
    check('re-run of an identical block: scalars (1, 1) and zero distance', abs(al[4][0]-1) < 1e-5 and abs(al[4][1]-1) < 1e-5 and dist < 1e-5)
    al, dist = X.fit_alphas(blocks, X.feedback_seq([2, 5], n), X0, chunk=2)
    al0, dist0 = X.fit_alphas(blocks, X.feedback_seq([2, 5], n), X0, chunk=2, fit=False)
    print(f'   toy final distance: fitted {dist:.4f}, drop {dist0:.4f} (greedy per-branch fits need not beat drop at the end; description only)')
    check('scalars fitted at the tied positions only; drop gives zeros', set(al) == {2, 5} and al0 == {2: (0.0, 0.0), 5: (0.0, 0.0)})
    # greedy LS: at position 2 the fitted attention scalar minimises the distance to the full mid-stream
    with torch.no_grad():
        x2 = blocks[1](blocks[0](X0)); xm = x2+X.attn_branch(blocks[2], x2); dlt = X.attn_branch(blocks[1], x2)
        f = lambda a: float(((x2+a*dlt-xm)**2).sum())
    a = al[2][0]; check('attention scalar is the 1-D least-squares minimum', f(a) <= min(f(a-1e-3), f(a+1e-3)))
    bb = nn.Module(); bb.pos = nn.Parameter(torch.zeros(3)); bb.blocks = nn.ModuleList(blocks)
    eff = X.feedback_seq([2, 5], n); used = sorted(set(eff))
    bb.blocks = nn.ModuleList([X.Pos(blocks[l]) if eff[l] == l else X.Pos(blocks[eff[l]], 1.0, 1.0) for l in range(n)])
    want = 3+len(used)*X.block_total(blocks[0])
    check('unique parameters of the tied encoder', X.unique_params(bb, [blocks[u] for u in used]) == want
          and len({id(p) for p in bb.parameters()}) == 1+len(used)*len(list(blocks[0].parameters())))
    with torch.no_grad():
        ref = X0.clone()
        for b in blocks:
            ref = b(ref)
        bb.blocks = nn.ModuleList([X.Pos(b) for b in blocks]); got = X0.clone()
        for p in bb.blocks:
            got = p(got)
    check('Pos wrapper identity', torch.equal(ref, got))
    # metrics
    g = np.full((4, 4), 10.0); v = np.ones((4, 4), bool); v[0, 0] = False
    m0 = X.metrics(g.copy(), g, v); check('metrics: exact prediction', m0['absrel'] == 0 and m0['e'] == 0 and m0['n'] == 15 and m0['bad'] == 0)
    p = g*1.1; p[1, 1] = np.nan; p[2, 2] = -1
    m1 = X.metrics(p, g, v); check('metrics: bad values kept as 1e-3 m and counted', m1['bad'] == 2 and abs(m1['absrel']-(13*.1+2*(1-1e-4))/15) < 1e-9 and abs(m1['e']-np.log(1.1)) < 1e-12)
    # verdict logic on synthetic records (21 places)
    def recs(level):
        rng = np.random.default_rng(7); out = []
        places = [f'p{k:02d}' for k in range(21)]; ids = [(places[i % 21], f'{places[i % 21]}/{i:03d}') for i in range(200)]
        for arm, base in level.items():
            for k, (pl, i) in enumerate(ids):
                z = base*(1+0.02*rng.normal()); out.append(dict(arm=arm, id=i, place=pl, K_absrel=z, U_absrel=z*1.2, K_e=.1, U_e=.2, K_bad=0, U_bad=0, K_n=100, U_n=100))
        return out
    base = dict(full=.10, C=.25, D_A=.60, E_A0=.27, E_A1=.26, E_A2=.28, C_B=.20, D_B=.40, E_B0=.21, E_B1=.22, E_B2=.20)
    cases = [('PASS by A', dict(base, A=.20, B=.20), 'PASS', ['A']),
             ('KILL: both within E', dict(base, A=.27, B=.21), 'KILL', []),
             ('NEITHER: A beyond E but <10% over C', dict(base, A=.235, B=.21), 'NEITHER', []),
             ('no pass when D is not worse', dict(base, A=.20, D_A=.25, B=.21), 'NEITHER', []),
             ('UNINFORMATIVE: both uniform arms wrecked', dict(base, C=.40, C_B=.35, A=.20, B=.20), 'UNINFORMATIVE', []),
             ('one family wrecked, other within noise: no kill', dict(base, C=.40, A=.38, B=.21), 'NEITHER', []),
             ('below mean(E) but above one seed: no kill', dict(base, A=.27, B=.205), 'NEITHER', []),
             ("A's profile wrecks every ordering: A uninformative, so no kill", dict(base, A=.35, E_A0=.36, E_A1=.37, E_A2=.38, D_A=.40, B=.21), 'NEITHER', [])]
    for nm, lv, want, arms in cases:
        with tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False) as f:
            for r in recs(lv):
                f.write(json.dumps(r)+'\n')
        R, _ = AN.load(f.name); ids = sorted(R['full']); res = AN.verdict(R, ids, [R['full'][i]['place'] for i in ids]); os.unlink(f.name)
        check(f'verdict {nm}: {res["verdict"]} {res["passing_arms"]}', res['verdict'] == want and res['passing_arms'] == arms)
    # a run cut off mid-arm: the half-written line is skipped and the incomplete arm dropped
    rr = recs(dict(base, A=.20, B=.20))
    with tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False) as f:
        for r in rr:
            f.write(json.dumps(r)+'\n')
        for r in recs(dict(Bp=.3))[:150]:
            f.write(json.dumps(r)+'\n')
        f.write('{"arm": "Bp", "id": "p0')
    R0, skipped = AN.load(f.name); R, dropped, ids = AN.complete(R0); os.unlink(f.name)
    check('cut-off run: 1 line skipped, Bp dropped, verdict arms kept', skipped == 1 and dropped == ['Bp'] and len(ids) == 200 and 'B' in R)
    # the Fisher pass's shift gradient (implicit function theorem) against MoGe's solver and finite differences of an exact solve
    import types
    sys.modules.setdefault('cv2', types.ModuleType('cv2'))
    root = os.path.dirname(os.path.abspath(__file__))
    while not os.path.isdir(os.path.join(root, 'research_reset')):   # the repository root, wherever this folder sits
        root = os.path.dirname(root)
    sys.path[:0] = [f'{root}/research_reset/third_party/moge_pinned', f'{root}/research_reset/third_party/utils3d_moge_pinned']
    from moge.utils.geometry_torch import recover_focal_shift, normalized_view_plane_uv
    H, W, fo, st = 40, 80, 1.2, 1.7
    uv = normalized_view_plane_uv(W, H, dtype=torch.float64)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, H, dtype=torch.float64), torch.linspace(0, 1, W, dtype=torch.float64), indexing='ij')
    D = 5+2*torch.sin(3*xx)+yy
    g = torch.Generator().manual_seed(3)
    P = torch.cat([uv*D[..., None]/fo, (D-st)[..., None]], -1)[None]
    P = P+0.01*torch.randn(P.shape, generator=g, dtype=torch.float64)
    mk = torch.ones(1, H, W, dtype=torch.bool); mk[0, :3] = False
    foc = torch.tensor([fo], dtype=torch.float64)

    def exact(Pt):                       # own solve of MoGe's objective on the same downsampled points, Newton in float64 to convergence
        q = torch.nn.functional.interpolate(Pt.permute(0, 3, 1, 2), (64, 64), mode='nearest').permute(0, 2, 3, 1)[0]
        u = torch.nn.functional.interpolate(uv[None].permute(0, 3, 1, 2), (64, 64), mode='nearest')[0].permute(1, 2, 0)
        ml = torch.nn.functional.interpolate(mk.double()[:, None], (64, 64), mode='nearest')[0, 0] > 0
        q, u = q[ml].numpy(), u[ml].numpy(); sv = 0.0
        for _ in range(100):
            w = 1/(q[:, 2]+sv); r = fo*q[:, :2]*w[:, None]-u; dr = -fo*q[:, :2]*(w**2)[:, None]
            sv -= (r*dr).sum()/(dr*dr).sum()
        return sv
    _, s_moge = recover_focal_shift(P, mk, focal=foc); s_ex = exact(P)
    check(f'MoGe solver and the exact solve agree ({float(s_moge[0]):.5f} vs {s_ex:.5f}; true {st})', abs(float(s_moge[0])-s_ex) < 2e-3 and abs(s_ex-st) < 0.05)
    Pg = P.clone().requires_grad_(True)
    s_imp = X.implicit_shift(Pg, mk, foc, torch.tensor([s_ex], dtype=torch.float64))
    check('implicit shift keeps the solver value', abs(float(s_imp[0])-s_ex) < 1e-12)
    (gr,) = torch.autograd.grad(s_imp.sum(), Pg)
    V = torch.randn(P.shape, generator=g, dtype=torch.float64); eps = 1e-5
    fd = (exact(P+eps*V)-exact(P-eps*V))/(2*eps); an = float((gr*V).sum())
    check(f'shift gradient matches finite differences ({an:.6f} vs {fd:.6f})', abs(an-fd) <= 1e-4*max(1, abs(fd)))
    U = torch.zeros_like(P); U[..., 2] = 1
    check(f'uniform change of z: shift moves by -1 ({float((gr*U).sum()):.8f})', abs(float((gr*U).sum())+1) < 1e-8)
    print('selftest: all passed')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
