"""X35 selftest on CPU, no MoGe model and no data: arms, counts, positions (loop, skip, deltas, scalars), the planted control, the optimizer
path, the schedule, the training order, the control photos, the distance measure and the marks."""
import json
import math
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as AN  # noqa: E402
import x35 as Z  # noqa: E402
X = Z.X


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


class Blk(nn.Module):                       # the DINOv2 Block interface (eval branch of its forward)
    def __init__(s, d):
        super().__init__(); s.norm1, s.attn, s.ls1, s.norm2, s.mlp, s.ls2 = nn.LayerNorm(d), Attn(d), LS(d), nn.LayerNorm(d), Mlp(d), LS(d)

    def forward(s, x):
        x = x+s.ls1(s.attn(s.norm1(x))); return x+s.ls2(s.mlp(s.norm2(x)))


class BB(nn.Module):                        # a toy backbone: one non-block parameter and 24 blocks
    def __init__(s, d):
        super().__init__(); s.cls = nn.Parameter(torch.randn(d)); s.blocks = nn.ModuleList([Blk(d) for _ in range(24)])

    def forward(s, x):
        for b in s.blocks:
            x = b(x)
        return x


def check(name, cond):
    print(('ok  ' if cond else 'FAIL'), name); assert cond, name


def run(pos, x):
    for p in pos:
        x = p(x)
    return x


def main(argc: int, *argv: str) -> int:
    torch.manual_seed(0)
    A = Z.arms()
    # arms
    check('L-F removes the 7 lowest X32 Fisher blocks without block 0', A['L-F'] == ('loop', (1, 2, 3, 4, 5, 6, 7)))
    eff = X.feedback_seq(A['L-F'][1]); check('L-F loop: positions 1-7 all re-run block 0 (run longer than what precedes it)', eff[:8] == [0]*8 and eff[8:] == list(range(8, 24)))
    check('S-F: one delta per neighbouring kept block, 0 and 8-13', Z.targets('skip', A['S-F'][1]) == {1: 0, 2: 8, 3: 9, 4: 10, 5: 11, 6: 12, 7: 13})
    check('L-F: all 7 deltas on re-runs of block 0', Z.targets('loop', A['L-F'][1]) == {j: 0 for j in range(1, 8)})
    check('L-U and S-U: each delta on the predecessor; no tap removed', Z.targets('loop', Z.UNIFORM) == Z.targets('skip', Z.UNIFORM) == {j: j-1 for j in Z.UNIFORM} and not set(Z.UNIFORM) & set(Z.TAPS))
    check('skip targets never share a block (random removals too)', all(len(set(Z.skip_targets(Z.random7(s)).values())) == 7 for s in range(20)))
    check('L-C: 7 lowest costs, ties to the lower block', Z.lowest_cost({i: (0.0 if i in (3, 9) else float(i)) for i in range(1, 24)}) == (1, 2, 3, 4, 5, 6, 9))
    check('L-R seeds as written in RULES', [A[f'L-R{s}'][1] for s in range(3)] == [(2, 4, 5, 10, 11, 19, 23), (5, 6, 10, 11, 18, 20, 22), (1, 4, 8, 9, 13, 14, 19)])
    check('control uses the uniform positions with a loop', A['CTRL'] == ('loop', Z.UNIFORM))
    # counts with the real shapes
    P_bb, BT, P_enc, P_all = 304368640, 12598272, 308567040, 326209221
    sh = {'attn.qkv': (3072, 1024), 'attn.proj': (1024, 1024), 'mlp.fc1': (4096, 1024), 'mlp.fc2': (1024, 4096)}
    cl, cs = Z.count_formula(P_bb, BT, sh, 'loop'), Z.count_formula(P_bb, BT, sh, 'skip')
    check('counts: loop 228222990, skip 228222976', (cl, cs) == (228222990, 228222976))
    check('cut of the backbone within 25 % +- 0.5 % (25.018 %)', abs((P_bb-cl)/P_bb-0.25) <= 0.005 and abs((P_bb-cs)/P_bb-0.25) <= 0.005 and round(100*(P_bb-cl)/P_bb, 3) == 25.018)
    # toy model: positions
    d = 8; bb = BB(d).eval(); bb.requires_grad_(False); orig = list(bb.blocks); tsh = {k: tuple(X.lin(orig[0], k).weight.shape) for k in Z.MATS}
    Z.RANK = 3
    x = torch.randn(4, 5, d)
    with torch.no_grad():
        ref = bb(x)
        pos = nn.ModuleList([Z.LPos(orig[l], Z.Delta(*Z.init_factors(99, tsh)) if l % 3 == 0 else None, ab=(1.0, 1.0) if l % 5 == 0 else None) for l in range(24)])
        check('wrapper identity: zero delta and scalars 1 reproduce the plain model exactly', torch.equal(run(pos, x), ref))
        for kind in ('loop', 'skip'):
            for name in ('L-F', 'L-U', 'L-R0'):
                rem = A[name][1]
                p, ef = Z.build(kind, rem, orig, tsh, scalars={j: (0.3, -0.2) for j in rem})
                if kind == 'loop':
                    want = run([X.Pos(orig[ef[l]]) if ef[l] == l else X.Pos(orig[ef[l]], 0.3, -0.2) for l in range(24)], x)
                    check(f'{name} loop with zero deltas equals X32 loop with the same scalars', torch.allclose(run(p, x), want, atol=1e-6))
                else:
                    want = run([orig[l] for l in range(24) if l not in rem], x)
                    check(f'{name} skip with zero deltas equals the kept blocks in order', torch.allclose(run(p, x), want, atol=1e-6))
                cnt = Z.count_params(bb, p); base_cnt = Z.count_params(bb, nn.ModuleList(orig))
                per = sum(m+n for (m, n) in tsh.values())
                check(f'{name} {kind}: count from modules = formula', cnt == base_cnt-7*X.block_total(orig[0])+7*3*per+(14 if kind == 'loop' else 0))
        # matched init, placement, stacking (general)
        pl, _ = Z.build('loop', Z.LOWEST7, orig, tsh, scalars={j: (1., 1.) for j in Z.LOWEST7})
        ps, _ = Z.build('skip', Z.LOWEST7, orig, tsh)
        check('S-F deltas sit on blocks 0, 8-13 with the L-F inits of positions 1-7',
              all(torch.equal(ps[k].delta.A['attn_qkv'], pl[j].delta.A['attn_qkv']) and ps[k].blk is orig[k] for j, k in Z.targets('skip', Z.LOWEST7).items())
              and sum(q.delta is not None for q in ps) == 7 and all(ps[j].skip for j in Z.LOWEST7))
        f1, f2 = Z.init_factors(1, tsh), Z.init_factors(2, tsh)
        f1[1]['mlp.fc1'].normal_(); f2[1]['mlp.fc1'].normal_()
        st = Z.Delta(*Z.stack([f1, f2]))
        check('stacked delta = sum of the deltas', torch.allclose(st.weights(orig[0])['mlp.fc1']-X.lin(orig[0], 'mlp.fc1').weight,
                                                                  f1[1]['mlp.fc1']@f1[0]['mlp.fc1']+f2[1]['mlp.fc1']@f2[0]['mlp.fc1'], atol=1e-5))
        check('scalars only at looped positions; none in skip arms', sum(q.ab is not None for q in pl) == 7 and all(q.ab is None for q in ps))
        # removal-cost replay: replayed prefix + skip = recomputed with skip
        outs = []
        hk = [orig[l].register_forward_hook(lambda mod, a, o: outs.append(o)) for l in range(24)]
        run(orig, x)
        for h in hk:
            h.remove()
        rp = run([Z.Replay(outs[l]) for l in range(12)] + [Z.LPos(skip=True)] + orig[13:], x)
        check('replayed prefix with block 12 skipped = recomputing it', torch.equal(rp, run(orig[:12]+orig[13:], x)))
        # planted control: exactly representable
        plant, fac = Z.planted_blocks(orig, Z.UNIFORM)
        pr, _ = Z.build('loop', Z.UNIFORM, orig, tsh, scalars={j: (1., 1.) for j in Z.UNIFORM}, factors=fac)
        t_plant = run(plant, x)
        check('planted model = loop + exact rank-r delta + scalars 1', torch.allclose(run(pr, x), t_plant, atol=1e-6))
        check('planted blocks: only the planted positions change; their predecessors are untouched', all(plant[l] is orig[l] for l in range(24) if l not in Z.UNIFORM))
        D = X.lin(orig[6], 'attn.qkv').weight-X.lin(orig[5], 'attn.qkv').weight
        check('planted difference has rank 3', int(torch.linalg.matrix_rank(fac[6][1]['attn.qkv']@fac[6][0]['attn.qkv'])) == 3 and torch.linalg.matrix_rank(D) > 3)
    # optimizer path on the toy control: distillation from zero deltas must close most of the planted gap
    Z.LR_DELTA, Z.LR_SCALAR = 1e-2, 1e-2                  # toy scale only; the run uses RULES' values
    p, _ = Z.build('loop', Z.UNIFORM, orig, tsh, scalars={j: (1., 1.) for j in Z.UNIFORM})
    opt, base, dp, sp = Z.make_opt(p); snap = [q.detach().clone() for q in bb.parameters()]
    check('trainable: 7 deltas x 8 factors and 7 scalar pairs', len(dp) == 56 and len(sp) == 7)
    xs = torch.randn(64, 5, d)
    with torch.no_grad():
        tgt = run(plant, xs); d0 = float(((run(p, xs)-tgt)**2).mean())
    steps = 400
    for t in range(steps):
        Z.set_lr(opt, base, t, steps); i = torch.randint(0, 64, (8,))
        loss = ((run(p, xs[i])-tgt[i])**2).mean(); opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(dp+sp, Z.CLIP); opt.step()
    with torch.no_grad():
        d1 = float(((run(p, xs)-tgt)**2).mean())
    check(f'toy control: distillation closes the planted gap ({d1/d0:.3f} of the start)', d1 < 0.2*d0)
    check('base weights unchanged by distillation', all(torch.equal(a, b) for a, b in zip(snap, bb.parameters())))
    # the same for a skip arm: its deltas on kept blocks must learn (toy teacher = the full toy model)
    p, _ = Z.build('skip', Z.UNIFORM, orig, tsh); opt, base, dp, sp = Z.make_opt(p)
    with torch.no_grad():
        tgt = run(orig, xs); d0 = float(((run(p, xs)-tgt)**2).mean())
    for t in range(steps):
        Z.set_lr(opt, base, t, steps); i = torch.randint(0, 64, (8,))
        loss = ((run(p, xs[i])-tgt[i])**2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        d1 = float(((run(p, xs)-tgt)**2).mean())
    check(f'toy skip arm: distillation lowers its gap ({d1/d0:.3f} of the start); its deltas moved', d1 < 0.8*d0 and all(v > 0 for v in Z.delta_norms(p).values()) and len(sp) == 0)
    # soft log
    dd = torch.tensor([-1.0, 0.0, 0.05, 0.1, 0.2, 5.0], requires_grad=True); sl = Z.soft_log(dd); sl.sum().backward()
    check('soft log: ln above 0.1 m, finite tangent below, gradient everywhere', torch.allclose(sl[3:], torch.log(dd[3:].detach())) and bool(torch.isfinite(sl).all())
          and abs(float(sl[2].detach())-(math.log(0.1)-0.5)) < 1e-6 and bool((dd.grad > 0).all()) and abs(float(dd.grad[0])-10) < 1e-6)
    # schedule and order
    check('lr: warmup to 1 at step 49, cosine to ~0 at the end', abs(Z.lr_factor(0, 1000)-0.02) < 1e-12 and Z.lr_factor(49, 1000) == 1.0
          and Z.lr_factor(999, 1000) < 1e-4 and all(Z.lr_factor(t, 1000) >= Z.lr_factor(t+1, 1000) for t in range(49, 999)))
    o = Z.train_order(165, 700)
    check('training order: deterministic, each epoch covers the 330 items once', o == Z.train_order(165, 700) and len(o) == 700 and len(set(o[:330])) == 330 and len(set(o[330:660])) == 330)
    S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sample.json')))
    ci_ = Z.ctrl_ids([dict(ph) for ph in S['held_out']])
    check('control photos: 63, three per held-out drive', len(ci_) == 63 and len({i.split('/')[0] for i in ci_}) == 21)
    gt = np.full((4, 4), 10.0); va = np.ones((4, 4), bool); va[0, 0] = False
    check('distance: 0 for identical; ln 2 for a factor 2; bad values counted as 1e-3 m',
          Z.log_disc(gt.copy(), Z.gt_valid_vals(gt, gt, va), gt, va) == 0 and abs(Z.log_disc(2*gt, Z.gt_valid_vals(gt, gt, va), gt, va)-math.log(2)) < 1e-12
          and Z.log_disc(np.where(va, -1.0, 10.0), Z.gt_valid_vals(gt, gt, va), gt, va) > 9)
    rbad = gt.copy(); rbad[1, 1] = -5.0; rbad[2, 2] = np.nan
    check("distance: the reference's bad pixels are left out", Z.log_disc(gt.copy(), Z.gt_valid_vals(rbad, gt, va), gt, va) == 0)
    # marks
    rng = np.random.default_rng(1)
    held = S['held_out']; ctrl = set(ci_)

    def recs(after, before=None, ctrl_after=0.02, skip=(), ctrl_k=(0.2, 0.2, 0.2)):
        out = []
        base = {h['id']: rng.normal(0, 0.003) for h in held}
        for h in held:
            out.append(dict(arm='full', stage='ref', id=h['id'], place=h['place'], K_absrel=0.10+base[h['id']], U_absrel=0.12, K_e=0.01, U_e=0.02, K_n=100, K_bad=0, U_n=100, U_bad=0))
        for a in Z.VERDICT_ARMS+('S-U',):
            for st, v in (('before', (before or {}).get(a, 0.30)), ('after', after.get(a, 0.15))):
                if (a, st) in skip:
                    continue
                for h in held:
                    out.append(dict(arm=a, stage=st, id=h['id'], place=h['place'], K_absrel=v+base[h['id']]+rng.normal(0, 0.002), U_absrel=v, K_e=0.01, U_e=0.02,
                                    K_n=100, K_bad=0, U_n=100, U_bad=0, d_ref=0.1))
        for (st, dv), kv in zip((('teacher', None), ('before', 0.10), ('after', ctrl_after)), ctrl_k):
            for h in held:
                if h['id'] in ctrl:
                    r = dict(arm='CTRL', stage=st, id=h['id'], place=h['place'], K_absrel=kv+rng.normal(0, 0.002), U_absrel=0.2, K_e=0, U_e=0, K_n=100, K_bad=0, U_n=100, U_bad=0)
                    if dv is not None:
                        r['d_ref'] = dv+rng.normal(0, 0.001)
                    out.append(r)
        return out

    def mark(rows, cut=False):
        with tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False) as f:
            for r in rows:
                f.write(json.dumps(r)+'\n')
            if cut:
                f.write('{"arm": "S-U", "sta')
        R0, sk = AN.load(f.name); os.unlink(f.name)
        full = R0[('full', 'ref')]; ids = sorted(full)
        R = {k: v for k, v in R0.items() if k[0] == 'CTRL' or sorted(v) == ids}
        return AN.marks(R, ids, [full[i]['place'] for i in ids], AN.PRIMARY, AN.control(R)), sk

    good = {'L-F': 0.11, 'S-F': 0.14, 'L-U': 0.14, 'L-R0': 0.15, 'L-R1': 0.15, 'L-R2': 0.15}
    check('mark PASS: L-F beats S-F, the random seeds and L-U by > 10 %', mark(recs(good))[0]['verdict'] == 'PASS')
    check('mark KILL (K1): L-F = S-F', mark(recs(dict(good, **{'S-F': 0.11})))[0]['verdict'] == 'KILL')
    check('mark KILL (K1): L-F worse than S-F', mark(recs(dict(good, **{'S-F': 0.09})))[0]['verdict'] == 'KILL')
    check('mark KILL (K2): L-F = random', mark(recs(dict(good, **{'L-R0': 0.11, 'L-R1': 0.11, 'L-R2': 0.11})))[0]['verdict'] == 'KILL')
    check('mark NEITHER: beats S-F and random but not L-U by 10 %', mark(recs(dict(good, **{'L-U': 0.118})))[0]['verdict'] == 'NEITHER')
    check('mark CONTROL FAILED: planted gap not halved', mark(recs(good, ctrl_after=0.07))[0]['verdict'] == 'CONTROL FAILED')
    check("mark CONTROL FAILED: distance halved but M' error not recovered", mark(recs(good, ctrl_k=(0.2, 0.4, 0.35)))[0]['verdict'] == 'CONTROL FAILED')
    check("control passes when M' error is recovered", mark(recs(good, ctrl_k=(0.2, 0.4, 0.21)))[0]['verdict'] == 'PASS')
    check("control: M' worse than the start and the student stays below it does not count as recovery",
          mark(recs(good, ctrl_k=(0.4, 0.2, 0.2)))[0]['verdict'] == 'CONTROL FAILED')
    check('mark UNINFORMATIVE: L-F and S-F both wrecked', mark(recs(dict(good, **{'L-F': 0.35, 'S-F': 0.40})))[0]['verdict'] == 'UNINFORMATIVE')
    m, sk = mark(recs(good, skip={('S-U', 'after')}), cut=True)
    check('cut-off run: 1 line skipped, S-U incomplete does not block the mark', sk == 1 and m['verdict'] == 'PASS' and 'L-U_minus_S-U' not in m['extra'])
    r = m['description']['L-F|after']
    check('description: recovery = (before - after)/(before - full)', abs(r['recovery']-(0.30-0.11)/(0.30-0.10)) < 0.02)
    with tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False) as f:
        for row in recs(good, skip={('L-R2', 'after')}):
            f.write(json.dumps(row)+'\n')
    rc = AN.main(2, 'analyze.py', f.name); os.unlink(f.name)
    check('NOT DECIDED when a verdict-bearing arm is missing', rc == 2)
    with tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False) as f:
        for row in recs(good):
            f.write(json.dumps(row)+'\n')
    def plan_rc(skip_sf, done):
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as g:
            json.dump(dict(arms_done=list(done), arms={a: dict(train=dict(steps=1300, skipped=skip_sf if a == 'S-F' else 0, nonfinite=0)) for a in done}), g)
        rc = AN.main(4, 'analyze.py', f.name, '--plan', g.name); os.unlink(g.name); return rc
    allarms = Z.VERDICT_ARMS+('CTRL',)
    check('plan.json: complete and few skips gives a mark', plan_rc(26, allarms) == 0)
    check('NOT DECIDED when a verdict arm skipped more than 2 % of its steps', plan_rc(27, allarms) == 2)
    check('NOT DECIDED when a verdict arm is not in arms_done', plan_rc(0, allarms[:-2]+('CTRL',)) == 2)
    os.unlink(f.name)
    print('all checks passed')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
