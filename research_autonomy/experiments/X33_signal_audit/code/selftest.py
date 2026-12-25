"""X33 selftest on CPU, no MoGe weights and no data: arm construction on a toy 24-block stack, gradient statistics, block influence,
fine-tuning delta, planted control, photo order, X32's shift gradient, and the verdict logic end to end on made-up files."""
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
import x33 as X  # noqa: E402

FAILS = []


def check(name, cond):
    print(('ok   ' if cond else 'FAIL ')+name, flush=True)
    if not cond:
        FAILS.append(name)


class LS(nn.Module):
    def __init__(s, d):
        super().__init__(); s.gamma = nn.Parameter(torch.rand(d, dtype=torch.float64)+.5)

    def forward(s, x):
        return x*s.gamma


class Attn(nn.Module):
    def __init__(s, d):
        super().__init__(); s.qkv = nn.Linear(d, 3*d).double(); s.proj = nn.Linear(d, d).double()

    def forward(s, x):
        q, k, v = s.qkv(x).chunk(3, -1); a = torch.softmax(q@k.transpose(1, 2)/q.shape[-1]**.5, -1); return s.proj(a@v)


class Mlp(nn.Module):
    def __init__(s, d):
        super().__init__(); s.fc1 = nn.Linear(d, 4*d).double(); s.fc2 = nn.Linear(4*d, d).double()

    def forward(s, x):
        return s.fc2(torch.nn.functional.gelu(s.fc1(x)))


class Blk(nn.Module):
    def __init__(s, d):
        super().__init__(); s.norm1 = nn.LayerNorm(d).double(); s.attn = Attn(d); s.ls1 = LS(d); s.norm2 = nn.LayerNorm(d).double(); s.mlp = Mlp(d); s.ls2 = LS(d)

    def forward(s, x):
        x = x+s.ls1(s.attn(s.norm1(x)))
        return x+s.ls2(s.mlp(s.norm2(x)))


class BB(nn.Module):
    def __init__(s, d):
        super().__init__(); s.blocks = nn.ModuleList([Blk(d) for _ in range(X.N_BLOCKS)])

    def forward(s, x):
        outs = []
        for i, b in enumerate(s.blocks):
            x = b(x)
            if i in X.TAPS:
                outs.append(x)
        return torch.cat(outs, -1)


def synth_run(d, seed, mode):
    """Made-up job output with the real phase layout. mode: 'pass' (random costs, (a) tracks them), 'depth' (costs fall with the block
    index, (a) tracks them), 'none' (no signal tracks the costs), 'noise' (the two halves of the photos disagree)."""
    rng = np.random.default_rng(seed); os.makedirs(d, exist_ok=True); nb = X.N_BLOCKS
    c = (0.01*(nb-np.arange(nb))/nb+1e-4*rng.random(nb)) if mode == 'depth' else rng.exponential(1, nb)*0.01
    v, u = rng.random(nb)*0.01, rng.random(nb)
    recs, sigs = [], {}
    for phase, n, nplace, dom, kinds in (('cal', 64, 7, 'KITTI', ('skip',)), ('nyu', 64, 64, 'NYUv2', ('skip',)), ('cal_svd', 64, 7, 'KITTI', ('svd',)),
                                         ('nyu_svd', 64, 64, 'NYUv2', ('svd',)), ('held', 40, 21, 'KITTI', ('skip', 'svd'))):
        key = phase.split('_')[0]
        ids = [f'{key}/{i:03d}' for i in range(n)]; places = [f'{key}_p{i % nplace}' for i in range(n)]
        for i, pid in enumerate(ids):
            base = 0.1+0.01*rng.random()
            recs.append(dict(phase=phase, domain=dom, arm='full', id=pid, place=places[i], U_absrel=base*1.2, U_e=0.05, U_n=100, U_bad=0, U_absrel_med=base,
                             K_absrel=base, K_e=0.02, K_n=100, K_bad=0, K_absrel_med=base))
            for kind in kinds:
                for b in range(nb):
                    if mode == 'noise':
                        cb = v[b] if i % 2 == 0 else 0.02-v[b]+0.001*u[b]
                    else:
                        cb = c[b]*(0.5 if kind == 'svd' else 1)*(1+0.1*rng.standard_normal())
                    r = dict(phase=phase, domain=dom, arm=f'{kind}{b}', id=pid, place=places[i])
                    if phase == 'cal_svd' and i == 5 and b == 3:
                        r['error'] = 'ValueError: made-up failure'
                    else:
                        r.update(U_absrel=base*1.2+cb, U_e=0.05+cb, U_n=100, U_bad=1, U_absrel_med=base+cb, K_absrel=base+cb, K_e=0.02+cb, K_n=100, K_bad=0,
                                 K_absrel_med=base+cb)
                    recs.append(r)
        if phase in ('cal', 'nyu'):
            g2 = (c[None, :, None] if mode in ('pass', 'depth') else rng.random((1, nb, 1)))*(1+0.05*rng.standard_normal((n, nb, 4)))
            rnd = lambda: rng.standard_normal((1, nb, 4)).repeat(n, 0)+0.01*rng.standard_normal((n, nb, 4))
            sigs[phase] = dict(ids=ids, places=places, done=n, numel=[3, 1, 4, 4], mats=list(X.MATS), loss=[0.1]*n, n_valid=[100]*n,
                               gate=rng.standard_normal((n, nb, 2)).tolist(), g2=g2.tolist(), g2w2=np.abs(rnd()).tolist(),
                               gw=rnd().tolist(), g2dw2=np.abs(rnd()).tolist(), gdw=rnd().tolist(),
                               bi=(rng.random((1, nb)).repeat(n, 0)+0.01*rng.random((n, nb))).tolist(), bi_ids=ids)
        else:
            sigs[phase] = dict(bi=rng.random((n, nb)).tolist(), bi_ids=ids)
    order = rng.permutation(len(recs))                # file order must not matter
    with open(os.path.join(d, 'records.jsonl'), 'w') as f:
        for k in order:
            f.write(json.dumps(recs[k])+'\n')
    for ph, s in sigs.items():
        json.dump(s, open(os.path.join(d, f'signals_{ph}.json'), 'w'))
    json.dump(dict(ok=True, delta=rng.random(nb).tolist()), open(os.path.join(d, 'dino.json'), 'w'))
    ids, cost = X.job_costs(os.path.join(d, 'records.jsonl'), 'cal', 'skip'); res = {}
    for name, target in (('planted', X.PLANT_TARGET), ('planted_04', X.PLANT_LOW)):
        s_, k, r = X.planted(cost, target); res[name] = dict(signal=s_.tolist(), seed_k=k, rho_job=r, target=target, tol=X.PLANT_TOL)
    json.dump(res, open(os.path.join(d, 'planted.json'), 'w'))
    json.dump(dict(phases={}), open(os.path.join(d, 'status.json'), 'w'))
    return c


class ToyEnc(nn.Module):
    def __init__(s, d):
        super().__init__(); s.backbone = BB(d); s.intermediate_layers = list(X.TAPS); s.proj = nn.Linear(3, d).double()
        s.cls = nn.Parameter(torch.randn(1, 1, d, dtype=torch.float64))


class ToyMoGe(nn.Module):
    """Stands in for MoGe-2: DINOv2-like block loop with taps, points/mask/metric_scale out, and an infer() that calls self.forward."""
    def __init__(s, d=8):
        super().__init__(); s.encoder = ToyEnc(d); s.head = nn.Linear(d, 1).double(); s.sh = nn.Linear(d, 1).double()

    def forward(s, image, num_tokens):
        from moge.utils.geometry_torch import normalized_view_plane_uv
        t = torch.nn.functional.avg_pool2d(image.double(), 4).flatten(2).transpose(1, 2)
        t = torch.cat([s.encoder.cls.expand(t.shape[0], -1, -1), s.encoder.proj(t)], 1); outs = []
        for i, b in enumerate(s.encoder.backbone.blocks):
            t = b(t)
            if i in s.encoder.intermediate_layers:
                outs.append(t)
        f = sum(outs)
        z = torch.nn.functional.interpolate(2+torch.sigmoid(s.head(f[:, 1:])).reshape(-1, 1, 4, 4), scale_factor=4, mode='nearest')[:, 0]
        uv = normalized_view_plane_uv(16, 16, dtype=torch.float64)
        pts = torch.cat([uv[None]*z[..., None], (z-0.5)[..., None]], -1)
        return dict(points=pts.float(), mask=torch.ones_like(z).float(), metric_scale=torch.exp(0.1*torch.tanh(s.sh(f[:, 0])))[:, 0].float())

    def infer(s, image, num_tokens=None, fov_x=None, apply_mask=True, use_fp16=True):
        from moge.utils.geometry_torch import recover_focal_shift
        out = s.forward(image[None], num_tokens=num_tokens)
        pts, mask, ms = out['points'], out['mask'] > 0.5, out['metric_scale']
        ar = pts.shape[2]/pts.shape[1]
        if fov_x is None:
            _, shift = recover_focal_shift(pts, mask)
        else:
            _, shift = recover_focal_shift(pts, mask, focal=torch.tensor([ar/(1+ar**2)**0.5/math.tan(math.radians(fov_x)/2)], dtype=pts.dtype))
        return dict(depth=((pts[..., 2]+shift[:, None, None])*ms[:, None, None])[0])


class StopAfter(X.Clock):
    def __init__(s, n, log):
        super().__init__(0.0, 1e12, log); s.n = n

    def ok(s, what, last):
        s.n -= 1
        if s.n < 0 and s.stopped is None:
            s.stopped = what
        return s.stopped is None


def toy_photos(key, n, seed):
    g = torch.Generator().manual_seed(seed)
    return [dict(set='toy', id=f'{key}/{i}', place=f'{key}_p{i % 2}', image=torch.rand(3, 16, 16, generator=g), fov=60.0,
                 depth=(2.5+torch.rand(16, 16, generator=g)).numpy(), valid=np.ones((16, 16), bool)) for i in range(n)]


def main(argc: int, *argv: str) -> int:
    import types
    sys.modules.setdefault('cv2', types.ModuleType('cv2'))
    root = os.path.dirname(os.path.abspath(__file__))
    while not os.path.isdir(os.path.join(root, 'research_reset')):
        root = os.path.dirname(root)
    sys.path[:0] = [f'{root}/research_reset/third_party/moge_pinned', f'{root}/research_reset/third_party/utils3d_moge_pinned']
    torch.manual_seed(0)
    # metrics [X32]
    g = np.full((3, 5), 2.0); v = np.ones((3, 5), bool)
    m0 = X.metrics(g.copy(), g, v); check('metrics: exact prediction', m0['absrel'] == 0 and m0['e'] == 0 and m0['n'] == 15 and m0['bad'] == 0)
    p = g*1.1; p[0, 0] = np.nan; p[0, 1] = -1
    m1 = X.metrics(p, g, v); check('metrics: bad values kept as 1e-3 m and counted', m1['bad'] == 2 and abs(m1['absrel']-(13*.1+2*(1-5e-4))/15) < 1e-9)

    # G2 arithmetic for ViT-L/14
    shapes = {'attn.qkv': (3072, 1024), 'attn.proj': (1024, 1024), 'mlp.fc1': (4096, 1024), 'mlp.fc2': (1024, 4096)}
    BT = 12582912+3072+1024+4096+1024+4*1024+2*1024; rem = X.removed_params(shapes, X.RANKS)
    check(f'SVD arm removes {100*rem/BT:.4f}% of a ViT-L block (within [25.00, 25.10])', rem == 3149824 and 0.25 <= rem/BT <= 0.251)

    # arms on a toy 24-block stack
    d = 8; bb = BB(d).eval(); orig = list(bb.blocks); x0 = torch.randn(2, 5, d, dtype=torch.float64)
    for p_ in bb.parameters():
        p_.requires_grad_(False)
    w_before = [t.clone() for t in bb.parameters()]
    ranks = {'attn.qkv': 3, 'attn.proj': 2, 'mlp.fc1': 4, 'mlp.fc2': 4}
    lowrank = [X.make_lowrank(b, ranks) for b in orig]
    cache = X.Cache(); hs = X.capture(orig, cache)
    with torch.no_grad():
        ref = bb(x0)
    for h in hs:
        h.remove()
    check('capture: block 0 input and 24 outputs', torch.equal(cache.inp0, x0) and all(t is not None for t in cache.out))
    ok = True
    with torch.no_grad():
        for i in (0, 1, 12, 23):
            bb.blocks = nn.ModuleList([X.Replay(cache, l) for l in range(i)]+orig[i:]); ok &= torch.equal(bb(x0), ref); bb.blocks = nn.ModuleList(orig)
    check('replay of positions < i reproduces the full output exactly', ok)
    ok_s = ok_v = True
    with torch.no_grad():
        for i in (0, 5, 17, 23):
            bb.blocks = nn.ModuleList(X.arm_blocks(orig, cache, 'skip', i, lowrank)); a = bb(x0)
            bb.blocks = nn.ModuleList(orig[:i]+[X.Skip()]+orig[i+1:]); b_ = bb(x0); ok_s &= torch.equal(a, b_)
            bb.blocks = nn.ModuleList(X.arm_blocks(orig, cache, 'svd', i, lowrank)); a = bb(x0)
            bb.blocks = nn.ModuleList(orig[:i]+[lowrank[i]]+orig[i+1:]); b_ = bb(x0); ok_v &= torch.equal(a, b_) and not torch.equal(a, ref)
            bb.blocks = nn.ModuleList(orig)
    check('skip arm with replay equals the skip arm run in full', ok_s)
    check('SVD arm with replay equals the SVD arm run in full, and differs from full', ok_v)
    check('replay modules hold no parameters', sum(p_.numel() for p_ in X.Replay(cache, 0).parameters()) == 0)
    W = orig[3].attn.qkv.weight; U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
    Wr = lowrank[3].attn.qkv.weight; s_r = torch.linalg.svdvals(Wr)
    check('SVD copy: truncated factors, requested rank, original untouched',
          torch.allclose(Wr, ((U[:, :3]*S[:3])@Vh[:3]).double()) and float(s_r[3:].max()) < 1e-5*float(s_r[0])
          and all(torch.equal(a, b_) for a, b_ in zip(bb.parameters(), w_before)))
    check('SVD copy: biases, norms and LayerScales unchanged', torch.equal(lowrank[3].attn.qkv.bias, orig[3].attn.qkv.bias) and torch.equal(lowrank[3].ls2.gamma, orig[3].ls2.gamma))

    # gradient statistics and block influence
    gg, ww, dd = torch.randn(6, 4), torch.randn(6, 4), torch.randn(6, 4)
    st = X.grad_stats(gg, ww, dd); G, Wn, Dn = gg.double().numpy(), ww.double().numpy(), dd.double().numpy()
    check('grad_stats: Fisher, OBD, g.w, SVD-OBD, g.dw', abs(st['g2']-(G**2).mean()) < 1e-12 and abs(st['g2w2']-(G**2*Wn**2).sum()) < 1e-12
          and abs(st['gw']-(G*Wn).sum()) < 1e-12 and abs(st['g2dw2']-(G**2*Dn**2).sum()) < 1e-12 and abs(st['gdw']-(G*Dn).sum()) < 1e-12)
    a, b_ = torch.randn(2, 5, 7), torch.randn(2, 5, 7); A, Bn = a.double().numpy(), b_.double().numpy()
    man = 1-np.mean((A*Bn).sum(-1)/np.linalg.norm(A, axis=-1)/np.linalg.norm(Bn, axis=-1))
    check('block influence: 1 - mean token cosine; 0 for identical', abs(X.block_influence(a, b_)-man) < 1e-12 and abs(X.block_influence(a, a)) < 1e-12)
    w1 = [torch.ones(2, 2), torch.ones(3)]; w2 = [2*torch.ones(2, 2), 2*torch.ones(3)]
    r, cs = X.rel_delta(w2, w1); r0, cs0 = X.rel_delta(w1, w1)
    check('fine-tuning delta: ||Wm - Wd|| / ||Wd||, cosines', abs(r-1) < 1e-12 and r0 == 0 and all(abs(c-1) < 1e-12 for c in cs+cs0))

    # planted control and photo order
    cost = np.random.default_rng(1).exponential(1, 24)
    s1, k1, r1 = X.planted(cost); s2, k2, r2 = X.planted(cost)
    check(f'planted: realised Spearman {r1:.3f} within 0.02 of 0.70, deterministic', abs(r1-.7) <= .02 and k1 == k2 and np.array_equal(s1, s2)
          and abs(AN.spearman(s1, cost)-r1) < 1e-12)
    items = [dict(place=p, i=i) for i, p in enumerate('aaabbc')]
    check('interleave: round-robin over places', [it['i'] for it in X.interleave(items)] == [0, 3, 5, 1, 4, 2])

    # analysis statistics
    def T(rho, lo, hi, pp, beats, lob=None):
        return dict(measured=True, rho=rho, lo=lo, hi=hi, lo_bonf=lo-.1 if lob is None else lob, p_perm=pp, minus_index=dict(beats=beats))
    t = dict(a_fisher=T(.7, .35, .9, .001, True), b_obd=T(.5, .1, .8, .01, False), c_delta=T(.1, -.3, .5, .3, False), d_influence=T(.2, -.2, .6, .2, False))
    check('judge: PASS needs rho >= .6, lo > .3, p < .05 and a lead over (f); Bonferroni label', AN.judge(t, AN.VERDICT)[:2] == ('PASS (95 %), not robust to testing four signals', ['a_fisher']))
    t['a_fisher']['lo_bonf'] = .31; check('judge: PASS robust at 98.75 %', AN.judge(t, AN.VERDICT)[0] == 'PASS')
    t['a_fisher']['minus_index']['beats'] = False; check('judge: brief bar met but no lead over (f) -> DEPTH ONLY', AN.judge(t, AN.VERDICT) == ('DEPTH ONLY', [], ['a_fisher']))
    t['a_fisher']['lo'] = .25; check('judge: lo <= .3 is not a pass; an interval excluding 0 is not a kill', AN.judge(t, AN.VERDICT)[0] == 'NEITHER')
    for k in t:
        t[k].update(lo=-.1, hi=.5)
    check('judge: every interval includes 0 -> KILL', AN.judge(t, AN.VERDICT)[0] == 'KILL')
    t['c_delta'] = dict(measured=False); check('judge: an unmeasured signal is left out', AN.judge(t, AN.VERDICT)[0] == 'KILL')
    t['b_obd'].update(rho=-.7, lo=-.85, hi=-.45); check('judge: a strongly negative signal blocks the kill but cannot pass', AN.judge(t, AN.VERDICT)[0] == 'NEITHER')
    check('domain classes', AN.domain_class(.85, .65, .95, .9, .9) == 'MODEL' and AN.domain_class(.3, .0, .55, .9, .9) == 'DOMAIN'
          and AN.domain_class(.3, .0, .55, .7, .9) == 'UNRESOLVED' and AN.domain_class(.7, .5, .9, .9, .9) == 'UNRESOLVED')
    check('partial Spearman: undefined (nan, no crash) for a signal monotone in depth', math.isnan(AN.partial(.5, 1.0, .3)) and abs(AN.partial(.5, 0., 0.)-.5) < 1e-12)
    rng = np.random.default_rng(2); Wt = AN.cluster_weights(['p1', 'p1', 'p2', 'p3'], rng, b=5)
    check('cluster weights: photos of one place share a weight; 3 places drawn', np.all(Wt[:, 0] == Wt[:, 1]) and np.all(Wt[:, [0, 2, 3]].sum(1) == 3))
    gx = rng.random(24); check('permutation p: perfect ranking gives the minimum p; nan signal gives nan', AN.perm_p(gx, gx, rng, 2000) == 1/2001
                               and math.isnan(AN.perm_p(gx, np.full(24, np.nan), rng, 10)))

    # coverage of the two-level interval at a known population Spearman of 0.70 (bivariate normal blocks, noisy photos)
    rp = 2*math.sin(math.pi*.7/6); cover = 0; nsim = 80
    for k in range(nsim):
        r_ = np.random.default_rng([9, k]); z = r_.multivariate_normal([0, 0], [[1, rp], [rp, 1]], 24)
        D = z[:, 0][None]+0.5*r_.standard_normal((40, 24)); Pp = z[:, 1][None]+0.5*r_.standard_normal((40, 24))
        Wk = AN.cluster_weights([f'q{i % 8}' for i in range(40)], r_, b=1500); bi = r_.integers(24, size=(1500, 24))
        lo, hi = AN.interval(AN.row_spearman(AN.gather(AN.wmean(Wk, D), bi), AN.gather(AN.wmean(Wk, Pp), bi)))
        cover += lo <= .7 <= hi
    check(f'interval coverage at population rho .70: {cover}/{nsim} (needs 0.85-1.00)', .85 <= cover/nsim <= 1.0)

    # end to end on made-up files with the real phase layout
    with tempfile.TemporaryDirectory() as td:
        synth_run(os.path.join(td, 'r1'), 11, 'pass')
        o = AN.analyze(os.path.join(td, 'r1'))
        tr = o['tables']['cal_skip_K_absrel']
        check(f"made-up, (a) tracks random costs: {o['verdict_removal']['verdict']} {o['verdict_removal']['passing']}",
              o['verdict_removal']['verdict'] == 'PASS' and o['verdict_removal']['passing'] == ['a_fisher'] and tr['a_fisher']['rho'] > .9)
        check(f"made-up: planted recovered ({o['checks']['planted']['rho']:.4f} vs job {o['checks']['planted']['rho_job']:.4f}); "
              f"planted .40 at {o['checks']['planted_04']['rho']:.3f}", o['checks']['planted']['recovered'] and abs(o['checks']['planted_04']['rho']-.4) <= .02)
        check(f"made-up: same costs indoors -> domain {o['domain']['skip']['outcome']} rho {o['domain']['skip']['rho']:.3f}", o['domain']['skip']['outcome'] == 'MODEL')
        check(f"made-up: held-out check on {o['held_out_check']['skip']['n']} photos / {o['held_out_check']['skip']['drives']} drives, both kinds",
              o['held_out_check']['skip']['n'] == 40 and o['held_out_check']['svd']['n'] == 40 and o['held_out_check']['skip']['drives'] == 21)
        check(f"made-up: failed arm counted, takes the phase's worst value ({o['failures'].get('cal_svd')})", o['failures'].get('cal_svd') == {'svd3': 1}
              and o['verdict_svd']['verdict'] == 'PASS')
        check('made-up: prediction fields present', all(k in o for k in ('prediction_P1_obd_beats_fisher', 'prediction_P2_influence_best',
                                                                         'prediction_P3_delta_negative', 'prediction_P4_domain_model')))
        os.remove(os.path.join(td, 'r1', 'planted.json'))
        check(f"made-up: no planted file -> {AN.analyze(os.path.join(td, 'r1'))['verdict_removal']['verdict']}",
              AN.analyze(os.path.join(td, 'r1'))['verdict_removal']['verdict'] == 'NOT DECIDED')
        synth_run(os.path.join(td, 'r2'), 12, 'depth'); o2 = AN.analyze(os.path.join(td, 'r2'))
        check(f"made-up, costs fall with the index and (a) tracks them: {o2['verdict_removal']['verdict']} {o2['verdict_removal']['meets_brief_bar_but_not_index']}",
              o2['verdict_removal']['verdict'] == 'DEPTH ONLY' and 'a_fisher' in o2['verdict_removal']['meets_brief_bar_but_not_index'])
        synth_run(os.path.join(td, 'r3'), 13, 'noise'); o3 = AN.analyze(os.path.join(td, 'r3'))
        check(f"made-up, halves disagree: {o3['verdict_removal']['verdict']} (Spearman-Brown {o3['verdict_removal']['spearman_brown']})",
              o3['verdict_removal']['verdict'] == 'UNINFORMATIVE')
        synth_run(os.path.join(td, 'r4'), 14, 'none'); o4 = AN.analyze(os.path.join(td, 'r4'))
        t4 = o4['tables']['cal_skip_K_absrel']
        check(f"made-up, no signal tracks the costs: {o4['verdict_removal']['verdict']} "
              + ' '.join(f"{k}[{t4[k]['lo']:+.2f},{t4[k]['hi']:+.2f}]" for k in AN.VERDICT), o4['verdict_removal']['verdict'] == 'KILL')
        sig = json.load(open(os.path.join(td, 'r1', 'signals_cal.json'))); fake = os.path.join(td, 'x32.json')
        json.dump(dict(per_photo_block_mat=sig['g2']), open(fake, 'w')); xc = AN.x32_check(sig, fake)
        json.dump(dict(per_photo_block_mat=(np.asarray(sig['g2'])[:, ::-1]).tolist()), open(fake, 'w')); xc2 = AN.x32_check(sig, fake)
        check('X32 Fisher cross-check: identical passes, reversed fails', xc['ok'] and not xc2['ok'])

    # integration: the job's own passes on a toy MoGe stand-in (grad_pass, gt_pass, run_phases, Once, Clock, failure handling)
    with tempfile.TemporaryDirectory() as td:
        torch.manual_seed(5); m = ToyMoGe(); m.eval()
        for p_ in m.parameters():
            p_.requires_grad_(False)
        orig = list(m.encoder.backbone.blocks); lowrank = [X.make_lowrank(b, ranks) for b in orig]
        once = X.Once(m); log = open(os.path.join(td, 'log.txt'), 'w')
        sets = dict(cal=toy_photos('cal', 3, 1), nyu=toy_photos('nyu', 3, 2), held=toy_photos('held', 3, 3))
        sig = X.grad_pass(m, once.net, sets['cal'][:2], lowrank, 'cpu', log, StopAfter(99, log), 'toy')
        ph = sets['cal'][1]; b, j = 7, 2; W = X.lin(orig[b], X.MATS[j]).weight; gm = orig[b].ls2.gamma
        W.requires_grad_(True); gm.requires_grad_(True)
        d = X.k_depth(m, once.net(ph['image'][None], num_tokens=X.TOKENS), ph, 'cpu', implicit=True)[0]
        g_ = torch.from_numpy(ph['depth']); v_ = torch.from_numpy(ph['valid']) & (g_ > 0) & (d > 0)
        gw_, gg_ = torch.autograd.grad(((torch.log(d[v_])-torch.log(g_[v_]))**2).mean(), [W, gm]); W.requires_grad_(False); gm.requires_grad_(False)
        Wr = X.lin(lowrank[b], X.MATS[j]).weight
        check('grad_pass: statistics equal an independent autograd pass (photo 2, block 7, fc1, LayerScale 2)',
              abs(sig['gw'][1][b][j]-float((gw_*W).sum())) <= 1e-9*max(1, abs(sig['gw'][1][b][j])) and abs(sig['g2'][1][b][j]-float((gw_**2).mean())) <= 1e-12
              and abs(sig['gdw'][1][b][j]-float((gw_*(W-Wr)).sum())) <= 1e-9 and abs(sig['gate'][1][b][1]-float((gg_*gm).sum())) <= 1e-9
              and sig['done'] == 2 and not any(p_.requires_grad for p_ in m.parameters()))
        st = X.run_phases(m, once, sets, lowrank, 'cpu', log, StopAfter(10**6, log), td)
        rows = [json.loads(x) for x in open(os.path.join(td, 'records.jsonl'))]
        cnt = {ph_: sum(r['phase'] == ph_ for r in rows) for ph_ in ('cal', 'nyu', 'cal_svd', 'nyu_svd', 'held')}
        check(f'run_phases: every phase, every arm ({cnt})', cnt == dict(cal=75, nyu=75, cal_svd=75, nyu_svd=75, held=147)
              and all(os.path.exists(os.path.join(td, f)) for f in ('cost_cal.json', 'cost_cal_svd.json', 'planted.json', 'signals_held.json')))
        # skip arm 9 of photo 1 computed with replay equals a plain run with block 9 skipped
        r9 = [r for r in rows if r['phase'] == 'cal' and r['arm'] == 'skip9' and r['id'] == 'cal/1'][0]
        m.encoder.backbone.blocks = nn.ModuleList(orig[:9]+[X.Skip()]+orig[10:]); plain = once(sets['cal'][1], 'cpu'); m.encoder.backbone.blocks = nn.ModuleList(orig)
        check('records: skip arm with replay equals the plain skipped model', r9['K_absrel'] == plain['K']['absrel'] and r9['U_absrel'] == plain['U']['absrel'])
        cc = json.load(open(os.path.join(td, 'cost_cal.json'))); _, jc = X.job_costs(os.path.join(td, 'records.jsonl'), 'cal', 'skip')
        check('cost_cal.json equals the job\'s own arithmetic', np.allclose(cc['cost']['K_absrel'], jc, atol=1e-15) and cc['n_photos'] == 3)
        o5 = AN.analyze(td)
        check(f"analyze on the toy run: runs; incomplete -> {o5['verdict_removal']['verdict']}", o5['verdict_removal']['verdict'] == 'NOT DECIDED')
        td2 = os.path.join(td, 'cut'); os.makedirs(td2)
        calls = dict(n=0); real = once.__call__

        class Flaky:
            net = once.net

            def __call__(self, ph_, dev):
                calls['n'] += 1
                if calls['n'] == 4:
                    raise ValueError('made-up solver failure')
                return real(ph_, dev)
        st2 = X.run_phases(m, Flaky(), sets, lowrank, 'cpu', log, StopAfter(5, log), td2)   # 3 gradient photos, then 2 ground-truth photos
        rows2 = [json.loads(x) for x in open(os.path.join(td2, 'records.jsonl'))]
        err = [r for r in rows2 if 'error' in r]
        check(f'failure in one arm is recorded and the run goes on; hard stop leaves whole photos only ({st2})',
              len(err) == 1 and err[0]['arm'] == 'skip2' and st2['cal']['photos_gt'] == 2 and 'nyu' not in st2
              and all(sum(r['id'] == i and r['phase'] == p for r in rows2) == 25 for p, i in {(r['phase'], r['id']) for r in rows2}))

    # the gradient pass's shift gradient [X32 selftest, unchanged]
    from moge.utils.geometry_torch import recover_focal_shift, normalized_view_plane_uv
    H, Wd, fo, st_ = 40, 80, 1.2, 1.7
    uv = normalized_view_plane_uv(Wd, H, dtype=torch.float64)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, H, dtype=torch.float64), torch.linspace(0, 1, Wd, dtype=torch.float64), indexing='ij')
    Dd = 5+2*torch.sin(3*xx)+yy
    gen = torch.Generator().manual_seed(3)
    P = torch.cat([uv*Dd[..., None]/fo, (Dd-st_)[..., None]], -1)[None]
    P = P+0.01*torch.randn(P.shape, generator=gen, dtype=torch.float64)
    mk = torch.ones(1, H, Wd, dtype=torch.bool); mk[0, :3] = False
    foc = torch.tensor([fo], dtype=torch.float64)

    def exact(Pt):
        q = torch.nn.functional.interpolate(Pt.permute(0, 3, 1, 2), (64, 64), mode='nearest').permute(0, 2, 3, 1)[0]
        u = torch.nn.functional.interpolate(uv[None].permute(0, 3, 1, 2), (64, 64), mode='nearest')[0].permute(1, 2, 0)
        ml = torch.nn.functional.interpolate(mk.double()[:, None], (64, 64), mode='nearest')[0, 0] > 0
        q, u = q[ml].numpy(), u[ml].numpy(); sv = 0.0
        for _ in range(100):
            w = 1/(q[:, 2]+sv); r = fo*q[:, :2]*w[:, None]-u; dr = -fo*q[:, :2]*(w**2)[:, None]
            sv -= (r*dr).sum()/(dr*dr).sum()
        return sv
    _, s_moge = recover_focal_shift(P, mk, focal=foc); s_ex = exact(P)
    check(f'MoGe solver and the exact solve agree ({float(s_moge[0]):.5f} vs {s_ex:.5f})', abs(float(s_moge[0])-s_ex) < 2e-3 and abs(s_ex-st_) < 0.05)
    Pg = P.clone().requires_grad_(True)
    s_imp = X.implicit_shift(Pg, mk, foc, torch.tensor([s_ex], dtype=torch.float64))
    check('implicit shift keeps the solver value', abs(float(s_imp[0].detach())-s_ex) < 1e-12)
    (gr,) = torch.autograd.grad(s_imp.sum(), Pg)
    V = torch.randn(P.shape, generator=gen, dtype=torch.float64); eps = 1e-5
    fd = (exact(P+eps*V)-exact(P-eps*V))/(2*eps); an = float((gr*V).sum())
    check(f'shift gradient matches finite differences ({an:.6f} vs {fd:.6f})', abs(an-fd) <= 1e-4*max(1, abs(fd)))
    U3 = torch.zeros_like(P); U3[..., 2] = 1
    check('uniform change of z: shift moves by -1', abs(float((gr*U3).sum())+1) < 1e-8)
    print(f'selftest: {"all passed" if not FAILS else str(len(FAILS))+" FAILED: "+"; ".join(FAILS)}')
    return 1 if FAILS else 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
