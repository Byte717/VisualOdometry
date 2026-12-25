"""X34c selftest on CPU (no model weights, no photos): frozen copies and constants; the training pool and probe; recipe v4's loop equals
the X32b F-diagnosis variant (ii) bit for bit; only the small tensors move; a W-F-like masked toy keeps its removed entries at zero through
training and exports exactly; the exact-arithmetic F; the gates; the mark and every NOT READ / NOT DECIDED case on made-up records."""
import hashlib
import json
import math
import os
import sys
import tempfile
import types

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__)); TOP = os.path.join(HERE, '..')
sys.path.insert(0, HERE)
sys.modules.setdefault('cv2', types.ModuleType('cv2'))
root = HERE
while not os.path.isdir(os.path.join(root, 'research_reset')):
    root = os.path.dirname(root)
sys.path[:0] = [f'{root}/research_reset/third_party/moge_pinned', f'{root}/research_reset/third_party/utils3d_moge_pinned']
import x34c as C  # noqa: E402
import analyze_c as AC  # noqa: E402
import diag as D  # noqa: E402   the X32b F-diagnosis (f51c811), verbatim: variant (ii) is recipe v4
Z, X, Y, W34, B, A = C.Z, C.X, C.Y, C.W34, C.B, AC.A
N_OK = [0]
EXTRA = {'analyze_b.py': 'ba06fd7489bba307eed1dc705a4943c79d3b387c062f7a2c3585c71508313fdd',
         'diag.py': '7d50700364a182b85eb95f659dc75964e0bbf7b404d43e35713f9b263d5b0fce'}


def check(name, ok):
    print(('ok   ' if ok else 'FAIL ')+name)
    if not ok:
        raise SystemExit(f'selftest failed: {name}')
    N_OK[0] += 1


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main(argc: int, *argv: str) -> int:
    torch.manual_seed(0)
    # 0. frozen copies, inputs and constants
    check('code copies are the frozen files (x32b, x34b, x32, x32_copy, x34_copy, x35, analyze_b, diag)',
          all(sha(os.path.join(HERE, f)) == h for f, h in {**C.SHAS, **EXTRA}.items()))
    check('sample_b.json and wf_mask.npz are X34b\'s frozen ones', sha(os.path.join(TOP, 'sample_b.json')) == C.SAMPLE_B_SHA
          and sha(os.path.join(TOP, 'wf_mask.npz')) == C.MASK_SHA)
    rec34 = os.path.join(TOP, '..', 'X34b_width_offkitti', 'results', 'main1', 'records.jsonl')
    check('X34b\'s records (013103c) have the pinned sha256', sha(rec34) == C.X34B_RECORDS_SHA)
    check('recipe v4 constants: lr 3e-5, eps 1e-8, 1300 steps, clip 1.0, gate at step 50, F limit 1e-3; = diag variant (ii) settings',
          (C.LR_OLD, C.EPS, C.STEPS, C.CLIP, C.GATE_STEP, C.TAU) == (3e-5, 1e-8, 1300, 1.0, 50, 1e-3)
          and dict(D.VARIANTS)['ii'] == dict(new=False, old=True, lr_new=3e-4, lr_old=C.LR_OLD, eps=C.EPS, amp=True))
    check('the 50 gate steps lie inside the warm-up', all(abs(Y.lr_factor(t, C.STEPS)-(t+1)/50) < 1e-15 for t in range(50)))

    # 1. the pool, the probe and the test order
    S = json.load(open(os.path.join(TOP, 'sample_b.json')))
    pool = C.pool_items(S['dev_pool']); cnt = {s: sum(p['set'] == s for p in pool) for s in C.POOL_SETS}
    tp = {(s, it['place']) for s in B.SETS for it in S['test'][s]}
    check(f'pool: 48 photos {cnt}, no DIODE, round robin (first three {[p["set"] for p in pool[:3]]}), no test place',
          len(pool) == C.N_POOL and cnt == dict(KITTI=16, NYUv2=16, DDAD=16) and [p['set'] for p in pool[:6]] == list(C.POOL_SETS)*2
          and not ({(p['set'], p['place']) for p in pool} & tp) and len({p['id'] for p in pool}) == 48)
    pc = {s: sum(p['set'] == s for p in pool[:C.N_PROBE]) for s in C.POOL_SETS}
    check(f'probe: the first 20 pool photos {pc}', pc == dict(KITTI=7, NYUv2=7, DDAD=6))
    dsc = lambda p: p.split('/')[1]  # noqa: E731
    shared = sorted({dsc(d['place']) for d in S['dev_pool'] if d['set'] == 'DIODE'} & {dsc(t['place']) for t in S['test']['DIODE']})
    check(f'why DIODE is left out: its dev scans share scenes {shared} with DIODE test scans', shared == ['scene_00020', 'scene_00021', 'scene_00022'])
    ot = B.interleave(S['test'])
    check('test order is X34b\'s frozen interleave: 1,100 photos, the first six one per set',
          len(ot) == 1100 and [o['set'] for o in ot[:6]] == list(B.SETS) and len({(o['set'], o['id']) for o in ot}) == 1100)

    # 2. toy model: real DINOv2 blocks (width 32, 4 heads, MLP 128), MoGe's solvers, the job's own functions (as X32b's selftests)
    from moge.model.modules.dinov2.layers import Block
    from moge.utils.geometry_torch import normalized_view_plane_uv
    d = 32
    blocks = [Block(d, 4, mlp_ratio=4, qkv_bias=True, init_values=1e-1) for _ in range(3)]
    for b in blocks:
        for p in b.parameters():
            p.data.normal_(0, 0.2); p.requires_grad_(False)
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
    order = Y.train_order(6, 160)
    log = open(os.devnull, 'w')
    dense = C.dense_ranks(3)
    # W-F-like toy mask: block b keeps heads/units chosen by a seeded draw; means folded in
    rg = np.random.default_rng(5)
    MK = dict(keep_heads=np.stack([rg.permutation(4) < 3-(b % 2) for b in range(3)]), keep_units=np.stack([rg.permutation(128) < 90+10*b for b in range(3)]),
              mu_proj=rg.normal(0, 0.3, (3, d)).astype(np.float32), mu_fc2=rg.normal(0, 0.3, (3, 128)).astype(np.float32))
    ch, cu = W34.unit_costs(d, 4, 128)
    expect = int(sum((4-MK['keep_heads'][b].sum())*ch+(128-MK['keep_units'][b].sum())*cu for b in range(3)))
    wfb = C.masked_blocks(blocks, MK)
    check(f'masked_blocks: zero count {C.zero_count(wfb, MK)} = removed heads and units x their costs {expect}; originals untouched',
          C.zero_count(wfb, MK) == expect and all(bool(X.lin(b, 'mlp.fc1').weight.ne(0).all()) for b in blocks))

    # 2a. recipe v4's loop equals the F-diagnosis variant (ii) bit for bit (50 steps), on the masked toy
    s1 = Z.build_student(wfb, dense, {}, 'cpu', q=3); holder.blocks = s1
    t1 = C.distil_v4(None, net, s1, photos, cache, order, 'cpu', log, 'ref', None, pset, stop_after=50)
    s2 = Z.build_student(wfb, dense, {}, 'cpu', q=3); holder.blocks = s2
    t2 = D.distil_diag(None, net, s2, photos, cache, order, 'cpu', dict(D.VARIANTS)['ii'], pset)
    same = all(torch.equal(a, b) for a, b in zip(s1.state_dict().values(), s2.state_dict().values()))
    check(f"distil_v4's 50 steps equal diag variant (ii)'s bit for bit (probe {t1['probe']['50']:.6f} vs {t2['probe50']:.6f})",
          same and t1['probe']['50'] == t2['probe50'] and t1['steps_run'] == t2['steps_run'] == 50)
    check('only the 30 small tensors move; A and B are unchanged, B stays 0; nothing is left trainable',
          t1['residual_frozen_zero'] and t2['frozen_unchanged'] and t2['n_frozen'] == 24 and t2['old_rel_change'] > 0
          and not any(p.requires_grad for p in s1.parameters()) and t1['nonzero_grads_step1']['new_with_grad'] == 0)
    p0 = t1['probe']['0']
    check(f'gate of an arm: probe(50) <= probe(0) ({t1["probe"]["50"]:.6f} vs {p0:.6f}) is what decides; F uses tau; NaN fails',
          t1['gate'] == (t1['probe']['50'] <= p0) and Z.gate_ok(0.0, 0.0009, 1e-3) and not Z.gate_ok(0.0, 0.0011, 1e-3)
          and not Z.gate_ok(0.1, float('nan')) and not Z.gate_ok(float('nan'), 0.1) and Z.gate_ok(0.1, 0.1))

    # 2b. full training on the masked toy: removed entries stay exactly 0, the export reproduces the student exactly
    s3 = Z.build_student(wfb, dense, {}, 'cpu', q=3); holder.blocks = s3
    t3 = C.distil_v4(None, net, s3, photos, cache, order, 'cpu', log, 'W', None, pset)
    with torch.no_grad():
        ys = net(photos[0]['image'][None])['points']
    plain = C.masked_blocks(blocks, MK); C.export(s3, plain); holder.blocks = nn.ModuleList(plain)
    with torch.no_grad():
        yp = net(photos[0]['image'][None])['points']
    moved = max(float((a.get_parameter('mlp.fc2.bias')-b.get_parameter('mlp.fc2.bias')).abs().max()) for a, b in zip(plain, wfb))
    check(f'160 steps of v4: {t3["steps_run"]} run, end probe recorded; removed entries still 0 (count {C.zero_count(plain, MK)}); '
          f'export equals the student exactly; the biases moved ({moved:.1e})',
          t3['steps_run'] == 160 and 'end' in t3['probe'] and C.zero_count(plain, MK) == expect and torch.equal(ys, yp) and moved > 0)
    s4 = Z.build_student(wfb, dense, {}, 'cpu', q=3); s4[0].mlp.fc2.B.data[0, 0] = 1e-3
    try:
        C.export(s4, C.masked_blocks(blocks, MK)); ok = False
    except AssertionError:
        ok = True
    check('export refuses a student whose residual is not zero', ok)
    sm = C.small_state(s3)
    check('small_state: 10 tensors per block, 30 in all', len(sm) == 30 and all(k.split('.', 1)[1] in Z.OLD_NAMES for k in sm))

    # 2c. the full model as student in exact arithmetic (fp32 on the CPU): zero loss, nothing moves, probe 0 (F's gate passes)
    holder.blocks = nn.ModuleList(blocks)
    cacheF = Z.teacher_cache_v3(None, net, photos, 'cpu')
    psF = [(ph, c[0]) for ph, c in zip(photos[:3], Z.teacher_cache_v3(None, net, photos[:3], 'cpu', flips=(0,)))]
    s5 = Z.build_student(blocks, dense, {}, 'cpu', q=3); holder.blocks = s5
    t5 = C.distil_v4(None, net, s5, photos, cacheF, order, 'cpu', log, 'F', None, psF, tau=C.TAU, stop_after=50)
    check(f"exact-arithmetic F: probe 0 {t5['probe']['0']}, after 50 steps {t5['probe']['50']}; gate passes; nothing moved",
          t5['probe']['0'] == 0.0 and t5['probe']['50'] == 0.0 and t5['gate'] is True and all(torch.equal(a, b) for a, b in
          zip(Z.build_student(blocks, dense, {}, 'cpu', q=3).state_dict().values(), s5.state_dict().values())))
    t6 = C.distil_v4(None, net, Z.build_student(blocks, dense, {}, 'cpu', q=3), photos, cacheF, order[:7], 'cpu', log, 'F', None, psF, quiet=True,
                     stop_after=7)
    check('quiet (smoke): no probe or gate outcome is returned', t6['probe'] is None and t6['gate'] is None)
    holder.blocks = nn.ModuleList(blocks)

    # 3. the mark on made-up records (X34b's photo list), and every NOT READ / NOT DECIDED / SMOKE case
    tmp = tempfile.mkdtemp(); sample = os.path.join(TOP, 'sample_b.json'); rng = np.random.default_rng(1)
    base = {(o['set'], o['id']): 0.05+0.1*rng.random() for o in ot}

    def recs(arms, path, frac=1.0, nan_at=None):
        with open(path, 'w') as f:
            for o in ot:
                if rng.random() > frac and o['set'] == 'HAMMER':
                    continue
                for a, mult in arms.items():
                    m_ = mult[o['set']] if isinstance(mult, dict) else mult; v = base[(o['set'], o['id'])]*m_
                    if nan_at == (a, o['id']):
                        v = float('nan')
                    f.write(json.dumps(dict(arm=a, set=o['set'], id=o['id'], place=o['place'], K_absrel=v, U_absrel=v*1.1, K_n=100, U_n=100))+'\n')
    r34 = os.path.join(tmp, 'r34.jsonl'); recs({'full': 1.0, 'W-F': 1.22, 'ViT-B': 1.15}, r34)

    def case(arms, done, **kw):
        dd = tempfile.mkdtemp(dir=tmp)
        if arms is not None:
            recs(arms, os.path.join(dd, 'records.jsonl'), **kw)
        if done is not None:
            json.dump(done, open(os.path.join(dd, 'done.json'), 'w'))
        return AC.analyse(dd, sample, r34)
    ok_done = dict(smoke=False, completed=True, evaluated=True, F=dict(gate=True, probe={'0': 0.0, '50': 1e-5}), **{C.ARM: dict(gate=True, probe={'0': .1, '50': .09})})
    o1 = case({'full': 1.0, C.ARM: 1.0}, ok_done)
    check(f"mark: equal arms -> {o1['verdict']} (r {o1['K_absrel']['primary']['ratio']:.3f})", o1['verdict'] == 'LITTLE LOSS' and abs(o1['K_absrel']['primary']['ratio']-1) < 1e-12)
    o2 = case({'full': 1.0, C.ARM: 1.3}, ok_done)
    check(f"mark: 1.3x -> {o2['verdict']}", o2['verdict'] == 'KILL')
    o3 = case({'full': 1.0, C.ARM: 1.08}, ok_done)
    check(f"mark: 1.08x -> {o3['verdict']}", o3['verdict'] == 'NOT SHOWN')
    o4 = case({'full': 1.0, C.ARM: dict(NYUv2=1.0, ETH3D=1.0, DDAD=1.0, HAMMER=1.0, DIODE=1.0, **{'iBims-1': 1.25})}, ok_done)
    check(f"mark: one set at 1.25x, mean {o4['K_absrel']['primary']['ratio']:.3f} -> {o4['verdict']} (no set above 1.20)",
          o4['K_absrel']['primary']['ratio'] <= 1.05 and o4['verdict'] == 'NOT SHOWN')
    R, _ = A.load(r34)
    total = {s: len(v) for s, v in S['test'].items()}
    ref = A.mark(R, A.Pool(R, ('full', 'W-F'), total), 'K_absrel')          # X34b's own function on X34b-like records
    o5 = case({'full': 1.0, C.ARM: 1.22}, ok_done)
    check(f"the mark is X34b's: {C.ARM} at 1.22x gives X34b's own r and interval ({o5['K_absrel']['primary']['ratio']:.4f} "
          f"{np.round(o5['K_absrel']['primary']['ratio_ci'], 4).tolist()} vs {ref['ratio']:.4f} {np.round(ref['ratio_ci'], 4).tolist()})",
          abs(o5['K_absrel']['primary']['ratio']-ref['ratio']) < 1e-12 and np.allclose(o5['K_absrel']['primary']['ratio_ci'], ref['ratio_ci'], atol=0, rtol=1e-12))
    dsc5 = o5['K_absrel']['description']
    check('beside it: untrained W-F (X34b) 1.22x, ViT-B (X34b) 1.15x, W-F+v4 / W-F 1.0x',
          abs(dsc5['W-F (untrained, X34b) / full (X34b)']['ratio']-1.22) < 1e-9 and abs(dsc5['ViT-B (X34b) / full (X34b)']['ratio']-1.15) < 1e-9
          and abs(dsc5[f'{C.ARM} / W-F (untrained, X34b)']['ratio']-1.0) < 1e-9 and o5['K_absrel']['reproduction']['max_abs_diff_full_vs_x34b'] == 0.0)
    check('description: in-pool (NYUv2, DDAD) and other sets', o4['K_absrel']['in_pool_sets']['ratio'] == 1.0
          and abs(o4['K_absrel']['not_in_pool_sets']['ratio']-1.0625) < 1e-12)
    o6 = case({'full': 1.0, C.ARM: 1.0}, dict(ok_done, F=dict(gate=False, probe={'0': 0.0, '50': 0.02})))
    o7 = case(None, dict(ok_done, evaluated=False, **{C.ARM: dict(gate=False, probe={'0': .1, '50': .2})}))
    check(f"F gate fails -> {o6['verdict']}; arm gate fails -> {o7['verdict']}", o6['verdict'] == o7['verdict'] == 'NOT READ: RECIPE HARMS')
    o8 = case({'full': 1.0, C.ARM: 1.0}, None)
    o9 = case({'full': 1.0, C.ARM: 1.0}, dict(ok_done, smoke=True))
    o10 = case({'full': 1.0, C.ARM: 1.0}, ok_done, frac=0.3)
    o11 = case({'full': 1.0, C.ARM: 1.0}, ok_done, nan_at=(C.ARM, ot[3]['id']))
    o12 = case({'full': 1.0}, ok_done)
    o13 = case(None, dict(ok_done, evaluated=False, completed=False, stopped='G4'))
    check(f"done.json missing -> {o8['verdict']}; smoke -> {o9['verdict']}; HAMMER 30 % done -> {o10['verdict']}; NaN -> {o11['verdict']}; "
          f"arm missing -> {o12['verdict']}; stopped at G4 -> {o13['verdict']}",
          o8['verdict'] == o10['verdict'] == o11['verdict'] == o12['verdict'] == o13['verdict'] == 'NOT DECIDED' and o9['verdict'] == 'SMOKE RUN')
    print(f'X34c selftest: all {N_OK[0]} checks passed')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
