"""CPU selftest of the X32b F-diagnosis (no model weights, no data): distil_diag with v3's settings equals x32b's frozen distil_v3 bit for bit;
each variant trains only its groups, with its learning rates and eps; an exact-arithmetic F has zero loss and zero gradient and does not
move; best_of and the decision rule."""
import math
import os
import sys
import types

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.modules.setdefault('cv2', types.ModuleType('cv2'))
root = HERE
while not os.path.isdir(os.path.join(root, 'research_reset')):
    root = os.path.dirname(root)
sys.path[:0] = [f'{root}/research_reset/third_party/moge_pinned', f'{root}/research_reset/third_party/utils3d_moge_pinned']
import diag as D  # noqa: E402
Z, X, Y = D.Z, D.X, D.Y
N_OK = [0]


def check(name, ok):
    print(('ok   ' if ok else 'FAIL ')+name)
    if not ok:
        raise SystemExit(f'selftest failed: {name}')
    N_OK[0] += 1


def main(argc: int, *argv: str) -> int:
    torch.manual_seed(0)
    check('x32b.py imported is the frozen one (823def9)', X.sha(Z.__file__) == D.X32B_SHA)
    check('variants in the decision order with the frozen settings',
          [n for n, _ in D.VARIANTS] == ['i', 'ii', 'iii', 'iv']
          and dict(D.VARIANTS)['i'] == dict(new=True, old=False, lr_new=3e-4, lr_old=3e-5, eps=1e-8, amp=True)
          and dict(D.VARIANTS)['ii'] == dict(new=False, old=True, lr_new=3e-4, lr_old=3e-5, eps=1e-8, amp=True)
          and dict(D.VARIANTS)['iii'] == dict(new=True, old=True, lr_new=3e-5, lr_old=3e-5, eps=1e-8, amp=True)
          and dict(D.VARIANTS)['iv'] == dict(new=True, old=True, lr_new=3e-4, lr_old=3e-5, eps=1e-4, amp=True)
          and D.N_STEPS == 50 and D.TAU == 1e-3)
    check('the 50 gate steps lie inside the warm-up: lr factor (t+1)/50 for t < 50', all(abs(Y.lr_factor(t, 1300)-(t+1)/50) < 1e-15 for t in range(50)))

    # toy model: real DINOv2 blocks (width 32), MoGe's solvers, the job's own functions (as X32b's selftest)
    from moge.model.modules.dinov2.layers import Block
    from moge.utils.geometry_torch import normalized_view_plane_uv
    d = 32
    blocks = [Block(d, 4, mlp_ratio=4, qkv_bias=True, init_values=1e-1) for _ in range(3)]
    for b in blocks:
        for p in b.parameters():
            p.data.normal_(0, 0.2); p.requires_grad_(False)
    svd = {(b, k): torch.linalg.svd(X.lin(blk, k).weight.float(), full_matrices=False) for b, blk in enumerate(blocks) for k in Z.MATS}
    dense = [{k: -1 for k in Z.MATS} for _ in blocks]
    low = [{'attn.qkv': 6, 'attn.proj': 3, 'mlp.fc1': 6, 'mlp.fc2': 6} for _ in blocks]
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
    v3 = dict(new=True, old=True, lr_new=3e-4, lr_old=3e-5, eps=1e-8, amp=True)

    # 1. with v3's settings, distil_diag equals the frozen distil_v3 (stopped after 50 steps) bit for bit
    s1 = Z.build_student(blocks, low, svd, 'cpu', q=3); holder.blocks = s1
    t1 = Z.distil_v3(None, net, s1, photos, cache, order, 'cpu', log, 'ref', None, pset, stop_after=50)
    s2 = Z.build_student(blocks, low, svd, 'cpu', q=3); holder.blocks = s2
    t2 = D.distil_diag(None, net, s2, photos, cache, order, 'cpu', v3, pset)
    same = all(torch.equal(a, b) for a, b in zip(s1.state_dict().values(), s2.state_dict().values()))
    check(f"v3 settings: distil_diag's 50 steps equal distil_v3's bit for bit (probe {t1['probe']['50']:.6f} vs {t2['probe50']:.6f})",
          same and t2['probe50'] == t1['probe']['50'] and t2['steps_run'] == 50 == t1['steps_run'] and t2['nonzero_grads_step1'] == t1['nonzero_grads_step1'])
    check('after distil_diag nothing is left trainable', not any(p.requires_grad for p in s2.parameters()))

    def R0():
        return {n: dict(probe50=v) for n, v in (('i', 0.0005), ('ii', 0.02), ('iii', 0.02), ('iv', 0.02))}

    def run(cfg, student_ranks=low):
        st = Z.build_student(blocks, student_ranks, svd, 'cpu', q=3); holder.blocks = st
        return D.distil_diag(None, net, st, photos, cache, order, 'cpu', cfg, pset)
    r1 = run(dict(D.VARIANTS)['i'])
    check(f"(i) residual only: the 30 old tensors are frozen and unchanged, the residual moves ({r1['residual_fro']:.4f})",
          r1['frozen_unchanged'] and r1['n_frozen'] == 30 and r1['old_rel_change'] == 0.0 and r1['residual_fro'] > 0)
    r2 = run(dict(D.VARIANTS)['ii'])
    check(f"(ii) old tensors only: A and B (24) frozen and unchanged, residual 0, old tensors move ({r2['old_rel_change']:.2e})",
          r2['frozen_unchanged'] and r2['n_frozen'] == 24 and r2['residual_fro'] == 0.0 and r2['old_rel_change'] > 0)
    r3 = run(dict(D.VARIANTS)['iii'])
    check(f"(iii) residual at 3e-5 moves the residual less than v3's 3e-4 ({r3['residual_fro']:.4f} < {t2['residual_fro']:.4f})",
          r3['frozen_unchanged'] and r3['n_frozen'] == 0 and 0 < r3['residual_fro'] < t2['residual_fro'])
    rz = run(dict(v3, lr_new=0.0, lr_old=0.0))
    check('learning rates reach the optimizer: at lr 0 nothing moves', rz['residual_fro'] == 0.0 and rz['old_rel_change'] == 0.0)
    re = run(dict(v3, eps=1e9))
    check(f"eps reaches the optimizer: at eps 1e9 the updates vanish (residual {re['residual_fro']:.1e}, old {re['old_rel_change']:.1e})",
          re['residual_fro'] < 1e-8 and re['old_rel_change'] < 1e-10)
    r4 = run(dict(D.VARIANTS)['iv'])
    check(f"(iv) eps 1e-4 runs 50 steps with every group training ({r4['residual_fro']:.4f})", r4['steps_run'] == 50 and r4['n_frozen'] == 0)

    # 2. the full model as student in exact arithmetic: zero loss, zero gradient, no movement, probe 0 (why (v) is vacuous for F)
    rf = run(dict(v3, amp=False), student_ranks=dense)
    check(f"exact-arithmetic F: step-1 loss {rf['step1']['loss']}, gradient rms B {rf['step1']['rms_B']} old {rf['step1']['rms_old']}; "
          f"probe after 50 steps {rf['probe50']}; residual {rf['residual_fro']}; old moved {rf['old_rel_change']}",
          rf['step1']['loss'] == 0.0 and rf['step1']['rms_B'] == 0.0 and rf['step1']['rms_old'] == 0.0 and rf['probe50'] == 0.0
          and rf['residual_fro'] == 0.0 and rf['old_rel_change'] == 0.0 and rf['gate'])
    st = Z.build_student(blocks, dense, svd, 'cpu', q=3); holder.blocks = st
    r1 = D.distil_diag(None, net, st, photos, cache, order, 'cpu', dict(v3, amp=False), pset, n_steps=1, do_probe=False)
    check(f"(v1) one exact-arithmetic step without a probe: 1 step, no probe or gate recorded, step-1 loss {r1['step1']['loss']}, nothing moved",
          r1['steps_run'] == 1 and 'probe50' not in r1 and 'gate' not in r1 and r1['step1']['loss'] == 0.0 and r1['residual_fro'] == 0.0
          and r1['old_rel_change'] == 0.0 and D.decide({**R0(), 'v1': r1})[0] == 'i')
    holder.blocks = nn.ModuleList(blocks)

    # 3. best_of and the decision rule on synthetic results
    def R(**kv):
        return {k: (dict(probe50=v) if v is not None else dict(not_run='time')) for k, v in kv.items()}
    check('best_of: lowest step-50 probe of (i)-(iv), ties to the earlier, not-run and NaN left out',
          D.best_of(R(i=0.02, ii=0.005, iii=0.005, iv=float('nan'))) == 'ii' and D.best_of(R(i=None, ii=0.3, iii=0.2, iv=None)) == 'iii'
          and D.best_of(R(i=None, ii=None, iii=None, iv=None)) is None)
    check('decide: the first passing variant in order', D.decide(R(i=0.02, ii=0.0009, iii=0.0001, iv=0.01, v=0.0))[0] == 'ii'
          and D.decide(R(i=0.001, ii=0.0, iii=0.0, iv=0.0, v=0.0))[0] == 'i')
    n, s = D.decide(R(i=0.02, ii=0.01, iii=0.002, iv=0.0011, v=0.0), v_can_be_v4=False)
    check(f'decide, (v) not allowed: none of (i)-(iv) passes -> "{s}"', n is None and s == 'no do-no-harm recipe found at batch 1 within this budget')
    check('decide, (v) allowed: (v) becomes v4 when (i)-(iv) all fail', D.decide(R(i=0.02, ii=0.01, iii=0.002, iv=0.0011, v=0.0), v_can_be_v4=True)[0] == 'v')
    n, s = D.decide(R(i=0.02, ii=None, iii=0.0001, iv=0.01, v=0.0))
    check(f'decide: an earlier variant that did not run leaves it NOT DECIDED -> "{s}"', n is None and s.startswith('NOT DECIDED'))
    check('decide: NaN fails', D.decide(R(i=float('nan'), ii=0.0005, iii=0.0, iv=0.0))[0] == 'ii')
    print(f'diag selftest: all {N_OK[0]} checks passed')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
