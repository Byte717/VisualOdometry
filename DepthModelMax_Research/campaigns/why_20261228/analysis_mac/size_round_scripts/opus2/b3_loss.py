"""MoGe-2's shape terms as we call them: what each costs, whether the finest patch term does anything at our half resolution, and
what one batched call per term would cost.  Real training photos and a trained model's predictions; gradients are taken, nothing is trained.

    python b3_loss.py --photos 8 --device mps"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'opus'))
import common as C  # noqa: E402
import torch  # noqa: E402

from research_reset.match import moge_s, variants_moge  # noqa: E402

losses, utils3d = moge_s.losses, moge_s.utils3d
PATCHES = moge_s.PATCHES


def prepare(q, depth, valid, K, stride):
    at = slice(stride // 2, None, stride)
    h, w = depth.shape[-2:]
    K_n = K.float() * K.new_tensor([1 / w, 1 / h, 1.0]).float()[:, None]
    q, depth, valid = q[:, at, at].float(), depth[:, at, at].float(), valid[:, at, at]
    gt = utils3d.pt.depth_map_to_point_map(torch.where(valid, depth, float('nan')), intrinsics=K_n)
    mask = torch.isfinite(gt).all(dim=-1)
    gt = torch.where(mask[..., None], gt, 1)
    focal = 1 / (1 / K_n[..., 0, 0] ** 2 + 1 / K_n[..., 1, 1] ** 2) ** 0.5
    return utils3d.pt.depth_map_to_point_map(q, intrinsics=K_n), gt, mask, focal


def batched(q, depth, valid, K, sharp, levels=('patch_16', 'patch_64')):
    """The terms of variants_moge.shape_terms with one call per term for the whole micro-batch; per-photo losses, then the mean."""
    pred, gt, mask, focal = prepare(q, depth, valid, K, moge_s.STRIDE)
    use = torch.nonzero(mask.flatten(1).sum(1) >= 32)[:, 0]
    pred, gt, mask, focal, sharp = pred[use], gt[use], mask[use], focal[use], sharp[use]
    out = {}
    g, _, scale, _ = losses.affine_invariant_global_loss(pred, gt, mask, align_resolution=48)
    out['global'] = g.mean()
    out['patch_4'] = losses.affine_invariant_local_loss(pred, gt, mask, focal, scale.detach(), **PATCHES['patch_4'])[0].mean()
    r = torch.nonzero(sharp)[:, 0]
    if len(r):
        for name in levels:
            out[name] = losses.affine_invariant_local_loss(pred[r], gt[r], mask[r], focal[r], scale[r].detach(), **PATCHES[name])[0].sum() / len(use)
        out['edge3d'] = losses.edge_loss(pred[r], gt[r], mask[r])[0].sum() / len(use)
    return out


def patch_points(pred, gt, mask, focal, level, num_patches):
    """Labelled points inside the ball of each drawn patch, as affine_invariant_local_loss counts them (it needs 32)."""
    h, w = gt.shape[:2]
    r2 = int(np.ceil(0.5 / level * (h ** 2 + w ** 2) ** 0.5))
    weights = losses.compute_anchor_sampling_weight(gt[None], mask[None], r2, 0.5 / level / focal[None, None, None] * gt[None][..., 2], num_test=64)[0]
    i, j = torch.where(mask)
    pick = torch.multinomial(weights[mask].cpu(), num_patches, replacement=True).to(gt.device)
    ai, aj = i[pick], j[pick]
    di, dj = torch.meshgrid(torch.arange(-r2, r2 + 1, device=gt.device), torch.arange(-r2, r2 + 1, device=gt.device), indexing='ij')
    pi, pj = di + ai[:, None, None], dj + aj[:, None, None]
    inside = (pi >= 0) & (pi < h) & (pj >= 0) & (pj < w)
    pi, pj = pi.clamp(0, h - 1), pj.clamp(0, w - 1)
    centre = gt[ai, aj]
    near = (gt[pi, pj] - centre[:, None, None]).norm(dim=-1) <= (0.5 / level / focal * centre[:, 2])[:, None, None]
    return (inside & mask[pi, pj] & near).sum((1, 2)).cpu().numpy()


def main(argc, *argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--photos', type=int, default=8)
    ap.add_argument('--device', default='mps')
    ap.add_argument('--repeat', type=int, default=5)
    a = ap.parse_args(argv[1:])
    dev = torch.device(a.device)
    torch.manual_seed(0)
    n_r = a.photos // 4
    part = [(*p, False) for p in list(C.train('arkit', 1, seed=1))[:400:400 // (a.photos - n_r)][:a.photos - n_r]]
    part += [(*p, True) for p in list(C.train('hypersim', 1, seed=1))[:100:100 // n_r][:n_r]]
    x = C.tensor([p[2] for p in part], dev)
    depth = torch.from_numpy(np.stack([p[3] for p in part])).to(dev)
    valid = (depth >= .1) & (depth <= 20)
    K = torch.from_numpy(np.stack([p[4] for p in part])).to(dev)
    sharp = torch.tensor([p[5] for p in part], device=dev)
    batch = {'image': x, 'depth': torch.where(valid, depth, 0.), 'valid': valid, 'K': K, 'sharp': sharp}
    net = C.E.model(C.OURS['s0'], a.device)
    sync = (lambda: torch.mps.synchronize()) if a.device == 'mps' else (lambda: None)

    with torch.no_grad():
        field = net(x)[0].float()
    base = (field - field.mean((-2, -1), keepdim=True)).clamp(-7, 7).exp().detach()

    print('1. patches with the 32 points the loss asks for, rendered photos')
    for stride in (2, 1):
        pred, gt, mask, focal = prepare(base[-n_r:], batch['depth'][-n_r:], valid[-n_r:], K[-n_r:], stride)
        for name in ('patch_4', 'patch_16', 'patch_64'):
            p = PATCHES[name]
            got = np.concatenate([patch_points(pred[i], gt[i], mask[i], focal[i], p['level'], min(p['num_patches'], 1024)) for i in range(n_r)])
            print('   stride %d %-9s median points %5.0f, share with 32 or more %.3f' % (stride, name, np.median(got), (got >= 32).mean()), flush=True)

    print('2. value and gradient share (gradient of 5 x the mean over photos on log depth, summed absolute, 16 x 16 block means)')

    def pull(value, leaf):
        g, = torch.autograd.grad(value, leaf, retain_graph=True)
        g = g * leaf.detach()                                      # with respect to log depth
        return float(torch.nn.functional.avg_pool2d(g[:, None], 16, divisor_override=1).abs().sum()), float(g.abs().sum())
    totals = {}
    for rep in range(a.repeat):
        leaf = base.clone().requires_grad_(True)
        for label, fn in (('loop', variants_moge.shape_terms), ('batched', batched)):
            terms = fn(leaf, batch['depth'], valid, K, sharp)
            for k, v in terms.items():
                totals.setdefault((label, k), []).append((float(v), *(pull(5 * v, leaf) if v.requires_grad else (0., 0.))))
    f = field.clone().requires_grad_(True)
    est = net(x)[1].detach()
    from research_reset.match import candidates as c, variants_loss
    lab, ok = variants_loss._labels(batch)
    ours = variants_loss._simple(batch, lab, ok, est, net._log_z(x, f, est), net._log_z(x, f, K))
    for k, w in (('metric', 1.), ('calibrated', .5), ('edge', .5)):
        g, = torch.autograd.grad(w * ours[k], f, retain_graph=True)
        print('   ours    %-10s value %.4f block pull %.3f pixel pull %.3f' % (k, float(ours[k]), float(torch.nn.functional.avg_pool2d(g[:, None], 16, divisor_override=1).abs().sum()), float(g.abs().sum())))
    for (label, k), v in sorted(totals.items()):
        m = np.mean(v, 0)
        print('   %-7s %-10s value %.5f block pull %.3f pixel pull %.3f' % (label, k, *m), flush=True)

    print('3. seconds, forward and backward, whole batch of %d' % a.photos)

    def timed(fn, reps=6):
        t = []
        for _ in range(reps):
            sync()
            began = time.time()
            fn()
            sync()
            t.append(time.time() - began)
        return np.median(t[1:])

    def terms_only(fn, micro, **kw):
        def go():
            for i in range(0, a.photos, micro):
                leaf = base[i:i + micro].clone().requires_grad_(True)
                sum(fn(leaf, batch['depth'][i:i + micro], valid[i:i + micro], K[i:i + micro], sharp[i:i + micro], **kw).values()).backward()
        return go

    def network(micro):
        def go():
            for i in range(0, a.photos, micro):
                out = net(x[i:i + micro])
                (out[0].mean() + out[1].mean()).backward()
            net.zero_grad(set_to_none=True)
        return go
    net.train()
    for label, fn in (('network only, micro 2', network(2)), ('network only, micro 8', network(8)),
                      ('shape terms as now (one photo at a time), micro 2', terms_only(variants_moge.shape_terms, 2)),
                      ('shape terms batched, micro 2', terms_only(batched, 2)), ('shape terms batched, micro 8', terms_only(batched, 8)),
                      ('shape terms batched, micro 8, without patch_64', terms_only(batched, 8, levels=('patch_16',)))):
        print('   %-52s %.3f s' % (label, timed(fn)), flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
