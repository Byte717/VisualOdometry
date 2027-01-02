"""How do guessed focal length and size answer a pure zoom of the same photo, made exactly as training makes it (data.augment, centred)?

    python sweep.py --set train|dev --models s0,s1,s2 --out sweep_train_ours.npz [--zooms ...]

z < 1 leaves the grey border the training photos have; z > 1 is a centred, enlarged crop.  Depth stays, K is scaled.
Saved per photo and zoom: sU, sK = median log(predicted / true) with the camera guessed / given, df = log(guessed / true fx),
rawU, rawK = AbsRel.  Inference only.
"""
import argparse

import common as C
import cv2
import numpy as np
import torch

ZOOMS = (0.8, 0.9, 0.96, 0.99, 1.0, 1.01, 1.04, 1.08, 1.12, 1.18, 1.25)


def zoomed(image, depth, K, z):
    if z == 1:
        return image, depth, K
    H, W = image.shape[:2]
    nh, nw = int(round(H * z)), int(round(W * z))
    image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    depth = cv2.resize(depth, (nw, nh), interpolation=cv2.INTER_NEAREST)
    K = np.array([[nw / W, 0, 0], [0, nh / H, 0], [0, 0, 1]], np.float32) @ K
    ox, oy = (nw - W) // 2, (nh - H) // 2
    canvas = np.empty((H, W, 3), np.float32)
    canvas[:] = C.E.data.MEAN
    target = np.zeros((H, W), np.float32)
    ys, xs = max(0, -oy), max(0, -ox)
    ye, xe = min(H, nh - oy), min(W, nw - ox)
    canvas[ys:ye, xs:xe] = image[ys + oy:ye + oy, xs + ox:xe + ox]
    target[ys:ye, xs:xe] = depth[ys + oy:ye + oy, xs + ox:xe + ox]
    K = K.copy()
    K[0, 2] -= ox
    K[1, 2] -= oy
    return canvas, target, K


def main(argc, *argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='train')
    ap.add_argument('--models', default='s0,s1,s2')
    ap.add_argument('--out', required=True)
    ap.add_argument('--zooms', default=','.join(map(str, ZOOMS)))
    ap.add_argument('--arkit', type=int, default=300)
    ap.add_argument('--hypersim', type=int, default=113)
    a = ap.parse_args(argv[1:])
    zooms = [float(z) for z in a.zooms.split(',')]
    clock = C.Clock()
    if a.set == 'train':                                            # one photo per room
        rng = np.random.default_rng(1)
        photos = []
        for source, n in (('arkit', a.arkit), ('hypersim', a.hypersim)):
            part = list(C.train(source, 1, seed=1))
            photos += [(source, *part[i]) for i in sorted(rng.permutation(len(part))[:n])]
    else:
        photos = [(s, *p) for s in ('arkit', 'hypersim') for p in C.dev(s + '_dev')]
    clock(len(photos), 'photos')
    out = {'zooms': np.array(zooms), 'source': np.array([p[0] for p in photos]), 'id': np.array([p[1] for p in photos]),
           'group': np.array([p[2] for p in photos]), 'fx': np.array([p[5][0, 0] / C.W for p in photos]),
           'true': np.array([np.median(p[4][(p[4] >= .1) & (p[4] <= 20)]) if ((p[4] >= .1) & (p[4] <= 20)).any() else np.nan for p in photos])}
    names = ('sU', 'sK', 'df', 'rawU', 'rawK')
    nets = {m: C.E.model({**C.OURS, **C.COPY}[m]) for m in a.models.split(',')}
    for m in nets:
        for n in names:
            out['%s_%s' % (m, n)] = np.full((len(photos), len(zooms)), np.nan, np.float32)
        out['%s_q' % m] = np.full((len(photos), len(zooms), C.Q), np.nan, np.float32)
    B = 8
    for zi, z in enumerate(zooms):
        for i in range(0, len(photos), B):
            part = [zoomed(p[3], p[4], p[5], z) for p in photos[i:i + B]]
            x = C.tensor([p[0] for p in part])
            K = torch.from_numpy(np.stack([p[2] for p in part])).to('mps')
            for m, net in nets.items():
                if m.startswith('s'):
                    field, est, _, _ = C.ours_forward(net, x)
                    res = {'U': net._log_z(x, field, est).clamp(-9, 9).exp(), 'K': net._log_z(x, field, K).clamp(-9, 9).exp()}
                else:
                    u = net.predict(x, None)
                    est, res = u['K'], {'U': u['depth']}
                    res['K'] = net.predict(x, K)['depth'] if z == 1 else u['depth']
                est = est[:, 0, 0].float().cpu().numpy()
                res = {k: v.float().cpu().numpy() for k, v in res.items()}
                for j, (_, depth, Kj) in enumerate(part):
                    q = C.quant(res['U'][j], depth)
                    if q is None:
                        continue
                    qk = C.quant(res['K'][j], depth)
                    out['%s_q' % m][i + j, zi] = q
                    for n, v in zip(names, (np.median(q), np.median(qk), np.log(est[j] / Kj[0, 0]), np.abs(np.exp(q) - 1).mean(), np.abs(np.exp(qk) - 1).mean())):
                        out['%s_%s' % (m, n)][i + j, zi] = v
        clock('zoom', z, {m: {n: round(float(np.nanmean(out['%s_%s' % (m, n)][:, zi])), 3) for n in names} for m in nets})
        np.savez_compressed(C.HERE / a.out, **out)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
