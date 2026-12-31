"""Held-out (fidelity frames) per-block local error of a SEQ fc2 refit vs the static W-ridge arrays, on the SAME drifted
inputs (the refit's own compressed prefix), against the variant's own target, in two unit systems:
fc2-output units (unweighted; the units of the O2 eps selection) and residual-stream units (gamma2^2-weighted).
Read-only use of seq_w (imports only). CPU, OMP 2. Train-role fidelity frames, RGB only."""
import sys
sys.path.insert(0, '/private/tmp/claude-502/s/825626827942/scratchpad/alg2/seq')
import seq_w as SW
from seq_common import *


@torch.no_grad()
def main(argc, *argv):
    variant = argv[1]
    keep, static = SW.load_plan()
    z = np.load(f'{SW.OUT}/comp_{variant}.npz')
    comp = {k: (torch.from_numpy(z[f'w{k}']), torch.from_numpy(z[f'b{k}'])) for k in range(24)}
    bb = full_backbone()
    Ks = [torch.as_tensor(np.nonzero(keep[k])[0]) for k in range(24)]
    sw = {k: tuple(t.float() for t in static[k]) for k in range(24)}
    acc = np.zeros((24, 4))          # comp_unw, static_unw, comp_w, static_w
    Fr = frames('fid')
    for n, r in enumerate(Fr):
        h, _ = image_tokens(bb, r)
        ht, hc = h, h.clone()
        for k, blk in enumerate(bb.blocks):
            y1t = SW.attn_res(blk, ht)
            outt = blk.mlp.fc2(SW.hidden(blk, y1t))
            y1c = SW.attn_res(blk, hc)
            acK = SW.hidden(blk, y1c)[0][:, Ks[k]]
            if variant.startswith('teacher'):
                y = outt[0]
            else:
                y = outt[0] + (y1t[0] - y1c[0]) / blk.ls2.gamma
            pc = F.linear(acK, *comp[k])
            ps = F.linear(acK, *sw[k])
            g2 = blk.ls2.gamma.double() ** 2
            ec = ((y - pc).double() ** 2).sum(0)
            es = ((y - ps).double() ** 2).sum(0)
            acc[k] += [float(ec.sum()), float(es.sum()), float((g2 * ec).sum()), float((g2 * es).sum())]
            ht = y1t + blk.ls2(outt)
            hc = y1c + blk.ls2(pc)[None]
        if n % 12 == 11:
            log(f'{variant}: {n + 1} frames')
    print(f'== {variant}: held-out fid frames, refit vs static on the refit prefix, own target')
    print('blk  unweighted(fc2 units) ratio   gamma2^2-weighted(stream units) ratio')
    for k in range(24):
        print(f'{k:2d}  {acc[k, 0] / acc[k, 1]:.4f}   {acc[k, 2] / acc[k, 3]:.4f}')
    print(f'SUM unweighted {acc[:, 0].sum() / acc[:, 1].sum():.4f}  weighted {acc[:, 2].sum() / acc[:, 3].sum():.4f}  '
          f'mean-of-ratios unweighted {np.mean(acc[:, 0] / acc[:, 1]):.4f} weighted {np.mean(acc[:, 2] / acc[:, 3]):.4f}')
    np.save(f'/private/tmp/claude-502/s/825626827942/scratchpad/alg2/seqv/v_local_{variant}.npy', acc)
    log(f'done; peak rss {rss_gb():.2f} GB')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
