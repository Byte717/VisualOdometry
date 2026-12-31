"""S5a: chain I3 alignment of blocks 1..18 into block 1's frame (block k aligned to aligned block k-1), saved; plus the
full-matrix 'bank' Gram analysis (Frobenius, weights only): G_kl = <W_k, W_l>, PCA tails vs the F9 pair-mean residual."""
import time
import numpy as np
import torch
from common import *  # noqa: F401,F403

BLOCKS = list(range(1, 19))


def main(argc, *argv):
    t0 = time.time()
    sd = load_sd()
    prev = bparams(sd, BLOCKS[0])
    W = {m: [prev[m + '.weight'].to(torch.float32)] for m in MATS}
    als = {}
    for k in BLOCKS[1:]:
        raw = bparams(sd, k)
        al = T.compute_alignment(prev, raw, H)
        als[k] = dict(head_perm=torch.as_tensor(al.head_perm), q_rot=al.q_rot, v_rot=al.v_rot,
                      mlp_perm=torch.as_tensor(al.mlp_perm), head_score=al.head_score, mlp_score=al.mlp_score)
        prev = T.aligned_params(raw, al, H)
        for m in MATS:
            W[m].append(prev[m + '.weight'].to(torch.float32))
        print(f'align {k}: {time.time() - t0:.1f}s', flush=True)
    del sd
    torch.save(dict(blocks=BLOCKS, als=als), f'{OUT}/chain_align.pt')
    out = dict(blocks=BLOCKS, gram={})
    pairs = [(j, j + 1) for j in range(0, 18, 2)]           # indices into BLOCKS: (1,2), (3,4), ...
    for m in MATS:
        n = len(W[m])
        G = torch.zeros(n, n, dtype=torch.float64)
        for a in range(n):
            wa = W[m][a].to(torch.float64)
            for b in range(a, n):
                G[a, b] = G[b, a] = float((wa * W[m][b].to(torch.float64)).sum())
        nrm = torch.sqrt(torch.diagonal(G))
        corr = G / nrm[:, None] / nrm[None, :]
        ev = torch.linalg.eigvalsh(G).flip(0).numpy()
        tot = float(torch.trace(G))
        pair_res = sum(float(G[a, a] + G[b, b] - 2 * G[a, b]) / 2 for a, b in pairs)       # sum_u ||W_u - M||^2
        trip_res = 0.0
        for s in range(0, 18, 3):
            idx = list(range(s, s + 3))
            sub = G[idx][:, idx]
            trip_res += float(torch.trace(sub) - sub.sum() / 3)
        out['gram'][m] = dict(
            corr_by_distance={d: float(np.mean([float(corr[i, i + d]) for i in range(n - d)])) for d in range(1, 8)},
            corr_adjacent=[float(corr[i, i + 1]) for i in range(n - 1)],
            total=tot, pca_tail={J: float(ev[J:].sum()) / tot for J in (1, 2, 3, 4, 6, 9, 12)},
            pair_mean_resid=pair_res / tot, triple_mean_resid=trip_res / tot, top_eig_frac=float(ev[0]) / tot)
        print(m, json.dumps({k: v for k, v in out['gram'][m].items() if k != 'corr_adjacent'}), flush=True)
    out['seconds'] = time.time() - t0
    dump(f'{OUT}/s5a_bank_gram.json', out)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
