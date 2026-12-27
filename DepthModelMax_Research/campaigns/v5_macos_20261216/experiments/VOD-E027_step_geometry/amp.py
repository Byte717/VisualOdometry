"""Predicted function-space amplification of Adam steps on LoRA factors (descriptive; train-side; no dev frame).
Model: one Adam update moves every factor element by about +-eta with independent signs. For y = (W_s + B A) x with
input second moment C:
  E||dB A0 x||^2 = eta^2 * out * Tr(A0 C A0^T)        (B-side term)
  E||B0 dA x||^2 = eta^2 * ||B0||_F^2 * Tr(C)          (A-side term)
A fresh LoRA (B0 = 0, A0 ~ U(+-1/sqrt(in))) has only the B-side term, with E Tr(A0 C A0^T) = r Tr(C) / (3 in).
R = (B-side + A-side) / fresh-reference of the same rank and shape; step-matched lr multiplier = 1 / sqrt(R).
usage: python amp.py <input_stats.pt> <u0 checkpoint .pt> [<width u0 checkpoint .pt>]"""
import collections
import torch


def amp(stats, ck, label):
    T = torch.load(ck, map_location='cpu', weights_only=True)['trainable']
    agg = collections.defaultdict(lambda: collections.Counter())
    rows = []
    for k in T:
        if not k.endswith('lora_A'):
            continue
        parts = k.split('.'); blk = int(parts[1]); cls = parts[-2]
        if blk not in stats or cls not in stats[blk]:
            continue
        C = stats[blk][cls].double()
        A0 = T[k].double(); B0 = T[k[:-len('lora_A')] + 'lora_B'].double()
        out, r = B0.shape; inn = A0.shape[1]
        if C.shape[0] != inn:
            continue
        trC = float(torch.trace(C))
        bside = out * float(torch.einsum('ri,ij,rj->', A0, C, A0))
        aside = float(B0.pow(2).sum()) * trC
        fresh = out * r * trC / (3 * inn)
        R = (bside + aside) / fresh
        g = agg[cls]; g['n'] += 1; g['bside'] += bside; g['aside'] += aside; g['fresh'] += fresh
        rows.append((blk, cls, r, R))
    tot = collections.Counter()
    print(label)
    for cls, g in sorted(agg.items()):
        for kk in ('bside', 'aside', 'fresh'):
            tot[kk] += g[kk]
        R = (g['bside'] + g['aside']) / g['fresh']
        print(f'  {cls:5s} n {g["n"]:2d}  B-side/fresh {g["bside"]/g["fresh"]:9.2f}  A-side/fresh {g["aside"]/g["fresh"]:9.2f}  '
              f'R {R:9.2f}  sqrt(R) {R**.5:6.2f}  lr multiplier {R**-.5:.3f}')
    R = (tot['bside'] + tot['aside']) / tot['fresh']
    print(f'  ALL  R {R:.2f}  sqrt(R) {R**.5:.2f}  lr multiplier {R**-.5:.3f}')
    rs = sorted(x[3] ** .5 for x in rows)
    print(f'  per-matrix sqrt(R): min {rs[0]:.2f}  median {rs[len(rs)//2]:.2f}  max {rs[-1]:.2f}  (n {len(rs)})')
    return rows


def main(argc: int, *argv: str) -> int:
    stats = torch.load(argv[1], map_location='cpu', weights_only=True, mmap=True)['stats']
    amp(stats, argv[2], 'tied ' + argv[2].split('/')[-2])
    if argc > 3:
        amp(stats, argv[3], 'width ' + argv[3].split('/')[-2] + ' (teacher C approximates its inputs)')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
