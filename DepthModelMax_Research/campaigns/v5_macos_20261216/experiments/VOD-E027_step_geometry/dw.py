"""Descriptive: W-space displacement of heal students between milestones. For every LoRA (scale 1): dW = B_t A_t - B_0 A_0,
split into first-order terms dB A0, B0 dA and the second-order dB dA. Reports Frobenius norms summed over matrices,
per matrix class, and the factor-space step ||dA||, ||dB||. Also biases / norms / LayerScale relative changes.
usage: python dw.py <ckpt dir> <u_from> <u_to>"""
import sys, collections
import torch


def main(argc: int, *argv: str) -> int:
    d, ua, ub = argv[1], argv[2], argv[3]
    A = torch.load(f'{d}/{ua}.pt', map_location='cpu', weights_only=True)['trainable']
    B = torch.load(f'{d}/{ub}.pt', map_location='cpu', weights_only=True)['trainable']
    agg = collections.defaultdict(lambda: collections.Counter())
    vec = collections.Counter()
    for k in A:
        if not k.endswith('lora_A'):
            if 'lora_B' not in k:
                a, b = A[k].double(), B[k].double()
                cls = k.split('.')[-2] if k.endswith(('weight', 'bias', 'gamma')) else k
                vec[k.split('.', 2)[-1].rsplit('.', 0)[0].split('.')[-1] if False else '.'.join(k.split('.')[2:])] += 0
                kind = 'bias' if k.endswith('bias') else ('norm' if 'norm' in k else ('gamma' if 'gamma' in k else 'other'))
                vec[kind + '_d2'] += float((b - a).pow(2).sum()); vec[kind + '_n2'] += float(a.pow(2).sum())
            continue
        base = k[:-len('lora_A')]
        A0, A1 = A[k].double(), B[k].double()
        B0, B1 = A[base + 'lora_B'].double(), B[base + 'lora_B'].double()
        dA, dB = A1 - A0, B1 - B0
        cls = base.split('.')[-2]          # qkv / proj / fc1 / fc2
        r = A0.shape[0]
        g = agg[cls]
        g['n'] += 1; g['rank_sum'] += r
        g['dW2'] += float((B1 @ A1 - B0 @ A0).pow(2).sum())
        g['W0lora2'] += float((B0 @ A0).pow(2).sum())
        g['first_B2'] += float((dB @ A0).pow(2).sum()); g['first_A2'] += float((B0 @ dA).pow(2).sum())
        g['second2'] += float((dB @ dA).pow(2).sum())
        g['dA2'] += float(dA.pow(2).sum()); g['dB2'] += float(dB.pow(2).sum())
        g['A0_2'] += float(A0.pow(2).sum()); g['B0_2'] += float(B0.pow(2).sum())
        g['nelem_factors'] += dA.numel() + dB.numel()
    tot = collections.Counter()
    print(f'{d.split("/")[-1]} {ua}->{ub}')
    for cls, g in sorted(agg.items()):
        for kk, v in g.items():
            tot[kk] += v
        print(f'  {cls:5s} n {g["n"]:3d} mean rank {g["rank_sum"]/g["n"]:6.1f} | ||dW|| {g["dW2"]**.5:8.3f}  ||B0A0|| {g["W0lora2"]**.5:8.3f} '
              f'| dB.A0 {g["first_B2"]**.5:7.3f}  B0.dA {g["first_A2"]**.5:7.3f}  dB.dA {g["second2"]**.5:7.3f} | ||dA|| {g["dA2"]**.5:7.3f} ||dB|| {g["dB2"]**.5:7.3f} '
              f'| rms factor step {((g["dA2"]+g["dB2"])/g["nelem_factors"])**.5:.2e} | ||A0|| {g["A0_2"]**.5:7.2f} ||B0|| {g["B0_2"]**.5:7.2f}')
    print(f'  ALL   ||dW|| {tot["dW2"]**.5:8.3f} ||B0A0|| {tot["W0lora2"]**.5:8.3f} rms factor step {((tot["dA2"]+tot["dB2"])/tot["nelem_factors"])**.5:.2e} '
          f'factor elems {tot["nelem_factors"]:,}; amplification ||dW||/sqrt(sum dA^2+dB^2) {tot["dW2"]**.5/(tot["dA2"]+tot["dB2"])**.5:.3f}')
    print('  vectors rel change:', {k[:-3]: round((vec[k] / max(vec[k[:-3] + '_n2'], 1e-30)) ** .5, 5) for k in vec if k.endswith('_d2')})
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
