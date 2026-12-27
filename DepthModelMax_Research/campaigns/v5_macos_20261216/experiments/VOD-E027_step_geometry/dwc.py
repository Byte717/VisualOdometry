"""Descriptive: output-space displacement E||dW x||^2 = Tr(dW C dW^T) of heal LoRAs between two milestones, with C the
untied teacher's per-block input second moment (heal input_stats.pt, 48 stats frames, blocks 1-18). dW = B1 A1 - B0 A0
(LoRA scale 1). For the width run the teacher C is an approximation (its block inputs differ); fc2 is skipped there
(pruned hidden). usage: python dwc.py <stats.pt> <ckpt dir> <u_from> <u_to> [classes=qkv,proj,fc1,fc2]"""
import collections
import torch


def main(argc: int, *argv: str) -> int:
    stats = torch.load(argv[1], map_location='cpu', weights_only=True, mmap=True)['stats']
    d, ua, ub = argv[2], argv[3], argv[4]
    classes = (argv[5] if argc > 5 else 'qkv,proj,fc1,fc2').split(',')
    A = torch.load(f'{d}/{ua}.pt', map_location='cpu', weights_only=True)['trainable']
    B = torch.load(f'{d}/{ub}.pt', map_location='cpu', weights_only=True)['trainable']
    out = collections.Counter(); n = collections.Counter()
    for k in A:
        if not k.endswith('lora_A'):
            continue
        parts = k.split('.')
        blk = int(parts[1]); cls = parts[-2]
        if blk not in stats or cls not in classes:
            continue
        C = stats[blk][cls].double()
        base = k[:-len('lora_A')]
        A0, A1, B0, B1 = (t.double() for t in (A[k], B[k], A[base + 'lora_B'], B[base + 'lora_B']))
        if A0.shape[1] != C.shape[0]:
            continue
        dW = B1 @ A1 - B0 @ A0
        out[cls] += float(torch.einsum('oi,ij,oj->', dW, C, dW)); n[cls] += 1
        out['fro_' + cls] += float(dW.pow(2).sum())
    tot = sum(out[c] for c in classes)
    print(f'{d.split("/")[-1]} {ua}->{ub}: ' + '  '.join(f'{c} n{n[c]} sqrt(E|dWx|^2) {out[c]**.5:.4f} (fro {out["fro_"+c]**.5:.3f})' for c in classes if n[c])
          + f'  | ALL {tot**.5:.4f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
