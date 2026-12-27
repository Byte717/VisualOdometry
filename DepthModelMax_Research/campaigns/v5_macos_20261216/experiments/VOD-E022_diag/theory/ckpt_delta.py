import torch, re, collections, math, sys
C = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/checkpoints/heal'
for exp in ['VOD-E022_b2_heal_width_heads', 'VOD-E022_a2_heal_width_lr2e5', 'VOD-E022_b1_heal_tied_heads']:
    a = torch.load(f'{C}/{exp}/u0000.pt', map_location='cpu', weights_only=True)['trainable']
    b = torch.load(f'{C}/{exp}/u0250.pt', map_location='cpu', weights_only=True)['trainable']
    print('==', exp, len(a), 'tensors', sum(v.numel() for v in a.values()) / 1e6, 'M params')
    names = list(a)
    if exp.endswith('b2_heal_width_heads'):
        print('sample names:', names[:6], names[-6:])
    cls = collections.defaultdict(lambda: [0.0, 0.0, 0])
    rows = []
    for n in names:
        d = (b[n].double() - a[n].double())
        key = re.sub(r'\d+', '#', n)
        m = re.search(r'blocks\.(\d+)\.', n)
        blk = int(m.group(1)) if m else -1
        rows.append((n, blk, key, d.norm().item(), a[n].double().norm().item(), d.numel()))
        c = cls[key]; c[0] += d.norm().item() ** 2; c[1] += a[n].double().norm().item() ** 2; c[2] += d.numel()
    for k, (dd, aa, nn) in sorted(cls.items(), key=lambda kv: -kv[1][0]):
        print(f'  {k:60s} n={nn:9d} |d|={math.sqrt(dd):9.4f} |u0|={math.sqrt(aa):9.3f} rel={math.sqrt(dd)/max(1e-12,math.sqrt(aa)):.4f} rms_d={math.sqrt(dd/nn):.2e}')
    # specific: final norm, cls_token, last block
    for n, blk, key, dn, an, ne in rows:
        if n.startswith('norm.') or 'cls_token' in n or (blk == 23 and ('norm' in n or 'ls' in n or 'bias' in n)):
            print(f'    {n:50s} |d|={dn:.4f} |u0|={an:.3f} rel={dn/max(an,1e-12):.4f}')
    del a, b
