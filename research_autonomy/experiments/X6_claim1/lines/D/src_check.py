"""Own read of the public files (locked ETH3D rows skipped on the name), against the error tables of A and B."""
import hashlib, json, re, sys
import numpy as np
S = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
B = '/private/tmp/claude-501/s/926784174036/scratchpad/'


def locked(scene):
    return int(hashlib.sha256(f'v6split1:eth3d:{scene}'.encode()).hexdigest(), 16) % 100 >= 80


def group(ds, f):                                   # copied from experiments/R1/r10_dimed.py
    p = f.split('/')
    if ds in ('KITTI', 'ETH3D'):
        return p[0]
    if ds == 'DIODE':
        return '/'.join(p[1:4])
    if ds == 'HAMMER':
        return re.match(r'scene\d+', p[0]).group(0)
    return f


def main(argc, *argv):
    a = np.load(B+'lines_A/e.npz'); b = np.load(B+'lines_B/errors.npz')
    ka = list(zip(a['sets'].tolist(), a['names'].tolist())); kb = list(zip(b['sets'].tolist(), b['photos'].tolist()))
    print('photos', len(ka), len(kb), 'same keys', set(ka) == set(kb), 'same order', ka == kb)
    ia = {k: i for i, k in enumerate(ka)}; o = np.array([ia[k] for k in kb])
    ra, rb = a['runs'].tolist(), b['runs'].tolist()
    g = [np.abs(a['E'][o, ra.index(r)]-b['E'][:, j]).max() for j, r in enumerate(rb)]
    print('runs in A', len(ra), 'in B', len(rb), 'largest gap A - B', max(g))
    print('places equal (after the set prefix)', all(x.split('|', 1)[1] == y for x, y in zip(a['places'][o].tolist(), b['places'].tolist())))
    worst, n, skip = 0, 0, 0
    for r in rb:
        for s in S:
            for line in open(f'{B}dimed/results/main/{r}/{s}.jsonl'):
                nm = re.match(r'\{"filename":\s*"([^"]+)"', line).group(1)
                if s == 'ETH3D' and locked(nm.split('/')[0]):
                    skip += 1; continue
                x = -np.log(float(re.search(r'"metric_scale":\s*([-+.\deE]+)', line[:400]).group(1)))
                i = ia[(s, nm)]; worst = max(worst, abs(x-a['E'][i, ra.index(r)])); n += 1
                if r == rb[0]:
                    assert a['places'][i].split('|', 1)[1] == group(s, nm)
    print('own read: values', n, 'expected', len(ka)*len(rb), 'locked rows skipped', skip, 'largest gap', worst)
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
