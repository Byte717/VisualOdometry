"""Reads metric_scale per photo from the public DIMED files into one table. Locked ETH3D scenes are dropped on the file name, before their value is read."""
import hashlib, re, sys
from pathlib import Path
import numpy as np

SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
NAME = re.compile(r'^\{"filename":\s*"([^"]+)",\s*"metric_scale":\s*([^,]+),')


def is_locked(scene):
    return int(hashlib.sha256(f'v6split1:eth3d:{scene}'.encode()).hexdigest(), 16) % 100 >= 80


def place_of(s, name):
    part = name.split('/')
    if s in ('KITTI', 'ETH3D'):
        return part[0]
    if s == 'DIODE':
        return '/'.join(part[1:4])
    if s == 'HAMMER':
        return re.match(r'scene\d+', part[0]).group(0)
    return name


def main(argc, *argv):
    root, out = Path(argv[1]), argv[2]
    runs = sorted(p.name for p in root.iterdir() if p.is_dir())
    table, dropped, bad = {}, set(), []
    for r in runs:
        d = {}
        for s in SETS:
            with open(root/r/f'{s}.jsonl') as f:
                for line in f:
                    head = line[:300]
                    nm = head.split('"', 4)[3]  # value not read yet
                    if s == 'ETH3D' and is_locked(nm.split('/')[0]):
                        dropped.add(nm); continue
                    m = NAME.match(head)
                    assert m and m.group(1) == nm, head[:80]
                    try:
                        x = float(m.group(2))
                    except ValueError:
                        x = float('nan')
                    if not (np.isfinite(x) and x > 0):
                        bad.append((r, s, nm)); x = float('nan')
                    assert (s, nm) not in d
                    d[(s, nm)] = -np.log(x)
        table[r] = d
    keys = sorted(set().union(*table.values()))
    E = np.array([[table[r].get(k, np.nan) for r in runs] for k in keys])
    np.savez(out, E=E, runs=np.array(runs), sets=np.array([k[0] for k in keys]), names=np.array([k[1] for k in keys]),
             places=np.array([k[0]+'|'+place_of(*k) for k in keys]))
    print('photos', len(keys), 'runs', len(runs), 'dropped locked ETH3D photos', len(dropped), 'bad values', len(bad), bad[:5], 'missing', int(np.isnan(E).sum()))
    for s in SETS:
        i = np.array([k[0] == s for k in keys])
        g = np.array([place_of(*k) for k in keys])[i]
        print(s, 'photos', i.sum(), 'places', len(set(g)))
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
