"""Second pass: (1) same frame manifest and the same GT-valid pixel mask in every read, (2) levels recomputed from the
float16 per-pixel dumps, to explain the ~1e-6 gap between score_u500.json levels and per_image.csv. Read-only."""
import json
import math
import sys
from pathlib import Path

import numpy as np

FAMS = ('ARKitScenes', 'Argoverse2', 'Taskonomy')


def metrics(r):
    r = np.sort(r)
    rd = r[::-1]
    cw = np.cumsum(rd)
    s = 1.0 / rd[min(len(r) - 1, int(np.searchsorted(cw, 0.5 * cw[-1])))]
    return float(np.mean(np.abs(r - 1))), float(np.mean(np.abs(s * r - 1)))


def main(argc: int, *argv: str) -> int:
    root, x, mine = Path(argv[1]), Path(argv[2]), json.loads(Path(argv[3]).read_text())
    cfg = {k: json.loads((Path(v['path']).parent / 'config.json').read_text()) for k, v in mine['integrity'].items()}
    for k, c in cfg.items():
        print(f'{k:8s} selected={c.get("selected")} excluded_by_split={c.get("excluded_by_split")} '
              f'frames_sha={c.get("frames_sha256", "")[:12]} dtype={c.get("dump_dtype")} device={c.get("device")}')

    ids = {}
    first = next(iter(mine['integrity'].values()))
    with open(first['path']) as fh:
        head = fh.readline().strip().split(',')
        for line in fh:
            r = dict(zip(head, line.split(',')))
            ids[r['id']] = r['family']
    man = root / cfg['u500']['frames']
    splits, man_dev = {}, set()
    for line in man.open():
        d = json.loads(line)
        splits[d['split']] = splits.get(d['split'], 0) + 1
        if d['split'] == 'dev_select':
            man_dev.add(d['id'])
    print('manifest split counts:', splits, '| manifest dev_select ids == ids in reads:', man_dev == set(ids))

    labels = ('u0', 'u250', 'u500', 'vitl', 'vitb', 'hyb', 'e32u250')
    dirs = {k: Path(cfg[k]['dump_dir']) for k in labels}
    print('dumps present:', {k: sum((d / f'{i}.npz').exists() for i in ids) for k, d in dirs.items()})
    sha_bad = 0
    per = {(k, m): {} for k in labels for m in ('U', 'K')}
    for i in ids:
        shas, sizes = set(), set()
        for k in labels:
            with np.load(dirs[k] / f'{i}.npz', allow_pickle=False) as z:
                shas.add(str(z['gt_valid_sha']))
                for m in ('U', 'K'):
                    v = z[m].astype(np.float64)
                    assert np.isfinite(v).all(), (k, i, m)
                    sizes.add(v.size)
                    per[(k, m)][i] = metrics(np.exp(v))
        sha_bad += len(shas) != 1 or len(sizes) != 1
    print('frames whose GT-valid mask hash or pixel count differs between reads:', sha_bad)

    names = {'u0': 'VOD-E037_hyb221_heal_gt@u0000', 'u250': 'VOD-E037_hyb221_heal_gt@u0250',
             'u500': 'VOD-E037_hyb221_heal_gt@u0500', 'vitl': 'vitl', 'vitb': 'vitb', 'hyb': 'hyb221pkg'}
    score = json.loads((x / 'VOD-E037_logs' / 'score_u500.json').read_text())
    worst, n = 0.0, 0
    for k, name in names.items():
        for m in ('U', 'K'):
            for j, metric in enumerate(('raw_absrel', 'oracle_absrel')):
                fam = {f: float(np.mean([per[(k, m)][i][j] for i in ids if ids[i] == f])) for f in FAMS}
                js = score['levels'][f'{name}|{m}|{metric}']
                for a, b in [(float(np.mean(list(fam.values()))), js['mean'])] + [(fam[f], js['per_family'][f])
                                                                                   for f in FAMS]:
                    worst = max(worst, abs(a - b))
                    n += 1
    print(f'levels from dumps vs score_u500.json: {n} values, worst abs difference {worst:.3e}')
    worst_pt, n = 0.0, 0
    inv = {v: k for k, v in names.items()}
    inv['VOD-E032_hyb221_heal_heads_tielr@u0250'] = 'e32u250'
    blocks = [(k, v, FAMS) for k, v in score['comparisons'].items()]
    for t in ('common|all', 'common|without Argoverse2'):
        blocks += [(k, v, FAMS if t.endswith('|all') else ('ARKitScenes', 'Taskonomy'))
                   for k, v in score['h37b'][t].items()]
    for name, js, fams in blocks:
        pair, m, metric = name.split('|')
        a, b = (inv[s] for s in pair.split(' - '))
        j = ('raw_absrel', 'oracle_absrel').index(metric)
        pts = {f: 100 * math.log(np.mean([per[(a, m)][i][j] for i in ids if ids[i] == f]) /
                                 np.mean([per[(b, m)][i][j] for i in ids if ids[i] == f])) for f in fams}
        for mine_v, theirs in [(float(np.mean(list(pts.values()))), js['point_lp'])] + [
                (pts[f], js['per_family'][f]['point']) for f in fams]:
            worst_pt = max(worst_pt, abs(mine_v - theirs))
            n += 1
    print(f'common-mask point estimates from dumps vs score_u500.json: {n} values, worst {worst_pt:.3e} lp')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
