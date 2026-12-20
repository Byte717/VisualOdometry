"""Deterministic, scene-stratified diagnostic cohort from the MoGe evaluation archives (EXPOSED benchmarks: diagnostic only)."""
import hashlib
import io
import json
import math
import sys
import zipfile
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camp  # noqa: E402

N_PER_DOMAIN = 40
SALT = 'v5mac-cohort-v1'
# (archive, index filter, depth range m) - ranges are those of the historical campaign (V5_RECONNAISSANCE 11.2)
DOMAINS = {
    'nyu': ('NYUv2', None, (0.001, 10.0)),
    'diode_indoor': ('DIODE', 'indoors', (0.1, 50.0)),
    'diode_outdoor': ('DIODE', 'outdoor', (0.1, 300.0)),
    'kitti': ('KITTI', None, (0.1, 80.0)),
    'eth3d': ('ETH3D', None, (0.1, 100.0)),
}


def _h(*parts):
    return hashlib.sha256(':'.join(map(str, parts)).encode()).hexdigest()


def archive_rows(zf, filt):
    names = set(zf.namelist())
    idx = [x for x in names if PurePosixPath(x).name == '.index.txt' and not x.startswith('__MACOSX')][0]
    parent = PurePosixPath(idx).parent
    rows = []
    for line in zf.read(idx).decode('utf-8-sig').splitlines():
        line = line.strip()
        if not line or (filt and filt not in line):
            continue
        root = parent / line
        meta = json.loads(zf.read(str(root / 'meta.json')))
        parts = PurePosixPath(line).parts
        if 'DIODE' in str(parent):
            scene = parts[2]
        elif len(parts) > 1:
            scene = parts[0]
        else:
            scene = f'block{int(line) // 8:04d}'         # NYU: no scene metadata; 8-id blocks are a proxy
        rows.append({'source': line, 'scene': scene, 'root': str(root), 'k': meta.get('intrinsics')})
    return rows


def select(rows, domain, n):
    by = {}
    for r in rows:
        by.setdefault(r['scene'], []).append(r)
    for s in by:
        by[s].sort(key=lambda r: _h(SALT, domain, r['source']))
    scenes = sorted(by, key=lambda s: _h(SALT, domain, 'scene', s))
    chosen, depth = [], 0
    while len(chosen) < n and any(len(by[s]) > depth for s in scenes):
        for s in scenes:
            if len(by[s]) > depth and len(chosen) < n:
                chosen.append(by[s][depth])
        depth += 1
    return chosen


def pixel_k(k, h, w):
    """Same conversion as depthModelMax.v5.data._archive_camera (normalised pinhole -> pixels, skew rejected)."""
    if k is None or not all(math.isfinite(v) for row in k for v in row):
        return None
    if max(abs(k[0][1]), abs(k[1][0]), abs(k[2][0]), abs(k[2][1]), abs(k[2][2] - 1)) > 1e-6:
        return None
    fx, fy, cx, cy = k[0][0] * w, k[1][1] * h, k[0][2] * w - .5, k[1][2] * h - .5
    if fx > 0 and fy > 0 and 0 <= cx <= w and 0 <= cy <= h:
        return [float(fx), float(fy), float(cx), float(cy)]
    return None


def build(n=N_PER_DOMAIN):
    import numpy as np
    sys.path.insert(0, str(camp.CAMPAIGN / 'third_party' / 'moge_pinned'))
    sys.path.insert(0, str(camp.CAMPAIGN / 'third_party' / 'utils3d_moge_pinned'))
    from moge.utils.io import read_depth, read_image
    out_dir = camp.SCRATCH / 'cohort'
    manifest = {'salt': SALT, 'n_per_domain': n, 'revision': '574610d77c0cc14d911a1ff46ec529ba934c8960', 'domains': {}}
    zips = {}
    for domain, (arch, filt, rng) in DOMAINS.items():
        zf = zips.setdefault(arch, zipfile.ZipFile(camp.SCRATCH / 'archives' / f'{arch}.zip'))
        rows = archive_rows(zf, filt)
        chosen = select(rows, domain, n)
        entries = []
        for i, r in enumerate(chosen):
            rgb = read_image(io.BytesIO(zf.read(r['root'] + '/image.jpg')))
            gt = read_depth(io.BytesIO(zf.read(r['root'] + '/depth.png')))
            assert gt.shape == rgb.shape[:2]
            K = pixel_k(r['k'], *gt.shape)
            path = out_dir / domain / f'{i:03d}.npz'
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, rgb=rgb, gt=gt.astype(np.float32), K=np.array(K if K else [np.nan] * 4))
            entries.append({'index': i, 'source': r['source'], 'scene': r['scene'], 'hw': list(gt.shape), 'K_pixels': K,
                            'rgb_sha256': hashlib.sha256(rgb.tobytes()).hexdigest(), 'archive_row': None})
        manifest['domains'][domain] = {'archive': arch, 'archive_rows_total': len(rows), 'depth_range': rng,
                                       'scenes_total': len({r['scene'] for r in rows}),
                                       'scenes_selected': len({e['scene'] for e in entries}), 'entries': entries}
        print(domain, len(rows), len(entries), manifest['domains'][domain]['scenes_selected'], flush=True)
    camp.save_json(camp.CAMPAIGN / 'manifests' / 'cohort_v1.json', manifest)
    return manifest


def load(domain, i):
    import numpy as np
    z = np.load(camp.SCRATCH / 'cohort' / domain / f'{i:03d}.npz')
    K = z['K']
    return z['rgb'], z['gt'], (None if np.isnan(K).any() else tuple(float(x) for x in K))


def manifest():
    return json.loads((camp.CAMPAIGN / 'manifests' / 'cohort_v1.json').read_text())


def main(argc, *argv):
    build(int(argv[1]) if argc > 1 else N_PER_DOMAIN)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
