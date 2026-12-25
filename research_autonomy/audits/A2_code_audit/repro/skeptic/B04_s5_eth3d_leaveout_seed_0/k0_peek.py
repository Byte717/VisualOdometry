"""Skeptic B04 (k-series, written fresh): peek at the place structure used by counting F (own places, photos equal in a set)."""
import hashlib
import numpy as np

NPZ = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz'


def main(argc: int, *argv: str) -> int:
    assert hashlib.sha256(open(NPZ, 'rb').read()).hexdigest().startswith('3a4c1fb53e95c176')
    z = np.load(NPZ); runs = [str(r) for r in z['runs']]; E = z['E']; ds = z['ds'].astype(str); pl = z['pl'].astype(str); fn = z['fn'].astype(str)
    print(E.shape, runs[:6], len(runs))
    ok = np.isfinite(E).all(1); print('rows not finite', (~ok).sum())
    for s in ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']:
        k = ok & (ds == s); u, c = np.unique(pl[k], return_counts=True); print(s, k.sum(), 'places', len(u), 'count min/max', c.min(), c.max())
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
