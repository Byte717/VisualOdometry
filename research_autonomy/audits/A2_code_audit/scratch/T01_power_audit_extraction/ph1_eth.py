"""Recompute physics-1 dev ETH3D gain, per subfamily and merged, from the tester's cached features (read-only)."""
import sys
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R3_explore/shape-only')
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R3_explore')
import test as T, lib


def main(argc: int, *argv: str) -> int:
    F = T.features(); sub = [x for x in F if x['half'] == 'dev']; base = T.base_of(sub)
    new = T.apply(F, sub, 'loso', 'heights', .25)
    r = lib.compare(base, new)
    print('macro', round(r['macro']['gain_pct'], 2), [round(c, 2) for c in r['macro']['ci']])
    for f, v in r['families'].items():
        print(f, round(v['gain_pct'], 2), [round(c, 3) for c in v['ci']], v['scenes'])
    eb = {k: v for k, v in base.items() if k[0].startswith('ETH3D')}
    en = {k: new[k] for k in eb}
    m = lambda d: {('ETH3D',) + k[1:]: v for k, v in d.items()}
    for s in (0, 1, 2):
        r2 = lib.compare(m(eb), m(en), seed=s)
        print('ETH3D merged seed', s, round(r2['macro']['gain_pct'], 2), [round(c, 2) for c in r2['macro']['ci']])
    for s in (1, 2, 3):
        r3 = lib.compare(base, new, seed=s)
        v = r3['families']['ETH3D-outdoor']; print('outdoor seed', s, [round(c, 3) for c in v['ci']])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
