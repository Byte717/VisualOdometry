"""physics-1 dev: ETH3D as the macro of its two sub-families (family-equal), scene bootstrap within each."""
import sys
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R3_explore/shape-only')
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R3_explore')
import test as T, lib


def main(argc: int, *argv: str) -> int:
    F = T.features(); sub = [x for x in F if x['half'] == 'dev']; base = T.base_of(sub)
    new = T.apply(F, sub, 'loso', 'heights', .25)
    eb = {k: v for k, v in base.items() if k[0].startswith('ETH3D')}
    en = {k: new[k] for k in eb}
    for s in (0, 1, 2, 3, 4):
        r = lib.compare(eb, en, draws=20000, seed=s)
        print('ETH3D family-equal macro seed', s, round(r['macro']['gain_pct'], 2), [round(c, 2) for c in r['macro']['ci']])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
