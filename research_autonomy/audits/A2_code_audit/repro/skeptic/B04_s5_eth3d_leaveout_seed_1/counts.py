import sys
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code/x12')
import e28_without_diode as D


def main(argc: int, *argv: str) -> int:
    E, ds, pl, own, bad = D.read_public()
    for s in D.SEVEN:
        k = ds == s; print(s, 'photos', k.sum(), 'own places', len(set(own[k])), 'blocks', len(set(pl[k])))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
