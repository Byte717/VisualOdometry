"""Diagnose M263.3 ('about .30 with a mixed part'): point values F_id = (Ncc + Nx) / N and F_pure = Ncc / N on NYUv2,
places of the paper, centred by set, cut and whole, with the functions of experiments/LS2_truthfree_channel/ls2.py
(imported; its main, which writes ls2.json, is not run). Then the frozen list's tolerance with and without 'about'."""
import os
import sys

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'


def main(argc: int, *argv: str) -> int:
    sys.path.insert(0, RA + '/experiments/LS2_truthfree_channel'); os.chdir(RA)
    import ls2
    for feeding in ('cut', 'whole'):
        E, place, group, dropped = ls2.photos('NYUv2', feeding); p = ls2.split(ls2.place_parts(E, place, group, 'set'))
        fid = float(p['F_id'])
        print(f'NYUv2 {feeding}: {len(place)} photos, F_pure {float(p["F_pure"]):.4f}, F_id {fid:.4f}; |F_id - .30| = {abs(fid - .30):.4f}; '
              f'tolerance as point .0055: {"agrees" if abs(fid - .30) <= .0055 else "differs"}; with "about" max(.0055, 5% of .30 = .015): '
              f'{"agrees" if abs(fid - .30) <= .015 else "differs"}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
