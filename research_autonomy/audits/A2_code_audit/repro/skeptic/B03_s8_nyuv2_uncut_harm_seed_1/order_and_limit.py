"""Part 2 of the skeptic check of B03: (a) the same seed [20261224, 0] with places in string order (as np.unique sorts the str labels
of read_public) reproduces the printed -30.5 [-69.9, -.3], while integer order of the same places gives an upper end of +.10, i.e. the
printed sign is set by the order in which the program happens to list the places; (b) 10,000,000 draws (two unrelated generators) for the limit.
usage: python order_and_limit.py"""
import json
import re

import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry'
RA = f'{ROOT}/research_autonomy'
MAN = f'{ROOT}/DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json'
E020 = f'{ROOT}/research_reset/experiments/E020_camera_consistency/records_'
SETNAME = dict(nyu='NYUv2', kitti='KITTI', eth3d='ETH3D', diode_indoor='DIODE', diode_outdoor='DIODE')
MODELS = ('moge2_vitl', 'metricanything', 'foundationgeo', 'unidepthv2', 'moge2_vitb')


def gain(W, A):
    return 100*(1-(W@A[:, 0])/(W@A[:, 1]))


def main(argc: int, *argv: str) -> int:
    c = json.load(open(f'{RA}/results/r4_C1/verdict.json'))['shift']
    z = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz'); ok = np.isfinite(z['E']).all(1); pub = set(zip(z['ds'].astype(str)[ok], z['fn'].astype(str)[ok]))
    man = json.load(open(MAN))['domains']; src = {f'{d}_{x["index"]:03d}': (SETNAME[d], x['source']) for d in man for x in man[d]['entries']}
    rec = {m: {src[r['sample_id']]: r for r in map(json.loads, open(f'{E020}{m}.jsonl'))} for m in MODELS}
    ny = [k for k in rec['moge2_vitl'] if k in pub and all(k in rec[m] for m in MODELS) and k[0] == 'NYUv2']
    e = np.array([rec['moge2_vitl'][k]['full_K']['log_scale'] for k in ny]); blk = np.array([int(re.findall(r'\d+', k[1])[-1])//8 for k in ny])
    for lab, u in (('string order', sorted(set(blk), key=str)), ('integer order', sorted(set(blk)))):
        n = len(u); A = np.array([[np.abs(e[blk == v]+c).mean(), np.abs(e[blk == v]).mean()] for v in u])
        x = gain(np.random.default_rng([20261224, 0]).multinomial(n, np.full(n, 1/n), 10000), A)
        print(f'(a) {lab}, seed [20261224, 0], 10,000 draws: {gain(np.ones((1, n)), A)[0]:.2f} [{np.percentile(x, 2.5):.2f}, {np.percentile(x, 97.5):.2f}]')
    xs = []; ge = 0
    for s in (11, 12):
        rng = np.random.default_rng(s)
        for _ in range(50):
            W = rng.multinomial(n, np.full(n, 1/n), 100000); x = gain(W, A); ge += int((x >= 0).sum()); xs.append(x.astype(np.float32))
    xa = np.concatenate(xs); N = len(xa); f = ge/N; se = np.sqrt(f*(1-f)/N); lo, hi = np.percentile(xa, [2.5, 97.5])
    print(f'(b) {N:,} draws: [{lo:.3f}, {hi:.3f}] -> [{lo:.1f}, {hi:.1f}]; share >= 0: {100*f:.3f}% +- {100*se:.3f}; {(f-.025)/se:+.1f} s.e. above 2.5%')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
