"""Skeptic check of B03 (S8: constant 'shown to do harm on NYUv2 (uncut, true camera) -30.5 [-69.9, -.3]').
Written without importing beside_constant / same_photos / e28_without_diode: reads the cohort manifest, the E020 records,
errors_44runs.npz (only for the photo filter and NYUv2 photo numbers) and r4_C1/verdict.json directly.
Places on NYUv2: photo number // 8 (paper section 3.1). Gain = 100*(1 - mean_places|e + c| / mean_places|e|), e = MoGe-2 (normals)
whole-photo error with the true camera ('full_K' log_scale).
usage: python indep.py"""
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
    # A[:, 0] = per-place mean |e + c|, A[:, 1] = per-place mean |e|; W rows = place counts (places equal in the set)
    return 100*(1-(W@A[:, 0])/(W@A[:, 1]))


def main(argc: int, *argv: str) -> int:
    c = json.load(open(f'{RA}/results/r4_C1/verdict.json'))['shift']
    z = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz'); ok = np.isfinite(z['E']).all(1)
    pub = set(zip(z['ds'].astype(str)[ok], z['fn'].astype(str)[ok]))
    man = json.load(open(MAN))['domains']; src = {f'{d}_{x["index"]:03d}': (SETNAME[d], x['source']) for d in man for x in man[d]['entries']}
    rec = {m: {src[r['sample_id']]: r for r in map(json.loads, open(f'{E020}{m}.jsonl'))} for m in MODELS}
    keys = [k for k in rec['moge2_vitl'] if k in pub and all(k in rec[m] for m in MODELS)]
    print(f'constant {c:.6f}; {len(keys)} photos in the 191 cohort')
    ny = [k for k in keys if k[0] == 'NYUv2']
    e = np.array([rec['moge2_vitl'][k]['full_K']['log_scale'] for k in ny])
    blk = np.array([int(re.findall(r'\d+', k[1])[-1])//8 for k in ny]); u = np.unique(blk); n = len(u)
    print(f'NYUv2: {len(ny)} photos, {n} places (blocks of 8); E020 scenes: {len(set(rec["moge2_vitl"][k]["scene"] for k in ny))}')
    A = np.array([[np.abs(e[blk == v]+c).mean(), np.abs(e[blk == v]).mean()] for v in u])
    g0 = gain(np.ones((1, n)), A)[0]
    # (1) the printed count: seed [20261224, index of NYUv2 in (NYUv2, KITTI, ETH3D, DIODE)] = [20261224, 0], 10,000 draws
    W = np.random.default_rng([20261224, 0]).multinomial(n, np.full(n, 1/n), 10000); x = gain(W, A)
    print(f'(1) seed [20261224, 0], 10,000 draws: {g0:.2f} [{np.percentile(x, 2.5):.2f}, {np.percentile(x, 97.5):.2f}]; share >= 0: {100*np.mean(x >= 0):.2f}%')
    # (2) many draws from an unrelated generator, chunked
    rng = np.random.default_rng(987654321); tot = 0; ge = 0; xs = []
    for _ in range(40):
        W = rng.multinomial(n, np.full(n, 1/n), 100000); x = gain(W, A); ge += int((x >= 0).sum()); tot += len(x); xs.append(x.astype(np.float32))
    xa = np.concatenate(xs); f = ge/tot; se = np.sqrt(f*(1-f)/tot)
    lo, hi = np.percentile(xa, [2.5, 97.5])
    print(f'(2) {tot:,} draws (seed 987654321): {g0:.2f} [{lo:.2f}, {hi:.2f}] -> printed as {g0:.1f} [{lo:.1f}, {hi:.1f}]; share >= 0: {100*f:.3f}% +- {100*se:.3f} (1 s.e.), {(f-.025)/se:+.1f} s.e. from 2.5%')
    # (3) seed spread at the paper's own 10,000 draws: 100 seeds [20261224+sd, 0] and X29's 20 seeds 1000..1019 keyed [seed, 0]
    for lab, seeds in (('[20261224+sd, 0], sd=1..100', [[20261224+sd, 0] for sd in range(1, 101)]), ("X29's 20 seeds [1000..1019, 0]", [[s, 0] for s in range(1000, 1020)])):
        h = np.array([np.percentile(gain(np.random.default_rng(sd).multinomial(n, np.full(n, 1/n), 10000), A), 97.5) for sd in seeds])
        print(f'(3) {lab}: upper end {h.min():.2f} to {h.max():.2f}, middle {np.median(h):.2f}, sd {h.std(ddof=1):.2f}; below 0 in {int((h < 0).sum())} of {len(h)}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
