"""NYUv2: split of the shared place error of the two lines into the camera-guess part (U - K) and the rest.
N = mean(xa xb) with x = centred place means of U; c = U - K; Ncc = mean(ca cb); Nx = mean(ca Kb) + mean(Ka cb).
F_pure = Ncc / N; F_id = (Ncc + Nx) / N."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from data import *
from lib import *
from linedata import photo_errors, _units, MOGE, UNI
HERE = os.path.dirname(os.path.abspath(__file__))

def lines(feed):
    fn, pl, eU = photo_errors('NYUv2', feed + 'U', MOGE + UNI)
    _, _, eK = photo_errors('NYUv2', feed + 'K', MOGE + UNI)
    aU = (eU[MOGE[0]] + eU[MOGE[1]]) / 2; bU = (eU[UNI[0]] + eU[UNI[1]]) / 2
    aK = (eK[MOGE[0]] + eK[MOGE[1]]) / 2; bK = (eK[UNI[0]] + eK[UNI[1]]) / 2
    return fn, pl, aU, bU, aK, bK

def split(fn, pl, aU, bU, aK, bK, grouping, boot=False):
    units = _units('NYUv2', fn, pl, grouping)
    u, pm = place_means({'aU': aU, 'bU': bU, 'aK': aK, 'bK': bK}, units)
    n = len(u)
    def F(W):
        m = {k: W @ v for k, v in pm.items()}
        def cen(k):
            return pm[k][None, :] - m[k][:, None]
        xa, xb, ka, kb = cen('aU'), cen('bU'), cen('aK'), cen('bK')
        ca, cb = xa - ka, xb - kb
        N = (W * xa * xb).sum(1)
        Ncc = (W * ca * cb).sum(1)
        Nx = (W * (ca * kb + ka * cb)).sum(1)
        Nkk = (W * ka * kb).sum(1)
        return N, Ncc, Nx, Nkk
    N, Ncc, Nx, Nkk = F(point_w(n))
    r = {'n_places': n, 'N': float(N[0]), 'Ncc': float(Ncc[0]), 'Nx': float(Nx[0]), 'Nkk': float(Nkk[0]),
         'F_pure': float(Ncc[0] / N[0]), 'F_id': float((Ncc[0] + Nx[0]) / N[0])}
    if boot:
        lp, hp, li, hi_, lc, hc = [], [], [], [], [], []
        for s in SEEDS:
            W = boot_weights(n, np.random.default_rng(s))
            N, Ncc, Nx, Nkk = F(W)
            with np.errstate(invalid='ignore', divide='ignore'):
                fp = Ncc / N; fi = (Ncc + Nx) / N
            lp.append(np.nanpercentile(fp, 2.5)); hp.append(np.nanpercentile(fp, 97.5))
            li.append(np.nanpercentile(fi, 2.5)); hi_.append(np.nanpercentile(fi, 97.5))
            lc.append(np.percentile(Ncc, 2.5)); hc.append(np.percentile(Ncc, 97.5))
        r['F_pure_int'] = seeds_summary(lp, hp); r['F_id_int'] = seeds_summary(li, hi_); r['Ncc_int'] = seeds_summary(lc, hc)
    return r

def eta2(x, grp):
    gm = {}
    tot = ((x - x.mean()) ** 2).sum()
    g = np.asarray(grp)
    ug, inv = np.unique(g, return_inverse=True)
    sums = np.bincount(inv, weights=x); cnt = np.bincount(inv)
    between = (cnt * (sums / cnt - x.mean()) ** 2).sum()
    return between / tot

def bstar(fn, pl, aU, bU):
    """smallest B in 16..256 at which neither line's B-block means are related at the next pairing (index // 2B):
    eta^2 permutation p < .05 (2,000 permutations, default_rng(1), B ascending, MoGe line before Uni line)."""
    rng = np.random.default_rng(1)
    idx = np.array([int(f) for f in fn])
    log = []
    for Bk in [16, 32, 64, 128, 256]:
        related = False
        for name, v in [('MoGe', aU), ('Uni', bU)]:
            blk = idx // Bk
            u, pm = place_means({'x': v}, blk)
            pair = u // 2
            obs = eta2(pm['x'], pair)
            cntge = 0
            for _ in range(2000):
                if eta2(rng.permutation(pm['x']), pair) >= obs:
                    cntge += 1
            p = (1 + cntge) / 2001
            log.append((Bk, name, len(u), round(float(obs), 3), round(p, 4)))
            if p < .05:
                related = True
        if not related:
            return Bk, log
    return 256, log

def main(argc, *argv):
    R = {}
    for feed in ['cut', 'whole']:
        fn, pl, aU, bU, aK, bK = lines(feed)
        R[feed] = {}
        for g in ['t4', 'real', 'photo', 'nyublk16', 'nyublk32', 'nyublk64', 'nyublk128', 'nyublk256', 'nyublk4']:
            R[feed][g] = split(fn, pl, aU, bU, aK, bK, g, boot=(g in ('t4', 'real', 'nyublk16', 'nyublk32', 'nyublk64')))
            print(feed, g, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in R[feed][g].items() if not k.endswith('_int')},
                  {k: (round(R[feed][g][k]['lo'], 3), round(R[feed][g][k]['hi'], 3)) for k in R[feed][g] if k.endswith('_int')}, flush=True)
    fn, pl, aU, bU, aK, bK = lines('cut')
    bs, log = bstar(fn, pl, aU, bU)
    R['Bstar_cutU'] = {'B': bs, 'log': log}
    print('B*', bs, log)
    # calibration groups on NYUv2 (true field of view per photo, X22 frame W cam K)
    fovs = set(round(r['fov_true'], 2) for r in x22() if r['set'] == 'NYUv2' and r['frame'] == 'W' and r['cam'] == 'K')
    R['nyu_calibration_groups'] = len(fovs)
    print('calibration groups NYUv2', len(fovs))
    json.dump(R, open(HERE + '/guess_share_out.json', 'w'), indent=1)
    return 0

if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
