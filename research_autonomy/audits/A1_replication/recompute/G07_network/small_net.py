"""Small size network (Block D, 849 training places): per-photo records copied from iLab
(/common/users/$USER/vo/blockD.tar -> ilab_blockD/). 'Worse than MoGe-2' = -gain.

Primary reading: places = the scene field stored in the Block D records (the 'older, finer' places;
R2 PROTOCOL Amendment 4: 'scene bootstrap where scene names exist'); photos equal within place,
places within set, sets equal; three starts combined per photo as the mean of |e|.
"""
import sys
import json
import numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G07_network')
from common import HERE, SETS7, load_blockD, SetData, A_point, gain, boot_interval


def main(argc, *argv):
    D = load_blockD()
    out = {}
    noD = [s for s in SETS7 if s != 'DIODE']

    def run(sets, place_key='fine', comb='meanabs', interval=True, photo_equal=False):
        if photo_equal:
            sds = {s: SetData(D[s]['ids']) for s in sets}  # every photo its own place = photos equal
        else:
            sds = {s: SetData(D[s][place_key]) for s in sets}
        mv, rv = [], []
        for s in sets:
            en = D[s]['e_new']
            if comb == 'meanabs':
                mv.append(np.abs(en).mean(axis=0))
            elif comb == 'absmean':
                mv.append(np.abs(en.mean(axis=0)))
            else:
                mv.append(np.abs(en[int(comb)]))
            rv.append(np.abs(D[s]['e_old']))
        sdl = [sds[s] for s in sets]
        r = dict(worse=-float(gain(A_point(sdl, mv), A_point(sdl, rv))),
                 places={s: sds[s].P for s in sets})
        if interval:
            if photo_equal:
                bsd = [SetData(D[s][place_key]) for s in sets]
                # photos-equal point, scene redraw: weights within a place are photo counts
                lo, lo_sd, hi, hi_sd = boot_photo_equal(bsd, mv, rv)
            else:
                lo, lo_sd, hi, hi_sd = boot_interval(sdl, mv, rv)
            # convert gain interval to 'worse' sign
            r.update(lo=-hi, lo_sd=hi_sd, hi=-lo, hi_sd=lo_sd, n_seeds=10, B=1000)
        return r

    out['primary_7'] = run(SETS7)
    out['primary_noDIODE'] = run(noD, interval=False)
    out['alt_sec31_places_7'] = run(SETS7, place_key='places')
    out['alt_sec31_places_noDIODE'] = run(noD, place_key='places', interval=False)
    out['alt_photos_equal_scene_redraw_7'] = run(SETS7, photo_equal=True)
    out['alt_photos_equal_noDIODE'] = run(noD, photo_equal=True, interval=False)
    for c in ['absmean', '0', '1', '2']:
        out['alt_seedcomb_%s_7' % c] = run(SETS7, comb=c, interval=False)
        out['alt_seedcomb_%s_noDIODE' % c] = run(noD, comb=c, interval=False)
    json.dump(out, open(HERE + 'out_small.json', 'w'), indent=1)
    for k, v in out.items():
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
    return 0


def boot_photo_equal(sds, mv, rv, n_seeds=10, B=1000):
    """Photos equal within a set, scenes redrawn: set error = sum of drawn place sums / drawn photos."""
    los, his = [], []
    for k in range(n_seeds):
        rng = np.random.default_rng(9000 + k)
        am = np.zeros(B)
        ar = np.zeros(B)
        for sd, m, r in zip(sds, mv, rv):
            ix = rng.integers(0, sd.P, size=(B, sd.P))
            sm = np.bincount(sd.pc, weights=m, minlength=sd.P)
            sr = np.bincount(sd.pc, weights=r, minlength=sd.P)
            n = sd.cnt
            am += sm[ix].sum(1) / n[ix].sum(1)
            ar += sr[ix].sum(1) / n[ix].sum(1)
        g = 100 * (1 - am / ar)
        lo, hi = np.percentile(g, [2.5, 97.5])
        los.append(lo)
        his.append(hi)
    return float(np.mean(los)), float(np.std(los, ddof=1)), float(np.mean(his)), float(np.std(his, ddof=1))


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
