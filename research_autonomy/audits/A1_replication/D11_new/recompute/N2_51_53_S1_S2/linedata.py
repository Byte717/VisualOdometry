"""Per-photo line errors (MoGe line, Uni line) per set and condition, with place groupings."""
import numpy as np
from data import *

MOGE = ['moge2', 'metricanything_pointmap']
UNI = ['unidepth_v2', 'unik3d']

def _units(setname, fn, pl, grouping):
    if grouping == 't4':
        return [table4_place(setname, f, p) for f, p in zip(fn, pl)]
    if grouping == 'photo':
        return list(fn)
    if grouping == 'real':
        if setname == 'NYUv2':
            d = nyu_rooms(); m = dict(zip(d['photos'], d['room_id']))
            return [str(m[int(f)]) for f in fn]
        if setname == 'DDAD':
            f2s, _ = ddad_scene_of_step(); grp, _ = ddad_drive_groups()
            return [str(grp[f2s(ddad_step(f))]) for f in fn]
        if setname == 'DIODE':
            return ['/'.join(p.split('/')[:2]) for p in pl]
        return [table4_place(setname, f, p) for f, p in zip(fn, pl)]
    if grouping.startswith('nyublk'):  # NYUv2 index // B
        Bk = int(grouping[6:])
        assert setname == 'NYUv2'
        return [str(int(f) // Bk) for f in fn]
    raise ValueError(grouping)

def photo_errors(setname, cond, models, rellis_file='rellis'):
    """returns fn, pl (store place labels), dict model->per-photo e. cond in cutU, cutK, wholeU, wholeK"""
    cam = cond[-1]
    feed = cond[:-1]
    if setname in SETS7:
        fn, _, pl = published(setname, 'moge2')
        out = {}
        if feed == 'cut' or setname == 'DIODE':
            for m in models:
                run = m if cam == 'U' else m + '_withK'
                f2, e, _ = published(setname, run)
                assert (f2 == fn).all()
                out[m] = e
        else:
            for m in models:
                w = x22_whole(setname, m, cam)
                out[m] = np.array([w[f][0] for f in fn])
        return fn, pl, out
    else:
        assert feed == 'cut'
        ref = gate1_arm(setname, 'moge2/U', rellis_file)
        ids = sorted(ref)
        fn = np.array(ids); pl = np.array([ref[i][1] for i in ids])
        out = {}
        for m in models:
            arm = m + '/' + cam
            w = gate1_arm(setname, arm, rellis_file)
            out[m] = np.array([w[i][0] for i in ids])
        return fn, pl, out

def line_places(setname, cond, grouping='t4', rellis_file='rellis'):
    fn, pl, e = photo_errors(setname, cond, MOGE + UNI, rellis_file)
    a = (e[MOGE[0]] + e[MOGE[1]]) / 2
    b = (e[UNI[0]] + e[UNI[1]]) / 2
    units = _units(setname, fn, pl, grouping) if setname in SETS7 else list(pl)
    from lib import place_means
    u, pm = place_means({'a': a, 'b': b}, units)
    return pm['a'], pm['b'], len(u)
