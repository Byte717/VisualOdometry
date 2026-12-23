"""One row per image: family, scene, image, half, p (mean of member ln median depths), v (their sample variance), e (ensemble error), truth median (pack only)."""
import sys, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lib

PUB = ['NYUv2', 'KITTI', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']   # ETH3D comes from the pack
NAMES = {'ARKitScenes-video': 'ARKit', 'Argoverse2': 'AV2'}


def pack_rows():
    out = []
    for d in lib.VIDEO:
        for r in lib.pack(d, 'all'):
            z = r.load()
            with np.errstate(divide='ignore', invalid='ignore'):
                logs = [np.log(z[f'{m}_U'].astype(np.float64)) for m in lib.ENS]
                pm = [float(np.median(x[np.isfinite(x)])) for x in logs]
                ens = lib.ensemble(z)
                pt = [float(np.median(lib.sample(x, z['truth_uvz']))) for x in logs]
                ut = float(np.median(lib.sample(ens, z['truth_uvz'])))
                u = float(np.median(ens[np.isfinite(ens)]))
            uvz = z['truth_uvz']
            out.append(dict(fam='ETH3D' if d == 'eth3d' else NAMES[r['family']], sub=r['family'], scene=r['scene'], image=r['id'], half=r['half'],
                            p=float(np.mean(pm)), v=float(np.var(pm, ddof=1)), u=u, e=lib.err(ens, uvz), lt=float(np.median(np.log(uvz[:, 2]))), pm=pm,
                            ce=centre_err(ens, uvz), p_t=float(np.mean(pt)), v_t=float(np.var(pt, ddof=1)), u_t=ut))
    return out


def centre_err(ens, uvz):
    """e at the 50 truth samples nearest the image centre (stand-in for one focus distance)."""
    i = np.argsort((uvz[:, 0]-.5)**2+(uvz[:, 1]-.5)**2)[:50]
    return lib.err(ens, uvz[i])


def pub_rows():
    P = {m: lib.published(m) for m in lib.ENS+['moge2']}
    H = lib.half_map(); out = []; missing = collections.Counter()
    R = {ds: lib.records('bench/'+ds)['moge2'] for ds in PUB}
    for k in sorted(P['moge2']):
        ds, g, f = k
        if ds not in PUB:
            continue
        es = [P[m].get(k) for m in lib.ENS]
        rec = R[ds].get((f, 'U'))
        if any(x is None for x in es):
            missing[ds, 'member'] += 1; continue
        if rec is None or not np.isfinite(rec['lpm']):
            missing[ds, 'record'] += 1; pm = [np.nan]*4
        else:
            pm = [rec['lpm']+x-P['moge2'][k] for x in es]
        out.append(dict(fam=ds, sub=ds, scene=g, image=f, half=H[ds, g], p=float(np.mean(pm)), v=float(np.var(pm, ddof=1)), u=float(np.mean(pm)), e=float(np.mean(es)),
                        lt=np.nan, pm=pm, ce=np.nan, em2=P['moge2'][k], em2_rec=rec['e_med'] if rec else np.nan))
    return out, missing
