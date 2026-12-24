"""camera-1 Test A and contrarian-3 framing, saved data only. usage: python test.py dev|judge"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lib  # noqa: E402

PUB = lib.ENS


def logtan(fov):
    return float(np.log(np.tan(np.radians(fov)/2)))


def load_pack(half):
    """Per image: exact ensemble e (U and K maps) and each member's focal error d = ln(f_pred/f_true)."""
    out = []
    for ds in lib.VIDEO:
        R = lib.records(ds)
        for row in lib.pack(ds, half):
            z = row.load(); i = row['id']
            r = dict(key=(row['family'], row['scene'], i), ds=ds, e=lib.err(lib.ensemble(z, 'U'), z['truth_uvz']), eK=lib.err(lib.ensemble(z, 'K'), z['truth_uvz']))
            r['d'], r['dK'], r['gtlog'] = {}, {}, None
            for m in lib.ENS:
                u, k = R[m][i, 'U'], R[m][i, 'K']
                r['d'][m] = logtan(u['fov_gt'])-logtan(u['fov']); r['dK'][m] = k['e_med']-u['e_med']; r['fov_gt'] = u['fov_gt']
            out.append(r)
    # camera type: dataset, ARKit split at 55 deg true horizontal fov (two orientations/set-ups)
    sc = collections.defaultdict(list)
    for r in out:
        sc[r['key'][1]].append(r['fov_gt'])
    for r in out:
        r['cam'] = r['ds'] + ('' if r['ds'] != 'arkv' else ('-wide' if np.median(sc[r['key'][1]]) > 55 else '-narrow'))
    return out


def scene_means(items):
    """items: (cam, scene, value) -> {cam: {scene: mean}}"""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for c, s, v in items:
        by[c][s].append(v)
    return {c: {s: float(np.mean(v)) for s, v in S.items()} for c, S in by.items()}


def others(M, cam, scene):
    v = [x for s, x in M[cam].items() if s != scene]
    assert v, (cam, scene)
    return float(np.mean(v))


def datasets_gain(base, new, draws=2000):
    """Kill metric of camera-1: mean of the ETH3D gain (indoor and outdoor errors averaged) and the ARKit gain."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for k in base:
        by[k[0]][k[1]].append((abs(base[k]), abs(new[k])))
    A = {f: np.array([np.mean(v, 0) for v in S.values()]) for f, S in by.items()}
    rng = np.random.default_rng(0)
    B = {f: a[rng.integers(0, len(a), (draws, len(a)))].mean(1) for f, a in A.items()}

    def g(M):
        eth = (M['ETH3D-indoor']+M['ETH3D-outdoor'])/2; ark = M['ARKitScenes-video']
        ge, ga = 100*(1-eth[..., 1]/eth[..., 0]), 100*(1-ark[..., 1]/ark[..., 0])
        return (ge+ga)/2, ge, ga
    p, ge, ga = g({f: a.mean(0) for f, a in A.items()})
    return dict(gain_pct=float(p), ci=[float(x) for x in np.percentile(g(B)[0], [2.5, 97.5])], eth3d=float(ge), arkit=float(ga))


def camera1(P, half):
    res = {}
    base = {r['key']: r['e'] for r in P}
    split, coupling = {}, {}
    M = {}
    for m in lib.ENS:
        M[m] = scene_means([(r['cam'], r['key'][1], r['d'][m]) for r in P])
        # (i) mean d^2 = camera-mean bias^2 + rest (between and within scene), scenes weighted equally
        sq = scene_means([(r['cam'], r['key'][1], r['d'][m]**2) for r in P])
        split[m] = {c: dict(mean_d=float(np.mean(list(S.values()))), mean_d2=float(np.mean(list(sq[c].values()))),
                            bias_share=float(np.mean(list(S.values()))**2/np.mean(list(sq[c].values()))), scenes=len(S)) for c, S in M[m].items()}
        # does the member's depth really move with focal? slope of (e_K - e_U) on -d
        x, y = np.array([-r['d'][m] for r in P]), np.array([r['dK'][m] for r in P])
        coupling[m] = dict(slope=float(np.polyfit(x, y, 1)[0]), corr=float(np.corrcoef(x, y)[0, 1]))
    new = {r['key']: r['e']+float(np.mean([others(M[m], r['cam'], r['key'][1])-r['d'][m] for m in lib.ENS])) for r in P}
    orac = {r['key']: r['e']+float(np.mean([-r['d'][m] for m in lib.ENS])) for r in P}
    trueK = {r['key']: r['eK'] for r in P}
    for name, n, note in [('same_camera', new, 'Test A'), ('oracle_focal_arithmetic', orac, 'control: d replaced by 0 (true focal, same shift rule)'), ('true_focal_maps', trueK, 'control: real K-regime maps')]:
        score = lib.judge('camera-1', base, n, note) if half == 'judge' else lib.compare(base, n)
        res[name] = dict(score=score, datasets=datasets_gain(base, n))
    res['focal_split'] = split; res['coupling'] = coupling
    return res


def published_approx(half):
    """Seven benchmarks: mean of the four members' per-image e (an approximation of the ensemble, not the map average)."""
    R = {m: lib.published(m) for m in PUB+['moge2']}
    H = lib.half_map()
    keys = set.intersection(*[set(v) for v in R.values()])
    dropped = {m: len(v)-len(keys) for m, v in R.items()}
    keys = sorted(k for k in keys if H[k[:2]] == half)
    E = {m: {k: R[m][k] for k in keys} for m in R}
    E['mean4'] = {k: float(np.mean([R[m][k] for m in PUB])) for k in keys}
    return E, dropped


def remove_constant(e, cam):
    """Leave-scene-out camera-mean e subtracted (diagnostic, uses truth of the other scenes)."""
    M = scene_means([(cam[k], k[1], v) for k, v in e.items()])
    return {k: v-others(M, cam[k], k[1]) for k, v in e.items()}


def decompose(e, cam):
    """Share of mean e^2 that is a constant per camera: camera macro of mu^2 over camera macro of E[e^2], scenes weighted equally."""
    M = scene_means([(cam[k], k[1], v) for k, v in e.items()])
    S = scene_means([(cam[k], k[1], v*v) for k, v in e.items()])
    mu = {c: float(np.mean(list(x.values()))) for c, x in M.items()}
    tot = {c: float(np.mean(list(x.values()))) for c, x in S.items()}
    share = float(np.mean([mu[c]**2 for c in mu])/np.mean(list(tot.values())))
    # mu^2 is biased up by the sampling variance of the camera mean (var of scene means / scene count)
    noise = [np.var(list(x.values()), ddof=1)/len(x) for x in M.values()]
    deb = float(max(0., np.mean([mu[c]**2 for c in mu])-np.mean(noise))/np.mean(list(tot.values())))
    return mu, tot, share, deb


def interaction(mu_by_model):
    cams = sorted(mu_by_model[PUB[0]])
    X = np.array([[mu_by_model[m][c] for c in cams] for m in PUB])
    I = X-X.mean(0)-X.mean(1, keepdims=True)+X.mean()
    dof = (X.shape[0]-1)*(X.shape[1]-1)
    return dict(model_x_camera_sd=float(np.sqrt((I**2).sum()/dof)), camera_sd=float(X.mean(0).std(ddof=1)), model_sd=float(X.mean(1).std(ddof=1)), cameras=cams)


def contrarian3(P, half):
    res = {}
    E, dropped = published_approx(half)
    cam = {k: k[0] for k in E['mean4']}
    res['published_dropped_by_intersection'] = dropped
    res['images'] = len(cam)
    res['scenes'] = dict(collections.Counter(c for c, _ in {(k[0], k[1]) for k in cam}))
    mus = {}
    res['per_model'] = {}
    for m, e in E.items():
        mu, tot, share, deb = decompose(e, cam)
        mus[m] = mu
        n = remove_constant(e, cam)
        res['per_model'][m] = dict(mu=mu, mean_sq=tot, constant_share=share, constant_share_debiased=deb, abs_e_removal=lib.compare(e, n))
    res['two_way_four_members'] = interaction(mus)
    # same camera, different content: does the constant agree?
    sub = collections.defaultdict(list)
    for k, v in E['mean4'].items():
        if k[0] == 'DIODE':
            sub['DIODE/'+k[1].split('/')[0], k[1]].append(v)
    agg = collections.defaultdict(list)
    for (c, _), v in sub.items():
        agg[c].append(np.mean(v))
    res['same_camera_other_content'] = {c: dict(mu=float(np.mean(v)), scenes=len(v)) for c, v in agg.items()}
    base = E['mean4']; new = remove_constant(base, cam)
    res['benchmarks_mean4'] = lib.judge('contrarian-3', base, new, 'per-camera constant removed, seven benchmarks, mean of four members') if half == 'judge' else lib.compare(base, new)
    pb = {r['key']: r['e'] for r in P}; pc = {r['key']: r['cam'] for r in P}; pn = remove_constant(pb, pc)
    res['pack_ensemble'] = lib.judge('contrarian-3', pb, pn, 'control: per-camera constant removed, exact ensemble on pack') if half == 'judge' else lib.compare(pb, pn)
    mu, tot, share, deb = decompose(pb, pc)
    res['pack_decomposition'] = dict(mu=mu, mean_sq=tot, constant_share=share, constant_share_debiased=deb)
    mu_f = decompose(pb, {r['key']: r['key'][0] for r in P})[0]
    res['pack_family_mu'] = mu_f
    return res


def main(argc, *argv):
    half = argv[1]
    assert half in ('dev', 'judge')
    P = load_pack(half)
    out = dict(half=half, pack_images=len(P), pack_scenes=dict(collections.Counter(c for c, _ in {(r['cam'], r['key'][1]) for r in P})),
               camera1=camera1(P, half), contrarian3=contrarian3(P, half))
    (HERE/f'{half}.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    sys.exit(main(len(argv), *argv))
