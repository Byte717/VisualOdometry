"""LS2: the truth-free camera channel of the place error the two lines share (RULES.md in this folder). CPU only; stored errors only; no model, map or image is read.
usage (from research_autonomy/): ~/.venvs/orin/bin/python -I experiments/LS2_truthfree_channel/ls2.py [test] > experiments/LS2_truthfree_channel/ls2.out.txt
e = ln(predicted / measured depth), the median of a photo. Lines: MoGe (moge2, metricanything_pointmap), Uni (unidepth_v2, unik3d); a line = mean of its two members, per photo.
c = e_U - e_K (the line's own camera guess; a wrong truth cancels in it). Place means (photos equal), places equal. N = mean(x_a x_b) of the centred place means = Ncc + Nx + Nkk."""
import functools
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f'{ROOT}/code/x22')
import judge as J                                                           # noqa: E402  (X22's loader: public DIMED errors and the whole-photo records)

LINES = (('moge2', 'metricanything_pointmap'), ('unidepth_v2', 'unik3d'))
SETS = ('NYUv2', 'DDAD')
S_TRUTH = {'DDAD': .034, 'NYUv2': .053}                                    # Table 4's truth scatter that alone gives c_place
B_MAIN, B_CTRL, PLANTS, SEED = 10000, 2000, 200, 20261225


@functools.lru_cache(None)
def stores():
    P, ds, pl, scene, lost = J.D.read_public(); fn = np.load(f'{ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str)
    assert lost == 0 and len(fn) == len(ds), 'public errors and the npz must line up'
    return P, ds, pl, fn, J.load(f'{ROOT}/results/x22', ds, fn)


DRY = False


def photos(s: str, feeding: str):
    """Per photo, for the four members: e_U and e_K; the place and the calibration group (DDAD: camera id; NYUv2: one group). Photos with a missing value in any member are dropped from all."""
    if DRY:                                                                # pipeline test on made-up errors (no stored value is read)
        r = np.random.default_rng(len(s)+len(feeding)); n, k = (654, 157) if s == 'NYUv2' else (1000, 50); place = np.sort(r.integers(0, k, n)); sh = r.normal(0, .05, k)[place]; cam = r.normal(0, .04, k)[place]
        E = {(m, c): sh+(cam if c == 'U' else 0)+r.normal(0, .08, n) for L in LINES for m in L for c in 'UK'}; gc = np.array([f'C{i % 4}' for i in range(n)]) if s == 'DDAD' else np.zeros(n, str); return E, place.astype(str), {'camera': gc, 'calib': np.array([f'{g}|{(p // 10) % 4}' for g, p in zip(gc, place)])}, 0
    P, ds, pl, fn, R = stores(); k = np.flatnonzero(ds == s)
    if feeding == 'cut':
        E = {(m, c): np.asarray(P[m+('_withK' if c == 'K' else '')], float)[k] for L in LINES for m in L for c in 'UK'}
    else:
        E = {(m, c): np.array([np.nan if (R.get((m, s, fn[i], 'W', c)) or {}).get('e') is None else R[m, s, fn[i], 'W', c]['e'] for i in k], float) for L in LINES for m in L for c in 'UK'}
    ok = np.all([np.isfinite(v) for v in E.values()], 0)
    cam = np.array([f.split('/')[-1] if s == 'DDAD' else 'one' for f in fn[k]])
    fov = np.array([(R.get(('moge2', s, fn[i], 'W', 'K')) or {}).get('fov_true') for i in k], dtype=object)
    if any(v is None for v in fov):
        raise SystemExit(f'{s}: a photo has no fov_true in the X22 records; the calibration groups cannot be formed')
    group = {'camera': cam, 'calib': np.array([f'{c}|{float(v):.2f}' for c, v in zip(cam, fov)])}
    return {key: v[ok] for key, v in E.items()}, pl[k][ok], {g: x[ok] for g, x in group.items()}, int((~ok).sum())


def place_parts(E: dict, place, group, centring: str, add_u=None, add_both=None):
    """Centred place means of a_U, a_K, b_U, b_K (lines). add_u / add_both: per-photo values added to e_U of every member / to e_U and e_K of every member (controls)."""
    lines = []
    for L in LINES:
        for c in 'UK':
            x = np.mean([E[m, c] for m in L], 0)
            if add_u is not None and c == 'U':
                x = x+add_u
            if add_both is not None:
                x = x+add_both
            if centring in ('camera', 'calib'):                            # remove every group's mean, photo level ('calib' = K-file-proof: camera and true field of view)
                gr = group[centring] if isinstance(group, dict) else group
                for gq in np.unique(gr):
                    x = x-np.where(gr == gq, x[gr == gq].mean(), 0.)
            lines.append(x)
    u, inv = np.unique(place, return_inverse=True); cnt = np.bincount(inv)
    M = np.stack([np.bincount(inv, weights=x)/cnt for x in lines])      # 4 x places: aU, aK, bU, bK
    return M-M.mean(1, keepdims=True)


def split(M: np.ndarray, idx=None) -> dict:
    """N, Ncc, Nx, Nkk, F_id, F_pure for place means M (4 x places), or for redraws idx (draws x places, recentred per draw)."""
    if idx is not None:
        M = M[:, idx]; M = M-M.mean(-1, keepdims=True)
    aU, aK, bU, bK = M; ca, cb = aU-aK, bU-bK
    Ncc, Nx, Nkk = np.mean(ca*cb, -1), np.mean(ca*bK, -1)+np.mean(aK*cb, -1), np.mean(aK*bK, -1); N = Ncc+Nx+Nkk
    with np.errstate(all='ignore'):
        return {'N': N, 'Ncc': Ncc, 'Nx': Nx, 'Nkk': Nkk, 'F_id': (Ncc+Nx)/N, 'F_pure': Ncc/N, 'c_place': 2*N/(np.mean(aU*aU, -1)+np.mean(bU*bU, -1)),
                'c_place_cam': 2*Ncc/(np.mean(aU*aU, -1)+np.mean(bU*bU, -1))}


def interval(v: np.ndarray) -> tuple:
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def cell(s: str, feeding: str, centring: str, rng: np.random.Generator) -> dict:
    E, place, group, dropped = photos(s, feeding); M = place_parts(E, place, group, centring); n = M.shape[1]
    point = {k: float(v) for k, v in split(M).items()}; boot = split(M, rng.integers(0, n, (B_MAIN, n)))
    out = {'set': s, 'feeding': feeding, 'centring': centring, 'photos': len(place), 'dropped': dropped, 'places': n, 'groups': len(np.unique(group[centring])) if centring in group else 1, 'point': point, 'ci': {k: interval(v) for k, v in boot.items()}}
    N = point['N']
    if not N > 0:
        out['controls'] = 'N <= 0: no shared place error to split; cell not readable'; return out
    u, inv = np.unique(place, return_inverse=True); ok_power = rec = 0; ratios = []; truth = []; neg = 0
    for _ in range(PLANTS):                                                # positive control (power), on a null version: the Uni camera parts permuted across places, then a shared
        Mn = M.copy(); Mn[2] = M[3]+(M[2]-M[3])[rng.permutation(n)]            # camera misjudgment (var .25 N, centred) added to both lines' U at place level
        d = rng.normal(0, np.sqrt(.25*N), n); d = d-d.mean(); Mp = Mn.copy(); Mp[0] += d; Mp[2] += d; ip = rng.integers(0, n, (B_CTRL, n))
        bp = split(Mp, ip); real = float(np.mean(d*d))
        ok_power += interval(bp['Ncc'])[0] > 0; ratios.append((float(split(Mp)['Ncc'])-float(split(Mn)['Ncc']))/real)
    for _ in range(PLANTS):                                                # truth-path control: t ~ N(0, S^2) per place into e_U and e_K of all four members
        t = rng.normal(0, S_TRUTH[s], len(u)); Mt = place_parts(E, place, group, centring, add_both=-t[inv]); it = rng.integers(0, n, (B_CTRL, n))
        tv = float(np.var(Mt[1]-M[1])); pred = point['F_id']*N/(N+tv); bo = split(M, it)            # prediction: each redraw's own var(t) added to its N (same redraws)
        tb = (Mt[1]-M[1])[it]; tvb = np.var(tb-tb.mean(-1, keepdims=True), -1)
        truth.append((interval(split(Mt, it)['F_id'])[1], interval((bo['Ncc']+bo['Nx'])/(bo['N']+tvb))[1], float(split(Mt)['F_id']), pred))
    for _ in range(PLANTS):                                                # negative control: the Uni line's camera parts permuted across places
        perm = rng.permutation(n); Mn = M.copy(); cb = (M[2]-M[3])[perm]; Mn[2] = M[3]+cb
        lo, hi = interval(split(Mn, rng.integers(0, n, (B_CTRL, n)))['Ncc']); neg += lo <= 0 <= hi
    r = np.array(ratios); tr = np.array(truth)
    out['controls'] = {'power: Ncc lower > 0 in plants': ok_power/PLANTS, 'power: median recovered share of the plant': float(np.nanmedian(r)),
                       'power passes (>= .80 and within +-20%)': bool(ok_power/PLANTS >= .8 and .8 <= np.nanmedian(r) <= 1.2),
                       'truth path: median ratio of planted F_id upper end to the predicted one': float(np.median(tr[:, 0]/tr[:, 1])), 'truth path: median ratio of planted F_id to the predicted one': float(np.median(tr[:, 2]/tr[:, 3])),
                       'truth path passes (median ratio of upper ends within +-20%)': bool(.8 <= np.median(tr[:, 0]/tr[:, 1]) <= 1.2),
                       'negative: Ncc interval covers 0': neg/PLANTS, 'negative passes (>= .90)': bool(neg/PLANTS >= .9)}
    return out


def unit_test() -> bool:
    """Ncc does not change when a truth error is added to e_U and e_K alike (an identity); N = Ncc + Nx + Nkk."""
    rng = np.random.default_rng(1); place = np.repeat(np.arange(30), 5); group = np.zeros(150, str)
    E = {(m, c): rng.normal(0, .1, 150) for L in LINES for m in L for c in 'UK'}; t = rng.normal(0, .05, 30)[place]
    A, B = split(place_parts(E, place, group, 'set')), split(place_parts(E, place, group, 'set', add_both=t))
    return abs(A['Ncc']-B['Ncc']) < 1e-12 and abs(A['N']-(A['Ncc']+A['Nx']+A['Nkk'])) < 1e-12


def marks(cells: list) -> dict:
    """RULES section 4 (after the review). Primary cells: calibration-group centring ('calib'), both feedings, NYUv2 and DDAD.
    DDAD is exempt from PASS only if, in a cell with N > 0, its power control fails while its truth-path and negative controls pass in both cells; any other DDAD failure makes PASS impossible."""
    prim = {(c['set'], c['feeding']): c for c in cells if c['centring'] == 'calib'}; read = {}
    for s in SETS:
        cs = [prim[(s, f)] for f in ('cut', 'whole')]; ctl = [c['controls'] if isinstance(c.get('controls'), dict) else None for c in cs]
        defined = all(x is not None for x in ctl)
        power = defined and all(x['power passes (>= .80 and within +-20%)'] for x in ctl)
        other = defined and all(x['truth path passes (median ratio of upper ends within +-20%)'] and x['negative passes (>= .90)'] for x in ctl)
        pas = all(c['ci']['Ncc'][0] > 0 and c['point']['F_id'] >= .25 for c in cs)
        kil = all(c['ci']['F_id'][1] < .10 or c['ci']['Ncc'][1] < .05*c['point']['N'] for c in cs)
        read[s] = {'readable': power and other, 'exempt': s == 'DDAD' and defined and other and not power, 'power': power, 'other controls': other, 'N > 0 in both cells': defined, 'pass': pas, 'kill': kil}
    if not read['NYUv2']['readable']:
        word = 'NOT SHOWN (NYUv2 not readable: a control failed or N <= 0)'
    elif not (read['DDAD']['readable'] or read['DDAD']['exempt']):
        word = 'NOT SHOWN (DDAD failed a control other than power, or N <= 0: PASS impossible)'
    elif read['NYUv2']['pass'] and (read['DDAD']['exempt'] or read['DDAD']['pass']):
        word = 'PASS' + (' (DDAD not readable: power control failed)' if read['DDAD']['exempt'] else '') + "; at Table 4's places, PU1 units pending"
    elif read['NYUv2']['kill'] and read['DDAD']['readable'] and read['DDAD']['kill']:
        word = 'KILL'
    else:
        word = 'NOT SHOWN'
    return {'per set': read, 'word': word}


def marks_test() -> bool:
    """The DDAD exemption applies only to a power failure with the other controls passing."""
    def c(s, f, power, other, Ncc_lo=.001, F=.3):
        return {'set': s, 'feeding': f, 'centring': 'calib', 'point': {'F_id': F, 'N': .01}, 'ci': {'Ncc': (Ncc_lo, .01), 'F_id': (.1, .5)},
                'controls': {'power passes (>= .80 and within +-20%)': power, 'truth path passes (median ratio of upper ends within +-20%)': other, 'negative passes (>= .90)': other}}
    ok = lambda dd_power, dd_other: marks([c('NYUv2', f, True, True) for f in ('cut', 'whole')]+[c('DDAD', f, dd_power, dd_other, -1) for f in ('cut', 'whole')])['word']
    return ok(False, True).startswith('PASS') and ok(True, False).startswith('NOT SHOWN') and ok(False, False).startswith('NOT SHOWN') and ok(True, True) == 'NOT SHOWN'


def main(argc: int, *argv: str) -> int:
    global DRY
    if argc > 1 and argv[1] == 'test':
        print('unit test (Ncc unchanged by a truth error; N = sum of parts):', unit_test(), '| marks test:', marks_test()); return 0
    if argc > 1 and argv[1] == 'dry':
        DRY = True; print('DRY RUN on made-up errors: tests the pipeline only')
    print('LS2: truth-free camera channel of the shared place error. Rules: RULES.md. Places as Table 4; lines as Table 4; 10,000 place redraws (controls: 2,000 per plant, 200 plants).')
    print('unit test:', 'pass' if unit_test() else 'FAIL', '| marks test:', 'pass' if marks_test() else 'FAIL'); rng = np.random.default_rng(SEED); cells = []
    for s in SETS:
        for feeding in ('cut', 'whole'):
            for centring in ('set', 'camera', 'calib'):
                if centring == 'camera' and s == 'NYUv2':
                    continue                                               # one camera: equals set centring
                c = cell(s, feeding, centring, rng)
                cells.append(c); p, ci = c['point'], c['ci']
                print(f"\n{s}, {feeding}, centred by {centring}: {c['photos']} photos ({c['dropped']} dropped), {c['places']} places, {c['groups']} groups")
                for k in ('N', 'Ncc', 'Nx', 'Nkk', 'F_id', 'F_pure', 'c_place', 'c_place_cam'):
                    print(f'  {k:11s} {p[k]:+.5f} [{ci[k][0]:+.5f}, {ci[k][1]:+.5f}]')
                print('  controls:', json.dumps(c['controls']) if isinstance(c['controls'], dict) else c['controls'])
    m = marks(cells); print('\nMARKS:', json.dumps(m['per set'])); print('VERDICT:', m['word'])
    if not DRY:
        json.dump({'cells': cells, 'marks': m}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ls2.json'), 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
