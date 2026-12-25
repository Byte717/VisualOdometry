"""Shared loaders for the N8_tableS8_b blind recomputation (written by the replicator)."""
import gzip, json, os
import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
NPZ = RA + '/results/dimed_errors/errors_44runs.npz'
X22 = RA + '/results/x22/records.jsonl.gz'
X20 = RA + '/experiments/X20_ddad_second_truth'
PRIV = '/private/tmp/claude-501/s/183973490038/scratchpad/pu1_private'  # room/type ids (not copied)
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
CONST = 0.0407

_z = np.load(NPZ, allow_pickle=False)
E = _z['E']; RUNS = [str(r) for r in _z['runs']]; DS = _z['ds'].astype(str); PL = _z['pl'].astype(str); FN = _z['fn'].astype(str)
RIDX = {r: i for i, r in enumerate(RUNS)}


def ddad_step(f):
    return int(f.split('/')[1])


def _ddad_scene_maps():
    sl = json.load(open(X20 + '/scene_list.json'))['scenes']
    firsts = [(s['first'], s['scene']) for s in sl]
    firsts.sort()
    sd = json.load(open(X20 + '/scene_drives.json'))
    grp = {s['scene']: s['drive_group'] for s in sd['scenes']}
    def scene_of(step):
        best = None
        for f, sc in firsts:
            if f <= step:
                best = sc
        return best
    return scene_of, grp


SCENE_OF, DRIVE_GROUP = _ddad_scene_maps()
DUP = ('val/001879/CAMERA_05', 'val/000148/CAMERA_05')


def unit_labels(set_name, fns, unit):
    """Place label per photo for a set. unit in paper,rooms,x2,x4,largest,scenes,drives,x4lit,scenes_lit."""
    fns = list(fns)
    if set_name == 'NYUv2':
        n = np.array([int(f) for f in fns])
        if unit == 'paper':
            return n // 8
        if unit == 'x2':
            return n // 16
        if unit in ('x4', 'x4lit'):
            return n // 32
        if unit == 'largest':
            return n // 256
        if unit in ('rooms', 'scenes', 'drives', 'scenes_lit'):
            r = json.load(open(PRIV + '/nyu_room_ids.json'))
            m = dict(zip(r['photos'], r['room_id']))
            return np.array([m[int(f)] for f in fns])
        raise ValueError(unit)
    if set_name == 'DDAD':
        # PU1 rule: in alternative maps the duplicate photo gets the unit of val/000148/CAMERA_05
        def eff(f, alt):
            if alt and f == DUP[0]:
                return DUP[1]
            return f
        alt = unit not in ('paper', 'x4lit', 'scenes_lit')
        steps = np.array([ddad_step(eff(f, alt)) for f in fns])
        if unit == 'paper':
            return steps // 80
        if unit == 'x2':
            return steps // 160
        if unit in ('x4', 'x4lit'):
            return steps // 320
        if unit == 'largest':
            return steps // 320
        if unit in ('scenes', 'scenes_lit'):
            return np.array([int(SCENE_OF(s)) for s in steps])
        if unit == 'drives':
            return np.array([DRIVE_GROUP[SCENE_OF(s)] for s in steps])
        if unit == 'rooms':  # 'rooms' run = NYUv2 rooms + DDAD scenes
            return np.array([int(SCENE_OF(s)) for s in steps])
        raise ValueError(unit)
    # other sets: stored place labels
    m = DS == set_name
    lab = dict(zip(FN[m], PL[m]))
    return np.array([lab[f] for f in fns])


def dense(lab):
    u, inv = np.unique(lab, return_inverse=True)
    return inv, len(u)


def npz_set(set_name, runs):
    m = DS == set_name
    cols = [RIDX[r] for r in runs]
    return FN[m], E[m][:, cols]


_x22 = None


def x22_whole(cam):
    """dict set -> (fns, {model: e array}) for frame W and camera cam (U or K)."""
    global _x22
    if _x22 is None:
        rec = {}
        with gzip.open(X22, 'rt') as f:
            for line in f:
                r = json.loads(line)
                if r['frame'] != 'W' or r['cam'] not in ('U', 'K'):
                    continue
                rec[(r['set'], r['cam'], r['model'], r['id'])] = (r['e'], r['place'])
        _x22 = rec
    return _x22


def whole_set(set_name, cam, models):
    """Whole photos: x22 W for six sets; DIODE from the published runs (loader changes nothing there)."""
    if set_name == 'DIODE':
        suf = '' if cam == 'U' else '_withK'
        return npz_set('DIODE', [m + suf for m in models])
    rec = x22_whole(cam)
    m = DS == set_name
    fns = FN[m]
    out = np.full((len(fns), len(models)), np.nan)
    for j, mod in enumerate(models):
        for i, f in enumerate(fns):
            v = rec.get((set_name, cam, mod, f))
            if v is not None:
                out[i, j] = v[0]
    assert not np.isnan(out).any(), (set_name, cam, models)
    return fns, out


def place_means(vals, inv, S):
    """vals: (n, k) -> (S, k) means over photos of each place (photos equal)."""
    s = np.zeros((S, vals.shape[1]))
    np.add.at(s, inv, vals)
    c = np.bincount(inv, minlength=S).astype(float)
    return s / c[:, None]


def draws(rng, S, B):
    return rng.multinomial(S, np.full(S, 1.0 / S), size=B).astype(float)


def pct(x, q=(2.5, 97.5)):
    return np.percentile(x, q)


def summarize_seeds(los, his):
    los = np.array(los); his = np.array(his)
    return float(los.mean()), float(his.mean()), float(los.std(ddof=1)), float(his.std(ddof=1))


def exact_multisets(S):
    """All multisets of size S from S places: counts (K,S) and integer multiplicities summing to S**S."""
    from itertools import combinations_with_replacement
    from math import factorial
    rows = []; mult = []
    for comb in combinations_with_replacement(range(S), S):
        c = np.bincount(comb, minlength=S)
        rows.append(c)
        m = factorial(S)
        for k in c:
            m //= factorial(int(k))
        mult.append(m)
    return np.array(rows, float), np.array(mult, dtype=np.int64)


def exact_pcts(vals, mult):
    x = np.repeat(vals, mult)
    out = {}
    for meth in ('linear', 'lower', 'higher', 'nearest', 'midpoint'):
        lo, hi = np.percentile(x, [2.5, 97.5], method=meth)
        out[meth] = (float(lo), float(hi))
    return out
