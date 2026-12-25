"""Shared loaders and estimators for the G07_network blind recomputation (audit A1).

Written by the replicator; reads only raw per-unit records.
"""
import json
import re
import itertools
import collections
import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'
HERE = RA + 'audits/A1_replication/recompute/G07_network/'
SETS7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
LATER = ['ZEDD', 'RELLIS-3D', 'FIORD']
SEEDS = ['b0', 'b1', 'b2']


def place_of(s, pid, scene_field=None):
    """Places of section 3.1: NYUv2 blocks of 8 photo numbers, DDAD blocks of 80
    frame numbers, DIODE scans, iBims-1 single photos, HAMMER scenes,
    KITTI drives, ETH3D scenes; ZEDD photos; RELLIS-3D and FIORD stored scene."""
    if s == 'NYUv2':
        return 'b%d' % (int(pid) // 8)
    if s == 'DDAD':
        return 'b%d' % (int(re.search(r'/(\d+)/', pid).group(1)) // 80)
    if s == 'DIODE':
        return re.search(r'(scene_\d+/scan_\d+)', pid).group(1)
    if s == 'iBims-1':
        return pid
    if s == 'HAMMER':
        return pid.split('/')[0].split('_')[0]
    if s == 'KITTI':
        return pid.split('/')[0]
    if s == 'ETH3D':
        return pid.split('/')[0]
    if s == 'ZEDD':
        return pid
    return scene_field


def own_place(s, pid):
    """S5 variant: NYUv2 and DDAD photos count as their own places."""
    if s in ('NYUv2', 'DDAD'):
        return pid
    return place_of(s, pid)


def load_panel(panel='panel'):
    """Per photo: MoGe-2 own run error e_old (identical in all files), network
    errors e_new for the three starts b0, b1, b2."""
    out = {}
    for s in SETS7 + LATER:
        recs = {}
        for b in SEEDS:
            recs[b] = [json.loads(l) for l in open(RA + 'results/r4_C1/runs/%s/%s/%s.jsonl' % (b, panel, s))]
        ids = [r['id'] for r in recs['b0']]
        for b in SEEDS:
            assert [r['id'] for r in recs[b]] == ids
        e_old = np.array([r['e_old'] for r in recs['b0']])
        for b in SEEDS:
            assert np.array_equal(e_old, np.array([r['e_old'] for r in recs[b]]))
        e_new = np.array([[r['e_new'] for r in recs[b]] for b in SEEDS])
        places = [place_of(s, r['id'], r['scene']) for r in recs['b0']]
        out[s] = dict(ids=ids, e_old=e_old, e_new=e_new, places=places,
                      fine=[r['scene'] for r in recs['b0']])
    return out


def load_blockD():
    out = {}
    for s in SETS7:
        recs = {}
        for b in ['s0', 's1', 's2']:
            recs[b] = [json.loads(l) for l in open(HERE + 'ilab_blockD/results/blockD/%s/%s.jsonl' % (b, s))]
        ids = [r['id'] for r in recs['s0']]
        for b in recs:
            assert [r['id'] for r in recs[b]] == ids
        e_old = np.array([r['e_old'] for r in recs['s0']])
        for b in recs:
            assert np.allclose(e_old, [r['e_old'] for r in recs[b]])
        e_new = np.array([[r['e_new'] for r in recs[b]] for b in ['s0', 's1', 's2']])
        out[s] = dict(ids=ids, e_old=e_old, e_new=e_new,
                      places=[place_of(s, i, r['scene']) for i, r in zip(ids, recs['s0'])],
                      fine=[r['scene'] for r in recs['s0']])
    return out


def load_published(run='moge2'):
    z = np.load(RA + 'results/dimed_errors/errors_44runs.npz', allow_pickle=False)
    runs = list(z['runs'])
    E = z['E'][:, runs.index(run)]
    ds, fn = z['ds'], z['fn']
    out = {}
    for s in SETS7:
        m = ds == s
        ids = list(fn[m])
        out[s] = dict(ids=ids, e=E[m], places=[place_of(s, i) for i in ids],
                      own_places=[own_place(s, i) for i in ids])
    return out


def codes(labels):
    u = {}
    return np.array([u.setdefault(l, len(u)) for l in labels]), len(u)


class SetData:
    """One set: photo->place codes and the per-photo weights 1/(n_places * n_photos_in_place)."""

    def __init__(self, places):
        self.pc, self.P = codes(places)
        self.cnt = np.bincount(self.pc, minlength=self.P).astype(float)

    def place_means(self, v):
        return np.bincount(self.pc, weights=v, minlength=self.P) / self.cnt

    def photo_w(self):
        return 1.0 / (self.P * self.cnt[self.pc])


def A_point(setdatas, vals):
    """Sets equal, places equal within set, photos equal within place."""
    return np.mean([sd.place_means(v).mean() for sd, v in zip(setdatas, vals)])


def draw_idx(rng, setdatas, B):
    return [rng.integers(0, sd.P, size=(B, sd.P)) for sd in setdatas]


def A_boot(setdatas, vals, idxs):
    """Per draw: mean over sets of the mean of drawn place means."""
    per = [sd.place_means(v)[ix].mean(axis=1) for sd, v, ix in zip(setdatas, vals, idxs)]
    return np.mean(per, axis=0)


def gain(a_model, a_ref):
    return 100.0 * (1.0 - a_model / a_ref)


def boot_interval(setdatas, model_vals, ref_vals, n_seeds=10, B=1000, seed0=1000, q=(2.5, 97.5)):
    los, his = [], []
    for k in range(n_seeds):
        rng = np.random.default_rng(seed0 + k)
        idxs = draw_idx(rng, setdatas, B)
        g = gain(A_boot(setdatas, model_vals, idxs), A_boot(setdatas, ref_vals, idxs))
        lo, hi = np.percentile(g, q)
        los.append(lo)
        his.append(hi)
    return float(np.mean(los)), float(np.std(los, ddof=1)), float(np.mean(his)), float(np.std(his, ddof=1))


def exact_interval_single(sd, model_v, ref_v, q=(2.5, 97.5)):
    """All P^P ordered draws of one set (equal probability)."""
    pm, pr = sd.place_means(model_v), sd.place_means(ref_v)
    g = []
    for t in itertools.product(range(sd.P), repeat=sd.P):
        t = list(t)
        g.append(gain(pm[t].mean(), pr[t].mean()))
    g = np.array(g)
    res = {}
    for meth in ['linear', 'lower', 'higher', 'nearest', 'midpoint']:
        lo, hi = np.percentile(g, q, method=meth)
        res[meth] = (float(lo), float(hi))
    return res


def wmedian(x, w):
    """Minimiser of sum w|x - k| (lower weighted median; midpoint if a tie)."""
    o = np.argsort(x)
    xs, ws = x[o], w[o]
    c = np.cumsum(ws)
    half = c[-1] / 2.0
    i = np.searchsorted(c, half)
    if np.isclose(c[i], half) and i + 1 < len(xs):
        return 0.5 * (xs[i] + xs[i + 1])
    return xs[i]
