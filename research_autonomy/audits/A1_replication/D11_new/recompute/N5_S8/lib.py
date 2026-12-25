"""Shared loaders and redraw helpers for the N5_S8 blind recomputation (D11_new).

Written by the replicator from the paper's stated method only (section 3.1):
e per photo as stored; |e| averaged with photos equal within a place, places
equal within a set, sets equal; gain % = 100 (1 - M_model / M_ref); 95%
percentile intervals from redrawing whole places with replacement within each
set, the same draws for every model of a comparison.
"""
import gzip
import json
import os

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
SETS7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'HAMMER', 'DIODE']
SETS6 = SETS7[:-1]
MODELS = ['moge2', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2']
FOUR = ['metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2']
CONST = 0.0407


def load_dimed():
    z = np.load(os.path.join(RA, 'results/dimed_errors/errors_44runs.npz'))
    return {k: z[k] for k in z.files}


def read_jsonl_gz(path):
    with gzip.open(path, 'rt') as fh:
        for line in fh:
            yield json.loads(line)


class Data:
    """Per set: photo ids in DIMED order, place labels, and per-photo e arrays."""

    def __init__(self, with_x25=True):
        d = load_dimed()
        self.runs = [str(r) for r in d['runs']]
        ds = d['ds']
        fn = d['fn']
        E = d['E']
        self.ids = {}
        self.pub = {}  # run -> set -> array
        for s in SETS7:
            m = ds == s
            self.ids[s] = [str(x) for x in fn[m]]
            for j, r in enumerate(self.runs):
                self.pub.setdefault(r, {})[s] = E[m, j].astype(float)
        self.dimed_pl = {s: [str(x) for x in d['pl'][ds == s]] for s in SETS7}
        self.pos = {s: {i: k for k, i in enumerate(self.ids[s])} for s in SETS7}
        # x22 and x25 records
        self.x22 = {}  # (model, frame, cam) -> set -> array (nan where missing)
        self.x22rec = {}  # (set, id, model, frame, cam) -> record (for X24)
        place = {}
        for r in read_jsonl_gz(os.path.join(RA, 'results/x22/records.jsonl.gz')):
            s = r['set']
            key = (r['model'], r['frame'], r['cam'])
            arr = self.x22.setdefault(key, {}).setdefault(s, np.full(len(self.ids[s]), np.nan))
            arr[self.pos[s][r['id']]] = r['e']
            place[(s, r['id'])] = r['place']
            self.x22rec[(s, r['id'], r['model'], r['frame'], r['cam'])] = r
        self.x25 = {}
        if with_x25:
            for r in read_jsonl_gz(os.path.join(RA, 'results/x25/records.jsonl.gz')):
                s = r['set']
                key = (r['model'], r['frame'], r['cam'], r['level'])
                arr = self.x25.setdefault(key, {}).setdefault(s, np.full(len(self.ids[s]), np.nan))
                arr[self.pos[s][r['id']]] = r['e']
                p = place.get((s, r['id']))
                if p is not None and p != r['place']:
                    raise RuntimeError('place mismatch x22/x25')
                place[(s, r['id'])] = r['place']
        self.place_label = {}
        for s in SETS7:
            labs = []
            for k, i in enumerate(self.ids[s]):
                labs.append(place.get((s, i), self.dimed_pl[s][k]))
            self.place_label[s] = labs
        self.set_places('scans')

    def set_places(self, diode_mode='scans'):
        """diode_mode: 'scans' (20 places, paper default) or 'scenes' (6 places, S5)."""
        self.place = {}
        self.nplace = {}
        self.place_names = {}
        for s in SETS7:
            labs = list(self.place_label[s])
            if s == 'DIODE' and diode_mode == 'scenes':
                labs = ['/'.join(x.split('/')[:2]) for x in labs]
            names = sorted(set(labs))
            idx = {n: k for k, n in enumerate(names)}
            self.place[s] = np.array([idx[x] for x in labs])
            self.nplace[s] = len(names)
            self.place_names[s] = names

    def place_mean(self, s, v):
        p = self.place[s]
        if np.isnan(v).any():
            raise RuntimeError('nan in %s' % s)
        return np.bincount(p, weights=v, minlength=self.nplace[s]) / np.bincount(p, minlength=self.nplace[s])


def draws(nplace, sets, seed, B):
    """Counts matrices (B x n_s) for each set: n_s places drawn with replacement.
    Generated for all sets of `sets` in a fixed order from one generator."""
    rng = np.random.default_rng(seed)
    out = {}
    for s in sets:
        n = nplace[s]
        idx = rng.integers(0, n, size=(B, n))
        flat = (idx + (np.arange(B) * n)[:, None]).ravel()
        out[s] = np.bincount(flat, minlength=B * n).reshape(B, n).astype(float)
    return out


def word(lo, hi):
    if lo > 0:
        return 'ahead'
    if hi < 0:
        return 'behind'
    return 'not shown'
