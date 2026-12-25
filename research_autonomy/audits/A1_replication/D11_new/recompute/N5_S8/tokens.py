"""Whole/cut x most/few tokens: the 17 verdicts per feeding, Table S7 rows, X25 rows.

Primary readings (fixed before comparing with printed values):
- most tokens, whole photos: X22 records frame W (6 sets) + DIODE published errors.
- most tokens, cut photos: published errors (DIMED), 7 sets.
- few tokens: X25 records level 'low'; frame W (whole) and L (cut); DIODE frame W
  (cam U and K; K = the 1,321-pixel camera) stands for both feedings.
- constant: e + .0407 on every photo of MoGe-2, same camera as MoGe-2.
- gain % = 100 (1 - M_model / M_ref); M = mean over sets of mean over places of
  the place mean of |e|.
- intervals: places redrawn within each set, same draws for all models; 10 seeds
  x B=1000 for the reported ends (mean and sd over seeds); words from the mean
  ends. Steadiness: 20 seeds x B=10,000.
- DIODE places: 20 scans (main); 6 scenes (S5) as second counting.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import Data, SETS7, SETS6, MODELS, FOUR, CONST, draws, word  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
SEEDS_I = list(range(1, 11))
B_I = 1000
SEEDS_S = list(range(101, 121))
B_S = 10000


def pubname(m, cam):
    return m if cam == 'U' else m + '_withK'


def build_frames(D):
    F = {}
    for feed in ('whole', 'cut'):
        for lev in ('most', 'few'):
            fr = {}
            for m in MODELS:
                for cam in ('U', 'K'):
                    per = {}
                    for s in SETS7:
                        if lev == 'most':
                            if feed == 'whole' and s != 'DIODE':
                                v = D.x22[(m, 'W', cam)][s]
                            else:
                                v = D.pub[pubname(m, cam)][s]
                        else:
                            if s == 'DIODE':
                                v = D.x25[(m, 'W', cam, 'low')][s]
                            else:
                                v = D.x25[(m, 'W' if feed == 'whole' else 'L', cam, 'low')][s]
                        if np.isnan(v).any():
                            raise RuntimeError('missing %s %s %s %s %s' % (feed, lev, m, cam, s))
                        per[s] = v
                    fr[(m, cam)] = per
                    if m == 'moge2':
                        fr[('moge2+c', cam)] = {s: per[s] + CONST for s in SETS7}
            F[(feed, lev)] = fr
    return F


def verdict_list():
    """The 17 verdicts per feeding (X25 SPEC): constant with K; each of four over
    MoGe-2 and over MoGe-2 plus the constant, U and K."""
    V = [('const_K', ('moge2+c', 'K'), ('moge2', 'K'))]
    for m in FOUR:
        V.append((m + '_U', (m, 'U'), ('moge2', 'U')))
        V.append((m + '_U+', (m, 'U'), ('moge2+c', 'U')))
        V.append((m + '_K', (m, 'K'), ('moge2', 'K')))
        V.append((m + '_K+', (m, 'K'), ('moge2+c', 'K')))
    return V


class Engine:
    def __init__(self, D, F, mode):
        D.set_places(mode)
        self.D = D
        self.F = F
        self.cols = []
        for fl in F:
            for var in F[fl]:
                self.cols.append((fl, var))
        self.ci = {c: k for k, c in enumerate(self.cols)}
        self.V = {}
        for s in SETS7:
            M = np.zeros((D.nplace[s], len(self.cols)))
            for k, (fl, var) in enumerate(self.cols):
                M[:, k] = D.place_mean(s, np.abs(F[fl][var][s]))
            self.V[s] = M
        self.nplace = dict(D.nplace)

    def point(self, fl, var, sets):
        k = self.ci[(fl, var)]
        return float(np.mean([self.V[s][:, k].mean() for s in sets]))

    def drawn(self, seed, B):
        C = draws(self.nplace, SETS7, seed, B)
        return {s: C[s] @ self.V[s] / self.nplace[s] for s in SETS7}

    def M(self, Dd, fl, var, sets):
        k = self.ci[(fl, var)]
        return np.mean([Dd[s][:, k] for s in sets], axis=0)


def gain(Mm, Mr):
    return 100.0 * (1.0 - Mm / Mr)


def main():
    D = Data()
    F = build_frames(D)
    V = verdict_list()
    subsets = {
        'seven': SETS7,
        'six': SETS6,
        'noDDAD_KITTI': [s for s in SETS7 if s not in ('DDAD', 'KITTI')],
        'noDDAD_iBims': [s for s in SETS7 if s not in ('DDAD', 'iBims-1')],
        'noDDAD_iBims_noDIODE': [s for s in SETS6 if s not in ('DDAD', 'iBims-1')],
        'noDIODE_KITTI_DDAD': [s for s in SETS7 if s not in ('DIODE', 'KITTI', 'DDAD')],
    }
    for s in SETS7:
        pass
    res = {'place_counts': {}, 'cmp': {}}
    comps = []  # (name, fl, var_model, var_ref, subset)
    for feed in ('whole', 'cut'):
        for lev in ('most', 'few'):
            for (vn, a, b) in V:
                for sub in ('seven', 'six'):
                    comps.append(('%s|%s|%s|%s' % (feed, lev, vn, sub), (feed, lev), a, b, sub))
    # extra comparisons for Table S7 rows
    comps.append(('S7|MA_over_moge2_U|noDDAD_KITTI', ('whole', 'most'), ('metricanything_pointmap', 'U'), ('moge2', 'U'), 'noDDAD_KITTI'))
    for m in FOUR:
        comps.append(('S7|%s_K|noDDAD_iBims' % m, ('whole', 'most'), (m, 'K'), ('moge2', 'K'), 'noDDAD_iBims'))
        comps.append(('S7|%s_K|noDDAD_iBims_noDIODE' % m, ('whole', 'most'), (m, 'K'), ('moge2', 'K'), 'noDDAD_iBims_noDIODE'))
    comps.append(('few|MA_over_moge2_U_whole|noDIODE_KITTI_DDAD', ('whole', 'few'), ('metricanything_pointmap', 'U'), ('moge2', 'U'), 'noDIODE_KITTI_DDAD'))
    for leave in SETS7:
        comps.append(('few|MA_over_moge2_U_whole|without_%s' % leave, ('whole', 'few'), ('metricanything_pointmap', 'U'), ('moge2', 'U'), 'w/o ' + leave))
        subsets['w/o ' + leave] = [s for s in SETS7 if s != leave]

    for mode in ('scans', 'scenes'):
        E = Engine(D, F, mode)
        res['place_counts'][mode] = dict(E.nplace)
        out = {}
        # points
        for (name, fl, a, b, sub) in comps:
            sets = subsets[sub]
            pm, pr = E.point(fl, a, sets), E.point(fl, b, sets)
            out[name] = {'point': gain(pm, pr), 'M_model': pm, 'M_ref': pr, 'lo': [], 'hi': [], 'words_S': []}
        # paired change of gain (few - most) for the 17 verdicts
        chg = {}
        for feed in ('whole', 'cut'):
            for (vn, a, b) in V:
                for sub in ('seven', 'six'):
                    chg['%s|%s|%s' % (feed, vn, sub)] = {'lo': [], 'hi': [], 'point': None, 'words_S': []}
        for seeds, B, tag in ((SEEDS_I, B_I, 'I'), (SEEDS_S, B_S, 'S')):
            for sd in seeds:
                Dd = E.drawn(sd + (0 if mode == 'scans' else 5000), B)
                gcache = {}
                for (name, fl, a, b, sub) in comps:
                    sets = subsets[sub]
                    g = gain(E.M(Dd, fl, a, sets), E.M(Dd, fl, b, sets))
                    gcache[name] = g
                    lo, hi = np.percentile(g, [2.5, 97.5])
                    if tag == 'I':
                        out[name]['lo'].append(float(lo))
                        out[name]['hi'].append(float(hi))
                    else:
                        out[name]['words_S'].append(word(lo, hi))
                for key in chg:
                    feed, vn, sub = key.split('|')
                    d = gcache['%s|few|%s|%s' % (feed, vn, sub)] - gcache['%s|most|%s|%s' % (feed, vn, sub)]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    if tag == 'I':
                        chg[key]['lo'].append(float(lo))
                        chg[key]['hi'].append(float(hi))
                    else:
                        chg[key]['words_S'].append(word(lo, hi))
        for name in out:
            o = out[name]
            o['lo_mean'] = float(np.mean(o['lo']))
            o['hi_mean'] = float(np.mean(o['hi']))
            o['lo_sd'] = float(np.std(o['lo'], ddof=1))
            o['hi_sd'] = float(np.std(o['hi'], ddof=1))
            o['word'] = word(o['lo_mean'], o['hi_mean'])
            ws = o['words_S']
            o['word_S_counts'] = {w: ws.count(w) for w in set(ws)}
            del o['lo'], o['hi'], o['words_S']
        for key in chg:
            feed, vn, sub = key.split('|')
            c = chg[key]
            c['point'] = out['%s|few|%s|%s' % (feed, vn, sub)]['point'] - out['%s|most|%s|%s' % (feed, vn, sub)]['point']
            c['lo_mean'] = float(np.mean(c['lo']))
            c['hi_mean'] = float(np.mean(c['hi']))
            c['lo_sd'] = float(np.std(c['lo'], ddof=1))
            c['hi_sd'] = float(np.std(c['hi'], ddof=1))
            c['shown'] = word(c['lo_mean'], c['hi_mean']) != 'not shown'
            ws = c['words_S']
            c['shown_S_count'] = sum(w != 'not shown' for w in ws)
            del c['lo'], c['hi'], c['words_S']
        # MoGe-2 size errors
        sizes = {}
        for feed in ('whole', 'cut'):
            for lev in ('most', 'few'):
                for cam in ('U', 'K'):
                    sizes['%s|%s|%s' % (feed, lev, cam)] = E.point((feed, lev), ('moge2', cam), SETS7)
        res['cmp'][mode] = {'gains': out, 'change': chg, 'moge2_size': sizes}
        print('done', mode, flush=True)
    with open(os.path.join(OUT, 'tokens_out.json'), 'w') as fh:
        json.dump(res, fh, indent=1)


if __name__ == '__main__':
    main()
