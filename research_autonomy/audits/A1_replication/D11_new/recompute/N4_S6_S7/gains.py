"""N4_S6_S7 replicator: gains on the 191 photos (S6 last paragraph, S8 Table S6), Table S7 whole-photo gains,
and the share of redraws behind the dagger of Table 4. Raw inputs only:
- research_autonomy/results/dimed_errors/errors_44runs.npz (published per-photo e, cut photos)
- research_autonomy/results/x22/records.jsonl.gz (our whole-photo runs)
- research_reset/experiments/E020_camera_consistency/records_*.jsonl (older uncut runs, 191 photos)
- DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json (photo identities of the 191)
- research_autonomy/experiments/R2/gate1_records/fiord.jsonl.gz (FIORD per-photo e)
Writes gains_out.json next to this file."""
import gzip
import itertools
import json
import os

import numpy as np

REPO = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry'
RA = f'{REPO}/research_autonomy'
C = 0.0407


def place_of(ds, fn):
    if ds == 'NYUv2':
        return str(int(fn) // 8)
    if ds == 'DDAD':
        return str(int(fn.split('/')[1]) // 80)
    if ds == 'KITTI':
        return fn.split('/')[0]
    if ds == 'ETH3D':
        return fn.split('/')[0]
    if ds == 'iBims-1':
        return fn
    if ds == 'HAMMER':
        return fn.split('_')[0]
    if ds == 'DIODE':
        return '/'.join(fn.split('/')[1:4])
    raise ValueError(ds)


class Sets:
    """sets: list of (name, place_ids (n,), E (n, k) signed errors per model column)."""

    def __init__(self, sets, models):
        self.models = models
        self.sets = []
        for name, pl, E in sets:
            u, inv = np.unique(pl, return_inverse=True)
            self.sets.append((name, len(u), inv, E))

    def place_means(self, fn_photo):
        """fn_photo(E) -> (n, q) per-photo quantity; returns list of (P, q) place means."""
        out = []
        for name, P, inv, E in self.sets:
            q = fn_photo(E)
            s = np.zeros((P, q.shape[1]))
            np.add.at(s, inv, q)
            cnt = np.bincount(inv, minlength=P)[:, None]
            out.append(s / cnt)
        return out

    def M(self, pm):
        return np.mean([p.mean(axis=0) for p in pm], axis=0)

    def boot(self, pm, B, rng):
        acc = 0
        for p in pm:
            P = p.shape[0]
            idx = rng.integers(0, P, size=(B, P))
            acc = acc + p[idx].mean(axis=1)
        return acc / len(pm)


def gain(Mm, Mr):
    return 100.0 * (1.0 - Mm / Mr)


def comparisons(S, comps, seeds, B):
    """comps: list of (label, f_model, f_ref) with f(E)->(n,) signed error per photo."""
    def photo_q(E):
        cols = []
        for lab, fm, fr in comps:
            cols.append(np.abs(fm(E)))
            cols.append(np.abs(fr(E)))
        return np.stack(cols, axis=1)
    pm = S.place_means(photo_q)
    Mp = S.M(pm)
    res = {}
    los = {c[0]: [] for c in comps}
    his = {c[0]: [] for c in comps}
    for sd in seeds:
        rng = np.random.default_rng(sd)
        Mb = S.boot(pm, B, rng)
        for j, c in enumerate(comps):
            g = gain(Mb[:, 2 * j], Mb[:, 2 * j + 1])
            lo, hi = np.percentile(g, [2.5, 97.5])
            los[c[0]].append(lo); his[c[0]].append(hi)
    for j, c in enumerate(comps):
        lo = np.array(los[c[0]]); hi = np.array(his[c[0]])
        res[c[0]] = dict(point=float(gain(Mp[2 * j], Mp[2 * j + 1])), lo=float(lo.mean()), lo_sd=float(lo.std(ddof=1)),
                         hi=float(hi.mean()), hi_sd=float(hi.std(ddof=1)), n_seeds=len(seeds), B=B,
                         lo_seeds=lo.tolist(), hi_seeds=hi.tolist(), M_model=float(Mp[2 * j]), M_ref=float(Mp[2 * j + 1]))
    return res


def verdict(r):
    if r['lo'] > 0:
        return 'ahead'
    if r['hi'] < 0:
        return 'behind'
    return 'not shown'


def main(argc: int, *argv: str) -> int:
    out = {}
    z = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz')
    E, runs, ds, fn, pl_stored = z['E'], list(z['runs']), z['ds'], z['fn'], z['pl']
    ri = {r: i for i, r in enumerate(runs)}

    # ---- place counts against Table 4 ----
    pc = {}
    for d in ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'HAMMER', 'DIODE']:
        m = ds == d
        pc[d] = dict(stored=len(set(pl_stored[m])), ours=len(set(place_of(d, f) for f in fn[m])), photos=int(m.sum()))
    out['place_counts'] = pc

    # ---- the 191 photos ----
    coh = json.load(open(f'{REPO}/DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json'))
    dom2set = {'nyu': 'NYUv2', 'kitti': 'KITTI', 'eth3d': 'ETH3D', 'diode_indoor': 'DIODE', 'diode_outdoor': 'DIODE'}
    old = {}
    for m in ['moge2_vitl', 'metricanything', 'foundationgeo', 'unidepthv2']:
        for l in open(f'{REPO}/research_reset/experiments/E020_camera_consistency/records_{m}.jsonl'):
            r = json.loads(l)
            old.setdefault(r['sample_id'], {})[m] = (r['full_U']['log_scale'], r['full_K']['log_scale'], r['domain'], r['scene'])
    rows = []
    for dom, dd in coh['domains'].items():
        for e in dd['entries']:
            sid = f"{dom}_{e['index']:03d}"
            if sid not in old:
                continue
            src = e['source']
            rows.append((dom2set[dom], src, sid))
    fn_idx = {(d, f): i for i, (d, f) in enumerate(zip(ds, fn))}
    miss = [r for r in rows if (r[0], r[1]) not in fn_idx]
    out['n191'] = dict(total=len(rows), by_set={s: sum(r[0] == s for r in rows) for s in ['NYUv2', 'KITTI', 'ETH3D', 'DIODE']},
                       missing_in_published=len(miss), e020_records=len(old))
    pub_cols = ['moge2_vitl_normal', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2',
                'moge2_vitl_normal_withK', 'metricanything_pointmap_withK', 'foundationgeo_withK', 'unidepth_v2_withK', 'moge2']
    oldm = ['moge2_vitl', 'metricanything', 'foundationgeo', 'unidepthv2']

    def build(include_diode, way):
        sets = []
        for s in ['NYUv2', 'KITTI', 'ETH3D', 'DIODE']:
            if s == 'DIODE' and not include_diode:
                continue
            rr = [r for r in rows if r[0] == s]
            pl = np.array([place_of(s, r[1]) for r in rr])
            if way == 'cut':
                Es = np.array([[E[fn_idx[(s, r[1])], ri[c]] for c in pub_cols] for r in rr])
            else:
                Es = np.array([[old[r[2]][m][0] for m in oldm] + [old[r[2]][m][1] for m in oldm] + [old[r[2]]['moge2_vitl'][0]]
                               for r in rr])
            sets.append((s, pl, Es))
        return Sets(sets, pub_cols)

    # column meaning in both ways: 0 MoGe-2 U, 1 MA U, 2 FG U, 3 UD2 U, 4-7 same with K, 8 MoGe-2 (no normals) U [cut] / same as 0 [uncut]
    U_comps = [
        ('const_over_moge', lambda E: E[:, 0] + C, lambda E: E[:, 0]),
        ('MA_over_moge', lambda E: E[:, 1], lambda E: E[:, 0]),
        ('FG_over_moge', lambda E: E[:, 2], lambda E: E[:, 0]),
        ('UD2_over_moge', lambda E: E[:, 3], lambda E: E[:, 0]),
        ('MA_over_mogec', lambda E: E[:, 1], lambda E: E[:, 0] + C),
        ('FG_over_mogec', lambda E: E[:, 2], lambda E: E[:, 0] + C),
        ('UD2_over_mogec', lambda E: E[:, 3], lambda E: E[:, 0] + C),
        ('avg3_over_MA', lambda E: (E[:, 1] + E[:, 2] + E[:, 3]) / 3, lambda E: E[:, 1]),
    ]
    K_comps = [
        ('K_const_over_moge', lambda E: E[:, 4] + C, lambda E: E[:, 4]),
        ('K_MA_over_moge', lambda E: E[:, 5], lambda E: E[:, 4]),
        ('K_FG_over_moge', lambda E: E[:, 6], lambda E: E[:, 4]),
        ('K_UD2_over_moge', lambda E: E[:, 7], lambda E: E[:, 4]),
        ('K_avg3_over_MA', lambda E: (E[:, 5] + E[:, 6] + E[:, 7]) / 3, lambda E: E[:, 5]),
    ]
    ALT = [('const_over_moge_nonormal', lambda E: E[:, 8] + C, lambda E: E[:, 8]),
           ('MA_over_mogec_nonormal', lambda E: E[:, 1], lambda E: E[:, 8] + C),
           ('FG_over_mogec_nonormal', lambda E: E[:, 2], lambda E: E[:, 8] + C)]
    seeds = list(range(20261225, 20261235))
    t191 = {}
    for way in ('cut', 'uncut'):
        for inc in (True, False):
            S = build(inc, way)
            comps = U_comps + K_comps + (ALT if way == 'cut' else [])
            t191[f'{way}_{"with" if inc else "without"}_DIODE'] = comparisons(S, comps, seeds, 1000)
    out['t191'] = t191
    # verdict changes, unknown camera, cut and uncut
    ch = []
    sign_neither = []
    for way in ('cut', 'uncut'):
        for lab, _, _ in U_comps:
            a = t191[f'{way}_with_DIODE'][lab]; b = t191[f'{way}_without_DIODE'][lab]
            va, vb = verdict(a), verdict(b)
            if va != vb:
                ch.append([way, lab, va, vb, round(a['point'], 2), round(b['point'], 2)])
            elif va == 'not shown' and np.sign(a['point']) != np.sign(b['point']):
                sign_neither.append([way, lab, round(a['point'], 2), round(b['point'], 2)])
    out['verdict_changes_U'] = ch
    out['sign_change_shown_in_neither_U'] = sign_neither
    chK = []; snK = []
    for way in ('cut', 'uncut'):
        for lab, _, _ in K_comps:
            a = t191[f'{way}_with_DIODE'][lab]; b = t191[f'{way}_without_DIODE'][lab]
            va, vb = verdict(a), verdict(b)
            if va != vb:
                chK.append([way, lab, va, vb])
            elif va == 'not shown' and np.sign(a['point']) != np.sign(b['point']):
                snK.append([way, lab, round(a['point'], 2), round(b['point'], 2)])
    out['verdict_changes_K'] = chK
    out['sign_change_shown_in_neither_K'] = snK

    # M570.6: 101 runs of B = 10,000 draws, MA over MoGe-2 + c, cut, without DIODE
    S = build(False, 'cut')
    comp = [('MA_over_mogec', lambda E: E[:, 1], lambda E: E[:, 0] + C)]
    r101 = comparisons(S, comp, list(range(5000, 5101)), 10000)['MA_over_mogec']
    out['M570_6'] = dict(n_runs=101, B=10000, lo_above0=int(np.sum(np.array(r101['lo_seeds']) > 0)),
                         lo_mean=r101['lo'], lo_sd=r101['lo_sd'])
    r101b = comparisons(S, comp, list(range(6000, 6101)), 1000)['MA_over_mogec']
    out['M570_6_B1000'] = int(np.sum(np.array(r101b['lo_seeds']) > 0))

    # ---- Table S7: whole photos, FG over MoGe-2 + c, unknown camera ----
    recs = [json.loads(l) for l in gzip.open(f'{RA}/results/x22/records.jsonl.gz', 'rt')]
    W = {}
    for r in recs:
        if r['frame'] == 'W' and r['cam'] == 'U' and r['model'] in ('moge2', 'foundationgeo'):
            W[(r['set'], r['id'], r['model'])] = r['e']
    stored_place = {}
    for r in recs:
        if r['frame'] == 'W' and r['cam'] == 'U' and r['model'] == 'moge2':
            stored_place.setdefault(r['set'], set()).add(r['place'])
    sets_w = []
    for s in ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'HAMMER']:
        ids = sorted(set(i for (ss, i, m) in W if ss == s))
        ids = [i for i in ids if (s, i, 'moge2') in W and (s, i, 'foundationgeo') in W]
        pl = np.array([place_of(s, i) for i in ids])
        Es = np.array([[W[(s, i, 'moge2')], W[(s, i, 'foundationgeo')]] for i in ids])
        sets_w.append((s, pl, Es))
    m = ds == 'DIODE'
    sets_d = ('DIODE', np.array([place_of('DIODE', f) for f in fn[m]]),
              np.stack([E[m, ri['moge2']], E[m, ri['foundationgeo']]], axis=1))
    out['whole_counts'] = {s: dict(photos=len(p), places=len(set(p)), stored_places=len(stored_place.get(s, ()))) for s, p, _ in sets_w}
    wc = [('FG_over_mogec', lambda E: E[:, 1], lambda E: E[:, 0] + C), ('FG_over_moge', lambda E: E[:, 1], lambda E: E[:, 0]),
          ('const_over_moge', lambda E: E[:, 0] + C, lambda E: E[:, 0])]
    out['S7_whole_seven'] = comparisons(Sets(sets_w + [sets_d], None), wc, seeds, 1000)
    out['S7_whole_six'] = comparisons(Sets(sets_w, None), wc, seeds, 1000)

    # ---- dagger of Table 4: share of redraws in which a wrong truth could give all of the place part ----
    def line_places(pl, ma, mb):
        """ma, mb: (n, 2) member errors. returns place-level line errors a, b."""
        u, inv = np.unique(pl, return_inverse=True)
        P = len(u)
        def pmean(x):
            s = np.zeros(P); np.add.at(s, inv, x); return s / np.bincount(inv, minlength=P)
        a = (pmean(ma[:, 0]) + pmean(ma[:, 1])) / 2
        b = (pmean(mb[:, 0]) + pmean(mb[:, 1])) / 2
        return a, b

    def stats(a, b):
        a = a - a.mean(axis=-1, keepdims=True); b = b - b.mean(axis=-1, keepdims=True)
        ab = (a * b).mean(axis=-1); aa = (a * a).mean(axis=-1); bb = (b * b).mean(axis=-1)
        return ab, aa, bb

    dag = {}
    sets_lines = {}
    for s in ['iBims-1', 'KITTI', 'NYUv2', 'DDAD', 'ETH3D', 'HAMMER', 'DIODE']:
        mm = ds == s
        pl = np.array([place_of(s, f) for f in fn[mm]])
        ma = np.stack([E[mm, ri['moge2']], E[mm, ri['metricanything_pointmap']]], axis=1)
        mb = np.stack([E[mm, ri['unidepth_v2']], E[mm, ri['unik3d']]], axis=1)
        sets_lines[s] = line_places(pl, ma, mb)
    for gname in ['fiord', 'zedd', 'rellis']:
        rs = [json.loads(l) for l in gzip.open(f'{RA}/experiments/R2/gate1_records/{gname}.jsonl.gz', 'rt')]
        dd = {}
        for r in rs:
            dd.setdefault(r['id'], {})[r['arm']] = r['e_med']
            dd[r['id']]['_scene'] = r['scene']
        ids = sorted(dd)
        pl = np.array([dd[i]['_scene'] for i in ids])
        ma = np.array([[dd[i]['moge2/U'], dd[i]['metricanything_pointmap/U']] for i in ids])
        mb = np.array([[dd[i]['unidepth_v2/U'], dd[i]['unik3d/U']] for i in ids])
        sets_lines[{'fiord': 'FIORD', 'zedd': 'ZEDD', 'rellis': 'RELLIS-3D'}[gname]] = line_places(pl, ma, mb)
    for s, (a, b) in sets_lines.items():
        ab, aa, bb = stats(a, b)
        V = (aa + bb) / 2
        e = dict(places=len(a), mean_a=float(a.mean()), mean_b=float(b.mean()), c_place=float(ab / V),
                 truth_scatter=float(np.sqrt(max(ab, 0))), bound=float(np.sqrt(min(aa, bb))), dagger=bool(ab > min(aa, bb)))
        P = len(a)
        if P <= 7:
            combos = np.array(list(itertools.product(range(P), repeat=P)))
            abd, aad, bbd = stats(a[combos], b[combos])
            ok = abd <= np.minimum(aad, bbd)
            okpos = (abd <= np.minimum(aad, bbd)) & (abd > 0)
            e['share_exact'] = float(100 * ok.mean()); e['share_exact_pos_only'] = float(100 * okpos.mean())
            e['share_exact_excl_nonpos'] = float(100 * (ok & (abd > 0)).sum() / max((abd > 0).sum(), 1))
        sh = []; shp = []
        for sd in seeds:
            rng = np.random.default_rng(sd)
            idx = rng.integers(0, P, size=(1000, P))
            abd, aad, bbd = stats(a[idx], b[idx])
            sh.append(100 * np.mean(abd <= np.minimum(aad, bbd)))
            shp.append(100 * np.mean((abd <= np.minimum(aad, bbd)) & (abd > 0)))
        e['share_boot_mean'] = float(np.mean(sh)); e['share_boot_sd'] = float(np.std(sh, ddof=1))
        e['share_boot_pos_only_mean'] = float(np.mean(shp))
        dag[s] = e
    out['dagger'] = dag

    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(out, open(os.path.join(here, 'gains_out.json'), 'w'), indent=1)
    # short print
    print(json.dumps(out['place_counts'])); print(json.dumps(out['n191']))
    for k, v in t191.items():
        print(k)
        for lab, r in v.items():
            print(f"   {lab:28s} {r['point']:8.2f} [{r['lo']:7.2f} ({r['lo_sd']:.2f}), {r['hi']:7.2f} ({r['hi_sd']:.2f})] {verdict(r)}")
    print('changes U', out['verdict_changes_U']); print('sign neither U', out['sign_change_shown_in_neither_U'])
    print('changes K', out['verdict_changes_K']); print('sign neither K', out['sign_change_shown_in_neither_K'])
    print('M570_6', out['M570_6'], out['M570_6_B1000'])
    print('whole counts', out['whole_counts'])
    for k in ('S7_whole_seven', 'S7_whole_six'):
        print(k, {l: round(r['point'], 3) for l, r in out[k].items()})
    for s, e in dag.items():
        print(s, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()})
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
