"""G10_x17 blind recomputation: X17 feeding steps, MoGe-2 (normal) on 40 KITTI photos.

Inputs (paths given on the command line):
  records   research_autonomy/results/x17/records.jsonl  (per photo x setting x camera)
  points    folder with the 40 per-point files NN.npz fetched read-only from
            iLab /common/users/$USER/vo/results/x17/points/
  old       DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D001_main/per_image.csv
  dimed     research_autonomy/results/dimed_errors/errors_44runs.npz
  out       output folder

Writes per-photo tables and stage1.json (point values and bootstrap intervals).
"""
import csv
import glob
import json
import os

import numpy as np

C_CONST = 0.0407
SEEDS = list(range(1, 11))
B = 1000


def main(argc: int, *argv: str) -> int:
    rec_path, pts_dir, old_path, dimed_path, out = argv[1:6]
    os.makedirs(out, exist_ok=True)

    # ---------------- records ----------------
    recs = [json.loads(l) for l in open(rec_path)]
    R = {}
    for r in recs:
        R[(r['id'], r['setting'], r['cam'])] = r
    ids = sorted(set(r['id'] for r in recs))

    # ---------------- points ----------------
    P = {}  # id -> dict of per-photo values
    checks = {'max_abs_new_diff': 0.0, 'max_abs_window_diff': 0.0, 'max_abs_old_diff': 0.0,
              'window_n_mismatch': 0}
    edges = np.arange(0, 91, 1.0)  # 1-m bins of true depth
    nb = len(edges) - 1
    for f in sorted(glob.glob(os.path.join(pts_dir, '*.npz'))):
        z = np.load(f, allow_pickle=False)
        pid = str(z['id'])
        v = {'file': os.path.basename(f)}
        shp = {F: tuple(int(x) for x in z['shape_' + F]) for F in 'WTCLS'}
        tr = {F: z['truth_' + F].astype(np.float64) for F in 'WTCLS'}
        at = {F: z['at_' + F].astype(np.int64) for F in 'WTCLS'}
        keys = [k for k in z.files if k[:2] in ('A0', 'W1', 'W3', 'T1', 'T3', 'C1', 'C3', 'L1', 'L3', 'S3', 'Lp')
                and not k.endswith('_mask') and not k.endswith('_masked')]
        lnr = {}
        for k in keys:
            F = 'W' if k.startswith('A0') else k[0]
            pred = z[k].astype(np.float64)
            lnr[k] = np.log(pred / tr[F])
            v['new_' + k] = float(np.median(lnr[k]))
            setting, cam = k.split('_')
            rr = R[(pid, setting, cam)]
            checks['max_abs_new_diff'] = max(checks['max_abs_new_diff'], abs(v['new_' + k] - rr['new']))
        # old score of A0 recomputed as a check: own mask on and truth in [.1, 80]
        for cam in 'UK':
            m = z['A0_%s_mask' % cam] & (tr['W'] >= 0.1) & (tr['W'] <= 80)
            pred = z['A0_' + cam].astype(np.float64)[m]
            o = float(np.log(np.median(pred) / np.median(tr['W'][m])))
            v['old_A0_%s_recomp' % cam] = o
            checks['max_abs_old_diff'] = max(checks['max_abs_old_diff'], abs(o - R[(pid, 'A0', cam)]['old']))

        # map C points into W, S points into C (offsets found by matching the truth maps)
        hW, wW = shp['W']
        hC, wC = shp['C']
        hS, wS = shp['S']
        TW = np.zeros(hW * wW); TW[at['W']] = tr['W']; TW = TW.reshape(hW, wW)
        TC = np.zeros(hC * wC); TC[at['C']] = tr['C']; TC = TC.reshape(hC, wC)
        TS = np.zeros(hS * wS); TS[at['S']] = tr['S']; TS = TS.reshape(hS, wS)
        x0 = (wW - wC) // 2
        assert hW == hC and np.array_equal(TW[:, x0:x0 + wC], TC), pid
        ys = (hC - hS) // 2
        assert wS == wC and np.array_equal(TC[ys:ys + hS, :], TS), pid
        posW = {int(a): i for i, a in enumerate(at['W'])}
        rC, cC = np.divmod(at['C'], wC)
        idxCinW = np.array([posW[int(a)] for a in (rC * wW + cC + x0)])
        rS, cS = np.divmod(at['S'], wS)
        idxSinW = np.array([posW[int(a)] for a in ((rS + ys) * wW + cS + x0)])
        posC = {int(a): i for i, a in enumerate(at['C'])}
        idxSinC = np.array([posC[int(a)] for a in ((rS + ys) * wC + cS)])
        assert np.array_equal(tr['W'][idxCinW], tr['C']) and np.array_equal(tr['W'][idxSinW], tr['S'])

        # window: W's new score on the pixels that C shows
        for k in ('W18_U', 'W18_K', 'W36_U', 'W36_K'):
            v['win_' + k] = float(np.median(lnr[k][idxCinW]))
            setting, cam = k.split('_')
            rr = R[(pid, setting, cam)]
            checks['max_abs_window_diff'] = max(checks['max_abs_window_diff'], abs(v['win_' + k] - rr['window']))
            if rr['n_window'] != len(idxCinW):
                checks['window_n_mismatch'] += 1
        # whole photo (W36) and cut (C36) scored on the strip's points
        for cam in 'UK':
            v['W36strip_' + cam] = float(np.median(lnr['W36_' + cam][idxSinW]))
            v['C36strip_' + cam] = float(np.median(lnr['C36_' + cam][idxSinC]))

        # depth shift in metres from giving the camera (K - U), C36 and W36
        for F, key in (('C', 'C36'), ('W', 'W36'), ('C', 'C18'), ('W', 'W18'), ('L', 'L36'), ('T', 'T36')):
            d = z[key + '_K'].astype(np.float64) - z[key + '_U'].astype(np.float64)
            v['dm_mean_' + key] = float(d.mean())
            v['dm_median_' + key] = float(np.median(d))
            v['dm_sd_' + key] = float(d.std())
            v['dm_range_' + key] = float(d.max() - d.min())
            # relative ratio K/U, to see whether the camera changes depth by a factor instead
            q = z[key + '_K'].astype(np.float64) / z[key + '_U'].astype(np.float64)
            v['ratio_sd_' + key] = float(q.std())

        # depth bands, true camera, 3,600 tokens, no turn: cut C36_K vs whole W36_K on the same (C) points
        dC = tr['C']
        lc = lnr['C36_K']
        lw = lnr['W36_K'][idxCinW]
        dW = tr['W']
        lwa = lnr['W36_K']
        for name, mC, mW in (('lt8', dC < 8, dW < 8), ('gt30', dC > 30, dW > 30)):
            v['n_' + name] = int(mC.sum())
            if mC.sum() == 0:
                for kk in ('bandC', 'bandWwin', 'bdiff_med', 'bdiff_medpp', 'bdiff_mean', 'bandC_mean'):
                    v[kk + '_' + name] = float('nan')
            else:
                v['bandC_' + name] = float(np.median(lc[mC]))
                v['bandC_mean_' + name] = float(np.mean(lc[mC]))
                v['bandWwin_' + name] = float(np.median(lw[mC]))
                v['bdiff_med_' + name] = v['bandC_' + name] - v['bandWwin_' + name]
                v['bdiff_medpp_' + name] = float(np.median(lc[mC] - lw[mC]))
                v['bdiff_mean_' + name] = float(np.mean(lc[mC] - lw[mC]))
            v['bandWall_' + name] = float(np.median(lwa[mW])) if mW.sum() else float('nan')
        # pooled arrays for pooled alternatives
        v['_lc'] = lc
        v['_dC'] = dC
        v['_lw'] = lw
        # 1-m bins on C36_K
        bi = np.clip(np.digitize(dC, edges) - 1, 0, nb - 1)
        med = np.full(nb, np.nan)
        cnt = np.zeros(nb, int)
        pm_harm = np.full(nb, np.nan)
        for b in np.unique(bi):
            s = lc[bi == b]
            med[b] = np.median(s)
            cnt[b] = len(s)
            pm_harm[b] = np.mean(np.abs(s + C_CONST) - np.abs(s))
        v['_binmed'] = med
        v['_bincnt'] = cnt
        v['_binharm_pm'] = pm_harm
        # cumulative bands nearer than D and beyond D, D = 1..80 m
        Ds = np.arange(1, 81)
        e_near = np.full(len(Ds), np.nan)
        e_far = np.full(len(Ds), np.nan)
        n_far = np.zeros(len(Ds), int)
        for j, D in enumerate(Ds):
            m = dC < D
            if m.any():
                e_near[j] = np.median(lc[m])
            m = dC > D
            n_far[j] = int(m.sum())
            if m.any():
                e_far[j] = np.median(lc[m])
        v['_e_near'] = e_near
        v['_e_far'] = e_far
        v['_n_far'] = n_far
        v['n_C'] = int(len(dC))
        v['n_C_lt12'] = int((dC < 12).sum())
        P[pid] = v

    assert sorted(P) == ids, 'points/records mismatch'
    drives = sorted(set(i.split('/')[0] for i in ids))
    drive_of = {i: i.split('/')[0] for i in ids}

    # ---------------- helpers ----------------
    def per_photo(fn):
        return np.array([fn(i) for i in ids], dtype=float)

    didx = np.array([drives.index(drive_of[i]) for i in ids])
    nd = len(drives)

    def drive_means(x):
        """photos equal within drive -> one value per drive (NaN photos skipped)."""
        out_ = np.full(nd, np.nan)
        for d in range(nd):
            s = x[didx == d]
            s = s[~np.isnan(s)]
            if len(s):
                out_[d] = s.mean()
        return out_

    def deq(x):
        dm = drive_means(x)
        return float(np.nanmean(dm))

    draws = {s: np.random.default_rng(s).integers(0, nd, size=(B, nd)) for s in SEEDS}

    def boot(stat_fn, *xs):
        """stat_fn(list of drive-mean arrays indexed by a draw) -> value; returns per-seed ends."""
        dms = [drive_means(x) for x in xs]
        los, his = [], []
        for s in SEEDS:
            idx = draws[s]
            vals = stat_fn(*[dm[idx] for dm in dms])  # each (B, nd)
            los.append(np.percentile(vals, 2.5))
            his.append(np.percentile(vals, 97.5))
        return {'lo': float(np.mean(los)), 'hi': float(np.mean(his)),
                'lo_sd': float(np.std(los, ddof=1)), 'hi_sd': float(np.std(his, ddof=1)),
                'n_seeds': len(SEEDS), 'B': B}

    mean_stat = lambda a: np.nanmean(a, axis=1)
    ratio_stat = lambda a, b: np.nanmean(a, axis=1) / np.nanmean(b, axis=1)
    gain_stat = lambda m, c: 100.0 * (1.0 - np.nanmean(c, axis=1) / np.nanmean(m, axis=1))

    new = lambda k: per_photo(lambda i: P[i]['new_' + k])
    rec = lambda s, c, fld: per_photo(lambda i: R[(i, s, c)][fld])

    res = {'checks': checks, 'n_photos': len(ids), 'n_drives': nd}

    # ---------------- per photo quantities ----------------
    T = {}
    for cam in 'UK':
        T['cut4_' + cam] = (new('C18_' + cam) - new('W18_' + cam) + new('C36_' + cam) - new('W36_' + cam)
                            + new('L18_' + cam) - new('T18_' + cam) + new('L36_' + cam) - new('T36_' + cam)) / 4
        T['gap_' + cam] = new('L36_' + cam) - rec('A0', cam, 'old')
        T['tok4_' + cam] = (new('W36_' + cam) - new('W18_' + cam) + new('T36_' + cam) - new('T18_' + cam)
                            + new('C36_' + cam) - new('C18_' + cam) + new('L36_' + cam) - new('L18_' + cam)) / 4
        T['tokW_' + cam] = new('W36_' + cam) - new('W18_' + cam)
        T['turn4_' + cam] = (new('T18_' + cam) - new('W18_' + cam) + new('T36_' + cam) - new('W36_' + cam)
                             + new('L18_' + cam) - new('C18_' + cam) + new('L36_' + cam) - new('C36_' + cam)) / 4
        T['turnLC36_' + cam] = new('L36_' + cam) - new('C36_' + cam)
        T['turnLC2_' + cam] = (new('L18_' + cam) - new('C18_' + cam) + new('L36_' + cam) - new('C36_' + cam)) / 2
        T['turnTW2_' + cam] = (new('T18_' + cam) - new('W18_' + cam) + new('T36_' + cam) - new('W36_' + cam)) / 2
        win = lambda k: per_photo(lambda i: P[i]['win_' + k])
        T['seen2_' + cam] = (new('C18_' + cam) - win('W18_' + cam) + new('C36_' + cam) - win('W36_' + cam)) / 2
        T['scored2_' + cam] = (win('W18_' + cam) - new('W18_' + cam) + win('W36_' + cam) - new('W36_' + cam)) / 2
        T['cutnoturn2_' + cam] = (new('C18_' + cam) - new('W18_' + cam) + new('C36_' + cam) - new('W36_' + cam)) / 2
        T['cutturn2_' + cam] = (new('L18_' + cam) - new('T18_' + cam) + new('L36_' + cam) - new('T36_' + cam)) / 2
        T['eqtpp_LpT36_' + cam] = new('Lp_' + cam) - new('T36_' + cam)
        T['eqtpp_LpW36_' + cam] = new('Lp_' + cam) - new('W36_' + cam)
        T['strip_' + cam] = new('S36_' + cam) - per_photo(lambda i: P[i]['W36strip_' + cam])
        T['strip_vsWall_' + cam] = new('S36_' + cam) - new('W36_' + cam)
        T['strip_vsC_' + cam] = new('S36_' + cam) - per_photo(lambda i: P[i]['C36strip_' + cam])
        T['A0old_' + cam] = rec('A0', cam, 'old')
        T['L36new_' + cam] = new('L36_' + cam)
        for k in ('C18', 'W18', 'C36', 'W36', 'L18', 'T18', 'L36', 'T36'):
            T['c%s_%s' % (k, cam)] = new('%s_%s' % (k, cam))
    for k in ('W36', 'C36'):
        e = new(k + '_K')
        T['abs_' + k] = np.abs(e)
        T['absc_' + k] = np.abs(e + C_CONST)

    # per-photo table
    with open(os.path.join(out, 'per_photo.csv'), 'w', newline='') as fh:
        cols = sorted(T)
        w = csv.writer(fh)
        w.writerow(['id', 'drive'] + cols)
        for j, i in enumerate(ids):
            w.writerow([i, drive_of[i]] + ['%.6f' % T[c][j] for c in cols])

    def put(name, x, interval=False):
        d = {'point': deq(x)}
        if interval:
            d.update(boot(mean_stat, x))
        res[name] = d
        return d

    for cam in 'UK':
        put('cut4_' + cam, T['cut4_' + cam], True)
        put('gap_' + cam, T['gap_' + cam], True)
        r = {'point': deq(T['cut4_' + cam]) / deq(T['gap_' + cam])}
        r.update(boot(ratio_stat, T['cut4_' + cam], T['gap_' + cam]))
        res['share_' + cam] = r
        for k in ('tok4', 'tokW', 'turn4', 'turnLC36', 'turnLC2', 'turnTW2', 'scored2', 'cutnoturn2', 'cutturn2'):
            put('%s_%s' % (k, cam), T['%s_%s' % (k, cam)])
        for k in ('seen2', 'eqtpp_LpT36', 'eqtpp_LpW36', 'strip', 'strip_vsWall', 'strip_vsC'):
            put('%s_%s' % (k, cam), T['%s_%s' % (k, cam)], True)
        # photos-equal alternatives
        res['photos_equal_cut4_' + cam] = float(np.mean(T['cut4_' + cam]))
        res['photos_equal_gap_' + cam] = float(np.mean(T['gap_' + cam]))
    # gap from the stored errors (alternative): published (dimed) minus stored old (D001_main)
    old = {}
    for r in csv.DictReader(open(old_path)):
        if r['domain'] == 'kitti' and r['model'] == 'A.vitl':
            old[(r['source'], {'unknown': 'U', 'known': 'K'}[r['cam']])] = float(r['log_ratio_median_of_medians'])
    dz = np.load(dimed_path, allow_pickle=False)
    runs = list(dz['runs'])
    fn = list(dz['fn'])
    pub = {}
    for cam, run in (('U', 'moge2_vitl_normal'), ('K', 'moge2_vitl_normal_withK')):
        j = runs.index(run)
        for i in ids:
            pub[(i, cam)] = float(dz['E'][fn.index(i), j])
    for cam in 'UK':
        so = per_photo(lambda i: old[(i, cam)])
        sp = per_photo(lambda i: pub[(i, cam)])
        T['stored_gap_' + cam] = sp - so
        put('stored_gap_' + cam, sp - so, True)
        r = {'point': deq(T['cut4_' + cam]) / deq(sp - so)}
        r.update(boot(ratio_stat, T['cut4_' + cam], sp - so))
        res['share_vs_stored_gap_' + cam] = r
        # reproduction tolerances
        d_old = np.abs(T['A0old_' + cam] - so)
        d_pub = np.abs(T['L36new_' + cam] - sp)
        res['repro_old_' + cam] = {'median': float(np.median(d_old)), 'max': float(np.max(d_old)),
                                   'mean': float(np.mean(d_old))}
        res['repro_pub_' + cam] = {'median': float(np.median(d_pub)), 'max': float(np.max(d_pub)),
                                   'mean': float(np.mean(d_pub))}
        # difference of the middle photos (median of each set) as another reading
        res['repro_old_medians_' + cam] = float(abs(np.median(T['A0old_' + cam]) - np.median(so)))
        res['repro_pub_medians_' + cam] = float(abs(np.median(T['L36new_' + cam]) - np.median(sp)))
        res['n_stored_old_' + cam] = int(len(so))

    # count of photos moving in the directions of the cut effect
    cu, ck = T['cut4_U'], T['cut4_K']
    res['count_dir'] = {
        'mean4_both': int(np.sum((cu < 0) & (ck > 0))),
        'mean4_U': int(np.sum(cu < 0)), 'mean4_K': int(np.sum(ck > 0)),
        'each4_both': int(np.sum(np.all(np.stack([
            T['cC18_U'] - T['cW18_U'], T['cC36_U'] - T['cW36_U'], T['cL18_U'] - T['cT18_U'], T['cL36_U'] - T['cT36_U']]) < 0, axis=0)
            & np.all(np.stack([
                T['cC18_K'] - T['cW18_K'], T['cC36_K'] - T['cW36_K'], T['cL18_K'] - T['cT18_K'], T['cL36_K'] - T['cT36_K']]) > 0, axis=0))),
        'gap_both': int(np.sum((T['gap_U'] < 0) & (T['gap_K'] > 0))),
        'all_steps_mean4_both': int(np.sum((cu < 0) & (ck > 0) & (T['tok4_U'] < 0) & (T['tok4_K'] < 0)
                                           & (T['turn4_U'] > 0) & (T['turn4_K'] < 0))),
    }

    # constant gain, true camera, 3,600 tokens, no turn: whole W36 and cut C36
    for k in ('W36', 'C36'):
        r = {'point': 100.0 * (1 - deq(T['absc_' + k]) / deq(T['abs_' + k]))}
        r.update(boot(gain_stat, T['abs_' + k], T['absc_' + k]))
        res['gain_const_' + k] = r
        res['M_' + k] = deq(T['abs_' + k])
        res['Mc_' + k] = deq(T['absc_' + k])
        res['photos_equal_gain_const_' + k] = 100.0 * (1 - np.mean(T['absc_' + k]) / np.mean(T['abs_' + k]))

    # field of view
    for s in ('C36', 'W36', 'C18', 'W18', 'L36', 'T36'):
        fov = rec(s, 'U', 'fov')
        ft = rec(s, 'U', 'fov_true')
        res['fov_' + s] = {'median_model': float(np.median(fov)), 'median_true': float(np.median(ft)),
                           'deq_mean_model': deq(fov), 'mean_model': float(np.mean(fov))}

    # depth shift in metres
    for s in ('C36', 'W36', 'C18', 'W18', 'L36', 'T36'):
        mm = per_photo(lambda i: P[i]['dm_mean_' + s])
        md = per_photo(lambda i: P[i]['dm_median_' + s])
        sd = per_photo(lambda i: P[i]['dm_sd_' + s])
        rg = per_photo(lambda i: P[i]['dm_range_' + s])
        res['dm_' + s] = {'deq_mean_of_photo_means': deq(mm), 'photos_equal_mean': float(np.mean(mm)),
                          'deq_mean_of_photo_medians': deq(md), 'max_within_photo_sd': float(np.max(sd)),
                          'max_within_photo_range': float(np.max(rg)),
                          'max_ratio_sd': float(np.max(per_photo(lambda i: P[i]['ratio_sd_' + s])))}

    # depth bands
    for name in ('lt8', 'gt30'):
        for k in ('bdiff_med', 'bdiff_medpp', 'bdiff_mean', 'bandC', 'bandC_mean'):
            x = per_photo(lambda i: P[i]['%s_%s' % (k, name)])
            put('%s_%s' % (k, name), x, k == 'bdiff_med' or k == 'bdiff_medpp')
            res['%s_%s' % (k, name)]['n_photos_with_points'] = int(np.sum(~np.isnan(x)))
        x = per_photo(lambda i: P[i]['bandC_' + name]) - per_photo(lambda i: P[i]['bandWall_' + name])
        put('bdiff_Wall_' + name, x, True)
        # pooled
        lc = np.concatenate([P[i]['_lc'] for i in ids])
        dC = np.concatenate([P[i]['_dC'] for i in ids])
        lw = np.concatenate([P[i]['_lw'] for i in ids])
        m = dC < 8 if name == 'lt8' else dC > 30
        res['pooled_' + name] = {'bandC_median': float(np.median(lc[m])), 'bandC_mean': float(np.mean(lc[m])),
                                 'diff_of_medians': float(np.median(lc[m]) - np.median(lw[m])),
                                 'median_of_diff': float(np.median(lc[m] - lw[m])), 'n_points': int(m.sum())}

    # constant: harm by 1-m depth bin (C36_K)
    binmed = np.stack([P[i]['_binmed'] for i in ids])  # (40, nb)
    bincnt = np.stack([P[i]['_bincnt'] for i in ids])
    harm_band = np.abs(binmed + C_CONST) - np.abs(binmed)  # per photo, per bin (NaN where no points)
    harm_deq = np.array([deq(harm_band[:, b]) if np.any(~np.isnan(harm_band[:, b])) else np.nan for b in range(nb)])
    # pooled per point
    lc = np.concatenate([P[i]['_lc'] for i in ids])
    dC = np.concatenate([P[i]['_dC'] for i in ids])
    bi = np.clip(np.digitize(dC, edges) - 1, 0, nb - 1)
    harm_pp = np.array([np.mean(np.abs(lc[bi == b] + C_CONST) - np.abs(lc[bi == b])) if np.any(bi == b) else np.nan
                        for b in range(nb)])
    help_photos_bin = np.array([int(np.sum(harm_band[:, b] < 0)) for b in range(nb)])
    have_photos_bin = np.array([int(np.sum(~np.isnan(harm_band[:, b]))) for b in range(nb)])

    def first_cross(h):
        for b in range(nb):
            if not np.isnan(h[b]) and h[b] <= 0:
                return int(edges[b])
        return None

    def last_harm_run(h):
        # end of the first run of harmed bins starting at the nearest bin
        b = 0
        while b < nb and (np.isnan(h[b]) or h[b] > 0):
            b += 1
        return int(edges[b]) if b < nb else None

    e_near = np.stack([P[i]['_e_near'] for i in ids])
    e_far = np.stack([P[i]['_e_far'] for i in ids])
    Ds = np.arange(1, 81)
    harm_near_deq = np.array([deq(np.abs(e_near[:, j] + C_CONST) - np.abs(e_near[:, j])) for j in range(len(Ds))])
    help_far_cnt = np.array([int(np.sum((np.abs(e_far[:, j] + C_CONST) < np.abs(e_far[:, j])))) for j in range(len(Ds))])
    have_far = np.array([int(np.sum(~np.isnan(e_far[:, j]))) for j in range(len(Ds))])
    first_far_most = next((int(Ds[j]) for j in range(len(Ds)) if help_far_cnt[j] > 20), None)
    first_far_most_stay = None
    for j in range(len(Ds)):
        if all(help_far_cnt[jj] > 20 for jj in range(j, len(Ds)) if have_far[jj] > 20):
            first_far_most_stay = int(Ds[j])
            break
    first_far_most_have = next((int(Ds[j]) for j in range(len(Ds)) if have_far[j] and help_far_cnt[j] > have_far[j] / 2), None)
    # per-bin majority of photos with points in that bin, beyond which it stays majority (bins with >= 10 photos)
    bin_most = None
    for b in range(nb):
        ok = [help_photos_bin[bb] > have_photos_bin[bb] / 2 for bb in range(b, nb) if have_photos_bin[bb] >= 10]
        if ok and all(ok) and have_photos_bin[b] > 0:
            bin_most = int(edges[b])
            break
    last_near_harm = None
    for j in range(len(Ds)):
        if np.isnan(harm_near_deq[j]):
            continue
        if harm_near_deq[j] > 0:
            last_near_harm = int(Ds[j])
        else:
            break
    res['const_bins'] = {
        'edges_m': edges[:31].tolist(),
        'harm_deq_by_bin': [None if np.isnan(x) else round(float(x), 5) for x in harm_deq[:30]],
        'harm_pooled_points_by_bin': [None if np.isnan(x) else round(float(x), 5) for x in harm_pp[:30]],
        'photos_helped_by_bin': help_photos_bin[:30].tolist(),
        'photos_with_points_by_bin': have_photos_bin[:30].tolist(),
        'first_bin_help_deq': first_cross(harm_deq),
        'first_bin_help_pooled': first_cross(harm_pp),
        'cumulative_near_last_D_harm_deq': last_near_harm,
        'harm_near_deq_by_D': [round(float(x), 5) for x in harm_near_deq[:30]],
        'help_far_count_by_D': help_far_cnt[:40].tolist(),
        'have_far_by_D': have_far[:40].tolist(),
        'first_D_far_helped_on_most_of_40': first_far_most,
        'first_D_far_helped_most_and_stays': first_far_most_stay,
        'first_D_far_helped_most_of_photos_with_points': first_far_most_have,
        'first_bin_majority_helped_beyond': bin_most,
    }
    # share of points under 12 m
    nC = per_photo(lambda i: P[i]['n_C'])
    n12 = per_photo(lambda i: P[i]['n_C_lt12'])
    res['share_lt12'] = {'pooled': float(n12.sum() / nC.sum()), 'deq_mean_of_photo_shares': deq(n12 / nC),
                         'photos_equal_mean': float(np.mean(n12 / nC))}
    # tokens per pixel ratio from stored shapes
    rat = per_photo(lambda i: (R[(i, 'W36', 'U')]['hw'][0] * R[(i, 'W36', 'U')]['hw'][1])
                    / (R[(i, 'C36', 'U')]['hw'][0] * R[(i, 'C36', 'U')]['hw'][1]))
    res['tpp_ratio'] = {'median': float(np.median(rat)), 'min': float(rat.min()), 'max': float(rat.max()),
                        'arith_1242_750': 1242 / 750}
    # dates
    from collections import Counter
    dates = Counter(i[:10] for i in ids)
    res['dates'] = dict(dates)
    res['photos_most_common_date'] = dates.most_common(1)[0]
    res['drives'] = drives

    with open(os.path.join(out, 'stage1.json'), 'w') as fh:
        json.dump(res, fh, indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
