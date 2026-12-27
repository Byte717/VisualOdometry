"""VOD-DESC: HYB221 per-image log-scale gap to the teacher (vitl). Descriptive/diagnostic; reads records only.
GT depth and the teacher-l swap are used for diagnosis only, never as deployable inputs. CPU, numpy only."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[2]                                  # DepthModelMax_Research
SCRATCH = ROOT / '.scratch/v5_macos_20261216/vod'
HYB = 'vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0'
FAMS = ('ARKitScenes', 'Argoverse2', 'Taskonomy')


def rows(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def u_rows(p):
    return {r['id']: r for r in rows(p) if r['mode'] == 'U'}


def stats(v):
    v = np.asarray(v, float)
    return dict(n=int(v.size), mean=float(v.mean()), sd=float(v.std(ddof=1)) if v.size > 1 else None,
                rms=float(np.sqrt(np.mean(v * v))), min=float(v.min()), max=float(v.max()),
                median=float(np.median(v)), n_pos=int((v > 0).sum()))


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 3 or x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def ranks(v):
    return np.argsort(np.argsort(v, kind='stable'), kind='stable')


def fit(x, y, groups):
    """frame-level r / slope / R2, plus the correlation of the group means."""
    r = corr(x, y)
    g = defaultdict(list)
    for i, k in enumerate(groups):
        g[k].append(i)
    gx = [np.mean([x[i] for i in v]) for v in g.values()]
    gy = [np.mean([y[i] for i in v]) for v in g.values()]
    return dict(n=len(x), n_groups=len(g), r=r, R2=None if r is None else r * r,
                spearman=corr(ranks(x), ranks(y)),
                slope=None if r is None else float(np.polyfit(x, y, 1)[0]), r_group_means=corr(gx, gy))


def absrel(e):
    return float(np.mean(np.abs(np.expm1(e))))


def depth_stats(fid, fam):
    with np.load(SCRATCH / 'data/native' / fam / f'{fid}.npz', allow_pickle=False) as z:
        d, v = z['depth'], z['valid']
        d = d[v]
        w = z['K_rgb'][0, 0]
    p5, p50, p95 = np.percentile(d, (5, 50, 95))
    return dict(gt_p5=float(p5), gt_med=float(p50), gt_p95=float(p95), gt_fx_px=float(w))


def main(argc: int, *argv: str) -> int:
    out = Path(__file__).resolve().parent
    ev = EXP / 'VOD-E024_eval'
    S, T = u_rows(ev / f'{HYB}_dev/per_image.csv'), u_rows(ev / 'L1200_dev/per_image.csv')
    B = u_rows(ev / 'B1200_dev/per_image.csv')
    assert set(S) == set(T) == set(B) and len(S) == 104
    dump = SCRATCH / 'cache/teacher_eval'
    res, dev = {}, []
    for i in sorted(S):
        s, t = S[i], T[i]
        with np.load(dump / f'VOD-E024_eval__{HYB}_dev' / f'{i}.npz') as z:
            es = z['U'].astype(np.float64)
        dl = float(s['log_metric_scale']) - float(t['log_metric_scale'])
        ars, art, arsw = float(s['raw_absrel']), float(t['raw_absrel']), absrel(es - dl)
        assert abs(absrel(es) - ars) < 1e-5
        dm = float(s['mean_log']) - float(t['mean_log'])
        dev.append(dict(id=i, family=s['family'], group=s['group'], dl_lp=100 * dl, ar_s=ars, ar_t=art, ar_swap=arsw,
                        ar_b=float(B[i]['raw_absrel']), U_lp=100 * np.log(ars / art), U_swap_lp=100 * np.log(arsw / art),
                        meanlog_t_lp=100 * float(t['mean_log']), meanlog_s_lp=100 * float(s['mean_log']),
                        dmeanlog_lp=100 * dm, dother_lp=100 * (dm - dl),
                        dphi_lp=100 * np.log(float(s['pred_fx_n']) / float(t['pred_fx_n'])),
                        l_t=float(t['log_metric_scale']), l_s=float(s['log_metric_scale']),
                        phi_t=float(np.log(float(t['pred_fx_n']))), phi_s=float(np.log(float(s['pred_fx_n']))),
                        shift_s=float(s['shift']), aspect=float(s['img_h0']) / float(s['img_w0']),
                        h0=int(s['img_h0']), w0=int(s['img_w0']), **depth_stats(i, s['family'])))

    def fr(sel, key):
        return float(100 * np.log(np.mean([x[key] for x in sel]) / np.mean([x['ar_t'] for x in sel])))

    bygroup = defaultdict(list)
    for x in dev:
        bygroup[(x['family'], x['group'])].append(x)
    q1 = dict(all=stats([x['dl_lp'] for x in dev]), family={}, group=[])
    for f in FAMS:
        sel = [x for x in dev if x['family'] == f]
        gs = sorted({x['group'] for x in sel})
        gm = [np.mean([x['dl_lp'] for x in bygroup[(f, g)]]) for g in gs]
        within = np.concatenate([[x['dl_lp'] - gm[k] for x in bygroup[(f, g)]] for k, g in enumerate(gs)])
        loo = {g: dict(U=fr([x for x in sel if x['group'] != g], 'ar_s'),
                       U_swap=fr([x for x in sel if x['group'] != g], 'ar_swap')) for g in gs}
        tot = sum(x['ar_s'] - x['ar_swap'] for x in sel)
        q1['family'][f] = dict(stats([x['dl_lp'] for x in sel]), n_groups=len(gs), group_means=stats(gm),
                               within_group_rms=float(np.sqrt(np.mean(within ** 2))), U=fr(sel, 'ar_s'),
                               U_swap=fr(sel, 'ar_swap'), absrel_t=float(np.mean([x['ar_t'] for x in sel])),
                               absrel_s=float(np.mean([x['ar_s'] for x in sel])),
                               meanlog_t=stats([x['meanlog_t_lp'] for x in sel]),
                               meanlog_s=stats([x['meanlog_s_lp'] for x in sel]),
                               dother=stats([x['dother_lp'] for x in sel]), leave_one_group_out=loo)
        for g in gs:
            v = bygroup[(f, g)]
            q1['group'].append(dict(family=f, group=g, **stats([x['dl_lp'] for x in v]), U=fr(v, 'ar_s'),
                                    U_swap=fr(v, 'ar_swap'), absrel_t=float(np.mean([x['ar_t'] for x in v])),
                                    meanlog_t=float(np.mean([x['meanlog_t_lp'] for x in v])),
                                    dother=float(np.mean([x['dother_lp'] for x in v])),
                                    share_of_family_swap_gain=float(sum(x['ar_s'] - x['ar_swap'] for x in v) / tot)))
    res['U_family_mean'] = dict(actual=float(np.mean([q1['family'][f]['U'] for f in FAMS])),
                                swap=float(np.mean([q1['family'][f]['U_swap'] for f in FAMS])))
    # split the swap effect: remove only the family-mean dl (shift) vs only the per-image deviation (spread)
    for x in dev:
        with np.load(dump / f'VOD-E024_eval__{HYB}_dev' / f"{x['id']}.npz") as z:
            es = z['U'].astype(np.float64)
        b = q1['family'][x['family']]['mean'] / 100
        x['ar_noshift'], x['ar_nospread'] = absrel(es - b), absrel(es - (x['dl_lp'] / 100 - b))
    for f in FAMS:
        sel = [x for x in dev if x['family'] == f]
        other = np.array([x['meanlog_s_lp'] - x['dl_lp'] for x in sel])
        dl = np.array([x['dl_lp'] for x in sel])
        big = sorted(sel, key=lambda x: x['ar_swap'] - x['ar_s'])
        tot = sum(x['ar_s'] - x['ar_swap'] for x in sel)
        q1['family'][f].update(
            U_remove_family_mean_dl=fr(sel, 'ar_noshift'), U_remove_per_image_deviation=fr(sel, 'ar_nospread'),
            n_dl_same_sign_as_other_error=int((dl * other > 0).sum()),
            top4_frames_share_of_swap_gain=float(sum(x['ar_s'] - x['ar_swap'] for x in big[:4]) / tot),
            top4_frames=[dict(id=x['id'], group=x['group'], dl_lp=x['dl_lp']) for x in big[:4]])
    res['q1_dev'] = q1

    # train: subject npz 'ell' is the student's own scale-head output; teacher.npz 'ell' the teacher's
    feat = EXP / 'VOD-E028_spr/features'
    with np.load(feat / f'ST-{HYB[5:]}.npz' if (feat / f'ST-{HYB[5:]}.npz').exists()
                 else feat / f'ST-{HYB.replace("vitl-", "")}.npz') as z:
        sl, sids = z['ell'].astype(float), z['ids'].tolist()
    with np.load(feat / 'teacher.npz') as z:
        tl, tids = z['ell'].astype(float), z['ids'].tolist()
    assert sids == tids
    meta = {r['id']: r for r in rows(EXP / 'VOD-E028_spr/frames.csv')}
    ttr = u_rows(EXP / 'VOD-E003_teacher_baselines/L1200_train/per_image.csv')
    train = []
    for k, i in enumerate(sids):
        f, r = meta[i]['dataset'], ttr[i]
        assert abs(float(r['log_metric_scale']) - tl[k, 0]) < 1e-5
        train.append(dict(id=i, family=f, group=meta[i]['group'], dl_lp=100 * (sl[k, 0] - tl[k, 0]),
                          dl_allviews=(100 * (sl[k] - tl[k])).tolist(), l_t=tl[k, 0], l_s=sl[k, 0],
                          phi_t=float(np.log(float(r['pred_fx_n']))), ar_t=float(r['raw_absrel']),
                          meanlog_t_lp=100 * float(r['mean_log']), h0=int(r['img_h0']), w0=int(r['img_w0']),
                          aspect=float(r['img_h0']) / float(r['img_w0']), **depth_stats(i, f)))
    res['train'] = {}
    for f in ('all',) + FAMS:
        sel = [x for x in train if f in ('all', x['family'])]
        gs = sorted({(x['family'], x['group']) for x in sel})
        res['train'][f] = dict(view0=stats([x['dl_lp'] for x in sel]), n_groups=len(gs),
                               all8views=stats(np.concatenate([x['dl_allviews'] for x in sel])),
                               group_means=stats([np.mean([x['dl_lp'] for x in sel if (x['family'], x['group']) == g])
                                                  for g in gs]),
                               teacher_absrel=float(np.mean([x['ar_t'] for x in sel])),
                               teacher_meanlog=stats([x['meanlog_t_lp'] for x in sel]))

    # Q3: dev against the train range
    q3 = {}
    for f in FAMS:
        a, b = [x for x in train if x['family'] == f], [x for x in dev if x['family'] == f]
        q3[f] = dict(n_train=len(a), n_train_groups=len({x['group'] for x in a}), n_dev=len(b),
                     n_dev_groups=len({x['group'] for x in b}),
                     shared_groups=sorted({x['group'] for x in a} & {x['group'] for x in b}),
                     sizes_train=sorted({f"{x['h0']}x{x['w0']}:{sum(y['h0'] == x['h0'] and y['w0'] == x['w0'] for y in a)}" for x in a}),
                     sizes_dev=sorted({f"{x['h0']}x{x['w0']}:{sum(y['h0'] == x['h0'] and y['w0'] == x['w0'] for y in b)}" for x in b}))
        for key in ('l_t', 'phi_t', 'gt_p5', 'gt_med', 'gt_p95', 'l_s'):
            tr, de = [x[key] for x in a], [x[key] for x in b]
            q3[f][key] = dict(train=stats(tr), dev=stats(de),
                              dev_outside_train_range=sum(v < min(tr) or v > max(tr) for v in de),
                              std_mean_diff=float((np.mean(de) - np.mean(tr)) / np.std(tr, ddof=1)))
    res['q3'] = q3

    # Q2
    q2 = {}
    for f in ('all',) + FAMS:
        sel = [x for x in dev if f in ('all', x['family'])]
        g = [(x['family'], x['group']) for x in sel]
        col = lambda k: np.array([x[k] for x in sel])
        aligned = col('dl_lp') * np.sign(col('meanlog_t_lp') + col('dother_lp'))
        q2[f] = {
            'U_vs_dl': fit(col('dl_lp'), col('U_lp'), g),
            'U_vs_absdl': fit(np.abs(col('dl_lp')), col('U_lp'), g),
            'U_vs_dl_signed_along_other_error': fit(aligned, col('U_lp'), g),
            'swapeffect_vs_dl_signed_along_other_error': fit(aligned, col('U_lp') - col('U_swap_lp'), g),
            'var_of_U_removed_by_swap': float(1 - np.var(col('U_swap_lp')) / np.var(col('U_lp'))),
            'mean_frame_U': float(col('U_lp').mean()), 'mean_frame_U_swap': float(col('U_swap_lp').mean())}
    res['q2'] = q2

    # Q4: GT-free student-side quantities against dl (within all, and per family)
    q4 = {}
    for split, data, keys in (('train', train, ('l_s', 'aspect')),
                              ('dev', dev, ('l_s', 'phi_s', 'shift_s', 'aspect'))):
        q4[split] = {}
        for f in ('all',) + FAMS:
            sel = [x for x in data if f in ('all', x['family'])]
            g = [(x['family'], x['group']) for x in sel]
            q4[split][f] = {k: fit(np.array([x[k] for x in sel]), np.array([x['dl_lp'] for x in sel]), g)
                            for k in keys}
    res['q4'] = q4
    res['not_in_records'] = ['student predicted focal (phi) and shift on train frames',
                             'teacher or student predicted depth range']
    res['dev_frames'] = dev
    res['train_frames'] = [{k: v for k, v in x.items() if k != 'dl_allviews'} for x in train]
    (out / 'results.json').write_text(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
