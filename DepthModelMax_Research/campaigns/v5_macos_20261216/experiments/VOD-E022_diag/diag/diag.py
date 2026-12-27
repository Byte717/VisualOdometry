"""VOD-E022 quantitative diagnosis (tag diag). DESCRIPTIVE / DIAGNOSTIC ONLY; not a registered read.

Read-only on the repository and campaign. CPU numpy only; no torch, no model loading, no MPS.
Writes only under /private/tmp/claude-502/s/825626827942/scratchpad/e022diag/diag/.

Run (repository root):
  source /Users/Shared/Code/Globals/globalEnv/bin/activate && python diag.py

Definitions (all natural-log units; x100 = log-points, lp):
  r_p = D^_p / D_p on scored pixels of one image (D^ prediction, D GT planar depth, metres).
  s_i = ln s*_i, s*_i = argmin_s mean_p |s r_p - 1| (AbsRel-optimal multiplicative factor; weighted lower median of
        1/r_p with weights r_p; teacher_eval.ratio_metrics). s_i > 0: prediction too NEAR (needs scaling up).
        s_i is GT-derived: oracle diagnostic only.
  raw_absrel_i = mean_p |r_p - 1|; oracle_absrel_i = mean_p |e^{s_i} r_p - 1|; medalign_absrel_i = mean_p
        |r_p e^{-median ln r} - 1|.
  Family statistic (harness): M_d(row) = mean over family-d images of the metric; log ratio vs L:
        100 * ln(M_d(S)/M_d(L)), averaged with equal weight over the 3 families.
  Mask: 'common' = a pixel is scored if GT-valid and every row of the row set gives a finite positive depth there
        (re-scored from the per-pixel float16 log-ratio dumps exactly as teacher_eval.Analysis._common).
  Bootstrap: group-clustered, family-stratified, paired, 10,000 draws, seed 20261224, labels/seeding identical to
        harness.compare_table / teacher_eval.Analysis.paired_ratio / harness.paired_diff; one-sided 95%: LB = 5th,
        UB = 95th percentile.
Teacher-referenced (GT-free except the GT-valid pixel set) per-image quantities, student S vs teacher L (same image):
  dlms_i  = log_metric_scale_S - log_metric_scale_L (scale-head output; identical in U/K/Kc rows of one forward).
  dfoc_i  = ln(pred_fx_n_S / pred_fx_n_L) (U readout focal).
  m_SL_i(mode) = median_p [ln(D^_S,p / D^_L,p)] over common-mask pixels (= median of dump_S - dump_L; the GT depth
        cancels). Depth-level discrepancy student vs teacher.
"""
import csv
import hashlib
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path('/Users/Shared/Code/Projects/VisualOdometry')
CAMP = REPO / 'DepthModelMax_Research' / 'campaigns' / 'v5_macos_20261216'
EXP = CAMP / 'experiments'
OUT = Path('/private/tmp/claude-502/s/825626827942/scratchpad/e022diag/diag')
SEED, DRAWS, TOK, SPLIT, MIN_PIXELS = 20261224, 10000, 1200, 'dev_select', 50
ARMS = {'a': 'VOD-E022_a_heal_tied_lr2e5', 'b1': 'VOD-E022_b1_heal_tied_heads',
        'a2': 'VOD-E022_a2_heal_width_lr2e5', 'b2': 'VOD-E022_b2_heal_width_heads'}
ARM_DESC = {'a': 'T-ps+wf trunk, tap L_heal, lr 2e-5', 'b1': 'T-ps+wf trunk, --objective heads, lr 2e-5',
            'a2': 'W-ridge trunk, tap L_heal, lr 2e-5', 'b2': 'W-ridge trunk, --objective heads, lr 2e-5'}
UPS = ('u0000', 'u0100', 'u0250')
CTRL_ARM = 'b1'                     # the heal_ab / heal_b analyses read controls from the b1 run
MODES = ('U', 'K', 'Kc')
METRICS = ('raw_absrel', 'oracle_absrel', 's_i', 'delta1', 'signed_log', 'mean_log', 'medalign_absrel')
NUM = set(METRICS) | {'n', 'n_excluded', 'focal_log_err', 'kc_factor', 'pred_fx_n', 'gt_fx_n', 'log_metric_scale',
                      'shift', 'n_gt'}
FAMS = ('ARKitScenes', 'Argoverse2', 'Taskonomy')
ANALYSES = {'heal_b': EXP / 'VOD-E022_heal_b_analysis', 'heal_ab': EXP / 'VOD-E022_heal_ab_analysis',
            'a': EXP / 'VOD-E022_a_analysis', 'a2': EXP / 'VOD-E022_a2_analysis'}
SHA = {}


def sha256(p: Path) -> str:
    p = Path(p)
    if str(p) not in SHA:
        h = hashlib.sha256()
        with p.open('rb') as fh:
            for b in iter(lambda: fh.read(1 << 20), b''):
                h.update(b)
        SHA[str(p)] = h.hexdigest()
    return SHA[str(p)]


def rel(p) -> str:
    try:
        return str(Path(p).relative_to(REPO))
    except ValueError:
        return str(p)


# ------------------------------------------------------------------------------------------------------------------
# rows
# ------------------------------------------------------------------------------------------------------------------
def label(arm: str, u: str) -> str:
    return f'{ARMS[arm]}@{u}'


def row_dir(lab: str) -> Path:
    if lab in ('vitl', 'vitb'):
        return EXP / ARMS[CTRL_ARM] / 'harness_reads' / ('L1200_dev' if lab == 'vitl' else 'B1200_dev')
    arm = lab.split('@')[0]
    return EXP / arm / 'harness_reads' / f'{lab}_dev'


def ctrl_dir(arm: str, lab: str) -> Path:
    return EXP / ARMS[arm] / 'harness_reads' / ('L1200_dev' if lab == 'vitl' else 'B1200_dev')


def read_csv(p: Path):
    out = defaultdict(dict)          # mode -> fid -> row
    sha256(p)
    with Path(p).open() as fh:
        for r in csv.DictReader(fh):
            for k in NUM:
                if k in r:
                    v = r[k]
                    r[k] = float(v) if v not in ('', None) else float('nan')
            out[r['mode']][r['id']] = r
    return out


def read_analysis_csv(p: Path):
    """An analysis per_image.csv (A.per_image(): common-mask metrics) -> data[label][mode][fid]."""
    out = defaultdict(lambda: defaultdict(dict))
    sha256(p)
    with Path(p).open() as fh:
        for r in csv.DictReader(fh):
            if r['status'] != 'ok':
                continue
            d = {k: float(r[k]) for k in METRICS}
            d.update(family=r['family'], group=r['group'], n=int(r['n']), focal_log_err=float(r['focal_log_err']))
            out[r['model']][r['mode']][r['id']] = d
    return out


def all_labels():
    return ['vitl', 'vitb'] + [label(a, u) for a in ('a', 'b1', 'a2', 'b2') for u in UPS]


# ------------------------------------------------------------------------------------------------------------------
# scoring (mirrors teacher_eval.ratio_metrics exactly)
# ------------------------------------------------------------------------------------------------------------------
def ratio_metrics(r: np.ndarray) -> dict:
    n = len(r)
    rd = r[::-1]
    cw = np.cumsum(rd)
    s_star = float(1.0 / rd[min(n - 1, int(np.searchsorted(cw, 0.5 * cw[-1])))])
    med = math.log(r[(n - 1) // 2])
    return dict(raw_absrel=float(np.mean(np.abs(r - 1))), s_i=math.log(s_star),
                oracle_absrel=float(np.mean(np.abs(s_star * r - 1))),
                delta1=float(np.mean(np.maximum(r, 1.0 / r) < 1.25)), signed_log=med,
                mean_log=float(np.mean(np.log(r))), medalign_absrel=float(np.mean(np.abs(r * math.exp(-med) - 1))))


def common_mask(labels, own, extras_ref=None):
    """teacher_eval.Analysis._common on the row set `labels`. With extras_ref='vitl', also per-image teacher-
    referenced quantities for every other row (U and K): m_SL (median log depth ratio S/L), shape discrepancy, and
    two counterfactual AbsRels (diagnostics)."""
    data = {lab: {m: {} for m in MODES} for lab in labels}
    extras = {lab: {m: {} for m in ('U', 'K')} for lab in labels}
    excluded = {}
    dump_dirs = {}
    for lab in labels:
        cfg = json.loads((row_dir(lab) / 'config.json').read_text())
        dump_dirs[lab] = Path(cfg['dump_dir'])
    fids = sorted({fid for lab in labels for m in MODES for fid in own[lab][m]})
    for fid in fids:
        kms = [(lab, m) for lab in labels for m in MODES if fid in own[lab][m]]
        failed = [km for km in kms if own[km[0]][km[1]][fid]['status'] != 'ok'
                  and 'too_few_pixels' not in own[km[0]][km[1]][fid]['reason']]
        if failed:
            excluded[fid] = f'row failed {failed[0]}'
            continue
        arrays, shas = {}, set()
        for lab in labels:
            p = dump_dirs[lab] / f'{fid}.npz'
            with np.load(p, allow_pickle=False) as z:
                shas.add(str(z['gt_valid_sha']))
                for m in ('U', 'K'):
                    arrays[(lab, m)] = z[m].astype(np.float64)
        if len(shas) != 1:
            raise ValueError(f'{fid}: GT-valid masks differ between rows')
        lr = {}
        for lab, m in kms:
            base = arrays[(lab, 'U' if m == 'Kc' else m)]
            kc = own[lab][m][fid]['kc_factor']
            if m == 'Kc' and not (np.isfinite(kc) and kc > 0):
                lr = None
                break
            lr[(lab, m)] = base + (math.log(kc) if m == 'Kc' else 0.0)
        if lr is None:
            excluded[fid] = 'Kc factor missing'
            continue
        valid = np.logical_and.reduce([np.isfinite(v) for v in lr.values()])
        n = int(valid.sum())
        if n < MIN_PIXELS:
            excluded[fid] = f'common mask {n} < {MIN_PIXELS}'
            continue
        for (lab, m), v in lr.items():
            r = np.sort(np.exp(v[valid]))
            row = own[lab][m][fid]
            d = ratio_metrics(r)
            d.update(family=row['family'], group=row['group'], n=n, n_excluded=int(len(valid) - n),
                     focal_log_err=row['focal_log_err'])
            data[lab][m][fid] = d
        if extras_ref:
            for m in ('U', 'K'):
                lref = lr[(extras_ref, m)][valid]
                s_ref = data[extras_ref][m][fid]['s_i']
                for lab in labels:
                    ls = lr[(lab, m)][valid]
                    dl = ls - lref                                    # ln(D_S / D_L) per pixel
                    msl = float(np.median(dl))
                    rs = np.exp(ls)
                    s_s = data[lab][m][fid]['s_i']
                    extras[lab][m][fid] = dict(
                        m_SL=msl,
                        shape_SL=float(np.mean(np.abs(dl - msl))),     # mean |ln(D_S/D_L) - median|: shape discrepancy
                        absrel_tscale=float(np.mean(np.abs(rs * math.exp(-msl) - 1))),     # S rescaled to L's level
                        absrel_tsi=float(np.mean(np.abs(rs * math.exp(s_s - s_ref) - 1))),  # S given L's oracle s_i
                    )
    return data, extras, excluded


def compare_data(mine, ref, labels):
    """max |diff| per metric between two data[label][mode][fid] structures; ids present in both."""
    worst = {k: 0.0 for k in METRICS}
    n, missing = 0, 0
    for lab in labels:
        for m in MODES:
            a, b = mine[lab][m], ref.get(lab, {}).get(m, {})
            if set(a) != set(b):
                missing += len(set(a) ^ set(b))
            for fid in set(a) & set(b):
                n += 1
                for k in METRICS:
                    worst[k] = max(worst[k], abs(a[fid][k] - b[fid][k]))
    return dict(n_compared=n, n_id_mismatch=missing, max_abs_diff=worst)


# ------------------------------------------------------------------------------------------------------------------
# bootstrap (mirrors teacher_eval.stable_seed / group_counts / bounds / pooled, harness.paired_diff)
# ------------------------------------------------------------------------------------------------------------------
def stable_rng(lab: str) -> np.random.Generator:
    key = int(hashlib.sha256(lab.encode()).hexdigest()[:8], 16)
    return np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(key,)))


def group_counts(groups, draws, rng):
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    g = len(uniq)
    pick = rng.integers(g, size=(draws, g)) + (np.arange(draws) * g)[:, None]
    c = np.bincount(pick.ravel(), minlength=draws * g).reshape(draws, g).astype(np.float64)
    return c[:, inv]


def q(x, p):
    x = np.asarray(x)[np.isfinite(x)]
    return float(np.quantile(x, p)) if len(x) else float('nan')


def bounds(point, boot):
    nf = int((~np.isfinite(np.asarray(boot))).sum())
    if nf:
        raise FloatingPointError(f'{nf} non-finite bootstrap draws')
    return dict(point=point, lb95=q(boot, 0.05), ub95=q(boot, 0.95), se=float(np.nanstd(boot, ddof=1)))


def km(lab, mode):
    return ((lab, TOK, SPLIT), mode)


def paired_ids(da, db, fam):
    return sorted({i for i, d in da.items() if d['family'] == fam} & {i for i, d in db.items() if d['family'] == fam})


def stat_pair(da, db, lab_a, lab_b, mode, metric, val=None, kind=None, seed_label=None, draws=DRAWS):
    """Pooled (equal-weight over families) paired statistic of rows a vs b in `mode`.
    metric in raw_absrel / oracle_absrel / medalign_absrel -> log ratio of family means (harness label 'ratio|');
    'abs_s_i' -> diff of mean |s_i| (harness label 'diff|..|s_i|1'); any other field -> diff of means
    (absolute if metric starts with 'abs:'). `val(d)` overrides the per-image value."""
    if kind is None:
        kind = 'log_ratio' if metric in ('raw_absrel', 'oracle_absrel', 'medalign_absrel') else 'diff'
    if metric == 'abs_s_i':
        field, absolute = 's_i', True
    elif metric.startswith('abs:'):
        field, absolute = metric[4:], True
    else:
        field, absolute = metric, False
    fpts, fboot, per = [], [], {}
    for fam in FAMS:
        ids = paired_ids(da, db, fam)
        if not ids:
            continue
        g = [da[i]['group'] for i in ids]
        get = val or (lambda d: d[field])
        f = np.abs if absolute else (lambda v: v)
        xa = f(np.array([get(da[i]) for i in ids], np.float64))
        xb = f(np.array([get(db[i]) for i in ids], np.float64))
        if kind == 'log_ratio':
            lab = seed_label or f'ratio|{km(lab_a, mode)}|{km(lab_b, mode)}|{fam}|{field}'
            W = group_counts(g, draws, stable_rng(lab.replace('{fam}', fam)))
            point = float(np.log(xa.sum() / xb.sum()))
            boot = np.log((W @ xa) / (W @ xb))
        else:
            lab = seed_label or f'diff|{km(lab_a, mode)}|{km(lab_b, mode)}|{fam}|{field}|{int(absolute)}'
            W = group_counts(g, draws, stable_rng(lab.replace('{fam}', fam)))
            point = float(xa.mean() - xb.mean())
            boot = ((W @ xa) - (W @ xb)) / W.sum(1)
        per[fam] = dict(point=point, n=len(ids), n_groups=len(set(g)), m_a=float(xa.mean()), m_b=float(xb.mean()))
        fpts.append(point)
        fboot.append(boot)
    pt = float(np.mean(fpts))
    res = bounds(pt, np.mean(fboot, axis=0))
    res.update(kind=kind, per_family={k: v['point'] for k, v in per.items()},
               n_frames=sum(v['n'] for v in per.values()), detail=per)
    return res


def x100(res):
    return {k: (100 * v if isinstance(v, float) and k in ('point', 'lb95', 'ub95', 'se') else v)
            for k, v in res.items() if k != 'detail'} | {'per_family': {f: 100 * v for f, v in
                                                                         res['per_family'].items()}}


def fmt(res):
    r = x100(res)
    return f"{r['point']:+.2f} [{r['lb95']:+.2f}, {r['ub95']:+.2f}]"


# ------------------------------------------------------------------------------------------------------------------
# family-equal descriptive means
# ------------------------------------------------------------------------------------------------------------------
def fam_means(d, get):
    out = {}
    for fam in FAMS:
        v = [get(x) for x in d.values() if x['family'] == fam]
        v = [x for x in v if np.isfinite(x)]
        if v:
            out[fam] = float(np.mean(v))
    return out


def fam_eq(d, get):
    m = fam_means(d, get)
    return float(np.mean(list(m.values()))), m


def lr_vs(dS, dL, field):
    a, b = fam_means(dS, lambda x: x[field]), fam_means(dL, lambda x: x[field])
    ks = [k for k in FAMS if k in a and k in b]
    return 100 * float(np.mean([math.log(a[k] / b[k]) for k in ks])), {k: 100 * math.log(a[k] / b[k]) for k in ks}


# ------------------------------------------------------------------------------------------------------------------
# validation against the harness outputs
# ------------------------------------------------------------------------------------------------------------------
LINE = re.compile(r'^\s*(\S+) vs (\S+)\s+(U|Kc|K)\s+(\S+)\s+(log_ratio|diff)\s+([+-]\d+\.\d+) \[LB ([+-]\d+\.\d+), '
                  r'UB ([+-]\d+\.\d+)\]')


def validate_report(adir: Path, data):
    rep = adir / 'report.txt'
    sha256(rep)
    lines = [LINE.match(x) for x in rep.read_text().splitlines()]
    lines = [m for m in lines if m]
    n_ok, worst, bad, examples = 0, 0.0, [], []
    for m in lines:
        s, r, mode, metric = m.group(1), m.group(2), m.group(3), m.group(4)
        if s not in data or r not in data:
            continue
        res = x100(stat_pair(data[s][mode], data[r][mode], s, r, mode, metric))
        want = [float(m.group(i)) for i in (6, 7, 8)]
        got = [res['point'], res['lb95'], res['ub95']]
        got_r = [float(f'{v:+.2f}') for v in got]
        d = max(abs(a - b) for a, b in zip(got, want))
        worst = max(worst, d)
        if got_r == want:
            n_ok += 1
        else:
            bad.append(dict(line=m.group(0).strip(), got=got))
        if len(examples) < 6 and ('u0250 vs' in m.group(0) and 'u0000' in m.group(0) or len(examples) < 3):
            examples.append(dict(line=m.group(0).strip(), recomputed=[round(v, 4) for v in got]))
    # full precision vs comparisons.csv
    cmp_p = adir / 'comparisons.csv'
    sha256(cmp_p)
    worst_full, n_full = 0.0, 0
    with cmp_p.open() as fh:
        for row in csv.DictReader(fh):
            if row['read'] != 'main' or row['subject'] not in data or row['ref'] not in data:
                continue
            res = stat_pair(data[row['subject']][row['mode']], data[row['ref']][row['mode']], row['subject'],
                            row['ref'], row['mode'], row['metric'])
            for k in ('point', 'lb95', 'ub95'):
                worst_full = max(worst_full, abs(res[k] - float(row[k])))
            n_full += 1
    return dict(report=rel(rep), n_lines=len(lines), n_reproduced_2dp=n_ok, n_mismatch_2dp=len(bad),
                mismatches=bad[:10], max_abs_diff_x100_vs_printed=worst, examples=examples,
                comparisons_csv=rel(cmp_p), n_full_precision=n_full,
                max_abs_diff_full_precision_natural_log=worst_full)


# ------------------------------------------------------------------------------------------------------------------
# train logs
# ------------------------------------------------------------------------------------------------------------------
def train_log(arm):
    p = EXP / ARMS[arm] / 'train_log.csv'
    sha256(p)
    rows = list(csv.DictReader(p.open()))
    for r in rows:
        r['update'] = int(r['update'])
        r['frames'] = r['frames'].split(';')
    rows.sort(key=lambda r: r['update'])
    assert [r['update'] for r in rows] == list(range(1, len(rows) + 1)), 'non-contiguous train log'
    return rows


def train_groups(arm):
    p = EXP / ARMS[arm] / 'frames.csv'
    sha256(p)
    out = {}
    for r in csv.DictReader(p.open()):
        if r['role'] == 'train':
            out[r['id']] = (r['dataset'], r['group'])
    return out


def epoch_of(u, per=33):
    return (u - 1) // per + 1


def train_scale_analysis(arm):
    rows = train_log(arm)
    groups = train_groups(arm)
    terms = [t for t in ('loss', 'points', 'mask', 'scale', 'normal') if t in rows[0]]
    ep = defaultdict(list)
    for r in rows:
        ep[epoch_of(r['update'])].append(r)
    epochs = {}
    for e, rs in sorted(ep.items()):
        epochs[e] = dict(updates=[rs[0]['update'], rs[-1]['update']], n_updates=len(rs),
                         n_frames=len({f for r in rs for f in r['frames']}),
                         **{t: float(np.mean([float(r[t]) for r in rs])) for t in terms})
    wj = EXP / ARMS[arm] / 'weights.json'
    sha256(wj)
    wts = json.loads(wj.read_text())['weights']
    contrib = {}
    for e, rs in sorted(ep.items()):
        c = {k: float(np.mean([wts[k] * float(r[k]) for r in rs])) for k in ('points', 'mask', 'scale', 'normal')}
        share = [wts['mask'] * float(r['mask']) / float(r['loss']) for r in rs]
        g = [float(r['grad_norm']) for r in rs]
        contrib[e] = dict(weighted_mean=c, mask_share_of_loss_mean=float(np.mean(share)),
                          n_updates_mask_share_gt_0p5=int(sum(x > 0.5 for x in share)),
                          grad_norm_median=float(np.median(g)), grad_norm_max=float(np.max(g)))
    allshare = np.array([wts['mask'] * float(r['mask']) / float(r['loss']) for r in rows])
    allg = np.array([float(r['grad_norm']) for r in rows])
    weighting = dict(weights=wts, source=rel(wj), by_epoch=contrib,
                     corr_log_gradnorm_vs_mask_share=float(np.corrcoef(np.log(allg), allshare)[0, 1]),
                     n_updates_mask_share_gt_0p5=int((allshare > 0.5).sum()),
                     max_mask_share=float(allshare.max()), update_of_max_grad_norm=int(rows[int(allg.argmax())]['update']),
                     max_grad_norm=float(allg.max()))
    windows = {}
    for name, (a, b) in dict(u1_10=(1, 10), u91_110=(91, 110), u241_250=(241, 250)).items():
        rs = [r for r in rows if a <= r['update'] <= b]
        windows[name] = {t: float(np.mean([float(r[t]) for r in rs])) for t in terms}
    # per-frame paired: each frame's (batch-mean) scale term at its epoch-1 visit vs epoch-4 and epoch-7 visits.
    # NOTE: the logged scale term is the mean of 4 frames' |dlms| in one update (not per-frame); we attribute the
    # update mean to each of its frames (a per-update quantity), so frames within one update share a value.
    visit = defaultdict(dict)
    for r in rows:
        for f in r['frames']:
            visit[f][epoch_of(r['update'])] = float(r['scale'])
    paired = {}
    for e2 in (4, 7):
        ids = sorted(f for f in visit if 1 in visit[f] and e2 in visit[f])
        g = [groups[f][1] for f in ids]
        x1 = np.array([visit[f][1] for f in ids])
        x2 = np.array([visit[f][e2] for f in ids])
        W = group_counts(g, DRAWS, stable_rng(f'train|{arm}|scale|e1|e{e2}'))
        boot = (W @ x2 - W @ x1) / W.sum(1)
        paired[f'epoch{e2}_minus_epoch1'] = dict(n_frames=len(ids), n_groups=len(set(g)),
                                                 **bounds(float(x2.mean() - x1.mean()), boot),
                                                 mean_epoch1=float(x1.mean()), mean_epoch_k=float(x2.mean()))
    # OLS slope of the scale term on update after warm-up (u51..250), per 100 updates
    u = np.array([r['update'] for r in rows if r['update'] > 50], float)
    s = np.array([float(r['scale']) for r in rows if r['update'] > 50])
    slope = float(np.polyfit(u, s, 1)[0] * 100)
    return dict(source=rel(EXP / ARMS[arm] / 'train_log.csv'), n_updates=len(rows),
                note=('columns are UNWEIGHTED per-term means over the 4 augmented train frames of the update, computed '
                      'with the model after update-1 steps (forward before the step). scale = mean |log_scale_S - '
                      'log_scale_T| (headfit.frame_losses). lr: linear warm-up to 2e-5 at u50, then constant 2e-5. '
                      'Epoch k = updates 33(k-1)+1..33k, each of the 132 train frames exactly once (epoch 8 partial).'),
                epochs=epochs, windows=windows, paired_frames=paired, scale_slope_per_100_updates_u51_250=slope,
                loss_weighting=weighting)


# ------------------------------------------------------------------------------------------------------------------
# main
# ------------------------------------------------------------------------------------------------------------------
def main(argc: int, *argv: str) -> int:
    t0 = time.time()
    np.seterr(all='ignore')   # numpy 2 + macOS Accelerate spurious matmul FP warnings (teacher_eval.mm); bounds()
    #                           refuses any non-finite bootstrap draw, so a real FP problem still stops the run
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(meta=dict(script=str(OUT / 'diag.py'), time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), seed=SEED,
                         draws=DRAWS, status='DESCRIPTIVE / DIAGNOSTIC ONLY (not a registered read)',
                         units='log-points (lp) = 100 x natural-log ratio; |s_i|, |focal_log_err|, dlms, dfoc, m_SL '
                               'differences are reported x100 too (lp) unless stated as raw natural-log units',
                         arms=ARM_DESC))
    labels = all_labels()
    own = {lab: read_csv(row_dir(lab) / 'per_image.csv') for lab in labels}

    # ---- 0. control equality across the four runs (Amendment 24 gate, re-checked) ------------------------------
    ctrl = {}
    for lab in ('vitl', 'vitb'):
        ref = own[lab]
        worst = defaultdict(float)
        for arm in ARMS:
            other = read_csv(ctrl_dir(arm, lab) / 'per_image.csv')
            for m in MODES:
                for fid, r in ref[m].items():
                    for k in METRICS + ('log_metric_scale', 'pred_fx_n', 'focal_log_err', 'kc_factor'):
                        a, b = r[k], other[m][fid][k]
                        if not (np.isnan(a) and np.isnan(b)):
                            worst[k] = max(worst[k], abs(a - b))
        ctrl[lab] = dict(worst)
    res['control_equality_max_abs_diff_across_runs'] = ctrl

    # ---- 1. common masks from the per-pixel dumps ------------------------------------------------------------
    data14, extras, excl14 = common_mask(labels, own, extras_ref='vitl')
    b8 = ['vitl', 'vitb'] + [label(a, u) for a in ('b1', 'b2') for u in UPS]
    data8, _, excl8 = common_mask(b8, own)
    ana = {k: read_analysis_csv(v / 'per_image.csv') for k, v in ANALYSES.items()}
    res['validation'] = dict(
        mask14_vs_heal_ab_per_image=compare_data(data14, ana['heal_ab'], labels),
        mask8_vs_heal_b_per_image=compare_data(data8, ana['heal_b'], b8),
        excluded_frames=dict(mask14=excl14, mask8=excl8),
        pixels_removed_by_common_mask14=dict(
            max_n_excluded_vs_own_mask=max(int(own[lab]['U'][fid]['n'] - data14[lab]['U'][fid]['n'])
                                           for lab in labels for fid in data14[lab]['U']),
            n_images_with_any=sum(1 for fid in data14['vitl']['U'] if any(
                own[lab]['U'][fid]['n'] != data14[lab]['U'][fid]['n'] for lab in labels))))
    # bootstrap implementation reproduced against printed report lines (2 dp) and comparisons.csv (full precision)
    res['validation']['bootstrap_heal_b'] = validate_report(ANALYSES['heal_b'], ana['heal_b'])
    res['validation']['bootstrap_heal_ab'] = validate_report(ANALYSES['heal_ab'], ana['heal_ab'])

    # ---- Task 1: decomposition table, all rows, own mask (the lead's decomp.py) and common mask14 --------------
    def row_table(D, ext=None):
        out = {}
        L = D['vitl']
        for lab in labels:
            R = D[lab]
            out[lab] = dict(
                U_raw=lr_vs(R['U'], L['U'], 'raw_absrel')[0], U_oracle=lr_vs(R['U'], L['U'], 'oracle_absrel')[0],
                U_medalign=lr_vs(R['U'], L['U'], 'medalign_absrel')[0], K_raw=lr_vs(R['K'], L['K'], 'raw_absrel')[0],
                Kc_raw=lr_vs(R['Kc'], L['Kc'], 'raw_absrel')[0],
                U_mean_abs_s_i=fam_eq(R['U'], lambda x: abs(x['s_i']))[0],
                K_mean_abs_s_i=fam_eq(R['K'], lambda x: abs(x['s_i']))[0],
                Kc_mean_abs_s_i=fam_eq(R['Kc'], lambda x: abs(x['s_i']))[0],
                U_mean_abs_focal_log_err=fam_eq(R['U'], lambda x: abs(x['focal_log_err']))[0],
                U_delta1=fam_eq(R['U'], lambda x: x['delta1'])[0],
                U_mean_s_i=fam_eq(R['U'], lambda x: x['s_i'])[0])
        return out

    own_d = {lab: {m: {fid: r for fid, r in own[lab][m].items() if r['status'] == 'ok'} for m in MODES}
             for lab in labels}
    res['task1'] = dict(
        definition=('U_raw etc: 100 * mean_d ln(M_d(row)/M_d(vitl)), M_d = family-d mean over images (harness pooled '
                    'point). mean_abs_* and delta1: equal-weight mean over the 3 families of the family means, natural-'
                    'log units (NOT x100). own_mask = each row\'s own per_image.csv (the lead\'s decomp.py); mask14 = '
                    'common mask over all 14 rows (= VOD-E022_heal_ab_analysis/per_image.csv).'),
        own_mask=row_table(own_d), mask14=row_table(data14))
    # CIs vs L on mask14 (harness labels)
    ci = {}
    for lab in labels:
        if lab == 'vitl':
            continue
        ci[lab] = {f'{m}_{met}': x100(stat_pair(data14[lab][m], data14['vitl'][m], lab, 'vitl', m, met))
                   for m, met in (('U', 'raw_absrel'), ('U', 'oracle_absrel'), ('U', 'medalign_absrel'),
                                  ('K', 'raw_absrel'), ('Kc', 'raw_absrel'), ('U', 'abs_s_i'))}
        for c in ci[lab].values():
            c.pop('detail', None)
    res['task1']['mask14_vs_vitl_CI'] = ci
    # u0 equality across arms with the same trunk
    def maxdiff(l1, l2):
        return max(abs(own[l1][m][f][k] - own[l2][m][f][k]) for m in MODES for f in own[l1][m]
                   for k in ('raw_absrel', 'oracle_absrel', 's_i', 'log_metric_scale', 'pred_fx_n'))
    res['task1']['u0_same_trunk_max_abs_diff'] = {
        'a@u0 vs b1@u0 (T-ps+wf)': maxdiff(label('a', 'u0000'), label('b1', 'u0000')),
        'a2@u0 vs b2@u0 (W-ridge)': maxdiff(label('a2', 'u0000'), label('b2', 'u0000'))}

    # ---- Task 2: paired u250 vs u0 (and u100 vs u0) within arm ------------------------------------------------
    t2 = {}
    arm_mask = {'b1': ana['heal_b'], 'b2': ana['heal_b'], 'a': ana['a'], 'a2': ana['a2']}
    for arm in ('b2', 'a2', 'b1', 'a'):
        for u in ('u0250', 'u0100'):
            la, lb = label(arm, u), label(arm, 'u0000')
            for mname, D in (('mask14', data14), ('registered_analysis_mask', arm_mask[arm])):
                key = f'{arm}:{u}-u0000:{mname}'
                t2[key] = {}
                for met in ('raw_absrel', 'oracle_absrel', 'abs_s_i', 'abs:focal_log_err'):
                    r = stat_pair(D[la]['U'], D[lb]['U'], la, lb, 'U', met)
                    t2[key][f'U_{met}'] = x100(r)
                for met in ('raw_absrel',):
                    for m in ('K', 'Kc'):
                        t2[key][f'{m}_{met}'] = x100(stat_pair(D[la][m], D[lb][m], la, lb, m, met))
                for m in ('K', 'Kc'):
                    t2[key][f'{m}_abs_s_i'] = x100(stat_pair(D[la][m], D[lb][m], la, lb, m, 'abs_s_i'))
    res['task2'] = dict(definition=('U_raw_absrel/U_oracle_absrel: pooled 100 ln(M(a)/M(b)), harness label & draws. '
                                    'U_abs_s_i: 100 x [mean|s_i|(a) - mean|s_i|(b)] (harness abs_s_i). '
                                    'U_abs:focal_log_err: 100 x [mean|ln(fx_pred/fx_gt)|(a) - (b)] (same scheme, label '
                                    "'diff|..|focal_log_err|1'). Negative = a smaller."), reads=t2)

    # ---- Task 3: scale vs shape decomposition of the U-raw gap to L ------------------------------------------
    t3 = {}
    students = [lab for lab in labels if lab != 'vitl']
    for lab in students:
        S, L = data14[lab]['U'], data14['vitl']['U']
        eS, eL = extras[lab]['U'], extras['vitl']['U']
        fam_pts = defaultdict(list)
        boots = defaultdict(list)
        per = {}
        for fam in FAMS:
            ids = paired_ids(S, L, fam)
            g = [S[i]['group'] for i in ids]
            W = group_counts(g, DRAWS, stable_rng(f'decomp|{km(lab, "U")}|{km("vitl", "U")}|{fam}'))
            a = {k: np.array([S[i][k] for i in ids]) for k in ('raw_absrel', 'oracle_absrel', 'medalign_absrel')}
            b = {k: np.array([L[i][k] for i in ids]) for k in ('raw_absrel', 'oracle_absrel', 'medalign_absrel')}
            ts = np.array([eS[i]['absrel_tscale'] for i in ids])
            tsi = np.array([eS[i]['absrel_tsi'] for i in ids])
            comps = dict(G_raw=(a['raw_absrel'], b['raw_absrel']), G_oracle=(a['oracle_absrel'], b['oracle_absrel']),
                         G_medalign=(a['medalign_absrel'], b['medalign_absrel']),
                         G_teacher_scale=(ts, b['raw_absrel']), G_teacher_s_i=(tsi, b['raw_absrel']))
            fb = {}
            for name, (xa, xb) in comps.items():
                fam_pts[name].append(float(np.log(xa.sum() / xb.sum())))
                fb[name] = np.log((W @ xa) / (W @ xb))
                boots[name].append(fb[name])
            fam_pts['G_scale'].append(fam_pts['G_raw'][-1] - fam_pts['G_oracle'][-1])
            boots['G_scale'].append(fb['G_raw'] - fb['G_oracle'])
            fam_pts['G_excess_scale_vs_teacher_level'].append(fam_pts['G_raw'][-1] - fam_pts['G_teacher_scale'][-1])
            boots['G_excess_scale_vs_teacher_level'].append(fb['G_raw'] - fb['G_teacher_scale'])
            fam_pts['G_excess_s_i_vs_teacher'].append(fam_pts['G_raw'][-1] - fam_pts['G_teacher_s_i'][-1])
            boots['G_excess_s_i_vs_teacher'].append(fb['G_raw'] - fb['G_teacher_s_i'])
            # per-image excess (raw - oracle) vs |s_i|
            exS = a['raw_absrel'] - a['oracle_absrel']
            sS = np.array([S[i]['s_i'] for i in ids])
            sL = np.array([L[i]['s_i'] for i in ids])
            dl = sS - sL
            c = np.corrcoef(sS, sL)[0, 1]
            rk = np.corrcoef(np.argsort(np.argsort(sS)), np.argsort(np.argsort(sL)))[0, 1]
            slope, icpt = np.polyfit(sL, sS, 1)
            # bootstrap Pearson r (weighted by group multiplicities)
            Wc = group_counts(g, DRAWS, stable_rng(f'corr|{lab}|vitl|U|{fam}|s_i'))
            sw = Wc.sum(1)
            mx, my = Wc @ sS / sw, Wc @ sL / sw
            cxy = Wc @ (sS * sL) / sw - mx * my
            vx = Wc @ (sS * sS) / sw - mx ** 2
            vy = Wc @ (sL * sL) / sw - my ** 2
            rb = cxy / np.sqrt(vx * vy)
            per[fam] = dict(
                n=len(ids), n_groups=len(set(g)),
                pearson_sS_sL=float(c), pearson_CI90=[q(rb, 0.05), q(rb, 0.95)], spearman_sS_sL=float(rk),
                ols_sS_on_sL=dict(slope=float(slope), intercept=float(icpt)),
                mean_s_i_S=float(sS.mean()), mean_s_i_L=float(sL.mean()), mean_delta=float(dl.mean()),
                sd_s_i_S=float(sS.std(ddof=1)), sd_s_i_L=float(sL.std(ddof=1)), sd_delta=float(dl.std(ddof=1)),
                mean_abs_delta=float(np.abs(dl).mean()), mean_abs_s_i_S=float(np.abs(sS).mean()),
                mean_abs_s_i_L=float(np.abs(sL).mean()),
                var_decomp=dict(var_S=float(sS.var(ddof=1)), var_L=float(sL.var(ddof=1)), var_delta=float(dl.var(ddof=1)),
                                two_cov_L_delta=float(2 * np.cov(sL, dl)[0, 1])),
                excess_raw_minus_oracle_vs_abs_s_i=dict(
                    ols_slope=float(np.polyfit(np.abs(sS), exS, 1)[0]),
                    r2=float(np.corrcoef(np.abs(sS), exS)[0, 1] ** 2)),
                lp=dict({k: 100 * fam_pts[k][-1] for k in fam_pts}))
        pooled = {}
        for name in boots:
            pooled[name] = x100(dict(bounds(float(np.mean(fam_pts[name])), np.mean(boots[name], axis=0)),
                                     per_family={f: v for f, v in zip(FAMS, fam_pts[name])}))
        G = pooled['G_raw']['point']
        pooled['share_of_G_raw_from_scale_term'] = (pooled['G_scale']['point'] / G) if abs(G) > 1e-9 else None
        # absolute AbsRel units (x100 = AbsRel percentage points), family-equal: dM_raw = dM_oracle + dM_scale
        absd = {}
        for fam in FAMS:
            ids = paired_ids(S, L, fam)
            mr = np.mean([S[i]['raw_absrel'] for i in ids]) - np.mean([L[i]['raw_absrel'] for i in ids])
            mo = np.mean([S[i]['oracle_absrel'] for i in ids]) - np.mean([L[i]['oracle_absrel'] for i in ids])
            mt = np.mean([eS[i]['absrel_tscale'] for i in ids]) - np.mean([L[i]['raw_absrel'] for i in ids])
            absd[fam] = dict(dM_raw=100 * mr, dM_oracle=100 * mo, dM_scale=100 * (mr - mo),
                             dM_at_teacher_level=100 * mt, M_raw_L=100 * np.mean([L[i]['raw_absrel'] for i in ids]),
                             M_oracle_L=100 * np.mean([L[i]['oracle_absrel'] for i in ids]),
                             M_raw_S=100 * np.mean([S[i]['raw_absrel'] for i in ids]),
                             M_oracle_S=100 * np.mean([S[i]['oracle_absrel'] for i in ids]))
        absp = {k: float(np.mean([absd[f][k] for f in FAMS])) for k in absd[FAMS[0]]}
        absp['share_scale'] = absp['dM_scale'] / absp['dM_raw'] if abs(absp['dM_raw']) > 1e-12 else None
        absp['share_removed_at_teacher_level'] = (1 - absp['dM_at_teacher_level'] / absp['dM_raw']
                                                  if abs(absp['dM_raw']) > 1e-12 else None)
        # K and Kc: same log identity, pooled points only
        kk = {}
        for m in ('K', 'Kc'):
            Sm, Lm = data14[lab][m], data14['vitl'][m]
            gr = lr_vs(Sm, Lm, 'raw_absrel')[0]
            go = lr_vs(Sm, Lm, 'oracle_absrel')[0]
            kk[m] = dict(G_raw=gr, G_oracle=go, G_scale=gr - go)
        t3[lab] = dict(pooled=pooled, absolute_absrel_points=dict(pooled=absp, per_family=absd), K_Kc=kk,
                       per_family=per)
    res['task3'] = dict(
        definition=('Exact log identity per family d: ln(Mraw_S/Mraw_L) = ln(Morc_S/Morc_L) + [ln(Mraw_S/Morc_S) - '
                    'ln(Mraw_L/Morc_L)] -> G_raw = G_oracle (shape part) + G_scale (scale part: student\'s raw/oracle '
                    'inflation minus the teacher\'s), equal-weight over families, x100, U readout, mask14. Bootstrap: '
                    'one shared group draw per family for all G_* (label decomp|...). Counterfactuals (diagnostics): '
                    'G_teacher_scale = student depth rescaled per image to the TEACHER\'s depth level (multiply by '
                    'exp(-median ln(D_S/D_L)); GT-free except the GT-valid pixel set) vs L raw; G_teacher_s_i = student '
                    'given exactly the teacher\'s oracle log-scale error (multiply by exp(s_S - s_L); GT-derived). '
                    'G_excess_* = G_raw - counterfactual = the part of the gap due to the student\'s scale DIFFERING '
                    'from the teacher\'s. s_i correlation stats are per family in natural-log units.'),
        rows=t3)

    # ---- Task 4 + 5: teacher-referenced scale / focal discrepancy on dev vs train scale loss -------------------
    def derived(lab):
        out = {}
        for fid, d in data14[lab]['U'].items():
            oS, oL = own[lab]['U'][fid], own['vitl']['U'][fid]
            out[fid] = dict(family=d['family'], group=d['group'],
                            dlms=oS['log_metric_scale'] - oL['log_metric_scale'],
                            dfoc=math.log(oS['pred_fx_n'] / oL['pred_fx_n']),
                            mSL_U=extras[lab]['U'][fid]['m_SL'], mSL_K=extras[lab]['K'][fid]['m_SL'],
                            shape_U=extras[lab]['U'][fid]['shape_SL'], shape_K=extras[lab]['K'][fid]['shape_SL'],
                            ds_U=d['s_i'] - data14['vitl']['U'][fid]['s_i'],
                            ds_K=data14[lab]['K'][fid]['s_i'] - data14['vitl']['K'][fid]['s_i'],
                            afe=abs(d['focal_log_err']))
            out[fid]['mSL_U_minus_dlms'] = out[fid]['mSL_U'] - out[fid]['dlms']
            out[fid]['mSL_K_minus_dlms'] = out[fid]['mSL_K'] - out[fid]['dlms']
        return out

    der = {lab: derived(lab) for lab in labels}
    fields = ('dlms', 'dfoc', 'mSL_U', 'mSL_K', 'mSL_U_minus_dlms', 'mSL_K_minus_dlms', 'ds_U', 'ds_K', 'shape_U',
              'shape_K', 'afe')
    traj = {}
    for lab in labels:
        rec = {}
        for f in fields:
            sgn, _ = fam_eq(der[lab], lambda x: x[f])
            ab, per = fam_eq(der[lab], lambda x: abs(x[f]))
            rec[f] = dict(mean_abs_x100=100 * ab, mean_signed_x100=100 * sgn,
                          per_family_mean_abs_x100={k: 100 * v for k, v in per.items()},
                          frame_mean_abs_x100=100 * float(np.mean([abs(x[f]) for x in der[lab].values()])))
        for f in ('dlms', 'dfoc', 'mSL_U', 'mSL_K'):
            cen = []
            for fam in FAMS:
                v = np.array([x[f] for x in der[lab].values() if x['family'] == fam])
                cen.append(float(np.mean(np.abs(v - v.mean()))))
            rec[f]['centered_mean_abs_x100'] = 100 * float(np.mean(cen))   # per-image spread with family bias removed
        # regression of the U depth-level discrepancy on the scale-head and focal discrepancies (pooled frames)
        X = np.array([[1.0, x['dlms'], x['dfoc']] for x in der[lab].values()])
        y = np.array([x['mSL_U'] for x in der[lab].values()])
        if lab != 'vitl':
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            r2 = 1 - np.sum((y - X @ beta) ** 2) / np.sum((y - y.mean()) ** 2)
            rec['regress_mSL_U_on_dlms_dfoc'] = dict(intercept=float(beta[0]), b_dlms=float(beta[1]),
                                                     b_dfoc=float(beta[2]), r2=float(r2), n=len(y))
            yk = np.array([x['mSL_K'] for x in der[lab].values()])
            Xk = X[:, :2]
            bk, *_ = np.linalg.lstsq(Xk, yk, rcond=None)
            rec['regress_mSL_K_on_dlms'] = dict(intercept=float(bk[0]), b_dlms=float(bk[1]),
                                                r2=float(1 - np.sum((yk - Xk @ bk) ** 2) / np.sum((yk - yk.mean()) ** 2)))
            rec['corr_dfoc_vs_ds_U_minus_ds_K'] = float(np.corrcoef(
                [x['dfoc'] for x in der[lab].values()], [x['ds_U'] - x['ds_K'] for x in der[lab].values()])[0, 1])
        traj[lab] = rec
    # paired changes u250 - u0, u100 - u0 of mean |.| (harness diff scheme on derived fields)
    chg = {}
    for arm in ARMS:
        for u in ('u0100', 'u0250'):
            la, lb = label(arm, u), label(arm, 'u0000')
            chg[f'{arm}:{u}-u0000'] = {f: x100(stat_pair(der[la], der[lb], la, lb, 'U', f'abs:{f}',
                                                        seed_label=f'diag|{la}|{lb}|{{fam}}|abs:{f}'))
                                      for f in ('dlms', 'dfoc', 'mSL_U', 'mSL_K', 'ds_U', 'shape_U', 'afe')}
            for f in ('dlms', 'dfoc', 'mSL_U'):
                chg[f'{arm}:{u}-u0000'][f'signed:{f}'] = x100(stat_pair(
                    der[la], der[lb], la, lb, 'U', f, seed_label=f'diag|{la}|{lb}|{{fam}}|{f}'))
    for v in chg.values():
        for c in v.values():
            c.pop('detail', None)
    for arm in ARMS:
        la, lb = label(arm, 'u0250'), label(arm, 'u0100')
        c = {f: x100(stat_pair(der[la], der[lb], la, lb, 'U', f'abs:{f}', seed_label=f'diag|{la}|{lb}|{{fam}}|abs:{f}'))
             for f in ('dlms', 'dfoc', 'mSL_U', 'afe')}
        for v in c.values():
            v.pop('detail', None)
        chg[f'{arm}:u0250-u0100'] = c
    # paired bootstrap of the change in the CENTERED per-image spread (family bias removed inside every draw)
    cen_chg = {}
    for arm in ARMS:
        la, lb = label(arm, 'u0250'), label(arm, 'u0000')
        rec = {}
        for f in ('dlms', 'dfoc', 'mSL_U'):
            pts, bts = [], []
            for fam in FAMS:
                ids = paired_ids(der[la], der[lb], fam)
                g = [der[la][i]['group'] for i in ids]
                W = group_counts(g, DRAWS, stable_rng(f'diag|centered|{la}|{lb}|{fam}|{f}'))
                sw = W.sum(1)
                xa = np.array([der[la][i][f] for i in ids])
                xb = np.array([der[lb][i][f] for i in ids])
                def cmad(x, Wt=None):
                    if Wt is None:
                        return float(np.mean(np.abs(x - x.mean())))
                    m = Wt @ x / Wt.sum(1)
                    return (Wt * np.abs(x[None, :] - m[:, None])).sum(1) / Wt.sum(1)
                pts.append(cmad(xa) - cmad(xb))
                bts.append(cmad(xa, W) - cmad(xb, W))
            rec[f] = x100(dict(bounds(float(np.mean(pts)), np.mean(bts, axis=0)), per_family=dict(zip(FAMS, pts))))
        cen_chg[f'{arm}:u0250-u0000'] = rec
    signed = {}
    for lab in labels:
        rec = {}
        for m in MODES:
            rec[f'{m}_s_i'] = {f: 100 * v for f, v in fam_means(data14[lab][m], lambda x: x['s_i']).items()}
        rec['U_focal_log_err'] = {f: 100 * v for f, v in fam_means(data14[lab]['U'], lambda x: x['focal_log_err']).items()}
        for f in ('dlms', 'dfoc', 'mSL_U', 'mSL_K', 'ds_U', 'ds_K'):
            rec[f] = {k: 100 * v for k, v in fam_means(der[lab], lambda x: x[f]).items()}
        for k in list(rec):
            rec[k]['pooled'] = float(np.mean([rec[k][f] for f in FAMS]))
        signed[lab] = rec
    train = {arm: train_scale_analysis(arm) for arm in ('b1', 'b2')}
    res['task4_5'] = dict(
        definition=('Per dev image (mask14, U rows unless noted): dlms = log_metric_scale_S - _L (the exact quantity '
                    'the heads-loss scale term penalises on train frames); dfoc = ln(fx_S/fx_L) (U focal); mSL_U/K = '
                    'median ln(D_S/D_L) over common pixels (total depth-level discrepancy, U or K readout); '
                    'mSL_*_minus_dlms = the part of the level discrepancy NOT from the scale head (points z level + '
                    'shift/focal); ds_U/K = s_i,S - s_i,L (GT-referenced); shape_U/K = mean |ln(D_S/D_L) - mSL| '
                    '(shape discrepancy); afe = |focal_log_err| (vs GT focal). Values x100 (lp). Family-equal means. '
                    'Changes: paired group bootstrap of the pooled change in mean |.| (or signed mean), seed 20261224, '
                    "labels 'diag|...'."),
        dev_trajectory=traj, dev_paired_changes=chg, dev_centered_spread_changes=cen_chg,
        signed_family_means_x100=signed, train=train)

    # ---- inputs ---------------------------------------------------------------------------------------------
    res['inputs_sha256'] = {rel(k): v for k, v in sorted(SHA.items())}
    res['meta']['runtime_s'] = round(time.time() - t0, 1)
    try:
        import resource
        res['meta']['max_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:
        pass
    (OUT / 'diag.json').write_text(json.dumps(res, indent=1, default=float))
    summary(res)
    return 0


def summary(res):
    L = []
    p = L.append
    v = res['validation']
    p('VALIDATION')
    for k in ('mask14_vs_heal_ab_per_image', 'mask8_vs_heal_b_per_image'):
        p(f"  {k}: n={v[k]['n_compared']} id_mismatch={v[k]['n_id_mismatch']} "
          f"max|d| raw={v[k]['max_abs_diff']['raw_absrel']:.2e} oracle={v[k]['max_abs_diff']['oracle_absrel']:.2e} "
          f"s_i={v[k]['max_abs_diff']['s_i']:.2e}")
    for k in ('bootstrap_heal_b', 'bootstrap_heal_ab'):
        b = v[k]
        p(f"  {k}: {b['n_reproduced_2dp']}/{b['n_lines']} printed lines reproduced at 2 dp; max|d| x100 "
          f"{b['max_abs_diff_x100_vs_printed']:.4f}; comparisons.csv full precision n={b['n_full_precision']} "
          f"max|d| {b['max_abs_diff_full_precision_natural_log']:.2e}")
    p(f"  control equality across runs: {res['control_equality_max_abs_diff_across_runs']}")
    p(f"  u0 same-trunk equality: {res['task1']['u0_same_trunk_max_abs_diff']}")
    p('TASK1 (lp vs L; |s_i|, |fle|, d1 natural-log/fraction, family-equal)  own-mask | mask14')
    hdr = ['U_raw', 'U_oracle', 'U_medalign', 'K_raw', 'Kc_raw', 'U_mean_abs_s_i', 'U_mean_abs_focal_log_err', 'U_delta1']
    p('  ' + ' '.join(f'{h[:12]:>12s}' for h in hdr))
    for lab in all_labels():
        for mk in ('own_mask', 'mask14'):
            r = res['task1'][mk][lab]
            p(f"  {lab.replace('VOD-E022_', '')[:30]:30s} {mk[:4]} " + ' '.join(f'{r[h]:12.4f}' for h in hdr))
    p('TASK2 (U, within arm, mask14 | registered-analysis mask)')
    for k, d in res['task2']['reads'].items():
        p(f"  {k}: raw {fmt_x(d['U_raw_absrel'])} oracle {fmt_x(d['U_oracle_absrel'])} |s_i| "
          f"{fmt_x(d['U_abs_s_i'])} |fle| {fmt_x(d['U_abs:focal_log_err'])} K {fmt_x(d['K_raw_absrel'])} "
          f"Kc {fmt_x(d['Kc_raw_absrel'])}")
    p('TASK3 (U, mask14, lp): G_raw = G_oracle + G_scale; counterfactual excess')
    for lab, d in res['task3']['rows'].items():
        q_ = d['pooled']
        p(f"  {lab.replace('VOD-E022_', '')[:30]:30s} raw {fmt_x(q_['G_raw'])} orc {fmt_x(q_['G_oracle'])} "
          f"scale {fmt_x(q_['G_scale'])} exc_tlevel {fmt_x(q_['G_excess_scale_vs_teacher_level'])} "
          f"exc_tsi {fmt_x(q_['G_excess_s_i_vs_teacher'])}")
        p('      ' + '; '.join(f"{f[:4]} r={x['pearson_sS_sL']:.2f} b={x['ols_sS_on_sL']['slope']:.2f} "
                               f"sdL={x['sd_s_i_L']:.3f} sdS={x['sd_s_i_S']:.3f} sdD={x['sd_delta']:.3f} "
                               f"m|D|={x['mean_abs_delta']:.3f}" for f, x in d['per_family'].items()))
    p('TASK3b absolute AbsRel points (x100), family-equal: dM_raw = dM_oracle + dM_scale; at teacher level; K/Kc G')
    for lab, d in res['task3']['rows'].items():
        a = d['absolute_absrel_points']['pooled']
        p(f"  {lab.replace('VOD-E022_', '')[:30]:30s} M_raw_S {a['M_raw_S']:.2f} M_raw_L {a['M_raw_L']:.2f} dM_raw "
          f"{a['dM_raw']:+.2f} dM_orc {a['dM_oracle']:+.2f} dM_scale {a['dM_scale']:+.2f} share_scale "
          f"{a['share_scale'] if a['share_scale'] is None else round(a['share_scale'], 2)} dM@Tlevel "
          f"{a['dM_at_teacher_level']:+.2f} | K G {d['K_Kc']['K']['G_raw']:+.2f}={d['K_Kc']['K']['G_oracle']:+.2f}"
          f"{d['K_Kc']['K']['G_scale']:+.2f} Kc G {d['K_Kc']['Kc']['G_raw']:+.2f}={d['K_Kc']['Kc']['G_oracle']:+.2f}"
          f"{d['K_Kc']['Kc']['G_scale']:+.2f}")
    p('SIGNED family means x100 (pooled | ARKit, Argo, Task)')
    for lab in all_labels():
        sg = res['task4_5']['signed_family_means_x100'][lab]
        p(f"  {lab.replace('VOD-E022_', '')[:30]:30s} " + ' '.join(
            f"{k}={sg[k]['pooled']:+.2f}({','.join(f'{sg[k][f]:+.1f}' for f in FAMS)})"
            for k in ('U_s_i', 'K_s_i', 'Kc_s_i', 'U_focal_log_err', 'dlms', 'dfoc', 'mSL_U', 'mSL_K')))
    p('TASK4/5 dev trajectory (mean |.| x100, family-equal)')
    for lab in all_labels():
        t = res['task4_5']['dev_trajectory'][lab]
        p(f"  {lab.replace('VOD-E022_', '')[:30]:30s} " + ' '.join(
            f"{f}={t[f]['mean_abs_x100']:.2f}" for f in ('dlms', 'mSL_U', 'mSL_K', 'mSL_U_minus_dlms', 'ds_U',
                                                         'dfoc', 'shape_U', 'afe'))
          + f" signed dlms={t['dlms']['mean_signed_x100']:+.2f} dfoc={t['dfoc']['mean_signed_x100']:+.2f}"
          + (f" | reg mSL_U~dlms+dfoc b=({t['regress_mSL_U_on_dlms_dfoc']['b_dlms']:.2f},"
             f"{t['regress_mSL_U_on_dlms_dfoc']['b_dfoc']:.2f}) R2={t['regress_mSL_U_on_dlms_dfoc']['r2']:.2f}"
             if 'regress_mSL_U_on_dlms_dfoc' in t else ''))
    p('  centered (family-bias removed) mean |.| x100: ' + '; '.join(
        f"{lab.replace('VOD-E022_', '')[:14]}: " + ','.join(
            f"{f}={res['task4_5']['dev_trajectory'][lab][f]['centered_mean_abs_x100']:.2f}"
            for f in ('dlms', 'dfoc', 'mSL_U')) for lab in all_labels()))
    for k, d in res['task4_5']['dev_centered_spread_changes'].items():
        p(f"  centered-spread change {k}: " + ' '.join(f"{f}={fmt_x(c)}" for f, c in d.items()))
    for k, d in res['task4_5']['dev_paired_changes'].items():
        p(f"  change {k}: " + ' '.join(f"{f}={fmt_x(c)}" for f, c in d.items()))
    for arm, t in res['task4_5']['train'].items():
        for term in ('loss', 'scale', 'points', 'normal', 'mask'):
            p(f"  train {arm} {term:6s} x100 by epoch: " + ' '.join(f"e{e}:{100 * x[term]:.4g}"
                                                                for e, x in t['epochs'].items()))
        for k, c in t['paired_frames'].items():
            p(f"    {k}: {100 * c['point']:+.2f} [{100 * c['lb95']:+.2f}, {100 * c['ub95']:+.2f}] "
              f"(e1 {100 * c['mean_epoch1']:.2f} -> {100 * c['mean_epoch_k']:.2f}; n={c['n_frames']}, g={c['n_groups']})")
        p(f"    slope u51-250 per 100 updates x100: {100 * t['scale_slope_per_100_updates_u51_250']:+.3f}")
        w = t['loss_weighting']
        p(f"    weights {w['weights']}; corr(log|g|, mask share) {w['corr_log_gradnorm_vs_mask_share']:.2f}; "
          f"updates with mask share>0.5: {w['n_updates_mask_share_gt_0p5']}; max share {w['max_mask_share']:.3f}; "
          f"max |g| {w['max_grad_norm']:.1f} at u{w['update_of_max_grad_norm']}")
        p('    by epoch: ' + ' '.join(f"e{e}:share{c['mask_share_of_loss_mean']:.2f}/n>0.5={c['n_updates_mask_share_gt_0p5']}"
                                    f"/|g|med{c['grad_norm_median']:.2f}/max{c['grad_norm_max']:.1f}"
                                    for e, c in w['by_epoch'].items()))
    p(f"runtime {res['meta']['runtime_s']} s, max_rss {res['meta'].get('max_rss_bytes')}")
    txt = '\n'.join(L)
    (OUT / 'diag_stdout.txt').write_text(txt + '\n')
    print(txt)


def fmt_x(r):
    return f"{r['point']:+.2f}[{r['lb95']:+.2f},{r['ub95']:+.2f}]"


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
