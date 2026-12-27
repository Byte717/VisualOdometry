"""Verifier V6 (SMALL E-S1 power): how the dev_select bootstrap half-width scales with effect size, from existing
E018 per_image rows vs L (U raw AbsRel). Reads already-registered per-image outputs only; no new dev_select read,
no GT handling beyond the stored per-image metric. CPU."""
import csv, math
import numpy as np

EXP = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/'
FIELD = 'raw_absrel'
ROWS = {'W-ridge': 'VOD-E018_ladder_eval/vitl-W2401+ridge_dev', 'T-meanC': 'VOD-E018_ladder_eval/vitl-F9r101w_dev',
        'T-ps': 'VOD-E018_ladder_eval/vitl-F9r101w+ps_dev', 'T-psc': 'VOD-E018_ladder_eval/vitl-F9r101w+psc_dev',
        'W-bc': 'VOD-E018_wbc_eval/vitl-W2401_dev', 'T-ps+wf': 'VOD-E018_wbc_eval/vitl-F9r101w+ps+rma7b4c1693e_dev'}


def load(d):
    out = {}
    for r in csv.DictReader(open(EXP + d + '/per_image.csv')):
        if r['mode'] != 'U' or r['status'] not in ('ok', 'complete', ''):
            continue
        out[r['id']] = (r['family'], r['group'], float(r[FIELD]))
    return out


def pooled_ratio(a, b, fam, grp, rng, draws=4000):
    """per family 100 ln(mean a / mean b) over frames, equal-weight mean over families; groups resampled within family."""
    fams = sorted(set(fam))
    by = {f: {} for f in fams}
    for i in range(len(a)):
        by[fam[i]].setdefault(grp[i], []).append((a[i], b[i]))
    def stat(sel):
        return np.mean([100 * math.log(np.mean([x[0] for x in sel[f]]) / np.mean([x[1] for x in sel[f]])) for f in fams])
    est = stat({f: [x for g in by[f].values() for x in g] for f in fams})
    st = []
    for _ in range(draws):
        sel = {}
        for f in fams:
            gs = list(by[f].values())
            pick = rng.integers(0, len(gs), len(gs))
            sel[f] = [x for j in pick for x in gs[j]]
        st.append(stat(sel))
    st = np.array(st)
    return est, np.percentile(st, 5), np.percentile(st, 95)


def pooled(lr, fam, grp, rng, draws=4000):
    fams = sorted(set(fam))
    stats = []
    est = np.mean([np.mean([lr[i] for i in range(len(lr)) if fam[i] == f]) for f in fams])
    by = {f: {} for f in fams}
    for i in range(len(lr)):
        by[fam[i]].setdefault(grp[i], []).append(lr[i])
    for _ in range(draws):
        v = []
        for f in fams:
            gs = list(by[f].values())
            pick = rng.integers(0, len(gs), len(gs))
            xs = np.concatenate([gs[j] for j in pick])
            v.append(xs.mean())
        stats.append(np.mean(v))
    s = np.array(stats)
    return est, np.percentile(s, 5), np.percentile(s, 95)


def main(argc, *argv):
    L = load('VOD-E018_ladder_eval/L1200_dev')
    print('L rows', len(L), 'modes check')
    rng = np.random.default_rng(0)
    pts = []
    for name, d in ROWS.items():
        R = load(d)
        ids = sorted(set(R) & set(L))
        lr = [100 * math.log(R[i][2] / L[i][2]) for i in ids]
        fam = [L[i][0] for i in ids]; grp = [L[i][1] for i in ids]
        est, lb, ub = pooled_ratio([R[i][2] for i in ids], [L[i][2] for i in ids], fam, grp, rng)
        pts.append((est, ub - est))
        print('%-8s n %d  lp %.2f  LB %.2f UB %.2f  (UB-lp %.2f)' % (name, len(ids), est, lb, ub, ub - est))
    # scaled-perturbation proxy for a small effect: shrink T-ps+wf's per-image log ratios to a 2-lp mean
    R = load(ROWS['T-ps+wf']); ids = sorted(set(R) & set(L))
    lr = np.array([100 * math.log(R[i][2] / L[i][2]) for i in ids])
    fam = [L[i][0] for i in ids]; grp = [L[i][1] for i in ids]
    a = np.array([R[i][2] for i in ids]); b = np.array([L[i][2] for i in ids])
    est0 = pooled_ratio(list(a), list(b), fam, grp, rng, draws=10)[0]
    for target in (2.0, 3.7, 5.9):
        # shrink every frame's log ratio by the same factor (perturbation scaled toward 0)
        k = target / est0
        a2 = b * (a / b) ** k
        est, lb, ub = pooled_ratio(list(a2), list(b), fam, grp, rng)
        print('proxy T-ps+wf frames scaled to %.1f lp (est %.2f): LB %.2f UB %.2f' % (target, est, lb, ub))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
