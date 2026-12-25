"""M758.2: median smallest visible gap over the 28 pairs (method: X15 pre-run RULES.md part B, cited by CV1 rules).
M758.3: 20 further sets of draws for Depth Pro 2 L over MoGe-2 plus its own constant (B = 10,000 each)."""
import json, sys
import numpy as np
from scipy import stats
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import common as C
import cv1

EIGHT = cv1.EIGHT


def x15_places(s, f):
    if s == 'DIODE':
        m = C.DS == 'DIODE'
        lab = dict(zip(C.FN[m], C.PL[m]))
        return np.array(['/'.join(lab[x].split('/')[:2]) for x in f])
    return C.unit_labels(s, f, 'paper')


def gaps(seed, B=10000, place_equal=False):
    rng = np.random.default_rng(seed)
    sets = []
    for s in C.SEVEN:
        f, e = C.npz_set(s, EIGHT)
        inv, S = C.dense(x15_places(s, f))
        a = np.abs(e)
        sums = C.place_means(a, inv, S) * np.bincount(inv, minlength=S)[:, None]   # (S, M) place sums
        n_p = np.bincount(inv, minlength=S).astype(float)
        sets.append(dict(S=S, sums=sums, n_p=n_p, pm=sums / n_p[:, None]))
    def A(st, W):
        if place_equal:
            return W @ st['pm'] / st['S']
        return (W @ st['sums']) / (W @ st['n_p'])[:, None]
    one = [np.ones((1, st['S'])) for st in sets]
    Q = np.mean([A(st, w)[0] for st, w in zip(sets, one)], axis=0)
    # per set: draws of A_h (others fixed)
    Ad = [A(st, C.draws(rng, st['S'], B)) for st in sets]
    M = len(EIGHT); res = []
    for i in range(M):
        for j in range(i + 1, M):
            u = []; Ss = []
            for st, ad in zip(sets, Ad):
                d = (ad[:, i] - ad[:, j]) / len(sets)
                v = d.var(ddof=1)
                u.append(v * st['S'] / (st['S'] - 1)); Ss.append(st['S'])
            u = np.array(u); Ss = np.array(Ss)
            df = u.sum() ** 2 / np.sum(u ** 2 / (Ss - 1))
            H = stats.t.ppf(0.975, df) * np.sqrt(u.sum())
            big = max(Q[i], Q[j])
            res.append(dict(pair=(EIGHT[i], EIGHT[j]), smallest_visible=100 * H / big, gap=100 * abs(Q[i] - Q[j]) / big, df=df))
    return res, [st['S'] for st in sets]


def main(argc, *argv):
    out = {}
    meds = []; meds_pe = []
    for sd in range(20261223, 20261233):
        r, S = gaps(sd)
        meds.append(float(np.median([x['smallest_visible'] for x in r])))
        r2, _ = gaps(sd, place_equal=True)
        meds_pe.append(float(np.median([x['smallest_visible'] for x in r2])))
    out['x15_places'] = S
    out['median_smallest_visible_photo_equal'] = dict(mean=float(np.mean(meds)), sd=float(np.std(meds, ddof=1)), all=meds)
    out['median_smallest_visible_place_equal'] = dict(mean=float(np.mean(meds_pe)), sd=float(np.std(meds_pe, ddof=1)), all=meds_pe)
    print('places', S)
    print('median smallest visible gap, photo-equal A_h: %.3f sd %.3f' % (np.mean(meds), np.std(meds, ddof=1)))
    print('median smallest visible gap, place-equal A_h: %.3f sd %.3f' % (np.mean(meds_pe), np.std(meds_pe, ddof=1)))
    # M758.3: 20 further sets of draws, B = 10,000, DP2 L over MoGe-2 + own constant
    D = cv1.Data(['depthpro2', 'moge2'])
    words = []
    for sd in range(501, 521):
        rng = np.random.default_rng(sd)
        cnt = cv1.draw_counts(D, rng, 10000)
        m, mc = cv1.run(D, cnt)
        lead = 100 * (1 - m[:, 0] / mc[:, 1])
        lo, hi = C.pct(lead)
        words.append(dict(seed=sd, lo=float(lo), hi=float(hi), shown=bool(lo > 0 or hi < 0)))
    out['dp2l_over_moge2c_20draws'] = words
    nsame = sum(1 for w in words if not w['shown'])
    out['n_not_shown_of_20'] = nsame
    print('DP2L over MoGe-2+own c: not shown in %d of 20; lo mean %.2f, hi mean %.2f' % (
        nsame, np.mean([w['lo'] for w in words]), np.mean([w['hi'] for w in words])))
    json.dump(out, open(__file__.rsplit('/', 1)[0] + '/x15gap_draws_out.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
