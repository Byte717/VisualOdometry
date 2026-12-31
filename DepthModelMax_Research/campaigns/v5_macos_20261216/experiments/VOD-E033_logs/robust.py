"""VOD-E033 companion statistic (Amendment 33 H33d), frozen before the fresh read.

Input: a harness analyze per_image.csv (columns id, family, group, split, model, mode, mask, status, raw_absrel, ...).
Subject S and reference R are model labels in that file. Only rows with mask 'common', status 'ok' and the given mode
are used; a frame counts only if both S and R are present for it.

Per group g of family d: r_g = ln( sum_f A_S(f) / sum_f A_R(f) ) over the group's frames f (A = raw AbsRel); this is
the log ratio of the group's frame-means. Family statistic m_d = median_g r_g. Companion = mean_d m_d (equal family
weights over the families present). Also recomputed: the primary frame-mean statistic x_d = ln(M_d(S)/M_d(R)),
M_d = family frame-mean, as a cross-check of the harness value.
Bootstrap: groups resampled with replacement within each family, 10,000 draws, random.Random(20261224); one-sided 95%
bounds are the 5th and 95th percentiles of the draws. Everything is reported in lp = 100 ln.
Usage: robust.py PER_IMAGE_CSV SUBJECT REFERENCE MODE SPLIT OUT_JSON
"""
import csv, json, math, random, statistics
from collections import defaultdict

DRAWS, SEED = 10000, 20261224


def pct(xs, q):
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def main(argc: int, *argv: str) -> int:
    if argc != 7:
        print(__doc__)
        return 2
    src, S, R, mode, split, out = argv[1:]
    a = defaultdict(dict)
    for r in csv.DictReader(open(src)):
        if r['mode'] != mode or r['mask'] != 'common' or r['status'] != 'ok' or r['split'] != split:
            continue
        if r['model'] in (S, R):
            a[(r['family'], r['group'], r['id'])][r['model']] = float(r['raw_absrel'])
    fam = defaultdict(lambda: defaultdict(list))
    n_missing = 0
    for (f, g, i), d in sorted(a.items()):
        if S in d and R in d:
            fam[f][g].append((d[S], d[R]))
        else:
            n_missing += 1
    fams = sorted(fam)
    if not fams:
        raise SystemExit('no paired frames')

    def med(groups):
        return 100 * statistics.median(math.log(sum(x for x, _ in fr) / sum(y for _, y in fr)) for fr in groups)

    def fm(groups):
        xs = [x for fr in groups for x, _ in fr]
        ys = [y for fr in groups for _, y in fr]
        return 100 * math.log((sum(xs) / len(xs)) / (sum(ys) / len(ys)))

    rng = random.Random(SEED)
    glist = {f: [fam[f][g] for g in sorted(fam[f])] for f in fams}
    point = {f: dict(median=med(glist[f]), frame_mean=fm(glist[f]), groups=len(glist[f]),
                     frames=sum(len(x) for x in glist[f])) for f in fams}
    draws = {f: {'median': [], 'frame_mean': []} for f in fams}
    for _ in range(DRAWS):
        for f in fams:
            gl = glist[f]
            b = [gl[rng.randrange(len(gl))] for _ in range(len(gl))]
            draws[f]['median'].append(med(b))
            draws[f]['frame_mean'].append(fm(b))
    res = dict(source=src, subject=S, reference=R, mode=mode, split=split, families=fams, draws=DRAWS, seed=SEED,
               unpaired_frames=n_missing, per_family={}, pooled={})
    for f in fams:
        res['per_family'][f] = dict(point[f], **{f'{k}_lb95': pct(v, 0.05) for k, v in draws[f].items()},
                                    **{f'{k}_ub95': pct(v, 0.95) for k, v in draws[f].items()})
    for k in ('median', 'frame_mean'):
        pooled = [sum(draws[f][k][j] for f in fams) / len(fams) for j in range(DRAWS)]
        res['pooled'][k] = dict(point=sum(point[f][k] for f in fams) / len(fams), lb95=pct(pooled, 0.05),
                                ub95=pct(pooled, 0.95))
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps(res['pooled']), json.dumps({f: {k: round(v, 3) for k, v in res['per_family'][f].items()}
                                                  for f in fams}))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
