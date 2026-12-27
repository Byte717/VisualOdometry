"""Amendment 33 planning (descriptive; dev_select data already read many times; no new frames).

Projects the precision of the VOD-E033 statistics from the E024 dev rows (common mask, U raw AbsRel):
S = HYB221 closed form (E024 row vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0), R = ViT-L (vitl).
x_d = ln(M_d(S)/M_d(R)), M_d = family frame-mean raw AbsRel; reported in lp = 100 ln.
Companion: per-group r_g = ln(mean_f AbsRel_S / mean_f AbsRel_R); family statistic = median_g r_g.
Projection: resample n_new groups with replacement within family, k frames per group without replacement
(registered design: ARKitScenes 51 groups k=2 of 4, Argoverse2 40 groups k=1 camera), 4000 draws, seed 20261226. Planning only, not a result.
"""
import csv, json, sys, random, math, statistics
from collections import defaultdict


def main(argc: int, *argv: str) -> int:
    src, out = argv[1], argv[2]
    S, R = 'vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0', 'vitl'
    rows = defaultdict(dict)   # (family, group, id) -> {model: absrel}
    for r in csv.DictReader(open(src)):
        if r['mode'] != 'U' or r['mask'] != 'common' or r['status'] != 'ok' or r['model'] not in (S, R):
            continue
        rows[(r['family'], r['group'], r['id'])][r['model']] = float(r['raw_absrel'])
    fam = defaultdict(lambda: defaultdict(list))
    for (f, g, i), d in rows.items():
        if S in d and R in d:
            fam[f][g].append((d[S], d[R]))

    def frame_mean_stat(groups):
        s = [a for fr in groups for a, _ in fr]; r = [b for fr in groups for _, b in fr]
        return 100 * math.log((sum(s) / len(s)) / (sum(r) / len(r)))

    def median_stat(groups):
        return 100 * statistics.median(math.log(sum(a for a, _ in fr) / sum(b for _, b in fr)) for fr in groups)

    rng = random.Random(20261226)
    design = {'ARKitScenes': (51, 2), 'Argoverse2': (40, 1)}
    res = {'note': __doc__, 'families': {}}
    draws = 4000
    two = {'frame_mean': [], 'median': []}
    per = {}
    for f, (n_new, k) in design.items():
        gl = list(fam[f].values())
        pt_fm, pt_md = frame_mean_stat(gl), median_stat(gl)
        dev_fm, new_fm, new_md, dev_md = [], [], [], []
        for _ in range(draws):
            b = [gl[rng.randrange(len(gl))] for _ in range(len(gl))]
            dev_fm.append(frame_mean_stat(b)); dev_md.append(median_stat(b))
            nb = []
            for _ in range(n_new):
                fr = gl[rng.randrange(len(gl))]
                nb.append(rng.sample(fr, min(k, len(fr))))
            new_fm.append(frame_mean_stat(nb)); new_md.append(median_stat(nb))
        per[f] = (new_fm, new_md)
        res['families'][f] = dict(dev_groups=len(gl), dev_frames=sum(len(x) for x in gl), dev_point_frame_mean=pt_fm,
                                  dev_point_median=pt_md, dev_se_frame_mean=statistics.pstdev(dev_fm),
                                  dev_se_median=statistics.pstdev(dev_md), new_groups=n_new, new_frames_per_group=k,
                                  proj_se_frame_mean=statistics.pstdev(new_fm), proj_se_median=statistics.pstdev(new_md))
    a, b = per['ARKitScenes'], per['Argoverse2']
    for j, key in enumerate(('frame_mean', 'median')):
        m = [(x + y) / 2 for x, y in zip(a[j], b[j])]
        res[f'two_family_proj_se_{key}'] = statistics.pstdev(m)
    fm = res['families']
    res['two_family_dev_point_frame_mean'] = (fm['ARKitScenes']['dev_point_frame_mean'] + fm['Argoverse2']['dev_point_frame_mean']) / 2
    res['two_family_dev_point_median'] = (fm['ARKitScenes']['dev_point_median'] + fm['Argoverse2']['dev_point_median']) / 2
    se = res['two_family_proj_se_frame_mean']
    z = 1.6448536269514722
    def ncdf(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))
    res['power_ni_margin3_at_true'] = {str(t): ncdf((3 - t) / se - z) for t in (0.0, 1.0, 1.8, 3.0)}
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
