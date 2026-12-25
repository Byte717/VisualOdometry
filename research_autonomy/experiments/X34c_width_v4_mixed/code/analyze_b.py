"""X34b mark (RULES.md section 4) from records.jsonl, done.json and sample_b.json. CPU only.
Per set: AbsRel = mean over places of the place means. Primary r = the mean over the six sets of r_s = AbsRel_s(W-F)/AbsRel_s(full) (sets
equal); the ratio of the set-equal means is printed beside it. Interval: 10,000 paired redraws of places within every set (seed 20261226).
usage: python analyze_b.py <out dir> <sample_b.json> [<verdict json>]"""
import json
import os
import sys

import numpy as np

SETS = ('NYUv2', 'ETH3D', 'iBims-1', 'DDAD', 'HAMMER', 'DIODE')
N_DRAWS, SEED = 10_000, 20261226
LITTLE_RATIO, LITTLE_UPPER, SET_MAX, KILL_LOWER, MIN_DONE = 1.05, 1.10, 1.20, 1.10, 0.5
PROTO = ('protocol: six exposed sets other than KITTI (NYUv2, ETH3D, iBims-1, DDAD, HAMMER, DIODE), whole photos as in X22, <= 200 photos per set '
         'spread over places (sample_b.json); MoGe-2 at 3600 tokens, fp32; raw metric depth, no alignment; K = true camera given, U = not given; '
         'pooled = sets equal, places equal within a set; intervals: place-level redraws within sets')


def load(path):
    R, bad = {}, 0
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            bad += 1; continue
        R.setdefault(r['arm'], {})[(r['set'], r['id'])] = r
    return R, bad


class Pool:
    """Photos common to the arms asked for; per set, the place index of each photo; place-level redraw weights."""
    def __init__(self, R, arms, total):
        keys = set.intersection(*[set(R[a]) for a in arms]); self.sets = {}
        rng = np.random.default_rng(SEED)
        for s in SETS:
            ks = sorted(k for k in keys if k[0] == s)
            places = sorted({R[arms[0]][k]['place'] for k in ks}); pid = np.array([places.index(R[arms[0]][k]['place']) for k in ks])
            W = np.stack([np.bincount(rng.integers(0, len(places), len(places)), minlength=len(places)) for _ in range(N_DRAWS)]).astype(np.float64) if places else None
            self.sets[s] = dict(keys=ks, pid=pid, n_places=len(places), W=W, done=len(ks)/max(1, total.get(s, 1)))

    def values(self, R, arm, metric):
        """Per set: point value (mean of place means) and the redraw values."""
        out = {}
        for s, d in self.sets.items():
            if not d['keys']:
                continue
            x = np.array([R[arm][k][metric] for k in d['keys']]); pm = np.bincount(d['pid'], weights=x)/np.bincount(d['pid'])
            out[s] = (float(pm.mean()), d['W'] @ pm/d['W'].sum(1))
        return out


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def pooled(vals):
    return float(np.mean([v[0] for v in vals.values()])), np.mean([v[1] for v in vals.values()], axis=0)


def mark(R, pool, metric, arm='W-F', ref='full'):
    a, b = pool.values(R, arm, metric), pool.values(R, ref, metric)
    pa, pb = pooled(a), pooled(b)
    ratio = float(np.mean([a[s][0]/b[s][0] for s in a])); r_ci = ci(np.mean([a[s][1]/b[s][1] for s in a], axis=0))      # primary: mean of r_s
    per = {s: dict(ref=b[s][0], arm=a[s][0], ratio=a[s][0]/b[s][0], ratio_ci=ci(a[s][1]/b[s][1])) for s in a}
    worst = max(p['ratio'] for p in per.values())
    if ratio <= LITTLE_RATIO and r_ci[1] <= LITTLE_UPPER and worst <= SET_MAX:
        v = 'LITTLE LOSS'
    elif r_ci[0] > KILL_LOWER:
        v = 'KILL'
    else:
        v = 'NOT SHOWN'
    return dict(metric=metric, arm=arm, ref=ref, verdict=v, ratio=ratio, ratio_ci=r_ci, ratio_of_means=pa[0]/pb[0], ratio_of_means_ci=ci(pa[1]/pb[1]),
                pooled_arm=pa[0], pooled_ref=pb[0], worst_set_ratio=worst, per_set=per)


def main(argc: int, *argv: str) -> int:
    d, sample = argv[1], argv[2]
    total = {s: len(v) for s, v in json.load(open(sample))['test'].items()}
    dj = os.path.join(d, 'done.json')
    if not os.path.exists(dj):
        print('NOT DECIDED: done.json missing (the job did not end normally)'); return 2
    if json.load(open(dj)).get('smoke'):
        print('SMOKE RUN: not analysed (RULES §6)'); return 2
    R, skipped = load(os.path.join(d, 'records.jsonl'))
    if not {'full', 'W-F'} <= set(R):
        print('NOT DECIDED: full or W-F missing'); return 2
    no_truth = sorted(k for k, r in R['full'].items() if r['K_n'] == 0)          # a photo without stored truth: excluded for every arm, listed
    for a in R:
        for k in no_truth:
            R[a].pop(k, None)
    nonfinite = sorted({(a, k) for a in ('full', 'W-F') for k, r in R[a].items() if not (np.isfinite(r['K_absrel']) and np.isfinite(r['U_absrel']))})
    pool = Pool(R, ('full', 'W-F'), total)
    low = {s: x['done'] for s, x in pool.sets.items() if x['done'] < MIN_DONE}
    out = dict(skipped_lines=skipped, no_truth=no_truth, nonfinite=[list(x) for x in nonfinite], done={s: x['done'] for s, x in pool.sets.items()},
               photos={s: len(x['keys']) for s, x in pool.sets.items()}, places={s: x['n_places'] for s, x in pool.sets.items()})
    print(PROTO); print('photos per set (full and W-F both present):', out['photos'], 'places:', out['places'], 'lines skipped:', skipped,
                        'photos without truth (excluded):', no_truth)
    if low or nonfinite:
        print('NOT DECIDED:', 'sets with less than half of their photos done:' if low else '', low or '', 'non-finite AbsRel:' if nonfinite else '', nonfinite[:5] or '')
        out['verdict'] = 'NOT DECIDED'
    for metric in ('K_absrel', 'U_absrel'):
        mk = mark(R, pool, metric); out[metric] = dict(primary=mk)
        tag = 'PRIMARY, verdict' if metric == 'K_absrel' else 'secondary, description'
        print(f"\n[{metric}] ({tag}; {'true camera given' if metric[0] == 'K' else 'camera not given'}) W-F / full, mean of set ratios {mk['ratio']:.3f} "
              f"{np.round(mk['ratio_ci'], 3).tolist()}; ratio of set-equal means {mk['ratio_of_means']:.3f} {np.round(mk['ratio_of_means_ci'], 3).tolist()}; "
              f"worst set {mk['worst_set_ratio']:.3f} -> {mk['verdict']}")
        desc = {}
        for arm in ('ViT-B', 'W-F-mix', 'CORP-code'):
            if arm in R:
                p2 = Pool(R, ('full', 'W-F', arm), total); desc[arm] = mark(R, p2, metric, arm)
                wf = mark(R, p2, metric, 'W-F', arm); desc[f'W-F / {arm}'] = dict(ratio=wf['ratio'], ratio_ci=wf['ratio_ci'])
        out[metric]['description'] = desc
        out.setdefault('coverage', {a: len(R[a]) for a in R})
        print(f"  {'set':8s} {'full':>7s} {'W-F':>7s} {'ratio':>6s} {'interval':>16s}" + ''.join(f' {a:>9s}' for a in desc if '/' not in a))
        for s in SETS:
            if s in mk['per_set']:
                p = mk['per_set'][s]
                print(f"  {s:8s} {p['ref']:7.4f} {p['arm']:7.4f} {p['ratio']:6.3f} {str(np.round(p['ratio_ci'], 3).tolist()):>16s}"
                      + ''.join(f" {desc[a]['per_set'][s]['arm']:9.4f}" for a in desc if '/' not in a and s in desc[a]['per_set']))
        for a, v in desc.items():
            print(f"  description: {a}: pooled ratio {v['ratio']:.3f} {np.round(v['ratio_ci'], 3).tolist()}" + (f" (mark rule: {v['verdict']})" if 'verdict' in v else ''))
    if 'verdict' not in out:
        out['verdict'] = out['K_absrel']['primary']['verdict']
    print('photos per arm (description arms of pass 2 may be cut by time):', out.get('coverage'))
    print(f"\nVERDICT (primary: K AbsRel, W-F / full, mean of the six set ratios): {out['verdict']}")
    if argc > 3:
        json.dump(out, open(argv[3], 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
