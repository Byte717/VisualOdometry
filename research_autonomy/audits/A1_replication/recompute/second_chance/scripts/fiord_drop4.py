"""Second-chance A1 replicator: Table 1 gain with and without four FIORD views.
Reads only experiments/R2/gate1_records/{zedd,rellis,fiord}.jsonl.gz (raw per-photo records).
Primary reading: |e| = |e_med| per photo; photos equal within place, places equal within set,
sets equal; gain = 100*(1 - A_avg/A_MA); 95% percentile interval from redrawing whole places
within each set (stratified), >=10 seeds x B=1000.
"""
import gzip, json, sys
import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R2/gate1_records/'
DROP = {'Building_In_02', 'Building_In_19', 'Hall_In_20', 'Bridge_Out_00'}
ARM_B = 'metricanything_pointmap/U'
ARM_A = 'ensemble/U'


def load(fam, drop=frozenset()):
    rows = [json.loads(l) for l in gzip.open(ROOT + fam + '.jsonl.gz', 'rt') if l.strip()]
    per = {}
    for r in rows:
        if r['arm'] not in (ARM_A, ARM_B) or r['id'] in drop:
            continue
        per.setdefault(r['scene'], {}).setdefault(r['id'], {})[r['arm']] = abs(r['e_med'])
    places = sorted(per)
    a = np.array([np.mean([per[p][i][ARM_A] for i in per[p]]) for p in places])
    b = np.array([np.mean([per[p][i][ARM_B] for i in per[p]]) for p in places])
    n = sum(len(per[p]) for p in places)
    return places, a, b, n


def main(argc, *argv):
    out = {}
    for label, drop in (('all', frozenset()), ('drop4', frozenset(DROP))):
        sets = {}
        for fam in ('zedd', 'rellis', 'fiord'):
            sets[fam] = load(fam, drop if fam == 'fiord' else frozenset())
        A = np.mean([sets[f][1].mean() for f in sets]); B = np.mean([sets[f][2].mean() for f in sets])
        g = 100 * (1 - A / B)
        per_set = {f: dict(places=len(sets[f][0]), photos=sets[f][3], MA=float(sets[f][2].mean()),
                           avg=float(sets[f][1].mean()), gain=float(100 * (1 - sets[f][1].mean() / sets[f][2].mean())))
                   for f in sets}
        los, his = [], []
        for seed in range(20):
            rng = np.random.default_rng(1000 + seed)
            Bd = 1000
            Asum = np.zeros(Bd); Bsum = np.zeros(Bd)
            for f in sets:
                a, b = sets[f][1], sets[f][2]
                k = len(a)
                idx = rng.integers(0, k, size=(Bd, k))
                Asum += a[idx].mean(1); Bsum += b[idx].mean(1)
            gb = 100 * (1 - Asum / Bsum)
            los.append(np.percentile(gb, 2.5)); his.append(np.percentile(gb, 97.5))
        out[label] = dict(gain=float(g), A_avg=float(A), B_MA=float(B), per_set=per_set,
                          lo=float(np.mean(los)), lo_sd=float(np.std(los, ddof=1)),
                          hi=float(np.mean(his)), hi_sd=float(np.std(his, ddof=1)), n_seeds=len(los), B_draws=1000)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
