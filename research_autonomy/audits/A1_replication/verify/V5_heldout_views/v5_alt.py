"""V5 verifier, adversarial alternatives: |e| mass share, MetricScenes parts, per-place spread, and whether dropped views are the worst."""
import collections
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('v5s', os.path.join(HERE, 'v5_shares.py')); v5s = importlib.util.module_from_spec(spec); spec.loader.exec_module(v5s)


def main(argc, *argv):
    rows = []
    for fn in sorted(os.listdir(v5s.IDX)):
        rows += [json.loads(l) for l in open(os.path.join(v5s.IDX, fn))]
    ro = v5s.assign([r for r in rows if v5s.keep(r)])
    out = {}
    # 1. share of |e| mass dropped at gate places, full views
    M = collections.defaultdict(lambda: [0., 0.]); P = collections.defaultdict(lambda: [0, 0])
    W = collections.defaultdict(lambda: {'kept': [], 'drop': [], 'drop_al_only': []})
    for r in rows:
        f = v5s.fam(r['family'])
        if r['v'] != 0:
            continue
        k = v5s.keep(r)
        W[f]['kept' if k else 'drop'].append(abs(r['e']))
        if not k and abs(r['e']) < 1:
            W[f]['drop_al_only'].append(abs(r['e']))
        if ro.get((f, r['scene'])) != 'gate':
            continue
        M[f][0] += abs(r['e']); M[f][1] += abs(r['e']) * (not k)
        P[r['family']][0] += 1; P[r['family']][1] += (not k)
    out['gate_full_abs_e_mass_share_pct'] = {f: round(100 * b / a, 2) for f, (a, b) in sorted(M.items())}
    out['gate_full_by_part_pct'] = {f: '%d/%d = %.2f' % (b, a, 100 * b / a) for f, (a, b) in sorted(P.items())}
    # 2. median |e| of kept vs dropped (family-wide, full views)
    import statistics as st
    out['median_abs_e_full_views'] = {f: {k: (round(st.median(v), 3) if v else None, len(v)) for k, v in d.items()} for f, d in sorted(W.items())}
    # 3. TartanAir V2 gate places, per place
    T = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        f = v5s.fam(r['family'])
        if f == 'TartanAirV2' and r['v'] == 0 and ro.get((f, r['scene'])) == 'gate':
            T[r['scene']][0] += 1; T[r['scene']][1] += (not v5s.keep(r))
    out['TartanAirV2_gate_places_full'] = {s: '%d/%d' % (b, a) for s, (a, b) in sorted(T.items())}
    json.dump(out, open(os.path.join(HERE, 'v5_alt.json'), 'w'), indent=1)
    for k, v in out.items():
        print(k, v)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
