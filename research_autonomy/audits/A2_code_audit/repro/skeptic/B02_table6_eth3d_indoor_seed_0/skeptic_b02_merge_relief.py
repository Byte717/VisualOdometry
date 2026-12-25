"""Side check: ETH3D-indoor with relief and relief_2 merged into one place (4 places), exact bootstrap 4**4 draws.
Two weightings of the merged place: (i) photos equal in the place, (ii) the two scenes equal in the place."""
import collections, itertools, json, sys
import numpy as np
LAB = '/private/tmp/claude-501/s/926784174036/scratchpad/pack/devpack/records/eth3d/labels.jsonl'


def main(argc, *argv):
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in open(argv[1] if argc > 1 else LAB):
        r = json.loads(line)
        assert r['scene'] not in {'delivery_area', 'pipes', 'terrace'}
        if r['family'] == 'ETH3D-indoor' and not r.get('fail'):
            acc[r['arm']][r['scene']].append(abs(r['e_med']))
    for mode in ('photos equal', 'scenes equal'):
        def place_vals(a):
            d = acc[a]; v = [np.mean(d[s]) for s in ('kicker', 'office', 'terrains')]
            v.append(np.mean(d['relief'] + d['relief_2']) if mode == 'photos equal' else (np.mean(d['relief']) + np.mean(d['relief_2'])) / 2)
            return np.array(v)
        b = place_vals('L1'); draws = np.array(list(itertools.product(range(4), repeat=4)))
        for a in ('L2', 'L3'):
            x = place_vals(a); g = np.sort(1 - x[draws].mean(1) / b[draws].mean(1)); n = len(g)
            lo, hi = g[int(np.ceil(.025 * n)) - 1], g[int(np.ceil(.975 * n)) - 1]
            print(f'{mode:12s} {a} point {100*(1-x.mean()/b.mean()):6.2f} exact [{100*lo:6.2f}, {100*hi:6.2f}] P(g<=0) {100*(g<=0).mean():.2f}%')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
