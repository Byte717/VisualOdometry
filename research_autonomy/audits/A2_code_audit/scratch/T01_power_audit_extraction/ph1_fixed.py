"""physics-1 dev, checker's corrected support rule (low, robust, prior all, k=.25): ETH3D intervals per sub-family and whole. Dev half only."""
import sys
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R3_explore/shape-only')
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R3_explore')
import check as C, lib

LOCKED = ('delivery_area', 'pipes', 'terrace')


def main(argc: int, *argv: str) -> int:
    F = C.build()
    for x in F:
        x['HT'] = {r: C.heights(x['T'], r) for r in ('far', 'low')}; x['HP'] = {r: C.heights(x['P'], r) for r in ('far', 'low')}
    sub = [x for x in F if x['half'] == 'dev']
    assert not any(s in str(x['key'][1]) for x in sub for s in LOCKED)
    print('dev ETH3D scenes', sorted({x['key'][:2] for x in sub if x['key'][0].startswith('ETH3D')}))
    base = {x['key']: x['e'] for x in sub}
    for rule, rob in (('low', True), ('far', False)):
        LL = C.loglik(F, sub, rule, rob, 'all'); new = C.apply(sub, LL, .25)
        r = lib.compare(base, new)
        print(rule, 'macro', round(r['macro']['gain_pct'], 2), [round(c, 2) for c in r['macro']['ci']])
        for f, v in sorted(r['families'].items()):
            print('  ', f, round(v['gain_pct'], 2), [round(c, 2) for c in v['ci']])
        eb = {k: v for k, v in base.items() if k[0].startswith('ETH3D')}; en = {k: new[k] for k in eb}
        r2 = lib.compare(eb, en, draws=20000)
        print('   ETH3D whole (family-equal)', round(r2['macro']['gain_pct'], 2), [round(c, 2) for c in r2['macro']['ci']])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
