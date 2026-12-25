"""Compares the gap program with the blind recount: python compare.py gaps_result.json recount_gaps.json"""
import json


def main(argc: int, *argv: str) -> int:
    a, b = (json.load(open(p)) for p in argv[1:3]); bad = 0
    for t in ('seven', 'three'):
        d = dict(D=0., gap=0., H=0., factor=0., unknown=0.); flags = 0
        for k, p in a[t]['pairs'].items():
            q = b[t][k]; d['D'] = max(d['D'], abs(p['D'] - q['D'])); d['gap'] = max(d['gap'], abs(p['gap'] - q['gap']) / 100); d['H'] = max(d['H'], abs(p['H'] - q['H']) / (2 * p['H']))
            flags += (p['survives'] != q['survives']) + (p['survives28'] != q['survives28']) + ((p['visible'] < 5) != (q['visible'] < 5)) + ((p['visible'] < 10) != (q['visible'] < 10))
            if p['survives'] and q['survives']:
                x, y = p['tip'], q['0.04']; flags += (x['flips'] != y['flips']) + (x['known'] != y['known_together'])
                for h, v in x['one'].items():
                    w = y['least_wrong_factor'][h]
                    if (v['least'] is None) != (w is None): flags += 1; print('  one side only', t, k, h, v['least'], w)
                    elif w is not None: d['factor'] = max(d['factor'], abs(v['least'] - (w / 100 if abs(w / 100 - v['least']) < abs(w - v['least']) else w)))
                u, w = x['unknown'], y['unknown_x']
                if isinstance(u, str) != (w is None): flags += 1; print('  one side only', t, k, 'unknown', u, w)
                elif w is not None: d['unknown'] = max(d['unknown'], abs(u - w / 100))
        print(t, 'largest difference: D %.1e, gap %.1e, range end %.2f%% of the width, factor %.1e, sets without a figure %.1e | flags that differ: %d' % (d['D'], d['gap'], 100 * d['H'], d['factor'], d['unknown'], flags)); bad += flags + (d['D'] > 1e-6) + (d['gap'] > 1e-6) + (d['H'] > .05) + (d['factor'] > 1e-6) + (d['unknown'] > 1e-6)
    print('AGREES' if not bad else f'{bad} POINTS DIFFER'); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
