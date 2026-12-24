"""Side analyses for Gate 1, fixed in PANEL.md before scoring. None can change the verdict.
usage: python g1_side.py <dir with <family>/arms.jsonl> <out.json>"""
import json
import os
import sys
import tempfile

import gates

ARMS = ['ensemble/U', 'MA with UniK3D focal/U', 'consensus focal + size/U', 'unik3d/U', 'unidepth_v2/U', 'foundationgeo/U', 'moge2/U', 'metricanything_pointmap/K', 'ensemble/K']
EDGE = {'Building_In_02', 'Building_In_19', 'Hall_In_20', 'Bridge_Out_00'}


def main(argc, *argv):
    R = {f: [json.loads(x) for x in open(f'{argv[1]}/{f}/arms.jsonl')] for f in ('zedd', 'rellis', 'fiord', 'rellis_nocomp')}; main3 = R['zedd']+R['rellis']+R['fiord']
    S = {
        'registered': main3,
        '1 FIORD split in two': [dict(r, family='FIORD-outdoor' if r['scene'].endswith('_Out') else 'FIORD-indoor') if r['family'] == 'FIORD' else r for r in main3],
        '2 without Kitchen': [r for r in main3 if r['scene'] != 'Kitchen_In'], '3 without borderline views': [r for r in main3 if r['id'] not in EDGE],
        '4 RELLIS without motion compensation': R['zedd']+R['rellis_nocomp']+R['fiord'],
        '5 without ZEDD': R['rellis']+R['fiord'], '5 without RELLIS': R['zedd']+R['fiord'], '5 without FIORD': R['zedd']+R['rellis'],
    }
    out = {}
    for n, rows in S.items():
        with tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False) as f:
            f.writelines(json.dumps(r)+'\n' for r in rows)
        d, fail = gates.load([f.name], 'gate1'); os.unlink(f.name); t = gates.table(d, 'metricanything_pointmap/U'); out[n] = dict(failures=dict(fail), arms={a: t[a] for a in ARMS+['metricanything_pointmap/U']})
        print(f'\n{n}  failures {dict(fail)}')
        for a in ARMS if n == 'registered' else ARMS[:2]:
            print(f'  {a:28s}', '  '.join('%s %.3f (%+.1f)' % (k, q['abs_e'], q['gain'][0]) for k, q in t[a].items() if not k.startswith('ALL')), ' ALL %.3f gain %.1f [%.1f, %.1f]' % (t[a]['ALL abs_e']['value'], *t[a]['ALL abs_e']['gain']))
    json.dump(out, open(argv[2], 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
