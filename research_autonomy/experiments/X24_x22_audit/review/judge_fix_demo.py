"""Reviewer's sketch of the recommended cell rule (not X24's code): cells per SET as RULES says, and 'differs' also when two or more
photos of a cell have |d| > .02. Run on copies of X22's records with plants; prints marks only, never an error value.
usage: PYTHONDONTWRITEBYTECODE=1 python judge_fix_demo.py <sample.json> <records.jsonl.gz>"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import compare  # noqa: E402

SETS = ('HAMMER', 'KITTI', 'NYUv2', 'ETH3D', 'iBims-1', 'DDAD')


def judge2(mine, x22, photos):
    cells, missing = {}, {g: [] for g in compare.GROUPS}
    for s in SETS:
        for mo in compare.MODELS:
            for c in compare.CAMS:
                cells[(s, mo, c)] = dict(d=[], eq=True, tok=True)
    for p in photos:
        for mo in compare.MODELS:
            for c in compare.CAMS:
                k = (p['set'], p['id'], 'W', mo, c); a, b = mine.get(k), x22.get(k)
                if a is None or b is None or a.get('e') is None or b.get('e') is None:
                    missing[compare.group(p['set'])].append(k); continue
                x = cells[(p['set'], mo, c)]; x['d'].append(float(a['e']) - float(b['e']))
                x['eq'] &= int(a['n_truth']) == int(b['n_truth']) and list(a['fed']) == list(b['fed'])
                x['tok'] &= mo not in compare.MOGE_LIKE or a.get('tokens') == b.get('tokens')
    for x in cells.values():
        d = np.abs(np.array(x['d'])); med, mx, big = float(np.median(d)), float(d.max()), int((d > .02).sum())
        x['status'] = ('differs' if med > .01 or big >= 2 or not x['eq'] else
                       'same' if med <= .002 and mx <= .02 and x['tok'] else 'close')
    marks = {}
    for g in compare.GROUPS:
        st = [v['status'] for k, v in cells.items() if compare.group(k[0]) == g]
        marks[g] = ('NO MARK (G4)' if missing[g] else 'REPRODUCED' if all(s == 'same' for s in st) else
                    'NOT REPRODUCED' if 'differs' in st else 'CLOSE, NOT EXACT')
    return cells, marks


def main(argc, *argv):
    photos = json.load(open(argv[1]))['photos']; x22 = compare.load_x22(argv[2], photos)

    def plant(pred, add):
        m = {k: dict(v) for k, v in x22.items()}
        for k, r in m.items():
            if pred(k):
                r['e'] = float(r['e']) + add
        return judge2(m, x22, photos)[1]
    place = sorted({p['place'] for p in photos if p['set'] == 'HAMMER'})[0]
    inp = {(p['set'], p['id']) for p in photos if p['place'] == place and p['set'] == 'HAMMER'}
    k0 = next(k for k in x22 if k[0] == 'HAMMER' and k[3] == 'moge2' and k[4] == 'U')
    print('no plant                         ', plant(lambda k: False, 0))
    print('G3 +.05 HAMMER moge2 K           ', plant(lambda k: k[0] == 'HAMMER' and k[3] == 'moge2' and k[4] == 'K', .05))
    print('G3 +.005 KITTI unik3d U          ', plant(lambda k: k[0] == 'KITTI' and k[3] == 'unik3d' and k[4] == 'U', .005))
    print('+.05 DDAD unidepth_v2 K only     ', plant(lambda k: k[0] == 'DDAD' and k[3] == 'unidepth_v2' and k[4] == 'K', .05))
    print('+.05 one HAMMER place, all       ', plant(lambda k: (k[0], k[1]) in inp, .05))
    print('one HAMMER photo +.021           ', plant(lambda k: k == k0, .021))
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
