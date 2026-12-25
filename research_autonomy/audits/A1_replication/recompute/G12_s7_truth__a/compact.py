"""Rewrite recomputed.json with concise per-row texts (full method in NOTES.md and top-level notes)."""
import json
import os

OUT = os.path.dirname(os.path.abspath(__file__))
LINES = {554: 'NYUv2', 555: 'iBims-1', 556: 'DIODE', 557: 'KITTI', 558: 'DDAD',
         559: 'RELLIS-3D', 560: 'ETH3D', 561: 'HAMMER', 562: 'ZEDD', 563: 'FIORD'}
SUF = {'1': 'real photos (role real) in key.json',
       '2': 'real photos, both readers "right"',
       '3': 'real photos, both "cannot say"',
       '4': 'real photos, both "wrong"',
       '5': 'real photos, one "wrong" + one "cannot say"',
       '6': 'size-1 readings (2 photos x 2 readers) found: wrong + side within 45 deg incl.',
       '7': 'double-size readings (2 x 2) found: wrong + side within 45 deg incl.'}


def main(argc: int, *argv: str) -> int:
    d = json.load(open(os.path.join(OUT, 'recomputed.json')))
    mis = json.load(open(os.path.join(OUT, 'misfit.json')))
    new = []
    for i in d['items']:
        j = {'id': i['id'], 'status': i['status'], 'point': i['point'], 'method': '', 'ambiguity': i['ambiguity'],
             'cannot_reason': ''}
        line, k = i['id'][1:].split('.')
        line = int(line)
        if i['id'] == 'L550.1':
            j['method'] = 'A: 2 photos x 2 readers; raw key/answers also give 4 readings per set and size'
        elif i['id'] == 'L550.w1':
            j['method'] = 'key.json: planted photos per set and size = 2 on all sets'
        elif i['id'] == 'L550.w2':
            j['method'] = 'answers: two readers (a1-a5, b1-b5), 130 drawings each'
        elif k == '9':
            st = LINES[line]
            m = mis[st]
            j['method'] = (f'size.json per-set curve inverted at Table 4 S={m["S_table4"]}; turn/push/up_down, '
                           'grid 1..96 px (inferred), linear in px')
            if i['point'] == 96 and m['primary'] is None:
                j['method'] += '; curve below S at 96 px: over 96 (96 = lower bound)'
                j['note'] = 'over 96 (lower bound)'
            alts = i.get('alternatives') or []
            j['alternatives'] = [{'label': a['label'], 'point': a['point']} for a in alts]
        else:
            j['method'] = f'{LINES[line]}: ' + SUF[k]
            if i.get('alternatives'):
                j['alternatives'] = [{'label': a['label'], 'point': a['point']} for a in i['alternatives']]
        new.append(j)
    d['items'] = new
    json.dump(d, open(os.path.join(OUT, 'recomputed.json'), 'w'), indent=1)
    s = json.dumps(d, separators=(',', ':'), ensure_ascii=False)
    print(len(s))
    print(s)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
