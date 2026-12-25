"""Assemble recomputed.json for task G12_s7_truth__a from counts.json and misfit.json (this folder)."""
import json
import os

OUT = None  # set by run.py
SETS_BY_LINE = {554: 'NYUv2', 555: 'iBims-1', 556: 'DIODE', 557: 'KITTI', 558: 'DDAD',
                559: 'RELLIS-3D', 560: 'ETH3D', 561: 'HAMMER', 562: 'ZEDD', 563: 'FIORD'}
COUNT_METHOD = 'X14 answers a*.csv (reader 1, key r1) and b*.csv (reader 2, key r2) joined to result/key.json. '
FOUND_RULE = 'Found = verdict wrong and side within 45 deg (inclusive) of planted direction (90 down, 270 up). '
EMPTY_AMB = ''


def item(id_, point, method, ambiguity='', note='', alternatives=None, status='computed', cannot_reason=''):
    d = {'id': id_, 'status': status, 'point': point, 'lo': None, 'hi': None, 'B': None, 'n_seeds': None,
         'exact_interval': False, 'method': method, 'ambiguity': ambiguity, 'cannot_reason': cannot_reason,
         'note': note}
    if alternatives:
        d['alternatives'] = alternatives
    return d


def _per_size(counts):
    v = {c[k] for c in counts.values() for k in ('planted_photos_size1', 'planted_photos_double')}
    assert len(v) == 1
    return v.pop()


def main(argc: int, *argv: str) -> int:
    counts = json.load(open(os.path.join(OUT, 'counts.json')))['per_set']
    mis = json.load(open(os.path.join(OUT, 'misfit.json')))
    items = []
    # caption rows
    items.append(item('L550.1', _per_size(counts) * 2,
                      'Kind A: 2 planted photos per set and size x 2 readers = 4 (numbers stated on lines 548/550). '
                      'Raw check: key.json has 2 planted photos per set and size on all ten sets, and the answer '
                      'files give 2 readings per planted photo, i.e. 4 readings per set and size.'))
    items.append(item('L550.w1', _per_size(counts),
                      'Count from result/key.json: planted photos (role "plant") per set and fault size (times 1 / 2); '
                      'it is 2 for every one of the ten sets and both sizes.'))
    items.append(item('L550.w2', counts['NYUv2']['readings_size1'] // counts['NYUv2']['planted_photos_size1'],
                      'Count of readers in experiments/X14_old_truth/answers: two series of answers (a1-a5 and b1-b5), '
                      'each covering all 130 drawings once (5 files x 26 drawings), matching key.json r1 and r2.'))
    for line, st in SETS_BY_LINE.items():
        c = counts[st]
        items.append(item(f'L{line}.1', c['photos'],
                          COUNT_METHOD + f'Number of drawings with role "real" (no planted fault) for {st}; '
                          f'they come from {c["distinct_places_real"]} distinct place labels (one per place).'))
        nf = COUNT_METHOD + f'Among the {c["photos"]} real photos of {st}, pair of verdicts (reader 1, reader 2) '
        items.append(item(f'L{line}.2', c['right_both'], nf + 'both "right".'))
        items.append(item(f'L{line}.3', c['cannot_both'], nf + 'both "cannot say".'))
        amb4 = ''
        note4 = ''
        if st == 'RELLIS-3D':
            amb4 = ('Answers as stored. With the two slip answers as "cannot say" the paper says 2; the answer files do '
                    'not mark the slips, so not recounted.')
        items.append(item(f'L{line}.4', c['wrong_both'], nf + 'both "wrong" (any side).', ambiguity=amb4, note=note4))
        items.append(item(f'L{line}.5', c['wrong_cannot'], nf + 'one "wrong" and the other "cannot say". '
                          f'(Other mixed pairs on this set: right/cannot {c["right_cannot"]}, right/wrong {c["right_wrong"]}.)'))
        items.append(item(f'L{line}.6', c['found_size1'],
                          COUNT_METHOD + FOUND_RULE + f'Readings of the {c["planted_photos_size1"]} size-1 planted photos '
                          f'of {st} by both readers ({c["readings_size1"]} readings) in which the fault was found.'))
        amb7 = ''
        alt7 = None
        if st == 'FIORD':
            amb7 = ('All 4 double-size readings answered exactly 45 deg off (up-right / down-right). Inclusive: 4; strict (<45): 0.')
            alt7 = [{'label': 'within 45 degrees read as strictly less than 45', 'point': 0, 'lo': None, 'hi': None}]
        items.append(item(f'L{line}.7', c['found_double'],
                          COUNT_METHOD + FOUND_RULE + f'Readings of the {c["planted_photos_double"]} double-size planted '
                          f'photos of {st} by both readers ({c["readings_double"]} readings) in which the fault was found.',
                          ambiguity=amb7, alternatives=alt7))
        # misfit that matters
        m = mis[st]
        prim = m['primary']
        over = prim is None
        meth = ('Inverted stored per-set curve size.json (scatter of e over 24 photos vs shift g; per-photo data not '
                'stored), grid g=1,2,4,8,16,32,64,96 px (inferred), kind turn, variant push, column up_down; '
                f'target S = Table 4 {m["S_table4"]} (size.json: {m["matters_in_file"]}); linear interpolation in px.')
        if over:
            meth += (f' Curve below S up to 96 px (at 96: {m["curve_max_at_96_primary"]:.4f}): over 96, '
                     'reported as 96 = lower bound; all variants also below.')
            point = 96
        else:
            point = round(prim, 2)
        amb = ('Starts from per-set aggregate curve, not per-photo raw data (not stored). Paper does not state shift-to-e '
               'mapping, kind/variant/column, or interpolation; shift grid inferred, not stored. ')
        if st == 'KITTI':
            amb += 'Dagger set: primary target Table 4 .046 (caption); limit .041 as alternative. '
        if st == 'iBims-1':
            amb += 'Dagger set; with limit .113 also over 96. '
        if st in ('ETH3D', 'FIORD'):
            amb += 'All places are in the S7 sample; source of the 24 other photos not stated. '
        alts = []
        if not over:
            for lab, key in [('turn clean, up_down, linear', 'turn clean|up_down|linear'),
                             ('shift push, up_down, linear', 'shift push|up_down|linear'),
                             ('shift clean, up_down, linear', 'shift clean|up_down|linear'),
                             ('turn push, all directions ("scatter" column), linear', 'turn push|scatter|linear'),
                             ('turn push, up_down, log-log interpolation', 'turn push|up_down|loglog')]:
                v = m[key]
                alts.append({'label': lab, 'point': (round(v, 2) if v is not None else None), 'lo': None, 'hi': None})
            if 'turn push|up_down|linear|S_limit' in m and m['turn push|up_down|linear|S_limit'] is not None:
                alts.append({'label': 'target = limit .041 (line 251) instead of Table 4 .046',
                             'point': round(m['turn push|up_down|linear|S_limit'], 2), 'lo': None, 'hi': None})
        else:
            alts.append({'label': 'all four variants (turn/shift x push/clean), up_down or all-direction column: '
                                  'curve below target at 96 px, i.e. over 96', 'point': 96, 'lo': None, 'hi': None})
        items.append(item(f'L{line}.9', point, meth, ambiguity=amb,
                          note=('lower bound: over 96 px' if over else
                                f'unrounded primary {prim:.3f} px'),
                          alternatives=alts))
    json.dump(items, open(os.path.join(OUT, 'items.json'), 'w'), indent=1)
    print(len(items))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
