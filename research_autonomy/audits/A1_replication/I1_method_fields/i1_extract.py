"""A1-I1 step 0: collect the replicators' alternative readings, mask every number in the texts that the blind
adjudicator sees, mix in 3 planted readings (key sealed), and draw the 10% recount sample.
Writes: items_blind.json (for the adjudicator), diag_blind.json (43 diagnosed rows), values.json (numbers, not shown
to the adjudicators), plant_key.json (sealed), recount_sample.json."""
import glob
import json
import random
import re

A1 = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication'
NUM = re.compile(r'(?<![A-Za-z\-\d_.])[\u2212\-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)')
PLANTS = ['photos weighted by their file size in bytes, then sets equal',
          'computed on the raw uncompensated copy of the set (a second record file) instead of the scored records',
          'error taken as the mean absolute difference in metres, divided by two, instead of the median log ratio']


def mask(s):
    return NUM.sub('#', s or '')


def main(argc: int, *argv: str) -> int:
    L = {r['id']: r for r in json.load(open(A1 + '/LIST.json'))['items']}
    files = sorted(glob.glob(A1 + '/returns/*/recomputed.json')) + [A1 + '/recompute/second_chance/return.json',
                                                                      A1 + '/returns_fix/G11_cameras_selector_fix/recomputed.json']
    prim, alts = {}, []
    for fn in files:
        for x in json.load(open(fn))['items']:
            prim[x['id']] = x                      # later files (second chance, fix) override
    for rid, x in prim.items():
        for k, a in enumerate(x.get('alternatives') or []):
            alts.append(dict(row=rid, k=k, label=a.get('label', ''), point=a.get('point'), lo=a.get('lo'), hi=a.get('hi')))
        for end in ('lo', 'hi'):
            for meth, v in (x.get(end + '_alts') or {}).items():
                if meth != 'primary':
                    alts.append(dict(row=rid, k='pct_' + end + '_' + meth, label='percentile definition: ' + meth, auto='F7',
                                     point=None, lo=v if end == 'lo' else None, hi=v if end == 'hi' else None))
    rng = random.Random(20261225)
    adjud = [a for a in alts if 'auto' not in a]
    plant_rows = rng.sample(sorted({a['row'] for a in adjud}), 3)
    plants = [dict(row=r, k='plant', label=PLANTS[i], point=None, lo=None, hi=None, planted=True) for i, r in enumerate(plant_rows)]
    pool = adjud + plants
    rng.shuffle(pool)
    blind, values, key = [], [], []
    for i, a in enumerate(pool):
        aid = 'A%04d' % (i + 1)
        x = prim.get(a['row'], {})
        blind.append(dict(alt_id=aid, row=a['row'], line=L[a['row']]['line'], row_description=mask(L[a['row']]['desc']),
                          primary_method=mask(x.get('method', '')), replicator_ambiguity=mask(x.get('ambiguity', '')),
                          alternative=mask(a['label'])))
        values.append(dict(alt_id=aid, row=a['row'], k=a['k'], point=a['point'], lo=a['lo'], hi=a['hi']))
        if a.get('planted'):
            key.append(dict(alt_id=aid, row=a['row'], label=a['label']))
    for a in alts:
        if 'auto' in a:
            values.append(dict(alt_id='P-' + a['row'] + '-' + a['k'], row=a['row'], k=a['k'], auto=a['auto'],
                               point=a['point'], lo=a['lo'], hi=a['hi']))
    diag = []
    for fn in sorted(glob.glob(A1 + '/diagnose/*/diagnosis.json')):
        for r in json.load(open(fn))['rows']:
            if r['cause'] in ('AMBIGUOUS_TEXT', 'SOURCE_METHOD_DIFFERS_FROM_PAPER'):
                diag.append(dict(row=r['id'], line=L[r['id']]['line'], cause=r['cause'], explanation=mask(r['explanation']),
                                 source_method=mask(r['source_method'])))
    sample = dict(alts=sorted(rng.sample([b['alt_id'] for b in blind], round(0.1 * len(blind)))),
                  diag=sorted(rng.sample([d['row'] for d in diag], max(1, round(0.1 * len(diag))))))
    out = A1 + '/I1_method_fields/'
    json.dump(blind, open(out + 'items_blind.json', 'w'), indent=0, ensure_ascii=False)
    json.dump(diag, open(out + 'diag_blind.json', 'w'), indent=0, ensure_ascii=False)
    json.dump(dict(primary={k: {f: v.get(f) for f in ('point', 'lo', 'hi', 'lo_sd', 'hi_sd', 'exact_interval')} for k, v in prim.items()},
                   alternatives=values), open(out + 'values.json', 'w'), indent=0)
    json.dump(key, open(out + 'plant_key.json', 'w'), indent=1)
    json.dump(sample, open(out + 'recount_sample.json', 'w'), indent=1)
    print('alternatives to adjudicate', len(blind), '(incl. 3 planted); auto F7', sum(1 for a in alts if 'auto' in a),
          '; diagnosed rows', len(diag), '; recount sample', len(sample['alts']), '+', len(sample['diag']))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
